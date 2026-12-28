# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import atexit
import copy
import random
import threading
import types
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import cloudpickle
import numpy as np
import pytest
import torch
from vllm.config import VllmConfig
from vllm.distributed.aux_output_connector.connector import (
    AuxOutputConnectorMetadata, AuxRequestOutput)
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import (CachedRequestData, GrammarOutput,
                                       SchedulerOutput)
from vllm.v1.core.sched.request_queue import (SchedulingPolicy,
                                              create_request_queue)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.metrics.perf import DebugPerfStats, PerfStats
from vllm.v1.metrics.stats import (PrefixCacheStats, SchedulerIterationDetails,
                                   SchedulerStats)
from vllm.v1.outputs import LogprobsLists, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.spec_decode.metrics import SpecDecodingStats

from tpu_inference.core.mamba_prefix_caching import set_mamba_prefix_caching
from tpu_inference.core.sched import dp_scheduler as dp_scheduler_module
from tpu_inference.core.sched.dp_scheduler import (
    DPScheduler, DPSchedulerOutput, SchedulerCommand, SchedulerWorkerError,
    _get_max_cache_hit_length, _resolve_start_method,
    _scheduler_worker_process, _scheduler_worker_trampoline,
    update_vllm_config_for_dp_scheduler)


@pytest.fixture(autouse=True)
def _fork_workers(monkeypatch):
    """Most tests use MagicMock configs, which cloudpickle cannot serialize
    for spawned workers, so they exercise the fork path (used under
    Pathways). Tests of the default spawn path restore the real resolver."""
    monkeypatch.setattr(dp_scheduler_module, "_resolve_start_method",
                        lambda: "fork")


def _make_mock_mp_context():
    """Create a mock multiprocessing context that properly handles Pipe()."""
    mock_ctx = MagicMock()
    mock_process = MagicMock()
    mock_ctx.Pipe = MagicMock(return_value=(MagicMock(), MagicMock()))
    mock_ctx.Process = MagicMock(return_value=mock_process)
    return mock_ctx


_LOAD_QUERIES = (SchedulerCommand.GET_PENDING_PREFILL_TOKENS,
                 SchedulerCommand.GET_REQUEST_COUNTS,
                 SchedulerCommand.GET_MIN_REMAINING_OUTPUT)


def _vllm_request(request_id,
                  num_prompt_tokens,
                  max_tokens=16,
                  structured=False,
                  resumable=False):
    """A new vLLM Request, as the engine hands it to the scheduler."""
    structured_outputs = (StructuredOutputsParams(
        json_object=True) if structured else None)
    return Request(request_id=request_id,
                   prompt_token_ids=list(range(num_prompt_tokens)),
                   sampling_params=SamplingParams(
                       max_tokens=max_tokens,
                       structured_outputs=structured_outputs),
                   pooling_params=None,
                   resumable=resumable)


class _FakeRanks:
    """DP rank workers as the routing sees them.

    Each rank answers the load queries from its `running` and `waiting`
    requests with the worker's expressions, and ADD_REQUEST(S) queue the
    requests in `waiting`, as vLLM's Scheduler.add_request does with a new
    request (checked against vLLM by TestLocalLoadUpdateMatchesVllm). Like the
    worker loop, a rank answers its commands in the order they were sent.
    `log` records every command sent and every result read, and `errors`
    maps (rank, command) to the worker error that rank answers it with.
    """

    def __init__(self, running, waiting):
        self.running = running
        self.waiting = waiting
        self.log = []
        self.errors = {}
        self._replies = [deque() for _ in running]

    def attach(self, scheduler):

        def conn(rank):
            c = MagicMock()
            c.send_bytes.side_effect = lambda payload: self._receive(
                rank, *cloudpickle.loads(payload))
            return c

        scheduler.input_conns = [conn(r) for r in range(len(self.running))]
        scheduler._get_result = MagicMock(side_effect=self._reply)

    def _receive(self, rank, command, data):
        self.log.append(("send", rank, command))
        running, waiting = self.running[rank], self.waiting[rank]
        reply = None
        if (rank, command) in self.errors:
            reply = self.errors[(rank, command)]
        elif command == SchedulerCommand.GET_PENDING_PREFILL_TOKENS:
            reply = sum(
                max(0, r.num_prompt_tokens - r.num_computed_tokens)
                for r in running) + sum(r.num_prompt_tokens for r in waiting)
        elif command == SchedulerCommand.GET_REQUEST_COUNTS:
            reply = (len(running), len(waiting))
        elif command == SchedulerCommand.GET_MIN_REMAINING_OUTPUT:
            reply = min(
                (r.max_tokens - len(r.output_token_ids) for r in running),
                default=2**31 - 1)
        elif command == SchedulerCommand.PROBE_COMPUTED_BLOCKS:
            reply = 0
        elif command == SchedulerCommand.ADD_REQUEST:
            waiting.append(data)
        elif command == SchedulerCommand.ADD_REQUESTS:
            waiting.extend(data)
        else:
            raise AssertionError(f"unexpected command {command}")
        self._replies[rank].append((command, reply))

    def _reply(self, rank, command=None):
        self.log.append(("get", rank, command))
        sent, reply = self._replies[rank].popleft()
        assert sent == command, (rank, sent, command)
        if isinstance(reply, Exception):
            raise reply  # as _get_result does for a worker error
        return reply

    def sent(self):
        return [(rank, cmd) for kind, rank, cmd in self.log if kind == "send"]

    def queued(self):
        return [[r.request_id for r in waiting] for waiting in self.waiting]


def _random_rank_loads(rng, dp_size, scale):
    """Random running and waiting requests on each rank (small scales tie)."""
    running, waiting = [], []
    for rank in range(dp_size):
        rank_running = []
        for _ in range(rng.randint(0, 3)):
            num_prompt_tokens = rng.randint(1, scale)
            max_tokens = rng.randint(1, scale)
            rank_running.append(
                SimpleNamespace(
                    num_prompt_tokens=num_prompt_tokens,
                    num_computed_tokens=rng.randint(0, num_prompt_tokens),
                    max_tokens=max_tokens,
                    output_token_ids=[0] * rng.randint(0, max_tokens - 1)))
        running.append(rank_running)
        waiting.append([
            SimpleNamespace(request_id=f"queued-{rank}-{i}",
                            num_prompt_tokens=rng.randint(1, scale))
            for i in range(rng.randint(0, 3))
        ])
    return running, waiting


class TestDPScheduler:

    @pytest.fixture
    def mock_vllm_config(self):
        """Create a mock VllmConfig for testing."""
        config = MagicMock(spec=VllmConfig)
        config.sharding_config = MagicMock()
        config.sharding_config.total_dp_size = 2
        config.sharding_config.model_dp_size = 2
        config.scheduler_config = MagicMock()
        config.scheduler_config._original_scheduler_cls = Scheduler
        config.scheduler_config.max_num_seqs = 8
        config.scheduler_config.max_num_batched_tokens = 1024
        config.scheduler_config.async_scheduling = False
        config.cache_config = MagicMock()
        config.cache_config.enable_prefix_caching = False
        config.cache_config.prefix_caching_hash_algo = "sha256"
        config.cache_config.mamba_num_blocks = None
        config.compilation_config = MagicMock()
        config.compilation_config.static_forward_context = {}
        config.device_config = MagicMock(slice=None)
        return config

    @pytest.fixture
    def mock_kv_cache_config(self):
        """Create a mock KVCacheConfig for testing."""
        config = MagicMock(spec=KVCacheConfig)
        config.num_blocks = 100
        return config

    @pytest.fixture
    def mock_structured_output_manager(self):
        """Create a mock StructuredOutputManager."""
        return MagicMock()

    def _create_scheduler(self,
                          mock_vllm_config,
                          mock_kv_cache_config,
                          mock_structured_output_manager,
                          collect_stats=False):
        """Helper to create a DPScheduler with mocked multiprocessing."""
        mock_ctx = _make_mock_mp_context()
        with patch(
                'tpu_inference.core.sched.dp_scheduler._scheduler_worker_process'
        ):
            with patch('multiprocessing.get_context', return_value=mock_ctx):
                scheduler = DPScheduler(
                    vllm_config=mock_vllm_config,
                    kv_cache_config=mock_kv_cache_config,
                    structured_output_manager=mock_structured_output_manager,
                    block_size=16,
                    collect_stats=collect_stats,
                )
        return scheduler

    def test_init_creates_worker_processes(
        self,
        mock_vllm_config,
        mock_kv_cache_config,
        mock_structured_output_manager,
    ):
        """Test initialization creates worker processes for each DP rank."""
        with patch(
                'tpu_inference.core.sched.dp_scheduler._scheduler_worker_process'
        ):
            with patch('multiprocessing.get_context') as mock_get_context:
                mock_ctx = _make_mock_mp_context()
                mock_get_context.return_value = mock_ctx

                scheduler = DPScheduler(
                    vllm_config=mock_vllm_config,
                    kv_cache_config=mock_kv_cache_config,
                    structured_output_manager=mock_structured_output_manager,
                    block_size=16,
                    collect_stats=True,
                )

                # Verify processes and connections were created
                assert scheduler.dp_size == 2
                assert scheduler.connector is None
                assert scheduler.ec_connector is None
                assert len(scheduler.processes) == 2
                # One input conn and one output conn per rank
                assert len(scheduler.input_conns) == 2
                assert len(scheduler.output_conns) == 2
                assert scheduler.collect_stats is True
                assert len(scheduler.per_rank_kv_cache_configs) == 2

                # Verify each rank got the correct config
                for rank_config in scheduler.per_rank_kv_cache_configs:
                    assert rank_config.num_blocks == 50  # 100 / 2

                # Verify processes were started
                mock_process = mock_ctx.Process.return_value
                assert mock_process.start.call_count == 2

    def test_init_with_mamba_num_blocks_per_rank(
        self,
        mock_vllm_config,
        mock_kv_cache_config,
        mock_structured_output_manager,
    ):
        """Test that mamba_num_blocks is partitioned per DP rank from cache_config."""
        mock_vllm_config.cache_config.mamba_num_blocks = 60
        scheduler = self._create_scheduler(
            mock_vllm_config,
            mock_kv_cache_config,
            mock_structured_output_manager,
        )
        assert len(scheduler.per_rank_kv_cache_configs) == 2
        for rank_config in scheduler.per_rank_kv_cache_configs:
            assert rank_config.num_blocks == 50
            assert rank_config.mamba_num_blocks == 30

    def test_init_without_mamba_num_blocks(
        self,
        mock_vllm_config,
        mock_kv_cache_config,
        mock_structured_output_manager,
    ):
        """Test that rank configs have no mamba_num_blocks if not configured."""
        scheduler = self._create_scheduler(
            mock_vllm_config,
            mock_kv_cache_config,
            mock_structured_output_manager,
        )
        assert len(scheduler.per_rank_kv_cache_configs) == 2
        for rank_config in scheduler.per_rank_kv_cache_configs:
            assert rank_config.num_blocks == 50
            assert getattr(rank_config, "mamba_num_blocks", None) is None

    def test_init_with_prefix_caching_enabled(
        self,
        mock_vllm_config,
        mock_kv_cache_config,
        mock_structured_output_manager,
    ):
        """Test initialization with prefix caching enabled initializes NONE_HASH."""
        mock_vllm_config.cache_config.enable_prefix_caching = True
        mock_vllm_config.cache_config.prefix_caching_hash_algo = "sha256"

        with patch(
                'tpu_inference.core.sched.dp_scheduler._scheduler_worker_process'
        ):
            with patch('multiprocessing.get_context') as mock_get_context:
                with patch('vllm.v1.core.kv_cache_utils.init_none_hash'
                           ) as mock_init_none_hash:
                    with patch('vllm.utils.hashing.get_hash_fn_by_name'
                               ) as mock_get_hash_fn:
                        mock_ctx = _make_mock_mp_context()
                        mock_get_context.return_value = mock_ctx

                        mock_hash_fn = MagicMock()
                        mock_get_hash_fn.return_value = mock_hash_fn

                        scheduler = DPScheduler(
                            vllm_config=mock_vllm_config,
                            kv_cache_config=mock_kv_cache_config,
                            structured_output_manager=
                            mock_structured_output_manager,
                            block_size=16,
                            collect_stats=True,
                        )

                        # Verify init_none_hash was called with correct hash function
                        mock_get_hash_fn.assert_called_once_with("sha256")
                        mock_init_none_hash.assert_called_once_with(
                            mock_hash_fn)

                        assert scheduler.dp_size == 2

    def test_init_without_prefix_caching_skips_initialization(
        self,
        mock_vllm_config,
        mock_kv_cache_config,
        mock_structured_output_manager,
    ):
        """Test initialization without prefix caching skips NONE_HASH initialization."""
        mock_vllm_config.cache_config.enable_prefix_caching = False

        with patch(
                'tpu_inference.core.sched.dp_scheduler._scheduler_worker_process'
        ):
            with patch('multiprocessing.get_context') as mock_get_context:
                with patch('vllm.v1.core.kv_cache_utils.init_none_hash'
                           ) as mock_init_none_hash:
                    mock_ctx = _make_mock_mp_context()
                    mock_get_context.return_value = mock_ctx

                    scheduler = DPScheduler(
                        vllm_config=mock_vllm_config,
                        kv_cache_config=mock_kv_cache_config,
                        structured_output_manager=
                        mock_structured_output_manager,
                        block_size=16,
                        collect_stats=True,
                    )

                    # Verify init_none_hash was NOT called
                    mock_init_none_hash.assert_not_called()

                    assert scheduler.dp_size == 2

    def test_get_rank_pending_prefill_tokens(self, mock_vllm_config,
                                             mock_kv_cache_config,
                                             mock_structured_output_manager):
        """Test _get_rank_pending_prefill_tokens queries workers and aggregates tokens."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        # Mock _send_command and _get_result (the pipe-based API)
        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(side_effect=[30, 15])

        rank_tokens = scheduler._get_rank_pending_prefill_tokens()

        # Verify correct commands were sent
        scheduler._send_command.assert_any_call(
            0, SchedulerCommand.GET_PENDING_PREFILL_TOKENS)
        scheduler._send_command.assert_any_call(
            1, SchedulerCommand.GET_PENDING_PREFILL_TOKENS)

        # Verify results were collected
        scheduler._get_result.assert_any_call(
            0, SchedulerCommand.GET_PENDING_PREFILL_TOKENS)
        scheduler._get_result.assert_any_call(
            1, SchedulerCommand.GET_PENDING_PREFILL_TOKENS)

        assert rank_tokens[0] == 30
        assert rank_tokens[1] == 15

    def test_find_best_rank_prefers_cache_when_idle(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """Cache locality wins when it lowers the resulting load."""
        mock_vllm_config.cache_config.enable_prefix_caching = True
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        mock_request = MagicMock(spec=Request)
        mock_request.num_tokens = 100

        scheduler._send_command = MagicMock()
        # Per rank the scheduler collects (cached_tokens, pending_prefill).
        scheduler._get_result = MagicMock(side_effect=[
            10,
            0,
            (0, 0),
            1000,  # rank 0: 10 cached, idle -> load 90
            25,
            0,
            (0, 0),
            1000,  # rank 1: 25 cached, idle -> load 75
        ])

        assert scheduler._find_best_rank_for_request(mock_request) == 1

    def test_find_best_rank_abandons_cache_when_rank_busy(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """A cache hit loses once the rank holding it is loaded enough.

        This is the decision pure cache affinity cannot make.
        """
        mock_vllm_config.cache_config.enable_prefix_caching = True
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        mock_request = MagicMock(spec=Request)
        mock_request.num_tokens = 1000

        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(side_effect=[
            500,
            800,
            (0, 0),
            1000,  # rank 0: 500 cached but 800 queued -> load 1300
            0,
            0,
            (0, 0),
            1000,  # rank 1: nothing cached, idle      -> load 1000
        ])

        assert scheduler._find_best_rank_for_request(mock_request) == 1

    def test_find_best_rank_without_prefix_caching(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """With caching off no rank reports cached tokens, so the rank with
        the least queued prefill wins."""
        mock_vllm_config.cache_config.enable_prefix_caching = False
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        mock_request = MagicMock(spec=Request)
        mock_request.num_tokens = 100

        scheduler._send_command = MagicMock()
        # No cache probe is issued; pending_prefill and counts are collected.
        scheduler._get_result = MagicMock(side_effect=[
            100,
            (0, 0),
            1000,  # rank 0
            50,
            (0, 0),
            1000,  # rank 1
        ])

        assert scheduler._find_best_rank_for_request(mock_request) == 1

    def test_find_best_rank_breaks_load_ties_by_inflight(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """Equal load falls back to fewest in-flight requests.

        Queued prefill does not reflect decode load, and ranks tie at zero
        queued prefill for much of a decode-heavy phase.
        """
        mock_vllm_config.cache_config.enable_prefix_caching = False
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        mock_request = MagicMock(spec=Request)
        mock_request.num_tokens = 100

        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(side_effect=[
            0,
            (7, 0),
            1000,  # rank 0: idle prefill queue, 7 in flight
            0,
            (3, 0),
            1000,  # rank 1: idle prefill queue, 3 in flight
        ])

        assert scheduler._find_best_rank_for_request(mock_request) == 1

    def test_find_best_rank_breaks_remaining_ties_by_min_output(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """Load and in-flight tied: prefer the rank whose running request is
        closest to its max_tokens, so most likely to free a slot soonest."""
        mock_vllm_config.cache_config.enable_prefix_caching = False
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        mock_request = MagicMock(spec=Request)
        mock_request.num_tokens = 100

        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(side_effect=[
            0,
            (4, 0),
            900,  # rank 0: 900 output tokens still to go
            0,
            (4, 0),
            100,  # rank 1: only 100 left, frees a slot sooner
        ])

        assert scheduler._find_best_rank_for_request(mock_request) == 1

    def test_add_request_assigns_to_best_rank(self, mock_vllm_config,
                                              mock_kv_cache_config,
                                              mock_structured_output_manager):
        """Test add_request assigns request to best rank."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        # Disable batch prefills so add_request routes immediately
        scheduler._batch_prefills = False

        mock_request = MagicMock(spec=Request)
        mock_request.request_id = "req1"
        mock_request.num_tokens = 512

        # Mock _find_best_rank_for_request to return rank 1
        scheduler._find_best_rank_for_request = MagicMock(return_value=1)
        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(return_value=None)

        scheduler.add_request(mock_request)

        # Verify request was assigned to rank 1
        assert scheduler.assigned_dp_rank["req1"] == 1

        # Verify ADD_REQUEST command was sent to rank 1
        scheduler._send_command.assert_called_with(
            1, SchedulerCommand.ADD_REQUEST, mock_request)

        # Verify we waited for completion
        scheduler._get_result.assert_called_with(1,
                                                 SchedulerCommand.ADD_REQUEST)

    def test_round_robin_routing_skips_rank_queries(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """round_robin assigns ranks cyclically without querying rank state,
        and holds the requests until they go out as one batch per rank."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)
        scheduler._routing_policy = DPScheduler.RoutingPolicy.ROUND_ROBIN
        scheduler._batch_prefills = False
        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(return_value=None)
        scheduler._find_best_rank_for_request = MagicMock(
            side_effect=AssertionError("must not query rank state"))

        requests = []
        for i in range(5):
            req = MagicMock(spec=Request)
            req.request_id = f"req-{i}"
            requests.append(req)
            scheduler.add_request(req)

        assert [scheduler.assigned_dp_rank[r.request_id]
                for r in requests] == [0, 1, 0, 1, 0]
        scheduler._send_command.assert_not_called()

        scheduler._send_unsent_requests()

        r = requests
        assert scheduler._send_command.call_args_list == [
            call(0, SchedulerCommand.ADD_REQUESTS, [r[0], r[2], r[4]]),
            call(1, SchedulerCommand.ADD_REQUESTS, [r[1], r[3]]),
        ]

    @staticmethod
    def _record_ipc(scheduler, results=None):
        """Keep the real _send_command, and log every command sent and
        every result read, in order."""
        log = []

        def pipe(rank):
            conn = MagicMock()
            conn.send_bytes.side_effect = lambda payload: log.append(
                ("send", rank, *cloudpickle.loads(payload)))
            return conn

        def get_result(rank, command=None):
            log.append(("get", rank, command))
            table = results or {}
            result = table.get((rank, command), table.get(command))
            if isinstance(result, Exception):
                raise result  # as _get_result does for a worker error
            return result

        scheduler.input_conns = [pipe(i) for i in range(scheduler.dp_size)]
        scheduler._get_result = MagicMock(side_effect=get_result)
        return log

    def test_next_command_sends_held_requests_first(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """The next command first sends the held requests, one ADD_REQUESTS
        per rank, and reads their acks. So each rank gets the same commands
        in the same order as with one ADD_REQUEST per add_request()."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)
        scheduler._routing_policy = DPScheduler.RoutingPolicy.ROUND_ROBIN
        scheduler._batch_prefills = True
        unfinished = SchedulerCommand.GET_NUM_UNFINISHED_REQUESTS
        log = self._record_ipc(scheduler, {unfinished: 0})

        r = [SimpleNamespace(request_id=f"req-{i}") for i in range(3)]
        for req in r:
            scheduler.add_request(req)  # no step yet: ranks idle, flushes
        assert scheduler._pending_new_requests == []
        assert log == []

        scheduler.get_num_unfinished_requests()  # what step() asks first

        add = SchedulerCommand.ADD_REQUESTS
        assert log == [
            ("send", 0, add, [r[0], r[2]]),
            ("send", 1, add, [r[1]]),
            ("get", 0, add),
            ("get", 1, add),
            ("send", 0, unfinished, None),
            ("send", 1, unfinished, None),
            ("get", 0, unfinished),
            ("get", 1, unfinished),
        ]

    def test_finish_held_request_adds_it_first(self, mock_vllm_config,
                                               mock_kv_cache_config,
                                               mock_structured_output_manager):
        """Aborting a held request adds it and then finishes it on its rank,
        as without holding."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)
        scheduler._routing_policy = DPScheduler.RoutingPolicy.ROUND_ROBIN
        scheduler._batch_prefills = False
        finish = SchedulerCommand.FINISH_REQUESTS
        log = self._record_ipc(scheduler, {finish: []})

        req = SimpleNamespace(request_id="req-0")
        scheduler.add_request(req)
        scheduler.finish_requests("req-0", RequestStatus.FINISHED_ABORTED)

        assert log == [
            ("send", 0, SchedulerCommand.ADD_REQUESTS, [req]),
            ("get", 0, SchedulerCommand.ADD_REQUESTS),
            ("send", 0, finish, (["req-0"], RequestStatus.FINISHED_ABORTED)),
            ("get", 0, finish),
        ]

    def test_has_request_sees_held_request(self, mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager):
        """has_request() on a held request adds it to its rank first, so the
        rank answers for it (True here) as without holding."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)
        scheduler._routing_policy = DPScheduler.RoutingPolicy.ROUND_ROBIN
        scheduler._batch_prefills = False
        has = SchedulerCommand.HAS_REQUEST
        log = self._record_ipc(scheduler, {has: True})

        req = SimpleNamespace(request_id="req-0")
        scheduler.add_request(req)

        assert scheduler.has_request("req-0") is True
        assert log == [
            ("send", 0, SchedulerCommand.ADD_REQUESTS, [req]),
            ("get", 0, SchedulerCommand.ADD_REQUESTS),
            ("send", 0, has, "req-0"),
            ("get", 0, has),
        ]
        assert not scheduler._unsent_requests
        assert scheduler.has_request("unknown") is False

    def test_failed_held_add_raises_from_next_command(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """If a rank fails to add its held requests (or is dead), every
        already-sent rank's reply is still drained before raising so surviving
        pipes stay aligned, and the requests are not held for a retry."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)
        scheduler._routing_policy = DPScheduler.RoutingPolicy.ROUND_ROBIN
        scheduler._batch_prefills = False
        add = SchedulerCommand.ADD_REQUESTS
        error = SchedulerWorkerError(0, "add failed")
        log = self._record_ipc(scheduler, {(0, add): error})

        r0 = SimpleNamespace(request_id="req-0")  # rank 0
        r1 = SimpleNamespace(request_id="req-1")  # rank 1
        scheduler.add_request(r0)
        scheduler.add_request(r1)
        with pytest.raises(SchedulerWorkerError):
            scheduler.get_num_unfinished_requests()

        assert log == [
            ("send", 0, add, [r0]),
            ("send", 1, add, [r1]),
            ("get", 0, add),
            ("get", 1, add),
        ]
        assert not scheduler._unsent_requests

        # Also check send failure on rank 1: only rank 0 (already sent) is
        # drained; rank 1 never got a message so we don't block reading it.
        log = self._record_ipc(scheduler)
        scheduler.input_conns[1].send_bytes.side_effect = BrokenPipeError()
        r2 = SimpleNamespace(request_id="req-2")  # rank 0
        r3 = SimpleNamespace(request_id="req-3")  # rank 1
        scheduler.add_request(r2)
        scheduler.add_request(r3)
        with pytest.raises(BrokenPipeError):
            scheduler.get_num_unfinished_requests()

        assert log == [("send", 0, add, [r2]), ("get", 0, add)]
        assert not scheduler._unsent_requests

    def test_least_loaded_sends_each_add_at_once(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """Only round robin holds requests. least_loaded reads rank state to
        route, so add_request() still sends each request and waits for its
        ack."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)
        scheduler._routing_policy = DPScheduler.RoutingPolicy.LEAST_LOADED
        scheduler._batch_prefills = False
        scheduler._find_best_rank_for_request = MagicMock(return_value=1)
        log = self._record_ipc(scheduler)

        req = SimpleNamespace(request_id="req-0")
        scheduler.add_request(req)

        add = SchedulerCommand.ADD_REQUEST
        assert log == [("send", 1, add, req), ("get", 1, add)]
        assert not scheduler._unsent_requests

    def _create_routing_scheduler(self, mock_vllm_config, mock_kv_cache_config,
                                  mock_structured_output_manager, ranks):
        """A DPScheduler whose ranks are `ranks` (a _FakeRanks)."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)
        atexit.unregister(scheduler._atexit_cleanup)  # no workers to kill
        ranks.attach(scheduler)
        return scheduler

    def test_flush_routes_like_per_request_picker(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """On random rank loads and flushes, routing a flush from one query
        of each rank picks the same rank for every request as the
        per-request picker, and each rank queues the same requests in the
        same order."""
        mock_vllm_config.kv_transfer_config = None
        for seed in range(150):
            rng = random.Random(seed)
            dp_size = rng.choice([2, 3, 4, 8])
            scale = rng.choice([2, 8, 1000])  # small scales tie often
            mock_vllm_config.sharding_config.total_dp_size = dp_size
            mock_vllm_config.sharding_config.model_dp_size = dp_size
            running, waiting = _random_rank_loads(rng, dp_size, scale)
            stock_ranks = _FakeRanks(copy.deepcopy(running),
                                     copy.deepcopy(waiting))
            stock = self._create_routing_scheduler(
                mock_vllm_config, mock_kv_cache_config,
                mock_structured_output_manager, stock_ranks)
            local_ranks = _FakeRanks(copy.deepcopy(running),
                                     copy.deepcopy(waiting))
            local = self._create_routing_scheduler(
                mock_vllm_config, mock_kv_cache_config,
                mock_structured_output_manager, local_ranks)

            for flush in range(rng.randint(1, 3)):
                requests = [
                    _vllm_request(f"req-{flush}-{i}",
                                  rng.randint(1, scale),
                                  max_tokens=rng.randint(1, 64),
                                  structured=rng.random() < 0.2)
                    for i in range(rng.randint(2, 3 * dp_size))
                ]
                for request in requests:
                    stock._route_and_forward_request(request)
                local._pending_new_requests = list(requests)
                local._flush_pending()

                assert local.assigned_dp_rank == stock.assigned_dp_rank, seed
                assert local_ranks.queued() == stock_ranks.queued(), seed
                assert sum(
                    1 for _, cmd in local_ranks.sent()
                    if cmd in _LOAD_QUERIES) == 3 * dp_size * (flush + 1), seed

    def test_flush_spreads_equal_requests_over_idle_ranks(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """Idle ranks tie, and ties go to the lowest rank. Each queued
        request makes its rank the busiest, so equal requests cycle through
        the ranks, as when routed one at a time."""
        mock_vllm_config.kv_transfer_config = None
        mock_vllm_config.sharding_config.total_dp_size = 4
        mock_vllm_config.sharding_config.model_dp_size = 4
        ranks = _FakeRanks([[] for _ in range(4)], [[] for _ in range(4)])
        scheduler = self._create_routing_scheduler(
            mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager, ranks)

        requests = [_vllm_request(f"req-{i}", 10) for i in range(6)]
        scheduler._pending_new_requests = list(requests)
        scheduler._flush_pending()

        assert [scheduler.assigned_dp_rank[r.request_id]
                for r in requests] == [0, 1, 2, 3, 0, 1]

    def test_flush_queries_each_rank_once(self, mock_vllm_config,
                                          mock_kv_cache_config,
                                          mock_structured_output_manager):
        """A flush sends one round of the 3 load queries to every rank, reads
        it, and then sends each rank its requests as one ADD_REQUESTS before
        reading the acks. Routed one at a time, the same requests cost a
        query round and an ADD_REQUEST round trip each."""
        dp_size = 4
        mock_vllm_config.kv_transfer_config = None
        mock_vllm_config.sharding_config.total_dp_size = dp_size
        mock_vllm_config.sharding_config.model_dp_size = dp_size
        ranks = _FakeRanks([[] for _ in range(dp_size)],
                           [[] for _ in range(dp_size)])
        scheduler = self._create_routing_scheduler(
            mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager, ranks)
        scheduler._batch_prefills = True
        # Every rank scheduled tokens in the last step, so new requests are
        # held until dp_size of them are pending.
        scheduler.cached_schedulers_output.append(
            [SimpleNamespace(total_num_scheduled_tokens=1)] * dp_size)

        requests = [_vllm_request(f"req-{i}", 10) for i in range(dp_size)]
        for request in requests[:-1]:
            scheduler.add_request(request)
        assert ranks.log == []
        scheduler.add_request(requests[-1])

        add = SchedulerCommand.ADD_REQUESTS
        queries = [("send", rank, q) for rank in range(dp_size)
                   for q in _LOAD_QUERIES]
        answers = [("get", rank, q) for rank in range(dp_size)
                   for q in _LOAD_QUERIES]
        adds = [(kind, rank, add) for kind in ("send", "get")
                for rank in range(dp_size)]
        assert ranks.log == queries + answers + adds
        # Idle ranks and equal requests: one request per rank.
        assert ranks.queued() == [[r.request_id] for r in requests]
        assert not scheduler._unsent_requests

        stock_ranks = _FakeRanks([[] for _ in range(dp_size)],
                                 [[] for _ in range(dp_size)])
        stock = self._create_routing_scheduler(mock_vllm_config,
                                               mock_kv_cache_config,
                                               mock_structured_output_manager,
                                               stock_ranks)
        for request in requests:
            stock._route_and_forward_request(request)
        assert sum(1 for _, cmd in stock_ranks.sent()
                   if cmd in _LOAD_QUERIES) == 3 * dp_size * len(requests)
        assert stock_ranks.sent().count((0, SchedulerCommand.ADD_REQUEST)) == 1
        assert stock_ranks.queued() == ranks.queued()

    def test_flush_add_failure_raises_after_every_ack(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """If a rank fails to add its requests, every rank's ack is still
        read before the error is raised, so no reply is left unread in a
        pipe, and no request is left held."""
        mock_vllm_config.kv_transfer_config = None
        ranks = _FakeRanks([[], []], [[], []])
        error = SchedulerWorkerError(0, "add failed")
        ranks.errors[(0, SchedulerCommand.ADD_REQUESTS)] = error
        scheduler = self._create_routing_scheduler(
            mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager, ranks)

        scheduler._pending_new_requests = [
            _vllm_request(f"req-{i}", 10) for i in range(4)
        ]
        with pytest.raises(SchedulerWorkerError):
            scheduler._flush_pending()

        add = SchedulerCommand.ADD_REQUESTS
        assert ranks.log[-4:] == [("send", 0, add), ("send", 1, add),
                                  ("get", 0, add), ("get", 1, add)]
        assert not any(ranks._replies)
        assert not scheduler._unsent_requests

    @pytest.mark.parametrize("case", [
        "prefix_caching", "kv_connector", "round_robin", "resumable",
        "computed_tokens", "remote_kvs", "single_request"
    ])
    def test_flush_falls_back_to_per_request_picker(
            self, case, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """Where a rank's load could change other than by the local update,
        the flush routes one request at a time with the per-request
        picker."""
        mock_vllm_config.kv_transfer_config = None
        requests = [_vllm_request(f"req-{i}", 10 + i) for i in range(3)]
        if case == "prefix_caching":
            mock_vllm_config.cache_config.enable_prefix_caching = True
        elif case == "kv_connector":
            mock_vllm_config.kv_transfer_config = MagicMock()
        elif case == "resumable":
            requests[1] = _vllm_request("req-1", 11, resumable=True)
        elif case == "computed_tokens":
            requests[1].num_computed_tokens = 4
        elif case == "remote_kvs":
            requests[1].status = RequestStatus.WAITING_FOR_REMOTE_KVS
        elif case == "single_request":
            requests = requests[:1]
        ranks = _FakeRanks([[], []], [[], []])
        scheduler = self._create_routing_scheduler(
            mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager, ranks)
        if case == "round_robin":
            scheduler._routing_policy = DPScheduler.RoutingPolicy.ROUND_ROBIN

        scheduler._pending_new_requests = list(requests)
        with patch.object(scheduler,
                          "_route_and_forward_request",
                          wraps=scheduler._route_and_forward_request
                          ) as per_request, patch.object(
                              scheduler, "_route_flush_locally") as local:
            scheduler._flush_pending()

        assert per_request.call_args_list == [call(r) for r in requests]
        local.assert_not_called()
        if case != "round_robin":  # round robin reads no rank state
            counts = [(rank, SchedulerCommand.GET_REQUEST_COUNTS)
                      for rank in range(scheduler.dp_size)]
            assert ranks.sent().count(counts[0]) == len(requests)
            assert ranks.sent().count(counts[1]) == len(requests)

    def test_shutdown_drops_held_requests(self, mock_vllm_config,
                                          mock_kv_cache_config,
                                          mock_structured_output_manager):
        """shutdown() does not send held requests, so a dead rank holding
        some cannot make it fail."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)
        scheduler._routing_policy = DPScheduler.RoutingPolicy.ROUND_ROBIN
        scheduler._batch_prefills = False
        log = self._record_ipc(scheduler)
        scheduler.add_request(SimpleNamespace(request_id="req-0"))  # rank 0
        dead, alive = MagicMock(), MagicMock()
        dead.is_alive.return_value = False
        alive.is_alive.side_effect = [True, True, False]  # send, ack, join
        scheduler.processes = [dead, alive]

        scheduler.shutdown()

        shutdown = SchedulerCommand.SHUTDOWN
        assert log == [("send", 1, shutdown, None), ("get", 1, shutdown)]

    def test_shutdown_catches_worker_error(self, mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager):
        """An unread SchedulerWorkerError on a rank's pipe must not abort
        shutdown() before joining workers and closing pipes."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)
        shutdown = SchedulerCommand.SHUTDOWN
        stale = SchedulerWorkerError(0, "unread error")
        log = self._record_ipc(scheduler, {(0, shutdown): stale})
        procs = [MagicMock(), MagicMock()]
        for p in procs:
            p.is_alive.side_effect = [True, True, False]  # send, ack, join
        scheduler.processes = procs
        scheduler.output_conns = [
            MagicMock() for _ in range(scheduler.dp_size)
        ]

        scheduler.shutdown()

        assert log == [
            ("send", 0, shutdown, None),
            ("send", 1, shutdown, None),
            ("get", 0, shutdown),
            ("get", 1, shutdown),
        ]
        for p in procs:
            p.join.assert_called_once()
        for conn in scheduler.input_conns + scheduler.output_conns:
            conn.close.assert_called_once()

    def test_worker_add_requests_adds_in_order_with_one_ack(self):
        """The worker adds every request of an ADD_REQUESTS in order and
        answers once."""
        added = []

        class _RankScheduler:

            def __init__(self, **kwargs):
                pass

            def add_request(self, request):
                added.append(request)

            def shutdown(self):
                pass

        vllm_config = MagicMock()
        vllm_config.additional_config = {}
        set_mamba_prefix_caching(vllm_config.cache_config, False)
        input_conn = MagicMock()
        batch = (SchedulerCommand.ADD_REQUESTS, ["a", "b", "c"])
        input_conn.recv_bytes.side_effect = [
            cloudpickle.dumps(batch),
            KeyboardInterrupt(),  # ends the worker loop
        ]
        output_conn = MagicMock()

        with patch("atexit._clear"), patch("os._exit", side_effect=SystemExit):
            with pytest.raises(SystemExit):
                _scheduler_worker_process(0, input_conn, output_conn,
                                          vllm_config, None, None, 16, 16,
                                          None, False, False, _RankScheduler)

        assert added == ["a", "b", "c"]
        output_conn.send_bytes.assert_called_once()
        assert cloudpickle.loads(
            output_conn.send_bytes.call_args.args[0]) is None

    def test_schedule_sends_commands_and_combines_output(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """Test schedule sends SCHEDULE command to all workers and combines output."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        # Create mock scheduler outputs
        mock_output_0 = MagicMock(spec=SchedulerOutput)
        mock_output_0.scheduled_new_reqs = []
        mock_output_0.num_scheduled_tokens = {"req1": 10}
        mock_output_0.total_num_scheduled_tokens = 10
        mock_output_0.finished_req_ids = set()
        mock_output_0.scheduled_cached_reqs = CachedRequestData(
            req_ids=[],
            new_token_ids=[],
            new_block_ids=[],
            num_computed_tokens=[],
            num_output_tokens=[],
        )
        mock_output_0.scheduled_spec_decode_tokens = {}
        mock_output_0.scheduled_encoder_inputs = {}
        mock_output_0.aux_output_connector_metadata = None

        mock_output_1 = MagicMock(spec=SchedulerOutput)
        mock_output_1.scheduled_new_reqs = []
        mock_output_1.num_scheduled_tokens = {"req2": 20}
        mock_output_1.total_num_scheduled_tokens = 20
        mock_output_1.finished_req_ids = set()
        mock_output_1.scheduled_cached_reqs = CachedRequestData(
            req_ids=[],
            new_token_ids=[],
            new_block_ids=[],
            num_computed_tokens=[],
            num_output_tokens=[],
        )
        mock_output_1.scheduled_spec_decode_tokens = {}
        mock_output_1.scheduled_encoder_inputs = {}
        mock_output_1.aux_output_connector_metadata = None

        # Mock _send_command and _collect_results_unordered
        scheduler._send_command = MagicMock()
        scheduler._collect_results_unordered = MagicMock(
            return_value=[mock_output_0, mock_output_1])

        # Setup assigned ranks
        scheduler.assigned_dp_rank = {"req1": 0, "req2": 1}

        output = scheduler.schedule()

        # Verify SCHEDULE commands were sent
        scheduler._send_command.assert_any_call(0, SchedulerCommand.SCHEDULE,
                                                ((), {}))
        scheduler._send_command.assert_any_call(1, SchedulerCommand.SCHEDULE,
                                                ((), {}))

        # Verify combined output
        assert isinstance(output, DPSchedulerOutput)
        assert output.total_num_scheduled_tokens == 30
        assert "req1" in output.num_scheduled_tokens
        assert "req2" in output.num_scheduled_tokens
        assert output.assigned_dp_rank == {"req1": 0, "req2": 1}

        # Verify new per-rank fields
        assert output.req_ids_per_rank == {0: ["req1"], 1: ["req2"]}

    def test_schedule_with_arguments(self, mock_vllm_config,
                                     mock_kv_cache_config,
                                     mock_structured_output_manager):
        """Test schedule correctly forwards args and kwargs to workers."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        mock_output_0 = MagicMock(spec=SchedulerOutput)
        mock_output_0.scheduled_new_reqs = []
        mock_output_0.num_scheduled_tokens = {}
        mock_output_0.total_num_scheduled_tokens = 0
        mock_output_0.finished_req_ids = set()
        mock_output_0.scheduled_cached_reqs = CachedRequestData(
            req_ids=[],
            new_token_ids=[],
            new_block_ids=[],
            num_computed_tokens=[],
            num_output_tokens=[],
        )
        mock_output_0.scheduled_spec_decode_tokens = {}
        mock_output_0.scheduled_encoder_inputs = {}
        mock_output_0.aux_output_connector_metadata = None

        mock_output_1 = MagicMock(spec=SchedulerOutput)
        mock_output_1.scheduled_new_reqs = []
        mock_output_1.num_scheduled_tokens = {}
        mock_output_1.total_num_scheduled_tokens = 0
        mock_output_1.finished_req_ids = set()
        mock_output_1.scheduled_cached_reqs = CachedRequestData(
            req_ids=[],
            new_token_ids=[],
            new_block_ids=[],
            num_computed_tokens=[],
            num_output_tokens=[],
        )
        mock_output_1.scheduled_spec_decode_tokens = {}
        mock_output_1.scheduled_encoder_inputs = {}
        mock_output_1.aux_output_connector_metadata = None

        scheduler._send_command = MagicMock()
        scheduler._collect_results_unordered = MagicMock(
            return_value=[mock_output_0, mock_output_1])

        scheduler.schedule(True, some_option="value")

        # Verify SCHEDULE commands were sent with the arguments forwarded
        scheduler._send_command.assert_any_call(0, SchedulerCommand.SCHEDULE,
                                                ((True, ), {
                                                    "some_option": "value"
                                                }))
        scheduler._send_command.assert_any_call(1, SchedulerCommand.SCHEDULE,
                                                ((True, ), {
                                                    "some_option": "value"
                                                }))

    def test_combine_cached_request_data(self, mock_vllm_config,
                                         mock_kv_cache_config,
                                         mock_structured_output_manager):
        """Test _combine_cached_request_data combines data from all ranks."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        # Create mock rank outputs
        output_0 = MagicMock(spec=SchedulerOutput)
        output_0.scheduled_cached_reqs = CachedRequestData(
            req_ids=["req1"],
            new_token_ids=[[1, 2, 3]],
            new_block_ids=[[10, 11]],
            num_computed_tokens=[5],
            num_output_tokens=[3],
        )

        output_1 = MagicMock(spec=SchedulerOutput)
        output_1.scheduled_cached_reqs = CachedRequestData(
            req_ids=["req2"],
            new_token_ids=[[6, 7]],
            new_block_ids=[[20, 21]],
            num_computed_tokens=[4],
            num_output_tokens=[2],
        )

        combined = scheduler._combine_cached_request_data([output_0, output_1])

        # Verify combined data
        assert combined.req_ids == ["req1", "req2"]
        assert combined.new_token_ids == [[1, 2, 3], [6, 7]]
        assert combined.num_computed_tokens == [5, 4]
        assert combined.num_output_tokens == [3, 2]

    def test_finish_requests_routes_to_workers(self, mock_vllm_config,
                                               mock_kv_cache_config,
                                               mock_structured_output_manager):
        """Test finish_requests sends FINISH_REQUESTS command to appropriate workers."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        scheduler._send_command = MagicMock()
        # Rank workers answer FINISH_REQUESTS with the (request_id,
        # client_index) pairs they actually finished; EngineCoreProc needs
        # them to send abort outputs.
        scheduler._get_result = MagicMock(
            side_effect=lambda rank, _cmd: [(f"req{rank + 1}", rank)])

        scheduler.assigned_dp_rank = {"req1": 0, "req2": 1, "req3": 0}

        # Test with list of requests
        finished = scheduler.finish_requests(["req1", "req2"],
                                             finished_status="completed")

        # Verify FINISH_REQUESTS commands were sent to correct ranks
        scheduler._send_command.assert_any_call(
            0, SchedulerCommand.FINISH_REQUESTS, (["req1"], "completed"))
        scheduler._send_command.assert_any_call(
            1, SchedulerCommand.FINISH_REQUESTS, (["req2"], "completed"))

        # And that what the ranks reported is passed back to the caller.
        assert sorted(
            (r.request_id, r.client_index) for r in finished) == [("req1", 0),
                                                                  ("req2", 1)]

    def test_get_num_unfinished_requests(self, mock_vllm_config,
                                         mock_kv_cache_config,
                                         mock_structured_output_manager):
        """Test get_num_unfinished_requests queries all workers."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(side_effect=[5, 3])

        total = scheduler.get_num_unfinished_requests()

        # Verify commands were sent
        scheduler._send_command.assert_any_call(
            0, SchedulerCommand.GET_NUM_UNFINISHED_REQUESTS)
        scheduler._send_command.assert_any_call(
            1, SchedulerCommand.GET_NUM_UNFINISHED_REQUESTS)

        assert total == 8

    def test_get_num_unfinished_requests_paused_all(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """PAUSED_ALL reports no unfinished requests, so the engine stops
        stepping instead of spinning on empty schedules (like vLLM's
        Scheduler)."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)
        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(return_value=None)
        scheduler.set_pause_state(PauseState.PAUSED_ALL)
        scheduler._pending_new_requests = [MagicMock()]
        scheduler._send_command.reset_mock()

        assert scheduler.get_num_unfinished_requests() == 0
        scheduler._send_command.assert_not_called()

    def test_get_num_unfinished_requests_paused_new(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """PAUSED_NEW excludes requests not yet dispatched to a rank."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)
        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(return_value=None)
        scheduler.set_pause_state(PauseState.PAUSED_NEW)
        scheduler._pending_new_requests = [MagicMock(), MagicMock()]

        scheduler._get_result = MagicMock(side_effect=[5, 3])
        assert scheduler.get_num_unfinished_requests() == 8

        scheduler._get_result = MagicMock(return_value=None)
        scheduler.set_pause_state(PauseState.UNPAUSED)
        scheduler._get_result = MagicMock(side_effect=[5, 3])
        assert scheduler.get_num_unfinished_requests() == 10

    def test_has_finished_requests(self, mock_vllm_config,
                                   mock_kv_cache_config,
                                   mock_structured_output_manager):
        """Test has_finished_requests checks all workers."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(side_effect=[False, True])

        result = scheduler.has_finished_requests()

        assert result is True

        # Verify commands were sent
        scheduler._send_command.assert_any_call(
            0, SchedulerCommand.HAS_FINISHED_REQUESTS)
        scheduler._send_command.assert_any_call(
            1, SchedulerCommand.HAS_FINISHED_REQUESTS)

    def test_has_request_unknown(self, mock_vllm_config, mock_kv_cache_config,
                                 mock_structured_output_manager):
        """Test has_request returns False without IPC for unknown request."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)
        scheduler._send_command = MagicMock()

        assert scheduler.has_request("unknown-req") is False
        scheduler._send_command.assert_not_called()

    def test_has_request_pending(self, mock_vllm_config, mock_kv_cache_config,
                                 mock_structured_output_manager):
        """Test has_request returns True when request is in pending buffer."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)
        scheduler._send_command = MagicMock()
        pending_req = MagicMock(spec=Request)
        pending_req.request_id = "pending-req"
        scheduler._pending_new_requests = [pending_req]

        assert scheduler.has_request("pending-req") is True
        scheduler._send_command.assert_not_called()

    def test_has_request_assigned_rank(self, mock_vllm_config,
                                       mock_kv_cache_config,
                                       mock_structured_output_manager):
        """Test has_request queries the assigned DP rank worker."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)
        scheduler.assigned_dp_rank = {"req1": 1}
        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(side_effect=[True, False])

        assert scheduler.has_request("req1") is True
        scheduler._send_command.assert_called_once_with(
            1, SchedulerCommand.HAS_REQUEST, "req1")
        scheduler._get_result.assert_called_once_with(
            1, SchedulerCommand.HAS_REQUEST)

        assert scheduler.has_request("req1") is False

    def test_get_request_counts(self, mock_vllm_config, mock_kv_cache_config,
                                mock_structured_output_manager):
        """Test get_request_counts queries all workers."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(side_effect=[(2, 1), (1, 3)])

        running, waiting = scheduler.get_request_counts()

        # Verify commands were sent
        scheduler._send_command.assert_any_call(
            0, SchedulerCommand.GET_REQUEST_COUNTS)
        scheduler._send_command.assert_any_call(
            1, SchedulerCommand.GET_REQUEST_COUNTS)

        assert running == 3
        assert waiting == 4

    def test_reset_prefix_cache(self, mock_vllm_config, mock_kv_cache_config,
                                mock_structured_output_manager):
        """Test reset_prefix_cache sends command to all workers."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(side_effect=[True, True])

        result = scheduler.reset_prefix_cache()

        # Verify commands were sent with default args
        scheduler._send_command.assert_any_call(
            0, SchedulerCommand.RESET_PREFIX_CACHE, (False, False))
        scheduler._send_command.assert_any_call(
            1, SchedulerCommand.RESET_PREFIX_CACHE, (False, False))

        assert result is True

    def test_reset_prefix_cache_with_args(self, mock_vllm_config,
                                          mock_kv_cache_config,
                                          mock_structured_output_manager):
        """Test reset_prefix_cache forwards reset_running_requests and reset_connector args."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(side_effect=[True, False])

        result = scheduler.reset_prefix_cache(reset_running_requests=True,
                                              reset_connector=True)

        # Verify commands were sent with provided args
        scheduler._send_command.assert_any_call(
            0, SchedulerCommand.RESET_PREFIX_CACHE, (True, True))
        scheduler._send_command.assert_any_call(
            1, SchedulerCommand.RESET_PREFIX_CACHE, (True, True))

        # One rank returned False, so overall result should be False
        assert result is False

    def test_reset_encoder_cache(self, mock_vllm_config, mock_kv_cache_config,
                                 mock_structured_output_manager):
        """Test reset_encoder_cache sends command to all workers."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(return_value=None)

        scheduler.reset_encoder_cache()

        # Verify commands were sent
        scheduler._send_command.assert_any_call(
            0, SchedulerCommand.RESET_ENCODER_CACHE)
        scheduler._send_command.assert_any_call(
            1, SchedulerCommand.RESET_ENCODER_CACHE)

    def test_pause_state_default(self, mock_vllm_config, mock_kv_cache_config,
                                 mock_structured_output_manager):
        """Test pause_state queries worker and defaults to UNPAUSED."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(return_value=PauseState.UNPAUSED)

        assert scheduler.pause_state == PauseState.UNPAUSED

        # Verify GET_PAUSE_STATE was sent only to rank 0
        scheduler._send_command.assert_called_once_with(
            0, SchedulerCommand.GET_PAUSE_STATE)

    def test_set_pause_state(self, mock_vllm_config, mock_kv_cache_config,
                             mock_structured_output_manager):
        """Test set_pause_state sends command to all workers."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(return_value=None)

        scheduler.set_pause_state(PauseState.PAUSED_NEW)

        # Verify SET_PAUSE_STATE was sent to all ranks
        scheduler._send_command.assert_any_call(
            0, SchedulerCommand.SET_PAUSE_STATE, PauseState.PAUSED_NEW)
        scheduler._send_command.assert_any_call(
            1, SchedulerCommand.SET_PAUSE_STATE, PauseState.PAUSED_NEW)

    def test_make_stats_aggregates_from_workers(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """Test make_stats aggregates statistics from all workers."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager,
                                           collect_stats=True)

        # Create mock stats
        stats_0 = SchedulerStats(
            num_running_reqs=3,
            num_waiting_reqs=2,
            num_skipped_waiting_reqs=1,
            num_preempted_reqs=2,
            kv_cache_usage=0.5,
            prefix_cache_stats=PrefixCacheStats(reset=False,
                                                requests=10,
                                                queries=8,
                                                hits=5),
            connector_prefix_cache_stats=PrefixCacheStats(reset=False,
                                                          requests=5,
                                                          queries=4,
                                                          hits=2),
            spec_decoding_stats=None,
            kv_connector_stats=None,
            perf_stats=PerfStats(num_flops_per_gpu=600,
                                 num_read_bytes_per_gpu=80,
                                 num_write_bytes_per_gpu=40),
        )

        stats_1 = SchedulerStats(
            num_running_reqs=4,
            num_waiting_reqs=1,
            num_skipped_waiting_reqs=3,
            num_preempted_reqs=1,
            kv_cache_usage=0.7,
            prefix_cache_stats=PrefixCacheStats(reset=False,
                                                requests=15,
                                                queries=12,
                                                hits=8),
            connector_prefix_cache_stats=PrefixCacheStats(reset=False,
                                                          requests=6,
                                                          queries=5,
                                                          hits=3),
            spec_decoding_stats=None,
            kv_connector_stats=None,
            perf_stats=PerfStats(num_flops_per_gpu=400,
                                 num_read_bytes_per_gpu=40,
                                 num_write_bytes_per_gpu=20),
        )

        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(side_effect=[stats_0, stats_1])

        combined_stats = scheduler.make_stats()

        # Verify commands were sent
        scheduler._send_command.assert_any_call(0, SchedulerCommand.MAKE_STATS,
                                                (None, None))
        scheduler._send_command.assert_any_call(1, SchedulerCommand.MAKE_STATS,
                                                (None, None))

        assert combined_stats.num_running_reqs == 7
        assert combined_stats.num_waiting_reqs == 3
        assert combined_stats.num_skipped_waiting_reqs == 4
        assert combined_stats.num_preempted_reqs == 3
        assert combined_stats.kv_cache_usage == 0.6
        assert combined_stats.perf_stats == PerfStats(
            num_flops_per_gpu=500,
            num_read_bytes_per_gpu=60,
            num_write_bytes_per_gpu=30,
        )

    def test_combine_scheduler_stats_perf_stats_pure_dp_attn_dp_and_idle(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """Test _combine_scheduler_stats perf_stats for pure DP, Attention DP, and idle ranks."""
        # Pure DP (data_parallelism=2, attn_dp=1): averages across 2 replicas.
        mock_vllm_config.sharding_config.total_dp_size = 2
        mock_vllm_config.sharding_config.model_dp_size = 2
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager,
                                           collect_stats=True)

        stats_0 = SchedulerStats(
            num_running_reqs=2,
            kv_cache_usage=0.4,
            perf_stats=PerfStats(num_flops_per_gpu=600,
                                 num_read_bytes_per_gpu=80,
                                 num_write_bytes_per_gpu=40),
        )
        stats_1 = SchedulerStats(
            num_running_reqs=1,
            kv_cache_usage=0.2,
            perf_stats=PerfStats(num_flops_per_gpu=400,
                                 num_read_bytes_per_gpu=40,
                                 num_write_bytes_per_gpu=20),
        )
        combined = scheduler._combine_scheduler_stats([stats_0, stats_1])
        assert combined.perf_stats == PerfStats(
            num_flops_per_gpu=500,
            num_read_bytes_per_gpu=60,
            num_write_bytes_per_gpu=30,
        )

        # Idle rank (perf_stats=None) contributes 0 to replica average.
        idle = SchedulerStats(num_running_reqs=0,
                              kv_cache_usage=0.0,
                              perf_stats=None)
        combined_idle = scheduler._combine_scheduler_stats([stats_0, idle])
        assert combined_idle.perf_stats == PerfStats(
            num_flops_per_gpu=300,
            num_read_bytes_per_gpu=40,
            num_write_bytes_per_gpu=20,
        )

        # All-None perf_stats stays None.
        combined_none = scheduler._combine_scheduler_stats([idle, idle])
        assert combined_none.perf_stats is None

        # Attention DP without per-step rank_outputs (or with MFU disabled):
        # _combine_perf_stats() returns None rather than overcounting HBM
        # weight reads across Attention DP ranks.
        mock_vllm_config.sharding_config.total_dp_size = 2
        mock_vllm_config.sharding_config.model_dp_size = 1
        mock_vllm_config.observability_config.enable_mfu_metrics = False
        attn_dp_scheduler = self._create_scheduler(
            mock_vllm_config,
            mock_kv_cache_config,
            mock_structured_output_manager,
            collect_stats=True)
        assert attn_dp_scheduler._combine_perf_stats([stats_0,
                                                      stats_1]) is None
        combined_attn_dp = attn_dp_scheduler._combine_scheduler_stats(
            [stats_0, stats_1])
        assert combined_attn_dp.perf_stats is None
        attn_dp_scheduler._send_command = MagicMock()
        attn_dp_scheduler._get_result = MagicMock(
            side_effect=[stats_0, stats_1])
        assert attn_dp_scheduler.make_stats().perf_stats is None

    def test_combine_scheduler_stats_perf_stats_debug_stats_and_logging(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager, monkeypatch):
        """Test debug_stats aggregation works with PerfMetricsLogging under VLLM_DEBUG_MFU_METRICS=1."""
        import vllm.envs as vllm_envs
        from vllm.v1.metrics.perf import PerfMetricsLogging

        mock_vllm_config.sharding_config.total_dp_size = 2
        mock_vllm_config.sharding_config.model_dp_size = 2
        mock_vllm_config.parallel_config = MagicMock(pipeline_parallel_size=1)
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager,
                                           collect_stats=True)

        ds_0 = DebugPerfStats(
            calc_duration=0.002,
            num_prefill_requests=1,
            num_decode_requests=3,
            context_breakdown={"prefill_num_tokens": 16, "decode_num_tokens": 3},
            num_flops_per_gpu_breakdown={"attn.qk": 400, "ffn.up": 200},
            num_read_bytes_per_gpu_breakdown={"attn.kv": 80},
            num_write_bytes_per_gpu_breakdown={"attn.kv": 40},
        )
        ds_1 = DebugPerfStats(
            calc_duration=0.003,
            num_prefill_requests=2,
            num_decode_requests=1,
            context_breakdown={"prefill_num_tokens": 24, "decode_num_tokens": 1},
            num_flops_per_gpu_breakdown={"attn.qk": 200, "ffn.up": 200},
            num_read_bytes_per_gpu_breakdown={"attn.kv": 40},
            num_write_bytes_per_gpu_breakdown={"attn.kv": 20},
        )
        stats_0 = SchedulerStats(
            num_running_reqs=4,
            kv_cache_usage=0.4,
            perf_stats=PerfStats(600, 80, 40, debug_stats=ds_0),
        )
        stats_1 = SchedulerStats(
            num_running_reqs=3,
            kv_cache_usage=0.2,
            perf_stats=PerfStats(400, 40, 20, debug_stats=ds_1),
        )
        combined = scheduler._combine_scheduler_stats([stats_0, stats_1])
        assert combined.perf_stats is not None
        assert combined.perf_stats.debug_stats == DebugPerfStats(
            calc_duration=pytest.approx(0.005),
            num_prefill_requests=3,
            num_decode_requests=4,
            context_breakdown={"prefill_num_tokens": 40, "decode_num_tokens": 4},
            num_flops_per_gpu_breakdown={"attn.qk": 300, "ffn.up": 200},
            num_read_bytes_per_gpu_breakdown={"attn.kv": 60},
            num_write_bytes_per_gpu_breakdown={"attn.kv": 30},
        )

        # Must not hit AssertionError in PerfMetricsLogging.observe() when
        # VLLM_DEBUG_MFU_METRICS=True.
        monkeypatch.setattr(vllm_envs, "VLLM_DEBUG_MFU_METRICS", True)
        perf_logger = PerfMetricsLogging(mock_vllm_config)
        assert perf_logger.debug_logging is not None
        perf_logger.observe(combined.perf_stats)
        assert perf_logger.total_num_flops_per_gpu == 500
        assert perf_logger.debug_logging.total_num_prefill_requests == 3
        assert perf_logger.debug_logging.total_num_decode_requests == 4
        assert perf_logger.debug_logging.total_num_flops_per_gpu_breakdown == {
            "attn.qk": 300,
            "ffn.up": 200,
        }

    def test_combine_scheduler_stats_preemptions_and_iteration_records(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """Test _combine_scheduler_stats sums preemptions and iteration_records."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager,
                                           collect_stats=True)
        rec_0 = SchedulerIterationDetails(
            iteration_index=1,
            num_ctx_requests=1,
            num_ctx_tokens=16,
            num_generation_requests=0,
            num_generation_tokens=0,
        )
        stats_0 = SchedulerStats(
            num_running_reqs=1,
            num_waiting_reqs=0,
            num_skipped_waiting_reqs=2,
            num_preempted_reqs=3,
            kv_cache_usage=0.2,
            iteration_records=[rec_0],
        )
        stats_1 = SchedulerStats(
            num_running_reqs=2,
            num_waiting_reqs=1,
            num_skipped_waiting_reqs=1,
            num_preempted_reqs=4,
            kv_cache_usage=0.4,
            iteration_records=[],
        )

        combined = scheduler._combine_scheduler_stats([stats_0, stats_1])
        assert combined.num_skipped_waiting_reqs == 3
        assert combined.num_preempted_reqs == 7
        assert combined.iteration_records == [rec_0]

        sched_out = MagicMock(spec=DPSchedulerOutput)
        sched_out.req_ids_per_rank = {0: ["r0"], 1: ["r1"]}
        global_out = ModelRunnerOutput(
            req_ids=["r0", "r1"],
            sampled_token_ids=[[10], [20]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=None,
            iteration_records=[rec_0],
        )
        rank_outs = scheduler._split_model_output_by_rank(
            sched_out, global_out)
        assert rank_outs[0].iteration_records == [rec_0]
        assert rank_outs[1].iteration_records == []

    def test_combine_scheduler_stats_spec_decoding_verified_tokens(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """Test _combine_scheduler_stats sums verified and accepted tokens."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager,
                                           collect_stats=True)

        spec_0 = SpecDecodingStats.new(3)
        spec_0.num_drafts = 2
        spec_0.num_draft_tokens = 6
        spec_0.num_verified_tokens = 5
        spec_0.num_accepted_tokens = 4
        spec_0.num_verified_tokens_per_pos = [2, 2, 1]
        spec_0.num_accepted_tokens_per_pos = [2, 1, 1]

        spec_1 = SpecDecodingStats.new(3)
        spec_1.num_drafts = 3
        spec_1.num_draft_tokens = 9
        spec_1.num_verified_tokens = 8
        spec_1.num_accepted_tokens = 6
        spec_1.num_verified_tokens_per_pos = [3, 3, 2]
        spec_1.num_accepted_tokens_per_pos = [3, 2, 1]

        stats_0 = SchedulerStats(num_running_reqs=1,
                                 num_waiting_reqs=0,
                                 kv_cache_usage=0.2,
                                 spec_decoding_stats=spec_0)
        stats_1 = SchedulerStats(num_running_reqs=1,
                                 num_waiting_reqs=0,
                                 kv_cache_usage=0.4,
                                 spec_decoding_stats=spec_1)

        combined_stats = scheduler._combine_scheduler_stats([stats_0, stats_1])
        combined_spec = combined_stats.spec_decoding_stats
        assert combined_spec is not None
        assert combined_spec.num_drafts == 5
        assert combined_spec.num_draft_tokens == 15
        assert combined_spec.num_verified_tokens == 13
        assert combined_spec.num_accepted_tokens == 10
        assert combined_spec.num_verified_tokens_per_pos == [5, 5, 3]
        assert combined_spec.num_accepted_tokens_per_pos == [5, 3, 2]

    def test_make_stats_returns_none_when_disabled(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """Test make_stats returns None when logging disabled."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager,
                                           collect_stats=False)

        stats = scheduler.make_stats()
        assert stats is None

    def test_log_dp_rank_balance(self, mock_vllm_config, mock_kv_cache_config,
                                 mock_structured_output_manager):
        """Test _log_dp_rank_balance logs rank breakdown and respects log interval."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager,
                                           collect_stats=True)

        stats_0 = SchedulerStats(num_running_reqs=2,
                                 num_waiting_reqs=1,
                                 kv_cache_usage=0.2)
        stats_1 = SchedulerStats(num_running_reqs=4,
                                 num_waiting_reqs=0,
                                 kv_cache_usage=0.6)

        with patch(
                "tpu_inference.core.sched.dp_scheduler.logger") as mock_logger:
            # First call should log info because running reqs > 0
            scheduler._log_dp_rank_balance([stats_0, stats_1], 6, 1)
            mock_logger.info.assert_called_once()
            args = mock_logger.info.call_args[0]
            assert "[DP Rank Balance]" in args[0]
            assert args[1] == [2, 4]
            assert args[2] == 6
            assert args[3] == 2
            assert args[4] == 4
            assert args[5] == [1, 0]
            assert args[6] == 1
            assert args[7] == "20.0%, 60.0%"

            mock_logger.reset_mock()
            # Immediate second call within interval should be throttled
            scheduler._log_dp_rank_balance([stats_0, stats_1], 6, 1)
            mock_logger.info.assert_not_called()

    def test_update_draft_token_ids(self, mock_vllm_config,
                                    mock_kv_cache_config,
                                    mock_structured_output_manager):
        """Test update_draft_token_ids routes to correct workers."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(return_value=None)

        scheduler.assigned_dp_rank = {"req1": 0, "req2": 1, "req3": 0}

        draft_token_ids = MagicMock()
        draft_token_ids.req_ids = ["req1", "req2", "req3"]
        draft_token_ids.draft_token_ids = [
            [101, 102, 103],
            [201, 202],
            [301, 302, 303, 304],
        ]

        scheduler.update_draft_token_ids(draft_token_ids)

        # Verify commands were sent to both workers (rank 0 and rank 1)
        assert scheduler._send_command.call_count == 2
        # Verify the command type for each call
        for c in scheduler._send_command.call_args_list:
            assert c[0][1] == SchedulerCommand.UPDATE_DRAFT_TOKEN_IDS

    def test_combine_scheduler_outputs_max_tokens(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """Test _combine_scheduler_outputs calculates max_num_scheduled_tokens_per_dp_rank."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        # Mock SchedulerOutput for two DP ranks
        # Rank 0 has 10 tokens, Rank 1 has 20 tokens
        output_0 = MagicMock(spec=SchedulerOutput)
        output_0.num_scheduled_tokens = {"req1": 10}
        output_0.total_num_scheduled_tokens = 10
        output_0.scheduled_new_reqs = []
        output_0.scheduled_spec_decode_tokens = {}
        output_0.scheduled_encoder_inputs = {}
        output_0.finished_req_ids = set()
        output_0.scheduled_cached_reqs = MagicMock(spec=CachedRequestData)
        output_0.scheduled_cached_reqs.req_ids = ["req1"]
        output_0.scheduled_cached_reqs.new_token_ids = [[1, 2]]
        output_0.scheduled_cached_reqs.new_block_ids = [None]
        output_0.scheduled_cached_reqs.num_computed_tokens = [10]
        output_0.scheduled_cached_reqs.num_output_tokens = [1]

        output_1 = MagicMock(spec=SchedulerOutput)
        output_1.num_scheduled_tokens = {"req2": 20}
        output_1.total_num_scheduled_tokens = 20
        output_1.scheduled_new_reqs = []
        output_1.scheduled_spec_decode_tokens = {}
        output_1.scheduled_encoder_inputs = {}
        output_1.finished_req_ids = set()
        output_1.scheduled_cached_reqs = MagicMock(spec=CachedRequestData)
        output_1.scheduled_cached_reqs.req_ids = ["req2"]
        output_1.scheduled_cached_reqs.new_token_ids = [[3, 4]]
        output_1.scheduled_cached_reqs.new_block_ids = [None]
        output_1.scheduled_cached_reqs.num_computed_tokens = [20]
        output_1.scheduled_cached_reqs.num_output_tokens = [2]

        scheduler.assigned_dp_rank = {"req1": 0, "req2": 1}

        # Test structured output flag propagation
        output_0.has_structured_output_requests = True
        output_0.pending_structured_output_tokens = False
        output_1.has_structured_output_requests = False
        output_1.pending_structured_output_tokens = True

        output_0.aux_output_connector_metadata = AuxOutputConnectorMetadata(
            generation=1,
            requests={"req1": 9},
            block_hashes={},
            finished_requests=("old0", ))
        output_1.aux_output_connector_metadata = AuxOutputConnectorMetadata(
            generation=1,
            requests={"req2": 19},
            block_hashes={},
            finished_requests=("old1", ))

        # One rank preempted a request; the other left the field at its
        # SchedulerOutput default of None.
        output_0.preempted_req_ids = {"req_p"}
        output_1.preempted_req_ids = None

        combined = scheduler._combine_scheduler_outputs([output_0, output_1])

        assert combined.total_num_scheduled_tokens == 30
        assert combined.preempted_req_ids == {"req_p"}

        # Verify new per-rank fields and structured output propagation
        assert combined.req_ids_per_rank == {0: ["req1"], 1: ["req2"]}
        assert combined.has_structured_output_requests is True
        assert combined.pending_structured_output_tokens is True

        aux_meta = combined.aux_output_connector_metadata
        assert aux_meta.generation == 1
        assert aux_meta.requests == {"req1": 9, "req2": 19}
        assert aux_meta.finished_requests == ("old0", "old1")

    def test_split_model_output_by_rank(self, mock_vllm_config,
                                        mock_kv_cache_config,
                                        mock_structured_output_manager):
        """Test _split_model_output_by_rank correctly splits outputs using scheduler_output."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        scheduler.assigned_dp_rank = {"req1": 0, "req2": 1, "req3": 0}

        scheduler_output = DPSchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData(
                req_ids=[],
                new_token_ids=[],
                new_block_ids=[],
                num_computed_tokens=[],
                num_output_tokens=[],
            ),
            num_scheduled_tokens={
                "req1": 5,
                "req2": 10,
                "req3": 3
            },
            total_num_scheduled_tokens=18,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=set(),
            assigned_dp_rank={
                "req1": 0,
                "req2": 1,
                "req3": 0
            },
            max_num_scheduled_tokens_per_dp_rank=10,
            req_ids_per_rank={
                0: ["req1", "req3"],
                1: ["req2"]
            },
        )

        model_runner_output = ModelRunnerOutput(
            req_ids=["req1", "req2", "req3"],
            sampled_token_ids=[[42], [99], [77]],
            logprobs=None,
            prompt_logprobs_dict={"req2": MagicMock()},
            pooler_output=None,
            num_nans_in_logits=None,
            kv_connector_output=MagicMock(),
            aux_output_connector_output={
                "req1": AuxRequestOutput(0, np.zeros((5, 2, 2))),
                "req2": AuxRequestOutput(4, np.zeros((1, 2, 2))),
            },
        )

        outputs = scheduler._split_model_output_by_rank(
            scheduler_output, model_runner_output)

        assert len(outputs) == 2

        # Rank 0 should have req1, req3
        assert outputs[0].req_ids == ["req1", "req3"]
        assert outputs[0].sampled_token_ids == [[42], [77]]
        # req3 emitted no routed experts this step.
        assert outputs[0].aux_output_connector_output == {
            "req1": model_runner_output.aux_output_connector_output["req1"]
        }

        # Rank 1 should have req2
        assert outputs[1].req_ids == ["req2"]
        assert outputs[1].sampled_token_ids == [[99]]
        assert "req2" in outputs[1].prompt_logprobs_dict
        assert outputs[1].aux_output_connector_output == {
            "req2": model_runner_output.aux_output_connector_output["req2"]
        }

    def test_split_model_output_by_rank_with_logprobs(
            self, mock_vllm_config, mock_kv_cache_config,
            mock_structured_output_manager):
        """Test _split_model_output_by_rank correctly slices logprobs."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        scheduler.assigned_dp_rank = {"req1": 0, "req2": 1}

        scheduler_output = DPSchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData(
                req_ids=[],
                new_token_ids=[],
                new_block_ids=[],
                num_computed_tokens=[],
                num_output_tokens=[],
            ),
            num_scheduled_tokens={
                "req1": 5,
                "req2": 10
            },
            total_num_scheduled_tokens=15,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=set(),
            assigned_dp_rank={
                "req1": 0,
                "req2": 1
            },
            max_num_scheduled_tokens_per_dp_rank=10,
            req_ids_per_rank={
                0: ["req1"],
                1: ["req2"]
            },
        )

        # Create logprobs without cu_num_generated_tokens (direct indexing)
        logprobs = LogprobsLists(
            logprob_token_ids=np.array([[10, 20], [30, 40]]),
            logprobs=np.array([[0.1, 0.2], [0.3, 0.4]]),
            sampled_token_ranks=np.array([1, 2]),
            cu_num_generated_tokens=None,
        )

        model_runner_output = ModelRunnerOutput(
            req_ids=["req1", "req2"],
            sampled_token_ids=[[42], [99]],
            logprobs=logprobs,
            prompt_logprobs_dict={},
            pooler_output=None,
            num_nans_in_logits=None,
            kv_connector_output=None,
        )

        outputs = scheduler._split_model_output_by_rank(
            scheduler_output, model_runner_output)

        # Rank 0 (req1 at global index 0)
        assert outputs[0].logprobs is not None
        np.testing.assert_array_equal(outputs[0].logprobs.logprob_token_ids,
                                      np.array([[10, 20]]))
        np.testing.assert_array_equal(outputs[0].logprobs.sampled_token_ranks,
                                      np.array([1]))

        # Rank 1 (req2 at global index 1)
        assert outputs[1].logprobs is not None
        np.testing.assert_array_equal(outputs[1].logprobs.logprob_token_ids,
                                      np.array([[30, 40]]))
        np.testing.assert_array_equal(outputs[1].logprobs.sampled_token_ranks,
                                      np.array([2]))

    def test_slice_logprobs_without_cumulative(self, mock_vllm_config,
                                               mock_kv_cache_config,
                                               mock_structured_output_manager):
        """Test _slice_logprobs with direct indexing (no cu_num_generated_tokens)."""
        logprobs = LogprobsLists(
            logprob_token_ids=np.array([[10, 20], [30, 40], [50, 60]]),
            logprobs=np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
            sampled_token_ranks=np.array([1, 2, 3]),
            cu_num_generated_tokens=None,
        )

        sliced = DPScheduler._slice_logprobs(logprobs, [0, 2])

        np.testing.assert_array_equal(sliced.logprob_token_ids,
                                      np.array([[10, 20], [50, 60]]))
        np.testing.assert_array_equal(sliced.logprobs,
                                      np.array([[0.1, 0.2], [0.5, 0.6]]))
        np.testing.assert_array_equal(sliced.sampled_token_ranks,
                                      np.array([1, 3]))
        assert sliced.cu_num_generated_tokens is None

    def test_slice_logprobs_with_cumulative(self, mock_vllm_config,
                                            mock_kv_cache_config,
                                            mock_structured_output_manager):
        """Test _slice_logprobs with variable-length cu_num_generated_tokens."""
        # req0 has 2 tokens, req1 has 3 tokens, req2 has 1 token
        logprobs = LogprobsLists(
            logprob_token_ids=np.array([[10, 20], [11, 21], [30, 40], [31, 41],
                                        [32, 42], [50, 60]]),
            logprobs=np.array([[0.1, 0.2], [0.11, 0.21], [0.3, 0.4],
                               [0.31, 0.41], [0.32, 0.42], [0.5, 0.6]]),
            sampled_token_ranks=np.array([1, 2, 3, 4, 5, 6]),
            cu_num_generated_tokens=[0, 2, 5],
        )

        # Select req0 and req2 (skip req1)
        sliced = DPScheduler._slice_logprobs(logprobs, [0, 2])

        # req0: rows 0-1, req2: rows 5-5 (last element)
        np.testing.assert_array_equal(sliced.logprob_token_ids,
                                      np.array([[10, 20], [11, 21], [50, 60]]))
        np.testing.assert_array_equal(sliced.sampled_token_ranks,
                                      np.array([1, 2, 6]))
        assert sliced.cu_num_generated_tokens == [0, 2, 3]

    def test_shutdown(self, mock_vllm_config, mock_kv_cache_config,
                      mock_structured_output_manager):
        """Test shutdown sends SHUTDOWN command to all workers."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)

        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(return_value=None)

        mock_process_0 = MagicMock()
        mock_process_1 = MagicMock()
        mock_process_0.is_alive = MagicMock(return_value=True)
        mock_process_1.is_alive = MagicMock(return_value=True)
        scheduler.processes = [mock_process_0, mock_process_1]

        scheduler.shutdown()

        # Verify SHUTDOWN commands were sent
        scheduler._send_command.assert_any_call(0, SchedulerCommand.SHUTDOWN)
        scheduler._send_command.assert_any_call(1, SchedulerCommand.SHUTDOWN)

        # Verify processes were joined
        mock_process_0.join.assert_called()
        mock_process_1.join.assert_called()

    def test_get_grammar_bitmask_skips_fan_out_without_structured_output(
        self,
        mock_vllm_config,
        mock_kv_cache_config,
        mock_structured_output_manager,
    ):
        """No rank has structured-output requests: None without rank IPC."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)
        scheduler.cached_schedulers_output.append([
            SimpleNamespace(has_structured_output_requests=False)
            for _ in range(2)
        ])
        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock()

        assert scheduler.get_grammar_bitmask(MagicMock()) is None
        scheduler._send_command.assert_not_called()
        scheduler._get_result.assert_not_called()

    def test_get_grammar_bitmask_fans_out_with_structured_output(
        self,
        mock_vllm_config,
        mock_kv_cache_config,
        mock_structured_output_manager,
    ):
        """One rank has structured-output requests: every rank is asked and
        the bitmasks are concatenated in rank order."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)
        # An older step without structured output must not matter: only the
        # most recent cached outputs are checked, as the ranks do.
        scheduler.cached_schedulers_output.append([
            SimpleNamespace(has_structured_output_requests=False)
            for _ in range(2)
        ])
        scheduler.cached_schedulers_output.append([
            SimpleNamespace(has_structured_output_requests=False),
            SimpleNamespace(has_structured_output_requests=True),
        ])
        bitmask0 = torch.ones((1, 4), dtype=torch.int32)
        bitmask1 = torch.zeros((2, 4), dtype=torch.int32)
        scheduler._send_command = MagicMock()
        scheduler._get_result = MagicMock(side_effect=[
            GrammarOutput(["a"], bitmask0),
            GrammarOutput(["b", "c"], bitmask1),
        ])

        result = scheduler.get_grammar_bitmask(MagicMock())

        assert scheduler._send_command.call_args_list == [
            call(0, SchedulerCommand.GET_GRAMMAR_BITMASK),
            call(1, SchedulerCommand.GET_GRAMMAR_BITMASK),
        ]
        assert result.structured_output_request_ids == ["a", "b", "c"]
        assert torch.equal(result.grammar_bitmask,
                           torch.cat([bitmask0, bitmask1], dim=0))

    def test_get_grammar_bitmask_without_cached_outputs(
        self,
        mock_vllm_config,
        mock_kv_cache_config,
        mock_structured_output_manager,
    ):
        """Before the first schedule() there is nothing to ask the ranks."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)
        scheduler._send_command = MagicMock()
        assert scheduler.get_grammar_bitmask(MagicMock()) is None
        scheduler._send_command.assert_not_called()

    def test_update_from_output_num_scheduled_tokens_not_overwritten_for_prefill(
        self,
        mock_vllm_config,
        mock_kv_cache_config,
        mock_structured_output_manager,
    ):
        """Test update_from_output preserves prefill num_scheduled_tokens."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)
        scheduler_output = MagicMock(spec=DPSchedulerOutput)
        scheduler_output.num_scheduled_tokens = {"req1": 100}
        scheduler_output.req_ids_per_rank = {0: ["req1"], 1: []}
        scheduler_output.finished_req_ids = []
        scheduler_output.scheduled_cached_reqs = MagicMock(
            req_ids=[], num_output_tokens=[])

        scheduler.cached_schedulers_output.append(scheduler_output)

        model_runner_output = ModelRunnerOutput(
            req_ids=["req1"],
            sampled_token_ids=[[42]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=None,
            num_nans_in_logits=None,
            kv_connector_output=None,
        )

        with patch.object(scheduler, '_send_command'):
            with patch.object(scheduler,
                              '_collect_results_unordered',
                              return_value={
                                  0: {},
                                  1: {}
                              }):
                scheduler.update_from_output(scheduler_output,
                                             model_runner_output)

        # num_scheduled_tokens should remain 100 for prefill, not overwritten with len(sampled_token_ids) == 1
        assert scheduler_output.num_scheduled_tokens["req1"] == 100

    def test_update_from_output_merges_ranks_packed_logprobs(
        self,
        mock_vllm_config,
        mock_kv_cache_config,
        mock_structured_output_manager,
    ):
        """The combined output for a client carries every rank's sample
        logprobs, aligned with the combined outputs."""
        scheduler = self._create_scheduler(mock_vllm_config,
                                           mock_kv_cache_config,
                                           mock_structured_output_manager)
        scheduler_output = MagicMock(spec=DPSchedulerOutput)
        scheduler_output.num_scheduled_tokens = {"a": 1, "b": 1, "c": 1}
        scheduler_output.req_ids_per_rank = {0: ["a"], 1: ["b", "c"]}
        scheduler_output.finished_req_ids = []
        scheduler_output.scheduled_cached_reqs = MagicMock(
            req_ids=[], num_output_tokens=[])
        scheduler.cached_schedulers_output.append(scheduler_output)

        model_runner_output = ModelRunnerOutput(
            req_ids=["a", "b", "c"],
            sampled_token_ids=[[1], [2], [3]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=None,
            num_nans_in_logits=None,
            kv_connector_output=None,
        )

        def batch(token_ids, starts):
            ids = np.array(token_ids).reshape(-1, 1)
            return LogprobsLists(ids, ids.astype(np.float32),
                                 np.zeros(len(token_ids), np.int64), starts)

        # Both ranks answer client 0. Rank 0's output "a" has one row; rank
        # 1's "b" has two (spec decode) and "c" one.
        rank_results = {
            0: {
                0:
                EngineCoreOutputs(outputs=["a"],
                                  packed_logprobs=batch([10], [0]))
            },
            1: {
                0:
                EngineCoreOutputs(outputs=["b", "c"],
                                  packed_logprobs=batch([20, 21, 30], [0, 2]))
            },
        }
        with patch.object(scheduler, '_send_command'):
            with patch.object(scheduler,
                              '_collect_results_unordered',
                              return_value=rank_results):
                result = scheduler.update_from_output(scheduler_output,
                                                      model_runner_output)

        combined = result[0]
        assert combined.outputs == ["a", "b", "c"]
        assert combined.packed_logprobs is not None
        for output_idx, rows in enumerate([[10], [20, 21], [30]]):
            sliced = combined.packed_logprobs.slice_request(output_idx)
            np.testing.assert_array_equal(sliced.logprob_token_ids[:, 0], rows)

    def test_init_detaches_unpicklable_compiled_state_during_worker_spawn(
        self,
        mock_kv_cache_config,
        mock_structured_output_manager,
    ):
        """Test that unpicklable compiled state is detached during Process spawn and restored after."""
        import gc
        import pickle
        import threading
        import types

        unpicklable_attn = threading.Lock()
        unpicklable_slice = threading.Lock()
        moe_layer_names = ["model.layers.0.mlp.experts"]

        vllm_config = types.SimpleNamespace(
            sharding_config=types.SimpleNamespace(total_dp_size=2,
                                                  model_dp_size=2),
            scheduler_config=types.SimpleNamespace(
                _original_scheduler_cls=Scheduler,
                max_num_seqs=8,
                max_num_batched_tokens=1024,
                async_scheduling=False,
            ),
            cache_config=types.SimpleNamespace(
                enable_prefix_caching=False,
                prefix_caching_hash_algo="sha256",
                mamba_num_blocks=None,
            ),
            compilation_config=types.SimpleNamespace(
                static_forward_context={"layer_0": unpicklable_attn},
                static_all_moe_layers=list(moe_layer_names),
            ),
            device_config=types.SimpleNamespace(slice=unpicklable_slice),
        )

        with pytest.raises(TypeError):
            pickle.dumps(vllm_config)

        observed_during_spawn = []

        def inspect_process(*args, **kwargs):
            spawn_vllm_config = kwargs["kwargs"]["vllm_config"]
            # The full vllm_config payload must be picklable while detached during worker spawn,
            # with static_all_moe_layers (list[str]) kept intact.
            pickle.dumps(spawn_vllm_config)
            observed_during_spawn.append((
                dict(spawn_vllm_config.compilation_config.
                     static_forward_context),
                list(spawn_vllm_config.compilation_config.static_all_moe_layers
                     ),
                spawn_vllm_config.device_config.slice,
            ))
            proc = MagicMock()
            proc.start.side_effect = lambda: pickle.dumps(spawn_vllm_config)
            return proc

        with patch(
                'tpu_inference.core.sched.dp_scheduler._scheduler_worker_process'
        ):
            with patch('multiprocessing.get_context') as mock_get_context:
                mock_ctx = _make_mock_mp_context()
                mock_ctx.Process.side_effect = inspect_process
                mock_get_context.return_value = mock_ctx

                DPScheduler(
                    vllm_config=vllm_config,
                    kv_cache_config=mock_kv_cache_config,
                    structured_output_manager=mock_structured_output_manager,
                    block_size=16,
                    collect_stats=False,
                )

        assert observed_during_spawn == [
            ({}, moe_layer_names, None),
            ({}, moe_layer_names, None),
        ]
        assert vllm_config.compilation_config.static_forward_context == {
            "layer_0": unpicklable_attn
        }
        assert (vllm_config.compilation_config.static_all_moe_layers ==
                moe_layer_names)
        assert vllm_config.device_config.slice is unpicklable_slice
        with pytest.raises(TypeError):
            pickle.dumps(vllm_config)
        assert gc.isenabled()

    def test_init_restores_unpicklable_state_and_gc_on_spawn_error(
        self,
        mock_vllm_config,
        mock_kv_cache_config,
        mock_structured_output_manager,
    ):
        """Test that unpicklable compiled state and gc are restored if Process spawn raises."""
        import gc
        import threading

        unpicklable_attn = threading.Lock()
        unpicklable_slice = threading.Lock()

        mock_vllm_config.compilation_config = MagicMock()
        mock_vllm_config.compilation_config.static_forward_context = {
            "layer_0": unpicklable_attn
        }
        mock_vllm_config.device_config = MagicMock()
        mock_vllm_config.device_config.slice = unpicklable_slice

        with patch(
                'tpu_inference.core.sched.dp_scheduler._scheduler_worker_process'
        ):
            with patch('multiprocessing.get_context') as mock_get_context:
                mock_ctx = _make_mock_mp_context()
                mock_ctx.Process.side_effect = RuntimeError("spawn failed")
                mock_get_context.return_value = mock_ctx

                with pytest.raises(RuntimeError, match="spawn failed"):
                    DPScheduler(
                        vllm_config=mock_vllm_config,
                        kv_cache_config=mock_kv_cache_config,
                        structured_output_manager=
                        mock_structured_output_manager,
                        block_size=16,
                        collect_stats=False,
                    )

        assert mock_vllm_config.compilation_config.static_forward_context == {
            "layer_0": unpicklable_attn
        }
        assert mock_vllm_config.device_config.slice is unpicklable_slice
        assert gc.isenabled()

    def test_init_fork_passes_worker_kwargs(
        self,
        mock_vllm_config,
        mock_kv_cache_config,
        mock_structured_output_manager,
    ):
        """Test that forked workers (under Pathways) get keyword args."""

        with patch(
                'tpu_inference.core.sched.dp_scheduler._scheduler_worker_process'
        ) as mock_worker:
            with patch('multiprocessing.get_context') as mock_get_context:
                mock_ctx = _make_mock_mp_context()
                mock_get_context.return_value = mock_ctx

                DPScheduler(
                    vllm_config=mock_vllm_config,
                    kv_cache_config=mock_kv_cache_config,
                    structured_output_manager=mock_structured_output_manager,
                    block_size=16,
                    collect_stats=False,
                )

        mock_get_context.assert_called_once_with("fork")
        assert mock_ctx.Process.call_count == 2
        for rank, process_call in enumerate(mock_ctx.Process.call_args_list):
            assert process_call.kwargs["target"] is mock_worker
            args = process_call.kwargs["args"]
            assert len(args) == 3
            assert args[0] == rank
            worker_kwargs = process_call.kwargs["kwargs"]
            assert set(worker_kwargs) == {
                "vllm_config",
                "kv_cache_config",
                "structured_output_manager",
                "block_size",
                "hash_block_size",
                "mm_registry",
                "include_finished_set",
                "collect_stats",
                "original_scheduler_cls",
            }
            assert worker_kwargs["vllm_config"] is mock_vllm_config
            assert (worker_kwargs["structured_output_manager"]
                    is mock_structured_output_manager)
            assert worker_kwargs["block_size"] == 16

    def test_init_spawns_workers_by_default(
        self,
        monkeypatch,
        mock_structured_output_manager,
    ):
        """Test that workers are spawned by default, with their args sent as
        cloudpickle bytes."""
        monkeypatch.setattr(dp_scheduler_module, "_resolve_start_method",
                            _resolve_start_method)
        monkeypatch.delenv("JAX_PLATFORMS", raising=False)
        monkeypatch.setattr(kv_cache_utils,
                            "NONE_HASH",
                            b"parent-none-hash",
                            raising=False)

        unpicklable_attn = threading.Lock()
        vllm_config = types.SimpleNamespace(
            sharding_config=types.SimpleNamespace(total_dp_size=2,
                                                  model_dp_size=2),
            scheduler_config=types.SimpleNamespace(
                _original_scheduler_cls=Scheduler,
                max_num_seqs=8,
                max_num_batched_tokens=1024,
                async_scheduling=False,
            ),
            cache_config=types.SimpleNamespace(
                enable_prefix_caching=False,
                prefix_caching_hash_algo="sha256",
                mamba_num_blocks=None,
            ),
            compilation_config=types.SimpleNamespace(
                static_forward_context={"layer_0": unpicklable_attn}),
            device_config=types.SimpleNamespace(slice=None),
        )
        kv_cache_config = types.SimpleNamespace(num_blocks=100)

        with patch('multiprocessing.get_context') as mock_get_context:
            mock_ctx = _make_mock_mp_context()
            mock_get_context.return_value = mock_ctx

            DPScheduler(
                vllm_config=vllm_config,
                kv_cache_config=kv_cache_config,
                # A MagicMock cannot be pickled, so this also checks that
                # the manager is never part of the payload.
                structured_output_manager=mock_structured_output_manager,
                block_size=16,
                mm_registry="mm_registry",
                collect_stats=True,
            )

        mock_get_context.assert_called_once_with("spawn")
        assert mock_ctx.Process.call_count == 2
        for rank, process_call in enumerate(mock_ctx.Process.call_args_list):
            assert (process_call.kwargs["target"]
                    is _scheduler_worker_trampoline)
            args = process_call.kwargs["args"]
            assert len(args) == 4
            assert args[0] == rank
            assert isinstance(args[3], bytes)

            worker_kwargs, none_hash_state = cloudpickle.loads(args[3])
            assert set(worker_kwargs) == {
                "vllm_config", "kv_cache_config", "block_size",
                "hash_block_size", "mm_registry", "include_finished_set",
                "collect_stats", "original_scheduler_cls"
            }
            assert worker_kwargs["kv_cache_config"].num_blocks == 50
            assert worker_kwargs["block_size"] == 16
            assert worker_kwargs["hash_block_size"] == 16
            assert worker_kwargs["mm_registry"] == "mm_registry"
            assert worker_kwargs["include_finished_set"] is False
            assert worker_kwargs["collect_stats"] is True
            assert worker_kwargs["original_scheduler_cls"] is Scheduler
            # Unpicklable compiled state is detached while pickling.
            assert (worker_kwargs["vllm_config"].compilation_config.
                    static_forward_context == {})
            assert none_hash_state["NONE_HASH"] == b"parent-none-hash"

        assert vllm_config.compilation_config.static_forward_context == {
            "layer_0": unpicklable_attn
        }


class TestResolveStartMethod:

    @pytest.mark.parametrize("jax_platforms, expected", [
        (None, "spawn"),
        ("", "spawn"),
        ("tpu", "spawn"),
        ("proxy", "fork"),
        ("cpu,proxy", "fork"),
    ])
    def test_resolve_start_method(self, monkeypatch, jax_platforms, expected):
        """Workers are spawned, except under Pathways."""
        if jax_platforms is None:
            monkeypatch.delenv("JAX_PLATFORMS", raising=False)
        else:
            monkeypatch.setenv("JAX_PLATFORMS", jax_platforms)
        assert _resolve_start_method() == expected

    def test_ignores_vllm_worker_multiproc_method(self, monkeypatch):
        """vLLM's own start method setting does not apply to these
        workers."""
        monkeypatch.delenv("JAX_PLATFORMS", raising=False)
        monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "fork")
        assert _resolve_start_method() == "spawn"


class TestSchedulerWorkerTrampoline:
    """Test the entry point of spawned scheduler worker processes."""

    def test_trampoline_unpacks_payload_and_rebuilds_manager(
            self, monkeypatch):
        """Test that the trampoline restores worker args and NONE_HASH."""
        monkeypatch.setattr(kv_cache_utils,
                            "NONE_HASH",
                            b"child-none-hash",
                            raising=False)
        vllm_config = types.SimpleNamespace(name="vllm_config")
        worker_kwargs = dict(
            vllm_config=vllm_config,
            kv_cache_config=types.SimpleNamespace(num_blocks=50),
            block_size=16,
            hash_block_size=32,
            mm_registry="mm_registry",
            include_finished_set=False,
            collect_stats=True,
            original_scheduler_cls=Scheduler,
        )
        payload = cloudpickle.dumps((worker_kwargs, {
            "NONE_HASH": b"parent-none-hash"
        }))
        input_conn, output_conn = MagicMock(), MagicMock()
        calls = []
        real_loads = cloudpickle.loads

        def recording_loads(data):
            calls.append("unpickle")
            return real_loads(data)

        def record_start_method(method, force):
            calls.append(("start_method", method, force))

        dp = 'tpu_inference.core.sched.dp_scheduler'
        worker_patch = patch(f'{dp}._scheduler_worker_process')
        manager_patch = patch(f'{dp}.StructuredOutputManager')
        plugins_patch = patch(f'{dp}.load_general_plugins',
                              side_effect=lambda: calls.append("plugins"))
        loads_patch = patch(f'{dp}.cloudpickle.loads',
                            side_effect=recording_loads)
        start_method_patch = patch(f'{dp}.multiprocessing.set_start_method',
                                   side_effect=record_start_method)
        with worker_patch as mock_worker, manager_patch as mock_manager_cls, \
                plugins_patch, loads_patch, start_method_patch:
            _scheduler_worker_trampoline(1, input_conn, output_conn, payload)

        # The platform default start method is restored first, then plugins
        # are loaded, and only then is the config unpickled.
        assert calls == [("start_method", None, True), "plugins", "unpickle"]

        mock_manager_cls.assert_called_once()
        (rebuilt_from, ) = mock_manager_cls.call_args.args
        assert rebuilt_from.name == "vllm_config"

        mock_worker.assert_called_once()
        assert mock_worker.call_args.args == (1, input_conn, output_conn)
        called_kwargs = mock_worker.call_args.kwargs
        assert (called_kwargs["structured_output_manager"]
                is mock_manager_cls.return_value)
        # The manager is built from the same config the scheduler gets.
        assert called_kwargs["vllm_config"] is rebuilt_from
        assert called_kwargs["kv_cache_config"].num_blocks == 50
        assert called_kwargs["hash_block_size"] == 32
        assert called_kwargs["collect_stats"] is True
        assert called_kwargs["original_scheduler_cls"] is Scheduler

        assert kv_cache_utils.NONE_HASH == b"parent-none-hash"


class TestUpdateVllmConfigForDPScheduler:
    """Test the update_vllm_config_for_dp_scheduler function."""

    def test_update_config_with_dp_size_greater_than_one(self):
        """Test Config is updated when DP size > 1."""
        mock_config = MagicMock()
        mock_config.sharding_config.total_dp_size = 2
        mock_config.scheduler_config._original_scheduler_cls = None
        mock_config.scheduler_config.scheduler_cls = "vllm.v1.core.sched.scheduler.Scheduler"
        mock_config.scheduler_config.async_scheduling = False

        update_vllm_config_for_dp_scheduler(mock_config)

        # Verify config was updated
        assert mock_config.scheduler_config._original_scheduler_cls == Scheduler
        assert mock_config.scheduler_config.scheduler_cls == DPScheduler

    def test_update_config_with_dp_size_one(self):
        """Test that config is NOT updated when DP size == 1."""
        mock_config = MagicMock()
        mock_config.sharding_config.total_dp_size = 1
        original_scheduler_cls = "vllm.v1.core.sched.scheduler.Scheduler"
        mock_config.scheduler_config.scheduler_cls = original_scheduler_cls

        update_vllm_config_for_dp_scheduler(mock_config)

        # Verify config was NOT changed
        assert mock_config.scheduler_config.scheduler_cls == original_scheduler_cls


class TestGetMaxCacheHitLength:
    """PROBE_COMPUTED_BLOCKS must follow the same prefix-cache bound as vLLM's
    Scheduler. Newer vLLM exposes Request.get_max_cache_hit_length(); older
    vLLM only had the Request.skip_reading_prefix_cache flag."""

    def test_real_request_matches_upstream(self):
        from vllm.sampling_params import SamplingParams
        req = Request(request_id="r",
                      prompt_token_ids=list(range(10)),
                      sampling_params=SamplingParams(max_tokens=4),
                      pooling_params=None,
                      block_hasher=None)
        if hasattr(req, "get_max_cache_hit_length"):
            assert _get_max_cache_hit_length(req) == \
                req.get_max_cache_hit_length()
        # Last token is always recomputed.
        assert _get_max_cache_hit_length(req) == 9

    def test_skip_reading_prefix_cache_disables_hit(self):
        from vllm.sampling_params import SamplingParams
        req = Request(request_id="r",
                      prompt_token_ids=list(range(10)),
                      sampling_params=SamplingParams(
                          max_tokens=4, skip_reading_prefix_cache=True),
                      pooling_params=None,
                      block_hasher=None)
        assert _get_max_cache_hit_length(req) == 0

    def test_legacy_request_without_new_api(self):
        legacy = MagicMock(spec=["num_tokens", "skip_reading_prefix_cache"])
        legacy.num_tokens = 10
        legacy.skip_reading_prefix_cache = False
        assert _get_max_cache_hit_length(legacy) == 9
        legacy.skip_reading_prefix_cache = True
        assert _get_max_cache_hit_length(legacy) == 0


def _rank_scheduler_cls(base, running=(), connector=None):
    """vLLM's `base` scheduler class, holding only the state that
    add_request and the DP worker's load queries use, and the given running
    requests. If add_request starts to use other state, the worker answers
    the ADD with an error and the tests below fail: re-check what
    DPScheduler._route_flush_locally() assumes about it."""

    class _RankScheduler(base):

        def __init__(self, **kwargs):
            self.requests = {r.request_id: r for r in running}
            self.running = list(running)
            self.waiting = create_request_queue(SchedulingPolicy.FCFS)
            self.kv_holding_waiting = create_request_queue(
                SchedulingPolicy.FCFS)
            self.async_kv_waiting = create_request_queue(SchedulingPolicy.FCFS)
            self.deferred_waiting = set()
            self.connector = connector
            self.ec_connector = None
            self.scheduler_config = SimpleNamespace(
                max_num_inflight_kv_loads=1, max_async_kv_loads_per_step=None)
            self.spec_decode_metrics_level = "none"
            self.collect_stats = False

    return _RankScheduler


def _run_rank_worker(scheduler_cls, commands):
    """Run the DP worker loop on `commands`; return its replies in order."""
    vllm_config = MagicMock()
    vllm_config.additional_config = {}
    set_mamba_prefix_caching(vllm_config.cache_config, False)
    input_conn = MagicMock()
    input_conn.recv_bytes.side_effect = [
        cloudpickle.dumps(c) for c in commands
    ] + [KeyboardInterrupt()]  # ends the worker loop
    output_conn = MagicMock()
    with patch("atexit._clear"), patch("os._exit", side_effect=SystemExit):
        with pytest.raises(SystemExit):
            _scheduler_worker_process(0, input_conn, output_conn, vllm_config,
                                      None, None, 16, 16, None, False, False,
                                      scheduler_cls)
    return [
        cloudpickle.loads(c.args[0])
        for c in output_conn.send_bytes.call_args_list
    ]


def _loads_after_each_add(scheduler_cls, requests):
    """The worker's load query answers first, then after each request is
    added."""
    commands = [(q, None) for q in _LOAD_QUERIES]
    for request in requests:
        commands += [(SchedulerCommand.ADD_REQUEST, request)]
        commands += [(q, None) for q in _LOAD_QUERIES]
    replies = _run_rank_worker(scheduler_cls, commands)
    loads = [tuple(replies[:3])]
    for i in range(len(requests)):
        ack = replies[3 + 4 * i]
        assert ack is None, ack  # not a SchedulerWorkerError
        loads.append(tuple(replies[4 + 4 * i:7 + 4 * i]))
    return loads


def _running_request(request_id, num_prompt_tokens, num_computed_tokens,
                     max_tokens, num_output_tokens):
    request = _vllm_request(request_id, num_prompt_tokens, max_tokens)
    request.status = RequestStatus.RUNNING
    request.num_computed_tokens = num_computed_tokens
    request.append_output_token_ids([1] * num_output_tokens)
    return request


class TestLocalLoadUpdateMatchesVllm:
    """What DPScheduler._route_flush_locally() assumes about the installed
    vLLM: the worker's load query answers change, with each new request
    added, only by the request's prompt tokens and one waiting request, and
    the requests it leaves to the per-request picker change them otherwise.
    """

    @pytest.mark.parametrize("base", [Scheduler, AsyncScheduler])
    def test_add_request_changes_loads_as_modelled(self, base):
        # One running request still prefilling, one decoding.
        running = (_running_request("prefilling", 300, 256, 50, 0),
                   _running_request("decoding", 20, 25, 30, 6))
        requests = [
            _vllm_request("short", 7, max_tokens=3),
            _vllm_request("json", 40, max_tokens=900, structured=True),
            _vllm_request("long", 129, max_tokens=1),
        ]
        assert requests[1].status == (
            RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR)
        assert all(DPScheduler._queued_in_waiting(r) for r in requests)

        loads = _loads_after_each_add(_rank_scheduler_cls(base, running),
                                      requests)

        assert loads[0] == (300 - 256, (2, 0), 30 - 6)
        for request, before, after in zip(requests, loads, loads[1:]):
            pending, (num_running, num_waiting), min_remaining = before
            assert after == (pending + request.num_prompt_tokens,
                             (num_running, num_waiting + 1), min_remaining)

    @pytest.mark.parametrize(
        "case", ["computed_tokens", "remote_kvs", "resumable", "kv_connector"])
    def test_loads_change_otherwise_where_flush_falls_back(self, case):
        """The requests and configs the flush leaves to the per-request
        picker are those the rank's add_request does not queue in
        `waiting`."""
        connector = None
        request = _vllm_request("req", 12)
        requests = [request]
        if case == "computed_tokens":
            request.num_computed_tokens = 4
        elif case == "remote_kvs":
            request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        elif case == "resumable":
            # The next input chunk of a session started in the same flush.
            first = _vllm_request("req", 12, resumable=True)
            request = _vllm_request("req", 5, resumable=True)
            requests = [first, request]
        elif case == "kv_connector":
            connector = MagicMock()  # may_load_async(): truthy
        if case == "kv_connector":
            # Excluded by config (kv_transfer_config), not per request.
            assert DPScheduler._queued_in_waiting(request)
        else:
            assert not DPScheduler._queued_in_waiting(request)

        loads = _loads_after_each_add(
            _rank_scheduler_cls(Scheduler, connector=connector), requests)

        # Adding `request` leaves every answer unchanged, while the local
        # update would add its prompt and one waiting request.
        assert loads[-1] == loads[-2]


class TestMergePackedLogprobs:
    """DPScheduler.update_from_output merges the ranks' packed_logprobs."""

    @staticmethod
    def _batch(num_rows, starts, base):
        # Row r holds token id base + r so rows can be traced after merging.
        ids = np.arange(base, base + num_rows).reshape(-1, 1)
        return LogprobsLists(ids,
                             ids.astype(np.float32) / 10,
                             np.arange(base, base + num_rows), starts)

    @staticmethod
    def _engine_output(num_outputs, packed_logprobs):
        return SimpleNamespace(outputs=[object()] * num_outputs,
                               packed_logprobs=packed_logprobs)

    def test_no_rank_has_logprobs(self):
        merge = dp_scheduler_module._merge_packed_logprobs
        assert merge(
            [self._engine_output(2, None),
             self._engine_output(1, None)]) is None

    def test_offsets_each_rank_by_rows_already_merged(self):
        merge = dp_scheduler_module._merge_packed_logprobs
        # Rank 0: two outputs, one row each. Rank 1 has no logprobs. Rank 2:
        # three outputs; the first has two rows (spec decode), the second
        # none.
        rank0 = self._batch(2, [0, 1], base=100)
        rank2 = self._batch(3, [0, 2, 2], base=200)
        merged = merge([
            self._engine_output(2, rank0),
            self._engine_output(1, None),
            self._engine_output(3, rank2),
        ])

        assert merged.cu_num_generated_tokens == [0, 1, 2, 2, 4, 4]
        np.testing.assert_array_equal(merged.logprob_token_ids[:, 0],
                                      [100, 101, 200, 201, 202])
        np.testing.assert_array_equal(merged.sampled_token_ranks,
                                      [100, 101, 200, 201, 202])
        # Each merged output reads back exactly its rank's rows.
        expected_rows = [[100], [101], [], [200, 201], [], [202]]
        for output_idx, rows in enumerate(expected_rows):
            sliced = merged.slice_request(output_idx)
            np.testing.assert_array_equal(sliced.logprob_token_ids[:, 0], rows)
            np.testing.assert_allclose(sliced.logprobs[:, 0],
                                       np.array(rows, np.float32) / 10)


class TestAttentionDPPerfStats:
    """Tests exact Attention DP PerfStats in DPScheduler using unmodified vLLM."""

    @staticmethod
    def _make_config(
        *,
        tp_total: int = 4,
        total_dp_size: int = 2,
        model_dp_size: int = 1,
        expert_size: int = 1,
        attn_dp_expert_size: int = 1,
        enable_ep: bool = False,
        num_experts: int = 0,
        num_experts_per_tok: int = 0,
    ):
        from types import SimpleNamespace
        import torch
        from transformers import PretrainedConfig
        from vllm.config import ParallelConfig

        hf_kwargs = dict(
            architectures=["Qwen3ForCausalLM"],
            model_type="qwen3",
            hidden_size=1024,
            intermediate_size=3072,
            num_hidden_layers=28,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
            vocab_size=151936,
            max_position_embeddings=32768,
        )
        if num_experts > 0:
            hf_kwargs.update(
                num_experts=num_experts,
                num_experts_per_tok=num_experts_per_tok,
                moe_intermediate_size=1024,
                decoder_sparse_step=1,
            )
        hf_config = PretrainedConfig(**hf_kwargs)
        model_config = SimpleNamespace(
            hf_config=hf_config,
            hf_text_config=hf_config,
            dtype=torch.bfloat16,
            quantization=None,
            max_model_len=4096,
            get_head_size=lambda: 128,
            get_hidden_size=lambda: 1024,
            get_total_num_kv_heads=lambda: 8,
            get_vocab_size=lambda: 151936,
            get_num_experts=lambda: num_experts,
            get_num_experts_per_tok=lambda: num_experts_per_tok,
            get_sliding_window=lambda: None,
            is_deepseek_mla=False,
        )
        sharding_config = SimpleNamespace(
            total_dp_size=total_dp_size,
            model_dp_size=model_dp_size,
            attn_dp_size=total_dp_size // max(1, model_dp_size * attn_dp_expert_size),
            attn_dp_expert_size=attn_dp_expert_size,
            expert_size=expert_size,
            tp_size=tp_total // max(1, total_dp_size // model_dp_size),
        )
        parallel_config = ParallelConfig(
            pipeline_parallel_size=1,
            tensor_parallel_size=tp_total,
            data_parallel_size=1,
            enable_expert_parallel=enable_ep,
        )
        cfg = MagicMock()
        cfg.model_config = model_config
        cfg.cache_config = SimpleNamespace(
            cache_dtype="auto",
            block_size=16,
            enable_prefix_caching=False,
            prefix_caching_hash_algo="sha256",
            mamba_num_blocks=None,
        )
        cfg.compilation_config = SimpleNamespace(static_forward_context={})
        cfg.device_config = SimpleNamespace(slice=None)
        cfg.parallel_config = parallel_config
        cfg.sharding_config = sharding_config
        cfg.observability_config = SimpleNamespace(enable_mfu_metrics=True)
        cfg.scheduler_config = SimpleNamespace(
            _original_scheduler_cls=Scheduler,
            max_num_seqs=32,
            max_num_batched_tokens=2048,
            async_scheduling=False,
            is_multimodal_model=False,
        )
        cfg.speculative_config = None
        cfg.quant_config = None
        return cfg

    @staticmethod
    def _make_rank_output(
        *,
        prefills: list[tuple[str, int, int]] = (),
        decodes: list[tuple[str, int, int]] = (),
    ) -> SchedulerOutput:
        from types import SimpleNamespace
        new_reqs = [
            SimpleNamespace(req_id=rid, num_computed_tokens=computed)
            for rid, _, computed in prefills
        ]
        cached_req_ids = [rid for rid, _, _ in decodes]
        cached_computed = [computed for _, _, computed in decodes]
        num_scheduled = {rid: ntok for rid, ntok, _ in prefills}
        for rid, ntok, _ in decodes:
            num_scheduled[rid] = ntok
        cached = CachedRequestData(
            req_ids=cached_req_ids,
            new_token_ids=[],
            new_block_ids=[],
            num_computed_tokens=cached_computed,
            num_output_tokens=[1] * len(decodes),
        )
        return SimpleNamespace(
            scheduled_new_reqs=new_reqs,
            scheduled_cached_reqs=cached,
            num_scheduled_tokens=num_scheduled,
            total_num_scheduled_tokens=sum(num_scheduled.values()),
        )

    def _create_scheduler(self, vllm_cfg):
        kv_cfg = MagicMock(spec=KVCacheConfig)
        kv_cfg.num_blocks = 100
        kv_cfg.kv_cache_groups = []
        mock_ctx = _make_mock_mp_context()
        with patch("tpu_inference.core.sched.dp_scheduler._scheduler_worker_process"), \
             patch("multiprocessing.get_context", return_value=mock_ctx), \
             patch("atexit.register"):
            return DPScheduler(
                vllm_config=vllm_cfg,
                kv_cache_config=kv_cfg,
                structured_output_manager=MagicMock(),
                block_size=16,
                collect_stats=True,
            )

    def test_dense_attention_dp_exact_vs_naive(self):
        from vllm.v1.metrics.perf import ExecutionContext, ModelMetrics
        vllm_cfg = self._make_config(tp_total=4, total_dp_size=2, model_dp_size=1)
        sched = self._create_scheduler(vllm_cfg)
        assert sched._attn_dp_perf_metrics is not None

        out0 = self._make_rank_output(
            decodes=[(f"r0_{i}", 1, 47) for i in range(8)])
        out1 = self._make_rank_output(
            decodes=[(f"r1_{i}", 1, 47) for i in range(8)])
        stats = [SchedulerStats(num_running_reqs=8, kv_cache_usage=0.2)] * 2
        combined = sched._combine_scheduler_stats(stats,
                                                  rank_outputs=[out0, out1])
        assert combined.perf_stats is not None

        # Reference ground truth via unmodified ModelMetrics.
        mm = ModelMetrics(vllm_cfg)
        ctx0 = ExecutionContext()
        ctx1 = ExecutionContext()
        ctx_merged = ExecutionContext()
        for _ in range(8):
            ctx0.add(1, 48, False)
            ctx1.add(1, 48, False)
            ctx_merged.add(1, 48, False)
            ctx_merged.add(1, 48, False)
        exp_f = exp_r = exp_w = 0
        for m in mm.metrics:
            if m.component_type() == "attn":
                exp_f += m.get_num_flops(ctx0, True) + m.get_num_flops(ctx1, True)
                exp_r += m.get_read_bytes(ctx0, True) + m.get_read_bytes(ctx1, True)
                exp_w += m.get_write_bytes(ctx0, True) + m.get_write_bytes(ctx1, True)
            else:
                exp_f += m.get_num_flops(ctx_merged, True)
                exp_r += m.get_read_bytes(ctx_merged, True)
                exp_w += m.get_write_bytes(ctx_merged, True)

        assert combined.perf_stats == PerfStats(exp_f, exp_r, exp_w)
        # Strictly avoids naive sum // model_dp weight overcounting.
        naive_read = mm.get_read_bytes(ctx0, True) + mm.get_read_bytes(ctx1, True)
        assert combined.perf_stats.num_read_bytes_per_gpu < naive_read
        # Without rank_outputs (e.g. make_stats()), returns None cleanly.
        assert sched._combine_perf_stats(stats) is None

    def test_attention_dp_debug_stats_with_perf_logging(self, monkeypatch):
        import vllm.envs as vllm_envs
        from vllm.v1.metrics.perf import PerfMetricsLogging

        vllm_cfg = self._make_config(tp_total=4, total_dp_size=2, model_dp_size=1)
        sched = self._create_scheduler(vllm_cfg)
        out0 = self._make_rank_output(decodes=[("r0", 1, 47)])
        out1 = self._make_rank_output(decodes=[("r1", 1, 47)])
        stats = [SchedulerStats(num_running_reqs=1, kv_cache_usage=0.1)] * 2

        monkeypatch.setattr(vllm_envs, "VLLM_DEBUG_MFU_METRICS", True)
        combined = sched._combine_scheduler_stats(stats,
                                                  rank_outputs=[out0, out1])
        assert combined.perf_stats is not None
        assert combined.perf_stats.debug_stats is not None
        perf_logger = PerfMetricsLogging(vllm_cfg)
        perf_logger.observe(combined.perf_stats)
        assert perf_logger.debug_logging.total_num_decode_requests == 2
        assert sum(
            perf_logger.debug_logging.total_num_flops_per_gpu_breakdown.values()
        ) == combined.perf_stats.num_flops_per_gpu

    def test_attention_dp_uneven_loads_and_all_idle(self):
        from vllm.v1.metrics.perf import ExecutionContext, ModelMetrics
        vllm_cfg = self._make_config(tp_total=4, total_dp_size=2, model_dp_size=1)
        sched = self._create_scheduler(vllm_cfg)

        mixed_r0 = self._make_rank_output(
            prefills=[("p0", 16, 0)],
            decodes=[("d0", 1, 47)],
        )
        idle_r1 = self._make_rank_output()
        stats = [
            SchedulerStats(num_running_reqs=2, kv_cache_usage=0.2),
            SchedulerStats(num_running_reqs=0, kv_cache_usage=0.0),
        ]
        res = sched._combine_scheduler_stats(stats,
                                             rank_outputs=[mixed_r0, idle_r1])
        mm = ModelMetrics(vllm_cfg)
        ctx0 = ExecutionContext()
        ctx0.add(16, 16, True)
        ctx0.add(1, 48, False)
        empty = ExecutionContext()
        exp_f = exp_r = exp_w = 0
        for m in mm.metrics:
            ctxs = (ctx0, empty) if m.component_type() == "attn" else (ctx0, )
            for c in ctxs:
                exp_f += m.get_num_flops(c, True)
                exp_r += m.get_read_bytes(c, True)
                exp_w += m.get_write_bytes(c, True)
        assert res.perf_stats == PerfStats(exp_f, exp_r, exp_w)

        # All ranks idle -> None.
        res_idle = sched._combine_scheduler_stats(
            stats, rank_outputs=[idle_r1, idle_r1])
        assert res_idle.perf_stats is None

    def test_hybrid_model_dp_and_attention_dp(self):
        # model_dp=2, attn_dp=2 -> total_dp=4 (replica 0: ranks 0-1, replica 1: ranks 2-3).
        vllm_cfg = self._make_config(tp_total=4, total_dp_size=4, model_dp_size=2)
        sched = self._create_scheduler(vllm_cfg)
        assert sched._attn_dp_perf_metrics is not None

        active = self._make_rank_output(decodes=[("d", 1, 31)])
        idle = self._make_rank_output()
        stats = [SchedulerStats(num_running_reqs=1, kv_cache_usage=0.1)] * 4

        both_active = sched._combine_scheduler_stats(
            stats, rank_outputs=[active, active, active, active]).perf_stats
        one_replica_idle = sched._combine_scheduler_stats(
            stats, rank_outputs=[active, active, idle, idle]).perf_stats
        assert both_active is not None
        assert one_replica_idle is not None
        assert one_replica_idle.num_flops_per_gpu == both_active.num_flops_per_gpu // 2
        assert one_replica_idle.num_read_bytes_per_gpu == both_active.num_read_bytes_per_gpu // 2
        assert one_replica_idle.num_write_bytes_per_gpu == both_active.num_write_bytes_per_gpu // 2

    @pytest.mark.parametrize("ep_kwargs", [
        dict(expert_size=2),
        dict(attn_dp_expert_size=2),
        dict(enable_ep=True),
    ])
    def test_attention_dp_moe_ep_guarded_returns_none(self, ep_kwargs):
        vllm_cfg = self._make_config(
            tp_total=4,
            total_dp_size=2,
            model_dp_size=1,
            num_experts=8,
            num_experts_per_tok=2,
            **ep_kwargs,
        )
        sched = self._create_scheduler(vllm_cfg)
        assert sched._attn_dp_perf_metrics is None
        out = self._make_rank_output(decodes=[("d", 1, 31)])
        stats = [SchedulerStats(num_running_reqs=1, kv_cache_usage=0.1)] * 2
        assert sched._combine_scheduler_stats(
            stats, rank_outputs=[out, out]).perf_stats is None

    def test_attention_dp_pure_tp_moe_supported(self):
        vllm_cfg = self._make_config(
            tp_total=4,
            total_dp_size=2,
            model_dp_size=1,
            expert_size=1,
            attn_dp_expert_size=1,
            enable_ep=False,
            num_experts=8,
            num_experts_per_tok=2,
        )
        sched = self._create_scheduler(vllm_cfg)
        assert sched._attn_dp_perf_metrics is not None
        out0 = self._make_rank_output(decodes=[("d0", 1, 31)])
        out1 = self._make_rank_output(decodes=[("d1", 1, 31)])
        stats = [SchedulerStats(num_running_reqs=1, kv_cache_usage=0.1)] * 2
        res = sched._combine_scheduler_stats(stats, rank_outputs=[out0, out1])
        assert res.perf_stats is not None
        assert res.perf_stats.num_flops_per_gpu > 0
        assert res.perf_stats.num_read_bytes_per_gpu > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
