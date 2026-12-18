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
import gc
import multiprocessing
import multiprocessing.reduction
import os
import signal
from collections import defaultdict, deque
from dataclasses import dataclass, fields
from enum import Enum
from multiprocessing import Process
from multiprocessing.connection import Connection, wait
from time import time
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import cloudpickle
import numpy as np
import torch
from vllm import envs as vllm_envs
from vllm.config import VllmConfig
from vllm.distributed.aux_output_connector.connector import \
    AuxOutputConnectorMetadata
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry
from vllm.plugins import load_general_plugins
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
from vllm.v1.core.sched.output import (CachedRequestData, GrammarOutput,
                                       SchedulerOutput)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.metrics.perf import (DebugPerfStats, ExecutionContext, ModelMetrics,
                                  PerfStats)
from vllm.v1.metrics.stats import PrefixCacheStats, SchedulerStats
from vllm.v1.outputs import DraftTokenIds, LogprobsLists, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.spec_decode.metrics import SpecDecodingStats
from vllm.v1.structured_output import StructuredOutputManager

from tpu_inference import envs
from tpu_inference.core.mamba_prefix_caching import \
    mamba_prefix_caching_enabled
from tpu_inference.logger import init_logger
from tpu_inference.utils import time_function

logger = init_logger(__name__)


def _get_max_cache_hit_length(request: Request) -> int:
    """Longest prefix-cache hit this request may read, in tokens (0 = none).

    Mirrors what vLLM's Scheduler hands to KVCacheManager.get_computed_blocks.
    Newer vLLM folds `skip_reading_prefix_cache` and the prompt-logprobs lower
    bound into `Request.get_max_cache_hit_length()` (via
    `prefix_cache_hit_limit`); older vLLM exposed a bare
    `Request.skip_reading_prefix_cache` flag.
    """
    get_max = getattr(request, "get_max_cache_hit_length", None)
    if get_max is not None:
        return get_max()
    if getattr(request, "skip_reading_prefix_cache", False):
        return 0
    # The last token is always recomputed to produce logits.
    return request.num_tokens - 1


class SchedulerCommand(Enum):
    """Enum for scheduler worker process commands."""
    ADD_REQUEST = "add_request"
    ADD_REQUESTS = "add_requests"
    SCHEDULE = "schedule"
    FINISH_REQUESTS = "finish_requests"
    UPDATE_DRAFT_TOKEN_IDS = "update_draft_token_ids"
    UPDATE_FROM_OUTPUT = "update_from_output"
    GET_GRAMMAR_BITMASK = "get_grammar_bitmask"
    MAKE_STATS = "make_stats"
    RESET_PREFIX_CACHE = "reset_prefix_cache"
    GET_NUM_UNFINISHED_REQUESTS = "get_num_unfinished_requests"
    HAS_FINISHED_REQUESTS = "has_finished_requests"
    HAS_REQUEST = "has_request"
    GET_REQUEST_COUNTS = "get_request_counts"
    GET_TOKEN_COUNT = "get_token_count"
    GET_PENDING_PREFILL_TOKENS = "get_pending_prefill_tokens"
    GET_MIN_REMAINING_OUTPUT = "get_min_remaining_output"
    PROBE_COMPUTED_BLOCKS = "probe_computed_blocks"
    RESET_ENCODER_CACHE = "reset_encoder_cache"
    SET_PAUSE_STATE = "set_pause_state"
    GET_PAUSE_STATE = "get_pause_state"
    SHUTDOWN = "shutdown"


class FinishedRequestInfo(NamedTuple):
    """The part of a finished `Request` that has to cross the DP boundary.

    `EngineCoreProc._send_abort_outputs` reads exactly these two attributes, so
    this is a drop-in stand-in for `Request` there without pickling the whole
    object back from a rank scheduler process.
    """
    request_id: str
    client_index: int


class SchedulerWorkerError(Exception):
    """Exception raised when a scheduler worker process encounters an error."""

    def __init__(self, rank: int, message: str):
        self.rank = rank
        self.message = message
        super().__init__(f"Scheduler worker {rank} error: {message}")

    def __reduce__(self):
        """Enable proper pickling/unpickling of this exception."""
        return (self.__class__, (self.rank, self.message))


# Monkey-patch multiprocessing to use cloudpickle
# Standard pickle fails to serialize the vLLM Request object.
_original_dumps = multiprocessing.reduction.ForkingPickler.dumps
_original_loads = multiprocessing.reduction.ForkingPickler.loads


def _cloudpickle_dumps(obj, protocol=None):
    """Use cloudpickle for serialization."""
    try:
        return cloudpickle.dumps(obj, protocol=protocol)
    except Exception as e:
        obj_type = type(obj).__name__
        logger.error(f"Error pickling {obj_type}: {e}")
        if isinstance(obj, tuple) and len(obj) == 2:
            cmd, data = obj
            logger.error(
                f"Failed to pickle command: {cmd}, data type: {type(data).__name__}"
            )
        raise


def _cloudpickle_loads(data):
    """Use cloudpickle for deserialization."""
    return cloudpickle.loads(data)


def _enable_cloudpickle():
    """Enable cloudpickle for multiprocessing serialization."""
    multiprocessing.reduction.ForkingPickler.dumps = staticmethod(
        _cloudpickle_dumps)
    multiprocessing.reduction.ForkingPickler.loads = staticmethod(
        _cloudpickle_loads)


def _disable_cloudpickle():
    """Restore original pickle for multiprocessing."""
    multiprocessing.reduction.ForkingPickler.dumps = _original_dumps
    multiprocessing.reduction.ForkingPickler.loads = _original_loads


# Module globals of vllm.v1.core.kv_cache_utils written by init_none_hash().
_NONE_HASH_GLOBALS = ("NONE_HASH", "_NONE_HASH_SEED")


def _get_none_hash_state() -> Dict[str, Any]:
    """Return the NONE_HASH globals initialized in this process, if any."""
    from vllm.v1.core import kv_cache_utils
    return {
        name: getattr(kv_cache_utils, name)
        for name in _NONE_HASH_GLOBALS if hasattr(kv_cache_utils, name)
    }


def _set_none_hash_state(state: Dict[str, Any]) -> None:
    """Install NONE_HASH globals captured by _get_none_hash_state()."""
    from vllm.v1.core import kv_cache_utils
    for name, value in state.items():
        setattr(kv_cache_utils, name, value)


def _resolve_start_method() -> str:
    """Returns the multiprocessing start method for the scheduler workers.

    The workers are spawned: by the time they start, the engine process runs
    JAX/TPU runtime threads, and forking a multi-threaded process can
    deadlock the child on a lock another thread held at fork time. Under
    Pathways (JAX_PLATFORMS=proxy) they are still forked, because a spawned
    worker re-imports tpu_inference, which initializes Pathways again, and
    that path is untested.
    """
    if "proxy" in (envs.JAX_PLATFORMS or ""):
        return "fork"
    return "spawn"


def _scheduler_worker_trampoline(
    rank: int,
    input_conn: Connection,
    output_conn: Connection,
    payload: bytes,
) -> None:
    """Entry point of scheduler workers started with the "spawn" method.

    Spawn pickles the Process arguments with the standard pickler, which
    cannot serialize the vLLM config (it holds local functions). The parent
    therefore passes only the pipe connections as regular arguments and
    everything else as cloudpickle bytes, unpacked here.

    The StructuredOutputManager owns thread pools and cannot be pickled, so
    a fresh one is built from the config. This matches what a forked worker
    gets: workers start before any request is added, so the parent's manager
    has no grammar backend or other request state to inherit yet.

    A spawned worker also does not inherit module globals or plugin
    registrations. vLLM's general plugins are loaded first, and the parent's
    NONE_HASH (the parent hash of every request's first block) is installed
    explicitly; otherwise block hashes computed in the worker (e.g. when
    decoding completes a request's first block) would fail or diverge from
    the ones computed in the engine process.

    Finally, a spawned process uses "spawn" as its own default start method
    (and so does the engine process when vLLM spawned it), whereas a
    standalone Python process uses the platform default ("fork" on Linux).
    Libraries that start helper processes with the default method can rely
    on the latter: older tpu_info versions, for instance, start a canary
    process when imported, and under "spawn" the canary fails with a
    RuntimeError. The platform default is restored before anything else is
    imported.
    """
    multiprocessing.set_start_method(None, force=True)
    # Plugins can register names the config refers to (e.g. a custom
    # attention backend, added to AttentionBackendEnum at runtime). Load them
    # before unpickling, as vLLM's own worker processes do; forked workers
    # inherit them instead.
    load_general_plugins()
    worker_kwargs, none_hash_state = cloudpickle.loads(payload)
    _set_none_hash_state(none_hash_state)
    worker_kwargs["structured_output_manager"] = StructuredOutputManager(
        worker_kwargs["vllm_config"])
    _scheduler_worker_process(rank, input_conn, output_conn, **worker_kwargs)


def _scheduler_worker_process(
    rank: int,
    input_conn: Connection,
    output_conn: Connection,
    vllm_config: Any,
    kv_cache_config: Any,
    structured_output_manager: Any,
    block_size: int,
    hash_block_size: int,
    mm_registry: Any,
    include_finished_set: bool,
    collect_stats: bool,
    original_scheduler_cls: type,
):
    """Worker process that manages a single scheduler instance."""
    import atexit
    import gc
    atexit._clear()
    gc.enable()
    cache_config = getattr(vllm_config, "cache_config", None)
    if mamba_prefix_caching_enabled(cache_config,
                                    getattr(vllm_config, "model_config",
                                            None)):
        from tpu_inference.core.hybrid_coordinator import (
            install_hybrid_coordinator_hooks, set_mamba_num_blocks)
        install_hybrid_coordinator_hooks(vllm_config)
        mamba_num_blocks = getattr(kv_cache_config, "mamba_num_blocks", None)
        if mamba_num_blocks is not None:
            set_mamba_num_blocks(mamba_num_blocks)
            cache_config.mamba_num_blocks = mamba_num_blocks

    # Initialize the scheduler in this process
    import inspect
    sig = inspect.signature(original_scheduler_cls)
    scheduler_kwargs = {
        "vllm_config": vllm_config,
        "kv_cache_config": kv_cache_config,
        "structured_output_manager": structured_output_manager,
        "block_size": block_size,
        "mm_registry": mm_registry,
        "include_finished_set": include_finished_set,
        "collect_stats": collect_stats,
    }
    if "hash_block_size" in sig.parameters:
        scheduler_kwargs["hash_block_size"] = hash_block_size

    import os

    enable_continue_decode = False
    if hasattr(vllm_config, "additional_config"):
        enable_continue_decode = vllm_config.additional_config.get(
            "enable_continue_decode", False)

    if enable_continue_decode:
        from tpu_inference.core.sched.utils import \
            patch_vllm_scheduler_for_continue_decode
        patch_vllm_scheduler_for_continue_decode()
    scheduler = original_scheduler_cls(**scheduler_kwargs)

    _cached_scheduler_outputs: deque[SchedulerOutput] = deque()

    logger.info(f"Scheduler worker process {rank} started (PID={os.getpid()})")

    def _send_result(result):
        """Send result back using cloudpickle serialization."""
        output_conn.send_bytes(cloudpickle.dumps(result))

    # Process commands from the input connection
    while True:
        try:
            command, data = cloudpickle.loads(input_conn.recv_bytes())

            match command:
                case SchedulerCommand.ADD_REQUEST:
                    request = data
                    scheduler.add_request(request)
                    _send_result(None)  # Signal completion

                case SchedulerCommand.ADD_REQUESTS:
                    for request in data:
                        scheduler.add_request(request)
                    _send_result(None)  # Signal completion

                case SchedulerCommand.SCHEDULE:
                    args, kwargs = data if data is not None else ((), {})
                    output = scheduler.schedule(*args, **kwargs)
                    _cached_scheduler_outputs.append(output)
                    _send_result(output)

                case SchedulerCommand.FINISH_REQUESTS:
                    request_ids, finished_status = data
                    finished = scheduler.finish_requests(
                        request_ids, finished_status)
                    _send_result([(r.request_id, r.client_index)
                                  for r in (finished or [])])

                case SchedulerCommand.UPDATE_DRAFT_TOKEN_IDS:
                    draft_token_ids = data
                    scheduler.update_draft_token_ids(draft_token_ids)
                    _send_result(None)  # Signal completion

                case SchedulerCommand.UPDATE_FROM_OUTPUT:
                    model_runner_output = data
                    scheduler_output = _cached_scheduler_outputs.popleft()
                    result = scheduler.update_from_output(
                        scheduler_output, model_runner_output)
                    _send_result(result)

                case SchedulerCommand.GET_GRAMMAR_BITMASK:
                    assert _cached_scheduler_outputs is not None
                    cached_output = _cached_scheduler_outputs[-1]
                    result = scheduler.get_grammar_bitmask(cached_output)
                    _send_result(result)

                case SchedulerCommand.MAKE_STATS:
                    spec_decoding_stats, kv_connector_stats = data
                    result = scheduler.make_stats(spec_decoding_stats,
                                                  kv_connector_stats)
                    _send_result(result)

                case SchedulerCommand.RESET_PREFIX_CACHE:
                    reset_running_requests, reset_connector = data
                    result = scheduler.reset_prefix_cache(
                        reset_running_requests=reset_running_requests,
                        reset_connector=reset_connector)
                    _send_result(result)

                case SchedulerCommand.RESET_ENCODER_CACHE:
                    scheduler.reset_encoder_cache()
                    _send_result(None)

                case SchedulerCommand.GET_NUM_UNFINISHED_REQUESTS:
                    result = scheduler.get_num_unfinished_requests()
                    _send_result(result)

                case SchedulerCommand.HAS_FINISHED_REQUESTS:
                    result = scheduler.has_finished_requests()
                    _send_result(result)

                case SchedulerCommand.HAS_REQUEST:
                    request_id = data
                    if hasattr(scheduler, "has_request"):
                        result = scheduler.has_request(request_id)
                    else:
                        result = request_id in scheduler.requests
                    _send_result(result)

                case SchedulerCommand.GET_REQUEST_COUNTS:
                    running = len(scheduler.running)
                    waiting = len(scheduler.waiting)
                    _send_result((running, waiting))

                case SchedulerCommand.GET_TOKEN_COUNT:
                    # Calculate total tokens across running and waiting requests
                    total_tokens = 0
                    for req in scheduler.running:
                        total_tokens += len(req.all_token_ids)
                    for req in scheduler.waiting:
                        total_tokens += len(req.all_token_ids)
                    _send_result(total_tokens)

                case SchedulerCommand.GET_PENDING_PREFILL_TOKENS:
                    # Number of tokens to be prefilled
                    pending = 0
                    for req in scheduler.running:
                        remaining = req.num_prompt_tokens - req.num_computed_tokens
                        if remaining > 0:
                            pending += remaining
                    for req in scheduler.waiting:
                        pending += req.num_prompt_tokens
                    _send_result(pending)

                case SchedulerCommand.GET_MIN_REMAINING_OUTPUT:
                    # Smallest (max_tokens - len(output_token_ids)) across
                    # this rank's running reqs. Used as an admission
                    # tiebreaker: lower = a running req closer to its
                    # max_tokens, so this rank will likely free a slot
                    # soonest.
                    if not scheduler.running:
                        _send_result(2**31 - 1)
                    else:
                        _send_result(
                            min(r.max_tokens - len(r.output_token_ids)
                                for r in scheduler.running))

                case SchedulerCommand.PROBE_COMPUTED_BLOCKS:
                    # Probe for cached blocks without recording prefix cache stats.
                    request = data
                    kv_cache_mgr = scheduler.kv_cache_manager
                    max_cache_hit_length = (_get_max_cache_hit_length(request)
                                            if kv_cache_mgr.enable_caching else
                                            0)
                    if max_cache_hit_length <= 0:
                        _send_result(0)
                    else:
                        _, num_cached_tokens, *_ = (
                            kv_cache_mgr.coordinator.find_longest_cache_hit(
                                request.block_hashes, max_cache_hit_length))
                        _send_result(num_cached_tokens)

                case SchedulerCommand.SET_PAUSE_STATE:
                    pause_state = data
                    scheduler.set_pause_state(pause_state)
                    _send_result(None)

                case SchedulerCommand.GET_PAUSE_STATE:
                    result = scheduler.pause_state
                    _send_result(result)

                case SchedulerCommand.SHUTDOWN:
                    logger.info(f"Rank {rank}: Shutting down")
                    scheduler.shutdown()
                    _send_result(None)  # Signal completion
                    os._exit(0)
                case _:
                    error = SchedulerWorkerError(
                        rank, f"Unknown command: {command}")
                    _send_result(error)
                    raise error

        except (SystemExit, KeyboardInterrupt):
            logger.info(f"Scheduler worker {rank} received shutdown signal, "
                        "exiting gracefully.")
            try:
                scheduler.shutdown()
            except Exception:
                pass
            os._exit(0)

        except Exception as e:
            logger.error(
                f"Error in scheduler worker {rank}: {e}. If "
                "async scheduling is enabled, consider disabling it to "
                "debug this issue.",
                exc_info=True)

            error = SchedulerWorkerError(rank, str(e))
            _send_result(error)


@dataclass
class DPSchedulerOutput(SchedulerOutput):
    """Extended SchedulerOutput that includes DP rank assignments."""
    assigned_dp_rank: Optional[Dict[str, int]] = None
    # The maximum number of tokens scheduled on any single DP rank in this step.
    # This is used by the Runner to calculate the global padded batch size
    # (padded_max * dp_size), ensuring consistent shapes across pipeline stages.
    max_num_scheduled_tokens_per_dp_rank: int = 0
    req_ids_per_rank: Optional[Dict[int, List[str]]] = None

    def __init__(self,
                 *args,
                 assigned_dp_rank=None,
                 max_num_scheduled_tokens_per_dp_rank=0,
                 req_ids_per_rank=None,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.assigned_dp_rank = assigned_dp_rank or {}
        self.max_num_scheduled_tokens_per_dp_rank = max_num_scheduled_tokens_per_dp_rank
        self.req_ids_per_rank = req_ids_per_rank or {}


def _merge_packed_logprobs(
        engine_outputs: List[EngineCoreOutputs]) -> Optional[LogprobsLists]:
    """Concatenate the ranks' `packed_logprobs` for their concatenated
    `outputs`.

    Each rank's batch indexes its own outputs: `cu_num_generated_tokens[i]` is
    the first row of output `i`. In the merged batch every rank's starts are
    offset by the rows already merged, and a rank without logprobs gives its
    outputs no rows.
    """
    batches = [eo.packed_logprobs for eo in engine_outputs]
    if all(batch is None for batch in batches):
        return None
    starts: List[int] = []
    token_ids, logprobs, ranks = [], [], []
    num_rows = 0
    for engine_output, batch in zip(engine_outputs, batches):
        num_outputs = len(engine_output.outputs)
        if batch is None:
            starts.extend([num_rows] * num_outputs)
            continue
        assert batch.cu_num_generated_tokens is not None
        assert len(batch.cu_num_generated_tokens) == num_outputs
        starts.extend(num_rows + start
                      for start in batch.cu_num_generated_tokens)
        token_ids.append(batch.logprob_token_ids)
        logprobs.append(batch.logprobs)
        ranks.append(batch.sampled_token_ranks)
        num_rows += len(batch.logprobs)
    return LogprobsLists(np.concatenate(token_ids), np.concatenate(logprobs),
                         np.concatenate(ranks), starts)


def _build_execution_context(
    scheduler_outputs: List[SchedulerOutput],
) -> ExecutionContext:
    """Build a vLLM ExecutionContext from one or more rank SchedulerOutputs."""
    ctx = ExecutionContext()
    for out in scheduler_outputs:
        for new_req in out.scheduled_new_reqs:
            num_tokens = out.num_scheduled_tokens.get(new_req.req_id, 0)
            if num_tokens > 0:
                ctx.add(num_tokens,
                        new_req.num_computed_tokens + num_tokens,
                        is_prefill=True)
        cached_reqs = out.scheduled_cached_reqs
        for i, req_id in enumerate(cached_reqs.req_ids):
            num_tokens = out.num_scheduled_tokens.get(req_id, 0)
            if num_tokens > 0:
                ctx.add(num_tokens,
                        cached_reqs.num_computed_tokens[i] + num_tokens,
                        is_prefill=num_tokens > 1)
    return ctx


class DPScheduler(SchedulerInterface):
    """
    DPScheduler is used when DP size is >=2. Otherwise the default vLLM scheduler is used.

    The DPScheduler manages:
    1. Multiple vLLM Schedulers (one per DP rank)
    2. Request-to-scheduler assignment

    Each Scheduler manages its own logical KV cache shard and scheduling logic.

    **Load Balancing**

    For new requests:
    - If there is prefix cache hit, assigns request to the rank with the best hit
    - Otherwise, assigns request to the rank with the least total tokens
    - A flush of several held requests queries the ranks once and routes
      every request from that answer whenever this picks the same ranks as
      routing them one at a time (see _can_route_flush_locally)

    Once a DP rank is assigned to a request, it remains fixed for the request's lifetime.
    A request will be freed from its assigned rank when it is completed or preempted.
    """

    class RoutingPolicy(str, Enum):
        """How new requests are assigned to DP ranks (envs.DP_SCHED_ROUTING)."""
        # Query every rank's load and pick the least loaded rank, per request
        # (once per flush of held requests where that is exact).
        LEAST_LOADED = "least_loaded"
        # Cycle through the ranks with no per-request rank queries.
        ROUND_ROBIN = "round_robin"

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        structured_output_manager: StructuredOutputManager,
        block_size: int,
        hash_block_size: int = None,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        collect_stats: bool = False,
    ) -> None:
        self.vllm_config = vllm_config
        self.block_size = block_size
        self.hash_block_size = hash_block_size if hash_block_size is not None else block_size
        self.collect_stats = collect_stats
        self.connector = None
        self.ec_connector = None
        self.structured_output_manager = structured_output_manager

        # DP state
        sc = vllm_config.sharding_config
        self.dp_size = sc.total_dp_size
        self.model_dp_size = sc.model_dp_size
        # Exact Attention DP perf_stats requires pure-TP FFN/unembed per
        # replica (vLLM's FfnParallelParser does not model TPU hybrid EP).
        self._attn_dp_perf_metrics: Optional[ModelMetrics] = None
        if (self.collect_stats
                and self.dp_size > self.model_dp_size > 0
                and self.dp_size % self.model_dp_size == 0
                and vllm_config.observability_config.enable_mfu_metrics
                and sc.expert_size == 1
                and sc.attn_dp_expert_size == 1
                and not vllm_config.parallel_config.enable_expert_parallel):
            metrics = ModelMetrics(vllm_config)
            if metrics.is_enabled():
                self._attn_dp_perf_metrics = metrics
        self.assigned_dp_rank: Dict[str, int] = {}  # req_id -> dp_rank
        self.cached_schedulers_output = deque()
        self._create_per_rank_configs(kv_cache_config)
        self._schedule_step_count = 0
        self._prev_schedule_start = 0.0
        self._pause_state = PauseState.UNPAUSED

        # Hold incoming requests until `dp_size` of them accumulate,
        # then dispatch all together, or when elapsed time since the
        # last flush exceeds the threshold.
        self._batch_prefills: bool = envs.DP_SCHED_BATCH_PREFILL
        self._batch_prefill_threshold: int = max(1, self.dp_size)
        self._batch_prefill_flush_timeout_ms: int = (
            envs.DP_SCHED_BATCH_PREFILL_FLUSH_TIMEOUT_MS)
        self._batch_prefill_last_flush: float = time()
        self._pending_new_requests: List[Request] = []

        # How new requests are assigned to ranks (envs.DP_SCHED_ROUTING,
        # validated there); see RoutingPolicy for the available options.
        self._routing_policy = self.RoutingPolicy(
            envs.DP_SCHED_ROUTING.lower())
        self._round_robin_next_rank: int = 0
        # Requests that are routed (in assigned_dp_rank) but not sent yet:
        # round-robin requests until the next command (_send_command() sends
        # them first), and a flush routed by _route_flush_locally() until it
        # ends. They go out as one ADD_REQUESTS per rank, so each rank gets
        # the same requests in the same order as with one ADD_REQUEST round
        # trip per request.
        self._unsent_requests: Dict[int, List[Request]] = defaultdict(list)
        self._last_dp_balance_log_time: float = 0.0

        # Initialize NONE_HASH global before starting worker processes.
        # Forked workers inherit the initialized value; spawned workers
        # receive it explicitly (see _scheduler_worker_trampoline).
        if vllm_config.cache_config.enable_prefix_caching:
            from vllm.utils.hashing import get_hash_fn_by_name
            from vllm.v1.core.kv_cache_utils import init_none_hash
            caching_hash_fn = get_hash_fn_by_name(
                vllm_config.cache_config.prefix_caching_hash_algo)
            init_none_hash(caching_hash_fn)

        # The original scheduler class could be Scheduler or AsyncScheduler
        original_scheduler_cls = vllm_config.scheduler_config._original_scheduler_cls

        # Enable cloudpickle for multiprocessing to handle local functions
        _enable_cloudpickle()

        # Create worker processes with Pipe connections (no feeder threads).
        # multiprocessing.Queue uses background feeder threads for put(),
        # which causes GIL contention and thread convoy effects at high DP
        # sizes. Using raw Pipe connections eliminates all background threads.
        # Workers are spawned rather than forked (see _resolve_start_method):
        # forking the engine process after the TPU runtime has started
        # threads can deadlock the forked child.
        self._start_method: str = _resolve_start_method()
        ctx = multiprocessing.get_context(self._start_method)
        self.input_conns: List[Connection] = []  # parent writes, child reads
        self.output_conns: List[Connection] = []  # child writes, parent reads
        self.processes: List[Process] = []

        # Keep unpicklable config state out of process arguments while workers
        # start, and restore it afterwards in a finally block.
        compilation_config = self.vllm_config.compilation_config
        cached_static_forward_context = (
            compilation_config.static_forward_context.copy())
        compilation_config.static_forward_context.clear()
        # `slice` is not declared on DeviceConfig; core_tpu.py attaches it
        # dynamically via setattr (holding jax.devices()) only in disagg mode.
        device_config = self.vllm_config.device_config
        cached_slice = getattr(device_config, 'slice', None)
        if cached_slice is not None:
            device_config.slice = None

        gc_was_enabled = gc.isenabled()
        if gc_was_enabled:
            gc.disable()
        gc.freeze()

        try:
            for rank in range(self.dp_size):
                # Each pipe gives (parent_end, child_end)
                # Input pipe: parent sends commands, child receives
                input_parent_conn, input_child_conn = ctx.Pipe()
                # Output pipe: child sends results, parent receives
                output_parent_conn, output_child_conn = ctx.Pipe()

                self.input_conns.append(input_parent_conn)
                self.output_conns.append(output_parent_conn)

                worker_kwargs = dict(
                    vllm_config=self.vllm_config,
                    kv_cache_config=self.per_rank_kv_cache_configs[rank],
                    block_size=block_size,
                    hash_block_size=self.hash_block_size,
                    mm_registry=mm_registry,
                    include_finished_set=include_finished_set,
                    collect_stats=collect_stats,
                    original_scheduler_cls=original_scheduler_cls,
                )
                if self._start_method == "spawn":
                    # Only the connections go through the standard pickler;
                    # the structured output manager is rebuilt in the child.
                    # See _scheduler_worker_trampoline.
                    payload = cloudpickle.dumps(
                        (worker_kwargs, _get_none_hash_state()))
                    process = ctx.Process(
                        target=_scheduler_worker_trampoline,
                        args=(rank, input_child_conn, output_child_conn,
                              payload),
                    )
                else:
                    process = ctx.Process(
                        target=_scheduler_worker_process,
                        args=(rank, input_child_conn, output_child_conn),
                        kwargs={
                            **worker_kwargs,
                            "structured_output_manager":
                            structured_output_manager,
                        },
                    )
                process.start()
                # Close child ends in parent process
                input_child_conn.close()
                output_child_conn.close()
                self.processes.append(process)
        finally:
            compilation_config.static_forward_context.update(
                cached_static_forward_context)
            if cached_slice is not None:
                device_config.slice = cached_slice
            if gc_was_enabled:
                gc.enable()

        # Reverse mapping from output connection to rank for wait()-based collection.
        self._output_conn_to_rank: Dict[int, int] = {
            id(conn): rank
            for rank, conn in enumerate(self.output_conns)
        }

        per_rank_max_tokens = self.vllm_config.scheduler_config.max_num_batched_tokens
        global_max_tokens = per_rank_max_tokens * self.dp_size
        logger.info(
            f"DPScheduler (Async = {self.vllm_config.scheduler_config.async_scheduling}) "
            f"started {self.dp_size} worker processes "
            f"(start method: {self._start_method}). "
            f"Per-rank limits: max_seqs={self.vllm_config.scheduler_config.max_num_seqs}, "
            f"max_tokens={per_rank_max_tokens}; "
            f"global max_tokens across dp={self.dp_size}: {global_max_tokens}")
        if self._batch_prefills:
            logger.info(
                "DPScheduler batch prefills ENABLED "
                "(threshold=%d, flush when %d pending or any rank idle).",
                self._batch_prefill_threshold, self._batch_prefill_threshold)

        # Register an atexit handler that runs *before* multiprocessing's
        # _exit_function (atexit handlers run LIFO). This kills workers
        # if shutdown() was never called (e.g. unhandled exception).
        atexit.register(self._atexit_cleanup)

    def _atexit_cleanup(self) -> None:
        """Kill worker processes if shutdown() was not called."""
        for process in self.processes:
            if process.is_alive():
                try:
                    os.kill(process.pid, signal.SIGKILL)
                except OSError:
                    pass
        for process in self.processes:
            process.join(timeout=1.0)
        multiprocessing.active_children()

    def _create_per_rank_configs(self, kv_cache_config: KVCacheConfig) -> None:
        # mamba_num_blocks is computed during device HBM profiling and written to
        # vllm_config.cache_config. Symmetrically partition across DP ranks.
        mamba_num_blocks = getattr(self.vllm_config.cache_config,
                                   "mamba_num_blocks", None)
        per_rank_mamba_num_blocks = None
        if mamba_num_blocks is not None:
            per_rank_mamba_num_blocks = mamba_num_blocks // self.dp_size
            assert per_rank_mamba_num_blocks > 0, (
                f"mamba_num_blocks={mamba_num_blocks} is smaller than "
                f"dp_size={self.dp_size}")

        self.per_rank_kv_cache_configs: List[KVCacheConfig] = []
        for _ in range(self.dp_size):
            rank_kv_config = copy.deepcopy(kv_cache_config)
            rank_kv_config.num_blocks = kv_cache_config.num_blocks // self.dp_size
            if per_rank_mamba_num_blocks is not None:
                rank_kv_config.mamba_num_blocks = per_rank_mamba_num_blocks
            self.per_rank_kv_cache_configs.append(rank_kv_config)

    def _send_command(self,
                      rank: int,
                      command: SchedulerCommand,
                      data: Any = None) -> None:
        """Send a command to a worker process via its input pipe.

        Held round-robin requests go out first (see _send_unsent_requests).
        """
        if self._unsent_requests:
            self._send_unsent_requests()
        start_time = time()
        payload = cloudpickle.dumps((command, data))
        serialize_time = time() - start_time
        self.input_conns[rank].send_bytes(payload)
        send_time = time() - start_time
        if serialize_time > 1.0 or send_time > 1.0:
            logger.warning(
                f"Slow IPC send ({send_time:.2f}s, serialize={serialize_time:.2f}s, "
                f"{len(payload)} bytes) for '{command.value}' "
                f"to rank {rank}/{self.dp_size} at step {self._schedule_step_count}."
            )

    def _get_result(self,
                    rank: int,
                    command: Optional[SchedulerCommand] = None) -> Any:
        """Get result from a worker process via its output pipe.

        Uses raw Connection.recv_bytes() + cloudpickle.loads() instead of
        multiprocessing.Queue.get(). This eliminates the background feeder
        threads that Queue uses, avoiding GIL contention and thread convoy
        effects at high DP sizes.
        """
        cmd_name = command.value if command else "unknown"
        try:
            start_time = time()
            raw_bytes = self.output_conns[rank].recv_bytes()
            recv_time = time()

            gc_was_enabled = gc.isenabled()
            if gc_was_enabled:
                gc.disable()

            result = cloudpickle.loads(raw_bytes)
            deserialize_time = time()

            if gc_was_enabled:
                gc.enable()

            end_time = time()
            total_time = end_time - start_time
            if total_time > 0.01:
                pipe_wait = recv_time - start_time
                deserialize = deserialize_time - recv_time
                gc_overhead = end_time - deserialize_time
                logger.warning(
                    f"Long wait time ({total_time:.2f}s) for "
                    f"rank {rank}/{self.dp_size} response to "
                    f"'{cmd_name}' command at step {self._schedule_step_count} "
                    f"(pipe_wait={pipe_wait:.2f}s, "
                    f"deserialize={deserialize:.4f}s, "
                    f"gc_re_enable={gc_overhead:.4f}s, "
                    f"{len(raw_bytes)} bytes).")
        except Exception as e:
            # Check if the worker process is still alive for a better message
            proc = self.processes[rank]
            if not proc.is_alive():
                exit_code = proc.exitcode
                raise RuntimeError(
                    f"Pipe error for rank {rank}: "
                    f"Worker process (PID={proc.pid}) terminated with "
                    f"exit code {exit_code}. "
                    f"Step={self._schedule_step_count}, "
                    f"cmd='{cmd_name}'. "
                    "This may indicate a crash or signal in the scheduler "
                    "worker process.") from e
            raise RuntimeError(
                f"Pipe error for rank {rank}: "
                f"Worker process (PID={proc.pid}) terminated unexpectedly. "
                f"Step={self._schedule_step_count}, "
                f"cmd='{cmd_name}'. "
                "This may indicate a crash in the scheduler worker process."
            ) from e
        if isinstance(result, SchedulerWorkerError):
            raise result
        return result

    def _collect_results_unordered(
        self,
        command: SchedulerCommand,
    ) -> List[Any]:
        """Collect results from all ranks using wait() to avoid HOL blocking."""
        results: List[Any] = [None] * self.dp_size
        pending = list(self.output_conns)
        collected = 0

        while collected < self.dp_size:
            ready = wait(pending)
            for conn in ready:
                rank = self._output_conn_to_rank[id(conn)]
                results[rank] = self._get_result(rank, command)
                pending.remove(conn)
                collected += 1

        return results

    def _get_rank_pending_prefill_tokens(self) -> Dict[int, int]:
        """Per-rank sum of prefill tokens still owed (authoritative)."""
        for rank in range(self.dp_size):
            self._send_command(rank,
                               SchedulerCommand.GET_PENDING_PREFILL_TOKENS)

        pending: Dict[int, int] = {}
        for rank in range(self.dp_size):
            pending[rank] = self._get_result(
                rank, SchedulerCommand.GET_PENDING_PREFILL_TOKENS)

        return pending

    def _get_rank_inflight_reqs(self) -> Dict[int, int]:
        """Per-rank count of in-flight requests (running + waiting)."""
        for rank in range(self.dp_size):
            self._send_command(rank, SchedulerCommand.GET_REQUEST_COUNTS)

        inflight: Dict[int, int] = {}
        for rank in range(self.dp_size):
            running, waiting = self._get_result(
                rank, SchedulerCommand.GET_REQUEST_COUNTS)
            inflight[rank] = running + waiting

        return inflight

    def _get_rank_min_remaining_output(self) -> Dict[int, int]:
        """Per-rank min (max_tokens - len(output_token_ids)) across running
        reqs. Lower = a running req closer to its max_tokens, so this rank
        will likely free a slot soonest. Used as an admission tiebreaker."""
        for rank in range(self.dp_size):
            self._send_command(rank, SchedulerCommand.GET_MIN_REMAINING_OUTPUT)
        result: Dict[int, int] = {}
        for rank in range(self.dp_size):
            result[rank] = self._get_result(
                rank, SchedulerCommand.GET_MIN_REMAINING_OUTPUT)
        return result

    def _query_rank_loads(
        self,
        probe_request: Optional[Request] = None,
    ) -> Tuple[Dict[int, int], Dict[int, int], Dict[int, int], Dict[int, int]]:
        """Query every rank for what the least-loaded picker reads.

        Returns per-rank (cached, pending, inflight, min_remaining): the
        tokens of `probe_request` cached on the rank (0 without a probe
        request), the rank's pending prefill tokens, its in-flight (running +
        waiting) requests and the min remaining output of its running ones.
        """
        # Send every query first, then collect, so ranks answer in parallel.
        for rank in range(self.dp_size):
            if probe_request is not None:
                self._send_command(rank,
                                   SchedulerCommand.PROBE_COMPUTED_BLOCKS,
                                   probe_request)
            self._send_command(rank,
                               SchedulerCommand.GET_PENDING_PREFILL_TOKENS)
            self._send_command(rank, SchedulerCommand.GET_REQUEST_COUNTS)
            self._send_command(rank, SchedulerCommand.GET_MIN_REMAINING_OUTPUT)

        cached: Dict[int, int] = {}
        pending: Dict[int, int] = {}
        inflight: Dict[int, int] = {}
        min_remaining: Dict[int, int] = {}
        for rank in range(self.dp_size):
            cached[rank] = 0
            if probe_request is not None:
                cached[rank] = self._get_result(
                    rank, SchedulerCommand.PROBE_COMPUTED_BLOCKS)
            pending[rank] = self._get_result(
                rank, SchedulerCommand.GET_PENDING_PREFILL_TOKENS)
            running, waiting = self._get_result(
                rank, SchedulerCommand.GET_REQUEST_COUNTS)
            inflight[rank] = running + waiting
            min_remaining[rank] = self._get_result(
                rank, SchedulerCommand.GET_MIN_REMAINING_OUTPUT)
        return cached, pending, inflight, min_remaining

    def _least_loaded_rank(self, num_tokens: int, cached: Dict[int, int],
                           pending: Dict[int, int], inflight: Dict[int, int],
                           min_remaining: Dict[int, int]) -> int:
        """Pick the rank minimising the resulting maximum load.

        Ties on load with fewest in-flight requests, then the rank whose
        running request is closest to its max_tokens (so most likely to free
        a slot soonest).
        """
        loads = {
            rank: pending[rank] + max(0, num_tokens - cached[rank])
            for rank in range(self.dp_size)
        }
        return min(range(self.dp_size),
                   key=lambda r: (loads[r], inflight[r], min_remaining[r]))

    def _find_best_rank_for_request(self, request: Request) -> int:
        """Query every rank and pick the least loaded one for `request`."""
        enable_cache = self.vllm_config.cache_config.enable_prefix_caching
        cached, pending, inflight, min_remaining = self._query_rank_loads(
            request if enable_cache else None)
        return self._least_loaded_rank(request.num_tokens, cached, pending,
                                       inflight, min_remaining)

    def add_request(self, request: Request) -> None:
        """
        Add a new request to the appropriate DP rank scheduler.

        This is the main entry point for new requests. The scheduler will:
        1. Determine the best DP rank for the request (load balancing + cache hits)
        2. Assign the request to that rank
        3. Add the request to the rank's scheduler
        """
        assert request.request_id not in self.assigned_dp_rank, (
            f"Request {request.request_id} already "
            f"assigned to rank {self.assigned_dp_rank[request.request_id]})")

        if self._batch_prefills:
            self._pending_new_requests.append(request)
            self._try_flush_pending()
            return

        self._route_and_forward_request(request)

    def _pick_rank_for_request(self, request: Request) -> int:
        """Choose the DP rank for a new request per the routing policy."""
        if self._routing_policy == self.RoutingPolicy.ROUND_ROBIN:
            rank = self._round_robin_next_rank
            self._round_robin_next_rank = (rank + 1) % self.dp_size
            return rank
        return self._find_best_rank_for_request(request)

    def _route_and_forward_request(self, request: Request) -> None:
        """Route a single request to a DP rank and send it there.

        Round robin holds the request; the next command sends it.
        """
        rank = self._pick_rank_for_request(request)
        self.assigned_dp_rank[request.request_id] = rank

        if self._routing_policy == self.RoutingPolicy.ROUND_ROBIN:
            # Round robin never reads rank state, so the send can wait for
            # the next command (see _send_command).
            self._unsent_requests[rank].append(request)
            return
        self._send_command(rank, SchedulerCommand.ADD_REQUEST, request)
        self._get_result(rank, SchedulerCommand.ADD_REQUEST)

    def _send_unsent_requests(self) -> None:
        """Send held requests as one ADD_REQUESTS message per rank.

        Sends to all ranks before reading acks so workers unpickle in parallel.
        """
        unsent = self._unsent_requests
        self._unsent_requests = defaultdict(list)
        sent_ranks: List[int] = []
        first_exc: Optional[Exception] = None
        try:
            for rank, requests in unsent.items():
                self._send_command(rank, SchedulerCommand.ADD_REQUESTS,
                                   requests)
                sent_ranks.append(rank)
        except Exception as e:
            first_exc = e
        for rank in sent_ranks:
            try:
                self._get_result(rank, SchedulerCommand.ADD_REQUESTS)
            except Exception as e:
                if first_exc is None:
                    first_exc = e
        if first_exc is not None:
            raise first_exc

    def _flush_pending(self) -> None:
        """Drain the pending reqs."""
        pending = self._pending_new_requests
        self._pending_new_requests = []
        self._batch_prefill_last_flush = time()
        if len(pending) > 1 and self._can_route_flush_locally(pending):
            self._route_flush_locally(pending)
            return
        for req in pending:
            self._route_and_forward_request(req)

    def _can_route_flush_locally(self, requests: List[Request]) -> bool:
        """Whether _route_flush_locally() picks the same rank for each of
        `requests` as routing them one at a time would.

        Routed one at a time, the only command that changes a rank's state
        between two picks is the ADD_REQUEST of the first request, and of
        what the picker reads it can only change the rank's pending prefill
        tokens and in-flight count (min remaining output reads `running`,
        which add_request does not touch). _route_flush_locally() applies
        that change to its copy of the loads, which is exact when the rank's
        vLLM Scheduler.add_request queues the request in `waiting` (see
        _queued_in_waiting). Otherwise the flush keeps the per-request
        picker, which reads each rank's actual state.
        """
        if self._routing_policy != self.RoutingPolicy.LEAST_LOADED:
            # Round robin reads no rank state, so there is nothing to save.
            return False
        if self.vllm_config.cache_config.enable_prefix_caching:
            # The load subtracts the request's prefix cached on each rank,
            # which only a per-request probe of the rank's KV cache tells.
            return False
        if self.vllm_config.kv_transfer_config is not None:
            # The rank's KV connector sees each new request before it is
            # queued and may have it queued outside `waiting`
            # (async_kv_waiting), which the queries do not read.
            return False
        return all(self._queued_in_waiting(request) for request in requests)

    @staticmethod
    def _queued_in_waiting(request: Request) -> bool:
        """Whether vLLM's Scheduler.add_request, without a KV connector,
        queues `request` as a new request in `waiting`.

        That is every request as Request() creates it: no computed tokens,
        and WAITING, or WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR (only also
        marked deferred). A request holding KV blocks (computed tokens or
        WAITING_FOR_REMOTE_KVS) goes to kv_holding_waiting instead, which the
        queries do not read.

        A resumable (streaming input) request is queued the same way, but a
        later input chunk reuses its request id, and a rank holding that
        session adds the chunk to the session instead of queueing it. Such a
        chunk can be held in the same flush as the session's first chunk, so
        resumable requests keep the per-request picker.
        """
        return (not request.resumable and request.num_computed_tokens == 0
                and request.status
                in (RequestStatus.WAITING,
                    RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR))

    def _route_flush_locally(self, requests: List[Request]) -> None:
        """Route a flush with one query of every rank instead of one per
        request, and add its requests with one ADD_REQUESTS per rank.

        Each request gets the rank the per-request picker would choose: the
        loads read once are updated after each request exactly as its rank's
        Scheduler.add_request changes them (see _can_route_flush_locally),
        and the decision is the picker's own (_least_loaded_rank).

        No rank state is read after the query, so the adds need not wait for
        each other: every rank gets its requests in flush order as one
        ADD_REQUESTS, which the worker adds one by one as it would separate
        ADD_REQUESTs, and every ack is read before returning. If a rank
        fails to add a request, its later requests are not added and the
        error is raised once every rank's ack is read; one at a time, the
        flush would instead stop at that request. Either way the error
        propagates to the caller.
        """
        cached, pending, inflight, min_remaining = self._query_rank_loads()
        for request in requests:
            rank = self._least_loaded_rank(request.num_tokens, cached, pending,
                                           inflight, min_remaining)
            self.assigned_dp_rank[request.request_id] = rank
            self._unsent_requests[rank].append(request)
            # The rank will queue the request in `waiting`.
            pending[rank] += request.num_prompt_tokens
            inflight[rank] += 1
        self._send_unsent_requests()

    def _count_idle_ranks(self) -> int:
        """Number of idle ranks reported in most recent schedule"""
        if not self.cached_schedulers_output:
            return self.dp_size
        return sum(1 for out in self.cached_schedulers_output[-1]
                   if out.total_num_scheduled_tokens == 0)

    def _try_flush_pending(self) -> None:
        """Flush the pending buffer if a trigger applies.

        Triggers (any one of the following):
          - Threshold: pending count reached threshold (= dp_size).
          - Timeout: time since the last flush exceeds
            ``DP_SCHED_BATCH_PREFILL_FLUSH_TIMEOUT_MS``.
          - Idle ranks: at least as many ranks reported idle in the
            previous step as we have pending requests, so the
            admissions can land without piling up.
        """
        if not self._pending_new_requests:
            return

        n = len(self._pending_new_requests)
        if n >= self._batch_prefill_threshold:
            self._flush_pending()
            return
        elapsed_ms = (time() - self._batch_prefill_last_flush) * 1000.0
        if elapsed_ms >= self._batch_prefill_flush_timeout_ms:
            self._flush_pending()
            return
        if self._count_idle_ranks() >= n:
            self._flush_pending()
            return

    @time_function
    def schedule(self, *args, **kwargs) -> DPSchedulerOutput:
        """
        Main scheduling method that coordinates all DP rank schedulers.

        Process:
        1. Add any new requests to appropriate DP ranks
        2. Run each scheduler independently in parallel
        3. Combine outputs from all schedulers
        4. Return unified scheduling result
        """
        self._schedule_step_count += 1
        now = time()
        if self._prev_schedule_start > 0:
            e2e_step_time = now - self._prev_schedule_start
            logger.debug("Step %d e2e time: %.4f seconds",
                         self._schedule_step_count - 1, e2e_step_time)
        self._prev_schedule_start = now

        if self._batch_prefills:
            self._try_flush_pending()

        # Run each scheduler independently
        for rank in range(self.dp_size):
            self._send_command(rank, SchedulerCommand.SCHEDULE, (args, kwargs))

        # Collect outputs from all workers (unordered to avoid HOL blocking)
        rank_outputs = self._collect_results_unordered(
            SchedulerCommand.SCHEDULE)

        # Cache scheduler outputs to use in `update_from_output`
        self.cached_schedulers_output.append(rank_outputs)

        # Return combined scheduler outputs
        combined_output = self._combine_scheduler_outputs(rank_outputs)

        logger.debug(
            f"DPScheduler scheduled: "
            f"{combined_output.total_num_scheduled_tokens} total tokens, "
            f"{len(combined_output.scheduled_new_reqs)} new requests, "
            f"{len(combined_output.scheduled_cached_reqs.req_ids)} cached requests"
        )

        return combined_output

    def _combine_scheduler_outputs(
            self, rank_outputs: List[SchedulerOutput]) -> DPSchedulerOutput:
        """Combine outputs from all DP rank schedulers into a unified output."""

        # Combine new requests
        all_new_reqs = []
        for output in rank_outputs:
            all_new_reqs.extend(output.scheduled_new_reqs)

        # Combine cached request data
        combined_cached_data = self._combine_cached_request_data(rank_outputs)

        # Combine token counts and other metrics
        combined_num_scheduled_tokens = {}
        combined_spec_decode_tokens = {}
        combined_encoder_inputs = {}
        total_scheduled_tokens = 0
        max_scheduled_tokens_per_rank = 0

        for output in rank_outputs:
            combined_num_scheduled_tokens.update(output.num_scheduled_tokens)
            combined_spec_decode_tokens.update(
                output.scheduled_spec_decode_tokens)
            combined_encoder_inputs.update(output.scheduled_encoder_inputs)
            total_scheduled_tokens += output.total_num_scheduled_tokens
            max_scheduled_tokens_per_rank = max(
                max_scheduled_tokens_per_rank,
                output.total_num_scheduled_tokens)

        # Combine finished request IDs
        combined_finished_req_ids = set()
        for output in rank_outputs:
            combined_finished_req_ids.update(output.finished_req_ids)

        # Combine preempted request IDs: the worker drops a preempted
        # request's state (and mamba slot) when it sees it here.
        # SchedulerOutput.preempted_req_ids defaults to None, hence `or ()`.
        combined_preempted_req_ids: set[str] = set()
        for output in rank_outputs:
            combined_preempted_req_ids.update(output.preempted_req_ids or ())

        # Create DP rank assignment mapping for scheduled requests
        assigned_dp_rank = {}
        for req_id in combined_num_scheduled_tokens.keys():
            assigned_dp_rank[req_id] = self.assigned_dp_rank[req_id]

        req_ids_per_rank: Dict[int, List[str]] = {}
        for rank, output in enumerate(rank_outputs):
            req_ids_per_rank[rank] = list(output.num_scheduled_tokens.keys())

        # Combine kv_connector_metadata from all DP rank outputs
        combined_kv_connector_metadata = None
        if rank_outputs:
            num_blocks_per_rank = self.per_rank_kv_cache_configs[0].num_blocks

        for rank, output in enumerate(rank_outputs):
            meta = output.kv_connector_metadata
            if meta is not None:
                if combined_kv_connector_metadata is None:
                    combined_kv_connector_metadata = type(meta)()

                # Dynamically merge fields depending on the active connector type
                if hasattr(meta, "requests_meta"):
                    # Translate local block IDs to global logical block IDs
                    rank_offset = rank * num_blocks_per_rank
                    for req_meta in meta.requests_meta:
                        if hasattr(req_meta, "local_block_ids"
                                   ) and req_meta.local_block_ids:
                            req_meta.local_block_ids = [
                                b + rank_offset
                                for b in req_meta.local_block_ids
                            ]
                        if hasattr(req_meta, "save_spec"
                                   ) and req_meta.save_spec is not None:
                            if hasattr(req_meta.save_spec, "src_blocks"
                                       ) and req_meta.save_spec.src_blocks:
                                req_meta.save_spec.src_blocks = [
                                    b + rank_offset
                                    for b in req_meta.save_spec.src_blocks
                                ]
                        if hasattr(req_meta, "load_spec"
                                   ) and req_meta.load_spec is not None:
                            if hasattr(req_meta.load_spec, "dst_blocks"
                                       ) and req_meta.load_spec.dst_blocks:
                                req_meta.load_spec.dst_blocks = [
                                    b + rank_offset
                                    for b in req_meta.load_spec.dst_blocks
                                ]
                    combined_kv_connector_metadata.requests_meta.extend(
                        meta.requests_meta)
                if hasattr(meta, "reqs_to_send"):
                    combined_kv_connector_metadata.reqs_to_send.update(
                        meta.reqs_to_send)
                if hasattr(meta, "reqs_to_load"):
                    combined_kv_connector_metadata.reqs_to_load.update(
                        meta.reqs_to_load)

        combined_aux_output_metadata = self._combine_aux_output_metadata(
            rank_outputs)

        has_structured_output_requests = any(
            getattr(o, "has_structured_output_requests", False)
            for o in rank_outputs)
        pending_structured_output_tokens = any(
            getattr(o, "pending_structured_output_tokens", False)
            for o in rank_outputs)

        return DPSchedulerOutput(
            scheduled_new_reqs=all_new_reqs,
            scheduled_cached_reqs=combined_cached_data,
            num_scheduled_tokens=combined_num_scheduled_tokens,
            total_num_scheduled_tokens=total_scheduled_tokens,
            scheduled_spec_decode_tokens=combined_spec_decode_tokens,
            scheduled_encoder_inputs=combined_encoder_inputs,
            finished_req_ids=combined_finished_req_ids,
            preempted_req_ids=combined_preempted_req_ids,
            free_encoder_mm_hashes=set(),
            assigned_dp_rank=assigned_dp_rank,
            max_num_scheduled_tokens_per_dp_rank=max_scheduled_tokens_per_rank,
            req_ids_per_rank=req_ids_per_rank,
            kv_connector_metadata=combined_kv_connector_metadata,
            aux_output_connector_metadata=combined_aux_output_metadata,
            has_structured_output_requests=has_structured_output_requests,
            pending_structured_output_tokens=pending_structured_output_tokens,
        )

    @staticmethod
    def _combine_aux_output_metadata(
        rank_outputs: List[SchedulerOutput]
    ) -> Optional[AuxOutputConnectorMetadata]:
        metas = [
            o.aux_output_connector_metadata for o in rank_outputs
            if o.aux_output_connector_metadata is not None
        ]
        if not metas:
            return None
        # Request IDs are unique across ranks; every rank resets its
        # generation together on a prefix-cache reset.
        return AuxOutputConnectorMetadata(
            generation=max(m.generation for m in metas),
            requests={
                rid: start
                for m in metas
                for rid, start in m.requests.items()
            },
            block_hashes={
                rid: hashes
                for m in metas
                for rid, hashes in m.block_hashes.items()
            },
            finished_requests=tuple(rid for m in metas
                                    for rid in m.finished_requests),
        )

    def _combine_cached_request_data(
            self, rank_outputs: List[SchedulerOutput]) -> CachedRequestData:
        """Combine cached request data from all DP rank schedulers."""
        combined_req_ids = []
        combined_new_token_ids = []
        combined_new_block_ids = []
        combined_num_computed_tokens = []
        combined_num_output_tokens = []

        for output in rank_outputs:
            cached_data = output.scheduled_cached_reqs

            combined_req_ids.extend(cached_data.req_ids)
            combined_new_token_ids.extend(cached_data.new_token_ids)
            combined_new_block_ids.extend(cached_data.new_block_ids)
            combined_num_computed_tokens.extend(
                cached_data.num_computed_tokens)
            combined_num_output_tokens.extend(cached_data.num_output_tokens)

        return CachedRequestData(
            req_ids=combined_req_ids,
            new_token_ids=combined_new_token_ids,
            new_block_ids=combined_new_block_ids,
            num_computed_tokens=combined_num_computed_tokens,
            num_output_tokens=combined_num_output_tokens,
        )

    def _log_dp_rank_balance(
        self,
        rank_stats_list: List[Optional[SchedulerStats]],
        total_running_reqs: int,
        total_waiting_reqs: int,
    ) -> None:
        """Log per-rank request distribution and KV cache usage to detect DP imbalance."""
        if self.dp_size <= 1 or not self.collect_stats:
            return

        now = time()
        interval = getattr(vllm_envs, "VLLM_LOG_STATS_INTERVAL", 10.0)
        if now - self._last_dp_balance_log_time < interval:
            return

        self._last_dp_balance_log_time = now

        rank_running = [
            rs.num_running_reqs if rs is not None else 0
            for rs in rank_stats_list
        ]
        rank_waiting = [
            rs.num_waiting_reqs if rs is not None else 0
            for rs in rank_stats_list
        ]
        rank_kv = [
            rs.kv_cache_usage if rs is not None else 0.0
            for rs in rank_stats_list
        ]
        kv_str = ", ".join(f"{u * 100:.1f}%" for u in rank_kv)

        log_fn = (logger.info if (total_running_reqs > 0
                                  or total_waiting_reqs > 0) else logger.debug)
        log_fn(
            "[DP Rank Balance] Running: %s (total=%d, min=%d, max=%d) | "
            "Waiting: %s (total=%d) | KV: [%s]",
            rank_running,
            total_running_reqs,
            min(rank_running) if rank_running else 0,
            max(rank_running) if rank_running else 0,
            rank_waiting,
            total_waiting_reqs,
            kv_str,
        )

    def _combine_attn_dp_perf_stats(
        self,
        rank_outputs: Optional[List[SchedulerOutput]],
    ) -> Optional[PerfStats]:
        """Compute per-chip PerfStats under Attention DP (pure-TP FFN/unembed).

        Per model-DP replica (`tp_total = tp_attn * attn_dp_size`), `attn` is
        summed per rank (`ModelMetrics` divides by `tp_total`, giving exact
        per-chip FLOPs, replicated `W_attn / tp_attn` weights, and KV bytes)
        while `ffn`/`unembed` are evaluated once on the merged replica context.
        """
        if (self._attn_dp_perf_metrics is None or rank_outputs is None
                or len(rank_outputs) != self.dp_size
                or all(o.total_num_scheduled_tokens == 0
                       for o in rank_outputs)):
            return None

        debug = bool(vllm_envs.VLLM_DEBUG_MFU_METRICS)
        t0 = time() if debug else 0.0
        group_size = self.dp_size // self.model_dp_size
        total_flops = total_read = total_write = 0
        flops_bd: Dict[str, int] = {}
        read_bd: Dict[str, int] = {}
        write_bd: Dict[str, int] = {}

        for replica_idx in range(self.model_dp_size):
            group = rank_outputs[replica_idx * group_size:
                                 (replica_idx + 1) * group_size]
            if all(o.total_num_scheduled_tokens == 0 for o in group):
                continue
            rank_ctxs = [_build_execution_context([o]) for o in group]
            merged_ctx = _build_execution_context(group)
            for metric in self._attn_dp_perf_metrics.metrics:
                comp = metric.component_type()
                ctxs = rank_ctxs if comp == "attn" else (merged_ctx, )
                for ctx in ctxs:
                    if not debug:
                        total_flops += metric.get_num_flops(ctx, True)
                        total_read += metric.get_read_bytes(ctx, True)
                        total_write += metric.get_write_bytes(ctx, True)
                        continue
                    for dst, src in (
                        (flops_bd, metric.get_num_flops_breakdown(ctx, True)),
                        (read_bd, metric.get_read_bytes_breakdown(ctx, True)),
                        (write_bd, metric.get_write_bytes_breakdown(ctx, True)),
                    ):
                        for k, v in src.items():
                            pk = f"{comp}.{k}"
                            dst[pk] = dst.get(pk, 0) + v

        debug_stats: Optional[DebugPerfStats] = None
        if debug:
            total_flops = sum(flops_bd.values())
            total_read = sum(read_bd.values())
            total_write = sum(write_bd.values())
            all_ctx = _build_execution_context(rank_outputs)
            div = lambda d: {k: v // self.model_dp_size for k, v in d.items()}
            debug_stats = DebugPerfStats(
                calc_duration=time() - t0,
                num_prefill_requests=all_ctx.num_prefill_requests,
                num_decode_requests=all_ctx.num_decode_requests,
                context_breakdown={
                    f.name: v
                    for f in fields(all_ctx)
                    if isinstance((v := getattr(all_ctx, f.name)), int)
                    and not isinstance(v, bool)
                },
                num_flops_per_gpu_breakdown=div(flops_bd),
                num_read_bytes_per_gpu_breakdown=div(read_bd),
                num_write_bytes_per_gpu_breakdown=div(write_bd),
            )
        return PerfStats(
            num_flops_per_gpu=total_flops // self.model_dp_size,
            num_read_bytes_per_gpu=total_read // self.model_dp_size,
            num_write_bytes_per_gpu=total_write // self.model_dp_size,
            debug_stats=debug_stats,
        )

    def _combine_perf_stats(
        self,
        rank_stats_list: List[Optional[SchedulerStats]],
        rank_outputs: Optional[List[SchedulerOutput]] = None,
    ) -> Optional[PerfStats]:
        """Combine per-rank PerfStats across DP ranks.

        Under Pure Model DP (`dp_size == model_dp_size`), each rank owns
        distinct `tp_size` chips reading its own weights, so
        `sum(ranks) // self.dp_size` is exact (idle ranks with `perf_stats=None`
        contribute 0, matching `avg_kv_cache_usage`).

        Under Attention DP (`dp_size != model_dp_size`), delegates to
        `_combine_attn_dp_perf_stats()`, which uses `ModelMetrics` component
        breakdowns for pure-TP FFN/unembed and returns `None` when EP /
        `attn_dp_expert` is active or per-step `rank_outputs` are unavailable.
        """
        if self.dp_size <= 0:
            return None
        if self.dp_size != self.model_dp_size:
            return self._combine_attn_dp_perf_stats(rank_outputs)
        total_flops_per_gpu = 0
        total_read_bytes_per_gpu = 0
        total_write_bytes_per_gpu = 0
        has_perf_stats = False
        has_debug_stats = False
        total_calc_duration = 0.0
        total_prefill_reqs = 0
        total_decode_reqs = 0
        total_ctx_breakdown: Dict[str, int] = {}
        total_flops_breakdown: Dict[str, int] = {}
        total_read_breakdown: Dict[str, int] = {}
        total_write_breakdown: Dict[str, int] = {}
        for rank_stats in rank_stats_list:
            if rank_stats is not None and rank_stats.perf_stats is not None:
                ps = rank_stats.perf_stats
                total_flops_per_gpu += ps.num_flops_per_gpu
                total_read_bytes_per_gpu += ps.num_read_bytes_per_gpu
                total_write_bytes_per_gpu += ps.num_write_bytes_per_gpu
                has_perf_stats = True
                if ps.debug_stats is not None:
                    ds = ps.debug_stats
                    has_debug_stats = True
                    total_calc_duration += ds.calc_duration
                    total_prefill_reqs += ds.num_prefill_requests
                    total_decode_reqs += ds.num_decode_requests
                    for dst, src in (
                        (total_ctx_breakdown, ds.context_breakdown),
                        (total_flops_breakdown,
                         ds.num_flops_per_gpu_breakdown),
                        (total_read_breakdown,
                         ds.num_read_bytes_per_gpu_breakdown),
                        (total_write_breakdown,
                         ds.num_write_bytes_per_gpu_breakdown),
                    ):
                        if src:
                            for k, v in src.items():
                                dst[k] = dst.get(k, 0) + v
        if not has_perf_stats:
            return None
        combined_debug_stats: Optional[DebugPerfStats] = None
        if has_debug_stats:
            combined_debug_stats = DebugPerfStats(
                calc_duration=total_calc_duration,
                num_prefill_requests=total_prefill_reqs,
                num_decode_requests=total_decode_reqs,
                context_breakdown=total_ctx_breakdown,
                num_flops_per_gpu_breakdown={
                    k: v // self.dp_size
                    for k, v in total_flops_breakdown.items()
                },
                num_read_bytes_per_gpu_breakdown={
                    k: v // self.dp_size
                    for k, v in total_read_breakdown.items()
                },
                num_write_bytes_per_gpu_breakdown={
                    k: v // self.dp_size
                    for k, v in total_write_breakdown.items()
                },
            )
        return PerfStats(
            num_flops_per_gpu=total_flops_per_gpu // self.dp_size,
            num_read_bytes_per_gpu=total_read_bytes_per_gpu // self.dp_size,
            num_write_bytes_per_gpu=total_write_bytes_per_gpu // self.dp_size,
            debug_stats=combined_debug_stats,
        )

    def _combine_scheduler_stats(
        self,
        rank_stats_list: List[Optional[SchedulerStats]],
        rank_outputs: Optional[List[SchedulerOutput]] = None,
    ) -> Optional[SchedulerStats]:
        """Combine SchedulerStats from all DP rank schedulers.

        The per-rank stats are extracted from the workers' update_from_output
        results, where the base scheduler's make_stats() already collected
        and reset the prefix cache stats.
        """
        total_running_reqs = 0
        total_waiting_reqs = 0
        total_skipped_waiting_reqs = 0
        total_preempted_reqs = 0
        total_kv_cache_usage = 0.0

        combined_prefix_cache_stats = PrefixCacheStats()
        combined_connector_prefix_cache_stats: Optional[
            PrefixCacheStats] = None
        combined_spec_decoding_stats: Optional[SpecDecodingStats] = None
        combined_iteration_records = []
        has_any_stats = False

        for rank_stats in rank_stats_list:
            if rank_stats is None:
                continue
            has_any_stats = True

            total_running_reqs += rank_stats.num_running_reqs
            total_waiting_reqs += rank_stats.num_waiting_reqs
            total_skipped_waiting_reqs += rank_stats.num_skipped_waiting_reqs
            total_preempted_reqs += rank_stats.num_preempted_reqs
            total_kv_cache_usage += rank_stats.kv_cache_usage
            if rank_stats.iteration_records:
                combined_iteration_records.extend(rank_stats.iteration_records)

            # Combine prefix cache stats
            if rank_stats.prefix_cache_stats:
                combined_prefix_cache_stats.reset = (
                    combined_prefix_cache_stats.reset
                    or rank_stats.prefix_cache_stats.reset)
                combined_prefix_cache_stats.requests += (
                    rank_stats.prefix_cache_stats.requests)
                combined_prefix_cache_stats.queries += (
                    rank_stats.prefix_cache_stats.queries)
                combined_prefix_cache_stats.hits += (
                    rank_stats.prefix_cache_stats.hits)

            # Combine connector prefix cache stats
            if rank_stats.connector_prefix_cache_stats:
                if combined_connector_prefix_cache_stats is None:
                    combined_connector_prefix_cache_stats = PrefixCacheStats()
                combined_connector_prefix_cache_stats.reset = (
                    rank_stats.connector_prefix_cache_stats.reset)
                combined_connector_prefix_cache_stats.requests += (
                    rank_stats.connector_prefix_cache_stats.requests)
                combined_connector_prefix_cache_stats.queries += (
                    rank_stats.connector_prefix_cache_stats.queries)
                combined_connector_prefix_cache_stats.hits += (
                    rank_stats.connector_prefix_cache_stats.hits)

            # Combine spec decoding stats.
            rank_spec = rank_stats.spec_decoding_stats
            if rank_spec is not None:
                if combined_spec_decoding_stats is None:
                    combined_spec_decoding_stats = SpecDecodingStats.new(
                        rank_spec.num_spec_tokens)
                combined_spec_decoding_stats.num_drafts += rank_spec.num_drafts
                combined_spec_decoding_stats.num_draft_tokens += (
                    rank_spec.num_draft_tokens)
                combined_spec_decoding_stats.num_verified_tokens += (
                    rank_spec.num_verified_tokens)
                combined_spec_decoding_stats.num_accepted_tokens += (
                    rank_spec.num_accepted_tokens)
                for i, v in enumerate(rank_spec.num_verified_tokens_per_pos):
                    combined_spec_decoding_stats.num_verified_tokens_per_pos[
                        i] += v
                for i, v in enumerate(rank_spec.num_accepted_tokens_per_pos):
                    combined_spec_decoding_stats.num_accepted_tokens_per_pos[
                        i] += v

        if not has_any_stats:
            return None

        # Average KV cache usage across ranks
        num_ranks = len(rank_stats_list)
        avg_kv_cache_usage = (total_kv_cache_usage /
                              num_ranks if num_ranks else 0.0)

        self._log_dp_rank_balance(rank_stats_list, total_running_reqs,
                                  total_waiting_reqs)

        return SchedulerStats(
            num_running_reqs=total_running_reqs,
            num_waiting_reqs=total_waiting_reqs,
            num_skipped_waiting_reqs=total_skipped_waiting_reqs,
            num_preempted_reqs=total_preempted_reqs,
            kv_cache_usage=avg_kv_cache_usage,
            iteration_records=combined_iteration_records,
            prefix_cache_stats=combined_prefix_cache_stats,
            connector_prefix_cache_stats=combined_connector_prefix_cache_stats,
            spec_decoding_stats=combined_spec_decoding_stats,
            perf_stats=self._combine_perf_stats(rank_stats_list,
                                                rank_outputs=rank_outputs),
        )

    def get_grammar_bitmask(
        self,
        scheduler_output: DPSchedulerOutput,
    ) -> GrammarOutput | None:
        """
        Generate grammar bitmask for structured output requests across all DP ranks.

        This method calls get_grammar_bitmask on each underlying scheduler and
        combines their outputs, similar to how other operations are handled.
        """
        # Use the most recent cached outputs from the schedule() call
        if not self.cached_schedulers_output:
            return None

        # A rank's scheduler returns None from get_grammar_bitmask when its
        # own SchedulerOutput has no structured-output requests, so when no
        # rank has any, the combined answer is None: skip the 2 x dp_size
        # IPC round trips.
        if not any(rank_output.has_structured_output_requests
                   for rank_output in self.cached_schedulers_output[-1]):
            return None

        combined_structured_output_request_ids = []
        combined_bitmasks = []

        # Get grammar bitmask from each DP rank scheduler
        for rank in range(self.dp_size):
            self._send_command(rank, SchedulerCommand.GET_GRAMMAR_BITMASK)
        for rank in range(self.dp_size):
            grammar_output = self._get_result(
                rank, SchedulerCommand.GET_GRAMMAR_BITMASK)
            if grammar_output is not None:
                combined_structured_output_request_ids.extend(
                    grammar_output.structured_output_request_ids)
                combined_bitmasks.append(grammar_output.grammar_bitmask)

        if not combined_structured_output_request_ids:
            return None

        # Combine bitmasks - concatenate along the batch dimension
        if len(combined_bitmasks) == 1:
            combined_bitmask = combined_bitmasks[0]
        else:
            combined_bitmask = torch.cat(combined_bitmasks, dim=0)

        return GrammarOutput(combined_structured_output_request_ids,
                             combined_bitmask)

    @time_function
    def update_from_output(
        self, scheduler_output: DPSchedulerOutput,
        model_runner_output: ModelRunnerOutput
    ) -> dict[int, EngineCoreOutputs]:
        """
        Update all DP rank schedulers based on model runner output.

        We need to route the model runner output to the appropriate scheduler
        based on which rank each request belongs to.
        """
        # Split model output by DP rank (each rank gets only its req_ids).
        rank_model_outputs = self._split_model_output_by_rank(
            scheduler_output, model_runner_output)
        rank_outputs = self.cached_schedulers_output.popleft()

        for rank in range(self.dp_size):
            rank_output = rank_model_outputs[rank]
            self._send_command(rank, SchedulerCommand.UPDATE_FROM_OUTPUT,
                               rank_output)

        all_results = self._collect_results_unordered(
            SchedulerCommand.UPDATE_FROM_OUTPUT)

        combined_engine_outputs = defaultdict(list)
        rank_scheduler_stats: List[Optional[SchedulerStats]] = []
        for rank in range(self.dp_size):
            rank_engine_outputs = all_results[rank]
            rank_stats = None
            for client_idx, engine_output in rank_engine_outputs.items():
                combined_engine_outputs[client_idx].append(engine_output)
                if engine_output.scheduler_stats is not None:
                    rank_stats = engine_output.scheduler_stats
            rank_scheduler_stats.append(rank_stats)

        # Combine scheduler stats from all DP ranks
        combined_stats = self._combine_scheduler_stats(
            rank_scheduler_stats, rank_outputs=rank_outputs)

        # Clean up finished requests from DP tracking
        self._cleanup_finished_requests(scheduler_output.finished_req_ids)

        # Return combined EngineCoreOutput
        stats_attached = False
        for client_idx, engine_outputs in combined_engine_outputs.items():
            combined_output = EngineCoreOutputs()
            outputs = []
            finished_requests = set()
            for engine_output in engine_outputs:
                outputs.extend(engine_output.outputs)
                if engine_output.finished_requests:
                    finished_requests.update(engine_output.finished_requests)
            combined_output.engine_index = engine_outputs[0].engine_index
            combined_output.outputs = outputs
            combined_output.finished_requests = finished_requests
            # Sample logprobs ride on the batch, not on each output, since
            # vllm-project/vllm#67506; merge them in the same output order.
            combined_output.packed_logprobs = _merge_packed_logprobs(
                engine_outputs)
            # Attach combined stats to only the first client output
            # (matching the base scheduler behavior)
            if not stats_attached and combined_stats is not None:
                combined_output.scheduler_stats = combined_stats
                stats_attached = True
            combined_engine_outputs[client_idx] = combined_output

        return combined_engine_outputs

    @staticmethod
    def _slice_logprobs(
        global_logprobs: LogprobsLists,
        global_indices: list[int],
    ) -> LogprobsLists:
        """Slice a global LogprobsLists to only the given request indices."""
        cu = global_logprobs.cu_num_generated_tokens
        if cu is None:
            # Arrays indexed directly by req_index — just fancy-index rows.
            idx = np.array(global_indices, dtype=np.intp)
            return LogprobsLists(
                logprob_token_ids=global_logprobs.logprob_token_ids[idx],
                logprobs=global_logprobs.logprobs[idx],
                sampled_token_ranks=global_logprobs.sampled_token_ranks[idx],
                cu_num_generated_tokens=None,
            )

        # Variable-length layout: rebuild slices + compact cumulative offsets.
        total = global_logprobs.logprob_token_ids.shape[0]
        slices = []
        new_cu = [0]
        for gi in global_indices:
            start = cu[gi]
            end = cu[gi + 1] if gi + 1 < len(cu) else total
            slices.append((start, end))
            new_cu.append(new_cu[-1] + (end - start))

        def _gather(arr):
            parts = [arr[s:e] for s, e in slices]
            return np.concatenate(parts, axis=0) if parts else arr[:0]

        return LogprobsLists(
            logprob_token_ids=_gather(global_logprobs.logprob_token_ids),
            logprobs=_gather(global_logprobs.logprobs),
            sampled_token_ranks=_gather(global_logprobs.sampled_token_ranks),
            cu_num_generated_tokens=new_cu,
        )

    def _split_model_output_by_rank(
            self, scheduler_output: DPSchedulerOutput,
            global_model_output: ModelRunnerOutput) -> List[ModelRunnerOutput]:
        """Split the model runner output by DP rank for individual scheduler updates."""
        g = global_model_output  # short alias
        aux_output = g.aux_output_connector_output

        outputs = []
        # ModelRunnerOutput fields are indexed by position in req_ids.
        global_req_id_to_index = {rid: i for i, rid in enumerate(g.req_ids)}

        for rank in range(self.dp_size):
            req_ids = scheduler_output.req_ids_per_rank.get(rank, [])

            # Map each rank-local index to the corresponding global index.
            global_indices = [global_req_id_to_index[rid] for rid in req_ids]

            rank_model_runner_output = ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=(
                    [g.sampled_token_ids[i]
                     for i in global_indices] if g.sampled_token_ids else []),
                logprobs=(self._slice_logprobs(g.logprobs, global_indices) if
                          g.logprobs is not None and global_indices else None),
                prompt_logprobs_dict={
                    rid: g.prompt_logprobs_dict[rid]
                    for rid in req_ids if rid in g.prompt_logprobs_dict
                },
                pooler_output=([g.pooler_output[i] for i in global_indices]
                               if g.pooler_output else None),
                num_nans_in_logits=({
                    rid: g.num_nans_in_logits[rid]
                    for rid in req_ids if rid in g.num_nans_in_logits
                } if g.num_nans_in_logits else None),
                kv_connector_output=g.kv_connector_output,
                aux_output_connector_output=(None if aux_output is None else {
                    rid: aux_output[rid]
                    for rid in req_ids if rid in aux_output
                }),
                iteration_records=(list(g.iteration_records) if rank == 0
                                   and g.iteration_records else []),
            )
            outputs.append(rank_model_runner_output)

        return outputs

    def _cleanup_finished_requests(self, finished_req_ids: set[str]) -> None:
        """Remove finished requests from our DP rank assignment tracking."""
        for req_id in finished_req_ids:
            self.assigned_dp_rank.pop(req_id, None)

    def has_request(self, request_id: str) -> bool:
        """Check if the scheduler holds the request across pending and DP ranks."""
        if any(r.request_id == request_id for r in self._pending_new_requests):
            return True
        rank = self.assigned_dp_rank.get(request_id)
        if rank is None:
            return False
        self._send_command(rank, SchedulerCommand.HAS_REQUEST, request_id)
        return self._get_result(rank, SchedulerCommand.HAS_REQUEST)

    def finish_requests(self, request_ids,
                        finished_status) -> List[FinishedRequestInfo]:
        """Forward request finish signals to the appropriate DP rank schedulers."""
        if isinstance(request_ids, str):
            request_ids = [request_ids]
        elif request_ids is None:
            request_ids = list(self.assigned_dp_rank.keys()) + [
                r.request_id for r in self._pending_new_requests
            ]

        # If any request is still held in the pending queue, drop it.
        finished: List[FinishedRequestInfo] = []
        if self._pending_new_requests:
            request_id_set = set(request_ids)
            kept = []
            for r in self._pending_new_requests:
                if r.request_id in request_id_set:
                    finished.append(
                        FinishedRequestInfo(r.request_id, r.client_index))
                else:
                    kept.append(r)
            self._pending_new_requests = kept

        # Route finish signals to appropriate schedulers
        rank_request_ids = defaultdict(list)
        for req_id in request_ids:
            if req_id not in self.assigned_dp_rank:
                continue
            rank = self.assigned_dp_rank[req_id]
            rank_request_ids[rank].append(req_id)

        # Forward to each scheduler
        for rank, req_ids in rank_request_ids.items():
            self._send_command(rank, SchedulerCommand.FINISH_REQUESTS,
                               (req_ids, finished_status))
        for rank in rank_request_ids:
            finished.extend(
                FinishedRequestInfo(req_id, client_index)
                for req_id, client_index in self._get_result(
                    rank, SchedulerCommand.FINISH_REQUESTS))
        return finished

    def get_num_unfinished_requests(self) -> int:
        """Get total number of unfinished requests across all DP ranks.

        Also including any pending requests that haven't been dispatched
        to a per-rank scheduler yet. Like vLLM's Scheduler, returns 0 when
        PAUSED_ALL (so the engine stops stepping) and excludes queued requests
        when PAUSED_NEW.
        """
        if self._pause_state == PauseState.PAUSED_ALL:
            return 0

        for rank in range(self.dp_size):
            self._send_command(rank,
                               SchedulerCommand.GET_NUM_UNFINISHED_REQUESTS)

        # Pending requests are not dispatched to a rank yet, so they are
        # queued while PAUSED_NEW. Each rank applies the pause to its own
        # requests.
        total = (0 if self._pause_state == PauseState.PAUSED_NEW else len(
            self._pending_new_requests))
        for rank in range(self.dp_size):
            count = self._get_result(
                rank, SchedulerCommand.GET_NUM_UNFINISHED_REQUESTS)
            total += count
        return total

    def has_finished_requests(self) -> bool:
        """Check if any DP rank has finished requests."""
        for rank in range(self.dp_size):
            self._send_command(rank, SchedulerCommand.HAS_FINISHED_REQUESTS)

        has_finished_any = False
        for rank in range(self.dp_size):
            has_finished_any |= self._get_result(
                rank, SchedulerCommand.HAS_FINISHED_REQUESTS)
        return has_finished_any

    def get_request_counts(self) -> Tuple[int, int]:
        """Get total (running, waiting) request counts across all DP ranks."""
        for rank in range(self.dp_size):
            self._send_command(rank, SchedulerCommand.GET_REQUEST_COUNTS)

        total_running = 0
        total_waiting = 0
        for rank in range(self.dp_size):
            running, waiting = self._get_result(
                rank, SchedulerCommand.GET_REQUEST_COUNTS)
            total_running += running
            total_waiting += waiting
        return total_running, total_waiting

    def reset_prefix_cache(
        self,
        reset_running_requests: bool = False,
        reset_connector: bool = False,
    ) -> bool:
        """Reset prefix cache for all DP rank schedulers."""
        for rank in range(self.dp_size):
            self._send_command(rank, SchedulerCommand.RESET_PREFIX_CACHE,
                               (reset_running_requests, reset_connector))

        all_success = True
        for rank in range(self.dp_size):
            success = self._get_result(rank,
                                       SchedulerCommand.RESET_PREFIX_CACHE)
            all_success &= success
        return all_success

    def reset_encoder_cache(self) -> None:
        """Reset encoder cache for all DP rank schedulers."""
        for rank in range(self.dp_size):
            self._send_command(rank, SchedulerCommand.RESET_ENCODER_CACHE)

        for rank in range(self.dp_size):
            self._get_result(rank, SchedulerCommand.RESET_ENCODER_CACHE)

    @property
    def pause_state(self) -> PauseState:
        """Get the pause state from the first DP rank scheduler.

        All ranks share the same pause state, so we only need to query one.
        """
        self._send_command(0, SchedulerCommand.GET_PAUSE_STATE)
        return self._get_result(0, SchedulerCommand.GET_PAUSE_STATE)

    def set_pause_state(self, pause_state: PauseState) -> None:
        """Set pause state for all DP rank schedulers."""
        for rank in range(self.dp_size):
            self._send_command(rank, SchedulerCommand.SET_PAUSE_STATE,
                               pause_state)

        for rank in range(self.dp_size):
            self._get_result(rank, SchedulerCommand.SET_PAUSE_STATE)
        self._pause_state = pause_state

    def make_stats(self,
                   spec_decoding_stats=None,
                   kv_connector_stats=None) -> Optional[SchedulerStats]:
        """Combine stats from all DP rank schedulers."""
        if not self.collect_stats:
            return None

        # Aggregate stats from all schedulers
        total_running_reqs = 0
        total_waiting_reqs = 0
        total_skipped_waiting_reqs = 0
        total_preempted_reqs = 0
        total_kv_cache_usage = 0.0

        combined_prefix_cache_stats = PrefixCacheStats()
        combined_connector_prefix_cache_stats: Optional[
            PrefixCacheStats] = None

        for rank in range(self.dp_size):
            self._send_command(rank, SchedulerCommand.MAKE_STATS,
                               (spec_decoding_stats, kv_connector_stats))

        rank_stats_list = []
        for rank in range(self.dp_size):
            rank_stats = self._get_result(rank, SchedulerCommand.MAKE_STATS)
            rank_stats_list.append(rank_stats)
            if rank_stats is None:
                continue

            total_running_reqs += rank_stats.num_running_reqs
            total_waiting_reqs += rank_stats.num_waiting_reqs
            total_skipped_waiting_reqs += rank_stats.num_skipped_waiting_reqs
            total_preempted_reqs += rank_stats.num_preempted_reqs
            total_kv_cache_usage += rank_stats.kv_cache_usage

            # Combine prefix cache stats
            if rank_stats.prefix_cache_stats:
                combined_prefix_cache_stats.reset = rank_stats.prefix_cache_stats.reset
                combined_prefix_cache_stats.requests += rank_stats.prefix_cache_stats.requests
                combined_prefix_cache_stats.queries += rank_stats.prefix_cache_stats.queries
                combined_prefix_cache_stats.hits += rank_stats.prefix_cache_stats.hits

            # Combine connector prefix cache stats
            if rank_stats.connector_prefix_cache_stats:
                if combined_connector_prefix_cache_stats is None:
                    combined_connector_prefix_cache_stats = PrefixCacheStats()
                combined_connector_prefix_cache_stats.reset = rank_stats.connector_prefix_cache_stats.reset
                combined_connector_prefix_cache_stats.requests += rank_stats.connector_prefix_cache_stats.requests
                combined_connector_prefix_cache_stats.queries += rank_stats.connector_prefix_cache_stats.queries
                combined_connector_prefix_cache_stats.hits += rank_stats.connector_prefix_cache_stats.hits

        # Average KV cache usage across ranks
        avg_kv_cache_usage = total_kv_cache_usage / self.dp_size if self.dp_size else 0.0

        self._log_dp_rank_balance(rank_stats_list, total_running_reqs,
                                  total_waiting_reqs)

        return SchedulerStats(
            num_running_reqs=total_running_reqs,
            num_waiting_reqs=total_waiting_reqs,
            num_skipped_waiting_reqs=total_skipped_waiting_reqs,
            num_preempted_reqs=total_preempted_reqs,
            kv_cache_usage=avg_kv_cache_usage,
            prefix_cache_stats=combined_prefix_cache_stats,
            connector_prefix_cache_stats=combined_connector_prefix_cache_stats,
            spec_decoding_stats=spec_decoding_stats,
            kv_connector_stats=kv_connector_stats.data
            if kv_connector_stats else None,
            perf_stats=self._combine_perf_stats(rank_stats_list),
        )

    def update_draft_token_ids(self, draft_token_ids) -> None:
        """Forward draft token updates to the appropriate DP rank schedulers."""
        # Group draft tokens by DP rank based on request assignments
        rank_draft_tokens = defaultdict(lambda: {
            "req_ids": [],
            "draft_token_ids": []
        })

        for req_id, tokens in zip(draft_token_ids.req_ids,
                                  draft_token_ids.draft_token_ids):
            if req_id in self.assigned_dp_rank:
                rank = self.assigned_dp_rank[req_id]
                rank_draft_tokens[rank]["req_ids"].append(req_id)
                rank_draft_tokens[rank]["draft_token_ids"].append(tokens)

        for rank, draft_data in rank_draft_tokens.items():
            # Create a draft_token_ids object for this rank (mock structure)
            rank_draft_token_ids = type(draft_token_ids)(
                req_ids=draft_data["req_ids"],
                draft_token_ids=draft_data["draft_token_ids"])
            self._send_command(rank, SchedulerCommand.UPDATE_DRAFT_TOKEN_IDS,
                               rank_draft_token_ids)
            self._get_result(rank, SchedulerCommand.UPDATE_DRAFT_TOKEN_IDS)

    def update_draft_token_ids_in_output(
            self, draft_token_ids: "DraftTokenIds",
            scheduler_output: "SchedulerOutput") -> None:
        """Not implemented for DPScheduler."""
        raise NotImplementedError(
            "update_draft_token_ids_in_output is not implemented for DPScheduler."
        )

    def shutdown(self) -> None:
        """Shutdown all DP rank scheduler worker processes."""
        atexit.unregister(self._atexit_cleanup)
        self._unsent_requests.clear()  # never sent: ranks may be dead

        # Send shutdown command to all workers, skipping dead ones
        for rank in range(self.dp_size):
            if not self.processes[rank].is_alive():
                logger.warning(
                    f"Rank {rank}: Worker process already terminated "
                    f"(exit code {self.processes[rank].exitcode}), "
                    "skipping shutdown command.")
                continue
            self._send_command(rank, SchedulerCommand.SHUTDOWN)

        # Wait for acknowledgment (blocking), skipping dead ones
        for rank in range(self.dp_size):
            if not self.processes[rank].is_alive():
                continue
            try:
                self._get_result(rank, SchedulerCommand.SHUTDOWN)
            except (RuntimeError, OSError, SchedulerWorkerError) as e:
                logger.warning(
                    f"Rank {rank}: Failed to get shutdown acknowledgment: {e}")

        # Terminate and join all processes
        for process in self.processes:
            process.join(timeout=5.0)
            if process.is_alive():
                try:
                    os.kill(process.pid, signal.SIGKILL)
                except OSError:
                    pass
                process.join(timeout=1.0)

        # Close all pipe connections
        for rank in range(self.dp_size):
            try:
                self.input_conns[rank].close()
            except OSError:
                pass
            try:
                self.output_conns[rank].close()
            except OSError:
                pass

        # Restore original pickle
        _disable_cloudpickle()


def update_vllm_config_for_dp_scheduler(vllm_config: Any) -> None:
    """
    Update vLLM configuration to use DPScheduler when DP size > 1.
    """
    dp_size = vllm_config.sharding_config.total_dp_size

    if dp_size > 1:
        if vllm_config.scheduler_config.async_scheduling:
            vllm_config.scheduler_config._original_scheduler_cls = AsyncScheduler
        else:
            vllm_config.scheduler_config._original_scheduler_cls = Scheduler

        vllm_config.scheduler_config.scheduler_cls = DPScheduler
