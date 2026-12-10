# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Proxy server routes the request to P with max_output_tokens=1

P workflow:
    P recives the request

    P scheduler checks if the prefill is full done in `request_finished()`
    If done:
        P puts the request-id in `scheduler_output.finished_req_ids`
            and puts the request in `scheduler_output.kv_connector_metadata.reqs_to_send`
        P responds the proxy server with `finished_req_ids` and the `kv_transfer_params`
        P worker gets `reqs_to_send` and runs async `_prepare_kv_and_wait()`
    Else:
        P schedules the prefill with multiple turns due to chunked-prefill.

    P worker checks if the request has been pulled by D
    If done:
        P worker puts the request-id in `done_sending()`
        P scheduler frees blocks for the requet in done sending.
    Else:
        P holds the blocks for the request until it's pulled by D

    (
        One scheduler step can finish:
            scheduler RUNNING -> connector reqs_to_send -> worker prefill -> output
        The waiting buffer will get freed after notified by D or expired.
    )

Proxy server recives the response from P and forwards it to D

D workflow:
    D recives the request

    D scheduler calculates the num of tokens needing to pull from P in `get_num_new_matched_tokens()`
    D checks if need to pull from P
    If true:
        D puts the request in `scheduler_output.kv_connector_metadata.reqs_to_load`
        D worker gets `reqs_to_load` and runs `_pull_and_write_kv()` in separate threads (to be async)
        D worker checks if the async loading is done:
            If done:
                D worker puts the request-id in `done_recving`.
                D scheduler then knows the request can be scheduled for decoding now. The model decode
                  will happen in the next scheduler step.
            Else:
                D worker handles other requests first.
    Else (too short prompt, full local prefix-cache):
        D still needs to puts the request in `reqs_to_load` but with None metadata, because D needs to
            notify P the prefilled KV cache is no longer needed and can be freed in P.

    (
        Two scheduler steps can finish:
            scheduler WAITING_FOR_REMOTE_KVS -> connector reqs_to_load -> worker wait for pulling
            worker pulling done, notify P to free blocks
            scheduler RUNNING -> connector reqs_to_load=None -> worker decode -> output
        The waiting buffer will get freed after notified by D or expired.
    )
"""

import copy
import datetime
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional
from uuid import uuid4

import jax
import jax.numpy as jnp
import numpy as np
import zmq
from jax.experimental.transfer import start_transfer_server
from jax.sharding import Mesh
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorMetadata, KVConnectorRole)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics, KVConnectorStats, PromMetric, PromMetricT)
from vllm.utils.math_utils import round_down
from vllm.utils.network_utils import (is_valid_ipv6_address, make_zmq_path,
                                      make_zmq_socket)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.request import Request

import tpu_inference.distributed.utils as dist_utils
from tpu_inference import envs
from tpu_inference.distributed.host_kv_pool import HostKVPool
from tpu_inference.distributed.kv_transfer import (copy_to_host,
                                                   multi_layer_copy)
from tpu_inference.distributed.tpu_connector_stats import (
    TpuKVConnectorPromMetrics, TpuKVConnectorStats)
from tpu_inference.logger import init_logger
from tpu_inference.runner.tpu_runner import TPUModelRunner
from tpu_inference.runner.utils import (get_kv_transfer_metadata,
                                        trim_request_id_suffix)
from tpu_inference.utils import device_array

ReqId = str

# Feature requests:
# 1. support async pulling natively
# 2. partial pulling (like RDMA)
# 3. non-blocking jax array read/write

logger = init_logger(__name__)


@dataclass
class SendMeta:
    uuid: int
    # `list[int]`       used for non-HMA connector
    # `list[list[int]]` used for HMA connector (per-kv-cache-group)
    local_block_ids: list[int] | list[list[int]]
    expiration_time: float
    bucket_size: int | None = None


@dataclass
class LoadMeta:
    uuid: int
    # `list[int]`       used for non-HMA connector.
    # `list[list[int]]` used for HMA connector (per-kv-cache-group).
    local_block_ids: list[int] | list[list[int]] | None
    remote_block_ids: list[int] | list[list[int]] | None
    remote_host: str | list[str]
    remote_port: int | list[int]
    remote_kv_bucket_size: int | None = None


# The metadata used for communicating between scheduler and worker connectors.
@dataclass
class TPUConnectorMetadata(KVConnectorMetadata):
    reqs_to_send: dict[ReqId, SendMeta] = field(default_factory=dict)
    reqs_to_load: dict[ReqId, LoadMeta] = field(default_factory=dict)


class TPUConnector(KVConnectorBase_V1):

    def __init__(self, vllm_config: VllmConfig, role: KVConnectorRole,
                 kv_cache_config: KVCacheConfig):
        super().__init__(vllm_config, role, kv_cache_config)
        assert vllm_config.kv_transfer_config is not None
        self._connector_metadata = None

        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = \
                TPUConnectorScheduler(vllm_config)
            self.connector_worker = None
        elif role == KVConnectorRole.WORKER:
            self.connector_scheduler = None
            self.connector_worker = TPUConnectorWorker(vllm_config)

    ############################################################
    # Scheduler Side Methods
    ############################################################
    def get_num_new_matched_tokens(
            self, request: "Request",
            num_computed_tokens: int) -> tuple[int, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens)

    def update_state_after_alloc(self, request: "Request",
                                 blocks: "KVCacheBlocks",
                                 num_external_tokens: int):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.update_state_after_alloc(
            request, blocks, num_external_tokens)

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> TPUConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta()

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, block_ids)

    def get_finished_count(self) -> int:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_finished_count()

    ############################################################
    # Worker Side Methods
    ############################################################
    def register_kv_caches(self, kv_caches: list[jax.Array]):
        """
        We don't register kv_caches in connector, we call `register_runner` and
        use runner.kv_caches directly instead because the ref of runner.kv_caches
        would be reassigned during model forward.
        """
        pass

    def register_runner(self, runner: TPUModelRunner) -> None:
        assert self.connector_worker is not None
        self.connector_worker.register_runner(runner)

    def start_load_kv(self, _, **kwargs) -> None:
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, TPUConnectorMetadata)
        self.connector_worker.process_send_load(self._connector_metadata)

    def wait_for_layer_load(self, layer_name: str) -> None:
        """TPU connector doesn't support layer wise load."""
        pass

    def save_kv_layer(self, *args, **kwargs) -> None:
        """TPU connector doesn't support layer wise save."""
        pass

    def wait_for_save(self):
        """
        Not useful for TPU, because by the design of vLLM KVConnectorModelRunnerMixin,
        this function is only called when scheduler_output.total_num_scheduled_tokens is not 0.
        But the reqs_to_send is only available after the req finished prefilling where the
        total_num_scheduled_tokens could be 0 if no other running reqs.
        So we run saving logic in `start_load_kv -> process_send_load` instead.
        """
        pass

    def get_finished(self,
                     finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        assert self.connector_worker is not None
        return self.connector_worker.get_finished()

    def get_block_ids_with_load_errors(self) -> set[int]:
        """
        Blocks of requests whose KV pull from P failed. The scheduler fails or
        recomputes those requests according to kv_load_failure_policy.
        """
        if self.connector_worker is None:
            return set()
        return self.connector_worker.get_block_ids_with_load_errors()

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        """
        Get the KV transfer stats for the connector.
        """
        if self.connector_worker is None:
            return None
        return self.connector_worker.get_kv_connector_stats()

    @classmethod
    def build_kv_connector_stats(
            cls,
            data: dict[str, Any] | None = None) -> KVConnectorStats | None:
        return (TpuKVConnectorStats(
            data=data) if data is not None else TpuKVConnectorStats())

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        return TpuKVConnectorPromMetrics(vllm_config, metric_types, labelnames,
                                         per_engine_labelvalues)


class TPUConnectorScheduler():

    def __init__(self, vllm_config: "VllmConfig"):
        self.vllm_config = vllm_config
        self.config = vllm_config.kv_transfer_config
        self.is_producer = self.config.is_kv_producer

        self.block_size = vllm_config.cache_config.block_size

        # This is updated in self.update_state_after_alloc() for D,
        # each request that needs to pull KV cache from remote will be added to it.
        self.reqs_to_send: dict[ReqId, SendMeta] = {}

        # This is updated in self.request_finished() for P,
        # each request that finished prefilling will be added to it.
        self.reqs_to_load: dict[ReqId, LoadMeta] = {}

        self.kv_ip = dist_utils.get_kv_ips()
        self.kv_port = dist_utils.get_kv_ports()
        logger.info(
            f"TPUConnectorScheduler --> kv_ip={self.kv_ip} | kv_port={self.kv_port}"
        )

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        """
        D workers use this to get the number of new tokens
        that can be loaded from remote P workers.
        No-op for P workers.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request

        Returns:
            A tuple with the following elements:
                - The number of tokens that will be loaded from the
                  external KV cache.
                - If async loading. Must be 'False' for TPU connector
                  because TPU pulls KV cache in a blocking way.

        """
        if self.is_producer or not request.kv_transfer_params:
            return 0, False

        # Only trigger 1 KV transfer per request.
        if request.kv_transfer_params.get("do_remote_prefill", True) is False:
            # logger.debug(f"TPUConnector Scheduler skip kv transfer for request {request.request_id} as it already pulled before.")
            return 0, False

        assert num_computed_tokens % self.block_size == 0
        # This rounding logic must be consistent with calculating
        # remote_block_ids in P's request_finished()
        rounded_num_prompt_tokens = round_down(len(request.prompt_token_ids),
                                               self.block_size)
        count = max(rounded_num_prompt_tokens - num_computed_tokens, 0)
        # NOTE(xiang): Although the JAX P2P pulling is a blocking op, we will run it in a
        # separte thread to make it async, so we are safe to return True here.
        if count > 0:
            return count, True
        return 0, False

    def update_state_after_alloc(self, request: "Request",
                                 blocks: "KVCacheBlocks",
                                 num_external_tokens: int):
        """
        Update states after block allocation.
        No-op for P workers.

        Args:
            request (Request): the request object.
            blocks (KVCacheBlocks): the blocks allocated for the request.
            num_external_tokens (int): the number of tokens that will be
                loaded from the external KV cache.
        """
        if self.is_producer or not request.kv_transfer_params:
            return

        params = request.kv_transfer_params
        if num_external_tokens > 0:
            # We need to load KV-cache from remote (partial prefix cache hit).
            local_block_ids = blocks.get_block_ids()[0]

            # NOTE(xiang): D needs to pull the whole prefill blocks from the remote
            # regardless how much ratio the prefix cache hits.
            # The reason is JAX P2P doesn't work as RDMA, instead it works like:
            # P just prepares the whole prefilled data and waits for pulling, then D pulls the
            # whole data. Which means even with partial prefix cache hit on D, D cannot only
            # pull the remaining partial data from P.
            # Unless we implement a side channel to let P know the prefix cache hit info on D,
            # so P can prepare those non-hit KV only, with that we need to change to:
            # local_block_ids = blocks.get_unhashed_block_ids()

            self.reqs_to_load[request.request_id] = LoadMeta(
                uuid=params["uuid"],
                local_block_ids=local_block_ids,
                remote_block_ids=params["remote_block_ids"],
                remote_host=params["remote_host"],
                remote_port=params["remote_port"],
                remote_kv_bucket_size=params.get("remote_kv_bucket_size"),
            )
        else:
            # This branch means two cases:
            # 1. We don't need to load KV-cache from remote because of full local cache.
            # 2. The async pulling is done.
            # In both cases we need to send notification to let P free memory.
            self.reqs_to_load[request.request_id] = LoadMeta(
                uuid=params["uuid"],
                local_block_ids=blocks.get_block_ids()[0],
                remote_block_ids=None,
                remote_host=params["remote_host"],
                remote_port=params["remote_port"],
            )

        # Only trigger 1 KV transfer per request.
        params["do_remote_prefill"] = False

        logger.info(
            f"TPUConnector Scheduler update_state_after_alloc -->  reqs_to_load={self.reqs_to_load}"
        )

    def build_connector_meta(self) -> TPUConnectorMetadata:
        """
        Build the scheduler metadata and pass to the downstream worker.

        This function should NOT modify fields in the scheduler_output.
        Also, calling this function will reset the state of the connector.
        """
        meta = TPUConnectorMetadata()

        if self.is_producer:
            meta.reqs_to_send = self.reqs_to_send
            self.reqs_to_send = {}
        else:
            meta.reqs_to_load = self.reqs_to_load
            self.reqs_to_load = {}

        return meta

    def get_finished_count(self) -> int:
        """
        Return how many workers need pull the kv cache and report back.
        """
        return len(self.kv_ip) if isinstance(self.kv_ip, list) else 1

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        """
        Called when a request has finished, before its blocks are freed.
        No-op for D workers.

        Args:
            request (Request): the request object.
            block_ids: The block IDs allocated for this request and need to be freed.
        Returns:
            True if the request is being saved/sent asynchronously and blocks
            should not be freed until the request_id is returned from
            get_finished().
            Optional KVTransferParams to be included in the request outputs
            returned by the engine.
        """
        if not self.is_producer:
            return False, None

        # Mark the request finished only if the prefill is done and generates 1 output token.
        # The request's max_tokens has been reset to 1, so it must be finished by length capped.
        if request.status != RequestStatus.FINISHED_LENGTH_CAPPED:
            return False, None

        # NOTE(xiang): Get computed blocks rounded by block_size.
        # This indication means for the last partially filled block, we won't bother transfering
        # KV-cache, will just let D run prefill locally.
        all_full = request.num_computed_tokens % self.block_size == 0
        computed_block_ids = block_ids if all_full else block_ids[:-1]

        # If prompt < block_size, no transfer so free blocks immediately.
        delay_free_blocks = len(computed_block_ids) > 0
        if delay_free_blocks:
            uuid = get_uuid()
            expiration_time = time.perf_counter(
            ) + dist_utils.get_p2p_wait_pull_timeout()
            bucket_size = get_kv_transfer_bucket_size(
                len(computed_block_ids),
                max_blocks=_get_max_blocks_per_req(self.vllm_config))
            self.reqs_to_send[request.request_id] = SendMeta(
                uuid=uuid,
                local_block_ids=computed_block_ids,
                expiration_time=expiration_time,
                bucket_size=bucket_size)
            kv_transfer_params = dict(uuid=uuid,
                                      remote_block_ids=computed_block_ids,
                                      remote_kv_bucket_size=bucket_size,
                                      remote_host=self.kv_ip,
                                      remote_port=self.kv_port)
            logger.info(
                f"TPUConnector Scheduler ---->  generated reqs_to_send={self.reqs_to_send} | "
                f"kv_transfer_params={kv_transfer_params}")
        else:
            kv_transfer_params = {}

        return delay_free_blocks, kv_transfer_params


class TPUConnectorWorker:

    def __init__(self, vllm_config: VllmConfig):
        self.vllm_config = vllm_config
        self.config = vllm_config.kv_transfer_config
        self.is_producer = self.config.is_kv_producer

        self.runner: TPUModelRunner = None
        self.mesh: Mesh = None
        self.multi_host = envs.TPU_MULTIHOST_BACKEND == "ray"
        # default value for none distributed scenario
        # when the topology is initialized, runner will update it
        # based on topology_order_id
        self.node_id = 0

        # req_id: (kv, expiration_time, buffer_index)
        self.reqs_wait_pull: dict[ReqId, list[list[jax.Array], float,
                                              int]] = {}
        # req_id: (pull_thread_future, kv, block_ids)
        self.reqs_pulling: dict[ReqId, list[Future, list[jax.Array],
                                            list[int]]] = {}
        # D: local blocks of failed pulls, not yet reported to the scheduler.
        self._invalid_block_ids: set[int] = set()

        # req_id: (kv, indices)
        self.reqs_ready_to_insert: dict[ReqId, tuple[list[jax.Array],
                                                     jax.Array]] = {}
        # the KV cache strafer uuid to request mapping
        # the reason is vllm add prefix + external uuid suffix for each request id
        # for example: prefill req_id:cmpl-cd70b21e-0f2b-46ed-910c-9525f706389a-0-99ae74c8
        # decode req_id:cmpl-cd70b21e-0f2b-46ed-910c-9525f706389a-0-23cb9419
        # this map will use the uuid to query the original request id
        self.kv_pull_uuid_to_req_id_map: dict[int, ReqId] = {}
        # P: "pull done" notifications that arrived before the request was
        # registered with the transfer server (uuid: arrival time). D can
        # notify first when it skips the pull on a full prefix-cache hit.
        self._early_pull_done: dict[int, float] = {}
        # P: serializes KV registration (reqs_wait_pull, the uuid map and
        # await_pull) with the notify listener and get_finished.
        self._pull_done_lock = threading.Lock()

        self.host_ip = dist_utils.get_host_ip()
        self.kv_transfer_port = dist_utils.get_kv_transfer_port()
        self.side_channel_port = dist_utils.get_side_channel_port()

        self.kv_transfer_server = None
        self.zmq_cxt = zmq.Context()
        self.transfer_stats = TpuKVConnectorStats()
        if self.is_producer:
            self.kv_d2h_executor = ThreadPoolExecutor(max_workers=128)
            ready_event = threading.Event()
            self.pull_notify_listener_t = threading.Thread(
                target=self._pull_notify_listener,
                args=(ready_event, ),
                daemon=True,
            )
            self.pull_notify_listener_t.start()
            ready_event.wait()
        else:
            self.pull_executor = ThreadPoolExecutor(max_workers=128)
            self.pull_conns: dict[str, Any] = {}
            self.notif_sockets: dict[str, zmq.Socket] = {}

        logger.info(f"TPUConnector Worker --> init | "
                    f"ip={self.host_ip} | "
                    f"kv_transfer_port={self.kv_transfer_port} | "
                    f"side_channel_port={self.side_channel_port}")

    def __del__(self):
        if self.is_producer:
            if hasattr(self, "pull_notify_listener_t"):
                self.pull_notify_listener_t.join(timeout=0)
        else:
            if hasattr(self, "pull_executor"):
                self.pull_executor.shutdown(wait=False)
        if hasattr(self, "zmq_cxt"):
            self.zmq_cxt.destroy(linger=0)

    def register_runner(self, runner: TPUModelRunner):
        self.node_id = runner.topology_order_id
        self.runner = runner
        self.mesh = runner.mesh

        # Get the spec of the kv_caches
        kv_caches = runner.kv_caches
        kv_layer = kv_caches[0]
        self.num_layers = len(kv_caches)
        self.shape = list(kv_layer.shape)
        self.dtype = kv_layer.dtype
        self.sharding = kv_layer.sharding
        self.host_sharding = jax.sharding.NamedSharding(
            self.sharding.mesh,
            self.sharding.spec,
            memory_kind='pinned_host',
        )
        logger.info(f"TPUConnector Worker --> register_runner | "
                    f"node_id={self.node_id} | "
                    f"ip={self.host_ip} | "
                    f"kv_transfer_port={self.kv_transfer_port}")
        self._maybe_start_p2p_server()

        if self.is_producer and dist_utils.get_enable_d2h_transfer(
        ) and not self.multi_host:
            block_size = self.vllm_config.cache_config.block_size
            max_blocks = self.vllm_config.model_config.max_model_len // block_size
            self.host_kv_pool = HostKVPool(
                pool_size=dist_utils.get_max_host_kv_buffer_size(),
                num_layers=self.num_layers,
                max_blocks_per_req=max_blocks,
                cache_inner_shape=kv_layer.shape[1:],
                dtype=self.dtype,
                host_sharding=self.host_sharding)

    def _maybe_start_p2p_server(self):
        if self.kv_transfer_server is not None:
            return
        server_addr = dist_utils.format_host_port(self.host_ip,
                                                  self.kv_transfer_port)
        transport_addr = dist_utils.format_host_port(self.host_ip, 0)
        self.kv_transfer_server = start_transfer_server(
            jax.local_devices()[0].client,
            server_addr,
            [transport_addr] * dist_utils.get_transfer_channel_number(),
            max_num_parallel_copies=8,
            transfer_size=256 * 1024 * 1024,
            use_raw_buffers=False,
        )
        logger.info(
            f"TPUConnector Worker {self.node_id} --> KV start_transfer_server | addr={self.kv_transfer_server.address()} | channel number={dist_utils.get_transfer_channel_number()}"
        )

    def _pull_notify_listener(self, ready_event: threading.Event):
        bind_host = "::" if is_valid_ipv6_address(self.host_ip) else "*"
        sock_path = make_zmq_path("tcp", bind_host, self.side_channel_port)
        sock = make_zmq_socket(ctx=self.zmq_cxt,
                               path=sock_path,
                               socket_type=zmq.ROUTER,
                               bind=True)
        ready_event.set()
        logger.info(
            f"TPUConnector Worker {self.node_id} --> zmq listener | sock_path={sock_path}"
        )

        while True:
            client_id, uuid_bytes = sock.recv_multipart()
            uuid = int(uuid_bytes.decode('utf-8'))
            self._handle_pull_done(uuid)
            time.sleep(0)
            # The response is not really needed.
            # sock.send_multipart([client_id, b"", b"ACK"])

    def _handle_pull_done(self, uuid: int):
        """Handles D's notification that it no longer needs the KV of uuid."""
        with self._pull_done_lock:
            req_id = self.kv_pull_uuid_to_req_id_map.get(uuid)
            if req_id is None:
                # Not registered yet; released right after registration.
                self._early_pull_done[uuid] = time.perf_counter()
                logger.info(
                    f"TPUConnector Worker {self.node_id} --> pulling finished notification before registration | uuid={uuid}"
                )
                return
            logger.info(
                f"TPUConnector Worker {self.node_id} --> zmq recieve | req_id={req_id} | uuid={uuid}"
            )
            if req_id not in self.reqs_wait_pull:
                logger.warning(
                    f"TPUConnector Worker {self.node_id} --> Disagg producer recives a non-exist pulling finished notification request {req_id} | uuid {uuid}"
                )
            self._release_kv(req_id, uuid)

    def _release_kv(self, req_id: ReqId, uuid: int):
        """Frees P's copy of a request's KV. Caller holds _pull_done_lock."""
        self.kv_pull_uuid_to_req_id_map.pop(uuid, None)
        entry = self.reqs_wait_pull.get(req_id)
        if entry is not None:
            buffer, _, buffer_index = entry
            if buffer_index != -1 and self.host_kv_pool is not None:
                self.host_kv_pool.return_buffer(buffer_index, buffer)
            # Expiration time -1 marks the request done sending in get_finished.
            entry[1] = -1
            entry[2] = -1
        self._drop_pull_entry(uuid)

    def _drop_pull_entry(self, uuid: int):
        """Drops the transfer server's reference to the KV registered for uuid.

        await_pull keeps the arrays alive until D pulls them, which never
        happens if D skipped the pull (full prefix-cache hit) or gave up.
        Re-registering uuid with no arrays and a deadline that has already
        passed replaces that entry, so the arrays can be freed.
        """
        try:
            self.kv_transfer_server.await_pull(uuid, [],
                                               timeout=datetime.datetime.now())
        except Exception as e:
            logger.warning(
                f"TPUConnector Worker {self.node_id} --> drop pull entry failed | uuid={uuid} | {e}"
            )

    def _register_kv_for_pull(self,
                              req_id: ReqId,
                              req_meta: SendMeta,
                              kv: list[jax.Array],
                              buffer_idx: int,
                              pool_buffer: Any = None):
        """Registers a request's KV with the transfer server for D to pull.

        pool_buffer is the host KV pool buffer backing kv, if any; it is
        returned to the pool once the request is released.
        """
        with self._pull_done_lock:
            self.reqs_wait_pull[req_id] = [
                kv if pool_buffer is None else pool_buffer,
                req_meta.expiration_time, buffer_idx
            ]
            self.kv_pull_uuid_to_req_id_map[req_meta.uuid] = req_id

            if jax.profiler.TraceAnnotation.is_enabled():
                dims_str, kv_size_bytes = get_kv_transfer_metadata(kv)

                with jax.profiler.TraceAnnotation(
                        "KV_Cache_Await_Pull",
                        uuid=req_meta.uuid,
                        request_id=trim_request_id_suffix(req_id),
                        bytes=kv_size_bytes,
                        dimensions=dims_str):
                    self.kv_transfer_server.await_pull(req_meta.uuid, kv)
            else:
                self.kv_transfer_server.await_pull(req_meta.uuid, kv)

            if self._early_pull_done.pop(req_meta.uuid, None) is not None:
                self._release_kv(req_id, req_meta.uuid)

    def process_send_load(self, metadata: TPUConnectorMetadata):
        """
        This is called in runner before calling model forward,
        whenever the scheduler_output.total_num_scheduled_tokens is empty or not.
        """
        reqs = metadata.reqs_to_send
        if reqs:
            assert self.is_producer
            logger.info(
                f"TPUConnector Worker {self.node_id} -->  reqs_to_send={reqs}")
        for req_id, req_meta in reqs.items():
            self._prepare_kv_and_wait(req_id, req_meta)

        reqs = metadata.reqs_to_load
        if reqs:
            assert not self.is_producer
            logger.info(
                f"TPUConnector Worker {self.node_id} -->  reqs_to_load={reqs}")
        for req_id, req_meta in reqs.items():
            if req_meta.remote_block_ids is not None:
                # The request requires to pull KV from P, build the connection and pull
                # the data asyncly.

                # We execute device_array here so JAX sees the exact same sequence
                # of local_block_ids across all TPU nodes simultaneously.
                conn = self._maybe_build_kv_connection(req_meta)
                if req_id not in self.reqs_pulling:
                    self.reqs_pulling[req_id] = [
                        self.pull_executor.submit(self._pull_kv, req_id, conn,
                                                  req_meta), None,
                        req_meta.local_block_ids
                    ]
                else:
                    # Update the local block ids as the pre-allocated blocks may get preempted
                    self.reqs_pulling[req_id][2] = req_meta.local_block_ids
            else:
                if req_id in self.reqs_pulling:
                    assert self.reqs_pulling[req_id][1] is not None
                    _, kv, block_numbers = self.reqs_pulling.pop(req_id)
                    if len(block_numbers) > 0:
                        start_time = time.perf_counter()
                        self.runner.kv_caches = insert_kv_chunks(
                            self.runner.kv_caches, kv, block_numbers,
                            self.mesh, self.sharding.spec)
                        end_time = time.perf_counter()
                        logger.info(
                            f"TPUConnector Worker {self.node_id} --> req_id={req_id}, takes {(end_time - start_time)*1000:.2f}ms for insert_kv_chunks"
                        )
                    # The request has finished pulling the KV from remote, or it has full local
                    # prefix cache, need to notify P to let it free blocks.
                    socket = self._maybe_build_notif_socket(req_meta)
                    self._notify_pull_done(socket, req_id, req_meta.uuid)
                else:
                    # Full local prefix-cache hit: nothing was pulled, but P
                    # holds the KV until notified.
                    logger.info(
                        f"TPUConnector Worker {self.node_id} --> req_id={req_id}, skip insert_kv_chunks."
                    )
                    socket = self._maybe_build_notif_socket(req_meta)
                    self._notify_pull_done(socket, req_id, req_meta.uuid)

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        """
        Get the KV transfer stats for the worker.
        """
        self.transfer_stats.record_queue_lengths(
            num_requests_being_pulled=len(self.reqs_pulling),
            num_requests_waiting_pull=len(self.reqs_wait_pull),
        )
        # Clear stats for next iteration
        if not self.transfer_stats.is_empty():
            return self.transfer_stats.clone_and_reset()
        return None

    def _prepare_kv_and_wait(self, req_id: str, req_meta: SendMeta):
        local_block_ids = req_meta.local_block_ids
        bucket_size = (
            req_meta.bucket_size if req_meta.bucket_size is not None else
            get_kv_transfer_bucket_size(
                len(local_block_ids),
                max_blocks=_get_max_blocks_per_req(self.vllm_config)))
        padded_block_ids = pad_block_ids(local_block_ids, bucket_size)
        indices = device_array(self.mesh, padded_block_ids)
        kv = select_from_kv_caches(self.runner.kv_caches, indices)
        if dist_utils.get_enable_d2h_transfer() and not self.multi_host:
            self.kv_d2h_executor.submit(self._async_d2h_and_transfer, req_id,
                                        req_meta, kv, bucket_size)
        else:
            # NOTE(xiang): We need to manually store the kv because:
            # Although we can set use_raw_buffers=True to let kv be safely destroyed after
            # calling await_pull, it could be a stranding buffer if D never pulls it.
            # So we have to set use_raw_buffers=False and stores the kv, then the kv buffer
            # will be safely destroyed by either D notifying or expiration.
            self._register_kv_for_pull(req_id, req_meta, kv, buffer_idx=-1)

    def _async_d2h_and_transfer(self, req_id: str, req_meta: SendMeta,
                                kv_src: list[jax.Array], num_blocks: int):
        # (mrjunwan): we directly put the kv to host memory to reduce the memory pressure on device
        # add time log here to monitor the transfer speed.
        logger.info(
            f"Worker {self.node_id} --> Doing D2H kv transfer for req_id={req_id}"
        )
        buffer_idx, dest_buffer = self.host_kv_pool.get_buffer()
        logger.debug(
            f"Worker {self.node_id} -->get the buffer id {buffer_idx}")
        updated_dest_buffer = []

        start_time = time.perf_counter()
        sliced_dest_buffer = [
            jax.lax.slice_in_dim(dest, 0, num_blocks)
            for dest in dest_buffer
        ]
        time_1 = time.perf_counter()
        for src_layer, dest_layer in zip(kv_src, sliced_dest_buffer):
            updated_dest = copy_to_host(src=src_layer,
                                        dest=dest_layer,
                                        mesh=self.mesh,
                                        sharding_spec=self.sharding.spec)
            updated_dest_buffer.append(updated_dest)

        # Wait for physical hardware transfer
        while True:
            end_time = time.perf_counter()
            if all(
                    chunk.is_ready() for chunk in updated_dest_buffer
            ) or end_time - time_1 > dist_utils.get_p2p_wait_pull_timeout():
                break
            time.sleep(0.001)

        d2h_slice_time = (time_1 - start_time) * 1000
        d2h_transfer_time = (end_time - time_1) * 1000
        logger.info(
            f"Worker {self.node_id} --> Done D2H kv transfer for req_id={req_id} | slice time={d2h_slice_time:.2f}ms | copy time={d2h_transfer_time:.2f}ms"
        )
        self.transfer_stats.record_d2h_transfer(d2h_slice_time,
                                                d2h_transfer_time)

        # 4. Network transfer
        self._register_kv_for_pull(req_id,
                                   req_meta,
                                   updated_dest_buffer,
                                   buffer_idx=buffer_idx,
                                   pool_buffer=dest_buffer)

    def _maybe_build_kv_connection(self, req_meta: LoadMeta) -> Any:
        if isinstance(req_meta.remote_host, list):
            assert len(req_meta.remote_host) == len(req_meta.remote_port)
            remote_addr = dist_utils.format_host_port(
                req_meta.remote_host[self.node_id],
                req_meta.remote_port[self.node_id])
        else:
            remote_addr = dist_utils.format_host_port(req_meta.remote_host,
                                                      req_meta.remote_port)

        if remote_addr in self.pull_conns:
            conn = self.pull_conns[remote_addr]
        else:
            conn = self.kv_transfer_server.connect(remote_addr)
            self.pull_conns[remote_addr] = conn
            logger.info(
                f"Worker {self.node_id} --> kv transfer | connect={remote_addr}"
            )
        return conn

    def _pull_kv(self, req_id: str, conn: Any,
                 req_meta: LoadMeta) -> list[jax.Array] | None:
        """Pull the request's KV from P.

        Returns None if the pull failed. The arrays of a pull that never
        completes never become ready, so they must not be inserted into the
        KV cache: every later step would wait on them and hang the engine.
        """
        # The local allocated blocks which don't hit prefix caching.
        local_block_ids = req_meta.local_block_ids
        # The remote computed blocks which need to pull from P.
        remote_block_ids = req_meta.remote_block_ids
        # Make sure they have the same num blocks because we don't care
        # if partial prefix cache hit now.
        assert len(local_block_ids) == len(remote_block_ids)

        pull_num_blocks = (req_meta.remote_kv_bucket_size
                           if req_meta.remote_kv_bucket_size is not None else
                           len(remote_block_ids))
        kv_spec = self._get_kv_spec(pull_num_blocks)
        logger.info(
            f"Worker {self.node_id} --> kv transfer | start pull req_id={req_id} | uuid={req_meta.uuid}"
        )
        start_time = time.perf_counter()
        try:
            if jax.profiler.TraceAnnotation.is_enabled():
                dims_str, expected_bytes = get_kv_transfer_metadata(kv_spec)
                with jax.profiler.TraceAnnotation(
                        "KV_Cache_Pull",
                        uuid=req_meta.uuid,
                        request_id=trim_request_id_suffix(req_id),
                        bytes=expected_bytes,
                        dimensions=dims_str,
                        source=dist_utils.format_host_port(
                            req_meta.remote_host, req_meta.remote_port)):
                    kv = conn.pull(req_meta.uuid, kv_spec)
            else:
                kv = conn.pull(req_meta.uuid, kv_spec)
        except Exception:
            logger.exception(
                f"Worker {self.node_id} --> kv transfer | failed to start pull req_id={req_id} | "
                f"uuid={req_meta.uuid}")
            self.transfer_stats.record_failed_transfer()
            return None
        kv_size_mb = sum(k.nbytes for k in kv) / (1024 * 1024)
        end_time_0, end_time_1 = time.perf_counter(), None
        prepare_time_ms = (end_time_0 - start_time) * 1000
        if dist_utils.get_enable_block_kv_transfer():
            while True:
                end_time_1 = time.perf_counter()
                if all(
                        chunk.is_ready() for chunk in kv
                ) or end_time_1 - end_time_0 > dist_utils.get_p2p_wait_pull_timeout(
                ):
                    break
                time.sleep(0.001)
            pull_time_ms = (end_time_1 - end_time_0) * 1000
            if all(chunk.is_ready() for chunk in kv):
                logger.info(
                    f"Worker {self.node_id} --> kv transfer | done pull req_id={req_id} | "
                    f"uuid={req_meta.uuid} | prepare time={prepare_time_ms:.2f}ms | "
                    f"pull time={pull_time_ms:.2f}ms | size={kv_size_mb:.2f}MB"
                )
                self.transfer_stats.record_successful_transfer(
                    prepare_time_ms, pull_time_ms, kv_size_mb)
            else:
                logger.warning(
                    f"Worker {self.node_id} --> kv transfer | failed to pull req_id={req_id} with in {pull_time_ms:.2f}ms | "
                    f"uuid={req_meta.uuid} | prepare time={prepare_time_ms:.2f}ms | "
                    f"size={kv_size_mb:.2f}MB")
                self.transfer_stats.record_failed_transfer()
                return None
        else:
            logger.info(
                f"Worker {self.node_id} --> kv transfer | done pull req_id={req_id} | "
                f"uuid={req_meta.uuid} | prepare time={prepare_time_ms:.2f}ms | "
                f"size={kv_size_mb:.2f}MB")
            self.transfer_stats.record_successful_transfer(
                prepare_time_ms, pull_time_ms, kv_size_mb)
        return kv

    def _get_kv_spec(self, num_blocks: int) -> list[jax.ShapeDtypeStruct]:
        assert num_blocks <= self.shape[0]
        shape = copy.copy(self.shape)
        shape[0] = num_blocks
        return [
            jax.ShapeDtypeStruct(shape, self.dtype, sharding=self.sharding)
        ] * self.num_layers

    def _maybe_build_notif_socket(self, req_meta: LoadMeta) -> zmq.Socket:
        remote_host = req_meta.remote_host
        if isinstance(req_meta.remote_host, list):
            remote_host = req_meta.remote_host[self.node_id]

        sock_path = make_zmq_path("tcp", remote_host, self.side_channel_port)
        if sock_path in self.notif_sockets:
            sock = self.notif_sockets[sock_path]
        else:
            sock = make_zmq_socket(ctx=self.zmq_cxt,
                                   path=sock_path,
                                   socket_type=zmq.DEALER,
                                   bind=False)
            self.notif_sockets[sock_path] = sock
            logger.info(
                f"Worker {self.node_id} --> notify make_zmq_socket | sock_path={sock_path}"
            )
        return sock

    def _notify_pull_done(self, sock: zmq.Socket, req_id: str, uuid: int):
        logger.info(
            f"Worker {self.node_id} --> zmq notify | req_id={req_id} | uuid={uuid}"
        )
        sock.send_string(str(uuid))
        # The response is not really needed.
        # ack = sock.recv_string()

    def get_finished(self) -> tuple[set[str], set[str]]:
        done_sending: set[str] = set()
        done_recving: set[str] = set()
        if not self.reqs_wait_pull and not self.reqs_pulling:
            return done_sending, done_recving

        # Mark a req as done recieving after its pulling thread returns.
        # This req can then be scheduled for decoding in the next scheduler step.
        for req_id in list(self.reqs_pulling.keys()):
            if self.reqs_pulling[req_id][1] is None:
                future = self.reqs_pulling[req_id][0]
                if future.done():
                    try:
                        kv = future.result()
                    except Exception:
                        logger.exception(
                            f"Worker {self.node_id} --> kv transfer | pull raised for req_id={req_id}"
                        )
                        kv = None
                    if kv is None:
                        # The pull failed. Drop the request's pull state so its
                        # unready KV is never inserted, and report its blocks
                        # through get_block_ids_with_load_errors() in this same
                        # step, so the scheduler applies kv_load_failure_policy
                        # (fail or recompute) to the request.
                        _, _, block_ids = self.reqs_pulling.pop(req_id)
                        self._invalid_block_ids.update(
                            _flatten_block_ids(block_ids))
                        logger.warning(
                            f"Worker {self.node_id} --> kv transfer | reporting load error for req_id={req_id}"
                        )
                    else:
                        self.reqs_pulling[req_id][1] = kv
                    # Reported either way: the scheduler needs the request
                    # finished receiving to act on the load error.
                    done_recving.add(req_id)

        # Mark a req as done seding when it's expired.
        # This req can then be released blocks in the current scheduler step.
        now = time.perf_counter()
        with self._pull_done_lock:
            timed_out = set()
            for req_id in list(self.reqs_wait_pull):
                buffer, expires, buffer_index = self.reqs_wait_pull[req_id]
                if now > expires:
                    if expires > 0:
                        logger.warning(
                            f"Worker {self.node_id} --> req_id={req_id} KV transfer timeout. Force recycle the memory buffer."
                        )
                        timed_out.add(req_id)
                    # Return the buffer to the pool
                    if buffer_index != -1 and self.host_kv_pool is not None:
                        self.host_kv_pool.return_buffer(buffer_index, buffer)
                    del self.reqs_wait_pull[req_id]
                    done_sending.add(req_id)
            if timed_out:
                for uuid, req_id in list(
                        self.kv_pull_uuid_to_req_id_map.items()):
                    if req_id in timed_out:
                        del self.kv_pull_uuid_to_req_id_map[uuid]
                        self._drop_pull_entry(uuid)
            if self._early_pull_done:
                ttl = dist_utils.get_p2p_wait_pull_timeout()
                for uuid, arrival in list(self._early_pull_done.items()):
                    if now - arrival > ttl:
                        del self._early_pull_done[uuid]

        if done_sending:
            logger.info(
                f"Worker {self.node_id} -->  done_sending={done_sending}")
        if done_recving:
            logger.info(
                f"Worker {self.node_id} -->  done_recving={done_recving}")
        return done_sending, done_recving

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Return, and forget, the local blocks of pulls that failed.

        vLLM reads this right after get_finished() in the same step, so a
        failed request's blocks arrive with its done_recving entry.
        """
        invalid_block_ids = self._invalid_block_ids
        self._invalid_block_ids = set()
        return invalid_block_ids


def _flatten_block_ids(block_ids: list[int] | list[list[int]]) -> list[int]:
    """Flatten per-kv-cache-group block ids (HMA) into a single list."""
    if block_ids and isinstance(block_ids[0], (list, tuple)):
        return [b for group in block_ids for b in group]
    return list(block_ids)


def get_uuid() -> int:
    int128 = uuid4().int
    # Must be less than 64-bit int, otherwise vllm output encoder would raise error.
    # use 50 bit to avoid GO trunk the int when doing JSon serialization
    return int128 >> 78


def _get_max_blocks_per_req(vllm_config: Any) -> int | None:
    """Return max KV blocks per request when configured as positive ints."""
    model_cfg = getattr(vllm_config, "model_config", None)
    cache_cfg = getattr(vllm_config, "cache_config", None)
    max_model_len = getattr(model_cfg, "max_model_len", None)
    block_size = getattr(cache_cfg, "block_size", None)
    if (isinstance(max_model_len, int) and isinstance(block_size, int)
            and max_model_len > 0 and block_size > 0):
        return max_model_len // block_size
    return None


def get_kv_transfer_bucket_size(num_blocks: int,
                                max_blocks: int | None = None) -> int:
    """Round ``num_blocks`` up to the next power of two (capped at ``max_blocks``).

    Prefill computes this bucket size and sends it in ``kv_transfer_params`` so
    prefill and decode always agree on the wire slab shape even when their local
    ``max_model_len`` configs differ, while bounding XLA compilations to
    O(log2(max_blocks)).
    """
    if num_blocks <= 0:
        return 0
    bucket = 1 << (num_blocks - 1).bit_length()
    if max_blocks is not None and max_blocks > 0:
        bucket = min(bucket, max_blocks)
    return bucket


def pad_block_ids(block_ids: list[int], target_len: int) -> np.ndarray:
    """Pad ``block_ids`` up to ``target_len`` with a valid in-bounds block id."""
    if target_len < len(block_ids):
        raise ValueError(
            f"target_len ({target_len}) must be >= len(block_ids) ({len(block_ids)})"
        )
    if target_len == 0:
        return np.empty((0, ), dtype=np.int32)
    if len(block_ids) == target_len:
        return np.asarray(block_ids, dtype=np.int32)
    pad_val = block_ids[-1] if block_ids else 0
    return np.asarray(
        list(block_ids) + [pad_val] * (target_len - len(block_ids)),
        dtype=np.int32)


@jax.jit
def select_from_kv_caches(kv_caches: list[jax.Array],
                          indices: list[jax.Array]) -> list[jax.Array]:
    selected = [cache.at[indices].get() for cache in kv_caches]
    return selected


def insert_kv_chunks(kv_caches: list[jax.Array], kv_slices: list[jax.Array],
                     block_numbers: list[int], mesh: jax.sharding.Mesh,
                     spec) -> list[jax.Array]:
    src_offsets = []
    dest_offsets = []
    chunk_sizes = []

    start_idx = 0
    for i in range(1, len(block_numbers) + 1):
        if i == len(block_numbers) or block_numbers[i] != block_numbers[i -
                                                                        1] + 1:
            start_block = block_numbers[start_idx]
            chunk_size = i - start_idx

            src_offsets.append(start_idx)
            dest_offsets.append(start_block)
            chunk_sizes.append(chunk_size)

            start_idx = i

    num_chunks = len(src_offsets)
    total_len = (max(len(block_numbers), kv_slices[0].shape[0])
                 if kv_slices else len(block_numbers))

    # Pad to the bucketed slab length to avoid recompilation
    while len(src_offsets) < total_len:
        src_offsets.append(0)
        dest_offsets.append(0)
        chunk_sizes.append(0)

    src_offsets_arr = jnp.array(src_offsets, dtype=jnp.int32)
    dest_offsets_arr = jnp.array(dest_offsets, dtype=jnp.int32)
    chunk_sizes_arr = jnp.array(chunk_sizes, dtype=jnp.int32)
    num_chunks_arr = jnp.array([num_chunks], dtype=jnp.int32)

    replicated_spec = jax.sharding.PartitionSpec()

    return multi_layer_copy(
        src_array=kv_slices,
        dest_array=kv_caches,
        src_offsets=src_offsets_arr,
        dest_offsets=dest_offsets_arr,
        chunk_sizes=chunk_sizes_arr,
        num_chunks=num_chunks_arr,
        mesh=mesh,
        src_sharding_spec=spec,
        dest_sharding_spec=spec,
        replicated_sharding_spec=replicated_spec,
    )
