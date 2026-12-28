# Copyright 2026 Google LLC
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
"""
TPUOffloadConnector manages KV cache data transfer between TPU (HBM) and CPU.

The system utilizes a Scheduler-Worker architecture where the Scheduler performs
logical bookkeeping of token sequences (hashes) while the Worker executes
high-performance bi-directional data transfers.

Core Components:
- RequestTracker: Persists across a request's lifetime. Tracks block IDs,
    token IDs, and the `save_watermark` (token-offset of tokens already offloaded).
- LoadSpec: Created when a prefix match is found in CPU memory. It contains
    source CPU chunk IDs and target HBM block IDs.
- SaveSpec: Instructions for the worker to offload a slice of HBM to CPU.
    In decode phase, it triggers only on block boundaries to minimize overhead.
- StagingBufferManager: The resource gatekeeper for memory-intensive scatter/gather
    operations. It manages a fixed pool of "staging slots" to prevent
    TPU (HBM) memory exhaustion. The HBM space for staging buffer is reserved before 
    KV cache setup.
    - OOM Prevention: By enforcing a hard limit on in-flight blocks, it
        ensures that concurrent Save/Load operations never exceed the
        limit of staging area.
    - Transactional Allocation: The Scheduler 'check out' slots during
        metadata construction. If slots are unavailable, the transfer is
        downsized or deferred to a later step.

Scheduler Lifecycle and State Coordination:
1. Work Construction (`build_connector_meta()`):
    - Phase 1 (Cleanup): Purges trackers for requests that finished in the
      previous steps. Please note that even finished requests may have 
      in-flight save operations.
    - Phase 2 (New): Initializes `RequestTracker` for newly scheduled
      requests. It sets the `save_watermark` to the boundary of tokens already
      persisted in CPU memory (or already resident in HBM cache) to ensure
      subsequent save operations are strictly incremental and non-redundant.
      For loads, it utilizes the `num_computed` tokens reported by vLLM to
      accurately skip chunks that are already resident in the TPU's physical
      KV cache, ensuring only the missing suffix is loaded from CPU memory.
    - Phase 3 (Incremental): Handles ongoing saves/loads for running requests,
      including chunked prefill and preemption recovery. Save specifications
      are calculated based on the progress beyond the current `save_watermark`.
2. Feedback Loop (`update_connector_output()`): Processes granular transfer
    stats from the Worker. It releases staging slots in `StagingBufferManager`
    and updates chunk states in `LRUCacheManager`. For requests parked in the
    'delayed-free' state, it monitors the clearing of pending operations
    (tracked in `_reqs_being_saved` or `_reqs_being_loaded`).
3. Completion Gatekeeping (`request_finished()`): Triggered when a request
    is logically done. Currently, delay-free is always returned False, since
    D2H data transfer (in save) operates on the staging buffer instead of 
    model runner's KV cache. The final save of a finished request is
    gathered one step after vLLM frees its blocks, so it stops before the
    first block that this step writes for another request (see
    `build_connector_meta()`).

Worker Execution:
1. start_load_kv: A blocking operation. It fetches tensors from the CPU backend,
    performs H2D transfer, and uses parallel kernels to scatter slices from 
    staging buffer into model runner's KV cache.
2. start_save_kv: An asynchronous multi-stage pipeline:
    - Step A (Gather): Collect non-contiguous HBM blocks into a contiguous 
        staging buffer.
    - Step B (Transfer): Async transfer (D2H) handled by a
        background thread pool.
    - Step C (Post-processing): Post-transfer registration of chunks into the
        CPU Backend and metadata update.

Asynchronous Coordination & Feedback Loop:
The Scheduler and Worker maintain synchronization through a closed-loop
feedback mechanism mediated by the vLLM engine's `KVConnectorOutput`.

1. Work Submission (Scheduler -> Worker):
   - The Scheduler packs `SaveSpec` and `LoadSpec` into `TPUOffloadConnectorMetadata`.
   - The Worker receives this during the model execution step.

2. Progress Tracking (Worker):
   - As background threads in the `save_executor` complete swap out operation,
     the Worker records granular progress (specific `CpuChunkId`s) into
     `KVOffloadConnectorStats`.

3. State Reconciliation (Worker -> Scheduler):
   - The engine retrieves these stats via `get_kv_connector_stats()` and
     `get_finished()`, then passes them to the Scheduler's
     `update_connector_output()`.
   - Incremental Updates: The Scheduler uses the chunk-level stats
     (`finished_save_chunks`) to:
     a) Release specified slots in the `StagingBufferManager`.
     b) Transition chunks in `LRUCacheManager` to 'ready_to_load' status,
        making them immediately available for prefix-matching in new requests.
   - Request Finalization: The Scheduler monitors chunk-level stats 
     (`finished_save_chunks`) to incrementally clear pending operations from 
     internal tracking sets (`_reqs_being_saved`).
"""
import copy
import random
import time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Optional

import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from vllm.config import VllmConfig
from vllm.config.parallel import ParallelConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorMetadata, KVConnectorRole)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import \
    KVConnectorStats
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import KVConnectorOutput

from tpu_inference.offload.metrics import TPUKVCacheMetrics

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.request import Request

from vllm.platforms import current_platform

from tpu_inference import envs
from tpu_inference.logger import init_logger
from tpu_inference.offload.cpu_backend import LocalCPUBackend
from tpu_inference.offload.offload_manager import (LRUCacheManager,
                                                   StagingBufferManager)
from tpu_inference.offload.utils import (CpuChunkId, ReqId,
                                         pure_jax_stack_kv_cache_cross_layers,
                                         pure_jax_update_kv_caches_one,
                                         stack_kv_cache_cross_layers,
                                         update_kv_caches_one)
from tpu_inference.runner.tpu_runner import TPUModelRunner

logger = init_logger(__name__)

# kv cache layout needed by cpu offloading mechanism
REQUIRED_KV_CACHE_LAYOUT = "NHD"

BLOCK_SIZE_BUCKETS = envs.TPU_OFFLOAD_BLOCK_SIZE_BUCKETS

# we keep our operations at vllm's block granularity,
# and want to provide the following three preferences when handling
# the last partial block during save:
# 1. [supported] drop: drop the entire partial block
# 2. pad: pad to a full block
# 3. dynamic: keep the partial block as is.
PARTIAL_BLOCK_SAVE_BEHAVIOR = Literal["drop"]


@dataclass
class SaveSpec:
    """A confirmed work order for the worker to save KV data."""
    num_skip_leading_tokens: int
    # total processed tokens for matching / saving
    num_total_tokens: int
    src_blocks: list[int]
    dst_chunks: list[int]
    # final save for the (newly) finished request
    is_final_save: bool = False
    # A direct signal to the worker to skip the data transfer but still
    # process the completion signal if is_final_save is True.
    skip_save: bool = False


@dataclass
class LoadSpec:
    """Internal scheduler state for a potential load operation."""
    num_matched_tokens: int
    src_chunks: list[int]
    dst_blocks: list[int]
    can_load: bool = False
    num_skip_leading_tokens: int = 0


@dataclass
class TPUReqMeta:
    """A unified work order for a single request in a single step."""
    # The unique identifier for the request.
    req_id: str
    # For a load operation, this contains the prefix of tokens to be loaded
    # from the cache. For a save operation, this contains the new tokens
    # that have just been computed.
    token_ids: list[int]
    # TODO: rm full hbm block id list, it's not needed by the worker.
    # The full list of physical blocks corresponding to the `token_ids`.
    local_block_ids: list[int]
    # An optional `SaveSpec` object. If present, it instructs the worker to
    # perform a save operation.
    save_spec: Optional[SaveSpec] = None
    # An optional `LoadSpec` object. If present, it instructs the worker to
    # perform a load operation.
    load_spec: Optional[LoadSpec] = None

    def __repr__(self) -> str:
        load_info = f"load_spec_exists={self.load_spec is not None}"
        if self.load_spec:
            load_info += (
                f", num_matched_tokens={self.load_spec.num_matched_tokens}, "
                f"can_load={self.load_spec.can_load}, "
                f"num_skip_leading_tokens={self.load_spec.num_skip_leading_tokens}, "
                f"src_chunks={self.load_spec.src_chunks}, "
                f"dst_blocks={self.load_spec.dst_blocks}")
        save_info = f"save_spec_exists={self.save_spec is not None}"
        if self.save_spec:
            save_info += (
                f", num_skip_leading_tokens={self.save_spec.num_skip_leading_tokens}, "
                f"num_total_tokens={self.save_spec.num_total_tokens}, "
                f"is_final_save={self.save_spec.is_final_save}, "
                f"skip_save={self.save_spec.skip_save}, "
                f"dst_chunks={self.save_spec.dst_chunks}, "
                f"src_blocks={self.save_spec.src_blocks}")

        return (f"TPUReqMeta(req_id={self.req_id}, "
                f"num_token_ids={len(self.token_ids)}, "
                f"num_local_block_ids={len(self.local_block_ids)}, "
                f"{load_info}, {save_info})")


@dataclass
class SaveReqInfo:
    """
    This dataclass preserves the metadata necessary to decompose that large array
    back into individual request-owned chunks on the Host, for example in batched
    save mode, multiple requests have their KV blocks gathered into a single contiguous
    TPU array to maximize swap operation bandwidth during the D2H transfer.

    Attributes:
        req_id: Unique identifier for the request.
        num_blocks: The number of KV blocks contributed by this request to the
            unified batch. This acts as the "stride" or "slice width" during
            unstitching.
        dst_chunks: The specific CPU cache chunk IDs where these blocks must be
            registered.
        is_final_save: Signal to indicate if this is the last save for the request.
    """
    req_id: str
    num_blocks: int
    dst_chunks: list[int]
    is_final_save: bool


@dataclass
class RequestTracker:
    """Tracks the evolving state of a single request across multiple scheduling steps."""
    # The unique identifier for the request.
    req_id: str
    # The total number of tokens in the original prompt.
    prompt_len: int
    # The full, cumulative list of physical block numbers allocated to this
    # request so far.
    block_ids: list[int]
    # The full, cumulative list of token IDs that have been processed for this
    # request so far. This list only contains the
    # tokens to be computed, not the prefix loaded from cache.
    token_ids: list[int]
    # A high-water mark indicating how many tokens from the start of the
    # computed tokens (`token_ids`) have already been saved to the CPU cache.
    save_watermark: int = 0
    # Whether the request is in the decoding phase (generating one token at a time).
    is_decode_phase: bool = False

    def update(self, new_block_ids: list[int], new_token_ids: list[int]):
        """Appends new block IDs and token IDs to the tracker."""
        if new_block_ids is None:
            new_block_ids = []
        elif len(new_block_ids) == 0:
            new_block_ids = []
        elif isinstance(new_block_ids, tuple):
            new_block_ids = new_block_ids[0]
        elif isinstance(new_block_ids, list):
            pass
        else:
            raise ValueError(
                f"Unsupported new_block_ids type {type(new_block_ids)}")
        logger.debug(
            f" update req({self.req_id}): new_blocks: {new_block_ids}, "
            f"num_new_tokens: {len(new_token_ids)}; "
            f"existing blocks:{self.block_ids}, "
            f"existing tokens: {len(self.token_ids)}.")

        self.block_ids.extend(new_block_ids)
        self.token_ids.extend(new_token_ids)

        # NOTE(jcgu): is it always true? will MTP affect this judgement?
        # When a request is scheduled again, and the number of new tokens
        # is 1 (excluding chunked prefill), the request is in decode phase.
        if len(new_token_ids) == 1:
            self.is_decode_phase = True

    def __repr__(self) -> str:
        output_str = "    - RequestTracker: " + \
                        f"req_id={self.req_id}, " + \
                        f"prompt_len={self.prompt_len}, " + \
                        f"num_tokens={len(self.token_ids)}, " + \
                        f"num_blocks={len(self.block_ids)}, " + \
                        f"save_watermark={self.save_watermark}"
        return output_str


@dataclass
class KVOffloadConnectorStats(KVConnectorStats):
    """Container for transfer performance metrics"""

    def __post_init__(self):
        self._process_index = None
        if not self.data:
            # Empty container init, no data is passed in.
            self.reset()

    def reset(self):
        # Must be serializable
        self.data: dict[str, dict[str, list[list[int]]]] = {
            "finished_save_chunks": dict(),
            "finished_load_chunks": dict(),
        }

    @property
    def process_index(self) -> int:
        if getattr(self, "_process_index", None) is None:
            # Under JAX's multi-process SPMD model, each host node runs its own Python process.
            # Since Ray launches exactly one worker process (RayWorkerProc) per node,
            # jax.process_index() acts as a unique ID mapping 1:1 to each Ray worker actor.
            self._process_index = jax.process_index()
        return self._process_index

    def record_save(self, req: ReqId, saved_chunk_ids: list[int]):
        if req not in self.data["finished_save_chunks"]:
            self.data["finished_save_chunks"][req] = []
        process_index = self.process_index
        self.data["finished_save_chunks"][req].extend(
            [[chunk_id, process_index] for chunk_id in saved_chunk_ids])

    def record_load(self, req: ReqId, loaded_chunk_ids: list[int]):
        if req not in self.data["finished_load_chunks"]:
            self.data["finished_load_chunks"][req] = []
        process_index = self.process_index
        self.data["finished_load_chunks"][req].extend(
            [[chunk_id, process_index] for chunk_id in loaded_chunk_ids])

    def clone_and_reset(self) -> "KVOffloadConnectorStats":
        old = copy.copy(self)
        self.reset()
        return old

    def is_empty(self) -> bool:
        return self.num_finished_blocks == 0

    def aggregate(self, other: KVConnectorStats) -> KVConnectorStats:
        """
        Aggregates metrics from another KVConnectorStats instance into this one.

        This method merges dynamically calculated data such as `finished_save_chunks` and 
        `finished_load_chunks` from the `other.data` dict. Note that `num_finished_blocks` 
        is not directly aggregated because it is exposed as a dynamically calculated property.

        Args:
            other (KVConnectorStats): The other metrics container to aggregate from.

        Returns:
            KVConnectorStats: The updated instance (self) containing the aggregated stats.
        """
        if isinstance(other, KVOffloadConnectorStats):
            logger.debug(
                f"Before Aggregating KVOffloadConnectorStats: self.data={self.data}, other.data={other.data}"
            )
            other_saves = other.data.get("finished_save_chunks", {})
            for k, v in other_saves.items():
                if k not in self.data["finished_save_chunks"]:
                    self.data["finished_save_chunks"][k] = []
                self.data["finished_save_chunks"][k].extend(v)

            other_loads = other.data.get("finished_load_chunks", {})
            for k, v in other_loads.items():
                if k not in self.data["finished_load_chunks"]:
                    self.data["finished_load_chunks"][k] = []
                self.data["finished_load_chunks"][k].extend(v)

            logger.debug(
                f"After Aggregating KVOffloadConnectorStats: self.data={self.data}"
            )

        return self

    def reduce(self) -> dict[str, int | float]:
        # Compute compact representative stats suitable for CLI logging
        if self.is_empty():
            return {
                "Num finished save chunks ": 0,
                "Num finished load chunks ": 0,
            }

        finished_save_chunks = sum(
            len(chunk_list)
            for chunk_list in self.data["finished_save_chunks"].values())
        finished_load_chunks = sum(
            len(chunk_list)
            for chunk_list in self.data["finished_load_chunks"].values())

        return {
            "Num finished save chunks ": finished_save_chunks,
            "Num finished load chunks": finished_load_chunks,
        }

    @property
    def num_finished_blocks(self) -> int:
        finished_saves = sum(
            len(chunks)
            for chunks in self.data.get("finished_save_chunks", {}).values())
        finished_loads = sum(
            len(chunks)
            for chunks in self.data.get("finished_load_chunks", {}).values())
        return finished_saves + finished_loads


# The metadata used for communicating between scheduler and worker connectors.
@dataclass
class TPUOffloadConnectorMetadata(KVConnectorMetadata):
    requests_meta: list[TPUReqMeta] = field(default_factory=list)


class TPUOffloadConnector(KVConnectorBase_V1):

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig | None = None,
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        logger.info("TPUOffloadConnector: Entering __init__")
        # Check DP/PP support
        parallel_config = vllm_config.parallel_config
        assert isinstance(parallel_config, ParallelConfig), (
            f"parallel_config must be an instance of ParallelConfig, "
            f"got {type(parallel_config)}")
        pipeline_parallel_size = parallel_config.pipeline_parallel_size
        data_parallel_size = parallel_config.data_parallel_size
        if pipeline_parallel_size > 1:
            raise ValueError(
                "Pipeline Parallelism (PP) is not supported with KV cache offloading yet. "
                f"pipeline_parallel_size={pipeline_parallel_size}")
        if data_parallel_size > 1:
            raise ValueError(
                "Data Parallelism (DP) is not supported with KV cache offloading yet. "
                f"data_parallel_size={data_parallel_size}")

        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = \
                TPUOffloadConnectorScheduler(vllm_config)
            self.connector_worker = None
        elif role == KVConnectorRole.WORKER:
            self.connector_scheduler = None
            # The worker needs a reference to the base connector to access
            # the metadata object set by the engine.
            self.connector_worker = TPUOffloadConnectorWorker(
                vllm_config, self)

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig):
        if vllm_config.model_config is None:
            logger.warning_once("Unable to detect current VLLM config. "
                                "Fallback to default kv cache layout.")
            return None

        # TODO: mla is not supported yet.
        use_mla = vllm_config.model_config.use_mla
        if use_mla:
            # which fallback to the default behavior.
            return None

        logger.info_once(
            "TPUOffloadConnector currently only supports %s KV cache layout.",
            REQUIRED_KV_CACHE_LAYOUT)
        return REQUIRED_KV_CACHE_LAYOUT

    @classmethod
    def build_kv_connector_stats(
        cls,
        data: dict[str, dict[str, int]] | None = None
    ) -> KVConnectorStats | None:
        return (KVOffloadConnectorStats(
            data=data) if data is not None else KVOffloadConnectorStats())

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
    ) -> TPUOffloadConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, block_ids)

    ############################################################
    # Worker Side Methods
    ############################################################
    def register_kv_caches(self, kv_caches: list[jax.Array]):
        logger.info("TPUOffloadConnector: Entering register_kv_caches")
        """
        We don't register kv_caches in connector, we call `register_runner` and
        use runner.kv_caches directly instead because the ref of runner.kv_caches
        would be reassigned during model forward.
        """
        pass

    def register_runner(self, runner: TPUModelRunner) -> None:
        logger.info("TPUOffloadConnector: Entering register_runner")
        assert self.connector_worker is not None
        self.connector_worker.register_runner(runner)

    def start_load_kv(self, fwd_ctx: "ForwardContext", **kwargs) -> None:
        """Starts loading the KV cache for the given requests."""
        assert self.connector_worker is not None
        self.connector_worker.start_load_kv(fwd_ctx, **kwargs)

    def wait_for_layer_load(self, layer_name: str) -> None:
        logger.info("TPUOffloadConnector: Entering wait_for_layer_load")
        """TPU connector doesn't support layer wise load."""
        pass

    def save_kv_layer(self, layer_name: str, kv_layer: Any, attn_metadata: Any,
                      **kwargs) -> None:
        logger.info("TPUOffloadConnector: Entering save_kv_layer")
        """TPU connector doesn't support layer wise save."""
        pass

    def wait_for_save(self):
        assert isinstance(self._connector_metadata,
                          TPUOffloadConnectorMetadata)
        self.connector_worker.start_save_kv()

    def get_finished(self,
                     finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        assert self.connector_worker is not None
        return self.connector_worker.get_finished()

    def update_connector_output(self, connector_output: KVConnectorOutput):
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_connector_output(connector_output)

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        if self.connector_worker is None:
            return None
        return self.connector_worker.get_kv_connector_stats()


class TPUOffloadConnectorScheduler():
    """
    Coordinates the logical state of KV cache offloading and resource gatekeeping.

    The Scheduler is responsible for prefix-matching against the CPU cache,
    managing the lifecycle of requests being offloaded, and enforcing memory
    concurrency limits via the `StagingBufferManager`.

    Key Responsibilities:
    1. Prefix Matching: During the scheduling phase, it identifies prompt prefixes
       already resident in CPU memory and prepares 'Load' instructions.
    2. Resource Gatekeeping: It consults the `StagingBufferManager` to ensure
       data transfers stay within physical memory limits. It performs
       transactional allocation (reserving slots during matching) and handles
       cleanup if vLLM decides not to schedule a request.
    3. State Tracking: It maintains `RequestTracker` objects to follow the
       progress of each request (e.g., how many tokens have been saved).
    4. Feedback Reconciliation: It processes performance stats from the Worker
       (via `update_connector_output`) to incrementally release staging slots
       and transition CPU chunks to 'ready_to_load' status.
    """

    def __init__(self, vllm_config: "VllmConfig"):
        logger.info("TPUOffloadConnectorScheduler: Entering __init__")
        self.vllm_config = vllm_config
        self.block_size = vllm_config.cache_config.block_size

        # offloading manager
        self.num_cpu_chunks = envs.TPU_OFFLOAD_NUM_CPU_CHUNKS
        self.offload_manager = LRUCacheManager(
            num_cpu_chunks=self.num_cpu_chunks)

        self._request_trackers: dict[ReqId, RequestTracker] = {}
        # This dictionary holds the full vLLM Request object for all requests
        # that are currently in a running state (i.e., have been scheduled but
        # are not yet finished). It's used to access the complete prompt token
        # list when processing incremental updates for cached/running requests,
        # as the scheduler output for these requests is minimal.
        self._unfinished_requests: dict[ReqId, "Request"] = {}
        self.load_specs: dict[ReqId, LoadSpec] = {}
        # requests with load ops that have been considered by vllm scheduler,
        # not all of them will be scheduled, the scheduled ones will be
        # moved to load_specs.
        # it should be cleaned after ConnectorMetadata's creation
        self._pre_load_specs: dict[ReqId, LoadSpec] = {}

        # {reqid: total_num_matched_tokens_in_cpu_backend}
        self._external_cache_hits: dict[ReqId, int] = {}

        # request ID -> set(block hashes being saved/loaded)
        self._reqs_being_saved = defaultdict[ReqId, set[CpuChunkId]](set)
        self._reqs_being_loaded = defaultdict[ReqId, set[CpuChunkId]](set)

        # The number of TP (Tensor Parallel) worker actors inside the last pipeline parallel stage.
        self.num_tp_workers = self._get_num_tp_workers()

        # Persistent counters tracking how many unique workers have finished a chunk.
        # Staging slots are only freed when the count reaches `self.num_tp_workers`.
        # Format: {chunk_id: set(process_index)}
        self._save_chunk_completion_counts = defaultdict(set)
        self._load_chunk_completion_counts = defaultdict(set)

        model_name = self.vllm_config.model_config.model

        self.decode_save = envs.TPU_OFFLOAD_DECODE_SAVE
        # NOTE(jcgu): currently, let's make chunk_size == block_size
        # chunk_size == n * block_size lead to
        #  1. multi-size chunks
        #  2. complicated resize (split, concatenate) operations due to
        #     real-chunk-size in save and load
        self.cpu_chunk_size = self.block_size

        self.partial_block_save_behavior: PARTIAL_BLOCK_SAVE_BEHAVIOR = "drop"

        # config staging buffer
        # NOTE(jcgu): Need to find a way to grab page_size_bytes in scheduler
        # otherwise, we can only use # of blocks as input, instead of buffer size in GB
        self.num_staging_blocks = envs.TPU_OFFLOAD_NUM_STAGING_BLOCKS
        self.staging_buffer_manager = StagingBufferManager(
            num_blocks=self.num_staging_blocks)

        self.metrics_collector = TPUKVCacheMetrics.get_or_create()

        logger.info_once(
            f"TPUOffloadConnectorScheduler initialized with: "
            f"block_size={self.block_size}, "
            f"cpu_chunk_size={self.cpu_chunk_size}, "
            f"num_cpu_chunks={self.num_cpu_chunks}, "
            f"model_name={model_name}, "
            f"decode_save={self.decode_save}, "
            f"partial_block_save_behavior={self.partial_block_save_behavior}, "
            f"num_staging_blocks={self.num_staging_blocks}.")

    def _get_num_tp_workers(self) -> int:
        r"""Calculates the number of Tensor Parallel (TP) workers (host-level processes) in the last pipeline stage.

        Terminology & Architecture Notes:
        1. Ray Actor (Worker Actor): In vLLM, distributed workers are instantiated
           as remote Ray Actors (processes running `RayWorkerProc`).
        2. TPU Worker: In a multi-host TPU environment executing in SPMD mode, there is
           exactly one worker actor process (Ray Actor) per host node. Thus, the total
           number of worker actors in the cluster equals `num_nodes`.
        3. TP (Tensor Parallel) Worker: Under Pipeline Parallelism (PP), the worker actors
           are divided into `pp_size` stages. Within each stage, they run in a tensor-parallel
           fashion. Therefore, each stage contains `num_nodes // pp_size` worker actors.
           Note that this represents the process-level (or host-level) TP size per stage.
           The physical device-level TP size (the total number of TPU cores/devices partitioning
           the tensors per stage) is this host count multiplied by the number of TPU devices
           per host node.

        Illustrative Example: TP, PP, and KV Cache Chunk Layout
        =======================================================
        Suppose we are running a large model across a distributed TPU cluster with the
        following configuration:

        Parameter           | Value | Description
        -------------------------------------------------------------------------------
        num_nodes           | 4     | 4 Ray Worker Actors, each mapped 1-to-1 to Host Node 0-3
        devices_per_node    | 8     | 8 TPU devices per Host (4 TPU v7x chips, 2 cores/chip)
        pp_size             | 2     | 2 Pipeline Parallel stages (Stage 0 and Stage 1)
        total_layers        | 32    | Total model layers (Layer 0 to Layer 31)

        Cluster Segmentation:
        ---------------------
        Stage 0 (Layers 0 to 15): Handled by Node 0 and Node 1 (Ray Actors 0 & 1).
        Stage 1 (Layers 16 to 31): Handled by Node 2 and Node 3 (Ray Actors 2 & 3).

        Visual Architecture Layout:
        ---------------------------
        Within each pipeline stage, the nodes execute in a Tensor-Parallel (TP) fashion
        across their combined TPU chips. For each stage, the physical TP size is:

        TP Size per Stage = (num_nodes // pp_size) * devices_per_node = 2 * 8 = 16 TPU Devices

                                  [ vLLM Driver Process ]
                                             │
                     ┌───────────────────────┴───────────────────────┐
                     ▼ (Stage 0: Layers 0-15)                        ▼ (Stage 1: Layers 16-31)
            ┌─────────────────────────────────┐             ┌─────────────────────────────────┐
            │          PP STAGE 0             │             │          PP STAGE 1             │
            ├────────────────├────────────────┤             ├────────────────├────────────────┤
            │ Node 0 (Actor0)│ Node 1 (Actor1)│             │ Node 2 (Actor2)│ Node 3 (Actor3)│
            ├────────────────├────────────────┤             ├────────────────├────────────────┤
            │Devices 0 to 7  │Devices 8 to 15 │             │Devices 0 to 7  │Devices 8 to 15 │
            └────────────────┴────────────────┘             └────────────────┴────────────────┘

        How a KV Cache Chunk is Sharded:
        --------------------------------
        Let's define a KV Cache Chunk that is scheduled to be offloaded from TPU HBM to
        Host CPU RAM:
        - Chunk Size: B = 64 blocks.
        - Model Attention Heads: H = 32 heads.
        - Sharding Dimension: Tensor Parallelism shards the attention heads dimension.

        Head Distribution across TP Workers:
        Because the physical TP size per stage is 16 TPU devices, the 32 attention heads are
        split evenly across those 16 devices (32 / 16 = 2 heads per device).

        Node / Ray Actor | TPU Devices       | Attention Heads Processed | Chunk Slice Handled
        -----------------------------------------------------------------------------------------
        Node 0 (Actor 0) | Devices 0 to 7    | Heads 0 to 15             | Slices of Layers 0-15
        Node 1 (Actor 1) | Devices 8 to 15   | Heads 16 to 31            | Slices of Layers 0-15
        Node 2 (Actor 2) | Devices 0 to 7    | Heads 0 to 15             | Slices of Layers 16-31
        Node 3 (Actor 3) | Devices 8 to 15   | Heads 16 to 31            | Slices of Layers 16-31

        Memory Layout of a Worker's Chunk Slice:
        - Stage 0 Workers (Actor 0 & 1) only process and offload the KV cache chunk for Layers 0 to 15.
        - Stage 1 Workers (Actor 2 & 3) only process and offload the KV cache chunk for Layers 16 to 31.

        The Save/Load Lifecycle & Driver Tracking:
        ------------------------------------------
        When the save command is triggered, all workers (Actors 0, 1, 2, 3) asynchronously
        gather their sharded slices from TPU HBM into their local host CPU staging buffers:

          Actor 0 (Stage 0) ───► Local Staging Buffer (Heads 0-15, Layers 0-15)
          Actor 1 (Stage 0) ───► Local Staging Buffer (Heads 16-31, Layers 0-15)
          Actor 2 (Stage 1) ───► Local Staging Buffer (Heads 0-15, Layers 16-31)
          Actor 3 (Stage 1) ───► Local Staging Buffer (Heads 16-31, Layers 16-31)

        Why Only Stage 1 Reports to the Driver:
        During distributed inference execution steps, only the last PP stage (Stage 1) returns
        model execution outputs and pipeline statistics to the master Driver process. Stage 0
        workers simply forward their intermediate activations to Stage 1 and do not directly
        return step-level metadata back to the driver.

        Consequently, when the save/load execution statistics are returned:
        - Actor 0 and Actor 1 finish their offloading but cannot natively report completion
          metadata back to the driver's execution loop.
        - Actor 2 and Actor 3 (Stage 1) append their offloading completion flags directly to
          the model runner outputs sent to the driver.

        Driver Notification Count:
        The driver receives completion notifications only from the active processes in the
        last stage (Stage 1):

        Expected Notifications = num_nodes // pp_size = 4 // 2 = 2 (from Actor 2 and Actor 3)

        Preventing Race Conditions:
        ---------------------------
        The staging buffers in CPU RAM are mapped to specific "slots". If the driver
        prematurely marks a chunk as "Ready" or frees its staging slot before both Actor 2 and
        Actor 3 have finished, a fast-moving subsequent request might overwrite the staging
        slot while Actor 3 is still actively reading/writing its slice of the heads.

        To prevent this:
        - The driver maintains a thread-safe counter for each chunk: completion_map[chunk_id] = 0.
        - When Actor 2 reports completion, the driver increments the counter to 1. The slot
          remains locked.
        - When Actor 3 reports completion, the driver increments the counter to 2.
        - Since the target of 2 (num_nodes // pp_size) is reached, the driver safely marks the
          chunk as fully offloaded/loaded and frees the staging buffer slot for future blocks.

        Returns:
            int: The target number of TP workers (host-level processes) in the last pipeline
                 stage (representing the number of expected completion stats per chunk).
        """
        num_nodes = 1
        multihost_backend = envs.TPU_MULTIHOST_BACKEND
        if multihost_backend and multihost_backend != "ray":
            raise ValueError(
                f"Multi-host KVCache offloading currently only supports Ray backend, "
                f"but TPU_MULTIHOST_BACKEND is set to: {multihost_backend}")

        if multihost_backend == "ray":
            import ray

            if not ray.is_initialized():
                raise ValueError(
                    "Multi-host KVCache offloading currently only supports Ray backend. "
                    "However, Ray is not initialized.")

            device_str = current_platform.ray_device_key
            num_nodes = len([
                n for n in ray.nodes() if device_str in n.get("Resources", {})
            ])

        # TODO: Pipeline Parallelism (PP) is not supported/tested for KV cache offloading yet.
        # Move or remove this note once PP mode is fully supported and verified.
        pp_size = self.vllm_config.parallel_config.pipeline_parallel_size
        num_tp_workers = num_nodes // pp_size
        logger.debug(
            f"Calculated num_tp_workers: {num_tp_workers} (num_nodes={num_nodes}, pp_size={pp_size})"
        )
        return num_tp_workers

    def _get_request_block_hashes(self, req: "Request") -> list[BlockHash]:
        # request's original block_hashes do not include the last partial block
        # TODO: add an option to use local token_processor
        return req.block_hashes

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        """
        Checks for external KV cache hit against the local CPU backend.
        """
        assert num_computed_tokens % self.block_size == 0, f"{num_computed_tokens} % {self.block_size} != 0"

        self.metrics_collector.record_lookup_request()

        # get block_hash
        block_hashes = self._get_request_block_hashes(request)
        num_total_blocks = len(block_hashes)
        logger.debug(f"Checking for cache hit: {request.request_id},"
                     f"total_token_len: {request.num_tokens}, "
                     f"block_hashes ({num_total_blocks}), "
                     f"already computed tokens: {num_computed_tokens}. ")

        # look for blocks in the cache
        num_hits = self.offload_manager.lookup(block_hashes)
        matched_block_hashes = block_hashes[:num_hits]

        self.offload_manager.touch(block_hashes)
        num_matched_blocks = len(matched_block_hashes)
        num_matched_tokens = num_matched_blocks * self.block_size
        assert num_matched_tokens <= request.num_tokens
        num_computed_blocks = num_computed_tokens // self.block_size
        num_blocks_to_load = max(num_matched_blocks - num_computed_blocks, 0)
        logger.info(
            f"Request {request.request_id}: Found {num_matched_tokens} (out of {request.num_tokens} existing tokens) matched tokens ({num_matched_blocks} blocks) in CPU backend (computed_blocks: {num_computed_blocks}, blocks_to_load: {num_blocks_to_load})."
        )

        if num_blocks_to_load > 0:
            # TODO: add metrics here to verify there is blocks to load ever
            # planning staging blocks for load
            num_avail_staging_blocks = self.staging_buffer_manager.get_num_free_staging_blocks(
            )
            if num_blocks_to_load > num_avail_staging_blocks:
                # reduce blocks_to_load (and matched tokens) when there are insufficient staging blocks.
                logger.debug(
                    f" Req({request.request_id}) found {num_matched_blocks} blocks ({num_matched_tokens} tokens), but only {num_avail_staging_blocks} staging blocks available."
                )
                num_blocks_to_load = num_avail_staging_blocks
                num_matched_blocks = num_blocks_to_load + num_computed_blocks
                num_matched_tokens = num_matched_blocks * self.block_size

            # still have something to load
            if num_blocks_to_load > 0:
                # NOTE(jcgu): put dummy chunk / block ids;
                # fill real ids later when the requests gets scheduled
                src_chunk_ids = [-1] * num_blocks_to_load
                dummy_dst_blocks = [-1] * num_blocks_to_load
                self._pre_load_specs[request.request_id] = LoadSpec(
                    num_matched_tokens=num_matched_tokens,
                    src_chunks=src_chunk_ids,
                    dst_blocks=dummy_dst_blocks,
                    num_skip_leading_tokens=num_computed_tokens,
                )
                num_allocated_staging_blocks = self.staging_buffer_manager.allocate(
                    request.request_id,
                    num_blocks=num_blocks_to_load,
                    usage="load")
                assert num_allocated_staging_blocks == num_blocks_to_load >= 0, f" failed to allocate {num_allocated_staging_blocks} (load) staging blocks for request {request.request_id}, expected {num_blocks_to_load}."

        # record the matched tokens in the cache, it will be needed in
        # init save_spec
        self._external_cache_hits[request.request_id] = num_matched_tokens
        self.metrics_collector.record_cache_hit(num_matched_tokens)
        self.metrics_collector.record_cache_miss(request.num_tokens -
                                                 num_matched_tokens)

        is_full_prefix_hit = (num_matched_tokens > 0
                              and num_matched_tokens == request.num_tokens)
        num_matched_for_scheduler = num_matched_tokens
        if is_full_prefix_hit:
            # When the entire prompt is found in the CPU cache (a "full hit"),
            # report N-1 matched tokens to the vLLM scheduler instead
            # of the true N. If we report a 100% match (N
            # matched tokens for a prompt of length N), the scheduler sees
            # zero new tokens and may not schedule the request for a prefill
            # step at all and hits
            # https://github.com/vllm-project/vllm/blob/b8b302cde434df8c9289a2b465406b47ebab1c2d/vllm/v1/core/sched/scheduler.py#L438 assetion.
            # By reporting N-1, we ensure the scheduler allocates resources
            # for and schedules the computation of the "last" token of the
            # prompt. The worker (`start_load_kv`) still load the KV of N
            # matched tokens, but the final token'KV will not be used, but be
            # "re-computed" in the following forward pass (the loaded data in
            # the slot gets override.) And from there, the request can
            # seamlessly transition to the decoding phase.
            num_matched_for_scheduler = num_matched_tokens - 1
            logger.debug(
                f"Request {request.request_id}: Full prompt hit. Reporting {num_matched_for_scheduler} matched tokens. Actual hit from backend is {num_matched_tokens} tokens"
            )
        num_to_load = max(0, num_matched_for_scheduler - num_computed_tokens)
        logger.info(
            f"Request {request.request_id}: After accounting for {num_computed_tokens} computed tokens, reporting {num_to_load} tokens to load."
        )

        # external_computed_tokens, load_kv_async
        return num_to_load, False

    def update_state_after_alloc(self, request: "Request",
                                 blocks: "KVCacheBlocks",
                                 num_external_tokens: int):
        """
        This hook is not used for the save logic.
        Update the dst_blocks in the load_spec
        """
        logger.debug(
            f"TPUOffloadConnectorScheduler: Entering update_state_after_alloc Request {request.request_id}: Scheduler allocated "
            f"{num_external_tokens} external tokens.")
        self._unfinished_requests[request.request_id] = request
        if num_external_tokens == 0:
            return

        # retrieve the load_spec
        load_spec = self._pre_load_specs.pop(request.request_id, None)
        if load_spec:
            assert load_spec.num_skip_leading_tokens % self.block_size == 0
            assert len(load_spec.src_chunks) == len(load_spec.dst_blocks)
            skip_leading_blocks = load_spec.num_skip_leading_tokens // self.block_size
            num_blocks_to_load = len(load_spec.src_chunks)
            num_matched_blocks = num_blocks_to_load + skip_leading_blocks
            assert num_matched_blocks == load_spec.num_matched_tokens // self.block_size, f"{num_matched_blocks} != {load_spec.num_matched_tokens} // {self.block_size}"

            block_hashes = self._get_request_block_hashes(request)
            all_blocks = blocks.get_block_ids()[0]
            logger.debug(
                f"  Request: {request.request_id} has {len(all_blocks)} blocks / {len(block_hashes)} block hashes."
            )

            # get the src chunk ids to load
            block_hashes_to_load = block_hashes[
                skip_leading_blocks:num_matched_blocks]
            chunks_to_load = self.offload_manager.prepare_load(
                block_hashes_to_load)
            src_chunk_ids = [chunk.chunk_id for chunk in chunks_to_load]

            # get dst block ids
            dst_blocks = all_blocks[skip_leading_blocks:num_matched_blocks]

            # update load spec
            load_spec.src_chunks = src_chunk_ids
            load_spec.dst_blocks = dst_blocks
            load_spec.can_load = True
            self.load_specs[request.request_id] = load_spec
            self._reqs_being_loaded[request.request_id] |= set(
                load_spec.src_chunks)
            logger.debug(
                f"Request {request.request_id} has {len(dst_blocks)} dst_blocks ({dst_blocks}) to load."
            )

    def _prepare_save_spec(
        self,
        tracker: RequestTracker,
        is_finished: bool,
        reused_blocks: Optional[set[int]] = None,
    ) -> Optional[SaveSpec]:
        """
        Creates a SaveSpec.
        It determines whether new tokens need to be saved based on the
        request's progress. `reused_blocks` are blocks of a finished request
        that may no longer hold its KV; the save stops before the first one.
        """
        req_id = tracker.req_id
        _request = self._unfinished_requests[req_id]

        # calculate blocks to save based on save_watermark
        num_tracked_tokens = len(tracker.token_ids)
        num_full_blocks = num_tracked_tokens // self.block_size
        adjusted_num_total_blocks = num_full_blocks
        adjusted_num_total_tokens = num_full_blocks * self.block_size
        assert adjusted_num_total_blocks <= len(
            tracker.block_ids
        ), f"Req({req_id}, len_tokens:{len(tracker.token_ids)}, num_tokens:{_request.num_tokens}, {adjusted_num_total_blocks} > {len(tracker.block_ids)}"

        # not all block_hashes (for resumed requests) are touched
        block_hashes = self._get_request_block_hashes(_request)
        self.offload_manager.touch(block_hashes[:adjusted_num_total_blocks])

        has_new_tokens = adjusted_num_total_tokens > tracker.save_watermark
        should_save = False
        # Determine if a save is needed for this step
        # when there are new token KVs:
        # 1. Prefill: always save (default)
        # 2. Decode (with save_decode=True)
        #  2.1 regular decode (not finished): accumulate until getting a full block
        #  2.2 request finished: save
        if has_new_tokens:
            if not tracker.is_decode_phase:
                # Prefill: always save the new-computed blocks
                should_save = True
            elif self.decode_save:
                if is_finished:
                    # After decode, if there are new final new tokens to save
                    should_save = True
                else:
                    # During decode, we do not drop or pad, just accumulate tokens until the next block boundary
                    next_block_boundary = (
                        tracker.save_watermark // self.block_size +
                        1) * self.block_size
                    logger.debug(
                        f"in decode phase, next_block_boundary: {next_block_boundary}, "
                    )
                    if adjusted_num_total_tokens == next_block_boundary:
                        should_save = True

            if should_save:
                logger.debug(
                    f"    - Preparing meta for req (save): {tracker.req_id}, "
                    f"is_finished={is_finished}, "
                    f"total_tokens={num_tracked_tokens}, "
                    f"adjusted_num_total_tokens={adjusted_num_total_tokens}, "
                    f"adjusted_num_total_blocks={adjusted_num_total_blocks}, "
                    f"saved_tokens={tracker.save_watermark}, "
                    f"has_new={has_new_tokens}, "
                    f"is_decode={tracker.is_decode_phase}, "
                    f"should_save={should_save}")

        # A SaveSpec is always prepared for a finished request to signal completion,
        # even if we don't save the underlying KV data. This is to ensure the TPUOffloadConnectorWorker
        # can correctly report finished request.
        save_spec = None
        if should_save:
            # get src block_ids for save
            # NOTE(jcgu): recompute skip_leading_blocks
            # if tracker.save_watermark has partial tokens in the last block
            # and we saved (i.e., pad) the entire block to cpu_backend, now we
            # want to save the kv of the new tokens in that block; because of
            # the new tokens in that block's token sequence, the block will
            # have a new key (hash value) in cpu_backend, so we should treat
            # the block as a new cache and save the entire block.
            # Example:
            # we have saved:
            # blocks:     [------b0------] [------b1------]
            # tokens:     [t0, t1, t2, t3] [t4, t5,]
            # cpu-backend:{key0: b0, key1:b1(2 tokens, padded)}
            #
            # Now, we have 2 new tokens in the sequence
            # blocks:     [------b0------] [------b1------]
            # tokens:     [t0, t1, t2, t3] [t4, t5, t6, t7]
            # cpu-backend:{key0: b0, key1:b1(2 tokens, padded),
            #              key1_2: b1_2(4 tokens)}
            # In cpu-backend, since b1's token-sequence has been changed, it
            # will have a new key.
            #
            # if we always drop the partial-filled block when saving, then there
            # will no such an issue.
            num_skip_leading_blocks = tracker.save_watermark // self.block_size
            num_skip_leading_tokens = num_skip_leading_blocks * self.block_size
            if reused_blocks:
                for idx in range(num_skip_leading_blocks,
                                 adjusted_num_total_blocks):
                    if tracker.block_ids[idx] in reused_blocks:
                        adjusted_num_total_blocks = idx
                        adjusted_num_total_tokens = idx * self.block_size
                        break
            num_blocks_to_save = adjusted_num_total_blocks - num_skip_leading_blocks

            # planning staging blocks for save
            num_avail_staging_blocks = self.staging_buffer_manager.get_num_free_staging_blocks(
            )
            if num_blocks_to_save > num_avail_staging_blocks:
                # reduce blocks_to_save due to limited free staging blocks
                logger.debug(
                    f" Req({tracker.req_id}) have {num_blocks_to_save} ({adjusted_num_total_blocks} - {num_skip_leading_blocks}) blocks to save, but only {num_avail_staging_blocks} staging blocks available."
                )
                num_blocks_to_save = num_avail_staging_blocks
                adjusted_num_total_blocks = num_skip_leading_blocks + num_blocks_to_save
                adjusted_num_total_tokens = adjusted_num_total_blocks * self.block_size

            if num_blocks_to_save > 0:
                block_hashes_to_save = block_hashes[
                    num_skip_leading_blocks:adjusted_num_total_blocks]
                allocate_output = self.offload_manager.allocate_for_save(
                    block_hashes_to_save)
                if allocate_output is not None:
                    # there are enough chunks to save
                    chunks_for_save, chunk_idxs = allocate_output
                    adjusted_num_blocks_to_save = len(chunks_for_save)
                    assert num_blocks_to_save >= adjusted_num_blocks_to_save, f"{num_blocks_to_save} < {adjusted_num_blocks_to_save}"
                    src_block_ids = tracker.block_ids[
                        num_skip_leading_blocks:adjusted_num_total_blocks]

                    dst_chunks = [chunk.chunk_id for chunk in chunks_for_save]
                    src_blocks = [src_block_ids[idx] for idx in chunk_idxs]

                    # This is a real save operation.
                    save_spec = SaveSpec(
                        num_skip_leading_tokens=num_skip_leading_tokens,
                        num_total_tokens=adjusted_num_total_tokens,
                        is_final_save=is_finished,
                        skip_save=False,
                        src_blocks=src_blocks,
                        dst_chunks=dst_chunks,
                    )
                    self._reqs_being_saved[req_id] |= set(dst_chunks)
                    num_allocated_blocks = self.staging_buffer_manager.allocate(
                        tracker.req_id,
                        num_blocks=adjusted_num_blocks_to_save,
                        usage="save")
                    assert num_allocated_blocks == adjusted_num_blocks_to_save >= 0, f" failed to allocate {num_allocated_blocks} (save) staging blocks for request {tracker.req_id}, expected {adjusted_num_blocks_to_save}."

                    if adjusted_num_total_tokens > tracker.save_watermark:
                        logger.debug(
                            f"      -> Old watermark {tracker.save_watermark}, new save_watermark count: {adjusted_num_total_tokens}"
                        )
                        tracker.save_watermark = adjusted_num_total_tokens

        if is_finished and save_spec is None:
            # TODO: rm the no-op save, since save status has been updated
            # through kv_connector_output.kv_connector_stats
            # For finished requests, there must be a no-op save to update the state in the worker side.
            # This is a "completion-only" signal because should_save is False.
            save_spec = SaveSpec(
                num_skip_leading_tokens=tracker.save_watermark,
                num_total_tokens=tracker.save_watermark,
                src_blocks=[],
                dst_chunks=[],
                is_final_save=True,
                skip_save=True,
            )

        return save_spec

    def _create_request_meta(
        self,
        tracker: RequestTracker,
        save_spec: Optional[SaveSpec],
        load_spec: Optional[LoadSpec],
    ) -> Optional[TPUReqMeta]:
        """Creates a TPUReqMeta object if a save or load operation is required."""
        if not save_spec and not (load_spec and load_spec.can_load):
            return None

        req_meta = TPUReqMeta(
            req_id=tracker.req_id,
            token_ids=tracker.token_ids,
            local_block_ids=tracker.block_ids,
            save_spec=save_spec,
            load_spec=load_spec,
        )
        logger.debug(
            f"    - creating metadata for cached req: {req_meta.req_id} "
            f"(has_save={req_meta.save_spec is not None}, "
            f"has_load={req_meta.load_spec is not None})")

        return req_meta

    def build_connector_meta(
            self,
            scheduler_output: SchedulerOutput) -> TPUOffloadConnectorMetadata:
        metadata = TPUOffloadConnectorMetadata()

        # TODO: should we delete phase_1 for finished_requests
        # Phase 1: Handle and clean up finished requests
        logger.debug(
            f"Phase 1: Processing {len(scheduler_output.finished_req_ids)} finished requests."
        )
        # vLLM has already freed the blocks of finished requests, and this
        # step may give them to the requests it schedules. Their forward or
        # KV load writes those blocks before the worker gathers the final
        # saves (in wait_for_save()), so a final save must not read them.
        # Blocks of a new request's prefix-cache hit are only read.
        written_blocks: set[int] = set()
        for new_req in scheduler_output.scheduled_new_reqs:
            load_spec = self.load_specs.get(new_req.req_id)
            num_hit_tokens = (load_spec.num_skip_leading_tokens
                              if load_spec else new_req.num_computed_tokens)
            num_hit_blocks = num_hit_tokens // self.block_size
            written_blocks.update(new_req.block_ids[0][num_hit_blocks:])
        for new_block_ids in scheduler_output.scheduled_cached_reqs.new_block_ids:
            if new_block_ids:
                written_blocks.update(new_block_ids[0])
        for finished_req_id in scheduler_output.finished_req_ids:
            logger.debug(f"  - Processing finished req: {finished_req_id}")
            tracker = self._request_trackers.get(finished_req_id, None)

            if not tracker:
                logger.warning(
                    f"  - No tracker found for finished req: {finished_req_id}. Skipping."
                )
                continue

            # Ensure any remaining decode tokens are flushed before cleanup
            save_spec = self._prepare_save_spec(tracker,
                                                is_finished=True,
                                                reused_blocks=written_blocks)
            if save_spec:
                req_meta = self._create_request_meta(tracker, save_spec, None)
                if req_meta:
                    metadata.requests_meta.append(req_meta)

            # Pop tracker and other state first.
            self._request_trackers.pop(finished_req_id, None)
            self._unfinished_requests.pop(finished_req_id, None)
            self.load_specs.pop(finished_req_id, None)

        # Phase 2: Process newly scheduled requests
        # This block handles requests being scheduled for the very first time.
        # It creates the initial RequestTracker and prepares the first work order.
        logger.debug(
            f"Phase 2: Processing {len(scheduler_output.scheduled_new_reqs)} new requests."
        )
        for request in scheduler_output.scheduled_new_reqs:
            req_id = request.req_id

            _request = self._unfinished_requests.get(req_id, None)
            if not _request:
                logger.warning(
                    f"  - No unfinished requests found for new req: {req_id}. Skipping."
                )
                continue

            logger.debug(
                f"  - Processing new req: {req_id}, {len(_request.block_hashes)} block_hashes."
            )
            num_new_scheduled_tokens = scheduler_output.num_scheduled_tokens[
                req_id]

            # Get the external cache hit count from our new, reliable source.
            num_external_hits = self._external_cache_hits.pop(req_id, 0)

            # Determine the total length of tokens the tracker should hold.
            # This is vLLM's already computed tokens + newly scheduled tokens.
            num_total_tokens_for_tracker = request.num_computed_tokens + num_new_scheduled_tokens
            # for async-scheduling (decode phase) / spec. decoding, some
            # tokens' kv may not be generated in the current step
            num_total_tokens_for_tracker = min(num_total_tokens_for_tracker,
                                               _request.num_tokens)
            # prefill_token_ids also holds the tokens a resumed request had
            # generated before it was preempted.
            tokens_for_tracker = request.prefill_token_ids[:
                                                           num_total_tokens_for_tracker]
            logger.debug(
                f"    - num_new_scheduled_tokens: {num_new_scheduled_tokens}, num_vllm_computed: {request.num_computed_tokens}, num_external_hits: {num_external_hits}"
            )
            logger.debug(
                f"    - Slicing prompt[:{num_total_tokens_for_tracker}] -> len(tokens_for_tracker): {len(tokens_for_tracker)}"
            )

            # Set the initial high-water mark for `save_watermark`.
            # This is the maximum of what vLLM has computed and what's in our external cache.
            initial_save_watermark = max(request.num_computed_tokens,
                                         num_external_hits)

            # Create and store the tracker, which will maintain the request's
            # state for its entire lifetime.
            # A request resumed after preemption is re-sent as a new request
            # (vllm-project/vllm#63373) and gets all of its blocks reallocated,
            # so its old tracker is stale.
            if req_id in self._request_trackers:
                logger.debug(f"  - Resetting tracker of resumed req: {req_id}")
                self._request_trackers.pop(req_id)
            # TODO: reduce duplicated info in request tracker
            tracker = RequestTracker(
                req_id=req_id,
                prompt_len=len(request.prompt_token_ids),
                block_ids=copy.deepcopy(request.block_ids[0]),
                token_ids=tokens_for_tracker,
                # The high-water mark for saved tokens starts after the cached prefix.
                save_watermark=initial_save_watermark,
            )
            self._request_trackers[req_id] = tracker
            logger.debug(
                f"    - Created tracker for {req_id} with initial state: {tracker}"
            )

            # Immediately prepare metadata for this new request.
            # This could include both a load operation (for the cached part)
            # and a save operation (for the newly computed part).
            load_spec = self.load_specs.pop(req_id, None)
            save_spec = self._prepare_save_spec(tracker, is_finished=False)
            req_meta = self._create_request_meta(tracker, save_spec, load_spec)
            if req_meta:
                metadata.requests_meta.append(req_meta)

        # Phase 3: Process cached (running) requests
        # This block handles requests that have already been pre-filled at least
        # once and are now being processed again
        # (e.g., chunked prefill, resumed_requests).
        cached_reqs = scheduler_output.scheduled_cached_reqs
        logger.debug(
            f"Phase 3: Processing {len(cached_reqs.req_ids)} cached requests.")
        for i, req_id in enumerate(cached_reqs.req_ids):
            _request = self._unfinished_requests.get(req_id, None)
            if _request is None:
                logger.warning(
                    f"  - No unfinished requests found for cached req: {req_id}. Skipping."
                )
                continue

            tracker = self._request_trackers[req_id]

            # Update request tracker
            # collect new tokens and new blocks
            num_new_tokens = scheduler_output.num_scheduled_tokens[req_id]
            # (local_computed_tokens + cpu_cache_hit_tokens) + new_tokens
            cur_total_tokens = _request.num_computed_tokens + num_new_tokens
            # for async-scheduling (decode phase) / spec. decoding, some
            # tokens' kv may not be generated in the current step
            cur_total_tokens = min(cur_total_tokens, _request.num_tokens)
            num_tracked_tokens = len(tracker.token_ids)
            # the slice of new tokens should be tracked
            new_token_ids = _request.all_token_ids[
                num_tracked_tokens:cur_total_tokens] if cur_total_tokens > num_tracked_tokens else []
            # newly allocated blocks
            new_blocks = cached_reqs.new_block_ids[i]
            if new_blocks is None:
                new_blocks = []

            # 2. update
            tracker.update(new_blocks, new_token_ids)

            # for cached requests, whose kv pages get evicted, there will be
            # load operations.
            load_spec = self.load_specs.pop(req_id, None)
            save_spec = self._prepare_save_spec(tracker, is_finished=False)
            req_meta = self._create_request_meta(tracker, save_spec, load_spec)
            if req_meta:
                metadata.requests_meta.append(req_meta)

        if metadata.requests_meta:
            logger.debug(
                f"Prepared {len(metadata.requests_meta)} requests for worker.")

        # after building connector_metadata, all load_specs should be consumed
        assert len(
            self.load_specs
        ) == 0, f" load_specs still has {list(self.load_specs.keys())}"

        # clean up the temporary states of requests that are not scheduled
        for req_id, _load_spec in self._pre_load_specs.items():
            logger.debug(f"non-scheduled-reuqest:{req_id}")
            _freed_num_staging_blocks = self.staging_buffer_manager.free(
                req_id, "load")
            assert _freed_num_staging_blocks == len(
                _load_spec.src_chunks
            ), f"{_freed_num_staging_blocks} != {len(_load_spec.src_chunks)}"
        self._pre_load_specs.clear()
        self._external_cache_hits.clear()

        return metadata

    def update_connector_output(self, connector_output: KVConnectorOutput):
        """
        Update KVConnector state from worker-side connectors output.

        Args:
            connector_output (KVConnectorOutput): the worker-side
                connectors output.
        """

        logger.debug(
            f"TPUOffloadConnectorScheduler: getting workers' output: finished_sending: {connector_output.finished_sending}, finished_recving: {connector_output.finished_recving}"
        )

        # Filter out worker events for requests that have already been cleaned up.
        # This prevents the vLLM engine from crashing on `assert req_id in self.requests`
        # when processing the final decode save or lagging responses.
        if connector_output.finished_sending:
            connector_output.finished_sending = {
                req_id
                for req_id in connector_output.finished_sending
                if req_id in self._unfinished_requests
            }

        if connector_output.finished_recving:
            connector_output.finished_recving = {
                req_id
                for req_id in connector_output.finished_recving
                if req_id in self._unfinished_requests
            }

        # per iteration, update the finished staging blocks
        if connector_output.kv_connector_stats and connector_output.kv_connector_stats.data is not None:
            assert isinstance(connector_output.kv_connector_stats,
                              KVOffloadConnectorStats)
            assert "finished_save_chunks" in connector_output.kv_connector_stats.data
            assert "finished_load_chunks" in connector_output.kv_connector_stats.data

            # 1. Process Saves
            save_stats = connector_output.kv_connector_stats.data.get(
                "finished_save_chunks", {})
            for req_id, saved_chunks in save_stats.items():
                fully_completed_save_chunks = []

                # Accumulate completions for each chunk ID.
                for chunk_id, process_index in saved_chunks:
                    self._save_chunk_completion_counts[chunk_id].add(
                        process_index)
                    logger.debug(
                        f"Save chunk completion update: req_id={req_id}, "
                        f"chunk_id={chunk_id}, "
                        f"completion_count={len(self._save_chunk_completion_counts[chunk_id])}"
                    )

                    # Only mark the chunk complete when all expected last-stage workers have reported it.
                    if len(self._save_chunk_completion_counts[chunk_id]
                           ) == self.num_tp_workers:
                        fully_completed_save_chunks.append(chunk_id)
                        del self._save_chunk_completion_counts[chunk_id]

                if fully_completed_save_chunks:
                    num_saved_chunks = len(fully_completed_save_chunks)
                    logger.debug(
                        f"  fully_completed_save_chunks for {req_id}: {fully_completed_save_chunks}"
                    )
                    # free staging blocks
                    self.staging_buffer_manager.free(
                        req_id,
                        usage="save",
                        num_finished_blocks=num_saved_chunks)

                    # update in-flight save
                    for saved_chunk_id in fully_completed_save_chunks:
                        assert saved_chunk_id in self._reqs_being_saved[req_id]
                        self._reqs_being_saved[req_id].remove(saved_chunk_id)
                    if len(self._reqs_being_saved[req_id]) == 0:
                        self._reqs_being_saved.pop(req_id, None)
                    else:
                        logger.debug(
                            f"  remaining_saving_blocks:{req_id}, {self._reqs_being_saved[req_id]}."
                        )

                    # update the status of occupied cpu chunks to 'ready_to_load' in LRU Cache Manager
                    self.offload_manager.mark_completion(
                        fully_completed_save_chunks, "save")

            # 2. Process Loads
            load_stats = connector_output.kv_connector_stats.data.get(
                "finished_load_chunks", {})
            for req_id, loaded_chunks in load_stats.items():
                fully_completed_load_chunks = []

                # Accumulate completions for each chunk ID.
                for chunk_id, process_index in loaded_chunks:
                    self._load_chunk_completion_counts[chunk_id].add(
                        process_index)
                    logger.debug(
                        f"Load chunk completion update: req_id={req_id}, "
                        f"chunk_id={chunk_id}, "
                        f"completion_count={len(self._load_chunk_completion_counts[chunk_id])}"
                    )

                    # Only mark the chunk complete when all expected last-stage workers have reported it.
                    if len(self._load_chunk_completion_counts[chunk_id]
                           ) == self.num_tp_workers:
                        fully_completed_load_chunks.append(chunk_id)
                        del self._load_chunk_completion_counts[chunk_id]

                if fully_completed_load_chunks:
                    num_loaded_chunks = len(fully_completed_load_chunks)
                    logger.debug(
                        f"  fully_completed_load_chunks for {req_id}: {fully_completed_load_chunks}"
                    )
                    self.staging_buffer_manager.free(
                        req_id,
                        usage="load",
                        num_finished_blocks=num_loaded_chunks)
                    # update in-flight load
                    for loaded_chunk_id in fully_completed_load_chunks:
                        assert loaded_chunk_id in self._reqs_being_loaded[
                            req_id]
                        self._reqs_being_loaded[req_id].remove(loaded_chunk_id)
                    if len(self._reqs_being_loaded[req_id]) == 0:
                        self._reqs_being_loaded.pop(req_id, None)
                    else:
                        logger.debug(
                            f"  remaining_loading_blocks:{req_id}, {self._reqs_being_loaded[req_id]}."
                        )
                    # release chunk pins in the LRU Cache Manager (ready for eviction if needed)
                    self.offload_manager.mark_completion(
                        fully_completed_load_chunks, "load")

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        """
        Called when a request has finished, before its blocks are freed.

        True if the request is being saved/sent asynchronously and blocks
        should not be freed until the request_id is returned from
        get_finished().
        Optional KVTransferParams to be included in the request outputs
        returned by the engine.
        return:
            delay_free_blocks, kv_xfer_params
        """
        delay_free = False
        # Return True to indicate the request is being saved asynchronously
        # and its blocks should not be freed yet.

        # A preempted request no longer owns the blocks in its tracker; they
        # may hold another request's KV by now, so its final flush must not
        # save them.
        tracker = self._request_trackers.get(request.request_id)
        if tracker is not None:
            num_full_blocks = len(tracker.token_ids) // self.block_size
            if (list(block_ids[:num_full_blocks])
                    != tracker.block_ids[:num_full_blocks]):
                tracker.save_watermark = max(tracker.save_watermark,
                                             num_full_blocks * self.block_size)

        logger.debug(f" finished request: {request.request_id}")

        return delay_free, None


class TPUOffloadConnectorWorker:
    """
    Executes physical KV cache transfers and manages host-side storage.

    The Worker is the performance engine of the offloading system. It performs
    high-speed transfers(and JIT-compiled tensor operations to collect and
    scatter the data) move data between TPU HBM and Host memory.

    Key Responsibilities:
    1. DMA Execution: Performs Host-to-Device (H2D) and Device-to-Host (D2H)
       transfers.
    2. Tensor Reshaping: Uses(`stack_kv_cache_cross_layers`,
       `update_kv_caches`) to collect and scatter non-contiguous
       KV blocks in the physical cache.
    3. Asynchronous Saves: Manages a background `ThreadPoolExecutor` to handle
       the CPU-side processing of offloaded data without blocking the main
       model execution loop.
    4. Progress Reporting: Records granular transfer stats (e.g., specific
       chunks completed) into `KVOffloadConnectorStats` for the Scheduler
       to reconcile.
    """

    def __init__(self, vllm_config: VllmConfig,
                 connector: "TPUOffloadConnector"):
        logger.info("TPUOffloadConnectorWorker: Entering __init__")
        self.vllm_config = vllm_config
        self.connector = connector
        self.block_size = vllm_config.cache_config.block_size

        self.runner: Optional[TPUModelRunner] = None
        self.mesh: Optional[Mesh] = None
        self.use_bucketed_swap_ops = not envs.TPU_OFFLOAD_SKIP_JAX_PRECOMPILE
        self.batched_save = envs.TPU_OFFLOAD_BATCHED_SAVE
        logger.info(f"use_bucketed_swap_ops={self.use_bucketed_swap_ops}, "
                    f"batched_save={self.batched_save}.")

        # cpu cache
        self.num_cpu_chunks = envs.TPU_OFFLOAD_NUM_CPU_CHUNKS
        self.cpu_backend = LocalCPUBackend(num_cpu_chunks=self.num_cpu_chunks)
        model_name = self.vllm_config.model_config.model
        logger.debug(
            f"Model name is {model_name}, KV block_size={self.block_size}")

        self.cpu_chunk_size = self.block_size
        # Thread pool for asynchronous TPU->CPU copies
        self.num_save_threads = envs.TPU_OFFLOAD_SAVE_THREADS
        self.save_executor = ThreadPoolExecutor(
            max_workers=self.num_save_threads,
            thread_name_prefix="tpu_save_handler")
        self.finished_save_reqs: set[ReqId] = set()
        # Tracks if wait_for_save has been called for the current step's metadata.
        self._processed_save_for_step = False
        # On-going asynchronous save operations tracking futures and their associated manifest.
        self._pending_save_futures: list[tuple[Future, list[SaveReqInfo]]] = []

        # record finished save / load blocks (with req_ids) for each iteration
        self.offload_stats = KVOffloadConnectorStats()

        self.metrics_collector = TPUKVCacheMetrics.get_or_create()

        self.host_memory_kind = "unpinned_host" if envs.TPU_OFFLOAD_USE_UNPINNED_HOST else "pinned_host"
        logger.info("Host memory kind : %s", self.host_memory_kind)

    def __del__(self):
        logger.info("TPUOffloadConnectorWorker: Entering __del__")
        self.save_executor.shutdown(wait=True)

    def register_runner(self, runner: TPUModelRunner):
        logger.info("TPUOffloadConnectorWorker: Entering register_runner")
        self.runner = runner
        self.devices = runner.devices
        self.mesh = runner.mesh
        # Get the spec of the kv_caches
        kv_caches = runner.kv_caches
        if kv_caches:
            self.kv_cache_layout = runner.get_kv_cache_layout()
            kv_layer = kv_caches[0]
            self.num_layers = len(kv_caches)
            self.shape = list(kv_layer.shape)
            self.dtype = kv_layer.dtype
            self.device_sharding = kv_layer.sharding
            self.num_kv_blocks = self.shape[0]

            # Group layers by shape for hybrid models
            self.grouped_layer_indices = self._group_layers_by_shape(kv_caches)
            self.grouped_layer_indices_tuple = tuple(
                tuple(group) for group in self.grouped_layer_indices)

            # Cache the kv sharding spec at initialization
            # to prevent recompilation. This avoids deriving
            # kv_caches[0].sharding.spec in update_kv_caches_one at runtime,
            # which can differ due to buffer donation side effects
            self.cached_kv_sharding_spec = kv_layer.sharding.spec

            # NOTE(jcgu): shardings for the output of D2H / H2D transfer
            # default: [num_blocks, block_size, num_head, 2, head_dim]
            self.host_sharding = jax.sharding.NamedSharding(
                mesh=self.device_sharding.mesh,
                spec=self.device_sharding.spec,
                memory_kind=self.host_memory_kind)

            flatten_spec = (None, ) + self.device_sharding.spec[2:] if len(
                self.device_sharding.spec) >= 2 else (None, )
            # [num_blocks * block_size, num_head, 2, head_dim]
            self.flatten_device_sharding = jax.sharding.NamedSharding(
                mesh=self.device_sharding.mesh,
                spec=jax.sharding.PartitionSpec(*flatten_spec),
                memory_kind="device")
            self.flatten_host_sharding = jax.sharding.NamedSharding(
                mesh=self.device_sharding.mesh,
                spec=jax.sharding.PartitionSpec(*flatten_spec),
                memory_kind=self.host_memory_kind)

            expanded_spec = (None,
                             None) + self.device_sharding.spec[1:] if len(
                                 self.device_sharding.spec) >= 1 else (None,
                                                                       None)
            # [1, num_layers, block_size, num_head, 2, head_dim]
            self.expanded_host_sharding = jax.sharding.NamedSharding(
                mesh=self.device_sharding.mesh,
                spec=jax.sharding.PartitionSpec(*expanded_spec),
                memory_kind=self.host_memory_kind)
            self.expanded_device_sharding = jax.sharding.NamedSharding(
                mesh=self.device_sharding.mesh,
                spec=jax.sharding.PartitionSpec(*expanded_spec),
                memory_kind="device")
            self.indices_sharding = jax.sharding.NamedSharding(
                mesh=self.device_sharding.mesh,
                spec=jax.sharding.PartitionSpec(),
                memory_kind="device")

            # used for scatter (kv blocks -> kv cache)
            self.stacked_kv_block_dim_nums = jax.lax.ScatterDimensionNumbers(
                update_window_dims=tuple(range(1, 5)),
                inserted_window_dims=(0, ),
                scatter_dims_to_operand_dims=(0, ))

            logger.info(
                "KV Cache details registered in TPUOffloadConnectorWorker:")
            logger.info(f"  - Num layers: {self.num_layers}")
            logger.info(f"  - Shape per layer: {self.shape}")
            logger.info(f"  - DType: {self.dtype}")
            logger.info(f"  - Device sharding: {self.device_sharding}")
            logger.info(f"  - Sharding Spec: {self.cached_kv_sharding_spec}")
            logger.info(f"  - Layout: {self.kv_cache_layout}")
            logger.info(f"  - Total KV blocks: {self.num_kv_blocks}")
        else:
            raise ValueError(
                "TPUOffloadConnectorWorker registered with no KV caches.")

        # Pre-compile the JIT functions for KV cache swapping.
        if self.use_bucketed_swap_ops:
            self._precompile_kv_swap_operations()

    def _group_layers_by_shape(self,
                               kv_caches: list[jax.Array]) -> list[list[int]]:
        groups = {}  # shape_suffix -> list of layer indices
        for i, cache in enumerate(kv_caches):
            # Cache shape: (num_blocks, block_size, heads, packing, head_dim)
            shape_suffix = cache.shape[2:]
            if shape_suffix not in groups:
                groups[shape_suffix] = []
            groups[shape_suffix].append(i)

        # Sort shapes to be deterministic
        sorted_shapes = sorted(groups.keys(), key=str)
        return [groups[shape] for shape in sorted_shapes]

    def _decompose_into_buckets(self, block_ids: list[int]) -> list[list[int]]:
        """
        Decomposes a number into a sum of numbers from the BLOCK_SIZE_BUCKETS
        list using a greedy approach.
        Return:
            a list of block_id bucks
        """
        sorted_buckets = sorted(BLOCK_SIZE_BUCKETS, reverse=True)
        decomposed_blocks = []
        offset = 0
        remaining = len(block_ids)

        while remaining > 0:
            for bucket_size in sorted_buckets:
                if remaining >= bucket_size:
                    decomposed_blocks.append(block_ids[offset:offset +
                                                       bucket_size])
                    offset += bucket_size
                    remaining -= bucket_size
                    break
            else:
                # This should not happen if 1 is in the buckets
                raise ValueError("Could not decompose with given buckets.")
        return decomposed_blocks

    def _do_stack(self,
                  kv_caches,
                  block_ids_arr,
                  num_blocks,
                  grouped_indices=None):
        if grouped_indices is None:
            grouped_indices = self.grouped_layer_indices_tuple
        if self.mesh.shape.get('attn_dp', 1) > 1:
            return pure_jax_stack_kv_cache_cross_layers(
                kv_caches, block_ids_arr, num_blocks, grouped_indices)
        else:
            return stack_kv_cache_cross_layers(kv_caches, block_ids_arr,
                                               num_blocks, grouped_indices)

    def _do_update(self,
                   kv_caches,
                   kv_cache_slices,
                   dst_blocks,
                   mesh,
                   cached_kv_sharding_spec,
                   indices_sharding,
                   grouped_indices=None):
        if grouped_indices is None:
            grouped_indices = self.grouped_layer_indices_tuple
        if self.mesh.shape.get('attn_dp', 1) > 1:
            return pure_jax_update_kv_caches_one(kv_caches, kv_cache_slices,
                                                 dst_blocks, mesh,
                                                 cached_kv_sharding_spec,
                                                 indices_sharding,
                                                 grouped_indices)
        else:
            return update_kv_caches_one(kv_caches, kv_cache_slices, dst_blocks,
                                        mesh, cached_kv_sharding_spec,
                                        indices_sharding, grouped_indices)

    def _precompile_kv_swap_operations(self):
        """
        Pre-compiles the functions used for KV cache swapping
        with a variety of common block sizes to avoid runtime recompilation.
        """
        logger.debug("Starting pre-compilation of KV cache swap operations")
        start_time = time.time()
        paged_kv_for_compilation = self.runner.kv_caches
        num_warmup = 2
        all_block_ids = list(range(self.num_kv_blocks))

        with jax.set_mesh(self.mesh):
            for num_blocks in BLOCK_SIZE_BUCKETS:
                try:
                    logger.debug(f"  - Compiling for {num_blocks} blocks...")

                    # Warm up
                    for _ in range(num_warmup):
                        dummy_block_ids = random.sample(
                            all_block_ids, num_blocks)
                        dummy_block_ids_arr = jnp.array(dummy_block_ids)

                        # 1. gather / stack (for save)
                        paged_kv_for_compilation, stacked_dummy_kv_caches_tpu = self._do_stack(
                            paged_kv_for_compilation, dummy_block_ids_arr,
                            num_blocks, self.grouped_layer_indices_tuple)
                        if isinstance(stacked_dummy_kv_caches_tpu[0], list):
                            stacked_dummy_kv_caches_tpu = [[
                                jax.device_put(x,
                                               self.expanded_device_sharding)
                                for x in group_chunks
                            ] for group_chunks in stacked_dummy_kv_caches_tpu]
                        else:
                            stacked_dummy_kv_caches_tpu = [
                                jax.device_put(chunk,
                                               self.expanded_device_sharding)
                                for chunk in stacked_dummy_kv_caches_tpu
                            ]
                        jax.block_until_ready(stacked_dummy_kv_caches_tpu)

                        # 2. update / insert  kv (for load)
                        updated_kv_caches = self._do_update(
                            paged_kv_for_compilation,
                            stacked_dummy_kv_caches_tpu, dummy_block_ids,
                            self.mesh, self.cached_kv_sharding_spec,
                            self.indices_sharding,
                            self.grouped_layer_indices_tuple)

                        jax.block_until_ready(updated_kv_caches)
                        paged_kv_for_compilation = updated_kv_caches

                except Exception as e:
                    logger.warning(
                        f"    - Failed to pre-compile for {num_blocks} blocks: {e}",
                        exc_info=True)

        self.runner.kv_caches = paged_kv_for_compilation
        duration = time.time() - start_time
        logger.debug("KV cache swap pre-compilation finished in %.2f [secs].",
                     duration)

    def _bucketed_stack_kv_caches(
        self,
        kv_caches: list[jax.Array],
        block_ids: list[int],
    ) -> tuple[list[jax.Array], list[Any]]:
        """
        Gathers KV cache data for the given block_ids by breaking the operation
        into bucket-aligned chunks to leverage JIT compilation cache.
        """
        num_blocks = len(block_ids)
        if num_blocks == 0:
            return kv_caches, []
        if num_blocks in BLOCK_SIZE_BUCKETS:
            block_ids_arr = jnp.array(block_ids)
            return self._do_stack(kv_caches, block_ids_arr, num_blocks)

        # 2. Report the latency of decomposed_block_sizes
        decomposed_block_buckets = self._decompose_into_buckets(block_ids)
        decomposed_block_slice_arr = [
            jnp.array(x) for x in decomposed_block_buckets
        ]
        logger.debug(
            f"Decomposing gather for {num_blocks} blocks into buckets: {decomposed_block_buckets}"
        )
        # We thread current_kv_caches through the loop to handle buffer donation.
        # Since stack_kv_cache_cross_layers consumes its input, we must use
        # the newly returned handle for each subsequent bucketed operation.
        current_kv_caches = kv_caches
        gathered_chunks = []
        for i, decomposed_block_bucket in enumerate(decomposed_block_buckets):
            _num_blocks = len(decomposed_block_bucket)
            block_slice = decomposed_block_slice_arr[i]
            # Update current_kv_caches with the latest valid handle
            current_kv_caches, gathered_chunk = self._do_stack(
                current_kv_caches, block_slice, len(decomposed_block_bucket))
            gathered_chunks.extend(gathered_chunk)

        return current_kv_caches, gathered_chunks

    def _bucketed_update_kv_caches(
        self,
        kv_caches: list[jax.Array],
        kv_cache_slices: list[Any],
        dst_blocks: list[int],
    ) -> list[jax.Array]:
        """
        Inserts KV cache slices into the main cache in bucket-aligned chunks.
        """
        num_blocks = len(dst_blocks)
        if num_blocks == 0:
            return kv_caches
        if num_blocks in BLOCK_SIZE_BUCKETS:
            return self._do_update(kv_caches, kv_cache_slices, dst_blocks,
                                   self.mesh, self.cached_kv_sharding_spec,
                                   self.indices_sharding)

        decomposed_block_buckets = self._decompose_into_buckets(dst_blocks)
        logger.debug(
            f"Decomposing insert for {num_blocks} blocks into bucket: {decomposed_block_buckets}"
        )

        updated_kv_caches = kv_caches
        block_offset = 0
        for _, decomposed_block_bucket in enumerate(decomposed_block_buckets):
            bucket_size = len(decomposed_block_bucket)
            next_offset = block_offset + bucket_size
            slices_for_bucket = kv_cache_slices[block_offset:next_offset]
            updated_kv_caches = self._do_update(
                updated_kv_caches, slices_for_bucket, decomposed_block_bucket,
                self.mesh, self.cached_kv_sharding_spec, self.indices_sharding,
                self.grouped_layer_indices_tuple)
            block_offset = next_offset

        return updated_kv_caches

    def _prepare_save_plan(
        self,
        meta: TPUReqMeta,
    ) -> tuple[list[int], list[int]] | None:
        """
        Validate and plan the blocks for the save operation for the given request.
        Returns:
            Optional[tuple[list[int], list[int]]]: A tuple containing the list of
                source TPU blocks and destination CPU chunks if the save operation
                is valid and contains data to be gathered. Returns None if the
                request should be skipped or contains no new tokens to gather.
        """
        save_spec = meta.save_spec
        blocks_to_save = save_spec.src_blocks
        dst_chunks = save_spec.dst_chunks
        req_id = meta.req_id
        full_block_ids = meta.local_block_ids
        full_token_ids = meta.token_ids
        num_total_tokens = save_spec.num_total_tokens
        num_skip_leading_tokens = save_spec.num_skip_leading_tokens
        assert num_total_tokens <= len(
            full_token_ids), f"{num_total_tokens} > {len(full_token_ids)}"

        num_tokens_to_save = num_total_tokens - num_skip_leading_tokens
        if num_tokens_to_save <= 0 and not save_spec.is_final_save:
            logger.debug(f"Request {req_id}: No new tokens to save.")
            return None

        process_token_ids = full_token_ids[:num_total_tokens]
        tokens_to_save = process_token_ids[num_skip_leading_tokens:]

        logger.debug(
            f"Request {req_id} save details: "
            f"full_block_ids len={len(full_block_ids)}, "
            f"num_skip_leading_tokens={num_skip_leading_tokens}, "
            f"num_total_tokens={num_total_tokens}, "
            f"num_tokens_to_save={num_tokens_to_save}, "
            f"blocks_to_save({len(blocks_to_save)}: {blocks_to_save}), "
            f"dst_chunks({len(dst_chunks)}: {dst_chunks}) ")

        if not blocks_to_save and tokens_to_save:
            logger.warning(
                f"Request {req_id}: Tokens to save but no corresponding blocks found."
            )
            return None

        if not tokens_to_save:
            logger.debug(
                f"Request {req_id}: No new tokens to save, but processing as final save."
            )
            return None

        # Verify if blocks_to_save is a contiguous subarray of full_block_ids
        first_src_block = blocks_to_save[0]
        last_src_block = blocks_to_save[-1]
        try:
            first_block_idx_in_full = full_block_ids.index(first_src_block)
            last_block_idx_in_full = full_block_ids.index(last_src_block)
            if not (last_block_idx_in_full - first_block_idx_in_full + 1
                    == len(blocks_to_save)):
                raise ValueError(
                    f"Request({req_id}): blocks_to_save {blocks_to_save} does not exist in full_block_ids {full_block_ids}"
                )
        except Exception:
            raise ValueError(
                f"Request({req_id}): blocks_to_save {blocks_to_save} contains blocks not present in local_block_ids {full_block_ids}"
            )

        return blocks_to_save, dst_chunks

    def _gather_tpu_blocks(self, req_id: ReqId, full_block_ids: list[int],
                           full_token_ids: list[int],
                           save_spec: SaveSpec) -> tuple | None:
        """
        Implements Stage 1 of the Save pipeline:
        Validates request, calculates blocks to save, and gathers data from TPU
        physical cache into the HBM staging buffer.

        Returns: None if early exit, or tuple(flat_kv_caches_tpu, num_blocks_to_save, dst_chunks, blocks_to_save)
        """
        if not self.runner or not self.runner.kv_caches:
            logger.error(f"Cannot save blocks for request {req_id}: runner or "
                         "KV caches not registered.")
            return None

        meta = TPUReqMeta(req_id=req_id,
                          token_ids=full_token_ids,
                          local_block_ids=full_block_ids,
                          save_spec=save_spec)
        plan = self._prepare_save_plan(meta)
        if plan is None:
            # save plan is validate
            return None

        blocks_to_save, dst_chunks = plan
        num_blocks_to_save = len(blocks_to_save)

        if self.use_bucketed_swap_ops:
            kv_caches, gathered_kv_caches_tpu = self._bucketed_stack_kv_caches(
                self.runner.kv_caches, blocks_to_save)
        else:
            blocks_to_save_arr = jnp.array(blocks_to_save)
            kv_caches, gathered_kv_caches_tpu = self._do_stack(
                self.runner.kv_caches, blocks_to_save_arr, num_blocks_to_save)
        self.runner.kv_caches = kv_caches

        if gathered_kv_caches_tpu is not None:
            if isinstance(gathered_kv_caches_tpu[0], list):
                shape_str = f"[{', '.join(str(x.shape) for x in gathered_kv_caches_tpu[0])}]"
                sharding_str = f"[{', '.join(str(x.sharding) for x in gathered_kv_caches_tpu[0])}]"
            else:
                shape_str = str(gathered_kv_caches_tpu[0].shape)
                sharding_str = str(gathered_kv_caches_tpu[0].sharding)
            logger.debug(f"extracted_blocks_tpu: {shape_str}, {sharding_str}")

        # We return the data needed for the next phase
        return gathered_kv_caches_tpu, num_blocks_to_save, dst_chunks, blocks_to_save

    def _batched_gather_tpu_blocks(
        self, metadata: TPUOffloadConnectorMetadata
    ) -> tuple[Any, list[SaveReqInfo], int] | None:
        """
        Implements Stage 1 of the Batched Save pipeline:
        Validates all requests in the batch using the standard _prepare_save_plan
        logic (ensuring per-request block contiguity), and gathers all data into
        a single contiguous unified HBM staging buffer.

        Returns:
            A tuple containing:
                - flat_kv_caches_tpu (Any): The unified HBM staging buffer containing
                    gathered KV blocks from all requests in the batch.
                - manifest (list[SaveReqInfo]): A list of metadata for each request
                    in the batch, used to "unstitch" the unified buffer back into
                    individual request chunks on the Host.
                - total_blocks (int): The total number of KV blocks gathered into the
                    unified buffer.
            Or None if no blocks were gathered for saving.
        """
        if not self.runner or not self.runner.kv_caches:
            logger.error(
                "Cannot save blocks: runner or KV caches not registered.")
            return None

        all_src_blocks = []
        manifest = []
        for meta in metadata.requests_meta:
            if meta.save_spec is None:
                continue

            if meta.save_spec.skip_save:
                logger.debug(
                    f"Request {meta.req_id}: Scheduler signaled to skip save.")
                if meta.save_spec.is_final_save:
                    logger.debug(
                        f"Request {meta.req_id}: Final save is a no-op. Marking as finished."
                    )
                    self.finished_save_reqs.add(meta.req_id)
                continue

            plan = self._prepare_save_plan(meta)
            if plan is None:
                continue

            blocks_to_save, dst_chunks = plan
            num_blocks_to_save = len(blocks_to_save)

            all_src_blocks.extend(blocks_to_save)
            manifest.append(
                SaveReqInfo(req_id=meta.req_id,
                            num_blocks=num_blocks_to_save,
                            dst_chunks=dst_chunks,
                            is_final_save=meta.save_spec.is_final_save))

            logger.debug(
                f"Request {meta.req_id} contributes {num_blocks_to_save} "
                f"blocks to unified batch. Current total: {len(all_src_blocks)} "
                f"blocks from {len(manifest)} requests.")

        if not all_src_blocks:
            if manifest:
                return None, manifest, 0
            return None

        # 2. SYNC BLOCKING: Unified Batch Gather
        total_num_blocks_to_save = len(all_src_blocks)
        if self.use_bucketed_swap_ops:
            kv_caches, gathered_kv_caches_tpu = self._bucketed_stack_kv_caches(
                self.runner.kv_caches, all_src_blocks)
        else:
            all_src_blocks_arr = jnp.array(all_src_blocks)
            kv_caches, gathered_kv_caches_tpu = self._do_stack(
                self.runner.kv_caches, all_src_blocks_arr,
                total_num_blocks_to_save, self.grouped_layer_indices_tuple)
        self.runner.kv_caches = kv_caches

        if gathered_kv_caches_tpu is not None:
            if isinstance(gathered_kv_caches_tpu[0], list):
                shape_str = f"[{', '.join(str(x.shape) for x in gathered_kv_caches_tpu[0])}]"
                sharding_str = f"[{', '.join(str(x.sharding) for x in gathered_kv_caches_tpu[0])}]"
            else:
                shape_str = str(gathered_kv_caches_tpu[0].shape)
                sharding_str = str(gathered_kv_caches_tpu[0].sharding)
            logger.debug(
                f"extracted_blocks_tpu (batch): {shape_str}, {sharding_str}")

        return gathered_kv_caches_tpu, manifest, total_num_blocks_to_save

    def _transfer_and_register_cpu_chunks(self,
                                          chunks_on_cpu: Any,
                                          total_num_blocks_to_save: int,
                                          manifest: list[SaveReqInfo],
                                          is_batched: bool = False):
        """
        Asynchronously waits for KV blocks to finish transfer to CPU,
        unstitches them, and registers them with the CPU RAM backend store.
        Note: The transfer (`jax.device_put`) is initiated in the main thread.

        Unstitching Mechanism:
        1. Unified Transfer: A single large swap operation moves total_num_blocks_to_save
           from TPU to CPU.
        2. Sequential Slicing: The logic iterates through the manifest.
        3. Request Decomposition: Slices 'num_blocks' from the unified buffer
           and maps them to their respective 'dst_chunks' IDs.
           For non-batched save (is_batched=False), we expect only one
           request metadata in the manifest.

        The following diagram illustrates the batched save case (is_batched=True).
        TPU HBM (Non-Contiguous)          Unified Staging Buffer (TPU)
        +-------+                         +-------+-------+-------+-------+-------+
        | Req A | B1, B2                  | B1    | B2    | B3    | B4    | B5    |
        | Req B | B3, B4, B5      ====>   +-------+-------+-------+-------+-------+
        +-------+                         | <--- Req A -->| <------ Req B ------> |
                                          +-------+-------+-------+-------+-------+
                                                             ||
                                                             || DMA (Single Call)
                                                             ||
                                           Unified Host Buffer (CPU RAM)
                                          +-------+-------+-------+-------+-------+
                                          | B1    | B2    | B3    | B4    | B5    |
                                          +-------+-------+-------+-------+-------+
                                                             ||
              Unstitching Logic <============================++
                      ||
                      ||
        Local CPU Backend (Cache)
        +---------------------------------------+
        | ID: C100 (B1) | ID: C101 (B2) | ...   |  <-- Req A chunks
        +---------------------------------------+
        """
        start_time = time.time()
        # 1. Swap Out the buffer
        jax.block_until_ready(chunks_on_cpu)
        # no split

        duration = time.time() - start_time
        logger.debug(f"Successfully saved {total_num_blocks_to_save} blocks "
                     f"to CPU in {duration:.4f} seconds.")
        self.metrics_collector.record_d2h_transfer_latency(duration)

        total_size_bytes = sum(
            self._chunk_nbytes(chunk) for chunk in chunks_on_cpu)
        logger.debug(
            f"Total size of chunks_on_cpu: {total_size_bytes / 1024**2:.2f} MB"
        )
        self.metrics_collector.record_d2h_bytes(total_size_bytes)

        if duration > 0:
            bw_gbps = (total_size_bytes / (1024**3)) / duration
            self.metrics_collector.record_d2h_transfer_bw(bw_gbps)

        # 2. Unstitch and Register
        post_transfer_start_time = time.time()
        block_offset = 0
        for info in manifest:
            for i in range(info.num_blocks):
                chunk_id = info.dst_chunks[i]
                self.cpu_backend.add(chunk_id, chunks_on_cpu[block_offset + i])
                logger.debug(f" Saving to CPU chunk: "
                             f"chunk_id={chunk_id}, "
                             f" local_chunk_idx={block_offset + i}")

            block_offset += info.num_blocks

        post_transfer_duration = time.time() - post_transfer_start_time

        log_prefix = "Batch" if is_batched else f"Request {manifest[0].req_id}"
        logger.debug(
            f"{log_prefix}: e2e host processing of {total_num_blocks_to_save} chunks took {post_transfer_duration:.4f} seconds."
        )

    def _chunk_nbytes(self, chunk):
        if isinstance(chunk, list):
            return sum(s.nbytes for s in chunk)
        return chunk.nbytes

    def _start_batched_save_kv(self, metadata: TPUOffloadConnectorMetadata):
        """
        Groups all HBM->CPU transfers across requests for a given batch
        into a single gather and swap operation

        Budgeting & Correctness:
        This optimization is "transparent" to the StagingBufferManager. The Scheduler
        performs per-request transactional allocations in build_connector_meta.
        Because the total staging area is fixed, and the sum of individual
        allocations is guaranteed to be within that limit, the unified batch
        created here is always correctly budgeted and will not cause HBM OOM.
        """
        # 1. SYNC BLOCKING: Unified Gather and Validation
        gather_result = self._batched_gather_tpu_blocks(metadata)
        if gather_result is None:
            logger.debug("Batched gather returned None, no blocks to save.")
            return

        flat_kv_caches_tpu, manifest, total_num_blocks_to_save = gather_result

        # 2. ASYNC NON-BLOCKING: Single Batch Transfer
        def _async_batch_transfer_task(*args, **kwargs):
            try:
                self._transfer_and_register_cpu_chunks(*args, **kwargs)
            except Exception as e:
                logger.error(f"Error in batched transfer: {e}", exc_info=True)

        logger.debug(
            f"Submitting batched transfer task for {len(manifest)} requests, {total_num_blocks_to_save} blocks total."
        )
        # Note: We use manifest for the pending future tracking.
        # record_save will be handled in the main thread by _process_completed_saves.

        # NOTE: JAX device_put operations MUST be executed on the main thread.
        # In a multi-host distributed TPU setup, executing JAX transfers (HBM to Host RAM movement)
        # inside a background thread pool can cause thread scheduling context switch delays. This can
        # lead to out-of-order TPU driver queues across different worker hosts.
        #
        # Example timeline causing mismatch (in the multi-host case):
        # - Worker 0 background thread runs fast: Model_Step_1 -> Reshard_Transfer -> Model_Step_2
        # - Worker 1 background thread is delayed: Model_Step_1 -> Model_Step_2 -> Reshard_Transfer
        #
        # When execution starts, Worker 0 runs Reshard_Transfer while Worker 1 runs Model_Step_2,
        # leading to a desync and cluster deadlock. Running all JAX operations on the main thread
        # ensures the TPU queue sequence remains exactly synchronized across all worker hosts.
        chunks_on_cpu = []
        for i in range(total_num_blocks_to_save):
            tpu_chunk = flat_kv_caches_tpu[i]
            if isinstance(tpu_chunk, list):
                cpu_chunk = [
                    jax.device_put(x, self.expanded_host_sharding)
                    for x in tpu_chunk
                ]
            else:
                cpu_chunk = jax.device_put(tpu_chunk,
                                           self.expanded_host_sharding)
            chunks_on_cpu.append(cpu_chunk)

        future = self.save_executor.submit(_async_batch_transfer_task,
                                           chunks_on_cpu,
                                           total_num_blocks_to_save,
                                           manifest,
                                           is_batched=True)
        self._pending_save_futures.append((future, manifest))

    def _get_blocks_for_req_from_metadata(
            self, info: SaveReqInfo,
            metadata: TPUOffloadConnectorMetadata) -> list[int]:
        """
        Retrieves the source TPU block IDs for a specific request from the
        unified metadata.
        """
        for meta in metadata.requests_meta:
            if meta.req_id == info.req_id and meta.save_spec:
                return meta.save_spec.src_blocks
        return []

    def start_save_kv(self):
        """
        This function is the worker-side entry point for transfering data from the
        TPU's sharded KV cache to the Host CPU RAM. Initiates the two-stage asynchronous
        save (offload) pipeline.

        Stage 1: Gather (Synchronous/Blocking)
        - Uses a JIT-compiled gather kernel to collect non-contiguous KV blocks
          to a HBM staging buffer.
        - This step is blocking to ensure data consistency before the next
          model iteration. Once the data is copied to the staging buffer, vllm can
          reclaim the KV blocks.

        Stage 2: Swap-Out (Asynchronous/Non-Blocking)
        - Submits a background task to the ThreadPoolExecutor to perform
          the Device-to-Host (D2H) transfer.
        - The background thread moves data from HBM to Host RAM and
          registers the chunks in the LocalCPUBackend.
        """
        # assert self.cpu_backend, "please initialize cpu_backend first."
        # This method is idempotent. If the save operations for the current
        # step's metadata have already been processed, we can exit early.
        if self._processed_save_for_step:
            return

        metadata = self.connector._get_connector_metadata()
        if not isinstance(metadata, TPUOffloadConnectorMetadata):
            logger.debug(
                "wait_for_save:not an instances of TPUOffloadConnectorMetadata"
            )
            self._processed_save_for_step = True
            return

        if not metadata.requests_meta:
            self._processed_save_for_step = True
            return

        if self.batched_save:
            self._start_batched_save_kv(metadata)
            self._processed_save_for_step = True
            return

        # Handle save requests
        for meta in metadata.requests_meta:
            if meta.save_spec:
                if meta.save_spec.skip_save:
                    logger.debug(
                        f"Request {meta.req_id}: Scheduler signaled to skip save."
                    )
                    if meta.save_spec.is_final_save:
                        logger.debug(
                            f"Request {meta.req_id}: Final save is a no-op. Marking as finished."
                        )
                        self.finished_save_reqs.add(meta.req_id)
                    continue

                # 1. non-blocking gather from TPU
                # We wrap this in a try/except to catch validation errors immediately.
                try:
                    gather_result = self._gather_tpu_blocks(
                        meta.req_id, meta.local_block_ids, meta.token_ids,
                        meta.save_spec)
                except Exception as e:
                    logger.error(
                        f"Error gathering blocks for request {meta.req_id}: {e}",
                        exc_info=True)
                    continue

                if gather_result is None:
                    continue

                # Unpack results from the sync step
                (flat_kv_caches_tpu, num_blocks_to_save, dst_chunks,
                 blocks_to_save) = gather_result

                # Create a single-item manifest for the unified transfer function
                info = SaveReqInfo(req_id=meta.req_id,
                                   num_blocks=num_blocks_to_save,
                                   dst_chunks=dst_chunks,
                                   is_final_save=meta.save_spec.is_final_save)

                # Define a safe wrapper for the async part to ensure logging
                def _async_transfer_task(req_id, *args):
                    try:
                        self._transfer_and_register_cpu_chunks(*args)
                    except Exception as e:
                        raise ValueError(
                            f"Error transferring blocks for request {req_id}: {e}"
                        )
                    return req_id

                # 2. ASYNC NON-BLOCKING: Transfer to CPU and Register
                logger.debug(
                    f"Submitting transfer task for request {meta.req_id}")
                chunks_on_cpu = []
                for i in range(num_blocks_to_save):
                    tpu_chunk = flat_kv_caches_tpu[i]
                    if isinstance(tpu_chunk, list):
                        cpu_chunk = [
                            jax.device_put(x, self.expanded_host_sharding)
                            for x in tpu_chunk
                        ]
                    else:
                        cpu_chunk = jax.device_put(tpu_chunk,
                                                   self.expanded_host_sharding)
                    chunks_on_cpu.append(cpu_chunk)

                future = self.save_executor.submit(_async_transfer_task,
                                                   meta.req_id, chunks_on_cpu,
                                                   num_blocks_to_save, [info],
                                                   False)

                self._pending_save_futures.append((future, [info]))
                self.metrics_collector.record_d2h_operation()

        self._processed_save_for_step = True

    def _process_completed_saves(self):
        """
        Checks for and processes completed asynchronous save operations.
        Supports both single and batched mode save operations using the
        list[SaveReqInfo] manifest.
        """
        if not self._pending_save_futures:
            return

        start_time = time.time()
        completed_count = 0
        remaining_futures: list[tuple[Future, list[SaveReqInfo]]] = []
        # TODO: Metrics data transfer operation in process
        for future, manifest in self._pending_save_futures:
            if future.done():
                # Ensure the task finished successfully.
                try:
                    future.result()
                    # Record saves for all requests in the manifest
                    for info in manifest:
                        if info.num_blocks > 0:
                            self.offload_stats.record_save(
                                req=info.req_id,
                                saved_chunk_ids=info.dst_chunks)
                            # TODO: Metrics data transfer complete

                    completed_count += 1
                except Exception as e:
                    raise ValueError(f"A save operation failed: {e}")
            else:
                remaining_futures.append((future, manifest))

        if completed_count > 0:
            duration = time.time() - start_time
            logger.debug(f"collected {completed_count} save operation "
                         f"completions in {duration:.4f} seconds.")

        self._pending_save_futures = remaining_futures

    def start_load_kv(self, fwd_ctx: "ForwardContext", **kwargs) -> None:
        """
        This function is the worker-side entry point for loading data from the
        local CPU backend into the TPU's sharded KV cache.
        Executes a synchronous two-stage load (prefix-hit) pipeline.
        This operation is fully blocking to ensure the KV cache is populated
        before the model's forward pass begins.

        Stage 1: Swap-In (Synchronous)
        - Fetches requested chunks from the LocalCPUBackend (Host RAM).
        - Performs a Host-to-Device (H2D) transfer to move the data into
          a HBM staging buffer.

        Stage 2: Scatter (Synchronous)
        - Uses a JIT-compiled scatter kernel to disperse the contiguous
          data from the staging buffer into the specific non-contiguous
          physical blocks assigned to the request.
        """
        # Reset the save processing flag at the start of a new step.
        self._processed_save_for_step = False
        metadata = self.connector._get_connector_metadata()
        if not isinstance(
                metadata,
                TPUOffloadConnectorMetadata) or not metadata.requests_meta:
            logger.debug("No load operations scheduled for this step.")
            return

        if not self.device_sharding:
            raise RuntimeError(
                "KV cache sharding info not available. Was register_runner called?"
            )

        assert self.runner is not None and self.runner.kv_caches is not None

        # Process each request that needs its KV cache loaded
        load_times = []
        for meta in metadata.requests_meta:
            if not (meta.load_spec and meta.load_spec.can_load):
                continue

            request_load_start_time = time.time()
            logger.debug(
                "TPUOffloadConnectorWorker: Starting KV cache load process.")
            dst_blocks = meta.load_spec.dst_blocks
            src_chunks = meta.load_spec.src_chunks
            num_blocks_to_load = len(dst_blocks)
            num_matched_tokens = meta.load_spec.num_matched_tokens
            num_skip_leading_tokens = meta.load_spec.num_skip_leading_tokens
            num_tokens_to_load_delta = num_matched_tokens - num_skip_leading_tokens
            assert num_skip_leading_tokens % self.block_size == 0, f"{num_skip_leading_tokens} % {self.block_size} != 0"

            if num_tokens_to_load_delta <= 0:
                logger.debug(
                    f"Request {meta.req_id}: No new tokens to load. Skipping.")
                continue

            # Verify if dst_blocks is a contiguous subarray of meta.local_block_ids
            assert num_blocks_to_load > 0, f"Request({meta.req_id}) has no dst blocks to load."
            first_dst_block = dst_blocks[0]
            last_dst_block = dst_blocks[-1]
            try:
                first_block_idx_in_local = meta.local_block_ids.index(
                    first_dst_block)
                last_block_idx_in_local = meta.local_block_ids.index(
                    last_dst_block)
                if not (last_block_idx_in_local - first_block_idx_in_local + 1
                        == len(dst_blocks)):
                    raise ValueError(
                        f"Request({meta.req_id}): dst_blocks {dst_blocks} does not exist in local_block_ids {meta.local_block_ids}"
                    )
            except ValueError:
                raise ValueError(
                    f"Request({meta.req_id}): dst_blocks {dst_blocks} contains blocks not present in local_block_ids {meta.local_block_ids}"
                )

            logger.debug(
                f"Processing KV load for request {meta.req_id}: "
                f"Total matched: {num_matched_tokens}, "
                f"Already computed: {num_skip_leading_tokens}. "
                f"Fetching delta of {num_tokens_to_load_delta} tokens from cache for "
                f"{num_blocks_to_load} blocks.")

            # Fetch and chunks from the backend.
            assembled_kv_on_cpu = []
            for i in range(num_blocks_to_load):
                src_chunk_id = src_chunks[i]
                cached_value = self.cpu_backend.get(src_chunk_id)
                if cached_value is not None:
                    assembled_kv_on_cpu.append(cached_value)
                else:
                    logger.error(
                        f"Chunk[{src_chunk_id}] not found in CPU backend for request {meta.req_id}. Inconsistent state detected."
                    )
                    return

            # swap-in
            # [stacked_kv(1, num_layers, block_size, num_head, 2, head_dim)] * num_blocks_to_load
            raw_chunked_kv_on_tpu = []
            for i in range(num_blocks_to_load):
                raw_chunked_kv_on_tpu.append(
                    jax.device_put(assembled_kv_on_cpu[i],
                                   self.expanded_device_sharding))
            jax.block_until_ready(raw_chunked_kv_on_tpu)

            update_kv_start = time.time()
            if self.use_bucketed_swap_ops:
                self.runner.kv_caches = self._bucketed_update_kv_caches(
                    self.runner.kv_caches,
                    raw_chunked_kv_on_tpu,
                    dst_blocks,
                )
            else:
                self.runner.kv_caches = self._do_update(
                    self.runner.kv_caches,
                    raw_chunked_kv_on_tpu,
                    dst_blocks,
                    self.mesh,
                    self.cached_kv_sharding_spec,
                    self.indices_sharding,
                    self.grouped_layer_indices_tuple,
                )
            jax.block_until_ready(self.runner.kv_caches)
            update_duration = time.time() - update_kv_start
            logger.debug(
                f"Request {meta.req_id}: Loaded {num_tokens_to_load_delta} tokens into "
                f"{num_blocks_to_load} new blocks; "
                f" src_chunks: {src_chunks}, "
                f" dst blocks: {dst_blocks}, "
                f" insert duration {update_duration} s.")

            load_duration = time.time() - request_load_start_time
            load_times.append(load_duration)
            self.metrics_collector.record_h2d_transfer_latency(load_duration)
            total_size_bytes = sum(
                self._chunk_nbytes(chunk) for chunk in assembled_kv_on_cpu)
            self.metrics_collector.record_h2d_bytes(total_size_bytes)
            if load_duration > 0:
                bw_gbps = (total_size_bytes / (1024**3)) / load_duration
                self.metrics_collector.record_h2d_transfer_bw(bw_gbps)
            if num_blocks_to_load > 0:
                self.offload_stats.record_load(req=meta.req_id,
                                               loaded_chunk_ids=src_chunks)
            self.metrics_collector.record_h2d_operation()

        if load_times:
            aggregate_load_time = sum(load_times)
            logger.debug(
                f"TPUOffloadConnectorWorker: Aggregate KV cache load time for {len(load_times)} requests: {aggregate_load_time:.4f} seconds"
            )

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        """
        Get the KV transfer stats for the connector.
        """
        self._process_completed_saves()
        # Clear stats for next iteration
        if not self.offload_stats.is_empty():
            return self.offload_stats.clone_and_reset()
        return None

    def get_finished(self) -> tuple[set[str], set[str]]:
        """
        Returns the sets of request IDs for completed save and load operations.
        """
        # Safeguard call to wait_for_save().
        # In the final step for a request, the vLLM engine may not call
        # `worker.execute_model()` if there's no computation to be done.
        # This skips the usual `wait_for_save()` call, preventing the final
        # save operation (marked with `is_final_save=True`) from being
        # processed. Calling it here ensures that any pending save operations
        # for the current step's metadata are executed, and the finished
        # request IDs are correctly identified and reported back to the engine
        # for resource cleanup. The `wait_for_save` method is idempotent,
        # so this call is a no-op in the normal execution path.
        logger.debug("TPUOffloadConnectorWorker: Entering get_finished")
        self.start_save_kv()
        # collect the completed save requests.
        self._process_completed_saves()

        finished_saves = self.finished_save_reqs
        self.finished_save_reqs = set()
        # TODO: add back self.finished_load_reqs and report it back to
        # vllm scheduler when async load gets implemented.
        finished_loads = set()
        # NOTE(jcgu): both are empty now.
        logger.debug(f"Finished saves: {finished_saves}, "
                     f"Finished loads: {finished_loads}")
        return finished_saves, finished_loads
