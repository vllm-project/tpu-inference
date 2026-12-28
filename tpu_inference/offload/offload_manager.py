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

from collections import OrderedDict
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

from vllm.v1.core.kv_cache_utils import BlockHash

from tpu_inference.logger import init_logger
from tpu_inference.offload.metrics import TPUKVCacheMetrics
from tpu_inference.offload.utils import CpuChunkId, ReqId

logger = init_logger(__name__)

ChunkHash = BlockHash


@dataclass
class CPUChunk:
    """
    Represents a physical storage unit in the CPU KV cache.

    It tracks the lifecycle of a single block's data on the host, including
    its reference count which determines if the chunk is being loaded into TPU,
    is actively saved, or is ready for eviction.

    ref_cnt states:
    -1: Initial state, no data saved yet.
    0: Data is saved and persistent; ready to be loaded or evicted (LRU).
    >=1: Data is currently being loaded into TPU HBM or is pinned for active use.
    """
    chunk_id: CpuChunkId
    ref_cnt: int = -1
    _chunk_hash: ChunkHash | None = None

    @property
    def is_ready_to_load(self):
        return self.ref_cnt >= 0

    @property
    def is_ready_to_evict(self):
        return self.ref_cnt == 0

    @property
    def is_in_use(self):
        return self.ref_cnt >= 1

    @property
    def chunk_hash(self):
        return self._chunk_hash

    def touch(self):
        self.ref_cnt += 1

    def untouch(self):
        self.ref_cnt -= 1

    def reset(self):
        self._chunk_hash = None
        self.ref_cnt = -1


class CPUChunkPool:
    """
    A fixed-size pool of CPUChunk objects used to manage physical CPU memory slots.

    It handles the low-level allocation and reclamation of CpuChunkIds, ensuring
    that the system never exceeds the pre-defined maximum number of CPU blocks.
    """

    def __init__(self, num_chunks: int):
        self.num_chunks: int = num_chunks
        self._num_allocated_chunks: int = 0
        self.free_chunk_list: list[CPUChunk] = [
            CPUChunk(idx) for idx in range(num_chunks - 1, -1, -1)
        ]
        # {allocated_chunk_id: chunk_hash}
        self.allocated_id_to_hash_map: dict[CpuChunkId, ChunkHash] = {}

    @property
    def num_free_chunks(self):
        return self.num_chunks - self._num_allocated_chunks

    @property
    def num_allocated_chunks(self):
        return self._num_allocated_chunks

    def allocate_chunks(self, chunk_hashes: list[ChunkHash]) -> list[CPUChunk]:
        num_required_chunks = len(chunk_hashes)
        if num_required_chunks > self.num_free_chunks:
            raise ValueError(
                f"Cannot get {num_required_chunks} free chunks from the pool")

        ret: list[CPUChunk] = [
            self.free_chunk_list.pop() for _ in range(num_required_chunks)
        ]
        self._num_allocated_chunks += num_required_chunks
        for chunk, chunk_hash in zip(ret, chunk_hashes):
            chunk._chunk_hash = chunk_hash
            assert chunk.chunk_id not in self.allocated_id_to_hash_map
            self.allocated_id_to_hash_map[chunk.chunk_id] = chunk_hash

        return ret

    def release_chunk(self, chunk: CPUChunk) -> bool:
        if not chunk.is_ready_to_evict:
            logger.warning(f"  Chunk[{chunk.chunk_id}] is still in use.")
            return False
        assert chunk.chunk_id in self.allocated_id_to_hash_map
        self.allocated_id_to_hash_map.pop(chunk.chunk_id)
        chunk.reset()
        self.free_chunk_list.append(chunk)
        self._num_allocated_chunks -= 1
        return True


class LRUCacheManager:
    """
    Manages the logical mapping and eviction policy of the CPU KV cache.

    It tracks which KV content (identified by BlockHash) is resident in CPU
    memory by mapping hashes to physical `CPUChunk` objects. It implements
    the Least Recently Used (LRU) eviction policy and manages the lifecycle
    transitions of chunks (e.g., from 'saving' to 'ready_to_load').
    """

    def __init__(self, num_cpu_chunks: int):
        self.num_chunks = num_cpu_chunks
        self.chunk_pool = CPUChunkPool(self.num_chunks)

        self.cpu_cache: OrderedDict[ChunkHash, CPUChunk] = OrderedDict()

        # The cache is an OrderedDict for LRU behavior.

        # Chunks dropped by `reset()` while a save or load still writes or
        # reads them. They stay allocated, so no new save reuses them during
        # the transfer, and return to the pool when it completes.
        self._dropped_in_flight: dict[CpuChunkId, CPUChunk] = {}

    def lookup(self, chunk_hashes: list[ChunkHash]) -> int:
        """_summary_
        return the number of cache hit starting from the first chunk
        """
        hit_count = 0
        for chunk_hash in chunk_hashes:
            chunk = self.cpu_cache.get(chunk_hash)
            if chunk is None or not chunk.is_ready_to_load:
                break
            hit_count += 1
        return hit_count

    def touch(self, chunk_hashes: list[ChunkHash]) -> int:
        """ access chunks for both save / load; and move them to the end."""
        for chunk_hash in reversed(chunk_hashes):
            if self.cpu_cache.get(chunk_hash):
                self.cpu_cache.move_to_end(chunk_hash)

    def allocate_for_save(
        self, chunk_hashes: list[ChunkHash]
    ) -> Tuple[list[CPUChunk], list[int]] | None:
        # filter out chunks that are already stored
        num_chunks = len(chunk_hashes)
        new_chunk_idxs = [
            i for i in range(num_chunks)
            if chunk_hashes[i] not in self.cpu_cache
        ]

        num_new_chunks = len(new_chunk_idxs)
        if num_new_chunks == 0:
            logger.debug("No new chunks to allocate")
            return None
        num_chunks_to_evict = max(
            0, num_new_chunks - self.chunk_pool.num_free_chunks)

        # build list of chunks to evict / reuse
        to_evict = []
        if num_chunks_to_evict > 0:
            for chunk_hash, chunk in self.cpu_cache.items():
                if chunk.is_ready_to_evict:
                    to_evict.append(chunk_hash)
                    num_chunks_to_evict -= 1
                    if num_chunks_to_evict == 0:
                        break
            else:
                # we could not evict enough chunks
                return None

        # evict chunks
        for evicting_chunk_hash in to_evict:
            evicting_chunk = self.cpu_cache.pop(evicting_chunk_hash)
            # always true, since all evicting chunks are ready to evict
            self.chunk_pool.release_chunk(evicting_chunk)

        new_chunk_hashes = [chunk_hashes[i] for i in new_chunk_idxs]
        # allocate
        try:
            new_chunks = self.chunk_pool.allocate_chunks(new_chunk_hashes)
            assert len(new_chunks) == len(new_chunk_hashes)
        except Exception as e:
            logger.warning(f" Failed to allocate {len(new_chunk_hashes)}: {e}")
            # NOTE(jcgu): should we return None or something else?
            return None
        for chunk_hash, chunk in zip(new_chunk_hashes, new_chunks):
            self.cpu_cache[chunk_hash] = chunk
        # newly-allocated chunks, chunk-idx in the given chunk_hashes list
        return new_chunks, new_chunk_idxs

    def prepare_load(self, chunk_hashes: list[ChunkHash]) -> list[CPUChunk]:
        chunks = []
        for chunk_hash in chunk_hashes:
            chunk = self.cpu_cache[chunk_hash]
            assert chunk.is_ready_to_load
            chunk.touch()
            chunks.append(chunk)
        return chunks

    def complete_save(self, chunk_hashes: list[ChunkHash]) -> None:
        """ After store completion, mark the chunk to be ready to load."""
        for chunk_hash in chunk_hashes:
            chunk = self.cpu_cache[chunk_hash]
            assert not chunk.is_ready_to_load
            # mark ready to load
            chunk.touch()
            assert chunk.is_ready_to_load

    def complete_load(self, chunk_hashes: list[ChunkHash]) -> None:
        for chunk_hash in chunk_hashes:
            chunk = self.cpu_cache[chunk_hash]
            assert chunk.is_in_use
            chunk.untouch()

    def reset(self) -> None:
        """Drop every stored chunk, e.g. when the KV it holds is stale after
        a weight update. Chunks with a transfer in flight are released when
        it completes (see `mark_completion`)."""
        for chunk in self.cpu_cache.values():
            if chunk.is_ready_to_evict:
                self.chunk_pool.release_chunk(chunk)
            else:
                self._dropped_in_flight[chunk.chunk_id] = chunk
        self.cpu_cache.clear()

    def _complete_dropped(self, chunk_ids: list[CpuChunkId],
                          operation: Literal['save', 'load']) -> None:
        for chunk_id in chunk_ids:
            chunk = self._dropped_in_flight[chunk_id]
            if operation == 'save':
                chunk.touch()
            elif operation == 'load':
                chunk.untouch()
            else:
                raise ValueError(f"Unknown operation: {operation}")
            if chunk.is_ready_to_evict:
                del self._dropped_in_flight[chunk_id]
                self.chunk_pool.release_chunk(chunk)

    def mark_completion(self, chunk_ids, operation: Literal['save',
                                                            'load']) -> None:
        dropped = [c for c in chunk_ids if c in self._dropped_in_flight]
        if dropped:
            self._complete_dropped(dropped, operation)
            dropped_ids = set(dropped)
            chunk_ids = [c for c in chunk_ids if c not in dropped_ids]
        try:
            chunk_hashes = [
                self.chunk_pool.allocated_id_to_hash_map[chunk_id]
                for chunk_id in chunk_ids
            ]
        except Exception as e:
            raise ValueError(f' failed to retrieve chunk hashes: {e}')

        chunk_hashes = []
        unknown_chunk_ids = []
        for chunk_id in chunk_ids:
            if chunk_id in self.chunk_pool.allocated_id_to_hash_map:
                chunk_hashes.append(
                    self.chunk_pool.allocated_id_to_hash_map[chunk_id])
            else:
                unknown_chunk_ids.append(chunk_id)
        if unknown_chunk_ids:
            logger.warning(
                f"  Chunks[{unknown_chunk_ids}] are not found as allocated chunks in the pool."
            )

        if operation == 'save':
            self.complete_save(chunk_hashes)
        elif operation == 'load':
            self.complete_load(chunk_hashes)
        else:
            raise ValueError(f"Unknown operation: {operation}")


class StagingBufferManager():
    """
    Manages the accounting of a fixed-size staging buffer pool.

    The staging buffer serves as a intermediate memory pool for data transfers
    between different memory domains (e.g., TPU HBM and Host CPU RAM). This manager
    enforces concurrency limits by tracking "slots" reserved for
    different operation types (Load and Save), ensuring that total in-flight
    data never exceeds the physical capacity of the pre-allocated staging area.

    Key Functionalities:
    - Resource Accounting: Tracks usage per request ID and operation type.
    - Capacity Enforcement: Prevents over-subscription of the staging memory.
    - Transactional Allocation: Supports reserving and releasing blocks for
      long-running asynchronous operations.
    - Multi-usage Support: Distinguishes between data moving to the device (Load)
      and data moving from the device (Save).

    NOTE(jcgu): the operations (e.g., allocate, free, get) to staging buffer / blocks
    are NOT thread-safe. It is intended to be used by a single connector scheduler instance.
    """

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        # {req_id: list(num_occupied_staging_blocks)}
        self._blocks_for_save: dict[ReqId, int] = {}
        self._blocks_for_load: dict[ReqId, int] = {}

        self._num_free_blocks: int = self.num_blocks
        # keep track of the total occupied staging blocks for save and load respectively
        self._num_blocks_for_save: int = 0
        self._num_blocks_for_load: int = 0

        self._num_total_allocate_blocks_for_save: int = 0
        self._num_total_allocate_blocks_for_load: int = 0
        self._num_total_free_blocks_for_save: int = 0
        self._num_total_free_blocks_for_load: int = 0

        self.metrics_collector = TPUKVCacheMetrics.get_or_create()

    def get_num_blocks_for_save(self) -> int:
        return self._num_blocks_for_save

    def get_num_blocks_for_load(self) -> int:
        return self._num_blocks_for_load

    def get_num_total_allocate_blocks_for_save(self) -> int:
        return self._num_total_allocate_blocks_for_save

    def get_num_total_allocate_blocks_for_load(self) -> int:
        return self._num_total_allocate_blocks_for_load

    def get_num_total_free_blocks_for_save(self) -> int:
        return self._num_total_free_blocks_for_save

    def get_num_total_free_blocks_for_load(self) -> int:
        return self._num_total_free_blocks_for_load

    def get_num_free_staging_blocks(self) -> int:
        return self._num_free_blocks

    def get_num_used_staging_blocks(self) -> int:
        return self._num_blocks_for_load + self._num_blocks_for_save

    def get_num_used_save_staging_blocks(self, req_id: ReqId) -> int:
        return self._blocks_for_save.get(req_id, 0)

    def get_num_used_load_staging_blocks(self, req_id: ReqId) -> int:
        return self._blocks_for_load.get(req_id, 0)

    def allocate(self, req_id: ReqId, num_blocks: int,
                 usage: Literal["load", "save"]) -> int:
        if num_blocks < 0:
            logger.warning(
                f"  get {num_blocks} staging blocks to allocate for Req:{req_id}."
            )
            return num_blocks
        if num_blocks > self._num_free_blocks:
            # do not have enough capacity, return 0
            return 0

        if usage == "load":
            if req_id in self._blocks_for_load:
                # NOTE(jcgu): before completing the previous load, new load
                # should not be triggered for the same request (is this correct?)
                raise ValueError(
                    f" Req({req_id}) already has {self._blocks_for_load[req_id]}, and should not have new loads."
                )
            else:
                self._blocks_for_load[req_id] = num_blocks
            self._num_blocks_for_load += num_blocks
            self._num_total_allocate_blocks_for_load += num_blocks
        elif usage == "save":
            if req_id in self._blocks_for_save:
                self._blocks_for_save[req_id] += num_blocks
            else:
                self._blocks_for_save[req_id] = num_blocks
            self._num_blocks_for_save += num_blocks
            self._num_total_allocate_blocks_for_save += num_blocks
        else:
            raise ValueError(
                f" Staging buffer manager should not get usage: {usage}")
        self._num_free_blocks -= num_blocks

        logger.debug(
            f"  allocate {num_blocks} staging blocks to Req:{req_id} for {usage}."
        )
        self.metrics_collector.record_staging_buffer_usage(
            self.get_num_used_staging_blocks())
        self.metrics_collector.record_staging_buffer_free(
            self.get_num_free_staging_blocks())
        return num_blocks

    def free(self,
             req_id: ReqId,
             usage: Literal["load", "save"],
             num_finished_blocks: Optional[int] = None) -> int:
        """
        when num_finished_blocks is not given, we will assume the request is finished and should be removed.
        """
        num_freed_blocks = 0
        # NOTE(jcgu): assuming FIFO execution order for a single request's save and
        # load operations respectively
        if usage == "load":
            if req_id not in self._blocks_for_load:
                logger.warning(
                    f" there is no record of staging buffer (usage: {usage}) for Req:{req_id}"
                )
                return 0
            if num_finished_blocks is None:
                num_freed_blocks = self._blocks_for_load[req_id]
            else:
                num_freed_blocks = num_finished_blocks
            if self._blocks_for_load[req_id] < num_freed_blocks:
                logger.warning(
                    f" Req({req_id}) has {num_finished_blocks} load staging buffer to free, but only has {self._blocks_for_load[req_id]} on record."
                )

            self._blocks_for_load[req_id] -= num_freed_blocks
            if self._blocks_for_load[req_id] <= 0:
                del self._blocks_for_load[req_id]
            self._num_blocks_for_load -= num_freed_blocks
            self._num_total_free_blocks_for_load += num_freed_blocks
        elif usage == "save":
            if req_id not in self._blocks_for_save:
                logger.warning(
                    f" there is no record of staging buffer (usage: {usage}) for Req:{req_id}"
                )
                return 0
            if num_finished_blocks is None:
                num_freed_blocks = self._blocks_for_save[req_id]
            else:
                num_freed_blocks = num_finished_blocks
            if self._blocks_for_save[req_id] < num_freed_blocks:
                logger.warning(
                    f" Req({req_id}) has {num_finished_blocks} save staging buffer to free, but only has {self._blocks_for_save[req_id]} on record."
                )

            self._blocks_for_save[req_id] -= num_freed_blocks
            if self._blocks_for_save[req_id] <= 0:
                del self._blocks_for_save[req_id]
            self._num_blocks_for_save -= num_freed_blocks
            self._num_total_free_blocks_for_save += num_freed_blocks
        else:
            raise ValueError(
                f" Staging buffer manager should not get usage: {usage}")
        self._num_free_blocks += num_freed_blocks

        logger.debug(
            f"  free {num_freed_blocks} staging blocks (usage: {usage}) from Req:{req_id}"
        )
        self.metrics_collector.record_staging_buffer_usage(
            self.get_num_used_staging_blocks())
        self.metrics_collector.record_staging_buffer_free(
            self.get_num_free_staging_blocks())
        return num_freed_blocks

    def get_usage(self, with_details: bool = False):
        usage_str = (f"Staging Buffer: total={self.num_blocks}, "
                     f"free={self._num_free_blocks}, "
                     f"used_for_load={self._num_blocks_for_load}, "
                     f"used_for_save={self._num_blocks_for_save};")
        if with_details:
            blocks_for_save_str = " save_details:{"
            for req, bn in self._blocks_for_save.items():
                blocks_for_save_str += f"{req}:{bn},"
            blocks_for_save_str += "} "

            blocks_for_load_str = " load_details:{"
            for req, bn in self._blocks_for_load.items():
                blocks_for_load_str += f"{req}:{bn},"
            blocks_for_load_str += "}."
            usage_str += blocks_for_save_str + blocks_for_load_str

        return usage_str
