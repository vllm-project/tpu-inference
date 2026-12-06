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
"""Keep prefix-cache hits off blocks the current step has not written.

vLLM publishes a block's hash when the block is allocated, before the forward
that fills it runs, so a request admitted later in the same `schedule()` can
hit a block an earlier request fills in that very step. GPU attention writes
the whole batch's KV before any request reads it, which makes that hit safe
there. Ragged paged attention v3 writes each sequence's new KV as it walks the
batch instead: a sequence ordered before the one filling the block reads the
block from HBM unwritten and attends over stale KV (#4038).

Blocks hashed during the current step therefore count as misses, and a
request that would have hit one recomputes that prefix itself. From the next
step on they hit normally: the worker runs the steps' forwards in order, so the
step that fills a block has run before any later step reads it, with or
without async scheduling. The set is cleared at
`KVCacheManager.new_step_starts`, which `Scheduler.schedule` calls once per
step before any lookup or allocation.

Same approach as vllm-project/vllm-torchtpu#1160 and #2943.
"""

import contextlib
import functools
from typing import Any, Iterator

from tpu_inference.logger import init_logger

logger = init_logger(__name__)

_UNWRITTEN = "_tpu_unwritten_block_ids"
_PATCH_FLAG = "_tpu_same_step_prefix_hit_patch"


def _unwritten_block_ids(pool: Any) -> set[int]:
    return pool.__dict__.setdefault(_UNWRITTEN, set())


def _pools(pool: Any) -> Iterator[Any]:
    """`pool` and, for `TPUDualBlockPool`, the pools it routes groups to."""
    yield pool
    for name in ("attention_pool", "mamba_pool"):
        inner = pool.__dict__.get(name)
        if inner is not None:
            yield inner


@contextlib.contextmanager
def unwritten_blocks_visible(block_pool: Any) -> Iterator[None]:
    """Let `block_pool` report this step's blocks as cached.

    For callers that ask whether a block is cached rather than whether it may
    be hit now: the routed-experts connector, and DP routing, whose request
    is scheduled after this step's blocks are written.
    """
    pools = list(_pools(block_pool))
    taken = [pool.__dict__.pop(_UNWRITTEN, None) for pool in pools]
    try:
        yield
    finally:
        for pool, unwritten in zip(pools, taken):
            if unwritten is not None:
                pool.__dict__[_UNWRITTEN] = unwritten


def install_same_step_prefix_hit_guard() -> None:
    """Patch vLLM's `BlockPool` and `KVCacheManager` in this process.

    Must run in the process that owns the scheduler (the engine core).
    Idempotent.
    """
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    if getattr(BlockPool.get_cached_block, _PATCH_FLAG, False):
        return

    # The hybrid coordinator hooks may have already replaced vLLM's
    # KVCacheManager with a subclass. Patch the class that defines
    # new_step_starts, so the base class and its subclasses both get it.
    step_owner = next(cls for cls in KVCacheManager.__mro__
                      if "new_step_starts" in cls.__dict__)
    original_insert_block_hash = BlockPool._insert_block_hash
    original_get_cached_block = BlockPool.get_cached_block
    original_new_step_starts = step_owner.new_step_starts

    # Every path that makes a block hittable (full blocks, partial blocks,
    # re-pointed hashes) goes through here.
    @functools.wraps(original_insert_block_hash)
    def _insert_block_hash(self, block_hash_with_group_id, block, num_tokens):
        original_insert_block_hash(self, block_hash_with_group_id, block,
                                   num_tokens)
        _unwritten_block_ids(self).add(block.block_id)

    @functools.wraps(original_get_cached_block)
    def get_cached_block(self, block_hash, kv_cache_group_ids):
        blocks = original_get_cached_block(self, block_hash,
                                           kv_cache_group_ids)
        unwritten = self.__dict__.get(_UNWRITTEN)
        if blocks and unwritten and any(b.block_id in unwritten
                                        for b in blocks):
            return None
        return blocks

    @functools.wraps(original_new_step_starts)
    def new_step_starts(self, *args, **kwargs):
        for pool in _pools(self.block_pool):
            _unwritten_block_ids(pool).clear()
        return original_new_step_starts(self, *args, **kwargs)

    wrappers = [_insert_block_hash, get_cached_block, new_step_starts]
    BlockPool._insert_block_hash = _insert_block_hash
    BlockPool.get_cached_block = get_cached_block
    step_owner.new_step_starts = new_step_starts

    try:
        from vllm.distributed.aux_output_connector.connector import \
            AuxOutputSchedulerConnector
    except ImportError:
        AuxOutputSchedulerConnector = None
    if AuxOutputSchedulerConnector is not None:
        original_gpu_cached = AuxOutputSchedulerConnector._gpu_cached

        # The routed-experts connector asks whether a block is still in the
        # cache, not whether it may be hit, so it must see this step's blocks.
        # Otherwise their routing could be evicted while their KV stays cached.
        @functools.wraps(original_gpu_cached)
        def _gpu_cached(self, block_hash):
            with unwritten_blocks_visible(self._manager.block_pool):
                return original_gpu_cached(self, block_hash)

        wrappers.append(_gpu_cached)
        AuxOutputSchedulerConnector._gpu_cached = _gpu_cached

    for wrapper in wrappers:
        setattr(wrapper, _PATCH_FLAG, True)
    logger.info("[tpu_inference] No prefix-cache hits on blocks the current "
                "step has not written.")


def maybe_install_same_step_prefix_hit_guard(vllm_config: Any) -> None:
    """Install the guard when prefix caching is on. Called where the
    scheduler's process is known: the executors' `_init_executor`, the DP
    scheduler's rank workers and, for the uniproc executor,
    `update_block_size_for_backend`."""
    if vllm_config.cache_config.enable_prefix_caching:
        install_same_step_prefix_hit_guard()
