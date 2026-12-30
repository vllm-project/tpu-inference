# SPDX-License-Identifier: Apache-2.0

import inspect
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import (BlockHash, KVCacheBlock,
                                         make_block_hash_with_group_id)
from vllm.v1.core.single_type_kv_cache_manager import (FullAttentionManager,
                                                       MambaManager)
from vllm.v1.kv_cache_interface import (AttentionSpec, KVCacheConfig,
                                        KVCacheGroup, MambaSpec)
from vllm.v1.request import Request, RequestStatus

from tpu_inference.core.hybrid_coordinator import (
    MambaBlockPool, MirrorMambaBlockPool, TPUDualBlockPool,
    TPUHybridKVCacheCoordinator, TPUKVCacheManager,
    install_hybrid_coordinator_hooks, set_mamba_num_blocks)
from tpu_inference.core.mamba_prefix_caching import (mamba_manager_params,
                                                     set_mamba_prefix_caching)


def _make_mock_hybrid_kv_cache_config(
    num_attn_blocks: int = 500,
    mamba_num_blocks: int | None = 50,
    block_size: int = 16,
) -> KVCacheConfig:
    attn_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=8,
        head_size=128,
        dtype=torch.bfloat16,
    )
    mamba_spec = MambaSpec(
        shapes=((3, 64), (8, 64, 16)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=block_size,
    )
    groups = [
        KVCacheGroup.from_layers(
            {"attn_0": FullAttentionManager.layer_config(attn_spec)}),
        KVCacheGroup.from_layers({
            "mamba_0":
            MambaManager.layer_config(
                mamba_spec, **mamba_manager_params(MambaManager, True))
        }),
    ]
    cfg = KVCacheConfig(
        num_blocks=num_attn_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )
    if mamba_num_blocks is not None:
        set_mamba_num_blocks(mamba_num_blocks)
    return cfg


def _make_mock_vllm_config(dp_size: int, max_num_seqs: int) -> MagicMock:
    vllm_config = MagicMock()
    vllm_config.sharding_config.total_dp_size = dp_size
    vllm_config.scheduler_config.max_num_seqs = max_num_seqs
    vllm_config.speculative_config = None
    vllm_config.additional_config = {}
    return vllm_config


# vllm-project/vllm#66234 removed the coordinators' `use_eagle` argument.
_EAGLE_KWARGS = ({
    "use_eagle": False
} if "use_eagle" in inspect.signature(
    HybridKVCacheCoordinator.__init__).parameters else {})

_COORD_KWARGS = dict(
    max_model_len=1024,
    max_in_flight_tokens=128,
    **_EAGLE_KWARGS,
    enable_caching=True,
    enable_kv_cache_events=False,
    dcp_world_size=1,
    scheduler_block_size=16,
    hash_block_size=16,
)


class TestTPUDualBlockPool:

    def test_routing_free_and_touch_to_origin_pools(self):
        pool_attn = BlockPool(num_gpu_blocks=100,
                              enable_caching=True,
                              hash_block_size=16)
        pool_mamba = BlockPool(num_gpu_blocks=20,
                               enable_caching=True,
                               hash_block_size=16)

        dual_pool = TPUDualBlockPool(pool_attn,
                                     pool_mamba,
                                     mamba_group_ids={1})

        # Allocate 2 from attn, 1 from mamba
        attn_blks = pool_attn.get_new_blocks(2)
        mamba_blks = pool_mamba.get_new_blocks(1)

        assert pool_attn.get_num_free_blocks() == 100 - 1 - 2  # 1 null block
        assert pool_mamba.get_num_free_blocks() == 20 - 1 - 1

        # Test touch via dual_pool
        dual_pool.touch([attn_blks[0], mamba_blks[0]])
        assert attn_blks[0].ref_cnt == 2
        assert mamba_blks[0].ref_cnt == 2

        # Reset ref_cnt back to 1 for clean free
        attn_blks[0].ref_cnt = 1
        mamba_blks[0].ref_cnt = 1

        # Free combined list via dual_pool
        mixed_blocks = [attn_blks[0], mamba_blks[0], attn_blks[1]]
        dual_pool.free_blocks(mixed_blocks)

        # Both pools should have all blocks returned
        assert pool_attn.get_num_free_blocks() == 100 - 1
        assert pool_mamba.get_num_free_blocks() == 20 - 1

    def test_reset_prefix_cache_clears_both(self):
        pool_attn = BlockPool(num_gpu_blocks=100,
                              enable_caching=True,
                              hash_block_size=16)
        pool_mamba = BlockPool(num_gpu_blocks=20,
                               enable_caching=True,
                               hash_block_size=16)
        dual_pool = TPUDualBlockPool(pool_attn,
                                     pool_mamba,
                                     mamba_group_ids={1})

        assert dual_pool.reset_prefix_cache() is True

    def test_get_cached_block_multi_group(self):
        pool_attn = BlockPool(num_gpu_blocks=100,
                              enable_caching=True,
                              hash_block_size=16)
        pool_mamba = BlockPool(num_gpu_blocks=20,
                               enable_caching=True,
                               hash_block_size=16)
        dual_pool = TPUDualBlockPool(pool_attn,
                                     pool_mamba,
                                     mamba_group_ids={1})

        pool_attn.get_cached_block = MagicMock()
        pool_mamba.get_cached_block = MagicMock()

        blk_attn = MagicMock()
        blk_mamba = MagicMock()

        # Both hit
        pool_attn.get_cached_block.return_value = [blk_attn]
        pool_mamba.get_cached_block.return_value = [blk_mamba]

        res = dual_pool.get_cached_block("hash1", [0, 1])
        assert res == [blk_attn, blk_mamba]
        pool_attn.get_cached_block.assert_called_with("hash1", [0])
        pool_mamba.get_cached_block.assert_called_with("hash1", [1])

        # Miss on mamba
        pool_mamba.get_cached_block.return_value = None
        assert dual_pool.get_cached_block("hash2", [0, 1]) is None

        # Miss on attn
        pool_attn.get_cached_block.return_value = None
        pool_mamba.get_cached_block.return_value = [blk_mamba]
        assert dual_pool.get_cached_block("hash3", [0, 1]) is None

    def test_evict_blocks_targets_attention_pool_only(self):
        pool_attn = BlockPool(num_gpu_blocks=100,
                              enable_caching=True,
                              hash_block_size=16)
        pool_mamba = BlockPool(num_gpu_blocks=20,
                               enable_caching=True,
                               hash_block_size=16)
        dual_pool = TPUDualBlockPool(pool_attn,
                                     pool_mamba,
                                     mamba_group_ids={1})

        pool_attn.evict_blocks = MagicMock()
        pool_mamba.evict_blocks = MagicMock()

        dual_pool.evict_blocks({5, 20, 200})
        pool_attn.evict_blocks.assert_called_once_with({5, 20})
        pool_mamba.evict_blocks.assert_not_called()

    def test_unmaterialized_blocks_routing_and_new_step_starts_delegates(self):
        pool_attn = MagicMock()
        pool_mamba = MagicMock()
        blk_attn = KVCacheBlock(block_id=1)
        blk_mamba = KVCacheBlock(block_id=1)
        pool_attn.blocks = [blk_attn]
        pool_mamba.blocks = [blk_mamba]
        pool_attn._unmaterialized_block_ids = {1}
        pool_attn.is_block_unmaterialized.return_value = False
        pool_mamba.is_block_unmaterialized.return_value = True

        dual_pool = TPUDualBlockPool(pool_attn,
                                     pool_mamba,
                                     mamba_group_ids={1})

        assert dual_pool._unmaterialized_block_ids is pool_attn._unmaterialized_block_ids
        assert dual_pool.is_block_unmaterialized(blk_mamba) is True
        assert dual_pool.is_block_unmaterialized(blk_attn) is False
        pool_mamba.is_block_unmaterialized.assert_called_once_with(blk_mamba)
        pool_attn.is_block_unmaterialized.assert_called_once_with(blk_attn)

        dual_pool.new_step_starts()
        pool_attn.new_step_starts.assert_called_once_with()
        pool_mamba.new_step_starts.assert_called_once_with()

    @pytest.mark.skipif(
        not hasattr(BlockPool, "is_block_unmaterialized"),
        reason="Requires vLLM unmaterialized block tracking",
    )
    def test_unmaterialized_blocks_routing_and_new_step_starts(self):
        pool_attn = BlockPool(num_gpu_blocks=10,
                              enable_caching=True,
                              hash_block_size=16)
        pool_mamba = BlockPool(num_gpu_blocks=10,
                               enable_caching=True,
                               hash_block_size=16)
        dual_pool = TPUDualBlockPool(pool_attn,
                                     pool_mamba,
                                     mamba_group_ids={1})

        blk_attn = pool_attn.get_new_blocks(1)[0]
        blk_mamba = pool_mamba.get_new_blocks(1)[0]
        assert blk_attn.block_id == blk_mamba.block_id

        req = Request(request_id="r-unmat",
                      prompt_token_ids=list(range(16)),
                      sampling_params=MagicMock(),
                      pooling_params=None)
        req.block_hashes = [BlockHash(b"h_unmat")]

        pool_mamba.cache_full_blocks(request=req,
                                     blocks=[blk_mamba],
                                     num_cached_blocks=0,
                                     num_full_blocks=1,
                                     block_size=16,
                                     kv_cache_group_id=1)
        assert dual_pool.is_block_unmaterialized(blk_mamba) is True
        assert dual_pool.is_block_unmaterialized(blk_attn) is False

        pool_attn.cache_full_blocks(request=req,
                                    blocks=[blk_attn],
                                    num_cached_blocks=0,
                                    num_full_blocks=1,
                                    block_size=16,
                                    kv_cache_group_id=0)
        assert dual_pool.is_block_unmaterialized(blk_attn) is True

        dual_pool.new_step_starts()
        assert dual_pool.is_block_unmaterialized(blk_attn) is False
        assert dual_pool.is_block_unmaterialized(blk_mamba) is False


class TestMirrorMambaBlockPool:
    """Mirroring makes G mamba groups cost one block id, not G.

    A pool of N ids otherwise holds N/G checkpoints while the memory behind it
    holds N: every mamba layer has N slots and a checkpoint needs one per
    layer.
    """

    def _pools(self, num_gpu_blocks=12, primary_group_id=1):
        primary = MambaBlockPool(num_gpu_blocks=num_gpu_blocks,
                                 enable_caching=True,
                                 hash_block_size=16,
                                 primary_group_id=primary_group_id)
        return primary, MirrorMambaBlockPool(primary)

    def test_mirror_reuses_the_primary_block_ids(self):
        primary, mirror = self._pools()

        first = primary.get_new_blocks(2)
        second = mirror.get_new_blocks(2)
        third = mirror.get_new_blocks(2)

        assert [b.block_id for b in second] == [b.block_id for b in first]
        assert [b.block_id for b in third] == [b.block_id for b in first]
        # Three groups genuinely reference each block, so the count must show
        # it or the first free would return a block another group still uses.
        assert all(b.ref_cnt == 3 for b in first)
        # Only 2 ids were consumed, not 6.
        assert primary.get_num_free_blocks() == 12 - 1 - 2

    def test_mirror_refuses_to_alias_when_groups_diverge(self):
        primary, mirror = self._pools()
        primary.get_new_blocks(2)

        # A different count means the groups are no longer in lockstep;
        # aliasing here would point a layer at an unrelated request's slot.
        with pytest.raises(AssertionError, match="lockstep"):
            mirror.get_new_blocks(3)

    def test_lookup_of_every_group_resolves_to_one_entry(self):
        primary, _ = self._pools(primary_group_id=1)

        req = Request(request_id="r0",
                      prompt_token_ids=list(range(16)),
                      sampling_params=MagicMock(),
                      pooling_params=None)
        req.block_hashes = [BlockHash(b"h0")]
        blocks = primary.get_new_blocks(1)
        primary.cache_full_blocks(request=req,
                                  blocks=blocks,
                                  num_cached_blocks=0,
                                  num_full_blocks=1,
                                  block_size=16,
                                  kv_cache_group_id=1)

        # One cached entry must satisfy a lookup spanning all three groups,
        # returning that block once per group.
        hit = primary.get_cached_block(BlockHash(b"h0"), [1, 2, 3])
        assert hit is not None
        assert len(hit) == 3
        assert {b.block_id for b in hit} == {blocks[0].block_id}
        assert len(primary.cached_block_hash_to_block) == 1

    def test_mirror_does_not_double_cache(self):
        primary, mirror = self._pools()
        req = Request(request_id="r0",
                      prompt_token_ids=list(range(16)),
                      sampling_params=MagicMock(),
                      pooling_params=None)
        req.block_hashes = [BlockHash(b"h0")]
        blocks = primary.get_new_blocks(1)

        mirror.cache_full_blocks(request=req,
                                 blocks=blocks,
                                 num_cached_blocks=0,
                                 num_full_blocks=1,
                                 block_size=16,
                                 kv_cache_group_id=2)

        assert len(primary.cached_block_hash_to_block) == 0

    def test_mirror_forwards_the_rest_of_the_pool_api(self):
        primary, mirror = self._pools()
        assert mirror.num_gpu_blocks == primary.num_gpu_blocks
        assert mirror.null_block is primary.null_block
        assert mirror.hash_block_size == primary.hash_block_size

        blocks = primary.get_new_blocks(1)
        mirror.get_new_blocks(1)  # second reference
        mirror.free_blocks(blocks)
        assert blocks[0].ref_cnt == 1

    def test_no_canonicalisation_without_a_primary_group(self):
        # A model whose mamba layers already form one group has nothing to
        # mirror, so the pool keeps vLLM's per-group keying: a lookup spanning
        # three group ids then needs three cached entries.
        pool = MambaBlockPool(num_gpu_blocks=12,
                              enable_caching=True,
                              hash_block_size=16)
        req = Request(request_id="r0",
                      prompt_token_ids=list(range(16)),
                      sampling_params=MagicMock(),
                      pooling_params=None)
        req.block_hashes = [BlockHash(b"h0")]
        blocks = pool.get_new_blocks(1)
        pool.cache_full_blocks(request=req,
                               blocks=blocks,
                               num_cached_blocks=0,
                               num_full_blocks=1,
                               block_size=16,
                               kv_cache_group_id=1)

        assert pool.get_cached_block(BlockHash(b"h0"), [1]) is not None
        assert pool.get_cached_block(BlockHash(b"h0"), [1, 2, 3]) is None


class TestTPUHybridKVCacheCoordinator:

    def _make_multi_mamba_group_config(self, num_mamba_groups=3):
        """The Qwen3.5 shape: vLLM splits the mamba layers across groups."""
        attn_spec = AttentionSpec(block_size=16,
                                  num_kv_heads=8,
                                  head_size=128,
                                  dtype=torch.bfloat16)
        mamba_spec = MambaSpec(shapes=((3, 64), (8, 64, 16)),
                               dtypes=(torch.bfloat16, torch.float32),
                               block_size=16)
        groups = [
            KVCacheGroup.from_layers(
                {"attn_0": FullAttentionManager.layer_config(attn_spec)})
        ]
        groups += [
            KVCacheGroup.from_layers({
                f"mamba_{i}":
                MambaManager.layer_config(
                    mamba_spec, **mamba_manager_params(MambaManager, True))
            }) for i in range(num_mamba_groups)
        ]
        set_mamba_num_blocks(50)
        return KVCacheConfig(num_blocks=500,
                             kv_cache_tensors=[],
                             kv_cache_groups=groups)

    def _make_coordinator(self, cfg):
        return TPUHybridKVCacheCoordinator(
            kv_cache_config=cfg,
            max_model_len=1024,
            max_in_flight_tokens=128,
            **_EAGLE_KWARGS,
            enable_caching=True,
            enable_kv_cache_events=False,
            dcp_world_size=1,
            scheduler_block_size=16,
            hash_block_size=16,
        )

    def test_multiple_mamba_groups_are_mirrored_by_default(self):
        coord = self._make_coordinator(self._make_multi_mamba_group_config())

        assert coord.mirror_mamba_groups is True
        assert coord.primary_mamba_group_id == 1  # group 0 is attention
        assert coord.mamba_block_pool.primary_group_id == 1
        # Only the primary group owns the pool; the rest are handed its ids.
        assert coord.single_type_managers[
            1].block_pool is coord.mamba_block_pool
        for i in (2, 3):
            assert isinstance(coord.single_type_managers[i].block_pool,
                              MirrorMambaBlockPool)

    def test_single_mamba_group_is_not_mirrored(self):
        coord = self._make_coordinator(
            self._make_multi_mamba_group_config(num_mamba_groups=1))

        # Nothing to share ids with, so keep vLLM's per-group keying.
        assert coord.mirror_mamba_groups is False
        assert coord.mamba_block_pool.primary_group_id is None
        assert coord.single_type_managers[
            1].block_pool is coord.mamba_block_pool

    def test_mirrored_groups_do_not_multiply_the_capacity_check(self):
        coord = self._make_coordinator(self._make_multi_mamba_group_config())
        req = Request(request_id="r0",
                      prompt_token_ids=list(range(32)),
                      sampling_params=MagicMock(),
                      pooling_params=None)
        req.block_hashes = [BlockHash(f"h{i}".encode()) for i in range(2)]

        # 3 mamba groups asking for the same blocks is one block's worth of
        # demand, not three: counting each would reject requests that fit.
        empty = tuple([] for _ in coord.kv_cache_config.kv_cache_groups)
        assert coord.can_allocate_tokens(
            request=req,
            num_tokens=32,
            new_computed_blocks=empty,
            num_encoder_tokens=0,
            total_computed_tokens=0,
            num_local_computed_tokens=0,
            num_tokens_main_model=32,
        ) is True

    def test_decoupled_pool_initialization(self):
        cfg = _make_mock_hybrid_kv_cache_config(num_attn_blocks=500,
                                                mamba_num_blocks=50)
        coord = TPUHybridKVCacheCoordinator(
            kv_cache_config=cfg,
            max_model_len=1024,
            max_in_flight_tokens=128,
            **_EAGLE_KWARGS,
            enable_caching=True,
            enable_kv_cache_events=False,
            dcp_world_size=1,
            scheduler_block_size=16,
            hash_block_size=16,
        )

        assert coord.attention_block_pool.num_gpu_blocks == 500
        assert coord.mamba_block_pool.num_gpu_blocks == 50

        # Manager 0 (attn) points to attention pool
        assert coord.single_type_managers[
            0].block_pool is coord.attention_block_pool
        # Manager 1 (mamba) points to mamba pool
        assert coord.single_type_managers[
            1].block_pool is coord.mamba_block_pool

    def test_can_allocate_tokens_respects_both_pools(self):
        cfg = _make_mock_hybrid_kv_cache_config(num_attn_blocks=10,
                                                mamba_num_blocks=5)
        coord = TPUHybridKVCacheCoordinator(
            kv_cache_config=cfg,
            max_model_len=1024,
            max_in_flight_tokens=128,
            **_EAGLE_KWARGS,
            enable_caching=True,
            enable_kv_cache_events=False,
            dcp_world_size=1,
            scheduler_block_size=16,
            hash_block_size=16,
        )

        req = MagicMock(spec=Request)
        req.request_id = "req-1"
        req.num_computed_tokens = 0
        req.status = RequestStatus.RUNNING

        # Request 32 tokens (needs 2 attn blocks, 1 mamba block)
        can_fit = coord.can_allocate_tokens(
            request=req,
            num_tokens=32,
            new_computed_blocks=([], []),
            num_encoder_tokens=0,
            total_computed_tokens=0,
            num_local_computed_tokens=0,
            num_tokens_main_model=32,
            watermark_blocks=0,
            reserved_blocks=0,
        )
        assert can_fit is True

        # Now exhaust attention pool
        free_attn = coord.attention_block_pool.get_num_free_blocks()
        allocated_attn = coord.attention_block_pool.get_new_blocks(free_attn)
        can_fit_no_attn = coord.can_allocate_tokens(
            request=req,
            num_tokens=32,
            new_computed_blocks=([], []),
            num_encoder_tokens=0,
            total_computed_tokens=0,
            num_local_computed_tokens=0,
            num_tokens_main_model=32,
            watermark_blocks=0,
            reserved_blocks=0,
        )
        assert can_fit_no_attn is False

        # Free attention pool
        coord.attention_block_pool.free_blocks(allocated_attn)

        # Now exhaust mamba pool
        free_mamba = coord.mamba_block_pool.get_num_free_blocks()
        allocated_mamba = coord.mamba_block_pool.get_new_blocks(free_mamba)
        can_fit_no_mamba = coord.can_allocate_tokens(
            request=req,
            num_tokens=32,
            new_computed_blocks=([], []),
            num_encoder_tokens=0,
            total_computed_tokens=0,
            num_local_computed_tokens=0,
            num_tokens_main_model=32,
            watermark_blocks=0,
            reserved_blocks=0,
        )
        assert can_fit_no_mamba is False
        coord.mamba_block_pool.free_blocks(allocated_mamba)

    def test_find_longest_cache_hit_reconciles_minimum(self):
        cfg = _make_mock_hybrid_kv_cache_config(num_attn_blocks=500,
                                                mamba_num_blocks=50)
        coord = TPUHybridKVCacheCoordinator(
            kv_cache_config=cfg,
            max_model_len=1024,
            max_in_flight_tokens=128,
            **_EAGLE_KWARGS,
            enable_caching=True,
            enable_kv_cache_events=False,
            dcp_world_size=1,
            scheduler_block_size=16,
            hash_block_size=16,
        )

        hashes = [BlockHash(f"hash_{i}".encode("utf-8")) for i in range(10)]

        # Simulate: attn cached 5 blocks (80 tokens), mamba cached 3 blocks (48 tokens)
        # Attn pool caches hashes 0..4 (group_id = 0)
        attn_blocks = coord.attention_block_pool.get_new_blocks(5)
        for i, b in enumerate(attn_blocks):
            coord.attention_block_pool._insert_block_hash(
                make_block_hash_with_group_id(hashes[i], 0),
                b,
                num_tokens=(i + 1) * 16)

        # Mamba pool caches hashes 0..2 (group_id = 1)
        mamba_blocks = coord.mamba_block_pool.get_new_blocks(3)
        for i, b in enumerate(mamba_blocks):
            coord.mamba_block_pool._insert_block_hash(
                make_block_hash_with_group_id(hashes[i], 1),
                b,
                num_tokens=(i + 1) * 16)

        hit_blocks, hit_length, uncached = coord.find_longest_cache_hit(
            block_hashes=hashes,
            max_cache_hit_length=160,
        )

        # Reconciled hit length must be min(80, 48) = 48 tokens (3 blocks)
        assert hit_length == 48
        # Attention blocks must be truncated to 3 blocks
        assert len(hit_blocks[0]) == 3
        # Mamba block list has length 3 (with null blocks inserted before the match)
        assert len(hit_blocks[1]) == 3

        # Test find_longest_cache_hit_per_group inherited from upstream
        per_group_blocks, per_group_lengths = coord.find_longest_cache_hit_per_group(
            block_hashes=hashes,
            max_cache_hit_length=160,
        )
        assert per_group_lengths == (80, 48)
        assert len(per_group_blocks[0]) == 5
        assert len(per_group_blocks[1]) == 3


class TestHybridCoordinatorHooks:

    def test_install_hooks(self):
        import vllm.v1.core.kv_cache_coordinator as coord_mod
        import vllm.v1.core.kv_cache_manager as mgr_mod

        install_hybrid_coordinator_hooks()
        assert mgr_mod.KVCacheManager is TPUKVCacheManager
        assert callable(coord_mod.get_kv_cache_coordinator)

    def test_tpu_get_kv_cache_coordinator_resolves_from_global(self):
        from tpu_inference.core.hybrid_coordinator import (
            TPUHybridKVCacheCoordinator, set_mamba_num_blocks,
            tpu_get_kv_cache_coordinator)

        set_mamba_num_blocks(64)
        cfg = _make_mock_hybrid_kv_cache_config(num_attn_blocks=100,
                                                mamba_num_blocks=None)
        assert getattr(cfg, "mamba_num_blocks", None) is None

        coord_kwargs = dict(
            max_model_len=1024,
            max_in_flight_tokens=128,
            **_EAGLE_KWARGS,
            enable_caching=True,
            enable_kv_cache_events=False,
            dcp_world_size=1,
            scheduler_block_size=16,
            hash_block_size=16,
        )
        coord = tpu_get_kv_cache_coordinator(cfg, **coord_kwargs)
        assert isinstance(coord, TPUHybridKVCacheCoordinator)
        assert coord.mamba_num_blocks == 64

    def test_mamba_blocks_per_request(self):
        """One resident slot per speculative position outside align mode; in
        align mode `mamba_blocks_per_request` returns the variable per-request
        scheduler budget (`>= 2`, up to `custom_mamba_cache_multiplier`), while
        runner-side verify-window scratch slots are sized separately via
        `gdn_spec_scratch_slots_per_rank` / `gdn_spec_scratch_num_blocks`."""
        from tpu_inference.core.hybrid_coordinator import (
            DEFAULT_MAMBA_CACHE_MULTIPLIER, gdn_spec_scratch_num_blocks,
            gdn_spec_scratch_slots_per_rank, mamba_blocks_per_request)

        vllm_config = _make_mock_vllm_config(dp_size=2, max_num_seqs=8)
        set_mamba_prefix_caching(vllm_config.cache_config, True)
        assert mamba_blocks_per_request(
            vllm_config,
            is_align_mode=True) == (2, DEFAULT_MAMBA_CACHE_MULTIPLIER)
        assert mamba_blocks_per_request(vllm_config,
                                        is_align_mode=False) == (1, 1)

        vllm_config.additional_config = {"custom_mamba_cache_multiplier": 3}
        assert mamba_blocks_per_request(vllm_config,
                                        is_align_mode=True) == (2, 3)

        vllm_config.speculative_config = MagicMock(num_speculative_tokens=4)
        assert mamba_blocks_per_request(vllm_config,
                                        is_align_mode=True) == (2, 3)
        assert mamba_blocks_per_request(vllm_config,
                                        is_align_mode=False) == (5, 5)
        # 4 reqs/rank * 5 slots/req = 20 scratch slots per rank (40 total).
        assert gdn_spec_scratch_slots_per_rank(vllm_config,
                                               max_num_reqs=8,
                                               dp_size=2) == 20
        assert gdn_spec_scratch_num_blocks(vllm_config,
                                           max_num_reqs=8,
                                           dp_size=2) == 40
        set_mamba_prefix_caching(vllm_config.cache_config, False)
        assert gdn_spec_scratch_slots_per_rank(vllm_config,
                                               max_num_reqs=8,
                                               dp_size=2) == 0
        assert gdn_spec_scratch_num_blocks(vllm_config,
                                           max_num_reqs=8,
                                           dp_size=2) == 0

    def test_propagate_mamba_num_blocks_publishes_worker_value(self):
        import tpu_inference.core.hybrid_coordinator as hc_mod
        from tpu_inference.core.hybrid_coordinator import \
            propagate_mamba_num_blocks

        hc_mod._GLOBAL_MAMBA_NUM_BLOCKS = None
        cfg = _make_mock_hybrid_kv_cache_config(num_attn_blocks=100,
                                                mamba_num_blocks=None)
        vllm_config = _make_mock_vllm_config(dp_size=2, max_num_seqs=8)
        vllm_config.cache_config.mamba_num_blocks = None
        engine_core = MagicMock()
        engine_core.collective_rpc.return_value = [1160, 1160]

        assert propagate_mamba_num_blocks(engine_core, cfg,
                                          vllm_config) == 1160
        engine_core.collective_rpc.assert_called_once_with(
            "get_mamba_num_blocks")
        assert vllm_config.cache_config.mamba_num_blocks == 1160
        assert cfg.mamba_num_blocks == 1160
        assert hc_mod.get_mamba_num_blocks() == 1160

        # Disagreeing workers cannot be reconciled.
        engine_core.collective_rpc.return_value = [1160, 1024]
        with pytest.raises(ValueError, match="disagree"):
            propagate_mamba_num_blocks(engine_core, cfg, vllm_config)

        # Nothing reported for a model with mamba layers is an error.
        hc_mod._GLOBAL_MAMBA_NUM_BLOCKS = None
        engine_core.collective_rpc.return_value = [None, None]
        with pytest.raises(ValueError, match="No worker reported"):
            propagate_mamba_num_blocks(engine_core, cfg, vllm_config)
        assert hc_mod.get_mamba_num_blocks() is None

    def test_propagate_mamba_num_blocks_rejects_align_split_brain(self):
        from types import SimpleNamespace

        from tpu_inference.core.hybrid_coordinator import \
            propagate_mamba_num_blocks

        cfg = _make_mock_hybrid_kv_cache_config(num_attn_blocks=100,
                                                mamba_num_blocks=None)
        vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=True,
                                         mamba_block_size=None),
            model_config=SimpleNamespace(is_hybrid=False),
        )
        engine_core = MagicMock()
        with pytest.raises(ValueError, match="model_config.is_hybrid"):
            propagate_mamba_num_blocks(engine_core, cfg, vllm_config)
        engine_core.collective_rpc.assert_not_called()

    def test_executor_mixin_publishes_after_workers_allocate(self):
        import tpu_inference.core.hybrid_coordinator as hc_mod
        from tpu_inference.core.hybrid_coordinator import \
            MambaPoolSyncExecutorMixin

        cfg = _make_mock_hybrid_kv_cache_config(num_attn_blocks=100,
                                                mamba_num_blocks=None)
        vllm_config = _make_mock_vllm_config(dp_size=1, max_num_seqs=8)
        vllm_config.cache_config.mamba_num_blocks = None
        calls = []

        class FakeBaseExecutor:

            def __init__(self, vllm_config):
                self.vllm_config = vllm_config

            def initialize_from_config(self, kv_cache_configs):
                calls.append(("workers_allocated", kv_cache_configs))

            def collective_rpc(self, method):
                assert method == "get_mamba_num_blocks"
                assert calls, "RPC must run after the workers allocated"
                return [640, 640]

        class FakeExecutor(MambaPoolSyncExecutorMixin, FakeBaseExecutor):
            pass

        hc_mod._GLOBAL_MAMBA_NUM_BLOCKS = None
        FakeExecutor(vllm_config).initialize_from_config([cfg])
        assert calls == [("workers_allocated", [cfg])]
        assert cfg.mamba_num_blocks == 640
        assert vllm_config.cache_config.mamba_num_blocks == 640
        assert hc_mod.get_mamba_num_blocks() == 640

    def test_executor_mixin_publishes_num_gpu_blocks_override(self):
        from tpu_inference.core.hybrid_coordinator import \
            MambaPoolSyncExecutorMixin

        vllm_config = _make_mock_vllm_config(dp_size=1, max_num_seqs=8)
        vllm_config.cache_config.num_gpu_blocks_override = None

        class FakeBaseExecutor:

            def __init__(self, vllm_config):
                self.vllm_config = vllm_config

            def get_kv_cache_layer_configs(self):
                return ["layer_configs"]

            def collective_rpc(self, method):
                assert method == "get_num_gpu_blocks_override"
                return [3456, 3456]

        class FakeExecutor(MambaPoolSyncExecutorMixin, FakeBaseExecutor):
            pass

        assert FakeExecutor(vllm_config).get_kv_cache_layer_configs() == [
            "layer_configs"
        ]
        assert vllm_config.cache_config.num_gpu_blocks_override == 3456

    def test_tpu_get_kv_cache_coordinator_resolves_from_kv_cache_config(self):
        import tpu_inference.core.hybrid_coordinator as hc_mod
        from tpu_inference.core.hybrid_coordinator import \
            tpu_get_kv_cache_coordinator

        hc_mod._GLOBAL_MAMBA_NUM_BLOCKS = None
        cfg = _make_mock_hybrid_kv_cache_config(num_attn_blocks=100,
                                                mamba_num_blocks=None)
        cfg.mamba_num_blocks = 72
        coord = tpu_get_kv_cache_coordinator(cfg, **_COORD_KWARGS)
        assert coord.mamba_num_blocks == 72

    def test_maybe_install_hooks_gated_on_align_prefix_caching(self):
        from unittest.mock import patch

        import tpu_inference.core.hybrid_coordinator as hc_mod

        vllm_config = _make_mock_vllm_config(dp_size=1, max_num_seqs=8)
        vllm_config.cache_config.enable_prefix_caching = True
        set_mamba_prefix_caching(vllm_config.cache_config, True)
        with patch.object(hc_mod, "install_hybrid_coordinator_hooks") as inst:
            hc_mod.maybe_install_hybrid_coordinator_hooks(vllm_config)
            inst.assert_called_once_with(vllm_config)

        set_mamba_prefix_caching(vllm_config.cache_config, False)
        with patch.object(hc_mod, "install_hybrid_coordinator_hooks") as inst:
            hc_mod.maybe_install_hybrid_coordinator_hooks(vllm_config)
            inst.assert_not_called()

    def test_tpu_get_kv_cache_coordinator_raises_if_missing(self):
        import pytest

        import tpu_inference.core.hybrid_coordinator as hc_mod
        from tpu_inference.core.hybrid_coordinator import \
            tpu_get_kv_cache_coordinator
        hc_mod._GLOBAL_MAMBA_NUM_BLOCKS = None

        cfg = _make_mock_hybrid_kv_cache_config(num_attn_blocks=100,
                                                mamba_num_blocks=None)
        assert getattr(cfg, "mamba_num_blocks", None) is None

        coord_kwargs = dict(
            max_model_len=1024,
            max_in_flight_tokens=128,
            **_EAGLE_KWARGS,
            enable_caching=True,
            enable_kv_cache_events=False,
            dcp_world_size=1,
            scheduler_block_size=16,
            hash_block_size=16,
        )
        with pytest.raises(ValueError,
                           match="mamba_num_blocks must be registered"):
            tpu_get_kv_cache_coordinator(cfg, **coord_kwargs)


class TestTPUKVCacheManager:

    def test_allocate_slots_dual_pool_gating(self):
        set_mamba_num_blocks(5)
        cfg = _make_mock_hybrid_kv_cache_config(num_attn_blocks=10,
                                                mamba_num_blocks=5)
        manager = TPUKVCacheManager(
            kv_cache_config=cfg,
            max_model_len=1024,
            scheduler_block_size=16,
            hash_block_size=16,
            enable_caching=True,
        )
        assert isinstance(manager.coordinator, TPUHybridKVCacheCoordinator)

        req = Request(
            request_id="req-1",
            prompt_token_ids=list(range(32)),
            sampling_params=MagicMock(),
            pooling_params=None,
        )
        req.block_hashes = [BlockHash(f"h_{i}".encode()) for i in range(2)]
        req.status = RequestStatus.RUNNING

        # 1. Successful allocation
        blocks = manager.allocate_slots(request=req, num_new_tokens=32)
        assert blocks is not None
        assert len(blocks.blocks[0]) == 2  # 2 attn blocks
        assert len(blocks.blocks[1]) == 2  # 2 mamba blocks (1 null + 1 state)

        # 2. Attention pool exhaustion -> returns None for new request
        coord = manager.coordinator
        free_attn = coord.attention_block_pool.get_num_free_blocks()
        allocated_attn = coord.attention_block_pool.get_new_blocks(free_attn)
        req2 = Request(
            request_id="req-2",
            prompt_token_ids=list(range(16)),
            sampling_params=MagicMock(),
            pooling_params=None,
        )
        req2.block_hashes = [BlockHash(b"h_req2")]
        req2.status = RequestStatus.WAITING
        blocks_no_attn = manager.allocate_slots(request=req2,
                                                num_new_tokens=16)
        assert blocks_no_attn is None
        coord.attention_block_pool.free_blocks(allocated_attn)

        # 3. Mamba pool exhaustion -> returns None (prevents ValueError crash in get_new_blocks)
        free_mamba = coord.mamba_block_pool.get_num_free_blocks()
        allocated_mamba = coord.mamba_block_pool.get_new_blocks(free_mamba)
        req3 = Request(
            request_id="req-3",
            prompt_token_ids=list(range(16)),
            sampling_params=MagicMock(),
            pooling_params=None,
        )
        req3.block_hashes = [BlockHash(b"h_req3")]
        req3.status = RequestStatus.WAITING
        blocks_no_mamba = manager.allocate_slots(request=req3,
                                                 num_new_tokens=16)
        assert blocks_no_mamba is None
        coord.mamba_block_pool.free_blocks(allocated_mamba)

    def test_allocate_slots_with_computed_blocks_and_retention_interval(self):
        install_hybrid_coordinator_hooks()
        set_mamba_num_blocks(50)
        cfg = _make_mock_hybrid_kv_cache_config(num_attn_blocks=500,
                                                mamba_num_blocks=50)
        cfg.prefix_cache_retention_interval = 0
        manager = TPUKVCacheManager(
            kv_cache_config=cfg,
            max_model_len=1024,
            scheduler_block_size=16,
            hash_block_size=16,
            enable_caching=True,
        )
        mamba_mgr = manager.coordinator.single_type_managers[1]
        assert mamba_mgr.retention_interval == 0
        assert mamba_mgr.keep_decode_resume_state is True

        from vllm.sampling_params import SamplingParams

        # Populate prefix cache via two 16-token chunks so Mamba exports a
        # boundary state at replay_boundary=16, then free req1.
        req1 = Request(
            request_id="req-hit-1",
            prompt_token_ids=list(range(32)),
            sampling_params=SamplingParams(max_tokens=4),
            pooling_params=None,
        )
        req1.block_hashes = [BlockHash(f"hh_{i}".encode()) for i in range(2)]
        req1.status = RequestStatus.RUNNING
        manager.coordinator.new_step_starts()
        assert manager.allocate_slots(request=req1,
                                      num_new_tokens=16) is not None
        req1.num_computed_tokens = 16
        manager.coordinator.new_step_starts()
        assert manager.allocate_slots(request=req1,
                                      num_new_tokens=16) is not None
        req1.num_computed_tokens = 32
        manager.free(req1)

        # Advance step so unmaterialized blocks from the prior step are cleared,
        # then verify follow-up request hits the cached prefix block and
        # allocates the tail.
        manager.coordinator.new_step_starts()
        req2 = Request(
            request_id="req-hit-2",
            prompt_token_ids=list(range(32)),
            sampling_params=SamplingParams(max_tokens=4),
            pooling_params=None,
        )
        req2.block_hashes = [BlockHash(f"hh_{i}".encode()) for i in range(2)]
        req2.status = RequestStatus.WAITING
        computed_blocks, num_computed, _ = manager.get_computed_blocks(req2)
        assert num_computed == 16
        allocated_2 = manager.allocate_slots(
            request=req2,
            num_new_tokens=16,
            num_new_computed_tokens=num_computed,
            new_computed_blocks=computed_blocks,
        )
        assert allocated_2 is not None
        assert len(allocated_2.blocks[0]) == 1

    def test_admission_cap_uses_manager_reservation_when_present(self):
        set_mamba_num_blocks(10)
        cfg = _make_mock_hybrid_kv_cache_config(num_attn_blocks=20,
                                                mamba_num_blocks=10)
        coord = TPUHybridKVCacheCoordinator(kv_cache_config=cfg,
                                            **_COORD_KWARGS)
        attn_mgr = coord.single_type_managers[0]
        attn_mgr.get_num_blocks_to_reserve = MagicMock(return_value=3)
        attn_mgr.get_num_blocks_to_allocate = MagicMock(return_value=99)

        req = Request(
            request_id="req-res",
            prompt_token_ids=list(range(128)),
            sampling_params=MagicMock(),
            pooling_params=None,
        )
        req.status = RequestStatus.WAITING
        assert coord.get_num_blocks_to_allocate(
            request_id=req.request_id,
            num_tokens=128,
            new_computed_blocks=([], []),
            num_encoder_tokens=0,
            total_computed_tokens=0,
            num_local_computed_tokens=0,
            num_tokens_main_model=128,
            apply_admission_cap=True,
        ) == 3
        attn_mgr.get_num_blocks_to_allocate.assert_not_called()
        assert coord.can_allocate_tokens(
            request=req,
            num_tokens=128,
            new_computed_blocks=([], []),
            num_encoder_tokens=0,
            total_computed_tokens=0,
            num_local_computed_tokens=0,
            num_tokens_main_model=128,
            apply_admission_cap=True,
        ) is True
        attn_mgr.get_num_blocks_to_allocate.assert_not_called()

    def test_spec_decode_caches_mamba_block_completed_by_accepted_drafts(self):
        """A mamba block filled by accepted speculative drafts and published via
        `Scheduler.update_from_output` (`manager.cache_blocks`) stays cached in
        the decoupled mamba pool across the next step's `remove_skipped_blocks`
        and is immediately reusable in that step."""
        from vllm.sampling_params import SamplingParams

        install_hybrid_coordinator_hooks()
        set_mamba_num_blocks(20)
        cfg = _make_mock_hybrid_kv_cache_config(num_attn_blocks=50,
                                                mamba_num_blocks=20,
                                                block_size=16)
        manager = TPUKVCacheManager(
            kv_cache_config=cfg,
            max_model_len=1024,
            scheduler_block_size=16,
            hash_block_size=16,
            enable_caching=True,
        )
        assert isinstance(manager.coordinator, TPUHybridKVCacheCoordinator)

        def block_hasher(r: Request) -> list[BlockHash]:
            n_full = len(r.all_token_ids) // 16
            return [
                BlockHash(
                    bytes(str(tuple(r.all_token_ids[i * 16:(i + 1) * 16])),
                          "utf-8")) for i in range(len(r.block_hashes), n_full)
            ]

        def make_req(req_id: str) -> Request:
            r = Request(
                request_id=req_id,
                prompt_token_ids=list(range(14)),
                sampling_params=SamplingParams(max_tokens=16),
                pooling_params=None,
                block_hasher=block_hasher,
            )
            r.status = RequestStatus.RUNNING
            return r

        req = make_req("req-spec-1")
        assert manager.allocate_slots(request=req,
                                      num_new_tokens=14) is not None
        req.num_computed_tokens = 14
        req.append_output_token_ids([100])  # num_tokens = 15
        manager.cache_blocks(req, req.num_computed_tokens)

        # Verify window: 1 target token + 3 n-gram drafts (`num_new_tokens=4`).
        manager.new_step_starts()
        assert manager.allocate_slots(request=req,
                                      num_new_tokens=4) is not None
        coord = manager.coordinator
        assert len(coord.mamba_block_pool.cached_block_hash_to_block) == 0

        # Drafts accepted; `Scheduler.update_from_output` publishes finalized
        # blocks before the next step starts.
        req.append_output_token_ids([101, 102, 103, 104])
        req.num_computed_tokens = 18
        assert len(req.block_hashes) == 1
        manager.cache_blocks(req, req.num_computed_tokens)
        assert len(coord.mamba_block_pool.cached_block_hash_to_block) == 1

        # Next step: `remove_skipped_blocks` retires block 0 on `req`, while
        # a waiting probe hits the cached block in the same step.
        manager.new_step_starts()
        assert manager.allocate_slots(request=req,
                                      num_new_tokens=4) is not None
        assert len(coord.mamba_block_pool.cached_block_hash_to_block) == 1

        probe = Request(
            request_id="req-probe",
            prompt_token_ids=list(range(14)) + [100, 101, 999, 999],
            sampling_params=SamplingParams(max_tokens=4),
            pooling_params=None,
            block_hasher=block_hasher,
        )
        assert probe.block_hashes[:1] == req.block_hashes[:1]
        computed_blocks, num_hit_tokens, *_ = manager.get_computed_blocks(
            probe)
        assert num_hit_tokens == 16
        assert manager.allocate_slots(
            request=probe,
            num_new_tokens=2,
            num_new_computed_tokens=num_hit_tokens,
            new_computed_blocks=computed_blocks) is not None
        manager.free(probe)
        manager.free(req)

    @pytest.mark.skipif(
        not hasattr(BlockPool, "is_block_unmaterialized"),
        reason="Requires vLLM unmaterialized block tracking",
    )
    def test_allocate_slots_defers_unmaterialized_mamba_hit(self):
        from vllm.sampling_params import SamplingParams

        install_hybrid_coordinator_hooks()
        set_mamba_num_blocks(20)
        cfg = _make_mock_hybrid_kv_cache_config(num_attn_blocks=50,
                                                mamba_num_blocks=20,
                                                block_size=16)
        manager = TPUKVCacheManager(
            kv_cache_config=cfg,
            max_model_len=1024,
            scheduler_block_size=16,
            hash_block_size=16,
            enable_caching=True,
        )

        req1 = Request(
            request_id="req-same-step-1",
            prompt_token_ids=list(range(32)),
            sampling_params=SamplingParams(max_tokens=4),
            pooling_params=None,
        )
        req1.block_hashes = [BlockHash(f"ss_{i}".encode()) for i in range(2)]
        req1.status = RequestStatus.RUNNING
        manager.new_step_starts()
        assert manager.allocate_slots(request=req1,
                                      num_new_tokens=16) is not None

        req2 = Request(
            request_id="req-same-step-2",
            prompt_token_ids=list(range(32)),
            sampling_params=SamplingParams(max_tokens=4),
            pooling_params=None,
        )
        req2.block_hashes = [BlockHash(f"ss_{i}".encode()) for i in range(2)]
        req2.status = RequestStatus.WAITING
        computed_blocks, num_computed, *_ = manager.get_computed_blocks(req2)
        assert num_computed == 16
        assert manager.allocate_slots(
            request=req2,
            num_new_tokens=16,
            num_new_computed_tokens=num_computed,
            new_computed_blocks=computed_blocks,
        ) is None

        manager.new_step_starts()
        assert manager.allocate_slots(
            request=req2,
            num_new_tokens=16,
            num_new_computed_tokens=num_computed,
            new_computed_blocks=computed_blocks,
        ) is not None
        manager.free(req2)
        manager.free(req1)
