# SPDX-License-Identifier: Apache-2.0
"""No prefix-cache hit on a block the current step has not written (#4038)."""

from types import SimpleNamespace

import pytest
import torch
from vllm import SamplingParams
from vllm.distributed.aux_output_connector.connector import \
    AuxOutputSchedulerConnector
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (get_request_block_hasher,
                                         init_none_hash)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (AttentionSpec, KVCacheConfig,
                                        KVCacheGroup)
from vllm.v1.request import Request

from tpu_inference.core.hybrid_coordinator import TPUKVCacheManager
from tpu_inference.core.same_step_prefix_hits import (
    _UNWRITTEN, install_same_step_prefix_hit_guard, unwritten_blocks_visible)

BLOCK_SIZE = 16
# One full block plus a partial one: the most a hit can cover is one block.
PROMPT = list(range(BLOCK_SIZE + 8))

_PATCHED = [
    (BlockPool, "_insert_block_hash"),
    (BlockPool, "get_cached_block"),
    (KVCacheManager, "new_step_starts"),
    (AuxOutputSchedulerConnector, "_gpu_cached"),
]
# Taken at import, before any test (here or in another module) installs the
# guard in this process.
_ORIGINALS = [(owner, name, owner.__dict__[name]) for owner, name in _PATCHED]


def _unpatch_vllm(monkeypatch):
    for owner, name, original in _ORIGINALS:
        monkeypatch.setattr(owner, name, original)


@pytest.fixture(autouse=True)
def guard(monkeypatch):
    """Install the guard and restore vLLM's methods after the test."""
    _unpatch_vllm(monkeypatch)
    install_same_step_prefix_hit_guard()


@pytest.fixture
def manager():
    init_none_hash(sha256)
    spec = AttentionSpec(block_size=BLOCK_SIZE,
                         num_kv_heads=1,
                         head_size=64,
                         dtype=torch.float32)
    config = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers(
                {"layer": FullAttentionManager.layer_config(spec)})
        ],
    )
    return KVCacheManager(config,
                          max_model_len=256,
                          scheduler_block_size=BLOCK_SIZE,
                          hash_block_size=BLOCK_SIZE,
                          enable_caching=True)


def _request(request_id: str) -> Request:
    return Request(request_id,
                   PROMPT,
                   SamplingParams(max_tokens=1),
                   None,
                   block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256))


def _admit(manager: KVCacheManager, request: Request) -> int:
    """Schedule a waiting request the way the scheduler does; return its hit."""
    blocks, num_hit_tokens = manager.get_computed_blocks(request)[:2]
    assert manager.allocate_slots(request, request.num_tokens - num_hit_tokens,
                                  num_hit_tokens, blocks) is not None
    return num_hit_tokens


def test_same_step_misses_and_next_step_hits(manager):
    manager.new_step_starts()
    assert _admit(manager, _request("filler")) == 0
    # Upstream hands this request the block "filler" is still filling.
    assert _admit(manager, _request("same_step")) == 0

    manager.new_step_starts()
    assert _admit(manager, _request("next_step")) == BLOCK_SIZE


def test_unpatched_vllm_hits_unwritten_block(manager, monkeypatch):
    _unpatch_vllm(monkeypatch)
    manager.new_step_starts()
    _admit(manager, _request("filler"))
    assert _admit(manager, _request("same_step")) == BLOCK_SIZE


def test_connector_still_sees_this_steps_blocks(manager):
    """The routed-experts connector asks whether a block is still cached, not
    whether it may be hit, so it must see the block filled this step."""
    manager.new_step_starts()
    filler = _request("filler")
    _admit(manager, filler)
    connector = AuxOutputSchedulerConnector(manager, num_objects=16)

    assert connector._gpu_cached(filler.block_hashes[0]) is not None
    assert _admit(manager, _request("same_step")) == 0


def test_unwritten_blocks_visible_restores_the_guard(manager):
    manager.new_step_starts()
    filler = _request("filler")
    _admit(manager, filler)
    block_hash = filler.block_hashes[0]
    pool = manager.block_pool

    assert pool.get_cached_block(block_hash, [0]) is None
    with unwritten_blocks_visible(pool):
        assert pool.get_cached_block(block_hash, [0]) is not None
    assert pool.get_cached_block(block_hash, [0]) is None


def test_install_after_hybrid_hooks_patches_base_manager(manager, monkeypatch):
    """The hybrid hooks may swap `TPUKVCacheManager` into vLLM's module before
    the guard installs. Both classes must still clear the unwritten set."""
    import vllm.v1.core.kv_cache_manager as mgr_mod
    _unpatch_vllm(monkeypatch)
    monkeypatch.setattr(mgr_mod, "KVCacheManager", TPUKVCacheManager)
    install_same_step_prefix_hit_guard()

    manager.new_step_starts()
    _admit(manager, _request("filler"))
    assert _admit(manager, _request("same_step")) == 0
    manager.new_step_starts()
    assert _admit(manager, _request("next_step")) == BLOCK_SIZE
    assert "new_step_starts" not in TPUKVCacheManager.__dict__


def test_new_step_clears_dual_pool_children():
    """`TPUDualBlockPool` routes groups to its own pools; the reset must reach
    them, not only the outer pool."""
    attention_pool = SimpleNamespace(**{_UNWRITTEN: {1, 2}})
    mamba_pool = SimpleNamespace(**{_UNWRITTEN: {3}})
    manager = SimpleNamespace(
        block_pool=SimpleNamespace(attention_pool=attention_pool,
                                   mamba_pool=mamba_pool),
        coordinator=SimpleNamespace(new_step_starts=lambda: None))

    KVCacheManager.new_step_starts(manager)

    assert getattr(attention_pool, _UNWRITTEN) == set()
    assert getattr(mamba_pool, _UNWRITTEN) == set()


def test_install_is_idempotent():
    patched = [owner.__dict__[name] for owner, name in _PATCHED]
    install_same_step_prefix_hit_guard()
    assert [owner.__dict__[name] for owner, name in _PATCHED] == patched
