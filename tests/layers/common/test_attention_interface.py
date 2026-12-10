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

from unittest.mock import MagicMock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from tpu_inference.layers.common.attention_interface import (
    attention, mla_attention, segment_ids_from_cu_seqlens,
    sharded_ragged_paged_attention)
from tpu_inference.layers.common.attention_metadata import (
    AttentionMetadata, SharedAttentionMetadata)
from tpu_inference.layers.common.sharding import ShardingAxisName
from tpu_inference.runner.kv_cache import get_kv_cache_shape_with_mesh

# ---- Test Configuration & Constants ----

# Total number of tokens across all sequences in the batch
TOTAL_TOKENS = 10
# Number of sequences in the batch
NUM_SEQS = 2
# Padded maximum number of sequences
MAX_NUM_SEQS = 4
# Number of attention heads (Query)
NUM_HEADS = 8
# Number of attention heads (Key/Value) - for Grouped-Query Attention
NUM_KV_HEADS = 4
# Total number of blocks in the KV cache
NUM_BLOCKS = 32
# Number of tokens per block
BLOCK_SIZE = 16
# Maximum number of blocks a single sequence can occupy
MAX_BLOCKS_PER_SEQ = 8


@pytest.fixture
def mesh():
    """Provides a mock 1D JAX mesh for testing."""
    # Create a mesh with available devices, useful for running on CPU/GPU/TPU
    # For this test, it will likely be a single CPU device.
    devices = np.array(jax.local_devices()[:1])
    if not devices.any():
        # Add a mock device if no devices are present (e.g., in a CI environment)
        devices = np.array([jax.devices("cpu")[0]])
    return Mesh(devices.reshape((-1, 1, 1)), ("data", "attn_dp", "model"))


# ---- Test for `attention` ----


def _test_attention(monkeypatch,
                    mesh,
                    head_dim,
                    use_sinks=False,
                    metadata_use_causal_mask=True,
                    attention_use_causal_mask=None):
    """
    Tests the main `attention` function.

    Verifies that:
    1. It calls the `sharded_ragged_paged_attention` kernel with correct metadata.
    2. The final outputs (kv_cache and attention output) have the correct shapes.
    """
    # 1. Arrange

    # Create input tensors
    q_dtype = jnp.float32
    kv_dtype = jnp.float32
    q = jnp.ones((TOTAL_TOKENS, NUM_HEADS, head_dim), dtype=q_dtype)
    k = jnp.ones((TOTAL_TOKENS, NUM_KV_HEADS, head_dim), dtype=kv_dtype)
    v = jnp.ones((TOTAL_TOKENS, NUM_KV_HEADS, head_dim), dtype=kv_dtype)
    sinks = jnp.ones((NUM_HEADS, ), dtype=jnp.float32) if use_sinks else None

    kv_cache_shape = get_kv_cache_shape_with_mesh(
        mesh,
        NUM_BLOCKS,
        BLOCK_SIZE,
        NUM_KV_HEADS,
        head_dim,
        kv_dtype,
    )
    kv_cache = jnp.zeros(kv_cache_shape, dtype=kv_dtype)

    # Mock ragged_paged_attention to return a tensor of the correct shape
    mock_paged_attn_kernel = MagicMock(return_value=(jnp.ones(
        (TOTAL_TOKENS, NUM_HEADS, head_dim)), kv_cache), )

    if head_dim == 64:
        monkeypatch.setattr(
            "tpu_inference.layers.common.attention_interface.ragged_paged_attention_hd64",
            mock_paged_attn_kernel,
        )
    else:
        monkeypatch.setattr(
            "tpu_inference.layers.common.attention_interface.ragged_paged_attention",
            mock_paged_attn_kernel,
        )

    # Create AttentionMetadata
    attention_metadata = AttentionMetadata(
        input_positions=jnp.arange(TOTAL_TOKENS, dtype=jnp.int32),
        block_tables=jnp.zeros((MAX_NUM_SEQS * MAX_BLOCKS_PER_SEQ, ),
                               dtype=jnp.int32),
        seq_lens=jnp.array([5, 5, 0, 0], dtype=jnp.int32),
        query_start_loc=jnp.array([0, 5, 10, 10, 10], dtype=jnp.int32),
        request_distribution=jnp.array([0, 0, NUM_SEQS], dtype=jnp.int32),
        use_causal_mask=metadata_use_causal_mask,
    )
    shared_attention_metadata = SharedAttentionMetadata(
        input_positions=jnp.arange(TOTAL_TOKENS, dtype=jnp.int32),
        seq_lens=jnp.array([5, 5, 0, 0], dtype=jnp.int32),
        query_start_loc=jnp.array([0, 5, 10, 10, 10], dtype=jnp.int32),
        request_distribution=jnp.array([0, 0, NUM_SEQS], dtype=jnp.int32),
    )

    # 2. Act
    final_kv_cache, output = attention(
        kv_cache=kv_cache,
        q=q,
        k=k,
        v=v,
        attention_metadata=attention_metadata,
        mesh=mesh,
        head_dim_original=head_dim,
        sinks=sinks,
        use_causal_mask=attention_use_causal_mask,
        shared_attention_metadata=shared_attention_metadata,
    )

    # 3. Assert
    # Check that both mocked kernels were called
    mock_paged_attn_kernel.assert_called_once()
    expected_causal = (metadata_use_causal_mask if attention_use_causal_mask
                       is None else attention_use_causal_mask)
    if head_dim != 64:
        assert mock_paged_attn_kernel.call_args.kwargs[
            "use_causal_mask"] is expected_causal

    # Check output shapes
    assert final_kv_cache.shape == kv_cache.shape
    assert output.shape == q.shape

    # Check that the output is the one from our mock
    assert jnp.all(output == 1.0)


def test_attention(monkeypatch, mesh):
    _test_attention(monkeypatch, mesh, 128)


def test_attention_hd64(monkeypatch, mesh):
    _test_attention(monkeypatch, mesh, 64)


def test_attention_sink(monkeypatch, mesh):
    _test_attention(monkeypatch, mesh, 64, True)


def test_attention_bidirectional_from_metadata(monkeypatch, mesh):
    _test_attention(monkeypatch, mesh, 128, metadata_use_causal_mask=False)


def test_attention_explicit_override_takes_precedence(monkeypatch, mesh):
    _test_attention(
        monkeypatch,
        mesh,
        128,
        metadata_use_causal_mask=False,
        attention_use_causal_mask=True,
    )


def test_attention_bidirectional_hd64_fails_loudly(monkeypatch, mesh):
    with pytest.raises(NotImplementedError, match="head_dim==64"):
        _test_attention(
            monkeypatch,
            mesh,
            64,
            metadata_use_causal_mask=False,
        )


def test_attention_sink_no_64_raises_error(monkeypatch, mesh):
    with pytest.raises(
            NotImplementedError,
            match="Attention sink support is only available when head_dim==64"
    ):
        _test_attention(monkeypatch, mesh, 128, True)


# ---- Tests for `sharded_ragged_paged_attention` ----


@pytest.fixture
def gqa_mesh():
    """Provides a mock JAX mesh for GQA testing with tensor parallelism."""
    # This mesh has 8 devices for tensor parallelism over heads.
    # We create a 1x8 mesh for ('attn_data', 'attn_head')
    try:
        devices = np.array(jax.local_devices()[:1] * 4)
        if devices.size == 0:
            raise IndexError
    except IndexError:
        # Fails in environments with no devices
        devices = np.array([jax.devices("cpu")[0]] * 4)

    return Mesh(
        devices.reshape((1, 4)),
        (
            ShardingAxisName.ATTN_DATA,
            ShardingAxisName.ATTN_HEAD,
        ),
    )


def test_sharded_ragged_paged_attention_gqa_replication(monkeypatch, gqa_mesh):
    """
    Tests that K and V heads are correctly replicated for GQA in
    `sharded_ragged_paged_attention`.
    """
    # 1. Arrange
    tp_size = gqa_mesh.shape[ShardingAxisName.ATTN_HEAD]
    assert tp_size == 4
    num_kv_heads = 2  # num_kv_heads < tp_size and tp_size % num_kv_heads == 0
    head_dim = 128
    factor = tp_size // num_kv_heads

    q = jnp.ones((TOTAL_TOKENS, NUM_HEADS, head_dim))
    # Create K and V with values that can be checked after repeating
    k_content = jnp.arange(TOTAL_TOKENS * num_kv_heads * head_dim).reshape(
        (TOTAL_TOKENS, num_kv_heads, head_dim))
    v_content = -k_content
    k = k_content
    v = v_content

    # The actual shape of kv_cache does not matter as much since we mock the call
    kv_cache = jnp.zeros((num_kv_heads, NUM_BLOCKS, BLOCK_SIZE, head_dim))

    # Other metadata, can be zero/empty for this test's purpose
    kv_lens = jnp.zeros((MAX_NUM_SEQS, ), dtype=jnp.int32)
    page_indices = jnp.zeros((MAX_NUM_SEQS, MAX_BLOCKS_PER_SEQ),
                             dtype=jnp.int32)
    cu_q_lens = jnp.zeros((MAX_NUM_SEQS + 1, ), dtype=jnp.int32)
    distribution = jnp.zeros((3, ), dtype=jnp.int32)
    sm_scale = 1.0

    # Mock jax.shard_map to capture the arguments passed to its mapped function
    mock_shard_map_callable = MagicMock(return_value=(jnp.ones_like(q),
                                                      kv_cache))
    mock_shard_map = MagicMock(return_value=mock_shard_map_callable)
    monkeypatch.setattr("jax.shard_map", mock_shard_map)

    # 2. Act
    sharded_ragged_paged_attention(
        mesh=gqa_mesh,
        q=q,
        k=k,
        v=v,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        attention_sink=None,
        sm_scale=sm_scale,
    )

    # 3. Assert
    # Check that shard_map was called
    mock_shard_map.assert_called_once()
    # Check that the function returned by shard_map was called with arguments
    mock_shard_map_callable.assert_called_once()

    # Get the arguments passed to the jitted function inside shard_map
    call_args = mock_shard_map_callable.call_args[0]
    replicated_k = call_args[1]
    replicated_v = call_args[2]

    # Check shapes
    assert replicated_k.shape[1] == tp_size
    assert replicated_v.shape[1] == tp_size
    assert replicated_k.shape[1] == k.shape[1] * factor
    assert replicated_v.shape[1] == v.shape[1] * factor

    # Check content of replicated K
    expected_k = jnp.repeat(k_content, factor, axis=1)
    assert jnp.array_equal(replicated_k, expected_k)

    # Check content of replicated V
    expected_v = jnp.repeat(v_content, factor, axis=1)
    assert jnp.array_equal(replicated_v, expected_v)


def test_sharded_ragged_paged_attention_gqa_incompatible_raises_error(
    gqa_mesh, ):
    """
    Tests that a ValueError is raised for GQA when tp_size is not divisible
    by num_kv_heads.
    """
    # 1. Arrange
    tp_size = gqa_mesh.shape[ShardingAxisName.ATTN_HEAD]
    assert tp_size == 4
    num_kv_heads = 3  # Incompatible with tp_size=4
    head_dim = 128

    q = jnp.ones((TOTAL_TOKENS, NUM_HEADS, head_dim))
    k = jnp.ones((TOTAL_TOKENS, num_kv_heads, head_dim))
    v = jnp.ones((TOTAL_TOKENS, num_kv_heads, head_dim))
    kv_cache = jnp.zeros((num_kv_heads, NUM_BLOCKS, BLOCK_SIZE, head_dim))
    # Other metadata
    kv_lens = jnp.zeros((MAX_NUM_SEQS, ), dtype=jnp.int32)
    page_indices = jnp.zeros((MAX_NUM_SEQS, MAX_BLOCKS_PER_SEQ),
                             dtype=jnp.int32)
    cu_q_lens = jnp.zeros((MAX_NUM_SEQS + 1, ), dtype=jnp.int32)
    distribution = jnp.zeros((3, ), dtype=jnp.int32)
    sm_scale = 1.0

    # 2. Act & Assert
    with pytest.raises(
            ValueError,
            match=(f"For GQA/MQA, tp_size {tp_size} must be divisible by "
                   f"num_kv_heads {num_kv_heads}"),
    ):
        sharded_ragged_paged_attention(
            mesh=gqa_mesh,
            q=q,
            k=k,
            v=v,
            kv_cache=kv_cache,
            kv_lens=kv_lens,
            page_indices=page_indices,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            attention_sink=None,
            sm_scale=sm_scale,
        )


def _run_sharded_rpa_capturing_kwargs(monkeypatch, gqa_mesh, update_kv_cache):
    """Helper: run `sharded_ragged_paged_attention` with a stubbed
    `ragged_paged_attention` (the module-level binding) and a passthrough
    `jax.shard_map`. Returns the kwargs forwarded by the closure to the
    underlying kernel.
    """
    head_dim = 128  # non-hd64
    num_kv_heads = 4
    q = jnp.ones((TOTAL_TOKENS, NUM_HEADS, head_dim))
    k = jnp.ones((TOTAL_TOKENS, num_kv_heads, head_dim))
    v = jnp.ones((TOTAL_TOKENS, num_kv_heads, head_dim))
    kv_cache = jnp.zeros((num_kv_heads, NUM_BLOCKS, BLOCK_SIZE, head_dim))
    kv_lens = jnp.zeros((MAX_NUM_SEQS, ), dtype=jnp.int32)
    page_indices = jnp.zeros((MAX_NUM_SEQS, MAX_BLOCKS_PER_SEQ),
                             dtype=jnp.int32)
    cu_q_lens = jnp.zeros((MAX_NUM_SEQS + 1, ), dtype=jnp.int32)
    distribution = jnp.zeros((3, ), dtype=jnp.int32)

    captured = {}

    def fake_kernel(*_args, **kwargs):
        captured.update(kwargs)
        return jnp.ones_like(q), kv_cache

    monkeypatch.setattr(
        "tpu_inference.layers.common.attention_interface.ragged_paged_attention",
        fake_kernel,
    )

    # Passthrough shard_map so the closure actually executes.
    def passthrough_shard_map(inner_fn, **_):
        return inner_fn

    monkeypatch.setattr("jax.shard_map", passthrough_shard_map)

    sharded_ragged_paged_attention(
        mesh=gqa_mesh,
        q=q,
        k=k,
        v=v,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        attention_sink=None,
        sm_scale=1.0,
        update_kv_cache=update_kv_cache,
    )
    return captured


def test_sharded_rpa_forwards_update_kv_cache_when_not_hd64(
        monkeypatch, gqa_mesh):
    """`sharded_ragged_paged_attention` must forward `update_kv_cache`
    to the underlying kernel on the non-hd64 path. Both kernels (v3 and
    batched) accept the kwarg after this fix; the wrapper forwards it
    unconditionally for non-hd64 head sizes."""
    captured = _run_sharded_rpa_capturing_kwargs(monkeypatch,
                                                 gqa_mesh,
                                                 update_kv_cache=False)

    assert captured.get("update_kv_cache") is False, (
        f"non-hd64 path must forward update_kv_cache=False; got {captured!r}")


def test_batched_rpa_wrapper_accepts_update_kv_cache():
    """Direct signature check that catches the original #2601 crash:
    the batched RPA wrapper's `ragged_paged_attention` must declare an
    `update_kv_cache` keyword parameter. `sharded_ragged_paged_attention`
    always forwards the kwarg on the non-hd64 path; without this
    signature, that forwarding crashed at trace time with
    `TypeError: ragged_paged_attention() got an unexpected keyword
    argument 'update_kv_cache'`."""
    import inspect

    from tpu_inference.kernels.experimental.batched_rpa import wrapper
    params = inspect.signature(wrapper.ragged_paged_attention).parameters
    assert "update_kv_cache" in params, (
        f"batched RPA wrapper must accept update_kv_cache as a kwarg; "
        f"got params: {list(params.keys())}")
    assert params["update_kv_cache"].default is True, (
        f"update_kv_cache should default to True (no-op for non-KV-share "
        f"callers); got default={params['update_kv_cache'].default!r}")


def test_sharded_rpa_rejects_update_kv_cache_false_on_hd64(gqa_mesh):
    """The hd64 RPA kernel doesn't support KV-share; passing
    update_kv_cache=False must raise rather than silently writing to
    cache. (Currently no model uses head_dim=64 + KV-share, but the
    guard is cheap insurance.)"""
    head_dim = 64
    num_kv_heads = 4
    q = jnp.ones((TOTAL_TOKENS, NUM_HEADS, head_dim))
    k = jnp.ones((TOTAL_TOKENS, num_kv_heads, head_dim))
    v = jnp.ones((TOTAL_TOKENS, num_kv_heads, head_dim))
    kv_cache = jnp.zeros((num_kv_heads, NUM_BLOCKS, BLOCK_SIZE, head_dim))
    kv_lens = jnp.zeros((MAX_NUM_SEQS, ), dtype=jnp.int32)
    page_indices = jnp.zeros((MAX_NUM_SEQS, MAX_BLOCKS_PER_SEQ),
                             dtype=jnp.int32)
    cu_q_lens = jnp.zeros((MAX_NUM_SEQS + 1, ), dtype=jnp.int32)
    distribution = jnp.zeros((3, ), dtype=jnp.int32)

    with pytest.raises(NotImplementedError, match="head_dim==64"):
        sharded_ragged_paged_attention(
            mesh=gqa_mesh,
            q=q,
            k=k,
            v=v,
            kv_cache=kv_cache,
            kv_lens=kv_lens,
            page_indices=page_indices,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            attention_sink=None,
            sm_scale=1.0,
            update_kv_cache=False,
        )


def test_mla_attention(monkeypatch, mesh):
    """
    Tests the `mla_attention` function.

    Verifies that:
    1. It correctly calculates block sizes using `get_tuned_block_sizes`
    2. It calls `mla_ragged_paged_attention` with the correct arguments
    3. It returns the expected output and updated KV cache
    """
    qk_nope_dim = 32
    qk_rope_dim = 16
    q_lora_rank = 64
    kv_lora_rank = 64

    q_NTA = jnp.ones((NUM_HEADS, TOTAL_TOKENS, q_lora_rank))
    q_rope_TNH = jnp.ones((TOTAL_TOKENS, NUM_HEADS, qk_rope_dim))
    k_SA = jnp.ones((TOTAL_TOKENS, kv_lora_rank))
    k_rope_SH = jnp.ones((TOTAL_TOKENS, qk_rope_dim))

    # Arbitrary cache shape just for testing
    kv_cache_shape = (1, NUM_BLOCKS, BLOCK_SIZE, kv_lora_rank)
    kv_cache = jnp.zeros(kv_cache_shape)

    metadata = AttentionMetadata(
        input_positions=jnp.arange(TOTAL_TOKENS, dtype=jnp.int32),
        block_tables=jnp.zeros((MAX_NUM_SEQS * MAX_BLOCKS_PER_SEQ, ),
                               dtype=jnp.int32),
        seq_lens=jnp.array([5, 5, 0, 0], dtype=jnp.int32),
        query_start_loc=jnp.array([0, 5, 10, 10, 10], dtype=jnp.int32),
        request_distribution=jnp.array([0, 0, NUM_SEQS], dtype=jnp.int32),
    )

    expected_output = jnp.full(q_NTA.shape, 0.5)
    expected_new_cache = jnp.full(kv_cache_shape, 0.1)

    mock_mla_kernel = MagicMock(return_value=(expected_output,
                                              expected_new_cache))
    monkeypatch.setattr(
        "tpu_inference.layers.common.attention_interface.mla_ragged_paged_attention",
        mock_mla_kernel)

    final_kv_cache, output = mla_attention(
        q_NTA=q_NTA,
        q_rope_TNH=q_rope_TNH,
        k_SA=k_SA,
        k_rope_SH=k_rope_SH,
        kv_cache=kv_cache,
        md=metadata,
        mesh=mesh,
        num_attention_heads=NUM_HEADS,
        qk_nope_head_dim=qk_nope_dim,
        sm_scale=0.1,
    )

    mock_mla_kernel.assert_called_once()

    # Verify output correctness
    assert jnp.array_equal(output, expected_output)
    assert jnp.array_equal(final_kv_cache, expected_new_cache)

    _, kernel_kwargs = mock_mla_kernel.call_args
    assert kernel_kwargs["num_kv_pages_per_block"] == (3, 1, 1)
    assert kernel_kwargs["num_queries_per_block"] == (1, 16, 16)
    assert kernel_kwargs["mixed_q_split"] == 1
    assert kernel_kwargs["sm_scale"] == 0.1


class TestSegmentIdsFromCuSeqlens:
    """`segment_ids_from_cu_seqlens` must give padding positions their own
    segment id.

    Wherever q/k/v are padded past `cu_seqlens[-1]` — e.g. the mm-encoder
    budget path, where `pixel_values` is padded up to the token budget — a
    `jnp.repeat(..., total_repeat_length=...)` construction would fill those
    rows with the LAST real segment id, letting pad tokens attend together
    with the last real sequence whenever `cu_seqlens` has no trailing empty
    segment.
    """

    def test_trailing_positions_get_pad_segment(self):
        """Positions >= cu_seqlens[-1] get id num_segs, not the last real id."""
        cu = jnp.array([0, 4, 10], dtype=jnp.int32)
        seg = segment_ids_from_cu_seqlens(cu, 16)
        expected = [0] * 4 + [1] * 6 + [2] * 6
        np.testing.assert_array_equal(np.asarray(seg), np.array(expected))

    def test_exact_fit_has_no_pad_segment(self):
        """total_len == cu_seqlens[-1]: every position belongs to a real seg."""
        cu = jnp.array([0, 4, 10], dtype=jnp.int32)
        seg = segment_ids_from_cu_seqlens(cu, 10)
        np.testing.assert_array_equal(np.asarray(seg),
                                      np.array([0] * 4 + [1] * 6))

    def test_padded_cu_seqlens_with_empty_trailing_segments(self):
        """cu_seqlens padded by repeating the last offset (empty sequences):
        real positions keep their ids and pad positions still get num_segs."""
        # 2 real sequences (0..3, 4..9) padded out to 4 sequence slots.
        cu = jnp.array([0, 4, 10, 10, 10], dtype=jnp.int32)
        seg = segment_ids_from_cu_seqlens(cu, 14)
        expected = [0] * 4 + [1] * 6 + [4] * 4
        np.testing.assert_array_equal(np.asarray(seg), np.array(expected))

    def test_leading_empty_segment(self):
        """An empty leading segment must not swallow position 0."""
        cu = jnp.array([0, 0, 6], dtype=jnp.int32)
        seg = segment_ids_from_cu_seqlens(cu, 8)
        np.testing.assert_array_equal(np.asarray(seg),
                                      np.array([1] * 6 + [2] * 2))

    def test_jit_traced_matches_eager(self):
        """cu_seqlens is a traced array under jax.jit (torchax tensor -> jax
        array); only total_len is static, so ids must match the eager result."""
        cu = jnp.array([0, 4, 10, 10], dtype=jnp.int32)
        eager = segment_ids_from_cu_seqlens(cu, 16)
        jitted = jax.jit(segment_ids_from_cu_seqlens, static_argnums=1)(cu, 16)
        np.testing.assert_array_equal(np.asarray(jitted), np.asarray(eager))


# ---- Tests for the RPA v3 block-size env overrides ----


def _capture_rpa_kwargs(monkeypatch, mesh, head_dim=128):
    """Call `attention` with a stubbed RPA kernel and return its kwargs.

    Deliberately does not reuse `_test_attention`: that helper installs its own
    kernel mock, which would replace the stub whose call we need to inspect.

    The env vars are set with monkeypatch.setenv rather than patched onto the
    `envs` module: `envs` resolves these lazily through a module-level
    __getattr__, so setattr would install a real attribute that shadows the
    lazy lookup for the rest of the session. setenv also exercises the real
    env -> env_int_list parsing.
    """
    q_dtype = kv_dtype = jnp.float32
    q = jnp.ones((TOTAL_TOKENS, NUM_HEADS, head_dim), dtype=q_dtype)
    k = jnp.ones((TOTAL_TOKENS, NUM_KV_HEADS, head_dim), dtype=kv_dtype)
    v = jnp.ones((TOTAL_TOKENS, NUM_KV_HEADS, head_dim), dtype=kv_dtype)
    kv_cache_shape = get_kv_cache_shape_with_mesh(mesh, NUM_BLOCKS, BLOCK_SIZE,
                                                  NUM_KV_HEADS, head_dim,
                                                  kv_dtype)
    kv_cache = jnp.zeros(kv_cache_shape, dtype=kv_dtype)

    mock_kernel = MagicMock(return_value=(jnp.ones((TOTAL_TOKENS, NUM_HEADS,
                                                    head_dim)), kv_cache))
    monkeypatch.setattr(
        "tpu_inference.layers.common.attention_interface.ragged_paged_attention",
        mock_kernel,
    )

    attention_metadata = AttentionMetadata(
        input_positions=jnp.arange(TOTAL_TOKENS, dtype=jnp.int32),
        block_tables=jnp.zeros((MAX_NUM_SEQS * MAX_BLOCKS_PER_SEQ, ),
                               dtype=jnp.int32),
        seq_lens=jnp.array([5, 5, 0, 0], dtype=jnp.int32),
        query_start_loc=jnp.array([0, 5, 10, 10, 10], dtype=jnp.int32),
        request_distribution=jnp.array([0, 0, NUM_SEQS], dtype=jnp.int32),
    )
    shared_attention_metadata = SharedAttentionMetadata(
        input_positions=jnp.arange(TOTAL_TOKENS, dtype=jnp.int32),
        seq_lens=jnp.array([5, 5, 0, 0], dtype=jnp.int32),
        query_start_loc=jnp.array([0, 5, 10, 10, 10], dtype=jnp.int32),
        request_distribution=jnp.array([0, 0, NUM_SEQS], dtype=jnp.int32),
    )

    attention(
        kv_cache=kv_cache,
        q=q,
        k=k,
        v=v,
        attention_metadata=attention_metadata,
        mesh=mesh,
        head_dim_original=head_dim,
        sinks=None,
        shared_attention_metadata=shared_attention_metadata,
    )
    mock_kernel.assert_called_once()
    return mock_kernel.call_args.kwargs


def test_rpa_block_sizes_absent_when_env_unset(monkeypatch, mesh):
    """Unset env leaves the stock call untouched -- no v3-only kwargs."""
    monkeypatch.delenv("RPA_V3_DECODE_BLOCK_SIZES", raising=False)
    monkeypatch.delenv("RPA_V3_PREFILL_BLOCK_SIZES", raising=False)
    monkeypatch.delenv("RPA_V3_MIXED_BLOCK_SIZES", raising=False)
    kwargs = _capture_rpa_kwargs(monkeypatch, mesh)
    assert "d_block_sizes" not in kwargs
    assert "p_block_sizes" not in kwargs
    assert "m_block_sizes" not in kwargs


def test_rpa_block_sizes_forwarded_from_env(monkeypatch, mesh):
    """RPA_V3_*_BLOCK_SIZES reach the kernel through this entry point too.

    Regression test: the override was wired into
    layers/jax/attention/attention.py only, so callers arriving through
    sharded_ragged_paged_attention silently got get_default_block_sizes().
    Only non-empty vars are forwarded.
    """
    monkeypatch.setenv("RPA_V3_DECODE_BLOCK_SIZES", "1,16384,1,4096")
    monkeypatch.delenv("RPA_V3_PREFILL_BLOCK_SIZES", raising=False)
    monkeypatch.setenv("RPA_V3_MIXED_BLOCK_SIZES", "8,512,4,256")
    kwargs = _capture_rpa_kwargs(monkeypatch, mesh)
    assert kwargs["d_block_sizes"] == (1, 16384, 1, 4096)
    assert kwargs["m_block_sizes"] == (8, 512, 4, 256)
    assert "p_block_sizes" not in kwargs


def test_rpa_block_sizes_not_forwarded_to_batched_kernel(monkeypatch, mesh):
    """The v3 block-size env must not reach the experimental batched kernel.

    Its `ragged_paged_attention` takes `decode_block_sizes` /
    `prefill_block_sizes` configs, not the v3 4-tuples, so forwarding them
    would raise TypeError whenever USE_BATCHED_RPA_KERNEL=1 and the env is set.
    """
    monkeypatch.setenv("USE_BATCHED_RPA_KERNEL", "1")
    monkeypatch.setenv("RPA_V3_DECODE_BLOCK_SIZES", "1,16384,1,4096")
    kwargs = _capture_rpa_kwargs(monkeypatch, mesh)
    assert "d_block_sizes" not in kwargs
    assert "decode_query_size" in kwargs


@pytest.mark.parametrize("layout", ["head_along_sublane", "seq_along_lane"])
def test_sharded_ragged_paged_attention_hybrid_kv_reshape(
        monkeypatch, mesh, layout):
    """Verify 5D hybrid KV cache tensors are reshaped via get_kv_cache_shape
    for both HEAD_ALONG_SUBLANE and SEQ_ALONG_LANE and restored on return."""
    num_blocks = 2
    num_q_heads = 8
    num_kv_heads = 4
    head_dim = 512

    if layout == "head_along_sublane":
        orig_kv_shape = (num_blocks, 256, 8, 4, 256)
        expected_kv_shape = (num_blocks, 512, 2, 4, 512)

        def fake_get_kv_cache_shape(total_num_pages, page_size, nkv, hdim,
                                    dtype):
            del dtype
            return (total_num_pages, page_size, nkv * 2 // 4, 4, hdim)
    else:
        orig_kv_shape = (num_blocks, 32, 1, 256, 256)
        expected_kv_shape = (num_blocks, 8, 1, 512, 512)

        def fake_get_kv_cache_shape(total_num_pages, page_size, nkv, hdim,
                                    dtype):
            del dtype
            return (total_num_pages, nkv * 2, 1, hdim, page_size)

    seen_shapes = []

    def fake_rpa(q, k, v, kv_cache, *args, **kwargs):
        del k, v, args, kwargs
        seen_shapes.append(kv_cache.shape)
        return jnp.ones_like(q), kv_cache

    monkeypatch.setattr(
        "tpu_inference.layers.common.attention_interface.get_kv_cache_shape",
        fake_get_kv_cache_shape)
    monkeypatch.setattr(
        "tpu_inference.layers.common.attention_interface.ragged_paged_attention",
        fake_rpa)

    q = jnp.ones((4, num_q_heads, head_dim), dtype=jnp.bfloat16)
    k = jnp.ones((4, num_kv_heads, head_dim), dtype=jnp.bfloat16)
    v = jnp.ones((4, num_kv_heads, head_dim), dtype=jnp.bfloat16)
    kv_cache = jnp.zeros(orig_kv_shape, dtype=jnp.float8_e4m3fn)
    kv_lens = jnp.zeros((2, ), dtype=jnp.int32)
    page_indices = jnp.zeros((2, 2), dtype=jnp.int32)
    cu_q_lens = jnp.zeros((3, ), dtype=jnp.int32)
    distribution = jnp.zeros((3, ), dtype=jnp.int32)

    out_q, out_kv = sharded_ragged_paged_attention(
        mesh=mesh,
        q=q,
        k=k,
        v=v,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        attention_sink=None,
        sm_scale=1.0,
    )

    assert seen_shapes == [expected_kv_shape]
    assert out_q.shape == q.shape
    assert out_kv.shape == orig_kv_shape
