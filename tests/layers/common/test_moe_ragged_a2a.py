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
"""Tests for MOE_RAGGED_A2A (fused_moe_ragged_a2a.py).

The end to end tests need 8 devices. On backends without ragged_all_to_all
(CPU) the collective is emulated with all gathers, and gmm_v2 is replaced by a
dense grouped matmul, so only the routing is under test.
"""

import math
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from tpu_inference.layers.common import fused_moe_gmm, fused_moe_ragged_a2a
from tpu_inference.layers.common.sharding import (MESH_AXIS_NAMES,
                                                  ShardingAxisName,
                                                  ShardingAxisNameBase)

_NUM_DEVICES = len(jax.devices())
_ON_TPU = jax.devices()[0].platform == "tpu"
requires_8_devices = pytest.mark.skipif(_NUM_DEVICES < 8,
                                        reason="needs 8 devices")


@pytest.fixture(autouse=True)
def base_sharding_axes():
    with mock.patch.object(ShardingAxisName, "_cls", ShardingAxisNameBase):
        yield


def _emulated_ragged_all_to_all(operand, output, input_offsets, send_sizes,
                                output_offsets, recv_sizes, *, axis_name):
    """Same semantics as lax.ragged_all_to_all, built from all gathers."""
    del recv_sizes
    me = jax.lax.axis_index(axis_name)
    ops = jax.lax.all_gather(operand, axis_name)
    n = ops.shape[0]
    in_off = jax.lax.all_gather(input_offsets, axis_name)
    sizes = jax.lax.all_gather(send_sizes, axis_name)
    out_off = jax.lax.all_gather(output_offsets, axis_name)
    per_peer = input_offsets.shape[0] // n
    rows = jnp.arange(output.shape[0])
    for src in range(n):
        for k in range(per_peer):
            slot = me * per_peer + k
            o, s, i = out_off[src, slot], sizes[src, slot], in_off[src, slot]
            take = (rows >= o) & (rows < o + s)
            src_rows = jnp.clip(rows - o + i, 0, operand.shape[0] - 1)
            output = jnp.where(take[:, None], ops[src][src_rows], output)
    return output


def _dense_gmm_v2(lhs, rhs, rhs_scale, rhs_bias, group_sizes, group_offset,
                  zero_initialize, fuse_act, preferred_element_type):
    """Reference grouped matmul: row r uses the group whose range holds r."""
    del rhs_scale, rhs_bias, zero_initialize, group_offset
    ends = jnp.cumsum(group_sizes)
    group = jnp.searchsorted(ends, jnp.arange(lhs.shape[0]), side="right")
    valid = group < rhs.shape[0]
    w = rhs[jnp.clip(group, 0, rhs.shape[0] - 1)]
    out = jnp.einsum("md,mdn->mn", lhs.astype(jnp.float32),
                     w.astype(jnp.float32))
    if fuse_act == "silu":
        half = out.shape[-1] // 2
        out = jax.nn.silu(out[:, :half]) * out[:, half:]
    out = jnp.where(valid[:, None], out, 0)
    return out.astype(preferred_element_type)


@pytest.fixture
def emulated_kernels():
    patches = [mock.patch.object(fused_moe_ragged_a2a, "gmm_v2",
                                 _dense_gmm_v2)]
    if not _ON_TPU:
        patches.append(
            mock.patch.object(fused_moe_ragged_a2a, "_ragged_all_to_all",
                              _emulated_ragged_all_to_all))
    for p in patches:
        p.start()
    yield
    for p in patches:
        p.stop()


def _reference_moe(x, gating, w1, w2, topk):
    """Dense MoE: softmax top k with renormalization, silu(gate) * up."""
    probs = jax.nn.softmax(gating.astype(jnp.float32), axis=-1)
    wts, idx = jax.lax.top_k(probs, topk)
    wts = wts / wts.sum(-1, keepdims=True)
    xf = x.astype(jnp.float32)
    h = jnp.einsum("td,edf->tef", xf, w1.astype(jnp.float32))
    half = h.shape[-1] // 2
    h = jax.nn.silu(h[..., :half]) * h[..., half:]
    y = jnp.einsum("tef,efd->ted", h, w2.astype(jnp.float32))
    y = jnp.take_along_axis(y, idx[..., None], axis=1)
    return jnp.einsum("tk,tkd->td", wts, y)


def _make_mesh(**sizes) -> Mesh:
    shape = tuple(sizes.get(a, 1) for a in MESH_AXIS_NAMES)
    devices = sorted(jax.devices(), key=lambda d: d.id)[:math.prod(shape)]
    return Mesh(np.asarray(devices).reshape(shape), MESH_AXIS_NAMES)


def _inputs(num_tokens, hidden, inter, num_experts, seed=0):
    k = jax.random.split(jax.random.key(seed), 4)
    x = jax.random.normal(k[0], (num_tokens, hidden), jnp.float32)
    gating = jax.random.normal(k[1], (num_tokens, num_experts), jnp.float32)
    w1 = jax.random.normal(k[2],
                           (num_experts, hidden, 2 * inter)) / hidden**0.5
    w2 = jax.random.normal(k[3], (num_experts, inter, hidden)) / inter**0.5
    return x, gating, w1, w2


def _run(mesh, x, gating, w1, w2, topk, **kwargs):
    rank, _ = fused_moe_ragged_a2a.split_axes(mesh)
    tok = NamedSharding(mesh, P(rank or None))
    ep = NamedSharding(mesh, P(ShardingAxisName.EXPERT))
    fn = jax.jit(lambda *a: fused_moe_ragged_a2a.fused_moe_ragged_a2a(
        *a,
        topk=topk,
        renormalize=True,
        mesh=mesh,
        activation="silu",
        scoring_fn="softmax",
        **kwargs))
    return fn(jax.device_put(x, tok), jax.device_put(w1, ep),
              jax.device_put(w2, ep), None, None, None, None,
              jax.device_put(gating, tok))


# --- slice_plan and receive_capacity -----------------------------------------


def test_slice_plan_is_expert_major_then_source():
    # 2 shards, 2 local experts each; counts[src, expert].
    counts = jnp.array([[1, 2, 3, 4], [5, 6, 7, 8]], jnp.int32)
    start, size = fused_moe_ragged_a2a.slice_plan(counts, capacity=100)
    # Shard 0 receives expert 0 from src 0 (1 row), src 1 (5), then expert 1
    # from src 0 (2), src 1 (6).
    np.testing.assert_array_equal(start[0], [[0, 1], [6, 8]])
    np.testing.assert_array_equal(size[0], [[1, 5], [2, 6]])
    np.testing.assert_array_equal(start[1], [[0, 3], [10, 14]])
    np.testing.assert_array_equal(size[1], [[3, 7], [4, 8]])


def test_slice_plan_clips_at_capacity():
    counts = jnp.array([[4, 0], [4, 0]], jnp.int32)  # 2 shards, 1 expert each
    start, size = fused_moe_ragged_a2a.slice_plan(counts, capacity=6)
    np.testing.assert_array_equal(start[0], [[0, 4]])
    np.testing.assert_array_equal(size[0], [[4, 2]])


@pytest.mark.parametrize("t, shards, topk, local, factor, want", [
    (64, 64, 10, 8, 0.0, 64 * 64 * 8),  # dropless: every token picks 8 here
    (64, 64, 10, 8, 2.0, 1280),
    (1, 8, 2, 4, 0.0, 16),  # rounded up to the row alignment
])
def test_receive_capacity(t, shards, topk, local, factor, want):
    assert fused_moe_ragged_a2a.receive_capacity(t, shards, topk, local,
                                                 factor) == want


def test_split_axes_for_dp_attention_mesh():
    rank, inner = fused_moe_ragged_a2a.split_axes(
        mock.Mock(shape=dict(attn_dp=4, model=16, expert=1)))
    assert rank == ("attn_dp", )
    assert inner == ("model", )


# --- end to end against a dense reference ------------------------------------


@requires_8_devices
@pytest.mark.parametrize("sizes", [
    dict(attn_dp=2, model=4),
    dict(attn_dp=4, model=2),
    dict(model=8),
    dict(attn_dp=8),
],
                         ids=lambda s: "x".join(f"{k}{v}"
                                                for k, v in s.items()))
@pytest.mark.parametrize("num_tokens", [64, 40])
def test_matches_dense_reference(emulated_kernels, sizes, num_tokens):
    del emulated_kernels
    mesh = _make_mesh(**sizes)
    x, gating, w1, w2 = _inputs(num_tokens, 256, 128, 16)
    out = _run(mesh, x, gating, w1, w2, topk=4)
    np.testing.assert_allclose(out,
                               _reference_moe(x, gating, w1, w2, 4),
                               rtol=2e-4,
                               atol=2e-4)


@requires_8_devices
def test_deferred_output_sums_to_reference(emulated_kernels):
    del emulated_kernels
    mesh = _make_mesh(attn_dp=2, model=4)
    x, gating, w1, w2 = _inputs(64, 256, 128, 16)
    partial = _run(mesh, x, gating, w1, w2, topk=4, defer_all_reduce=True)
    # Each model shard holds only its own rows; the caller's psum over model
    # adds the shards. Emulate it on the gathered shards.
    shards = [np.asarray(s.data) for s in partial.addressable_shards]
    per_rank = {}
    for s, data in zip(partial.addressable_shards, shards):
        r = s.index[0].start or 0
        per_rank.setdefault(r, []).append(data)
    summed = np.concatenate(
        [np.sum(per_rank[r], axis=0) for r in sorted(per_rank)])
    np.testing.assert_allclose(summed,
                               _reference_moe(x, gating, w1, w2, 4),
                               rtol=2e-4,
                               atol=2e-4)


@requires_8_devices
def test_capacity_drops_only_overflow(emulated_kernels):
    del emulated_kernels
    mesh = _make_mesh(model=8)
    x, gating, w1, w2 = _inputs(64, 256, 128, 16)
    # Send every token to experts 0 and 1, which both live on shard 0.
    gating = gating.at[:, :2].add(100.0)
    full = _run(mesh, x, gating, w1, w2, topk=2)
    np.testing.assert_allclose(full,
                               _reference_moe(x, gating, w1, w2, 2),
                               rtol=2e-4,
                               atol=2e-4)
    # Balanced load is 8 tokens * 2 = 16 rows; factor 2 keeps 32 of 128.
    capped = _run(mesh, x, gating, w1, w2, topk=2, capacity_factor=2.0)
    kept = np.any(np.asarray(capped) != 0, axis=1).sum()
    assert 0 < kept < 64


@requires_8_devices
@pytest.mark.parametrize("enabled", [True, False])
def test_fused_moe_func_dispatch(emulated_kernels, enabled):
    """MOE_RAGGED_A2A sends fused_moe_func's EP path here, and only then."""
    del emulated_kernels
    mesh = _make_mesh(attn_dp=2, model=4)
    x, gating, w1, w2 = _inputs(64, 256, 128, 16)
    sentinel = jnp.zeros_like(x)
    with mock.patch("tpu_inference.envs.MOE_RAGGED_A2A", enabled), \
            mock.patch.object(fused_moe_gmm, "fused_moe_ragged_a2a",
                              return_value=sentinel) as ra2a, \
            mock.patch.object(fused_moe_gmm, "select_experts",
                              side_effect=RuntimeError("GMM_EP path")):
        call = lambda: fused_moe_gmm.fused_moe_func.__wrapped__(
            x,
            w1,
            w2,
            None,
            None,
            None,
            None,
            gating,
            topk=4,
            renormalize=True,
            mesh=mesh,
            use_ep=True,
            activation="silu",
            scoring_fn="softmax")
        if enabled:
            assert call() is sentinel
            assert ra2a.call_args.kwargs["capacity_factor"] == 0.0
        else:
            with pytest.raises(RuntimeError, match="GMM_EP path"):
                call()
            ra2a.assert_not_called()


@requires_8_devices
def test_fp8_wire_matches_dense_reference(emulated_kernels):
    """fp8=True packs per-row f32 scales onto f8e4m3fn wire rows and stays close
    to the dense reference, while dropped rows remain zero."""
    del emulated_kernels
    mesh = _make_mesh(attn_dp=2, model=4)
    x, gating, w1, w2 = _inputs(64, 256, 128, 16)
    out = _run(mesh, x, gating, w1, w2, topk=4, fp8=True)
    np.testing.assert_allclose(out,
                               _reference_moe(x, gating, w1, w2, 4),
                               rtol=8e-2,
                               atol=8e-2)
    gating_skew = gating.at[:, :2].add(100.0)
    capped = _run(mesh,
                  x,
                  gating_skew,
                  w1,
                  w2,
                  topk=2,
                  capacity_factor=2.0,
                  fp8=True)
    kept = np.any(np.asarray(capped) != 0, axis=1).sum()
    assert 0 < kept < 64
