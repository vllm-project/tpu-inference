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
"""Tests for MOE_RAGGED_A2A (`fused_moe_ragged_a2a.py`)."""

import contextlib
import os
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from tests.layers.common.test_moe_hierarchical_dispatch import (
    _make_mesh, _mesh_id, requires_8_devices)
from tpu_inference import env_override
from tpu_inference.layers.common import fused_moe_gmm, fused_moe_ragged_a2a
from tpu_inference.layers.common.sharding import (MESH_AXIS_NAMES_2D,
                                                  ShardingAxisName,
                                                  ShardingAxisNameBase)

_ON_TPU = jax.devices()[0].platform == "tpu"
_DTYPE = jnp.bfloat16 if _ON_TPU else jnp.float32
_TOL = 2e-2 if _ON_TPU else 2e-4


@pytest.fixture(autouse=True)
def base_sharding_axes():
    with mock.patch.object(ShardingAxisName, "_cls", ShardingAxisNameBase):
        yield


def _emulated_ragged_all_to_all(operand, output, input_offsets, send_sizes,
                                output_offsets, recv_sizes, *, axis_name):
    """Emulate `lax.ragged_all_to_all` on CPU with offset/size checks."""
    me = jax.lax.axis_index(axis_name)
    ops = jax.lax.all_gather(operand, axis_name)
    n = ops.shape[0]
    in_off = jax.lax.all_gather(input_offsets, axis_name)
    sizes = jax.lax.all_gather(send_sizes, axis_name)
    out_off = jax.lax.all_gather(output_offsets, axis_name)
    recvs = jax.lax.all_gather(recv_sizes, axis_name)
    per_peer = input_offsets.shape[0] // n

    # Check send/recv symmetry and offset bounds at runtime on CPU.
    expected_recvs = sizes.reshape(n, n, per_peer).transpose(1, 0,
                                                             2).reshape(n, -1)

    def _check(s_in, s_sz, s_out, s_rec, exp_rec):
        np.testing.assert_array_equal(s_rec, exp_rec)
        assert np.all(s_in >= 0) and np.all(s_out >= 0) and np.all(s_sz >= 0)
        assert np.all(s_in + s_sz <= operand.shape[0])
        assert np.all(s_out + s_sz <= output.shape[0])
        if operand.shape[0] > 0:
            assert np.all(s_in < operand.shape[0])
        if output.shape[0] > 0:
            assert np.all(s_out < output.shape[0])

    jax.debug.callback(_check, in_off, sizes, out_off, recvs, expected_recvs)

    rows = jnp.arange(output.shape[0])
    max_src = max(operand.shape[0] - 1, 0)
    for src in range(n):
        for k in range(per_peer):
            slot = me * per_peer + k
            o, s, i = out_off[src, slot], sizes[src, slot], in_off[src, slot]
            take = (rows >= o) & (rows < o + s)
            src_rows = jnp.clip(rows - o + i, 0, max_src)
            output = jnp.where(take[:, None], ops[src][src_rows], output)
    return output


def _nan_empty(shape, dtype):
    """Poison `jax.lax.empty` on CPU so uninitialized reads surface."""
    dtype = jnp.dtype(dtype)
    if jnp.issubdtype(dtype, jnp.floating):
        return jnp.full(shape, jnp.nan, dtype=dtype)
    return jnp.full(shape, 0xFF, dtype=dtype)


def _dense_gmm_v2(lhs,
                  rhs,
                  rhs_scale,
                  rhs_bias,
                  group_sizes,
                  group_offset,
                  tile_info=None,
                  zero_initialize=False,
                  fuse_act=None,
                  preferred_element_type=None,
                  maybe_quantize_lhs=True):
    del rhs_scale, zero_initialize, group_offset, tile_info, maybe_quantize_lhs
    ends = jnp.cumsum(group_sizes)
    group = jnp.searchsorted(ends, jnp.arange(lhs.shape[0]), side="right")
    valid = group < rhs.shape[0]
    g = jnp.clip(group, 0, rhs.shape[0] - 1)
    out = jnp.einsum("md,mdn->mn", lhs.astype(jnp.float32),
                     rhs[g].astype(jnp.float32))
    if rhs_bias is not None:
        out = out + rhs_bias[g, 0, :].astype(jnp.float32)
    if fuse_act == "silu":
        half = out.shape[-1] // 2
        out = jax.nn.silu(out[:, :half]) * out[:, half:]
    return jnp.where(valid[:, None], out, 0).astype(preferred_element_type)


@pytest.fixture
def cpu_emulation():
    """Emulate TPU kernels on CPU; run real gmm_v2 and ragged_all_to_all on TPU."""
    with contextlib.ExitStack() as stack:
        if not _ON_TPU:
            stack.enter_context(
                mock.patch.object(fused_moe_ragged_a2a, "gmm_v2",
                                  _dense_gmm_v2))
            stack.enter_context(
                mock.patch.object(jax.lax, "ragged_all_to_all",
                                  _emulated_ragged_all_to_all))
            stack.enter_context(mock.patch.object(jax.lax, "empty",
                                                  _nan_empty))
        yield


def _reference_moe(x,
                   gating,
                   w1,
                   w2,
                   topk,
                   *,
                   w1_bias=None,
                   w2_bias=None,
                   num_valid_tokens=None):
    probs = jax.nn.softmax(gating.astype(jnp.float32), axis=-1)
    wts, idx = jax.lax.top_k(probs, topk)
    wts = wts / wts.sum(-1, keepdims=True)
    h = jnp.einsum("td,edf->tef", x.astype(jnp.float32),
                   w1.astype(jnp.float32))
    if w1_bias is not None:
        h = h + w1_bias[None, :, 0, :].astype(jnp.float32)
    half = h.shape[-1] // 2
    h = jax.nn.silu(h[..., :half]) * h[..., half:]
    y = jnp.einsum("tef,efd->ted", h, w2.astype(jnp.float32))
    if w2_bias is not None:
        y = y + w2_bias[None, :, 0, :].astype(jnp.float32)
    y = jnp.take_along_axis(y, idx[..., None], axis=1)
    out = jnp.einsum("tk,tkd->td", wts, y)
    if num_valid_tokens is not None:
        valid = jnp.arange(x.shape[0]) < num_valid_tokens
        out = jnp.where(valid[:, None], out, 0.0)
    return out


def _inputs(num_tokens,
            hidden,
            inter,
            num_experts,
            *,
            padded_hidden=None,
            dtype=jnp.bfloat16,
            with_bias=False,
            seed=0):
    k = jax.random.split(jax.random.key(seed), 6)
    ph = padded_hidden or hidden
    x = jax.random.normal(k[0], (num_tokens, hidden), dtype)
    gating = jax.random.normal(k[1], (num_tokens, num_experts), jnp.float32)
    w1 = (jax.random.normal(k[2], (num_experts, ph, 2 * inter)) /
          ph**0.5).astype(dtype)
    w2 = (jax.random.normal(k[3], (num_experts, inter, ph)) /
          inter**0.5).astype(dtype)
    w1_b = (jax.random.normal(k[4], (num_experts, 1, 2 * inter), jnp.float32) *
            0.1) if with_bias else None
    w2_b = (jax.random.normal(k[5], (num_experts, 1, ph), jnp.float32) *
            0.1) if with_bias else None
    return x, gating, w1, w2, w1_b, w2_b


def _run(mesh,
         x,
         gating,
         w1,
         w2,
         topk,
         *,
         w1_bias=None,
         w2_bias=None,
         **kwargs):
    # Reference parity tests default to dropless (capacity_factor=0.0).
    kwargs.setdefault("capacity_factor", 0.0)
    keep_sp = kwargs.get("keep_token_sharding", False)
    scatter = kwargs.get("scatter_results", True)
    rank, _ = fused_moe_ragged_a2a.split_axes(mesh,
                                              keep_token_sharding=keep_sp,
                                              scatter_results=scatter)
    tok = NamedSharding(mesh, P(rank or None))
    ep_axes = tuple(a for a in ShardingAxisName.EXPERT
                    if a in mesh.axis_names)
    ep = NamedSharding(mesh, P(ep_axes))
    fn = jax.jit(lambda *a: fused_moe_ragged_a2a.fused_moe_ragged_a2a(
        *a,
        topk=topk,
        renormalize=True,
        mesh=mesh,
        activation="silu",
        scoring_fn="softmax",
        **kwargs))
    def _put(a, sh):
        return None if a is None else jax.device_put(a, sh)

    return fn(jax.device_put(x, tok), jax.device_put(w1, ep),
              jax.device_put(w2, ep), None, None, _put(w1_bias, ep),
              _put(w2_bias, ep), jax.device_put(gating, tok))


def test_slice_plan_is_expert_major_and_clamps_overflow():
    counts = jnp.array([[1, 2, 3, 4], [5, 6, 7, 8]], jnp.int32)
    start, size = fused_moe_ragged_a2a.slice_plan(counts, capacity=100)
    np.testing.assert_array_equal(start[0], [[0, 1], [6, 8]])
    np.testing.assert_array_equal(size[0], [[1, 5], [2, 6]])
    np.testing.assert_array_equal(start[1], [[0, 3], [10, 14]])
    np.testing.assert_array_equal(size[1], [[3, 7], [4, 8]])

    # Overflow clips size and clamps empty slices' start to 0 (never > capacity).
    over = jnp.array([[4, 3], [4, 2]], jnp.int32)
    s2, z2 = fused_moe_ragged_a2a.slice_plan(over, capacity=6)
    np.testing.assert_array_equal(z2[0], [[4, 2]])
    np.testing.assert_array_equal(s2[0], [[0, 4]])
    np.testing.assert_array_equal(z2[1], [[3, 2]])
    # Second expert on shard 0 gets 0 rows and must have offset 0, not 8.
    over2 = jnp.array([[4, 3, 0, 0], [4, 2, 0, 0]], jnp.int32)
    s3, z3 = fused_moe_ragged_a2a.slice_plan(over2, capacity=6)
    np.testing.assert_array_equal(z3[0], [[4, 2], [0, 0]])
    np.testing.assert_array_equal(s3[0], [[0, 4], [0, 0]])


@pytest.mark.parametrize("t, shards, topk, local, factor, distinct, want", [
    (64, 64, 10, 8, 0.0, True, 64 * 64 * 8),
    (64, 64, 10, 8, 0.0, False, 64 * 64 * 10),
    (64, 64, 10, 8, 2.0, True, 1280),
    (1, 8, 2, 4, 0.0, True, 16),
    (1, 2, 2, 2, 1.5, True, 16),  # ceil(3.0) = 3 -> clamped up to _ROW_ALIGN
    (5, 4, 3, 4, 1.5, True, 32),  # ceil(22.5) = 23 -> aligned to 32
])
def test_receive_capacity(t, shards, topk, local, factor, distinct, want):
    assert fused_moe_ragged_a2a.receive_capacity(
        t, shards, topk, local, factor, distinct_experts=distinct) == want


@pytest.mark.parametrize("n", [0, 16, 2049])
def test_sort_and_invert_small_and_large(n):
    """Covers empty, packed single sort (<=2048), and argsort (>2048) paths."""
    keys = jax.random.randint(jax.random.key(0), (n, ), 0, 17, jnp.int32)
    order, inv_order = fused_moe_ragged_a2a._sort_and_invert(keys, 16)
    expected = np.argsort(np.asarray(keys), kind="stable")
    np.testing.assert_array_equal(order, expected)
    np.testing.assert_array_equal(order[inv_order], np.arange(n))


def test_split_axes_for_dp_sp_and_unscattered_meshes():
    mesh = mock.Mock(shape=dict(data=2, attn_dp=4, model=2, expert=1))
    assert fused_moe_ragged_a2a.split_axes(mesh) == (("data", "attn_dp"),
                                                     ("model", ))
    assert fused_moe_ragged_a2a.split_axes(
        mesh, keep_token_sharding=True) == (("data", "attn_dp", "model"), ())
    assert fused_moe_ragged_a2a.split_axes(
        mesh, scatter_results=False) == (("data", ), ("attn_dp", "model"))


def test_env_override_applies_rdma_flag_only_when_enabled(monkeypatch):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "")
    monkeypatch.delenv("MOE_RAGGED_A2A", raising=False)
    env_override.apply_libtpu_env_overrides()
    assert "--xla_tpu_ragged_all_to_all_max_rdma_size_kib" not in os.environ[
        "LIBTPU_INIT_ARGS"]

    # Simulates Ray worker re-applying after driver env propagation.
    monkeypatch.setenv("MOE_RAGGED_A2A", "true")
    env_override.apply_libtpu_env_overrides()
    assert "--xla_tpu_ragged_all_to_all_max_rdma_size_kib=-1" in os.environ[
        "LIBTPU_INIT_ARGS"]

    # Existing user override is preserved.
    monkeypatch.setenv("LIBTPU_INIT_ARGS",
                       "--xla_tpu_ragged_all_to_all_max_rdma_size_kib=64")
    env_override.apply_libtpu_env_overrides()
    assert os.environ["LIBTPU_INIT_ARGS"].count(
        "max_rdma_size_kib") == 1 and "=64" in os.environ["LIBTPU_INIT_ARGS"]


@pytest.mark.parametrize("enabled", [True, False])
def test_fused_moe_func_dispatch(enabled):
    """Runs on 1 device: verifies MOE_RAGGED_A2A routing and kwarg forwarding."""
    mesh = mock.Mock(shape=dict(data=1, attn_dp=2, model=4))
    x = jnp.zeros((4, 8), jnp.bfloat16)
    gating = jnp.zeros((4, 8), jnp.float32)
    w1 = jnp.zeros((8, 8, 16), jnp.bfloat16)
    w2 = jnp.zeros((8, 8, 8), jnp.bfloat16)
    sentinel = jnp.ones_like(x)
    nvalid = jnp.array(3, jnp.int32)

    def call():
        return fused_moe_gmm.fused_moe_func.__wrapped__(
            x,
            w1,
            w2,
            None,
            None,
            None,
            None,
            gating,
            topk=2,
            renormalize=True,
            mesh=mesh,
            use_ep=True,
            activation="silu",
            scoring_fn="softmax",
            scatter_results=False,
            defer_all_reduce=True,
            keep_token_sharding=True,
            num_valid_tokens=nvalid,
            quantize_lhs=False,
        )

    with mock.patch("tpu_inference.envs.MOE_RAGGED_A2A", enabled), \
            mock.patch.object(fused_moe_gmm, "fused_moe_ragged_a2a",
                              return_value=sentinel) as ra2a, \
            mock.patch.object(fused_moe_gmm, "select_experts",
                              side_effect=RuntimeError("GMM_EP path")):
        if enabled:
            assert call() is sentinel
            assert ra2a.call_args.kwargs["capacity_factor"] == 2.0
            assert ra2a.call_args.kwargs["scatter_results"] is False
            assert ra2a.call_args.kwargs["defer_all_reduce"] is True
            assert ra2a.call_args.kwargs["keep_token_sharding"] is True
            assert ra2a.call_args.kwargs["num_valid_tokens"] is nvalid
            assert ra2a.call_args.kwargs["quantize_lhs"] is False
        else:
            with pytest.raises(RuntimeError, match="GMM_EP path"):
                call()
            ra2a.assert_not_called()


@pytest.mark.parametrize(
    "env_name, extra_kwargs, match",
    [
        ("MOE_HIERARCHICAL_DISPATCH", {}, "MOE_HIERARCHICAL_DISPATCH"),
        (None, dict(all_gather_fp8=True), "all_gather_fp8"),
        (None, dict(enable_rs_kernel=True), "enable_rs_kernel"),
        (None, dict(moe_chunk_size=128), "moe_chunk_size"),
        (None, dict(onehot_moe_permute_threshold=64),
         "onehot_moe_permute_threshold"),
        (None, dict(ragged_gather_reduce_version="v2"),
         "ragged_gather_reduce_version"),
        (None, dict(use_gmm_fused_rs_kernel=True), "use_gmm_fused_rs_kernel"),
        (None, dict(use_ep=False), "use_ep=True"),
    ],
)
def test_fused_moe_func_rejects_incompatible_options(env_name, extra_kwargs,
                                                      match):
    mesh = mock.Mock(shape=dict(data=1, attn_dp=2, model=4))
    x = jnp.zeros((4, 8), jnp.bfloat16)
    gating = jnp.zeros((4, 8), jnp.float32)
    w1 = jnp.zeros((8, 8, 16), jnp.bfloat16)
    w2 = jnp.zeros((8, 8, 8), jnp.bfloat16)
    call_kwargs = {"use_ep": True, **extra_kwargs}

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch("tpu_inference.envs.MOE_RAGGED_A2A",
                                       True))
        if env_name is not None:
            stack.enter_context(
                mock.patch(f"tpu_inference.envs.{env_name}", True))
        with pytest.raises(ValueError, match=match):
            fused_moe_gmm.fused_moe_func.__wrapped__(
                x,
                w1,
                w2,
                None,
                None,
                None,
                None,
                gating,
                topk=2,
                renormalize=True,
                mesh=mesh,
                activation="silu",
                scoring_fn="softmax",
                **call_kwargs,
            )


@requires_8_devices
@pytest.mark.usefixtures("cpu_emulation")
@pytest.mark.parametrize(
    "sizes, num_tokens",
    [
        (dict(attn_dp=2, model=4), 64),
        (dict(attn_dp=2, model=4), 30),  # tokens_per_rank=15, inner=4 -> pad=1
        (dict(attn_dp=4, model=2), 40),
        (dict(model=8), 6),  # tokens_per_rank < inner_size -> pad=2
        (dict(attn_dp=8), 64),
        (dict(data=2, attn_dp=2, model=2), 32),  # DP across EP groups
    ],
    ids=lambda v: _mesh_id(v) if isinstance(v, dict) else f"t{v}",
)
def test_matches_dense_reference(sizes, num_tokens):
    mesh = _make_mesh(**sizes)
    x, gating, w1, w2, _, _ = _inputs(num_tokens, 256, 128, 16, dtype=_DTYPE)
    out = _run(mesh, x, gating, w1, w2, topk=4)
    np.testing.assert_allclose(out,
                               _reference_moe(x, gating, w1, w2, 4),
                               rtol=_TOL,
                               atol=_TOL)


@requires_8_devices
@pytest.mark.usefixtures("cpu_emulation")
def test_valid_tokens_bias_padded_hidden_and_2d_mesh():
    # Exercises num_valid_tokens, w1/w2 bias, padded_hidden != hidden, and
    # subset 2D mesh (missing unused EXPERT axis names).
    devices = sorted(jax.devices(), key=lambda d: d.id)[:8]
    mesh = Mesh(np.asarray(devices).reshape(2, 4), MESH_AXIS_NAMES_2D)
    x, gating, w1, w2, w1_b, w2_b = _inputs(32,
                                            192,
                                            128,
                                            16,
                                            padded_hidden=256,
                                            dtype=_DTYPE,
                                            with_bias=True)
    nvalid = jnp.array(23, jnp.int32)
    out = _run(mesh,
               x,
               gating,
               w1,
               w2,
               topk=4,
               w1_bias=w1_b,
               w2_bias=w2_b,
               num_valid_tokens=nvalid)
    ref = _reference_moe(
        jnp.pad(x, ((0, 0), (0, 64))),
        gating,
        w1,
        w2,
        4,
        w1_bias=w1_b,
        w2_bias=w2_b,
        num_valid_tokens=nvalid,
    )[:, :192]
    np.testing.assert_allclose(out, ref, rtol=_TOL, atol=_TOL)


@requires_8_devices
@pytest.mark.usefixtures("cpu_emulation")
@pytest.mark.parametrize("scatter_results, keep_sp, defer", [
    (False, False, False),
    (False, False, True),
    (True, False, True),
    (True, True, False),
])
def test_output_sharding_and_defer_modes(scatter_results, keep_sp, defer):
    mesh = _make_mesh(attn_dp=2, model=4)
    x, gating, w1, w2, _, _ = _inputs(64, 256, 128, 16, dtype=_DTYPE)
    ref = _reference_moe(x, gating, w1, w2, 4)
    out = _run(mesh,
               x,
               gating,
               w1,
               w2,
               topk=4,
               scatter_results=scatter_results,
               keep_token_sharding=keep_sp,
               defer_all_reduce=defer)
    if defer and not scatter_results and not keep_sp:
        # Unreduced partial sum across all 8 EP shards, replicated shape [64, H].
        summed = np.sum([np.asarray(s.data) for s in out.addressable_shards],
                        axis=0)
        np.testing.assert_allclose(summed, ref, rtol=_TOL, atol=_TOL)
    else:
        np.testing.assert_allclose(out, ref, rtol=_TOL, atol=_TOL)


@requires_8_devices
@pytest.mark.usefixtures("cpu_emulation")
def test_capacity_drops_only_overflow():
    mesh = _make_mesh(model=8)
    x, gating, w1, w2, _, _ = _inputs(64, 256, 128, 16, dtype=_DTYPE)
    # Route every token to experts 0 and 1 (both on shard 0).
    gating = gating.at[:, :2].add(100.0)
    full = np.asarray(_run(mesh, x, gating, w1, w2, topk=2))
    np.testing.assert_allclose(full,
                               _reference_moe(x, gating, w1, w2, 2),
                               rtol=_TOL,
                               atol=_TOL)
    # Balanced load is 8 * 2 = 16 rows/shard; factor 2 keeps 32 of 128 rows on
    # shard 0, so expert 0 gets 32 tokens and expert 1 gets 0 (all rows finite).
    capped = np.asarray(
        _run(mesh, x, gating, w1, w2, topk=2, capacity_factor=2.0))
    assert np.all(np.isfinite(capped))
    kept_mask = np.any(capped != 0, axis=1)
    assert kept_mask.sum() == 32
    # Verify dropped rows are exactly zero and kept rows have no NaNs.
    np.testing.assert_array_equal(capped[~kept_mask], 0.0)
    # With topk=1 and factor=2.0, capacity keeps 16 complete tokens whose
    # outputs must match the dropless run identically.
    full1 = np.asarray(_run(mesh, x, gating, w1, w2, topk=1))
    cap1 = np.asarray(
        _run(mesh, x, gating, w1, w2, topk=1, capacity_factor=2.0))
    kept1 = np.any(cap1 != 0, axis=1)
    assert kept1.sum() == 16
    np.testing.assert_allclose(cap1[kept1], full1[kept1], rtol=_TOL, atol=_TOL)
    np.testing.assert_array_equal(cap1[~kept1], 0.0)
