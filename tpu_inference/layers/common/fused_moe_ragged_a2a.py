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
"""Expert parallel MoE with `jax.lax.ragged_all_to_all` token routing.

Each device routes only its local token slice, exchanges per expert row counts,
dispatches routed rows directly into expert major order via `ragged_all_to_all`,
runs local `gmm_v2` projections, and returns outputs via the reverse collective.
"""

import math
from typing import NamedTuple, Protocol

import jax
from jax import numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
from tokamax._src.ops.gmm_v2.gmm_v2 import gmm_v2

from tpu_inference.layers.common.linear import _safe_calculate_tiling
from tpu_inference.layers.common.moe_router import select_experts
from tpu_inference.layers.common.quantization import quantize_tensor
from tpu_inference.layers.common.sharding import ShardingAxisName
from tpu_inference.layers.common.utils import as_axes
from tpu_inference.logger import init_logger
from tpu_inference.utils import align_to, get_mesh_shape_product

logger = init_logger(__name__)

# Matches TPU v7/v8 bf16 sublane tiling (16 rows) so gmm_v2 avoids an extra
# HBM pad copy on the receive buffer.
_ROW_ALIGN = 16
# Above 2,048 rows, the inverse permutation scatter costs more than two sorts.
_SINGLE_SORT_MAX_ROWS = 2048
# One 8 bit sublane tile (4 * 128 bytes = 128 f32 lanes) appended per row so
# scales ride in the same collective without tile padding in XLA.
_FP8_SCALE_LANES = 128
_FP8_SCALE_BYTES = _FP8_SCALE_LANES * 4


class _WireCodec(Protocol):
    """Encodes/decodes activation rows carried across `ragged_all_to_all`."""

    def pack(self, rows: jax.Array) -> jax.Array:
        ...

    def unpack(self, wire: jax.Array, width: int,
               dtype: jnp.dtype) -> jax.Array:
        ...

    def combine(
        self,
        wire: jax.Array,
        weights: jax.Array,
        width: int,
        hidden: int,
        t: int,
        topk: int,
        dtype: jnp.dtype,
        valid: jax.Array | None,
    ) -> jax.Array:
        ...


class _PassthroughWire:
    """Identity wire codec (no wire quantization)."""

    def pack(self, rows: jax.Array) -> jax.Array:
        return rows

    def unpack(self, wire: jax.Array, width: int,
               dtype: jnp.dtype) -> jax.Array:
        del width, dtype
        return wire

    def combine(
        self,
        wire: jax.Array,
        weights: jax.Array,
        width: int,
        hidden: int,
        t: int,
        topk: int,
        dtype: jnp.dtype,
        valid: jax.Array | None,
    ) -> jax.Array:
        back = wire.reshape(t, topk, width)
        if valid is not None:
            # Dropless return uses jax.lax.empty; mask invalid token rows so
            # 0.0 * NaN cannot leak from uninitialized HBM.
            back = jnp.where(valid[:, None, None], back, 0)
        return jnp.einsum(
            "tk,tkh->th",
            weights,
            back,
            preferred_element_type=jnp.float32,
        ).astype(dtype)[:, :hidden]


class _Fp8Wire:
    """FP8 wire codec carried as uint8 to avoid f8e4m3fn NaN canonicalization."""

    def pack(self, rows: jax.Array) -> jax.Array:
        q, scale = quantize_tensor(jnp.float8_e4m3fn, rows, axis=-1)
        # Carry bytes as uint8: f32 scale bytes can match f8e4m3fn NaNs
        # (0x7f/0xff), which fp8 ops may canonicalize and corrupt by 2x.
        q_u8 = jax.lax.bitcast_convert_type(q, jnp.uint8)
        pad = align_to(q_u8.shape[1], _FP8_SCALE_BYTES) - q_u8.shape[1]
        if pad:
            q_u8 = jnp.pad(q_u8, ((0, 0), (0, pad)))
        scale_u8 = jax.lax.bitcast_convert_type(scale.astype(jnp.float32),
                                                jnp.uint8)  # [rows, 4]
        scale_tile = jnp.broadcast_to(
            scale_u8[:, None, :],
            (rows.shape[0], _FP8_SCALE_LANES, 4),
        ).reshape(rows.shape[0], _FP8_SCALE_BYTES)
        return jnp.concatenate([q_u8, scale_tile], axis=1)

    def unpack(self, wire: jax.Array, width: int,
               dtype: jnp.dtype) -> jax.Array:
        rows = wire.shape[0]
        q_f32 = jax.lax.bitcast_convert_type(
            wire[:, :width], jnp.float8_e4m3fn).astype(jnp.float32)
        scale_bytes = wire[:, -_FP8_SCALE_BYTES:]
        # Keep the 128 lane tile aligned to avoid cross lane broadcast on TPU.
        if width % _FP8_SCALE_LANES == 0:
            scale_lanes = jax.lax.bitcast_convert_type(
                scale_bytes.reshape(rows, _FP8_SCALE_LANES, 4), jnp.float32)
            out = (q_f32.reshape(rows, -1, _FP8_SCALE_LANES) *
                   scale_lanes[:, None, :]).reshape(rows, width)
        else:
            scale = jax.lax.bitcast_convert_type(
                scale_bytes[:, :4].reshape(rows, 1, 4), jnp.float32)
            out = q_f32 * scale
        return out.astype(dtype)

    def combine(
        self,
        wire: jax.Array,
        weights: jax.Array,
        width: int,
        hidden: int,
        t: int,
        topk: int,
        dtype: jnp.dtype,
        valid: jax.Array | None,
    ) -> jax.Array:
        back_fp8 = jax.lax.bitcast_convert_type(wire[:, :width],
                                                jnp.float8_e4m3fn)
        scale_bytes = wire[:, -_FP8_SCALE_BYTES:]
        if width % _FP8_SCALE_LANES == 0:
            scale_lanes = jax.lax.bitcast_convert_type(
                scale_bytes.reshape(t, topk, _FP8_SCALE_LANES, 4), jnp.float32)
            back = back_fp8.reshape(t, topk, width // _FP8_SCALE_LANES,
                                    _FP8_SCALE_LANES)
            if valid is not None:
                scale_lanes = jnp.where(valid[:, None, None], scale_lanes, 0.0)
                back = jnp.where(valid[:, None, None, None], back,
                                 jnp.zeros((), jnp.float8_e4m3fn))
            # Direct lane-local multiply-reduce (avoids TpuDotStrengthReducer
            # inserting 3 HBM transposes for non-leading batch dim l=128).
            out = jnp.sum(
                (weights[:, :, None] * scale_lanes)[:, :, None, :] *
                back.astype(jnp.float32),
                axis=1,
            ).reshape(t, width)
        else:
            scale = jax.lax.bitcast_convert_type(
                scale_bytes[:, :4].reshape(t, topk, 4), jnp.float32)
            back = back_fp8.reshape(t, topk, width)
            if valid is not None:
                scale = jnp.where(valid[:, None], scale, 0.0)
                back = jnp.where(valid[:, None, None], back,
                                 jnp.zeros((), jnp.float8_e4m3fn))
            out = jnp.einsum(
                "tk,tkh->th",
                weights * scale,
                back,
                preferred_element_type=jnp.float32,
            )
        return out.astype(dtype)[:, :hidden]


class _RaggedPlan(NamedTuple):
    """Per shard dispatch and return offset metadata for `ragged_all_to_all`."""
    src_offsets: jax.Array
    sent_start: jax.Array
    sent_size: jax.Array
    recv_start: jax.Array
    recv_size: jax.Array
    back_offsets: jax.Array
    group_sizes: jax.Array


def _active_axes(mesh: Mesh, spec) -> tuple[str, ...]:
    return tuple(a for a in as_axes(spec) if mesh.shape.get(a, 1) > 1)


def split_axes(
    mesh: Mesh,
    keep_token_sharding: bool = False,
    scatter_results: bool = True,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(rank_axes, inner_axes)` for active (>1) token and split axes."""
    if keep_token_sharding:
        token_axes = ShardingAxisName.EXPERT_DATA
    elif scatter_results:
        token_axes = ShardingAxisName.ATTN_DATA
    else:
        token_axes = ShardingAxisName.MLP_DATA
    rank = _active_axes(mesh, token_axes)
    inner = tuple(a for a in _active_axes(mesh, ShardingAxisName.EXPERT)
                  if a not in rank)
    return rank, inner


def receive_capacity(
    tokens_per_device: int,
    num_shards: int,
    topk: int,
    local_experts: int,
    capacity_factor: float,
    *,
    distinct_experts: bool = True,
) -> int:
    """Per device receive buffer rows, aligned to `_ROW_ALIGN`.

    `capacity_factor <= 0` sizes for the dropless worst case. Positive values
    cap capacity at `ceil(capacity_factor * tokens_per_device * topk)`.
    """
    per_token = min(topk, local_experts) if distinct_experts else topk
    bound = tokens_per_device * num_shards * per_token
    if capacity_factor > 0:
        bound = min(bound,
                    math.ceil(capacity_factor * tokens_per_device * topk))
    return max(_ROW_ALIGN, align_to(bound, _ROW_ALIGN))


def slice_plan(counts: jax.Array,
               capacity: int) -> tuple[jax.Array, jax.Array]:
    """Compute expert major `(start, size)` receive offsets for every shard.

    Args:
        counts: `int32[num_shards, num_experts]` routed rows from each source
            shard to each global expert.
        capacity: rows in each destination receive buffer.

    Returns:
        `(start, size)`, each `int32[dst, local_expert, src]`, clipped at
        `capacity` with empty slices clamped to offset `0` so all offsets stay
        in bounds.
    """
    num_shards, num_experts = counts.shape
    local_experts = num_experts // num_shards
    c = counts.reshape(num_shards, num_shards,
                       local_experts).transpose(1, 2, 0)
    flat = c.reshape(num_shards, local_experts * num_shards)
    raw_start = jnp.cumsum(flat, axis=1) - flat
    size = jnp.clip(jnp.minimum(flat, capacity - raw_start), 0, None)
    start = jnp.where(size > 0, raw_start, 0)
    shape = (num_shards, local_experts, num_shards)
    return start.reshape(shape), size.reshape(shape)


def _build_ragged_plan(
    counts: jax.Array,
    capacity: int,
    me: jax.Array,
    ep_axes: tuple[str, ...],
    num_shards: int,
    local_experts: int,
) -> _RaggedPlan:
    all_counts = jax.lax.all_gather(counts, ep_axes)  # [src, expert]
    start, size = slice_plan(all_counts, capacity)
    raw_src = jnp.cumsum(all_counts, axis=1) - all_counts
    src_offsets = jnp.where(all_counts > 0, raw_src, 0)
    back_offsets = src_offsets.reshape(num_shards, num_shards,
                                       local_experts)[:, me, :].reshape(-1)
    return _RaggedPlan(
        src_offsets=src_offsets[me],
        sent_start=start[:, :, me].reshape(-1),
        sent_size=size[:, :, me].reshape(-1),
        recv_start=start[me].T.reshape(-1),
        recv_size=size[me].T.reshape(-1),
        back_offsets=back_offsets,
        group_sizes=size[me].sum(axis=1),
    )


def _sort_and_invert(
    flat_experts: jax.Array,
    num_experts: int,
) -> tuple[jax.Array, jax.Array]:
    """Stable argsort of `flat_experts` and its inverse permutation."""
    n = flat_experts.shape[0]
    if n == 0:
        empty = jnp.arange(0, dtype=jnp.int32)
        return empty, empty
    flat_bits = max(1, (n - 1).bit_length())
    # Max key is `num_experts` (padding sentinel); pack into int32 when small.
    if n <= _SINGLE_SORT_MAX_ROWS and num_experts.bit_length() + flat_bits < 31:
        pos = jnp.arange(n, dtype=jnp.int32)
        packed = jax.lax.sort(
            jnp.left_shift(flat_experts.astype(jnp.int32), flat_bits) | pos,
            is_stable=False,
        )
        order = jnp.bitwise_and(packed, (1 << flat_bits) - 1)
        inv_order = jax.lax.empty_like(pos).at[order].set(pos,
                                                          unique_indices=True)
        return order, inv_order
    order = jnp.argsort(flat_experts, stable=True)
    return order, jnp.argsort(order)


def _gmm(
    lhs: jax.Array,
    rhs: jax.Array,
    rhs_scale: jax.Array | None,
    rhs_bias: jax.Array | None,
    group_sizes: jax.Array,
    *,
    quantize_lhs: bool,
    fuse_act: str | None = None,
) -> jax.Array:
    return gmm_v2(
        lhs=lhs,
        rhs=rhs,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        group_sizes=group_sizes,
        group_offset=jnp.zeros((), jnp.int32),
        tile_info=_safe_calculate_tiling,
        # Rows past the received total are never read.
        zero_initialize=False,
        fuse_act=fuse_act,
        preferred_element_type=lhs.dtype,
        maybe_quantize_lhs=quantize_lhs,
    )


def fused_moe_ragged_a2a(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    gating_output: jax.Array,
    *,
    topk: int,
    renormalize: bool,
    mesh: Mesh,
    activation: str,
    scoring_fn: str,
    capacity_factor: float = 0.0,
    scatter_results: bool = True,
    defer_all_reduce: bool = False,
    keep_token_sharding: bool = False,
    quantize_lhs: bool = True,
    fp8: bool = False,
    hash_based_topk_indices: jax.Array | None = None,
    expert_score_correction_bias: jax.Array | None = None,
    num_valid_tokens: jax.Array | None = None,
) -> jax.Array:
    """Expert parallel MoE using `jax.lax.ragged_all_to_all` dispatch/return."""
    num_tokens, hidden = hidden_states.shape
    num_experts = gating_output.shape[1]
    if gating_output.shape != (num_tokens, num_experts):
        raise ValueError(
            f"gating_output shape {gating_output.shape} does not match "
            f"hidden_states rows {num_tokens}.")
    if keep_token_sharding and (num_tokens % get_mesh_shape_product(
            mesh, ShardingAxisName.EXPERT_DATA)):
        keep_token_sharding = False

    rank_axes, inner_axes = split_axes(
        mesh,
        keep_token_sharding=keep_token_sharding,
        scatter_results=scatter_results,
    )
    ep_axes = tuple(a for a in as_axes(ShardingAxisName.EXPERT)
                    if a in mesh.axis_names)
    inner_size = math.prod(mesh.shape[a] for a in inner_axes)
    num_shards = math.prod(mesh.shape[a] for a in ep_axes)
    if num_experts % num_shards != 0:
        raise ValueError(
            f"num_experts ({num_experts}) must be divisible by EP shards "
            f"({num_shards}).")
    local_experts = num_experts // num_shards
    # Match fused_moe_gmm._reduce_local_moe_output: only defer when output is
    # neither scattered over ATTN_DATA nor kept sharded over EXPERT_DATA.
    defer = defer_all_reduce and not keep_token_sharding and not scatter_results
    wire: _WireCodec = _Fp8Wire() if fp8 else _PassthroughWire()
    if fp8 and capacity_factor <= 0 and num_shards > 8:
        logger.warning_once(
            "MOE_RAGGED_A2A_FP8 with dropless capacity_factor=0 runs dense "
            "FP8 pack/unpack across the full worst case receive buffer; set a "
            "positive MOE_RAGGED_A2A_CAPACITY_FACTOR (e.g. 2.0) on large EP.")

    logger.info_once(
        "MOE_RAGGED_A2A: split=%s rank=%s ep=%s capacity_factor=%s wire=%s",
        inner_axes,
        rank_axes,
        ep_axes,
        capacity_factor or "dropless",
        "fp8" if fp8 else hidden_states.dtype,
    )

    def _local_moe(x, gating, w1_l, w1_s, w1_b, w2_l, w2_s, w2_b, hash_idx,
                   score_b, valid_tok):
        tokens_per_rank = x.shape[0]
        padded_hidden = w1_l.shape[1]
        dtype = x.dtype
        inner_idx = jax.lax.axis_index(inner_axes) if inner_axes else 0
        me = jax.lax.axis_index(ep_axes)

        t = -(-tokens_per_rank // inner_size)
        pad = t * inner_size - tokens_per_rank

        def take_local(a: jax.Array) -> jax.Array:
            if pad:
                a = jnp.pad(a, ((0, pad), ) + ((0, 0), ) * (a.ndim - 1))
            return jax.lax.dynamic_slice_in_dim(a, inner_idx * t, t, axis=0)

        x = take_local(x)
        if padded_hidden != hidden:
            x = jnp.pad(x, ((0, 0), (0, padded_hidden - hidden)))
        topk_weights, topk_indices = select_experts(
            take_local(gating),
            topk,
            renormalize,
            scoring_fn,
            hash_based_topk_indices=(None if hash_idx is None else
                                     take_local(hash_idx)),
            expert_score_correction_bias=score_b,
        )
        topk_weights = topk_weights.astype(jnp.float32)

        # Mask padding rows to sentinel `num_experts` so they sort last and
        # count toward no shard.
        local_row = inner_idx * t + jnp.arange(t)
        valid = local_row < tokens_per_rank
        if valid_tok is not None:
            rank_idx = jax.lax.axis_index(rank_axes) if rank_axes else 0
            valid &= rank_idx * tokens_per_rank + local_row < valid_tok
        topk_indices = jnp.where(valid[:, None], topk_indices, num_experts)
        topk_weights = jnp.where(valid[:, None], topk_weights, 0.0)

        flat_experts = topk_indices.reshape(-1)
        order, inv_order = _sort_and_invert(flat_experts, num_experts)
        x_sorted = wire.pack(x)[order // topk]
        counts = jax.nn.one_hot(flat_experts, num_experts,
                                dtype=jnp.int32).sum(axis=0)

        capacity = receive_capacity(
            t,
            num_shards,
            topk,
            local_experts,
            capacity_factor,
            distinct_experts=(hash_idx is None),
        )
        plan = _build_ragged_plan(counts, capacity, me, ep_axes, num_shards,
                                  local_experts)

        received_wire = jax.lax.ragged_all_to_all(
            x_sorted,
            jax.lax.empty((capacity, x_sorted.shape[1]), x_sorted.dtype),
            plan.src_offsets,
            plan.sent_size,
            plan.sent_start,
            plan.recv_size,
            axis_name=ep_axes,
        )
        received = wire.unpack(received_wire, padded_hidden, dtype)

        h = _gmm(received,
                 w1_l,
                 w1_s,
                 w1_b,
                 plan.group_sizes,
                 fuse_act=activation,
                 quantize_lhs=quantize_lhs)
        y = _gmm(h[:, :w2_l.shape[1]],
                 w2_l,
                 w2_s,
                 w2_b,
                 plan.group_sizes,
                 quantize_lhs=quantize_lhs)

        y_wire = wire.pack(y)
        dropless = capacity_factor <= 0
        # Dropless return writes every valid slot; capacity_factor > 0 leaves
        # dropped slots unwritten so the buffer must be zero initialized.
        return_buf = (jax.lax.empty((t * topk, y_wire.shape[1]), y_wire.dtype)
                      if dropless else jnp.zeros(
                          (t * topk, y_wire.shape[1]), y_wire.dtype))
        back_wire = jax.lax.ragged_all_to_all(
            y_wire,
            return_buf,
            plan.recv_start,
            plan.recv_size,
            plan.back_offsets,
            plan.sent_size,
            axis_name=ep_axes,
        )[inv_order]
        needs_mask = dropless and (pad > 0 or valid_tok is not None)
        out = wire.combine(back_wire, topk_weights, y.shape[1], hidden, t,
                           topk, dtype, valid if needs_mask else None)

        if not inner_axes:
            return out
        if defer:
            full = jnp.zeros((t * inner_size, hidden), dtype)
            full = jax.lax.dynamic_update_slice_in_dim(full,
                                                       out,
                                                       inner_idx * t,
                                                       axis=0)
        else:
            full = jax.lax.all_gather(out, inner_axes, axis=0, tiled=True)
        return full[:tokens_per_rank]

    token_spec = P(rank_axes or None)
    ep_spec = P(ep_axes)
    args = (
        hidden_states,
        gating_output,
        w1,
        w1_scale,
        w1_bias,
        w2,
        w2_scale,
        w2_bias,
        hash_based_topk_indices,
        expert_score_correction_bias,
        num_valid_tokens,
    )
    specs = (
        token_spec,
        token_spec,
        ep_spec,
        ep_spec,
        ep_spec,
        ep_spec,
        ep_spec,
        ep_spec,
        token_spec,
        P(),
        P(),
    )
    in_specs = tuple(None if a is None else s for a, s in zip(args, specs))
    return jax.shard_map(
        _local_moe,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=token_spec,
        check_vma=False,
    )(*args)
