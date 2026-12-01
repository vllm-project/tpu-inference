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
"""Expert parallel MoE with ragged all to all token routing (MOE_RAGGED_A2A).

The GMM_EP path in fused_moe_gmm.py replicates every token on every expert
shard and builds all num_tokens * topk rows on each of them. Here every device
routes only its own share of the tokens and sends each expert shard just the
rows routed to it:

  1. Split: each attention data rank's tokens are replicated over the other
     expert parallel axes, so each device slices its share with no traffic.
  2. Route: top k on the local tokens, then a stable sort by expert.
  3. Plan: all gather the per expert row counts over the expert axes. Every
     device derives the same slice layout from them.
  4. Dispatch: one ragged all to all. Each (destination, local expert) pair is
     one slice and slices land in expert major order, so the receive buffer is
     already grouped for gmm_v2.
  5. gmm_v2 twice on the local experts.
  6. Return: the reverse ragged all to all puts the results back in the
     sender's sorted order; unsort and sum the top k weighted rows.
  7. All gather over the split axes to rebuild the attention data layout.
"""

import math

import jax
from jax import numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
from tokamax._src.ops.gmm_v2.gmm_v2 import gmm_v2

from tpu_inference.layers.common.moe_router import select_experts
from tpu_inference.layers.common.quantization import quantize_tensor
from tpu_inference.layers.common.sharding import ShardingAxisName
from tpu_inference.logger import init_logger

logger = init_logger(__name__)

# Indirection so tests on backends without ragged_all_to_all can swap in an
# emulation.
_ragged_all_to_all = jax.lax.ragged_all_to_all

# Receive buffer rows are rounded up to this multiple.
_ROW_ALIGN = 16
# One full f8e4m3fn sublane tile (4 * 128 bytes = 128 float32 lanes), appended
# to each fp8 wire row so the per-row f32 scale rides in the same collective
# without padding in RaggedAllToAllExpander.
_FP8_SCALE_BYTES = 512


def _pack_fp8_rows(a: jax.Array) -> jax.Array:
    """Quantize [rows, width] to f8e4m3fn and append a 512-byte f32 scale tile."""
    q, scale = quantize_tensor(jnp.float8_e4m3fn, a, axis=-1)
    scale_tile = jax.lax.bitcast_convert_type(
        jnp.broadcast_to(scale[:, None], (a.shape[0], _FP8_SCALE_BYTES // 4)),
        jnp.float8_e4m3fn,
    ).reshape(a.shape[0], _FP8_SCALE_BYTES)
    return jnp.concatenate([q, scale_tile], axis=1)


def _unpack_fp8_rows(packed: jax.Array, width: int,
                     dtype: jnp.dtype) -> jax.Array:
    """Dequantize [rows, width + 512] produced by _pack_fp8_rows."""
    rows = packed.shape[0]
    q = packed[:, :width].astype(dtype)
    lanes = _FP8_SCALE_BYTES // 4
    if width % lanes == 0:
        scale_lanes = jax.lax.bitcast_convert_type(
            packed[:, width:width + _FP8_SCALE_BYTES].reshape(rows, lanes, 4),
            jnp.float32,
        ).astype(dtype)
        return (q.reshape(rows, -1, lanes) * scale_lanes[:, None, :]).reshape(
            rows, width)
    scale = jax.lax.bitcast_convert_type(
        packed[:, width:width + 4].reshape(rows, 1, 4),
        jnp.float32,
    ).astype(dtype)
    return q * scale


def _axes(spec) -> tuple[str, ...]:
    if spec is None:
        return ()
    return (spec, ) if isinstance(spec, str) else tuple(spec)


def _round_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m


def split_axes(mesh: Mesh) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(rank_axes, inner_axes) of the token layout.

    rank_axes shard the MoE input (attention data). inner_axes are the expert
    axes the input is replicated over; each device keeps 1/size of its rank's
    tokens along them. Size 1 axes are dropped.
    """
    rank = tuple(a for a in _axes(ShardingAxisName.ATTN_DATA)
                 if mesh.shape.get(a, 1) > 1)
    inner = tuple(a for a in _axes(ShardingAxisName.EXPERT)
                  if a not in rank and mesh.shape.get(a, 1) > 1)
    return rank, inner


def receive_capacity(tokens_per_device: int, num_shards: int, topk: int,
                     local_experts: int, capacity_factor: float) -> int:
    """Rows in each device's receive buffer.

    The dropless bound is every token of the expert group choosing
    min(topk, local_experts) experts on one shard. capacity_factor > 0 caps it
    at that multiple of the balanced load, tokens_per_device * topk.
    """
    bound = tokens_per_device * num_shards * min(topk, local_experts)
    if capacity_factor > 0:
        bound = min(bound,
                    math.ceil(capacity_factor * tokens_per_device * topk))
    return max(_ROW_ALIGN, _round_up(bound, _ROW_ALIGN))


def slice_plan(counts: jax.Array,
               capacity: int) -> tuple[jax.Array, jax.Array]:
    """Layout of the dispatch slices in every destination buffer.

    Args:
        counts: int32[num_shards, num_experts], rows each source shard routes
            to each expert. Expert e lives on shard e // local_experts.
        capacity: rows in each destination buffer.

    Returns:
        (start, size), each int32[dst, local_expert, src]. Slices are laid out
        in expert major order, then by source. Rows past capacity are dropped:
        size is clipped, so a source sends a prefix of its slice.
    """
    num_shards, num_experts = counts.shape
    local_experts = num_experts // num_shards
    c = counts.reshape(num_shards, num_shards,
                       local_experts).transpose(1, 2, 0)
    flat = c.reshape(num_shards, local_experts * num_shards)
    start = jnp.cumsum(flat, axis=1) - flat
    size = jnp.clip(jnp.minimum(flat, capacity - start), 0, None)
    shape = (num_shards, local_experts, num_shards)
    return start.reshape(shape), size.reshape(shape)


def _gmm(lhs, rhs, rhs_scale, rhs_bias, group_sizes, fuse_act=None):
    return gmm_v2(
        lhs=lhs,
        rhs=rhs,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        group_sizes=group_sizes,
        group_offset=jnp.zeros((), jnp.int32),
        # Rows past the received total are never read.
        zero_initialize=False,
        fuse_act=fuse_act,
        preferred_element_type=lhs.dtype,
    )


def _local_moe(x, gating_output, w1, w1_scale, w1_bias, w2, w2_scale, w2_bias,
               hash_topk_indices, score_bias, num_valid_tokens, *,
               topk, renormalize, scoring_fn, activation,
               rank_axes, inner_axes, ep_axes, inner_size, num_shards,
               capacity_factor, defer_all_reduce, fp8):
    """Per device body; see the module docstring for the steps."""
    tokens_per_rank, hidden = x.shape
    local_experts = w1.shape[0]
    padded_hidden = w1.shape[1]
    num_experts = gating_output.shape[1]
    dtype = x.dtype

    inner_idx = jax.lax.axis_index(inner_axes) if inner_axes else 0
    me = jax.lax.axis_index(ep_axes)
    assert num_experts == local_experts * num_shards

    # 1. Split this rank's tokens over the inner axes, padding to equal shares.
    t = -(-tokens_per_rank // inner_size)
    pad = t * inner_size - tokens_per_rank

    def mine(a):
        if pad:
            a = jnp.pad(a, ((0, pad), ) + ((0, 0), ) * (a.ndim - 1))
        return jax.lax.dynamic_slice_in_dim(a, inner_idx * t, t, axis=0)

    x = mine(x)
    if padded_hidden != hidden:
        x = jnp.pad(x, ((0, 0), (0, padded_hidden - hidden)))
    topk_weights, topk_indices = select_experts(
        mine(gating_output),
        topk,
        renormalize,
        scoring_fn,
        hash_based_topk_indices=(None if hash_topk_indices is None else
                                 mine(hash_topk_indices)),
        expert_score_correction_bias=score_bias)
    topk_weights = topk_weights.astype(jnp.float32)

    # Rows past the rank's tokens (and past num_valid_tokens) route nowhere:
    # expert id num_experts sorts last and counts toward no shard.
    local_row = inner_idx * t + jnp.arange(t)
    valid = local_row < tokens_per_rank
    if num_valid_tokens is not None:
        rank_idx = jax.lax.axis_index(rank_axes) if rank_axes else 0
        valid &= rank_idx * tokens_per_rank + local_row < num_valid_tokens
    topk_indices = jnp.where(valid[:, None], topk_indices, num_experts)
    topk_weights = jnp.where(valid[:, None], topk_weights, 0.0)

    # 2. Sort the local assignments by expert.
    flat_experts = topk_indices.reshape(-1)
    order = jnp.argsort(flat_experts, stable=True)
    x_wire = _pack_fp8_rows(x) if fp8 else x
    x_sorted = x_wire[order // topk]
    counts = jax.nn.one_hot(flat_experts, num_experts,
                            dtype=jnp.int32).sum(axis=0)

    # 3. Plan from every shard's counts.
    all_counts = jax.lax.all_gather(counts, ep_axes)  # [src, expert]
    capacity = receive_capacity(t, num_shards, topk, local_experts,
                                capacity_factor)
    start, size = slice_plan(all_counts, capacity)
    src_offsets = jnp.cumsum(all_counts, axis=1) - all_counts
    sent_start = start[:, :, me].reshape(-1)  # slot d * L + j
    sent_size = size[:, :, me].reshape(-1)
    recv_start = start[me].T.reshape(-1)  # slot s * L + j
    recv_size = size[me].T.reshape(-1)
    group_sizes = size[me].sum(axis=1)

    # 4. Dispatch.
    received = _ragged_all_to_all(
        x_sorted,
        jax.lax.empty((capacity, x_sorted.shape[1]), x_sorted.dtype),
        src_offsets[me],
        sent_size,
        sent_start,
        recv_size,
        axis_name=ep_axes)
    if fp8:
        received = _unpack_fp8_rows(received, padded_hidden, dtype)

    # 5. Experts.
    h = _gmm(received, w1, w1_scale, w1_bias, group_sizes, fuse_act=activation)
    h = h[:, :w2.shape[1]]
    y = _gmm(h, w2, w2_scale, w2_bias, group_sizes)

    # 6. Return to the senders' sorted order. Dropped rows stay zero.
    back_offsets = src_offsets.reshape(num_shards, num_shards,
                                       local_experts)[:, me, :].reshape(-1)
    inv_order = jnp.argsort(order)
    if fp8:
        y_packed = _pack_fp8_rows(y)
        back_packed = _ragged_all_to_all(
            y_packed,
            jnp.zeros((t * topk, y_packed.shape[1]), jnp.float8_e4m3fn),
            recv_start,
            recv_size,
            back_offsets,
            sent_size,
            axis_name=ep_axes)[inv_order]
        back_q = back_packed[:, :y.shape[1]].reshape(t, topk, y.shape[1])
        back_scale = jax.lax.bitcast_convert_type(
            back_packed[:, y.shape[1]:y.shape[1] + 4].reshape(t, topk, 4),
            jnp.float32,
        )
        out = jnp.einsum("tk,tkh->th", topk_weights * back_scale,
                         back_q.astype(jnp.float32)).astype(dtype)[:, :hidden]
    else:
        back = _ragged_all_to_all(
            y,
            jnp.zeros((t * topk, y.shape[1]), y.dtype),
            recv_start,
            recv_size,
            back_offsets,
            sent_size,
            axis_name=ep_axes)[inv_order].reshape(t, topk, -1)
        out = jnp.einsum("tk,tkh->th", topk_weights,
                         back.astype(jnp.float32)).astype(dtype)[:, :hidden]

    # 7. Rebuild this rank's rows.
    if not inner_axes:
        return out[:tokens_per_rank]
    if defer_all_reduce:
        # Partial sum: the caller sums it over the inner axes.
        full = jnp.zeros((t * inner_size, hidden), dtype)
        full = jax.lax.dynamic_update_slice_in_dim(full,
                                                   out,
                                                   inner_idx * t,
                                                   axis=0)
    else:
        full = jax.lax.all_gather(out, inner_axes, axis=0, tiled=True)
    return full[:tokens_per_rank]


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
    defer_all_reduce: bool = False,
    fp8: bool = False,
    hash_based_topk_indices: jax.Array | None = None,
    expert_score_correction_bias: jax.Array | None = None,
    num_valid_tokens: jax.Array | None = None,
) -> jax.Array:
    """Expert parallel MoE with ragged all to all dispatch and return.

    Takes and returns hidden states sharded over the attention data axes, like
    the GMM_EP path with scatter_results. With defer_all_reduce the output is
    a partial sum over the expert axes outside attention data.
    """
    rank_axes, inner_axes = split_axes(mesh)
    ep_axes = _axes(ShardingAxisName.EXPERT)
    inner_size = math.prod(mesh.shape[a] for a in inner_axes)
    num_shards = math.prod(mesh.shape[a] for a in ep_axes)
    logger.info_once(
        "MOE_RAGGED_A2A: tokens split over %s within each %s rank, ragged "
        "all to all over %s, capacity factor %s, wire dtype %s.", inner_axes,
        rank_axes, ep_axes, capacity_factor or "dropless",
        "fp8" if fp8 else hidden_states.dtype)

    token_spec = P(rank_axes or None)
    ep_spec = P(ep_axes)
    opt = lambda a, spec: None if a is None else spec
    in_specs = (
        token_spec,
        token_spec,
        ep_spec,
        opt(w1_scale, ep_spec),
        opt(w1_bias, ep_spec),
        ep_spec,
        opt(w2_scale, ep_spec),
        opt(w2_bias, ep_spec),
        opt(hash_based_topk_indices, token_spec),
        opt(expert_score_correction_bias, P()),
        opt(num_valid_tokens, P()),
    )

    def body(*args):
        return _local_moe(*args,
                          topk=topk,
                          renormalize=renormalize,
                          scoring_fn=scoring_fn,
                          activation=activation,
                          rank_axes=rank_axes,
                          inner_axes=inner_axes,
                          ep_axes=ep_axes,
                          inner_size=inner_size,
                          num_shards=num_shards,
                          capacity_factor=capacity_factor,
                          defer_all_reduce=defer_all_reduce,
                          fp8=fp8)

    return jax.shard_map(body,
                         mesh=mesh,
                         in_specs=in_specs,
                         out_specs=token_spec,
                         check_vma=False)(
                             hidden_states, gating_output, w1, w1_scale,
                             w1_bias, w2, w2_scale, w2_bias,
                             hash_based_topk_indices,
                             expert_score_correction_bias, num_valid_tokens)
