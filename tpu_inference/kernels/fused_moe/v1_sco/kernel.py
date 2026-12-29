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
"""TPU-friendly Fused MoE v1 with SparseCore orchestration (v1 SCO).

Derived from tpu_inference/kernels/fused_moe/v1.
"""

import functools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax._src import dtypes
from jax.experimental import mosaic
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from . import tuned_block_sizes as sco_tuned_block_sizes

__all__ = [
    "fused_ep_moe",
    "get_dtype_packing",
    "sco_is_supported",
]

P = jax.sharding.PartitionSpec

cdiv = pl.cdiv
_ROUTE_TILE_WORDS = 128


def align_to(size: int, alignment: int) -> int:
    return cdiv(size, alignment) * alignment


def get_dtype_packing(dtype) -> int:
    bits = dtypes.itemsize_bits(dtype)
    return 32 // bits


def v1_token_tiles(local_tokens: int, token_packing: int, bt: int,
                   btc: int) -> tuple[int, int]:
    """Apply v1's small-bucket override to the tuning-table token tiles."""
    if local_tokens <= token_packing * 8:
        return local_tokens, local_tokens
    bt = min(local_tokens, bt)
    return bt, min(bt, btc)


def broadcast_minor(src, shape):
    if src.shape == shape:
        return src
    assert src.shape[:-1] == shape[:-1]
    assert src.shape[-1] % 128 == 0
    target_minor = align_to(shape[-1], src.shape[-1])
    # no-op concatenation.
    return jnp.concatenate([src for _ in range(target_minor // src.shape[-1])],
                           axis=-1)[..., :shape[-1]]


def apply_scoring_fn(scoring_fn: str, x: jax.Array) -> jax.Array:
    match scoring_fn:
        case "softmax":
            return jax.nn.softmax(x, axis=-1)
        case "sigmoid":
            # TODO: use jax.nn.sigmoid once mosaic lowering bug with bf16 input
            # is fixed.
            return 1 / (1 + jnp.exp(-x))
        case _:
            raise NotImplementedError(
                f"Unsupported scoring function: {scoring_fn}")


def _get_top_k(
    scores,
    top_k,
    num_experts,
    padded_top_k,
    *,
    renormalize_topk_logits: bool = True,
):
    assert scores.ndim == 2, scores.shape
    scores = scores.astype(jnp.float32)
    padded_k_shape = (scores.shape[0], padded_top_k)
    top_k_logits_lst = []
    t2e_routing = jnp.zeros(padded_k_shape, dtype=jnp.int32)
    iota = jax.lax.broadcasted_iota(jnp.int32, scores.shape, 1)
    padded_k_iota = jax.lax.broadcasted_iota(jnp.int32, padded_k_shape, 1)
    top_k_logits_sum = jnp.zeros(padded_k_shape, jnp.float32)

    for k_id in range(top_k):
        # TODO: return both top_k values and indices in Mosaic
        top_k_logits = jnp.broadcast_to(
            jnp.max(scores[:, :num_experts], axis=1, keepdims=True),
            padded_k_shape,
        ).astype(scores.dtype)
        top_k_logits_lst.append(top_k_logits)
        if renormalize_topk_logits:
            top_k_logits_sum += top_k_logits
        # TODO: support bf16 argmax in Mosaic
        top_k_indices = jnp.broadcast_to(
            jnp.argmax(scores[:, :num_experts], axis=1, keepdims=True),
            padded_k_shape,
        )
        t2e_routing = jnp.where(padded_k_iota == k_id, top_k_indices,
                                t2e_routing)
        if k_id != top_k - 1:
            mask = iota == broadcast_minor(top_k_indices, scores.shape)
            scores = jnp.where(mask, -jnp.inf, scores)

    if renormalize_topk_logits:
        for k_id in range(top_k):
            top_k_logits_lst[k_id] /= top_k_logits_sum
    return top_k_logits_lst, t2e_routing


class _RoutingPlan(NamedTuple):
    """Block-packed expert IDs and per-token FP32 combine weights."""

    expert_words: jax.Array
    weights: jax.Array


def _routing_word_layout(num_experts: int, top_k: int) -> tuple[int, int, int]:
    bits = max(1, (num_experts - 1).bit_length())
    lanes_per_word = min(top_k, 32 // bits)
    return bits, lanes_per_word, (top_k + lanes_per_word - 1) // lanes_per_word


def _fused_v1_routing(
    logits: jax.Array,
    top_k: int,
    block: int,
    *,
    renormalize_topk_logits: bool = True,
    scoring_fn: str = "softmax",
) -> _RoutingPlan:
    """Compute v1's scoring function, TPU top-k, and float32 route weights."""
    num_experts = logits.shape[1]
    padded_experts = align_to(num_experts, 128)
    padded_top_k = align_to(top_k, 128)
    bits, lanes_per_word, words = _routing_word_layout(num_experts, top_k)
    plan_words = align_to(words * block, _ROUTE_TILE_WORDS)
    if logits.dtype not in (jnp.bfloat16, jnp.float32):
        raise ValueError(
            f"Expected BF16 or FP32 routing logits, got {logits.dtype}.")
    if block <= 0 or logits.shape[0] % block:
        raise ValueError(
            f"Token count {logits.shape[0]} must divide into blocks of {block}."
        )

    def route_block(logits_ref, ids_ref, weights_ref):
        # Match the reference padding without materializing padded logits in HBM.
        logits_tile = logits_ref[...]
        if padded_experts != num_experts:
            logits_tile = jnp.pad(
                logits_tile,
                ((0, 0), (0, padded_experts - num_experts)),
                constant_values=-jnp.inf,
            )
        scores = apply_scoring_fn(scoring_fn, logits_tile)
        values, ids = _get_top_k(
            scores,
            top_k,
            num_experts,
            padded_top_k,
            renormalize_topk_logits=renormalize_topk_logits,
        )
        lanes = jnp.arange(padded_top_k)[None, :]
        weights = jnp.zeros((block, padded_top_k), jnp.float32)
        for slot, value in enumerate(values):
            weights = jnp.where(lanes == slot, value, weights)
        word_lanes = jnp.arange(words)[:, None]
        packed = jnp.zeros((words, block), jnp.int32)
        for slot in range(top_k):
            field = ids[:, slot] << ((slot % lanes_per_word) * bits)
            packed |= jnp.where(word_lanes == slot // lanes_per_word,
                                field[None, :], 0)
        # Keep each block in one flat tile-aligned span. A narrow rectangular
        # layout can reserve a whole TPU tile for every packed word in SMEM.
        ids_ref[0, 0] = jnp.pad(
            packed.reshape(words * block),
            ((0, plan_words - words * block), ),
        )
        weights_ref[...] = weights

    blocks = logits.shape[0] // block
    weight_spec = pl.BlockSpec((block, padded_top_k), lambda row: (row, 0))
    plan_spec = pl.BlockSpec((1, 1, plan_words), lambda row: (row, 0, 0))
    expert_words, weights = pl.pallas_call(
        route_block,
        grid=(blocks, ),
        in_specs=[pl.BlockSpec((block, num_experts), lambda row: (row, 0))],
        out_specs=[plan_spec, weight_spec],
        out_shape=(
            jax.ShapeDtypeStruct((blocks, 1, plan_words), jnp.int32),
            jax.ShapeDtypeStruct((logits.shape[0], padded_top_k), jnp.float32),
        ),
    )(logits)
    return _RoutingPlan(expert_words, weights)


def _prepare_routing_plan(
    mesh: jax.sharding.Mesh,
    logits: jax.Array,
    top_k: int,
    block: int,
    *,
    ep_axis_name: str,
    renormalize_topk_logits: bool = True,
    scoring_fn: str = "softmax",
) -> _RoutingPlan:
    """Return packed expert IDs and float32 combine weights for each token rank.

    Each rank's token count must be divisible by the effective v1 token
    block size.
    """
    spec = P(ep_axis_name)

    @jax.shard_map(
        mesh=mesh,
        in_specs=spec,
        out_specs=_RoutingPlan(spec, spec),
        check_vma=False,
    )
    def plan(local_logits):
        return _fused_v1_routing(
            local_logits,
            top_k,
            block,
            renormalize_topk_logits=renormalize_topk_logits,
            scoring_fn=scoring_fn,
        )

    return plan(logits)


def swigluoai(gate: jax.Array,
              up: jax.Array,
              *,
              alpha: float = 1.702,
              limit: float = 7.0) -> jax.Array:
    """Activation used in some models such as GPT-OSS."""
    gate = jnp.clip(gate, max=limit)
    up = jnp.clip(up, min=-limit, max=limit)
    glu = gate * jax.nn.sigmoid(alpha * gate)
    return (up + 1.0) * glu


def apply_act_fn(acc1, acc3, act_fn):
    if act_fn == "silu":
        return jax.nn.silu(acc1) * acc3
    elif act_fn == "gelu":
        return jax.nn.gelu(acc1) * acc3
    elif act_fn == "swigluoai":
        return swigluoai(acc1, acc3)
    else:
        raise NotImplementedError(f"Unsupported activation function: {act_fn}")


class _DispatchState(NamedTuple):
    """Core-owned buffers and credits shared by the persistent workers."""

    receive_vmem: jax.Ref
    receive_sem: jax.Ref
    requested: jax.Ref
    size_ready: jax.Ref
    expert_output: jax.Ref
    output_ready: jax.Ref
    output_free: jax.Ref
    combine: jax.Ref
    combine_recv: jax.Ref
    combine_free: jax.Ref
    tc_barrier: jax.Ref
    prepare_gate: jax.Ref | None
    plan_free: jax.Ref | None


class _ScvSharedState(NamedTuple):
    """External HBM plan handoffs and cross-core SC semaphores for SCV+SCS."""

    peer_words_shd: Any
    sc0_plan_shd: Any
    sc1_plan_shd: Any
    scv_counts_shd: Any
    scv_all_exp_shd: Any
    scv_per_e_shd: Any
    scv_sizes_shd: Any
    plan_recv: Any
    plan_send: Any
    plan_dma: Any
    scv_done: Any
    plan_free_sc: Any
    activation_send: Any
    result_send: Any
    sc_barrier: Any
    scv_start: Any
    scv_consumed: Any


class _ScalarSharedState(NamedTuple):
    """External HBM plan buffer and SC semaphores for scalar routing."""

    peer_plans: Any
    plan_recv: Any
    plan_send: Any
    plan_dma: Any
    activation_send: Any
    result_send: Any
    sc_barrier: Any


def _fused_ep_moe_kernel(
    # Input
    tokens_hbm,  # (local_num_tokens, t_packing, hidden_size // t_packing)
    w1_hbm,  # (local_num_experts, 2, hidden_size, intermediate_size)
    w2_hbm,  # (local_num_experts, intermediate_size, hidden_size)
    # The FP32 scale layout matches the public v1 weight interface.
    w1_scale_hbm,
    w2_scale_hbm,
    b1_hbm,  # None | F32(local_num_experts, 2, 1, intermediate_size)
    b2_hbm,  # None | F32(local_num_experts, 1, hidden_size)
    route_weights_hbm,  # (local_num_tokens, padded_top_k)
    # Output
    output_hbm,  # (local_num_tokens, hidden_size)
    # Scratch
    # Expert weight double buffering.
    b_gating_x2_vmem,  # Double-buffered routing weights.
    b_output_x2_vmem,  # <bt_sem_id> (2, bt, hidden_size)
    b_w1_x2_vmem,  # <bw_sem_id> (2, t_packing, bd1 // t_packing, bf)
    b_w3_x2_vmem,  # <bw_sem_id> (2, t_packing, bd1 // t_packing, bf)
    b_w2_x2_vmem,  # <bw_sem_id> (2, t_packing, bf, bd2 // t_packing)
    # Optional per-tile scales, indexed by the weight-buffer slot.
    b_w1_scale_x2_vmem,
    b_w3_scale_x2_vmem,
    b_w2_scale_x2_vmem,
    b_b1_x2_vmem,  # None | <bw_sem_id> (2, 1, bf)
    b_b3_x2_vmem,  # None | <bw_sem_id> (2, 1, bf)
    b_b2_x2_vmem,  # None | <bw_sem_id> (2, t_packing, 1, bd2 // t_packing)
    b_acc_vmem,  # F32(2, bt * num_devices, 1, bf)
    # Per-slot semaphores for routing, w1, w2, w3, and output.
    local_sems,
    *,
    top_k: int,
    ep_axis_name: str,
    act_fn: str,
    subc_quant_w1_sz: int | None = None,
    subc_quant_w2_sz: int | None = None,
    # Kernel tuning params.
    bt: int,  # Block size of local_num_tokens.
    bf: int,  # Block size of intermediate_size.
    bd1: int,  # Block size of hidden_size in w1.
    bd2: int,  # Block size of hidden_size in w2.
    btc: int,  # Compute size of block tokens for active expert.
    bfc: int,  # Compute size of block intermediate_size.
    bd1c: int,  # Compute size of block hidden_size.
    bd2c: int,  # Compute size of block hidden_size.
    combine_slots: int,
    sc_dispatch: _DispatchState,
):
    num_devices = lax.axis_size(ep_axis_name)
    local_num_tokens = tokens_hbm.shape[0]
    local_num_experts, intermediate_size, hidden_size = w2_hbm.shape
    t_dtype = tokens_hbm.dtype
    t_packing = get_dtype_packing(t_dtype)
    assert w1_hbm.dtype == w2_hbm.dtype

    assert bd1 % bd1c == 0
    assert bd2 % bd2c == 0
    assert bf % bfc == 0
    assert hidden_size % t_packing == 0
    assert bd1 % t_packing == 0
    assert bd2 % t_packing == 0
    assert bd1c % t_packing == 0
    assert bd2c % t_packing == 0

    h_per_t_packing = hidden_size // t_packing
    assert tokens_hbm.shape[-1] == h_per_t_packing
    bd1_per_t_packing = bd1 // t_packing
    bd2_per_t_packing = bd2 // t_packing
    bd1c_per_t_packing = bd1c // t_packing
    bd2c_per_t_packing = bd2c // t_packing

    if subc_quant_w1_sz is not None:
        if subc_quant_w1_sz < hidden_size:
            assert subc_quant_w1_sz % 256 == 0
            assert bd1c_per_t_packing == subc_quant_w1_sz
            assert bd1 % subc_quant_w1_sz == 0
            assert bd1_per_t_packing % subc_quant_w1_sz == 0
            assert h_per_t_packing % subc_quant_w1_sz == 0
        else:
            assert subc_quant_w1_sz == hidden_size

    if subc_quant_w2_sz is not None:
        if subc_quant_w2_sz < intermediate_size:
            assert subc_quant_w2_sz % 256 == 0
            assert bfc == subc_quant_w2_sz
            assert bf % subc_quant_w2_sz == 0
        else:
            assert subc_quant_w2_sz == intermediate_size

    num_bt = cdiv(local_num_tokens, bt)
    num_bf = cdiv(intermediate_size, bf)
    num_bd1 = cdiv(hidden_size, bd1)
    num_bd2 = cdiv(hidden_size, bd2)

    def sync_barrier():
        pl.semaphore_wait(sc_dispatch.tc_barrier, 1)

    def start_fetch_b_gating(bt_id, priority=0):
        is_valid = jnp.logical_and(0 <= bt_id, bt_id < num_bt)
        sz = pl.multiple_of(lax.select(is_valid, bt, 0), bt)
        bt_sem_id = (bt_id + 2) % 2
        b_gating_sem = local_sems.at[bt_sem_id, 0]
        pltpu.make_async_copy(
            src_ref=route_weights_hbm.at[pl.ds(bt_id * bt, sz)],
            dst_ref=b_gating_x2_vmem.at[bt_sem_id, pl.ds(0, sz)],
            sem=b_gating_sem,
        ).start(priority=priority)

    def wait_fetch_b_gating(bt_id):
        bt_sem_id = bt_id % 2
        b_gating_sem = local_sems.at[bt_sem_id, 0]
        pltpu.make_async_copy(
            src_ref=b_gating_x2_vmem.at[bt_sem_id],
            dst_ref=b_gating_x2_vmem.at[bt_sem_id],
            sem=b_gating_sem,
        ).wait()

    def request_expert_rows(bt_sem_id, local_e_id):
        # Every source may use a slot only after all destinations release it.
        for peer in range(num_devices):
            pl.semaphore_signal(
                sc_dispatch.requested.at[bt_sem_id, local_e_id],
                1,
                device_id={
                    ep_axis_name: peer,
                    "sc": 0
                },
            )

    def wait_expert_size(bt_sem_id, local_e_id):
        size_ready = sc_dispatch.size_ready.at[bt_sem_id, local_e_id]
        pl.semaphore_wait(size_ready, 1)
        size = pl.semaphore_read(size_ready)
        pl.semaphore_wait(size_ready, size)
        return size

    def wait_expert_rows(slot, size):
        wire = sc_dispatch.receive_vmem.at[slot, pl.ds(0, size)]
        recv = sc_dispatch.receive_sem.at[slot]
        pltpu.make_async_copy(
            wire,
            wire,
            recv,
        ).wait()
        # The wait drains the counter. Carry the post-wait value into the load
        # address so the first FFN read stays behind the cross-worker DMA.
        return (slot + pl.semaphore_read(recv)) % 2

    def start_fetch_bw1(local_e_id, bw1_sem_id, bf_id, bd1_id):
        for p in range(t_packing):
            offset = p * h_per_t_packing + bd1_id * bd1_per_t_packing
            pltpu.make_async_copy(
                src_ref=w1_hbm.at[
                    local_e_id,
                    0,
                    pl.ds(offset, bd1_per_t_packing),
                    pl.ds(bf_id * bf, bf),
                ],
                dst_ref=b_w1_x2_vmem.at[bw1_sem_id, p],
                sem=local_sems.at[bw1_sem_id, 1],
            ).start()
            if w1_scale_hbm is not None:
                assert subc_quant_w1_sz is not None
                pltpu.make_async_copy(
                    src_ref=w1_scale_hbm.at[
                        local_e_id,
                        0,
                        pl.ds(
                            offset // subc_quant_w1_sz,
                            cdiv(bd1_per_t_packing, subc_quant_w1_sz),
                        ),
                        pl.ds(0, 1),
                        pl.ds(bf_id * bf, bf),
                    ],
                    dst_ref=b_w1_scale_x2_vmem.at[bw1_sem_id, p],
                    sem=local_sems.at[bw1_sem_id, 1],
                ).start()
        if b1_hbm is not None and bd1_id == 0:
            pltpu.make_async_copy(
                src_ref=b1_hbm.at[local_e_id, 0,
                                  pl.ds(0, 1),
                                  pl.ds(bf_id * bf, bf)],
                dst_ref=b_b1_x2_vmem.at[bf_id % 2],
                sem=local_sems.at[bw1_sem_id, 1],
            ).start()

    def start_fetch_bw2(local_e_id, bw2_sem_id, bf_id, bd2_id):
        for p in range(t_packing):
            offset = p * h_per_t_packing + bd2_id * bd2_per_t_packing
            pltpu.make_async_copy(
                src_ref=w2_hbm.at[
                    local_e_id,
                    pl.ds(bf_id * bf, bf),
                    pl.ds(offset, bd2_per_t_packing),
                ],
                dst_ref=b_w2_x2_vmem.at[bw2_sem_id, p],
                sem=local_sems.at[bw2_sem_id, 2],
            ).start()
            if w2_scale_hbm is not None:
                assert subc_quant_w2_sz is not None
                pltpu.make_async_copy(
                    src_ref=w2_scale_hbm.at[
                        local_e_id,
                        pl.ds(
                            bf_id * bf //
                            subc_quant_w2_sz,  # 0 for per-channel quantization
                            cdiv(bf, subc_quant_w2_sz
                                 ),  # 1 for per-channel quantization
                        ),
                        pl.ds(0, 1),
                        pl.ds(offset, bd2_per_t_packing),
                    ],
                    dst_ref=b_w2_scale_x2_vmem.at[bw2_sem_id, p],
                    sem=local_sems.at[bw2_sem_id, 2],
                ).start()
            if b2_hbm is not None and bf_id == 0:
                pltpu.make_async_copy(
                    src_ref=b2_hbm.at[local_e_id,
                                      pl.ds(0, 1),
                                      pl.ds(offset, bd2_per_t_packing)],
                    dst_ref=b_b2_x2_vmem.at[bd2_id % 2, p],
                    sem=local_sems.at[bw2_sem_id, 2],
                ).start()

    def start_fetch_bw3(local_e_id, bw3_sem_id, bf_id, bd3_id):
        for p in range(t_packing):
            offset = p * h_per_t_packing + bd3_id * bd1_per_t_packing
            pltpu.make_async_copy(
                src_ref=w1_hbm.at[
                    local_e_id,
                    1,
                    pl.ds(offset, bd1_per_t_packing),
                    pl.ds(bf_id * bf, bf),
                ],
                dst_ref=b_w3_x2_vmem.at[bw3_sem_id, p],
                sem=local_sems.at[bw3_sem_id, 3],
            ).start()
            if w1_scale_hbm is not None:
                assert subc_quant_w1_sz is not None
                pltpu.make_async_copy(
                    src_ref=w1_scale_hbm.at[
                        local_e_id,
                        1,
                        pl.ds(
                            offset //
                            subc_quant_w1_sz,  # 0 for per-channel quantization
                            cdiv(bd1_per_t_packing, subc_quant_w1_sz
                                 ),  # 1 for per-channel quantization
                        ),
                        pl.ds(0, 1),
                        pl.ds(bf_id * bf, bf),
                    ],
                    dst_ref=b_w3_scale_x2_vmem.at[bw3_sem_id, p],
                    sem=local_sems.at[bw3_sem_id, 3],
                ).start()
        if b1_hbm is not None and bd3_id == 0:
            pltpu.make_async_copy(
                src_ref=b1_hbm.at[local_e_id, 1,
                                  pl.ds(0, 1),
                                  pl.ds(bf_id * bf, bf)],
                dst_ref=b_b3_x2_vmem.at[bf_id % 2],
                sem=local_sems.at[bw3_sem_id, 3],
            ).start()

    def wait_fetch_bw1(local_e_id, bw1_sem_id, bf_id, bd1_id):
        del local_e_id
        pltpu.make_async_copy(
            src_ref=b_w1_x2_vmem.at[bw1_sem_id],
            dst_ref=b_w1_x2_vmem.at[bw1_sem_id],
            sem=local_sems.at[bw1_sem_id, 1],
        ).wait()
        if w1_scale_hbm is not None:
            pltpu.make_async_copy(
                src_ref=b_w1_scale_x2_vmem.at[bw1_sem_id],
                dst_ref=b_w1_scale_x2_vmem.at[bw1_sem_id],
                sem=local_sems.at[bw1_sem_id, 1],
            ).wait()
        if b1_hbm is not None and bd1_id == 0:
            pltpu.make_async_copy(
                src_ref=b_b1_x2_vmem.at[bf_id % 2],
                dst_ref=b_b1_x2_vmem.at[bf_id % 2],
                sem=local_sems.at[bw1_sem_id, 1],
            ).wait()

    def wait_fetch_bw2(local_e_id, bw2_sem_id, bf_id, bd2_id):
        del local_e_id
        pltpu.make_async_copy(
            src_ref=b_w2_x2_vmem.at[bw2_sem_id],
            dst_ref=b_w2_x2_vmem.at[bw2_sem_id],
            sem=local_sems.at[bw2_sem_id, 2],
        ).wait()
        if w2_scale_hbm is not None:
            pltpu.make_async_copy(
                src_ref=b_w2_scale_x2_vmem.at[bw2_sem_id],
                dst_ref=b_w2_scale_x2_vmem.at[bw2_sem_id],
                sem=local_sems.at[bw2_sem_id, 2],
            ).wait()
        if b2_hbm is not None and bf_id == 0:
            pltpu.make_async_copy(
                src_ref=b_b2_x2_vmem.at[bd2_id % 2],
                dst_ref=b_b2_x2_vmem.at[bd2_id % 2],
                sem=local_sems.at[bw2_sem_id, 2],
            ).wait()

    def wait_fetch_bw3(local_e_id, bw3_sem_id, bf_id, bd3_id):
        del local_e_id
        pltpu.make_async_copy(
            src_ref=b_w3_x2_vmem.at[bw3_sem_id],
            dst_ref=b_w3_x2_vmem.at[bw3_sem_id],
            sem=local_sems.at[bw3_sem_id, 3],
        ).wait()
        if w1_scale_hbm is not None:
            pltpu.make_async_copy(
                src_ref=b_w3_scale_x2_vmem.at[bw3_sem_id],
                dst_ref=b_w3_scale_x2_vmem.at[bw3_sem_id],
                sem=local_sems.at[bw3_sem_id, 3],
            ).wait()
        if b1_hbm is not None and bd3_id == 0:
            pltpu.make_async_copy(
                src_ref=b_b3_x2_vmem.at[bf_id % 2],
                dst_ref=b_b3_x2_vmem.at[bf_id % 2],
                sem=local_sems.at[bw3_sem_id, 3],
            ).wait()

    def start_fetch_next_bw(local_e_id, bw_sem_id, bf_id, bd1_id, bd2_id):
        next_bd1_id = bd1_id + 1
        next_bd2_id = bd2_id + 1
        next_sem_id = (bw_sem_id + 1) % 2

        if bf_id >= num_bf:
            return
        if next_bd1_id < num_bd1:
            start_fetch_bw1(local_e_id, next_sem_id, bf_id, next_bd1_id)
            start_fetch_bw3(local_e_id, next_sem_id, bf_id, next_bd1_id)
        elif next_bd1_id == num_bd1:
            start_fetch_bw2(local_e_id, next_sem_id, bf_id, 0)
        elif next_bd2_id < num_bd2:
            start_fetch_bw2(local_e_id, next_sem_id, bf_id, next_bd2_id)
        elif next_bd2_id == num_bd2:
            start_fetch_next_bw(local_e_id, bw_sem_id, bf_id + 1, -1, -1)
        else:
            raise RuntimeError("Unreachable")

    def dynamic_ffn1(
        t_vmem,
        w1_vmem,
        w1_scale_vmem,
        b1_vmem,
        w3_vmem,
        w3_scale_vmem,
        b3_vmem,
        acc1_vmem,
        acc3_vmem,
        dyn_sz,
        should_init,
    ):
        assert t_vmem.shape == (bt * num_devices, t_packing, bd1 // t_packing)
        assert w1_vmem.shape == w3_vmem.shape == (t_packing, bd1_per_t_packing,
                                                  bf)
        assert acc1_vmem.shape == acc3_vmem.shape == (bt * num_devices, bf)
        assert bd1 % (t_packing * 128) == 0, (bd1, t_packing)
        assert bd1c % (t_packing * 128) == 0, (bd1c, t_packing)
        assert bd1_per_t_packing % bd1c_per_t_packing == 0
        if w1_scale_vmem is not None:
            assert w1_scale_vmem.shape == (
                t_packing,
                cdiv(bd1_per_t_packing, subc_quant_w1_sz),
                1,
                bf,
            )
            if subc_quant_w1_sz < hidden_size:
                assert bd1c_per_t_packing == subc_quant_w1_sz
        if w3_scale_vmem is not None:
            assert w3_scale_vmem.shape == (
                t_packing,
                cdiv(bd1_per_t_packing, subc_quant_w1_sz),
                1,
                bf,
            )
            if subc_quant_w1_sz < hidden_size:
                assert bd1c_per_t_packing == subc_quant_w1_sz

        num_loops = cdiv(dyn_sz, btc)

        def body(btc_id, _):
            for bd1c_id in range(cdiv(bd1, bd1c)):
                for p_id in range(t_packing):
                    t = t_vmem[
                        pl.ds(btc_id * btc, btc),
                        p_id,
                        pl.ds(bd1c_id *
                              bd1c_per_t_packing, bd1c_per_t_packing),
                    ]
                    for bfc_id in range(cdiv(bf, bfc)):
                        w_slices = (
                            p_id,
                            pl.ds(bd1c_id * bd1c_per_t_packing,
                                  bd1c_per_t_packing),
                            pl.ds(bfc_id * bfc, bfc),
                        )
                        w1 = w1_vmem[*w_slices]
                        acc1 = jnp.dot(t,
                                       w1,
                                       preferred_element_type=jnp.float32)

                        if w1_scale_vmem is not None:
                            w1_scale_slices = (
                                p_id,
                                (bd1c_id * bd1c_per_t_packing) //
                                subc_quant_w1_sz,
                                pl.ds(0, 1),
                                pl.ds(bfc_id * bfc, bfc),
                            )
                            # TODO: Use a stride-0 Mosaic load.
                            w1_scale = jnp.broadcast_to(
                                w1_scale_vmem[*w1_scale_slices], acc1.shape)
                            acc1 *= w1_scale

                        w3 = w3_vmem[*w_slices]

                        acc3 = jnp.dot(t,
                                       w3,
                                       preferred_element_type=jnp.float32)

                        if w3_scale_vmem is not None:
                            w3_scale_slices = (
                                p_id,
                                (bd1c_id * bd1c_per_t_packing) //
                                subc_quant_w1_sz,
                                pl.ds(0, 1),
                                pl.ds(bfc_id * bfc, bfc),
                            )
                            w3_scale = jnp.broadcast_to(
                                w3_scale_vmem[*w3_scale_slices], acc3.shape)
                            acc3 *= w3_scale

                        acc_slices = (pl.ds(btc_id * btc,
                                            btc), pl.ds(bfc_id * bfc, bfc))
                        if should_init and p_id == bd1c_id == 0:
                            if b1_vmem is not None:
                                b1_scale_slices = (
                                    pl.ds(0, 1),
                                    pl.ds(bfc_id * bfc, bfc),
                                )
                                b1 = jnp.broadcast_to(
                                    b1_vmem[*b1_scale_slices], acc1.shape)
                                acc1 += b1
                            if b3_vmem is not None:
                                b3_scale_slices = (
                                    pl.ds(0, 1),
                                    pl.ds(bfc_id * bfc, bfc),
                                )
                                b3 = jnp.broadcast_to(
                                    b3_vmem[*b3_scale_slices], acc1.shape)
                                acc3 += b3
                            acc1_vmem[*acc_slices] = acc1
                            acc3_vmem[*acc_slices] = acc3
                        else:
                            acc1_vmem[*acc_slices] += acc1
                            acc3_vmem[*acc_slices] += acc3

        lax.fori_loop(0, num_loops, body, None)

    def dynamic_ffn2(
        acc1_vmem,
        acc3_vmem,
        w2_vmem,
        w2_scale_vmem,
        b2_vmem,
        res_vmem,
        dyn_sz,
        should_init,
    ):
        assert res_vmem.shape == (bt * num_devices, t_packing,
                                  bd2_per_t_packing)
        assert w2_vmem.shape == (t_packing, bf, bd2_per_t_packing)
        assert acc1_vmem.shape == acc3_vmem.shape == (bt * num_devices, bf)
        assert bd2 % (t_packing * 128) == 0, (bd2, t_packing)
        assert bd2c % (t_packing * 128) == 0, (bd2c, t_packing)
        assert t_dtype in (jnp.float32, jnp.bfloat16)

        if w2_scale_vmem is not None:
            assert w2_scale_vmem.shape == (
                t_packing,
                cdiv(bf, subc_quant_w2_sz),
                1,
                bd2_per_t_packing,
            )
            if subc_quant_w2_sz < intermediate_size:
                assert bfc == subc_quant_w2_sz

        num_loops = cdiv(dyn_sz, btc)

        def body(btc_id, _):
            for bd2c_id in range(cdiv(bd2, bd2c)):
                for p_id in range(t_packing):
                    res = jnp.zeros((btc, bd2c_per_t_packing),
                                    dtype=jnp.float32)

                    if b2_vmem is not None and should_init:
                        b2_scale_slices = (
                            p_id,
                            pl.ds(0, 1),
                            pl.ds(bd2c_id * bd2c_per_t_packing,
                                  bd2c_per_t_packing),
                        )
                        b2 = jnp.broadcast_to(b2_vmem[*b2_scale_slices],
                                              res.shape)
                        res += b2

                    for bfc_id in range(cdiv(bf, bfc)):
                        acc_slices = (pl.ds(btc_id * btc,
                                            btc), pl.ds(bfc_id * bfc, bfc))
                        acc1 = acc1_vmem[*acc_slices]
                        acc3 = acc3_vmem[*acc_slices]
                        act = apply_act_fn(acc1, acc3, act_fn)
                        w2 = w2_vmem[
                            p_id,
                            pl.ds(bfc_id * bfc, bfc),
                            pl.ds(bd2c_id *
                                  bd2c_per_t_packing, bd2c_per_t_packing),
                        ]
                        acc = jnp.dot(act,
                                      w2,
                                      preferred_element_type=jnp.float32)
                        if w2_scale_vmem is not None:
                            w2_scale_slices = (
                                p_id,
                                (bfc_id * bfc) // subc_quant_w2_sz,
                                pl.ds(0, 1),
                                pl.ds(bd2c_id * bd2c_per_t_packing,
                                      bd2c_per_t_packing),
                            )
                            w2_scale = jnp.broadcast_to(
                                w2_scale_vmem[*w2_scale_slices], acc.shape)
                            acc *= w2_scale
                        res += acc
                    if t_packing == 2:
                        # Preserve v1's FP32-to-BF16 truncation before the
                        # partial results are accumulated in BF16.
                        bits = pltpu.bitcast(res, jnp.uint32) >> 16
                        res = pltpu.bitcast(bits.astype(jnp.uint16), t_dtype)
                    dest = res_vmem.at[
                        pl.ds(btc_id * btc, btc),
                        p_id,
                        pl.ds(bd2c_id *
                              bd2c_per_t_packing, bd2c_per_t_packing),
                    ]
                    if not should_init:
                        res = dest[...] + res
                    pltpu.store(dest, res)

        lax.fori_loop(0, num_loops, body, None)

    def expert_ffn(e_sem_id, input_slot, local_e_id, dyn_sz):
        bw_sem_id = 0
        receive_rows = sc_dispatch.receive_vmem.at[input_slot]
        expert_results = sc_dispatch.expert_output.at[e_sem_id]
        b_acc_vmem_2d = b_acc_vmem.reshape(2, bt * num_devices, bf)
        b_acc1_vmem = b_acc_vmem_2d.at[0]
        b_acc3_vmem = b_acc_vmem_2d.at[1]

        bd1_per_t_packing = bd1 // t_packing
        bd2_per_t_packing = bd2 // t_packing

        for bf_id in range(num_bf):
            for bd1_id in range(num_bd1):
                start_fetch_next_bw(local_e_id, bw_sem_id, bf_id, bd1_id, 0)
                w1_scale_vmem = (None if b_w1_scale_x2_vmem is None else
                                 b_w1_scale_x2_vmem.at[bw_sem_id])
                w3_scale_vmem = (None if b_w3_scale_x2_vmem is None else
                                 b_w3_scale_x2_vmem.at[bw_sem_id])
                b1_vmem = None if b_b1_x2_vmem is None else b_b1_x2_vmem.at[
                    bf_id % 2]
                b3_vmem = None if b_b3_x2_vmem is None else b_b3_x2_vmem.at[
                    bf_id % 2]
                wait_fetch_bw1(local_e_id, bw_sem_id, bf_id, bd1_id)
                wait_fetch_bw3(local_e_id, bw_sem_id, bf_id, bd1_id)

                dynamic_ffn1(
                    t_vmem=receive_rows.at[
                        ...,
                        pl.ds(bd1_id * bd1_per_t_packing, bd1_per_t_packing)],
                    w1_vmem=b_w1_x2_vmem.at[bw_sem_id],
                    w1_scale_vmem=w1_scale_vmem,
                    b1_vmem=b1_vmem,
                    w3_vmem=b_w3_x2_vmem.at[bw_sem_id],
                    w3_scale_vmem=w3_scale_vmem,
                    b3_vmem=b3_vmem,
                    acc1_vmem=b_acc1_vmem,
                    acc3_vmem=b_acc3_vmem,
                    dyn_sz=dyn_sz,
                    should_init=(bd1_id == 0),
                )
                bw_sem_id = (bw_sem_id + 1) % 2

            for bd2_id in range(num_bd2):
                start_fetch_next_bw(local_e_id, bw_sem_id, bf_id, num_bd1,
                                    bd2_id)
                wait_fetch_bw2(local_e_id, bw_sem_id, bf_id, bd2_id)
                w2_scale_vmem = (None if b_w2_scale_x2_vmem is None else
                                 b_w2_scale_x2_vmem.at[bw_sem_id])
                b2_vmem = None if b_b2_x2_vmem is None else b_b2_x2_vmem.at[
                    bd2_id % 2]
                dynamic_ffn2(
                    acc1_vmem=b_acc1_vmem,
                    acc3_vmem=b_acc3_vmem,
                    w2_vmem=b_w2_x2_vmem.at[bw_sem_id],
                    w2_scale_vmem=w2_scale_vmem,
                    b2_vmem=b2_vmem,
                    res_vmem=expert_results.at[
                        ...,
                        pl.ds(bd2_id * bd2_per_t_packing, bd2_per_t_packing)],
                    dyn_sz=dyn_sz,
                    should_init=(bf_id == 0),
                )
                bw_sem_id = (bw_sem_id + 1) % 2

    def bt_acc(combine_slot, top_k_weights):
        combine = sc_dispatch.combine.at[combine_slot]
        combine_recv = sc_dispatch.combine_recv.at[combine_slot]
        pltpu.make_async_copy(
            combine,
            combine,
            combine_recv,
        ).wait()

        drained = pl.semaphore_read(combine_recv)
        output = None
        for k in range(top_k):
            chunk = (k + drained) % top_k
            acc = combine[pl.ds(chunk * bt, bt)].reshape(bt, hidden_size)
            acc *= broadcast_minor(top_k_weights[k], acc.shape)
            output = acc if output is None else output + acc
        assert output is not None
        return output.astype(output_hbm.dtype)

    def start_send_bo(bt_id, priority=0):
        bt_sem_id = bt_id % 2
        b_output_sem = local_sems.at[bt_sem_id, 4]
        pltpu.make_async_copy(
            src_ref=b_output_x2_vmem.at[bt_sem_id],
            dst_ref=output_hbm.at[pl.ds(bt_id * bt, bt)],
            sem=b_output_sem,
        ).start(priority=priority)

    def wait_send_bo(bt_id):
        is_valid = jnp.logical_and(0 <= bt_id, bt_id < num_bt)
        sz = pl.multiple_of(lax.select(is_valid, bt, 0), bt)
        bt_sem_id = (bt_id + 2) % 2
        b_output_sem = local_sems.at[bt_sem_id, 4]
        pltpu.make_async_copy(
            src_ref=output_hbm.at[pl.ds(0, sz)],
            dst_ref=output_hbm.at[pl.ds(0, sz)],
            sem=b_output_sem,
        ).wait()

    sync_barrier()
    start_fetch_b_gating(bt_id=0)

    def run_per_bt(bt_id, e_sem_id):
        next_bt_id = bt_id + 1

        @pl.when(next_bt_id < num_bt)
        def release_next_plan():
            if sc_dispatch.prepare_gate is not None:
                for sc in range(2):
                    pl.semaphore_signal(
                        sc_dispatch.prepare_gate.at[next_bt_id],
                        1,
                        device_id={"sc": sc},
                    )

        bt_sem_id = bt_id % 2
        start_fetch_b_gating(next_bt_id)
        wait_fetch_b_gating(bt_id)

        weights = b_gating_x2_vmem[bt_sem_id]
        top_k_weights = [
            jnp.broadcast_to(weights[:, k:k + 1], weights.shape)
            for k in range(top_k)
        ]

        request_expert_rows(bt_sem_id, 0)

        def run_per_expert(local_e_id, slot):
            next_slot = 1 - slot
            size = wait_expert_size(bt_sem_id, local_e_id)

            @pl.when(size > 0)
            def start_expert_weights():
                start_fetch_bw1(local_e_id, bw1_sem_id=0, bf_id=0, bd1_id=0)
                start_fetch_bw3(local_e_id, bw3_sem_id=0, bf_id=0, bd3_id=0)

            @pl.when(local_e_id + 1 < local_num_experts)
            def request_next():
                request_expert_rows(bt_sem_id, local_e_id + 1)

            @pl.when(local_e_id >= 2)
            def wait_for_output_slot():
                pl.semaphore_wait(
                    sc_dispatch.output_free.at[slot],
                    1,
                )

            @pl.when(size > 0)
            def compute_expert():
                input_slot = wait_expert_rows(slot, size)
                expert_ffn(slot, input_slot, local_e_id, size)

            # SparseCore retires every slot, including experts with no rows.
            pl.semaphore_signal(
                sc_dispatch.output_ready.at[slot],
                1,
                device_id={"sc": 1},
            )
            return next_slot

        next_slot = lax.fori_loop(0,
                                  local_num_experts,
                                  run_per_expert,
                                  e_sem_id,
                                  unroll=False)
        combine_slot = 0 if combine_slots == 1 else bt_sem_id
        output = bt_acc(combine_slot, top_k_weights)

        @pl.when(bt_id + combine_slots < num_bt)
        def release_combine():
            for peer in range(num_devices):
                pl.semaphore_signal(
                    sc_dispatch.combine_free.at[combine_slot],
                    1,
                    device_id={
                        ep_axis_name: peer,
                        "sc": 1
                    },
                )

        pl.semaphore_wait(
            sc_dispatch.output_free.at[1 - next_slot],
            1,
        )
        if local_num_experts > 1:
            pl.semaphore_wait(
                sc_dispatch.output_free.at[next_slot],
                1,
            )

        wait_send_bo(bt_id=bt_id - 2)
        b_output_x2_vmem[bt_sem_id] = output
        start_send_bo(bt_id)
        return next_slot

    lax.fori_loop(0, num_bt, run_per_bt, 0, unroll=False)
    wait_send_bo(bt_id=num_bt - 2)
    wait_send_bo(bt_id=num_bt - 1)


def sco_is_supported(
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    t_packing: int,
    w_packing: int,
    ep_size: int,
    local_num_tokens: int,
    tiles: tuple[int, ...] | None = None,
    *,
    vmem_capacity_bytes: int | None = None,
    safety_margin_bytes: int = sco_tuned_block_sizes.
    DEFAULT_SAFETY_MARGIN_BYTES,
    subc_quant_w1_sz: int | None = None,
    subc_quant_w2_sz: int | None = None,
    has_scales: bool = False,
    has_bias: bool = False,
) -> bool:
    """Return True if SparseCore hardware, tile alignment, and VMEM support SCO."""
    try:
        sc_info = plsc.get_sparse_core_info()
    except Exception:
        return False
    if sc_info.num_cores < 2:
        return False
    if local_num_tokens <= 0 or ep_size <= 0:
        return False

    if vmem_capacity_bytes is None:
        try:
            vmem_capacity_bytes = pltpu.get_tpu_info().vmem_capacity_bytes
        except Exception:
            return False

    num_tokens = local_num_tokens * ep_size
    explicit_tiles = tiles
    if explicit_tiles is None:
        tiles = sco_tuned_block_sizes.get_sco_block_sizes(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            top_k=top_k,
            t_packing=t_packing,
            w_packing=w_packing,
            num_tokens=num_tokens,
            ep_size=ep_size,
            vmem_capacity_bytes=vmem_capacity_bytes,
            safety_margin_bytes=safety_margin_bytes,
            subc_quant_w1_sz=subc_quant_w1_sz,
            subc_quant_w2_sz=subc_quant_w2_sz,
            has_scales=has_scales,
            has_bias=has_bias,
        )

    bt, bf, bd1, bd2, btc, *_ = tiles
    bt, _ = v1_token_tiles(local_num_tokens, t_packing, bt, btc)
    if (local_num_tokens % t_packing != 0 or bt % t_packing != 0
            or local_num_tokens % bt != 0):
        return False

    if ep_size * bt * top_k > 512:
        num_subcores = getattr(sc_info, "num_subcores", 0)
        num_lanes = getattr(sc_info, "num_lanes", 0)
        if num_subcores < 16 or num_lanes <= 0 or bt % num_lanes != 0:
            return False

    if explicit_tiles is not None:
        aligned_hidden = align_to(hidden_size, 256)
        used = sco_tuned_block_sizes.estimate_sco_tc_vmem_bytes(
            hidden_size=aligned_hidden,
            top_k=top_k,
            t_packing=t_packing,
            w_packing=w_packing,
            ep_size=ep_size,
            bt=bt,
            bf=bf,
            bd1=bd1,
            bd2=bd2,
            subc_quant_w1_sz=subc_quant_w1_sz,
            subc_quant_w2_sz=subc_quant_w2_sz,
            has_scales=has_scales,
            has_bias=has_bias,
        )
        shared_bytes = sco_tuned_block_sizes.estimate_sco_shared_vmem_bytes(
            hidden_size=aligned_hidden,
            top_k=top_k,
            t_packing=t_packing,
            ep_size=ep_size,
            bt=bt,
            combine_slots=1,
        )
        sc_words = sco_tuned_block_sizes.estimate_sco_sc_smem_words(
            num_experts=num_experts,
            top_k=top_k,
            ep_size=ep_size,
            bt=bt,
        )
        return (used <= max(1, vmem_capacity_bytes - safety_margin_bytes)
                and shared_bytes
                <= sco_tuned_block_sizes.DEFAULT_SHARED_VMEM_BUDGET_BYTES
                and sc_words <= sco_tuned_block_sizes.DEFAULT_SC_SMEM_WORDS)

    return sco_tuned_block_sizes.sco_fits_vmem(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        top_k=top_k,
        t_packing=t_packing,
        w_packing=w_packing,
        num_tokens=num_tokens,
        ep_size=ep_size,
        vmem_capacity_bytes=vmem_capacity_bytes,
        safety_margin_bytes=safety_margin_bytes,
        subc_quant_w1_sz=subc_quant_w1_sz,
        subc_quant_w2_sz=subc_quant_w2_sz,
        has_scales=has_scales,
        has_bias=has_bias,
    )


def build_dispatch_call(
    kernel,
    *,
    out_shape,
    bt,
    top_k,
    axis,
    vectorize_routing=False,
    combine_slots=2,
    inbox_spec,
    scratch_types,
    compiler_params,
    name,
):
    """Build persistent workers with direct activation and result transfers."""
    tc = pltpu.TensorCoreMesh(axis_name="tc", num_cores=1)
    scalar = plsc.ScalarSubcoreMesh(axis_name="sc", num_cores=2)
    dma = pltpu.SemaphoreType.DMA
    regular = pltpu.SemaphoreType.REGULAR
    route_count = bt * top_k

    if vectorize_routing:
        sc_info = plsc.get_sparse_core_info()
        num_subcores = sc_info.num_subcores
        num_lanes = sc_info.num_lanes
        vector = plsc.VectorSubcoreMesh(
            core_axis_name="sc",
            subcore_axis_name="subcore",
            num_cores=2,
            num_subcores=num_subcores,
        )

    def _sc_plan_worker(
        *,
        expert_words,
        shared,
        sc_shared: _ScvSharedState,
    ):
        peer_words_shd = sc_shared.peer_words_shd
        sc0_plan_shd = sc_shared.sc0_plan_shd
        sc1_plan_shd = sc_shared.sc1_plan_shd
        scv_start = sc_shared.scv_start
        scv_consumed = sc_shared.scv_consumed
        scv_done = sc_shared.scv_done

        sc_id = lax.axis_index("sc")
        subcore_id = lax.axis_index("subcore")
        scv_counts_shd = sc_shared.scv_counts_shd
        scv_all_exp_shd = sc_shared.scv_all_exp_shd.at[sc_id]
        scv_per_e_shd = sc_shared.scv_per_e_shd.at[sc_id]
        scv_sizes_shd = sc_shared.scv_sizes_shd.at[sc_id]
        num_blocks = expert_words.shape[0]
        rank_count = lax.axis_size(axis)
        rank = lax.axis_index(axis)
        local_experts = shared.size_ready.shape[1]
        expert_count = rank_count * local_experts
        base_e = rank * local_experts
        all_routes_n = rank_count * route_count
        max_incoming = rank_count * bt * min(top_k, local_experts)
        bits, lanes, word_count = _routing_word_layout(expert_count, top_k)
        mask = (1 << bits) - 1
        plan_words = expert_words.shape[-1]
        sc0_len = 2 * expert_count + route_count + local_experts
        sc0_words = align_to(sc0_len, _ROUTE_TILE_WORDS)
        sc1_len = 2 * local_experts + max_incoming
        sc1_words = align_to(sc1_len, _ROUTE_TILE_WORDS)
        counts_words = align_to(expert_count, num_lanes) + num_lanes
        per_e_rows = max(local_experts, num_subcores)
        per_e_cols = max(rank_count * bt, route_count)
        p_off = 0
        oe_off = expert_count
        ot_off = 2 * expert_count
        inc_off = 2 * expert_count + route_count
        ret_off = 2 * local_experts
        is_pow2_k = (top_k & (top_k - 1)) == 0
        tok_shift = top_k.bit_length() - 1
        per_sc = cdiv(expert_count, num_subcores)
        iota16 = jnp.arange(num_lanes, dtype=jnp.int32)
        zero16 = jnp.zeros((num_lanes, ), dtype=jnp.int32)

        v_words = jax.empty_ref(
            jax.ShapeDtypeStruct((plan_words, ), jnp.int32),
            pltpu.VMEM,
        )
        v_hist = jax.empty_ref(
            jax.ShapeDtypeStruct((counts_words, ), jnp.int32),
            pltpu.VMEM,
        )
        v_exp = jax.empty_ref(
            jax.ShapeDtypeStruct((all_routes_n, ), jnp.int32),
            pltpu.VMEM,
        )
        v_compact = jax.empty_ref(
            jax.ShapeDtypeStruct((per_e_cols + num_lanes, ), jnp.int32),
            pltpu.VMEM,
        )
        v_plan = jax.empty_ref(
            jax.ShapeDtypeStruct((max(sc0_words, sc1_words) + num_lanes, ),
                                 jnp.int32),
            pltpu.VMEM,
        )
        v_sizes = jax.empty_ref(
            jax.ShapeDtypeStruct((per_e_rows, num_lanes), jnp.int32),
            pltpu.VMEM,
        )
        v_counts_all = jax.empty_ref(
            jax.ShapeDtypeStruct((rank_count, counts_words), jnp.int32),
            pltpu.VMEM,
        )
        v_tmp16 = jax.empty_ref(
            jax.ShapeDtypeStruct((num_lanes, ), jnp.int32),
            pltpu.VMEM,
        )
        v_off = jax.empty_ref(
            jax.ShapeDtypeStruct((num_lanes, ), jnp.int32),
            pltpu.VMEM,
        )

        def append_slice_to_plan(src_len, dst_cur):

            def cond_fn(st):
                return st[0] < src_len

            def body_fn(st):
                j, cur = st
                rem = jnp.minimum(num_lanes, src_len - j)
                chunk = v_exp[pl.ds(j, num_lanes)]
                plsc.store_compressed(
                    v_plan.at[pl.ds(cur, num_lanes)],
                    chunk,
                    mask=(iota16 < rem),
                )
                return j + num_lanes, cur + rem

            _, final_cur = lax.while_loop(cond_fn, body_fn,
                                          (jnp.int32(0), dst_cur))
            return final_cur

        # TODO(jasontxfei): Switch back to `plsc.cumsum` (and
        # `plsc.all_reduce_population_count` below) once Mosaic-SC's
        # `InferVectorLayoutPass` (required in mixed TC+SC `pl.kernel`)
        # supports `xir.scan` and `xir.all_reduce`.
        def _vec_cumsum(x):
            acc = x
            stride = 1
            while stride < num_lanes:
                v_tmp16[pl.ds(0, num_lanes)] = acc
                shifted = plsc.load_gather(
                    v_tmp16,
                    [jnp.maximum(iota16 - stride, jnp.int32(0))],
                    mask=(iota16 >= stride),
                )
                acc = acc + jnp.where(iota16 >= stride, shifted, zero16)
                stride *= 2
            return acc

        def vec_block(block_id, _):
            block_slot = block_id % 2

            @pl.when(subcore_id == 0)
            def _wait_start():
                pl.semaphore_wait(scv_start.at[block_slot], 1)

            plsc.subcore_barrier()

            @pl.when((block_id >= 2) & (subcore_id == 0))
            def _wait_consumed():
                pl.semaphore_wait(scv_consumed.at[block_slot], 1)

            plsc.subcore_barrier()

            @pl.when(sc_id == 0)
            def _run_sc0_vec():

                def _hist_rank(r_idx):
                    pltpu.sync_copy(peer_words_shd.at[block_slot, r_idx, 0],
                                    v_words)
                    for c in range(0, counts_words, num_lanes):
                        v_hist[pl.ds(c, num_lanes)] = zero16
                    for t_base in range(0, bt, num_lanes):
                        tok_vec = t_base + iota16
                        for w in range(word_count):
                            w_vec = v_words[pl.ds(w * bt + t_base, num_lanes)]
                            for s in range(lanes):
                                k = w * lanes + s
                                if k >= top_k:
                                    continue
                                e = ((w_vec >> (s * bits))
                                     & mask) if s > 0 else (w_vec & mask)
                                cnt, umask = plsc.scan_count(e)
                                plsc.addupdate_scatter(v_hist, [e],
                                                       cnt,
                                                       mask=umask)

                                @pl.when(r_idx == rank)
                                def _store_local_exp(e=e, k=k):
                                    plsc.store_scatter(v_exp,
                                                       [tok_vec * top_k + k],
                                                       e)

                    pltpu.sync_copy(v_hist, scv_counts_shd.at[r_idx])

                    @pl.when(r_idx == rank)
                    def _push_local_exp():
                        pltpu.sync_copy(
                            v_exp.at[pl.ds(0, route_count)],
                            scv_all_exp_shd.at[pl.ds(0, route_count)],
                        )

                for r_base in range(0, rank_count, num_subcores):
                    r_idx = r_base + subcore_id
                    if r_base + num_subcores <= rank_count:
                        _hist_rank(r_idx)
                    else:

                        @pl.when(r_idx < rank_count)
                        def _do_hist(r_idx=r_idx):
                            _hist_rank(r_idx)

                plsc.subcore_barrier()

                pltpu.sync_copy(
                    scv_all_exp_shd.at[pl.ds(0, route_count)],
                    v_exp.at[pl.ds(0, route_count)],
                )
                e_lo = subcore_id * per_sc
                e_hi = jnp.minimum(expert_count, e_lo + per_sc)

                v_off[pl.ds(0, num_lanes)] = zero16

                def sc0_e_body(e, off):

                    def chunk_body(i_chunk, cur_off):
                        i = i_chunk * num_lanes
                        m = v_exp[pl.ds(i, num_lanes)] == e
                        pair_vec = iota16 + i
                        tok_vec = ((pair_vec >> tok_shift) if is_pow2_k else
                                   (pair_vec // top_k))
                        plsc.store_compressed(
                            v_compact.at[pl.ds(cur_off, num_lanes)],
                            tok_vec,
                            mask=m,
                        )
                        cnt, umask = plsc.scan_count(zero16, mask=m)
                        plsc.addupdate_scatter(v_off, [zero16],
                                               cnt,
                                               mask=umask)
                        return v_off[pl.ds(0, num_lanes)][0]

                    return lax.fori_loop(0,
                                         route_count // num_lanes,
                                         chunk_body,
                                         off,
                                         unroll=False)

                final_off = lax.fori_loop(e_lo,
                                          e_hi,
                                          sc0_e_body,
                                          jnp.int32(0),
                                          unroll=False)
                pltpu.sync_copy(
                    v_compact.at[pl.ds(0, per_e_cols)],
                    scv_per_e_shd.at[subcore_id,
                                     pl.ds(0, per_e_cols)],
                )
                v_tmp16[pl.ds(0, num_lanes)] = lax.broadcast(
                    final_off, (num_lanes, ))
                pltpu.sync_copy(v_tmp16, scv_sizes_shd.at[subcore_id])

                plsc.subcore_barrier()

                @pl.when(subcore_id == 0)
                def _pack_sc0_plan():
                    pltpu.sync_copy(scv_counts_shd, v_counts_all)
                    pltpu.sync_copy(scv_sizes_shd, v_sizes)
                    out_carry = jnp.int32(0)
                    for c in range(0, counts_words, num_lanes):
                        pref = zero16
                        tot = zero16
                        lc = zero16
                        for r in range(rank_count):
                            row = v_counts_all[r, pl.ds(c, num_lanes)]
                            tot = tot + row
                            pref = jnp.where(r < rank, pref + row, pref)
                            lc = jnp.where(r == rank, row, lc)
                        if c < expert_count:
                            v_plan[pl.ds(p_off + c, num_lanes)] = pref
                            oe_local = _vec_cumsum(lc)
                            v_plan[pl.ds(oe_off + c,
                                         num_lanes)] = (oe_local + out_carry)
                            out_carry = out_carry + oe_local[num_lanes - 1]
                        v_hist[pl.ds(c, num_lanes)] = tot

                    for c in range(0, local_experts, num_lanes):
                        v_plan[pl.ds(inc_off + c, num_lanes)] = v_hist[pl.ds(
                            base_e + c, num_lanes)]

                    cur = jnp.int32(ot_off)
                    for s in range(num_subcores):
                        sz = v_sizes[s, pl.ds(0, num_lanes)][0]
                        pltpu.sync_copy(
                            scv_per_e_shd.at[s, pl.ds(0, per_e_cols)],
                            v_exp.at[pl.ds(0, per_e_cols)],
                        )
                        cur = append_slice_to_plan(sz, cur)

                    pltpu.sync_copy(
                        v_plan.at[pl.ds(0, sc0_words)],
                        sc0_plan_shd.at[block_slot, 0],
                    )
                    pl.semaphore_signal(
                        scv_done.at[block_slot],
                        1,
                        device_id={"sc": 0},
                    )

            @pl.when(sc_id == 1)
            def _run_sc1_vec():

                def _unpack_peer(r_idx):
                    pltpu.sync_copy(peer_words_shd.at[block_slot, r_idx, 0],
                                    v_words)
                    for t_base in range(0, bt, num_lanes):
                        tok_vec = t_base + iota16
                        for w in range(word_count):
                            w_vec = v_words[pl.ds(w * bt + t_base, num_lanes)]
                            for s in range(lanes):
                                k = w * lanes + s
                                if k >= top_k:
                                    continue
                                e = ((w_vec >> (s * bits))
                                     & mask) if s > 0 else (w_vec & mask)
                                plsc.store_scatter(v_exp,
                                                   [tok_vec * top_k + k], e)

                    pltpu.sync_copy(
                        v_exp.at[pl.ds(0, route_count)],
                        scv_all_exp_shd.at[pl.ds(r_idx * route_count,
                                                 route_count)],
                    )

                for r_base in range(0, rank_count, num_subcores):
                    r_idx = r_base + subcore_id
                    if r_base + num_subcores <= rank_count:
                        _unpack_peer(r_idx)
                    else:

                        @pl.when(r_idx < rank_count)
                        def _do_unpack(r_idx=r_idx):
                            _unpack_peer(r_idx)

                plsc.subcore_barrier()

                pltpu.sync_copy(scv_all_exp_shd, v_exp)

                def extract_le(le):
                    target_e = base_e + le
                    v_off[pl.ds(0, num_lanes)] = zero16

                    def ret_chunk(i_chunk, cur_off):
                        i = i_chunk * num_lanes
                        m = v_exp[pl.ds(i, num_lanes)] == target_e
                        plsc.store_compressed(
                            v_compact.at[pl.ds(cur_off, num_lanes)],
                            iota16 + i,
                            mask=m,
                        )
                        cnt, umask = plsc.scan_count(zero16, mask=m)
                        plsc.addupdate_scatter(v_off, [zero16],
                                               cnt,
                                               mask=umask)
                        return v_off[pl.ds(0, num_lanes)][0]

                    cnt = lax.fori_loop(0,
                                        all_routes_n // num_lanes,
                                        ret_chunk,
                                        jnp.int32(0),
                                        unroll=False)
                    pltpu.sync_copy(
                        v_compact.at[pl.ds(0, per_e_cols)],
                        scv_per_e_shd.at[le, pl.ds(0, per_e_cols)],
                    )
                    v_tmp16[pl.ds(0, num_lanes)] = lax.broadcast(
                        cnt, (num_lanes, ))
                    pltpu.sync_copy(v_tmp16, scv_sizes_shd.at[le])

                for le_base in range(0, local_experts, num_subcores):
                    le_idx = le_base + subcore_id
                    if le_base + num_subcores <= local_experts:
                        extract_le(le_idx)
                    else:

                        @pl.when(le_idx < local_experts)
                        def _do_le(le_idx=le_idx):
                            extract_le(le_idx)

                plsc.subcore_barrier()

                @pl.when(subcore_id == 0)
                def _pack_sc1_plan():
                    pltpu.sync_copy(scv_sizes_shd, v_sizes)
                    acc = jnp.int32(0)
                    sz_mask = iota16 == 0
                    for le in range(local_experts):
                        sz_vec = v_sizes[le, pl.ds(0, num_lanes)]
                        sz = sz_vec[0]
                        acc = acc + sz
                        plsc.store_compressed(
                            v_plan.at[pl.ds(le, num_lanes)],
                            sz_vec,
                            mask=sz_mask,
                        )
                        plsc.store_compressed(
                            v_plan.at[pl.ds(local_experts + le, num_lanes)],
                            lax.broadcast(acc, (num_lanes, )),
                            mask=sz_mask,
                        )

                    cur = jnp.int32(ret_off)
                    for le in range(local_experts):
                        sz = v_sizes[le, pl.ds(0, num_lanes)][0]
                        pltpu.sync_copy(
                            scv_per_e_shd.at[le, pl.ds(0, per_e_cols)],
                            v_exp.at[pl.ds(0, per_e_cols)],
                        )
                        cur = append_slice_to_plan(sz, cur)

                    pltpu.sync_copy(
                        v_plan.at[pl.ds(0, sc1_words)],
                        sc1_plan_shd.at[block_slot, 0],
                    )
                    pl.semaphore_signal(
                        scv_done.at[block_slot],
                        1,
                        device_id={"sc": 1},
                    )

        lax.fori_loop(0, num_blocks, vec_block, None, unroll=False)

    def vector_plan_worker(inputs, plans, shared, sc_shared: _ScvSharedState,
                           output):
        del inputs, output
        _sc_plan_worker(
            expert_words=plans,
            shared=shared,
            sc_shared=sc_shared,
        )

    def dispatch_worker(inputs, plans, shared, sc_shared, output):
        del output
        tokens = inputs[0]
        if vectorize_routing:
            peer_words_shd = sc_shared.peer_words_shd
            sc0_plan_shd = sc_shared.sc0_plan_shd
            sc1_plan_shd = sc_shared.sc1_plan_shd
            plan_recv = sc_shared.plan_recv
            plan_send = sc_shared.plan_send
            plan_dma = sc_shared.plan_dma
            scv_done = sc_shared.scv_done
            plan_free_sc = sc_shared.plan_free_sc
            activation_send = sc_shared.activation_send
            result_send = sc_shared.result_send
            sc_barrier = sc_shared.sc_barrier
            scv_start = sc_shared.scv_start
            scv_consumed = sc_shared.scv_consumed
            num_blocks = plans.shape[0]
            local_experts = shared.size_ready.shape[1]
            rank_count = lax.axis_size(axis)
            rank = lax.axis_index(axis)
            expert_count = rank_count * local_experts
            max_incoming = rank_count * bt * min(top_k, local_experts)
            sc0_words = align_to(
                2 * expert_count + route_count + local_experts,
                _ROUTE_TILE_WORDS,
            )
            sc1_words = align_to(
                2 * local_experts + max_incoming,
                _ROUTE_TILE_WORDS,
            )
            sc0_smem = jax.empty_ref(
                jax.ShapeDtypeStruct((1, sc0_words), jnp.int32),
                pltpu.SMEM,
            )
            sc1_smem = jax.empty_ref(
                jax.ShapeDtypeStruct((1, sc1_words), jnp.int32),
                pltpu.SMEM,
            )
            p_off = 0
            oe_off = expert_count
            ot_off = 2 * expert_count
            inc_off = 2 * expert_count + route_count
            ret_off = 2 * local_experts
        else:
            peer_plans = sc_shared.peer_plans
            plan_recv = sc_shared.plan_recv
            plan_send = sc_shared.plan_send
            plan_dma = sc_shared.plan_dma
            activation_send = sc_shared.activation_send
            result_send = sc_shared.result_send
            sc_barrier = sc_shared.sc_barrier
            num_blocks = plans.shape[0]
            rank_count = lax.axis_size(axis)
            rank = lax.axis_index(axis)
            local_experts = shared.size_ready.shape[1]
            expert_count = rank_count * local_experts
            bits, lanes, _ = _routing_word_layout(expert_count, top_k)
            mask = (1 << bits) - 1
            peer_plans_smem = jax.empty_ref(
                jax.ShapeDtypeStruct(peer_plans.shape[1:], jnp.int32),
                pltpu.SMEM,
            )
            prefixes = jax.empty_ref(
                jax.ShapeDtypeStruct((expert_count, ), jnp.int32),
                pltpu.SMEM,
            )
            outgoing_ends = jax.empty_ref(
                jax.ShapeDtypeStruct((expert_count, ), jnp.int32),
                pltpu.SMEM,
            )
            outgoing_tokens = jax.empty_ref(
                jax.ShapeDtypeStruct((route_count, ), jnp.int32),
                pltpu.SMEM,
            )
            incoming_ends = jax.empty_ref(
                jax.ShapeDtypeStruct((local_experts, ), jnp.int32),
                pltpu.SMEM,
            )
            incoming_sizes = jax.empty_ref(
                jax.ShapeDtypeStruct((local_experts, ), jnp.int32),
                pltpu.SMEM,
            )
            return_addresses = jax.empty_ref(
                jax.ShapeDtypeStruct(
                    (rank_count * bt * min(top_k, local_experts), ),
                    jnp.int32),
                pltpu.SMEM,
            )

        sc_id = lax.axis_index("sc")

        @pl.when(sc_id == 0)
        def _entry_barrier():
            barrier = pltpu.get_barrier_semaphore()
            for peer in range(rank_count):
                pl.semaphore_signal(barrier, 1, device_id={axis: peer})
            pl.semaphore_wait(barrier, rank_count)
            for sc in range(2):
                pl.semaphore_signal(sc_barrier, 1, device_id={"sc": sc})
            pl.semaphore_signal(shared.tc_barrier, 1, device_id={"tc": 0})

        pl.semaphore_wait(sc_barrier, 1)

        def start_peer_words(block_id, sc):
            block_slot = block_id % 2

            @pl.when(block_id >= 2)
            def _wait_plan_slot():
                pl.semaphore_wait(
                    plan_free_sc.at[block_slot],
                    rank_count,
                )

            for step in range(rank_count):
                peer = (rank + step) % rank_count
                pltpu.make_async_remote_copy(
                    plans.at[block_id],
                    peer_words_shd.at[block_slot, rank],
                    plan_send,
                    plan_recv.at[block_slot],
                    device_id={
                        axis: peer,
                        "sc": sc
                    },
                ).start()
            for step in range(rank_count):
                peer = (rank + step) % rank_count
                pltpu.make_async_remote_copy(
                    plans.at[block_id],
                    peer_words_shd.at[block_slot, rank],
                    plan_send,
                    plan_recv.at[block_slot],
                    device_id={
                        axis: peer,
                        "sc": sc
                    },
                ).wait_send()

        def prepare_scv_plan(block_id, sc):
            block_slot = block_id % 2
            all_peers = peer_words_shd.at[block_slot]
            pltpu.make_async_copy(
                all_peers,
                all_peers,
                plan_recv.at[block_slot],
            ).wait()
            pl.semaphore_signal(
                scv_start.at[block_slot],
                1,
                device_id={
                    "sc": sc,
                    "subcore": 0
                },
            )
            pl.semaphore_wait(
                scv_done.at[block_slot],
                1,
            )

            @pl.when(block_id + 2 < num_blocks)
            def _release_peer_words_slot():
                for peer in range(rank_count):
                    pl.semaphore_signal(
                        plan_free_sc.at[block_slot],
                        1,
                        device_id={
                            axis: peer,
                            "sc": sc
                        },
                    )

            if sc == 0:
                pltpu.async_copy(
                    sc0_plan_shd.at[block_slot],
                    sc0_smem,
                    plan_dma.at[block_slot],
                ).wait()
            else:
                pltpu.async_copy(
                    sc1_plan_shd.at[block_slot],
                    sc1_smem,
                    plan_dma.at[block_slot],
                ).wait()

            @pl.when(block_id + 2 < num_blocks)
            def _release_scv_plan_slot():
                pl.semaphore_signal(
                    scv_consumed.at[block_slot],
                    1,
                    device_id={
                        "sc": sc,
                        "subcore": 0
                    },
                )

            @pl.when(block_id + 1 < num_blocks)
            def _prefetch_next_words():
                start_peer_words(block_id + 1, sc)

        if not vectorize_routing:

            def plan_transfer(block_id, peer, sc):
                slot = block_id % 2
                return pltpu.make_async_remote_copy(
                    plans.at[block_id],
                    peer_plans.at[slot, rank],
                    plan_send,
                    plan_recv.at[slot],
                    device_id={
                        axis: peer,
                        "sc": sc
                    },
                )

            def start_plan(block_id, sc):

                @pl.when(block_id > 0)
                def wait_for_next_plan():
                    pl.semaphore_wait(shared.prepare_gate.at[block_id], 1)

                @pl.when(block_id >= 2)
                def wait_for_plan_slot():
                    pl.semaphore_wait(shared.plan_free.at[block_id % 2],
                                      rank_count)

                for step in range(rank_count):
                    plan_transfer(block_id, (rank + step) % rank_count,
                                  sc).start()

            def prepare(block_id, sc, *, for_returns):
                plan_slot = block_id % 2
                for step in range(rank_count):
                    plan_transfer(block_id, (rank + step) % rank_count,
                                  sc).wait_send()
                all_peers = peer_plans.at[plan_slot]
                received = plan_recv.at[plan_slot]
                pltpu.make_async_copy(all_peers, all_peers, received).wait()
                pltpu.async_copy(all_peers, peer_plans_smem, plan_dma).wait()

                @pl.when(block_id + 1 < num_blocks)
                def prefetch_next_plan():
                    # The TC grants the alternate slot after all ranks retire the
                    # previous block. It is free while this block is being routed.
                    start_plan(block_id + 1, sc)

                def selected_expert(peer, pair):
                    k = pair % top_k
                    word = peer_plans_smem[peer, 0,
                                           (k // lanes) * bt + pair // top_k]
                    return (word >> ((k % lanes) * bits)) & mask

                def clear_expert(expert, _):
                    prefixes[expert] = jnp.int32(0)
                    outgoing_ends[expert] = jnp.int32(0)

                def clear_local(expert, _):
                    incoming_sizes[expert] = jnp.int32(0)

                if not for_returns:
                    lax.fori_loop(0,
                                  expert_count,
                                  clear_expert,
                                  None,
                                  unroll=False)
                lax.fori_loop(0,
                              local_experts,
                              clear_local,
                              None,
                              unroll=False)

                def count_routes(index, _):
                    peer, pair = index // route_count, index % route_count
                    expert = selected_expert(peer, pair)

                    if not for_returns:

                        @pl.when(peer < rank)
                        def add_prefix():
                            prefixes[expert] += 1

                        @pl.when(peer == rank)
                        def count_outgoing():
                            outgoing_ends[expert] += 1

                    @pl.when(expert // local_experts == rank)
                    def count_incoming():
                        incoming_sizes[expert % local_experts] += 1

                all_routes = rank_count * route_count
                lax.fori_loop(0, all_routes, count_routes, None, unroll=False)

                def reserve_outgoing(expert, start):
                    count = outgoing_ends[expert]
                    outgoing_ends[expert] = start
                    return start + count

                def reserve_incoming(expert, start):
                    incoming_ends[expert] = start
                    return start + incoming_sizes[expert]

                if not for_returns:
                    lax.fori_loop(0,
                                  expert_count,
                                  reserve_outgoing,
                                  jnp.int32(0),
                                  unroll=False)
                else:
                    lax.fori_loop(0,
                                  local_experts,
                                  reserve_incoming,
                                  jnp.int32(0),
                                  unroll=False)

                def append_routes(index, _):
                    peer, pair = index // route_count, index % route_count
                    expert = selected_expert(peer, pair)

                    if not for_returns:

                        @pl.when(peer == rank)
                        def record_outgoing():
                            offset = outgoing_ends[expert]
                            outgoing_tokens[offset] = pair // top_k
                            outgoing_ends[expert] = offset + 1
                    else:

                        @pl.when(expert // local_experts == rank)
                        def record_return():
                            local = expert % local_experts
                            offset = incoming_ends[local]
                            # Rank-major order matches each expert's input prefixes.
                            return_addresses[offset] = index
                            incoming_ends[local] = offset + 1

                lax.fori_loop(0, all_routes, append_routes, None, unroll=False)

                if not for_returns:

                    def signal_size(expert, _):
                        pl.semaphore_signal(
                            shared.size_ready.at[plan_slot, expert],
                            incoming_sizes[expert] + 1,
                            device_id={"tc": 0},
                        )

                    lax.fori_loop(0,
                                  local_experts,
                                  signal_size,
                                  None,
                                  unroll=False)

                @pl.when(block_id + 2 < num_blocks)
                def release_plan_slot():
                    for peer in range(rank_count):
                        pl.semaphore_signal(
                            shared.plan_free.at[plan_slot],
                            1,
                            device_id={
                                axis: peer,
                                "sc": sc
                            },
                        )

        def drain_sends(src, dst, send_sem, dst_sem, rows):
            limit = min(src.shape[0], dst.shape[0])

            def drain(remaining):
                size = jnp.minimum(remaining, limit)
                pltpu.make_async_remote_copy(
                    src.at[pl.ds(0, size)],
                    dst.at[pl.ds(0, size)],
                    send_sem,
                    dst_sem,
                    device_id={
                        axis: rank,
                        "tc": 0
                    },
                ).wait_send()
                return remaining - size

            lax.while_loop(lambda remaining: remaining > 0, drain, rows)

        def start_inputs(block_id, expert, slot, prev_sent):
            block_slot = block_id % 2
            pl.semaphore_wait(shared.requested.at[block_slot, expert],
                              rank_count)
            dst = shared.receive_vmem.at[slot]
            recv = shared.receive_sem.at[slot]
            send_sem = activation_send.at[slot]
            drain_sends(tokens, dst, send_sem, recv, prev_sent)

            def get_oe(idx):
                return (sc0_smem[0, oe_off + idx]
                        if vectorize_routing else outgoing_ends[idx])

            def get_prefix(idx):
                return (sc0_smem[0, p_off +
                                 idx] if vectorize_routing else prefixes[idx])

            def get_token(idx):
                return (sc0_smem[0, ot_off + idx]
                        if vectorize_routing else outgoing_tokens[idx])

            def send_peer(peer, total):
                global_expert = peer * local_experts + expert
                before = get_oe(jnp.maximum(0, global_expert - 1))
                start = jnp.where(global_expert > 0, before, 0)
                count = get_oe(global_expert) - start
                dst_start = get_prefix(global_expert)

                def send_row(offset, _):
                    token = get_token(start + offset)
                    pltpu.async_remote_copy(
                        tokens.at[pl.ds(block_id * bt + token, 1)],
                        dst.at[pl.ds(dst_start + offset, 1)],
                        send_sem,
                        recv,
                        device_id={
                            axis: peer,
                            "tc": 0
                        },
                    )

                lax.fori_loop(0, count, send_row, None, unroll=False)
                return total + count

            return lax.fori_loop(0,
                                 rank_count,
                                 send_peer,
                                 jnp.int32(0),
                                 unroll=False)

        def enqueue_outputs(combine_slot, expert, slot):
            pl.semaphore_wait(shared.output_ready.at[slot], 1)
            rows = (sc1_smem[0, expert]
                    if vectorize_routing else incoming_sizes[expert])
            inc_end = (sc1_smem[0, local_experts + expert]
                       if vectorize_routing else incoming_ends[expert])
            start = inc_end - rows
            src = shared.expert_output.at[slot]
            dst = shared.combine.at[combine_slot]
            recv = shared.combine_recv.at[combine_slot]
            send_sem = result_send.at[slot]

            def send_row(row, _):
                address = (sc1_smem[0,
                                    ret_off + start + row] if vectorize_routing
                           else return_addresses[start + row])
                peer, pair = address // route_count, address % route_count
                token, k = pair // top_k, pair % top_k
                pltpu.async_remote_copy(
                    src.at[pl.ds(row, 1)],
                    dst.at[pl.ds(k * bt + token, 1)],
                    send_sem,
                    recv,
                    device_id={
                        axis: peer,
                        "tc": 0
                    },
                )

            lax.fori_loop(0, rows, send_row, None, unroll=False)
            return rows

        @pl.when(sc_id == 0)
        def run_sc0():

            def run_block(block_id, sent_carry):
                block_slot = block_id % 2
                if vectorize_routing:
                    prepare_scv_plan(block_id, 0)

                    def signal_size(expert, _):
                        pl.semaphore_signal(
                            shared.size_ready.at[block_slot, expert],
                            sc0_smem[0, inc_off + expert] + 1,
                            device_id={"tc": 0},
                        )

                    lax.fori_loop(0,
                                  local_experts,
                                  signal_size,
                                  None,
                                  unroll=False)
                else:
                    prepare(block_id, 0, for_returns=False)

                def expert_step(expert, carry):
                    sent_0, sent_1 = carry
                    slot = (block_id * local_experts + expert) % 2
                    prev_sent = lax.select(slot == 0, sent_0, sent_1)
                    sent = start_inputs(block_id, expert, slot, prev_sent)
                    return (
                        lax.select(slot == 0, sent, sent_0),
                        lax.select(slot == 1, sent, sent_1),
                    )

                return lax.fori_loop(0,
                                     local_experts,
                                     expert_step,
                                     sent_carry,
                                     unroll=False)

            if vectorize_routing:
                start_peer_words(0, 0)
            else:
                start_plan(0, 0)
            sent_0, sent_1 = lax.fori_loop(0,
                                           num_blocks,
                                           run_block,
                                           (jnp.int32(0), jnp.int32(0)),
                                           unroll=False)
            drain_sends(tokens, shared.receive_vmem.at[0],
                        activation_send.at[0], shared.receive_sem.at[0],
                        sent_0)
            drain_sends(tokens, shared.receive_vmem.at[1],
                        activation_send.at[1], shared.receive_sem.at[1],
                        sent_1)

        @pl.when(sc_id == 1)
        def run_sc1():

            def run_block(block_id, _):
                block_slot = block_id % 2
                if vectorize_routing:
                    prepare_scv_plan(block_id, 1)
                else:
                    prepare(block_id, 1, for_returns=True)

                combine_slot = 0 if combine_slots == 1 else block_slot

                @pl.when(block_id >= combine_slots)
                def wait_for_combine_slot():
                    pl.semaphore_wait(
                        shared.combine_free.at[combine_slot],
                        rank_count,
                    )

                combine_dst = shared.combine.at[combine_slot]
                combine_recv = shared.combine_recv.at[combine_slot]

                def expert_step(expert, prev_carry):
                    prev_0, prev_1 = prev_carry
                    slot = (block_id * local_experts + expert) % 2
                    rows = enqueue_outputs(combine_slot, expert, slot)
                    other = 1 - slot

                    @pl.when(expert > 0)
                    def drain_other():
                        other_rows = lax.select(other == 0, prev_0, prev_1)
                        drain_sends(shared.expert_output.at[other],
                                    combine_dst, result_send.at[other],
                                    combine_recv, other_rows)
                        pl.semaphore_signal(
                            shared.output_free.at[other],
                            1,
                            device_id={"tc": 0},
                        )

                    return (
                        lax.select(slot == 0, rows, jnp.int32(0)),
                        lax.select(slot == 1, rows, jnp.int32(0)),
                    )

                prev_0, prev_1 = lax.fori_loop(0,
                                               local_experts,
                                               expert_step,
                                               (jnp.int32(0), jnp.int32(0)),
                                               unroll=False)
                last_slot = ((block_id + 1) * local_experts - 1) % 2
                last_rows = lax.select(last_slot == 0, prev_0, prev_1)
                drain_sends(shared.expert_output.at[last_slot], combine_dst,
                            result_send.at[last_slot], combine_recv, last_rows)
                pl.semaphore_signal(
                    shared.output_free.at[last_slot],
                    1,
                    device_id={"tc": 0},
                )

            if vectorize_routing:
                start_peer_words(0, 1)
            else:
                start_plan(0, 1)
            lax.fori_loop(0, num_blocks, run_block, None, unroll=False)

    def compute_worker(inputs, plans, shared, sc_shared, output):
        del plans, sc_shared
        owned_scratch = tuple(
            None if s is None else jax.empty_ref(s.inner_aval, s.memory_space)
            for s in scratch_types)
        kernel(*inputs, output, *owned_scratch, sc_dispatch=shared)

    def run(tokens, w1, w2, w1_scale, w2_scale, b1, b2, routing_plan):
        blocks = tokens.shape[0] // bt
        local_experts = w1.shape[0]
        ranks = inbox_spec.shape[1] // bt
        expert_count = local_experts * ranks
        inputs = (tokens, w1, w2, w1_scale, w2_scale, b1, b2,
                  routing_plan.weights)

        def tc_vmem(spec):
            return jax.empty_ref(
                jax.ShapeDtypeStruct(spec.shape, spec.dtype),
                pltpu.VMEM @ tc,
            )

        def sem(kind, shape, mesh):
            return pl.empty_ref_like(kind(shape) @ mesh)

        combine_spec = pltpu.VMEM(
            (combine_slots, route_count, *inbox_spec.shape[2:]), tokens.dtype)
        shared = _DispatchState(
            receive_vmem=tc_vmem(inbox_spec),
            receive_sem=sem(dma, (2, ), tc),
            requested=sem(regular, (2, local_experts), scalar),
            size_ready=sem(regular, (2, local_experts), tc),
            expert_output=tc_vmem(inbox_spec),
            output_ready=sem(regular, (2, ), scalar),
            output_free=sem(regular, (2, ), tc),
            combine=tc_vmem(combine_spec),
            combine_recv=sem(dma, (combine_slots, ), tc),
            combine_free=sem(regular, (combine_slots, ), scalar),
            tc_barrier=sem(regular, (), tc),
            prepare_gate=(None if vectorize_routing else sem(
                regular, (blocks, ), scalar)),
            plan_free=(None if vectorize_routing else sem(
                regular, (2, ), scalar)),
        )
        if vectorize_routing:
            plan_words = routing_plan.expert_words.shape[-1]
            sc0_len = 2 * expert_count + route_count + local_experts
            sc0_words = align_to(sc0_len, _ROUTE_TILE_WORDS)
            max_incoming = ranks * bt * min(top_k, local_experts)
            sc1_len = 2 * local_experts + max_incoming
            sc1_words = align_to(sc1_len, _ROUTE_TILE_WORDS)
            counts_words = align_to(expert_count, num_lanes) + num_lanes
            all_routes_n = ranks * route_count
            per_e_rows = max(local_experts, num_subcores)
            per_e_cols = max(ranks * bt, route_count)
            # TODO(jasontxfei): Move the SCV/SCS shared plan/scratch buffers
            # back from HBM to `pltpu.VMEM_SHARED` once mixed TC+SC MPMD
            # supports `VMEM_SHARED` external refs and inner `memref.alloca`.
            sc_shared = _ScvSharedState(
                peer_words_shd=jax.empty_ref(
                    jax.ShapeDtypeStruct((2, ranks, 1, plan_words), jnp.int32),
                    pltpu.HBM,
                ),
                sc0_plan_shd=jax.empty_ref(
                    jax.ShapeDtypeStruct((2, 1, sc0_words), jnp.int32),
                    pltpu.HBM,
                ),
                sc1_plan_shd=jax.empty_ref(
                    jax.ShapeDtypeStruct((2, 1, sc1_words), jnp.int32),
                    pltpu.HBM,
                ),
                scv_counts_shd=jax.empty_ref(
                    jax.ShapeDtypeStruct((ranks, counts_words), jnp.int32),
                    pltpu.HBM,
                ),
                scv_all_exp_shd=jax.empty_ref(
                    jax.ShapeDtypeStruct((2, all_routes_n), jnp.int32),
                    pltpu.HBM,
                ),
                scv_per_e_shd=jax.empty_ref(
                    jax.ShapeDtypeStruct((2, per_e_rows, per_e_cols),
                                         jnp.int32),
                    pltpu.HBM,
                ),
                scv_sizes_shd=jax.empty_ref(
                    jax.ShapeDtypeStruct((2, per_e_rows, num_lanes),
                                         jnp.int32),
                    pltpu.HBM,
                ),
                plan_recv=sem(dma, (2, ), scalar),
                plan_send=sem(dma, (), scalar),
                plan_dma=sem(dma, (2, ), scalar),
                scv_done=sem(regular, (2, ), scalar),
                plan_free_sc=sem(regular, (2, ), scalar),
                activation_send=sem(dma, (2, ), scalar),
                result_send=sem(dma, (2, ), scalar),
                sc_barrier=sem(regular, (), scalar),
                scv_start=sem(regular, (2, ), vector),
                scv_consumed=sem(regular, (2, ), vector),
            )
            workers = [compute_worker, vector_plan_worker, dispatch_worker]
            meshes = [tc, vector, scalar]
        else:
            sc_shared = _ScalarSharedState(
                peer_plans=jax.empty_ref(
                    jax.ShapeDtypeStruct(
                        (2, ranks, *routing_plan.expert_words.shape[1:]),
                        jnp.int32,
                    ),
                    pltpu.HBM,
                ),
                plan_recv=sem(dma, (2, ), scalar),
                plan_send=sem(dma, (), scalar),
                plan_dma=sem(dma, (), scalar),
                activation_send=sem(dma, (2, ), scalar),
                result_send=sem(dma, (2, ), scalar),
                sc_barrier=sem(regular, (), scalar),
            )
            workers = [compute_worker, dispatch_worker]
            meshes = [tc, scalar]

        return pl.kernel(
            workers,
            mesh=meshes,
            name=name,
            out_type=out_shape,
            compiler_params=compiler_params,
        )(inputs, routing_plan.expert_words, shared, sc_shared)

    return run


@functools.partial(
    jax.jit,
    static_argnames=[
        "mesh",
        "top_k",
        "renormalize_topk_logits",
        "act_fn",
        "scoring_fn",
        "subc_quant_w1_sz",
        "subc_quant_w2_sz",
        "bt",
        "bf",
        "bd1",
        "bd2",
        "btc",
        "bfc",
        "bd1c",
        "bd2c",
        "ep_axis_name",
    ],
)
def fused_ep_moe(
    mesh: jax.sharding.Mesh,
    tokens: jax.Array,  # (num_tokens, hidden_size)
    w1: jax.Array,  # (num_experts, 2, hidden_size, intermediate_size)
    w2: jax.Array,  # (num_experts, intermediate_size, hidden_size)
    gating_output: jax.Array,  # (num_tokens, num_experts)
    top_k: int,
    *,
    renormalize_topk_logits: bool = False,
    act_fn: str = "silu",
    scoring_fn: str = "softmax",
    subc_quant_w1_sz: int | None = None,
    subc_quant_w2_sz: int | None = None,
    w1_scale: (
        jax.Array | None
    ) = None,  # F32(num_experts, 2, hidden_size // subc_quant_w1_sz, 1, intermediate_size)
    w2_scale: (
        jax.Array | None
    ) = None,  # F32(num_experts, intermediate_size // subc_quant_w2_sz, 1, hidden_size)
    b1: jax.Array | None = None,  # F32(num_experts, 2, 1, intermediate_size)
    b2: jax.Array | None = None,  # F32(num_experts, 1, hidden_size)
    # Kernel tuning parameters.
    bt: int | None = None,
    bf: int | None = None,
    bd1: int | None = None,
    bd2: int | None = None,
    btc: int | None = None,
    bfc: int | None = None,
    bd1c: int | None = None,
    bd2c: int | None = None,
    ep_axis_name: str = "model",
) -> jax.Array:
    """Run SparseCore-orchestrated fused MoE v1 on EP-sharded weights.

    This matches ``tpu_inference.kernels.fused_moe.v1.kernel.fused_ep_moe`` on
    EP-sharded 2D meshes while having SparseCore orchestrate token all-to-all
    dispatch and combine directly into TensorCore VMEM via persistent MPMD
    workers.

    Requires dual SparseCore chips (such as TPU v7x) and ``libtpu >= 0.0.55``
    (runs with no custom ``LIBTPU_INIT_ARGS`` flags).

    Args:
        mesh: 2D JAX mesh with a single non-unit EP axis.
        tokens: Input activations of shape ``(num_tokens, hidden_size)``.
        w1: Gate/up projection weights of shape
            ``(num_experts, 2, hidden_size, intermediate_size)``.
        w2: Down projection weights of shape
            ``(num_experts, intermediate_size, hidden_size)``.
        gating_output: Router logits of shape ``(num_tokens, num_experts)``.
        top_k: Number of experts selected per token.
        renormalize_topk_logits: Whether to renormalize selected expert weights.
        act_fn: Activation function name (``"silu"``, ``"gelu"``, or
            ``"swigluoai"``).
        scoring_fn: Router scoring function (``"softmax"`` or ``"sigmoid"``).
        subc_quant_w1_sz: Optional sub-channel block size for ``w1``.
        subc_quant_w2_sz: Optional sub-channel block size for ``w2``.
        w1_scale: Optional FP32 scales for ``w1``.
        w2_scale: Optional FP32 scales for ``w2``.
        b1: Optional FP32 biases for ``w1``.
        b2: Optional FP32 biases for ``w2``.
        bt: Token outer tile size.
        bf: Intermediate outer tile size.
        bd1: Hidden outer tile size for ``w1``.
        bd2: Hidden outer tile size for ``w2``.
        btc: Token inner compute tile size.
        bfc: Intermediate inner compute tile size.
        bd1c: Hidden inner compute tile size for ``w1``.
        bd2c: Hidden inner compute tile size for ``w2``.
        ep_axis_name: Mesh axis name used for expert parallelism.

    Returns:
        Output activations of shape ``(num_tokens, hidden_size)``.
    """
    if len(mesh.shape) != 2:
        raise NotImplementedError("Only 2D mesh is supported.")

    for axis_name in mesh.axis_names:
        if axis_name == ep_axis_name:
            continue
        if mesh.shape[axis_name] != 1:
            raise NotImplementedError(
                f"Expected all non-ep axis to have size 1 in {mesh.shape=}")

    ep_size = mesh.shape[ep_axis_name]
    num_devices = ep_size

    num_tokens, hidden_size = tokens.shape
    num_experts, intermediate_size, _ = w2.shape

    if w1.shape != (num_experts, 2, hidden_size, intermediate_size):
        raise ValueError(
            f"Expected {w1.shape=} to be"
            f" {(num_experts, 2, hidden_size, intermediate_size)}.")

    if w2.shape != (num_experts, intermediate_size, hidden_size):
        raise ValueError(f"Expected {w2.shape=} to be"
                         f" {(num_experts, intermediate_size, hidden_size)}.")

    if gating_output.shape != (num_tokens, num_experts):
        raise ValueError(f"Expected {gating_output.shape=} to be"
                         f" {(num_tokens, num_experts)}.")

    if not (0 < top_k <= num_experts):
        raise ValueError(
            f"Expected {top_k=} to be in range (0, {num_experts=}].")

    if hidden_size % 128 != 0 or intermediate_size % 128 != 0:
        raise ValueError(
            f"Expected {hidden_size=} and {intermediate_size=} to be aligned to"
            " 128. Did you pad them with zeros outside the kernel?")
    if num_tokens % ep_size != 0:
        raise ValueError(
            f"Expected {num_tokens=} to be aligned to {ep_size=}.")
    if num_experts % ep_size != 0:
        raise ValueError(
            f"Expected {num_experts=} to be aligned to {ep_size=}.")

    local_num_tokens = num_tokens // ep_size
    t_dtype = tokens.dtype
    t_packing = get_dtype_packing(t_dtype)
    assert w1.dtype == w2.dtype
    w_packing = get_dtype_packing(w1.dtype)

    if None in {bt, bf, bd1, bd2, btc, bfc, bd1c, bd2c}:
        tiles = sco_tuned_block_sizes.get_sco_block_sizes(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            top_k=top_k,
            t_packing=t_packing,
            w_packing=w_packing,
            num_tokens=num_tokens,
            ep_size=ep_size,
            vmem_capacity_bytes=pltpu.get_tpu_info().vmem_capacity_bytes,
            subc_quant_w1_sz=subc_quant_w1_sz,
            subc_quant_w2_sz=subc_quant_w2_sz,
            has_scales=(w1_scale is not None or w2_scale is not None),
            has_bias=(b1 is not None or b2 is not None),
        )
        bt, bf, bd1, bd2, btc, bfc, bd1c, bd2c = tiles

    bt, btc = v1_token_tiles(local_num_tokens, t_packing, bt, btc)
    assert bt % btc == 0

    if local_num_tokens % t_packing != 0:
        raise ValueError(
            f"Expected {local_num_tokens=} to be aligned to {t_packing=}.")

    if bt % t_packing != 0:
        raise ValueError(f"Expected {bt=} to be aligned to {t_packing=}.")
    if local_num_tokens % bt != 0:
        raise ValueError(
            f"Expected {local_num_tokens=} to be aligned to {bt=}.")

    if subc_quant_w1_sz is not None:
        if subc_quant_w1_sz <= 0:
            raise ValueError(
                f"Expected {subc_quant_w1_sz=} to be non-negative.")
        if subc_quant_w1_sz % 256 != 0:
            raise ValueError(
                f"Expected {subc_quant_w1_sz=} to be aligned to 256.")
        if hidden_size % subc_quant_w1_sz != 0:
            raise ValueError(
                f"Expected {hidden_size=} to be aligned to {subc_quant_w1_sz=}."
            )
        # Accumulate one contraction block before applying its scale.
        if subc_quant_w1_sz < hidden_size:
            bd1c = subc_quant_w1_sz * t_packing

    if subc_quant_w2_sz is not None:
        if subc_quant_w2_sz <= 0:
            raise ValueError(
                f"Expected {subc_quant_w2_sz=} to be non-negative.")
        if subc_quant_w2_sz % 256 != 0:
            raise ValueError(
                f"Expected {subc_quant_w2_sz=} to be aligned to 256.")
        if intermediate_size % subc_quant_w2_sz != 0:
            raise ValueError(f"Expected {intermediate_size=} to be aligned to "
                             f"{subc_quant_w2_sz=}.")
        # Accumulate one contraction block before applying its scale.
        if subc_quant_w2_sz < intermediate_size:
            bfc = subc_quant_w2_sz

    if bfc % 128 != 0:
        raise ValueError(f"Expected {bfc=} to be aligned to 128.")
    if bd1c % (t_packing * 128) != 0:
        raise ValueError(
            f"Expected {bd1c=} to be aligned to {t_packing * 128}.")
    if bd2c % (t_packing * 128) != 0:
        raise ValueError(
            f"Expected {bd2c=} to be aligned to {t_packing * 128}.")
    if bf % bfc != 0:
        raise ValueError(f"Expected {bf=} to be aligned to {bfc=}.")
    if bd1 % bd1c != 0:
        raise ValueError(f"Expected {bd1=} to be aligned to {bd1c=}.")
    if bd2 % bd2c != 0:
        raise ValueError(f"Expected {bd2=} to be aligned to {bd2c=}.")
    if hidden_size % bd1 != 0 or hidden_size % bd2 != 0:
        raise ValueError(
            f"Expected {hidden_size=} to be aligned to {bd1=} and {bd2=}.")
    if intermediate_size % bf != 0:
        raise ValueError(
            f"Expected {intermediate_size=} to be aligned to {bf=}.")

    # Note: we should dump scale as the kernel expected shape in the
    # checkpoint offline or reshape right after weight loading.
    if w1_scale is not None:
        assert subc_quant_w1_sz is not None
        expected_w1_scale_shape = (
            num_experts,
            2,
            hidden_size // subc_quant_w1_sz,
            1,
            intermediate_size,
        )
        if w1_scale.shape != expected_w1_scale_shape:
            raise ValueError(
                f"Expected {w1_scale.shape=} to be {expected_w1_scale_shape}.")
        if w1_scale.dtype != jnp.float32:
            w1_scale = w1_scale.astype(jnp.float32)

    if w2_scale is not None:
        assert subc_quant_w2_sz is not None
        expected_w2_scale_shape = (
            num_experts,
            intermediate_size // subc_quant_w2_sz,
            1,
            hidden_size,
        )
        if w2_scale.shape != expected_w2_scale_shape:
            raise ValueError(
                f"Expected {w2_scale.shape=} to be {expected_w2_scale_shape}.")
        if w2_scale.dtype != jnp.float32:
            w2_scale = w2_scale.astype(jnp.float32)

    if b1 is not None:
        expected_b1_shape = (num_experts, 2, 1, intermediate_size)
        if b1.shape != expected_b1_shape:
            raise ValueError(
                f"Expected {b1.shape=} to be {expected_b1_shape}.")
        if b1.dtype != jnp.float32:
            b1 = b1.astype(jnp.float32)

    if b2 is not None:
        expected_b2_shape = (num_experts, 1, hidden_size)
        if b2.shape != expected_b2_shape:
            raise ValueError(
                f"Expected {b2.shape=} to be {expected_b2_shape}.")
        if b2.dtype != jnp.float32:
            b2 = b2.astype(jnp.float32)

    _, _, route_words = _routing_word_layout(num_experts, top_k)
    plan_width = align_to(route_words * bt, _ROUTE_TILE_WORDS)
    weight_width = align_to(top_k, 128)
    routing_plan = _prepare_routing_plan(
        mesh,
        gating_output,
        top_k,
        bt,
        ep_axis_name=ep_axis_name,
        renormalize_topk_logits=renormalize_topk_logits,
        scoring_fn=scoring_fn,
    )
    renorm_str = "-renorm_k" if renormalize_topk_logits else ""

    if routing_plan.expert_words.shape != (num_tokens // bt, 1, plan_width):
        raise ValueError(
            "Routing expert words must use the effective token tile.")
    if routing_plan.weights.shape != (num_tokens, weight_width):
        raise ValueError("Routing weights must have one padded row per token.")
    if (routing_plan.expert_words.dtype != jnp.int32
            or routing_plan.weights.dtype != jnp.float32):
        raise ValueError(
            "Expected int32 route words and float32 route weights.")

    tokens = tokens.reshape(-1, t_packing, hidden_size // t_packing)

    vectorize_routing = (num_devices * bt * top_k) > 512
    if vectorize_routing:
        sc_info = plsc.get_sparse_core_info()
        if sc_info.num_subcores < 16:
            raise NotImplementedError(
                "Vectorized SparseCore routing requires at least 16 "
                f"subcores, got {sc_info.num_subcores}.")
        if bt % sc_info.num_lanes != 0:
            raise ValueError(
                f"Expected {bt=} to be aligned to {sc_info.num_lanes=}.")
    combine_slots = sco_tuned_block_sizes.get_sco_combine_slots(
        hidden_size=align_to(hidden_size, 256),
        top_k=top_k,
        t_packing=t_packing,
        ep_size=ep_size,
        bt=bt,
    )
    scope_name = (f"fused-moe-sco-k_{top_k}{renorm_str}-bt_{bt}_{btc}"
                  f"-bf_{bf}_{bfc}-bd1_{bd1}_{bd1c}-bd2_{bd2}_{bd2c}")
    fused_moe = build_dispatch_call(
        functools.partial(
            _fused_ep_moe_kernel,
            top_k=top_k,
            ep_axis_name=ep_axis_name,
            act_fn=act_fn,
            subc_quant_w1_sz=subc_quant_w1_sz,
            subc_quant_w2_sz=subc_quant_w2_sz,
            bt=bt,
            bf=bf,
            bd1=bd1,
            bd2=bd2,
            btc=btc,
            bfc=bfc,
            bd1c=bd1c,
            bd2c=bd2c,
            combine_slots=combine_slots,
        ),
        out_shape=jax.ShapeDtypeStruct((local_num_tokens, hidden_size),
                                       t_dtype),
        bt=bt,
        top_k=top_k,
        axis=ep_axis_name,
        vectorize_routing=vectorize_routing,
        combine_slots=combine_slots,
        inbox_spec=pltpu.VMEM(
            (2, bt * num_devices, t_packing, hidden_size // t_packing),
            t_dtype),
        scratch_types=(
            # b_gating_x2_vmem
            pltpu.VMEM((2, bt, weight_width), jnp.float32),
            # b_output_x2_vmem
            pltpu.VMEM((2, bt, hidden_size), t_dtype),
            # b_w1_x2_vmem
            pltpu.VMEM((2, t_packing, bd1 // t_packing, bf), w1.dtype),
            # b_w3_x2_vmem
            pltpu.VMEM((2, t_packing, bd1 // t_packing, bf), w1.dtype),
            # b_w2_x2_vmem
            pltpu.VMEM((2, t_packing, bf, bd2 // t_packing), w2.dtype),
            # b_w1_scale_x2_vmem
            (None if w1_scale is None else pltpu.VMEM(
                (
                    2,
                    t_packing,
                    cdiv(bd1 // t_packing, subc_quant_w1_sz),
                    1,
                    bf,
                ),
                jnp.float32,
            )),
            # b_w3_scale_x2_vmem
            (None if w1_scale is None else pltpu.VMEM(
                (
                    2,
                    t_packing,
                    cdiv(bd1 // t_packing, subc_quant_w1_sz),
                    1,
                    bf,
                ),
                jnp.float32,
            )),
            # b_w2_scale_x2_vmem
            (None if w2_scale is None else pltpu.VMEM(
                (
                    2,
                    t_packing,
                    cdiv(bf, subc_quant_w2_sz),
                    1,
                    bd2 // t_packing,
                ),
                jnp.float32,
            )),
            # b_b1_x2_vmem
            (None if b1 is None else pltpu.VMEM(
                (
                    2,
                    1,
                    bf,
                ),
                jnp.float32,
            )),
            # b_b3_x2_vmem
            (None if b1 is None else pltpu.VMEM(
                (
                    2,
                    1,
                    bf,
                ),
                jnp.float32,
            )),
            # b_b2_x2_vmem
            (None if b2 is None else pltpu.VMEM(
                (
                    2,
                    t_packing,
                    1,
                    bd2 // t_packing,
                ),
                jnp.float32,
            )),
            # b_acc_vmem
            pltpu.VMEM((2, bt * num_devices, 1, bf), jnp.float32),
            # local_sems
            pltpu.SemaphoreType.DMA((2, 5)),
        ),
        # TODO(jasontxfei): Set explicit `vmem_limit_bytes` once mixed TC+SC
        # MPMD `pl.kernel` supports it (allowing `combine_slots=2` for 36 MiB
        # FP8 tiles under MSA), and remove the FP8 `TILING_COMPACT` copy once
        # mixed-mesh `_resolve_tiling` preserves `CoreType.TC` default tiling.
        compiler_params=pltpu.CompilerParams(
            collective_id=0,
            vmem_limit_bytes=None,
            opt_level=mosaic.OptLevel.O3,
        ),
        name=scope_name,
    )

    @jax.jit
    @jax.shard_map(
        mesh=mesh,
        in_specs=(
            P(ep_axis_name),  # tokens_hbm
            P(ep_axis_name),  # w1_hbm
            P(ep_axis_name),  # w2_hbm
            None if w1_scale is None else P(ep_axis_name),  # w1_scale_hbm
            None if w2_scale is None else P(ep_axis_name),  # w2_scale_hbm
            None if b1 is None else P(ep_axis_name),  # b1_hbm
            None if b2 is None else P(ep_axis_name),  # b2_hbm
            _RoutingPlan(P(ep_axis_name), P(ep_axis_name)),
        ),
        out_specs=P(ep_axis_name),
        check_vma=False,
    )
    def kernel(
        tokens,
        w1,
        w2,
        w1_scale,
        w2_scale,
        b1,
        b2,
        routing_plan,
    ):
        return fused_moe(
            pltpu.with_memory_space_constraint(tokens,
                                               pltpu.HBM),  # tokens_hbm
            pltpu.with_memory_space_constraint(w1, pltpu.HBM),  # w1_hbm
            pltpu.with_memory_space_constraint(w2, pltpu.HBM),  # w2_hbm
            (None if w1_scale is None else pltpu.with_memory_space_constraint(
                w1_scale, pltpu.HBM)),  # w1_scale_hbm
            (None if w2_scale is None else pltpu.with_memory_space_constraint(
                w2_scale, pltpu.HBM)),  # w2_scale_hbm
            (None if b1 is None else pltpu.with_memory_space_constraint(
                b1, pltpu.HBM)),  # b1_hbm
            (None if b2 is None else pltpu.with_memory_space_constraint(
                b2, pltpu.HBM)),  # b2_hbm
            routing_plan,
        )

    return kernel(
        tokens,
        w1,
        w2,
        w1_scale,
        w2_scale,
        b1,
        b2,
        routing_plan,
    )
