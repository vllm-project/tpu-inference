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
"""SCO-aware tuned block sizes and VMEM budget fallback for fused MoE."""

from __future__ import annotations

import math

from tpu_inference.kernels.fused_moe.v1 import tuned_block_sizes as _v1_tbs

DEFAULT_VMEM_CAPACITY_BYTES = 64 * 1024 * 1024
DEFAULT_SAFETY_MARGIN_BYTES = 4 * 1024 * 1024
DEFAULT_SHARED_VMEM_BUDGET_BYTES = 32 * 1024 * 1024
# TODO(jasontxfei): Remove once upstream JAX/XLA supports vmem_limit_bytes= on
# mixed TensorCore + SparseCore kernels (jax/_src/tpu_custom_call.py currently
# disallows it until XLA propagates scoped_memory_configs onto the outer
# async-start), leaving XLA's default 32 MiB scoped VMEM cap under zero
# LIBTPU_INIT_ARGS.
DEFAULT_TC_SCOPED_VMEM_BYTES = 32 * 1024 * 1024
DEFAULT_TC_SCOPED_SAFETY_MARGIN_BYTES = 2 * 1024 * 1024
DEFAULT_SC_SMEM_WORDS = 15872

cdiv = _v1_tbs.cdiv
align_to = _v1_tbs.align_to


def _effective_bt(local_num_tokens: int, t_packing: int, bt: int) -> int:
    """Match v1_token_tiles clamping used at kernel launch time."""
    if local_num_tokens <= t_packing * 8:
        return local_num_tokens
    return min(local_num_tokens, bt)


def _clamp_compute_tile(tile: int, compute_tile: int) -> int:
    """Keep compute_tile <= tile and an exact divisor of tile."""
    compute_tile = min(compute_tile, tile)
    return compute_tile if tile % compute_tile == 0 else tile


# Overrides for SparseCore-orchestrated MoE where v1's tiles exceed the 32 MiB
# external alternate-memory budget or the 32 MiB TC scoped VMEM limit.
# Key format: (hidden_size, intermediate_size, num_experts, top_k,
#              t_packing, w_packing, num_tokens, ep_size)
# Value format: (bt, bf, bd1, bd2, btc, bfc, bd1c, bd2c)
TUNED_SCO_OVERRIDES: dict[tuple[int, ...], tuple[int, ...]] = {
    (3072, 3072, 128, 4, 2, 2, 128, 4): (
        32,
        768,
        1536,
        3072,
        16,
        768,
        1536,
        3072,
    ),
    (3072, 3072, 128, 4, 2, 2, 256, 4): (
        64,
        768,
        1536,
        3072,
        16,
        768,
        1536,
        3072,
    ),
    (3072, 3072, 128, 4, 2, 2, 512, 4): (
        128,
        768,
        1536,
        1536,
        64,
        768,
        1536,
        1536,
    ),
    (3072, 3072, 128, 4, 2, 2, 128, 8): (
        16,
        768,
        1536,
        3072,
        16,
        768,
        1536,
        1536,
    ),
    (3072, 3072, 128, 4, 2, 2, 256, 8): (
        32,
        768,
        1536,
        3072,
        32,
        768,
        1536,
        1536,
    ),
    (3072, 3072, 128, 4, 2, 2, 512, 8): (
        64,
        768,
        1536,
        3072,
        64,
        768,
        1536,
        1536,
    ),
    (3072, 3072, 128, 4, 2, 2, 1024, 8): (
        64,
        768,
        1536,
        3072,
        64,
        768,
        1536,
        1536,
    ),
    (3072, 3072, 128, 4, 2, 2, 2048, 8): (
        64,
        768,
        1536,
        3072,
        64,
        768,
        1536,
        1536,
    ),
    (6144, 2560, 160, 8, 2, 4, 16, 4): (
        4,
        1280,
        3072,
        3072,
        4,
        1280,
        3072,
        3072,
    ),
    (6144, 2560, 160, 8, 2, 4, 32, 4): (
        8,
        1280,
        3072,
        3072,
        8,
        1280,
        3072,
        3072,
    ),
    (6144, 2560, 160, 8, 2, 4, 64, 4): (
        16,
        1280,
        3072,
        3072,
        16,
        1280,
        3072,
        3072,
    ),
    (6144, 2560, 160, 8, 2, 4, 128, 4): (
        32,
        1280,
        3072,
        3072,
        16,
        1280,
        3072,
        3072,
    ),
    (6144, 2560, 160, 8, 2, 4, 16, 8): (
        2,
        1280,
        3072,
        3072,
        2,
        1280,
        3072,
        1536,
    ),
    (6144, 2560, 160, 8, 2, 4, 64, 8): (
        8,
        1280,
        3072,
        3072,
        8,
        1280,
        3072,
        1536,
    ),
    (6144, 2560, 160, 8, 2, 4, 128, 8): (
        16,
        1280,
        3072,
        3072,
        16,
        1280,
        3072,
        1536,
    ),
    (6144, 2560, 160, 8, 2, 4, 256, 8): (
        32,
        1280,
        3072,
        3072,
        32,
        1280,
        3072,
        1536,
    ),
    (6144, 2560, 160, 8, 2, 4, 256, 4): (
        64,
        1280,
        2048,
        2048,
        32,
        1280,
        2048,
        2048,
    ),
    (6144, 2560, 160, 8, 2, 4, 512, 4): (
        64,
        1280,
        2048,
        3072,
        32,
        1280,
        2048,
        1536,
    ),
    (6144, 2560, 160, 8, 2, 4, 1024, 4): (
        64,
        1280,
        2048,
        3072,
        32,
        1280,
        2048,
        1536,
    ),
    (6144, 2560, 160, 8, 2, 4, 2048, 4): (
        64,
        1280,
        2048,
        3072,
        32,
        1280,
        2048,
        1536,
    ),
    (6144, 2560, 160, 8, 2, 4, 4096, 4): (
        64,
        1280,
        2048,
        3072,
        32,
        1280,
        2048,
        1536,
    ),
    (6144, 2560, 160, 8, 2, 4, 8192, 4): (
        64,
        1280,
        2048,
        3072,
        32,
        1280,
        2048,
        1536,
    ),
}

TUNED_SCO_BLOCK_SIZES: dict[tuple[int, ...], tuple[int, ...]] = {
    **_v1_tbs.TUNED_BLOCK_SIZES,
    **TUNED_SCO_OVERRIDES,
}


def _xla_buf_bytes(shape: tuple[int, ...], itemsize: int) -> int:
    """Estimate physical TPU VMEM allocation bytes for a Pallas buffer shape."""
    tile_r = {1: 32, 2: 16, 4: 8}.get(itemsize, 8)
    if len(shape) == 1:
        return align_to(shape[0], 1024) * itemsize
    if len(shape) >= 3 and shape[-2] in (1, 2, 4):
        lead = math.prod(shape[:-3]) if len(shape) > 3 else 1
        rows = align_to(shape[-3], tile_r)
        cols = shape[-2] * align_to(shape[-1], 128)
        return align_to(lead * rows * cols * itemsize, 4096)
    lead = math.prod(shape[:-2]) if len(shape) > 2 else 1
    rows = align_to(shape[-2], tile_r)
    cols = align_to(shape[-1], 128)
    return align_to(lead * rows * cols * itemsize, 4096)


def estimate_sco_shared_vmem_bytes(
    *,
    hidden_size: int,
    top_k: int,
    t_packing: int,
    ep_size: int,
    bt: int,
    combine_slots: int = 1,
) -> int:
    """Estimate bytes for external MPMD VMEM buffers (`receive_vmem`, `expert_output`, `combine`)."""
    t_itemsize = max(1, 4 // t_packing)
    inbox_shape = (2, bt * ep_size, t_packing, hidden_size // t_packing)
    combine_shape = (combine_slots, bt * top_k, t_packing,
                     hidden_size // t_packing)
    return (2 * _xla_buf_bytes(inbox_shape, t_itemsize) +
            _xla_buf_bytes(combine_shape, t_itemsize))


def get_sco_combine_slots(
    *,
    hidden_size: int,
    top_k: int,
    t_packing: int,
    ep_size: int,
    bt: int,
    shared_vmem_budget_bytes: int = DEFAULT_SHARED_VMEM_BUDGET_BYTES,
) -> int:
    """Return 2 when double-buffered combine fits shared VMEM headroom, else 1."""
    double_bytes = estimate_sco_shared_vmem_bytes(
        hidden_size=hidden_size,
        top_k=top_k,
        t_packing=t_packing,
        ep_size=ep_size,
        bt=bt,
        combine_slots=2,
    )
    return 2 if double_bytes <= shared_vmem_budget_bytes else 1


def estimate_sco_tc_scratch_bytes(
    *,
    hidden_size: int,
    top_k: int,
    t_packing: int,
    w_packing: int,
    ep_size: int,
    bt: int,
    bf: int,
    bd1: int,
    bd2: int,
    subc_quant_w1_sz: int | None = None,
    subc_quant_w2_sz: int | None = None,
    has_scales: bool = False,
    has_bias: bool = False,
) -> int:
    """Estimate TensorCore internal scoped VMEM scratch bytes."""
    t_itemsize = max(1, 4 // t_packing)
    w_itemsize = max(1, 4 // w_packing)
    weight_width = align_to(top_k, 128)
    tc_scratch = (_xla_buf_bytes((2, bt, weight_width), 4) + _xla_buf_bytes(
        (2, bt, hidden_size), t_itemsize) + 2 * _xla_buf_bytes(
            (2, t_packing, bd1 // t_packing, bf), w_itemsize) + _xla_buf_bytes(
                (2, t_packing, bf, bd2 // t_packing), w_itemsize) +
                  _xla_buf_bytes((2, bt * ep_size, 1, bf), 4))
    if has_scales:
        w1_groups = 1 if not subc_quant_w1_sz else cdiv(
            bd1 // t_packing, subc_quant_w1_sz)
        w2_groups = 1 if not subc_quant_w2_sz else cdiv(bf, subc_quant_w2_sz)
        tc_scratch += (2 * _xla_buf_bytes(
            (2, t_packing, w1_groups, 1, bf), 4) + _xla_buf_bytes(
                (2, t_packing, w2_groups, 1, bd2 // t_packing), 4))
    if has_bias:
        tc_scratch += (2 * _xla_buf_bytes((2, 1, bf), 4) + _xla_buf_bytes(
            (2, t_packing, 1, bd2 // t_packing), 4))
    return tc_scratch


def estimate_sco_tc_vmem_bytes(
    *,
    hidden_size: int,
    top_k: int,
    t_packing: int,
    w_packing: int,
    ep_size: int,
    bt: int,
    bf: int,
    bd1: int,
    bd2: int,
    subc_quant_w1_sz: int | None = None,
    subc_quant_w2_sz: int | None = None,
    has_scales: bool = False,
    has_bias: bool = False,
) -> int:
    """Estimate shared MPMD buffers plus TensorCore scratch VMEM bytes."""
    combine_slots = get_sco_combine_slots(
        hidden_size=hidden_size,
        top_k=top_k,
        t_packing=t_packing,
        ep_size=ep_size,
        bt=bt,
    )
    shared_bytes = estimate_sco_shared_vmem_bytes(
        hidden_size=hidden_size,
        top_k=top_k,
        t_packing=t_packing,
        ep_size=ep_size,
        bt=bt,
        combine_slots=combine_slots,
    )
    tc_scratch = estimate_sco_tc_scratch_bytes(
        hidden_size=hidden_size,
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
    return shared_bytes + tc_scratch


def estimate_sco_sc_smem_words(
    *,
    num_experts: int,
    top_k: int,
    ep_size: int,
    bt: int,
) -> int:
    """Estimate peak SparseCore scalar SMEM words allocated by dispatch."""
    local_experts = num_experts // ep_size
    route_count = bt * top_k
    if ep_size * route_count <= 512:
        return (2 * ep_size * align_to(route_count, 128) + 2 * num_experts +
                route_count + 2 * local_experts + 128)
    sc0_words = align_to(2 * num_experts + route_count + local_experts, 128)
    max_incoming = ep_size * bt * min(top_k, local_experts)
    sc1_words = align_to(2 * local_experts + max_incoming, 128)
    return sc0_words + sc1_words + 16


def _shrink_tiles_to_fit(
    tiles: tuple[int, ...],
    *,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    t_packing: int,
    w_packing: int,
    local_num_tokens: int,
    ep_size: int,
    vmem_budget_bytes: int,
    shared_vmem_budget_bytes: int = DEFAULT_SHARED_VMEM_BUDGET_BYTES,
    tc_scoped_vmem_budget_bytes: int = (DEFAULT_TC_SCOPED_VMEM_BYTES -
                                        DEFAULT_TC_SCOPED_SAFETY_MARGIN_BYTES),
    sc_smem_budget_words: int = DEFAULT_SC_SMEM_WORDS,
    subc_quant_w1_sz: int | None = None,
    subc_quant_w2_sz: int | None = None,
    has_scales: bool = False,
    has_bias: bool = False,
) -> tuple[int, ...]:
    """Iteratively shrink default tiles until VMEM and SC SMEM fit budgets."""
    bt, bf, bd1, bd2, btc, bfc, bd1c, bd2c = tiles
    tc_limit = min(vmem_budget_bytes, tc_scoped_vmem_budget_bytes)

    def eff_bt() -> int:
        return _effective_bt(local_num_tokens, t_packing, bt)

    def shared_vmem_fits() -> bool:
        return (estimate_sco_shared_vmem_bytes(
            hidden_size=hidden_size,
            top_k=top_k,
            t_packing=t_packing,
            ep_size=ep_size,
            bt=eff_bt(),
        ) <= shared_vmem_budget_bytes)

    def tc_scratch_fits() -> bool:
        return (estimate_sco_tc_scratch_bytes(
            hidden_size=hidden_size,
            top_k=top_k,
            t_packing=t_packing,
            w_packing=w_packing,
            ep_size=ep_size,
            bt=eff_bt(),
            bf=bf,
            bd1=bd1,
            bd2=bd2,
            subc_quant_w1_sz=subc_quant_w1_sz,
            subc_quant_w2_sz=subc_quant_w2_sz,
            has_scales=has_scales,
            has_bias=has_bias,
        ) <= tc_limit)

    def total_vmem_fits() -> bool:
        return (estimate_sco_tc_vmem_bytes(
            hidden_size=hidden_size,
            top_k=top_k,
            t_packing=t_packing,
            w_packing=w_packing,
            ep_size=ep_size,
            bt=eff_bt(),
            bf=bf,
            bd1=bd1,
            bd2=bd2,
            subc_quant_w1_sz=subc_quant_w1_sz,
            subc_quant_w2_sz=subc_quant_w2_sz,
            has_scales=has_scales,
            has_bias=has_bias,
        ) <= vmem_budget_bytes)

    def sc_smem_fits() -> bool:
        return (estimate_sco_sc_smem_words(
            num_experts=num_experts,
            top_k=top_k,
            ep_size=ep_size,
            bt=eff_bt(),
        ) <= sc_smem_budget_words)

    min_bf = subc_quant_w2_sz if (
        subc_quant_w2_sz and subc_quant_w2_sz < intermediate_size) else 256
    min_bd1 = (subc_quant_w1_sz * t_packing if
               (subc_quant_w1_sz and subc_quant_w1_sz < hidden_size) else 256 *
               t_packing)

    def shrink_bt() -> bool:
        nonlocal bt, btc
        if bt > t_packing and bt % 2 == 0 and local_num_tokens % (bt //
                                                                  2) == 0:
            bt //= 2
            btc = _clamp_compute_tile(bt, btc)
            return True
        if bt > local_num_tokens:
            bt = local_num_tokens
            btc = _clamp_compute_tile(bt, btc)
            return True
        return False

    while not (shared_vmem_fits() and sc_smem_fits() and tc_scratch_fits()
               and total_vmem_fits()):
        if not (shared_vmem_fits() and sc_smem_fits()):
            if shrink_bt():
                continue
        if not (tc_scratch_fits() and total_vmem_fits()):
            if bf % 2 == 0 and bf // 2 >= min_bf and (
                    bf // 2) % min_bf == 0 and intermediate_size % (bf //
                                                                    2) == 0:
                bf //= 2
                bfc = _clamp_compute_tile(bf, bfc)
                continue
            if bd1 % 2 == 0 and bd1 // 2 >= min_bd1 and (
                    bd1 // 2) % min_bd1 == 0 and hidden_size % (bd1 // 2) == 0:
                bd1 //= 2
                bd1c = _clamp_compute_tile(bd1, bd1c)
                continue
            if bd2 >= 512 * t_packing and bd2 % 2 == 0 and hidden_size % (
                    bd2 // 2) == 0:
                bd2 //= 2
                bd2c = _clamp_compute_tile(bd2, bd2c)
                continue
            if shrink_bt():
                continue
        break
    return (bt, bf, bd1, bd2, btc, bfc, bd1c, bd2c)


def get_sco_block_sizes(
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    t_packing: int,
    w_packing: int,
    num_tokens: int,
    ep_size: int,
    *,
    vmem_capacity_bytes: int = DEFAULT_VMEM_CAPACITY_BYTES,
    safety_margin_bytes: int = DEFAULT_SAFETY_MARGIN_BYTES,
    subc_quant_w1_sz: int | None = None,
    subc_quant_w2_sz: int | None = None,
    has_scales: bool = False,
    has_bias: bool = False,
) -> tuple[int, ...]:
    """Return SCO-compatible block sizes with automatic VMEM shrinking."""
    aligned_hidden = align_to(hidden_size, 256)
    aligned_inter = align_to(intermediate_size, 256)
    key = (
        aligned_hidden,
        aligned_inter,
        num_experts,
        top_k,
        t_packing,
        w_packing,
        num_tokens,
        ep_size,
    )
    base_tiles = (TUNED_SCO_BLOCK_SIZES[key] if key in TUNED_SCO_BLOCK_SIZES
                  else _v1_tbs.get_default_block_sizes(*key))
    budget = max(1, vmem_capacity_bytes - safety_margin_bytes)
    return _shrink_tiles_to_fit(
        base_tiles,
        hidden_size=aligned_hidden,
        intermediate_size=aligned_inter,
        num_experts=num_experts,
        top_k=top_k,
        t_packing=t_packing,
        w_packing=w_packing,
        local_num_tokens=num_tokens // ep_size,
        ep_size=ep_size,
        vmem_budget_bytes=budget,
        subc_quant_w1_sz=subc_quant_w1_sz,
        subc_quant_w2_sz=subc_quant_w2_sz,
        has_scales=has_scales,
        has_bias=has_bias,
    )


def sco_fits_vmem(
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    t_packing: int,
    w_packing: int,
    num_tokens: int,
    ep_size: int,
    *,
    vmem_capacity_bytes: int = DEFAULT_VMEM_CAPACITY_BYTES,
    safety_margin_bytes: int = DEFAULT_SAFETY_MARGIN_BYTES,
    subc_quant_w1_sz: int | None = None,
    subc_quant_w2_sz: int | None = None,
    has_scales: bool = False,
    has_bias: bool = False,
) -> bool:
    """Return True if tuned/shrunk SCO tiles fit inside TC VMEM & SC SMEM."""
    aligned_hidden = align_to(hidden_size, 256)
    tiles = get_sco_block_sizes(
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
    bt, bf, bd1, bd2, *_ = tiles
    eff_bt = _effective_bt(num_tokens // ep_size, t_packing, bt)
    used = estimate_sco_tc_vmem_bytes(
        hidden_size=aligned_hidden,
        top_k=top_k,
        t_packing=t_packing,
        w_packing=w_packing,
        ep_size=ep_size,
        bt=eff_bt,
        bf=bf,
        bd1=bd1,
        bd2=bd2,
        subc_quant_w1_sz=subc_quant_w1_sz,
        subc_quant_w2_sz=subc_quant_w2_sz,
        has_scales=has_scales,
        has_bias=has_bias,
    )
    tc_scratch = estimate_sco_tc_scratch_bytes(
        hidden_size=aligned_hidden,
        top_k=top_k,
        t_packing=t_packing,
        w_packing=w_packing,
        ep_size=ep_size,
        bt=eff_bt,
        bf=bf,
        bd1=bd1,
        bd2=bd2,
        subc_quant_w1_sz=subc_quant_w1_sz,
        subc_quant_w2_sz=subc_quant_w2_sz,
        has_scales=has_scales,
        has_bias=has_bias,
    )
    shared_bytes = estimate_sco_shared_vmem_bytes(
        hidden_size=aligned_hidden,
        top_k=top_k,
        t_packing=t_packing,
        ep_size=ep_size,
        bt=eff_bt,
    )
    sc_words = estimate_sco_sc_smem_words(
        num_experts=num_experts,
        top_k=top_k,
        ep_size=ep_size,
        bt=eff_bt,
    )
    tc_limit = min(
        vmem_capacity_bytes - safety_margin_bytes,
        DEFAULT_TC_SCOPED_VMEM_BYTES - DEFAULT_TC_SCOPED_SAFETY_MARGIN_BYTES,
    )
    return (used <= vmem_capacity_bytes - safety_margin_bytes
            and tc_scratch <= tc_limit
            and shared_bytes <= DEFAULT_SHARED_VMEM_BUDGET_BYTES
            and sc_words <= DEFAULT_SC_SMEM_WORDS)
