# SPDX-License-Identifier: Apache-2.0
"""Flash Attention TPU kernel."""
from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from tpu_inference.kernels.flash_attention.tuned_params import (
    TuningKey, get_tuned_params)
from tpu_inference.logger import init_logger
from tpu_inference.utils import align_to

logger = init_logger(__name__)

DEFAULT_MASK_VALUE = -0.7 * float(jnp.finfo(jnp.dtype("float32")).max)
NUM_LANES = 128
NUM_SUBLANES = 8


class SegmentIds(NamedTuple):
    """SegmentIds for Q and KV sequences.

  SegmentIds are used to generate segment mask, which prevents attention between
  different segments in the input sequence. Each array is a list of ids
  (integers).
  Only the token with the same id can attend to each other.

  Attributes:
    q: segment ids along the Q sequence.
    kv: segment ids along the KV sequence.
  """

    q: jax.Array  # [batch_size, q_seq_len]
    kv: jax.Array  # [batch_size, kv_seq_len]


@dataclasses.dataclass(frozen=True)
class BlockSizes:
    """Tile sizes parameterizing FlashAttention kernels.

  Those parameters have negligible effect on numerics, but affect performance
  greatly.
  """
    block_q: int
    block_k_major: int
    block_k: int
    block_b: int

    def __post_init__(self):

        def verify_major_minor(prefix, suffix, major, minor):
            if minor > major:
                raise ValueError(
                    f"{prefix}{suffix}={minor} should be smaller than"
                    f" {prefix}_major{suffix}={major}")
            if major % minor != 0:
                raise ValueError(f"{prefix}{suffix}={minor} should divide"
                                 f" {prefix}_major{suffix}={major}")

        verify_major_minor("block_k", "", self.block_k_major, self.block_k)

    @classmethod
    def get_default(cls, batch_size, num_heads, q_seq_len, kv_len, d_model):
        # TODO: Select better parameters based on a heuristic.
        del batch_size, num_heads, q_seq_len, kv_len, d_model  # Unused.
        return BlockSizes(
            block_q=128,
            block_k_major=128,
            block_k=128,
            block_b=1,
        )


def _encoder_default_block_sizes(
    q_len: int,
    vmem_limit_bytes: int | None = None,
) -> BlockSizes:
    """Safe tiled default block sizes for `encoder_only_flash_attention`.

    Avoids the 128x128 tiny-tile cliff on long packed batches (e.g. 8k-16k
    tokens) while staying well inside VMEM without relying on the single-step
    heuristic in `flash_attention`.
    """
    try:
        vmem_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes)
    except (RuntimeError, ValueError, AttributeError, TypeError) as e:
        logger.debug("Falling back to default VMEM capacity estimate: %s", e)
        vmem_bytes = 128 * 1024 * 1024
    if vmem_limit_bytes is not None:
        vmem_bytes = min(vmem_bytes, vmem_limit_bytes)
    elif vmem_bytes < 128 * 1024 * 1024:
        # On smaller-VMEM chips (e.g. v5e = 32 MiB), Mosaic's default scoped
        # VMEM limit is half of physical VMEM (16 MiB) when vmem_limit_bytes
        # is unset, which cannot fit 512x512 tiles.
        vmem_bytes = vmem_bytes // 2
    if q_len >= 1024 and vmem_bytes >= 32 * 1024 * 1024:
        b = 512
    elif q_len >= 256:
        b = 256
    else:
        b = 128
    return BlockSizes(block_q=b, block_k_major=b, block_k=b, block_b=1)


@jax.jit(static_argnames=(
    "causal",
    "sm_scale",
    "sliding_window",
    "block_sizes",
    "vmem_limit_bytes",
    "debug",
), )
def encoder_only_flash_attention(
    q,  # [q_len, num_heads, head_size]
    k,  # [k_len, num_kv_heads, head_size]
    v,  # [k_len, num_kv_heads, head_size]
    seq_lens,  # [batch_size]
    alibi_slopes=None,  # [num_heads] or None
    *,
    causal: bool = False,
    sm_scale: float | None = None,
    sliding_window: int | None = None,
    block_sizes: BlockSizes | None = None,
    vmem_limit_bytes: int | None = None,
    debug: bool = False,
):
    # Get shapes
    q_len, num_heads, head_size = q.shape
    k_len, num_kv_heads, _ = k.shape
    assert k.shape == v.shape
    assert q_len == k_len, "For encoder_only, token lengths should be the same"

    if sm_scale is None:
        sm_scale = head_size**-0.5

    # Swap axes to head-first per kernel limit: [num_heads, num_tokens, head_dim]
    q_htd = q.swapaxes(0, 1)
    k_htd = k.swapaxes(0, 1)
    v_htd = v.swapaxes(0, 1)

    def pad_token(t: jax.Array, size) -> jax.Array:
        return jnp.pad(t, ((0, 0), (0, size), (0, 0)), constant_values=0)

    if block_sizes is None:
        block_sizes = _encoder_default_block_sizes(
            q_len, vmem_limit_bytes=vmem_limit_bytes)
    block_q = block_sizes.block_q
    block_k_major = block_sizes.block_k_major

    padded_len_q = align_to(q_len, block_q)
    padded_len_kv = align_to(k_len, block_k_major)

    q_pad_htd = pad_token(q_htd, padded_len_q - q_len)
    k_pad_htd = pad_token(k_htd, padded_len_kv - k_len)
    v_pad_htd = pad_token(v_htd, padded_len_kv - k_len)

    q_bhtd = jnp.expand_dims(q_pad_htd, axis=0)
    k_bhtd = jnp.expand_dims(k_pad_htd, axis=0)
    v_bhtd = jnp.expand_dims(v_pad_htd, axis=0)

    def build_segment_ids_and_bounds() -> tuple[SegmentIds, jax.Array | None]:
        max_num_seqs = seq_lens.shape[0]
        num_q_blks = padded_len_q // block_q
        num_kv_blks = padded_len_kv // block_k_major
        src = (seq_lens.astype(jnp.int32)
               if seq_lens.dtype.itemsize < 4 else seq_lens)
        lens = jnp.clip(src, 0, q_len).astype(jnp.int32)
        if max_num_seqs == 0:
            q_seg = jnp.full((1, padded_len_q), -1, dtype=jnp.int32)
            kv_seg = jnp.full((1, padded_len_kv), -2, dtype=jnp.int32)
            bounds = (jnp.zeros(
                (2 *
                 num_q_blks, ), dtype=jnp.int32) if num_kv_blks > 1 else None)
            return SegmentIds(q=q_seg, kv=kv_seg), bounds

        zero_2_max_num_seqs = jnp.arange(max_num_seqs + 1, dtype=jnp.int32)
        seq_lens_concat_zero = jnp.concatenate([
            lens,
            jnp.array([0], dtype=jnp.int32),
        ])
        raw_seg = jnp.repeat(
            zero_2_max_num_seqs,
            seq_lens_concat_zero,
            total_repeat_length=q_len,
        )
        # Assign disjoint sentinels to trailing padding so padding rows never
        # attend to real tokens or to each other (avoiding O(pad^2) work on
        # sparse buckets).
        is_pad = raw_seg >= max_num_seqs
        q_seg = jnp.pad(
            jnp.where(is_pad, -1, raw_seg),
            (0, padded_len_q - q_len),
            constant_values=-1,
        )[None, :]
        kv_seg = jnp.pad(
            jnp.where(is_pad, -2, raw_seg),
            (0, padded_len_kv - k_len),
            constant_values=-2,
        )[None, :]

        if num_kv_blks <= 1:
            return SegmentIds(q=q_seg, kv=kv_seg), None

        # Because requests are packed contiguously from token 0, each Q block's
        # real tokens only ever attend to KV blocks in [kv_lo, kv_hi). Purely-
        # padding Q blocks get [0, 0) and skip every KV block.
        cu = jnp.concatenate([
            jnp.zeros((1, ), dtype=jnp.int32),
            jnp.minimum(jnp.cumsum(lens, dtype=jnp.int32), q_len),
        ])
        total_real = cu[max_num_seqs]
        q_blk = jnp.arange(num_q_blks, dtype=jnp.int32)
        r_first = q_blk * block_q
        has_real = r_first < total_real
        r_first_safe = jnp.minimum(r_first, jnp.maximum(total_real - 1, 0))
        r_last_safe = jnp.maximum(
            jnp.minimum((q_blk + 1) * block_q, total_real) - 1, 0)
        seg_first = jnp.sum(r_first_safe[:, None] >= cu[None, 1:],
                            axis=1,
                            dtype=jnp.int32)
        seg_last = jnp.sum(r_last_safe[:, None] >= cu[None, 1:],
                           axis=1,
                           dtype=jnp.int32)
        seg_start = cu[jnp.minimum(seg_first, max_num_seqs)]
        seg_end = cu[jnp.minimum(seg_last + 1, max_num_seqs)]
        kv_lo = jnp.where(has_real, seg_start // block_k_major, 0)
        kv_hi = jnp.where(
            has_real,
            jnp.minimum((seg_end + block_k_major - 1) // block_k_major,
                        num_kv_blks),
            0,
        )
        bounds = jnp.concatenate([kv_lo, kv_hi], axis=0).astype(jnp.int32)
        return SegmentIds(q=q_seg, kv=kv_seg), bounds

    if sliding_window is not None:
        row_ids = jnp.arange(padded_len_q)[:, None]
        col_ids = jnp.arange(padded_len_kv)[None, :]
        mask = jnp.abs(row_ids - col_ids) <= sliding_window
        ab = jnp.where(mask, 0.0, -1e4).astype(q_bhtd.dtype)
        ab = jnp.expand_dims(ab, axis=(0, 1))
        ab = jnp.tile(ab, (1, num_heads, 1, 1))
    else:
        ab = None

    segment_ids, kv_block_bounds = build_segment_ids_and_bounds()

    # Symmetric (encoder) ALiBi is NOT materialized as a dense [H, T, T]
    # bias here (that is O(heads * T^2) HBM and OOMs at long context).
    # Instead the [num_heads] slopes are forwarded to the kernel, which
    # computes the per-tile bias inline from block indices. Cross-sequence
    # pairs in the concatenated ragged batch are masked by segment IDs, so
    # the global |i - j| formulation is correct per sequence.
    output_bhtd = flash_attention(
        q_bhtd,
        k_bhtd,
        v_bhtd,
        ab,
        segment_ids,
        alibi_slopes=alibi_slopes,
        kv_block_bounds=kv_block_bounds,
        causal=causal,
        sm_scale=sm_scale,
        block_sizes=block_sizes,
        vmem_limit_bytes=vmem_limit_bytes,
        debug=debug,
    )
    output_htd = jnp.squeeze(output_bhtd, axis=0)

    # Unpad and transpose back
    output = output_htd[:, :q_len, :].swapaxes(0, 1)
    return output


def calculate_vmem_usage_bytes(block_sizes: BlockSizes,
                               q_dtype,
                               kv_dtype,
                               d_model: int,
                               kv_seq_len: int,
                               ab=None,
                               segment_ids=None) -> int:
    """Estimates VMEM usage in bytes for the Flash Attention kernel.

    Args:
        block_sizes: Tile sizes parameterizing the kernel.
        q_dtype: Data type of the Query tensor (Q).
        kv_dtype: Data type of the Key (K) and Value (V) tensors.
        d_model: Core residual stream feature dimension (head dimension).
        kv_seq_len: Total sequence length of Key/Value.
        ab: Optional attention bias tensor.
        segment_ids: Optional segment IDs for masked attention.

    Returns:
        Estimated VMEM usage in bytes.
    """

    # 1. Get Hardware Info (Avoid hardcoded 128)
    tpu_info = pltpu.get_tpu_info()
    lane_count = tpu_info.num_lanes
    sublane_count = tpu_info.num_sublanes

    # 2. Derive Bytes programmatically (Robust against precision changes)
    q_bytes = jnp.dtype(q_dtype).itemsize
    kv_bytes = jnp.dtype(kv_dtype).itemsize
    logit_bytes = jnp.dtype(
        jnp.float32).itemsize  # Logits stay FP32 for precision

    # 3. Account for Hardware Padding/Tiling
    aligned_d_model = align_to(d_model, lane_count)

    # 4. Calculate Elements (Aligned)
    q_o_elements = block_sizes.block_b * block_sizes.block_q * aligned_d_model
    kv_elements = block_sizes.block_b * kv_seq_len * aligned_d_model
    logits_elements = block_sizes.block_q * kv_seq_len  # Often acts as a tile

    # 5. Convert to Bytes
    q_o_vmem = (q_o_elements * q_bytes) * 2  # Q and O
    kv_vmem = (kv_elements * kv_bytes) * 2  # K and V
    logits_vmem = (logits_elements * logit_bytes) * 2  # S and P

    # 6. Optional Inputs
    ab_vmem = 0
    if ab is not None:
        ab_bytes = jnp.dtype(ab.dtype).itemsize
        # Align according to actual kernel layout if tiled
        ab_vmem = block_sizes.block_b * block_sizes.block_q * kv_seq_len * ab_bytes

    segment_vmem = 0
    if segment_ids is not None:
        # Segment IDs are int32 (4 bytes)
        seg_bytes = jnp.dtype(jnp.int32).itemsize
        segment_vmem = (block_sizes.block_b * block_sizes.block_q * lane_count * seg_bytes) + \
                       (block_sizes.block_b * sublane_count * kv_seq_len * seg_bytes)

    return q_o_vmem + kv_vmem + logits_vmem + ab_vmem + segment_vmem


@jax.jit(static_argnames=[
    "causal",
    "sm_scale",
    "block_sizes",
    "vmem_limit_bytes",
    "debug",
])
def flash_attention(
    q,  # [batch_size, num_heads, q_seq_len, d_model]
    k,  # [batch_size, num_heads, kv_seq_len, d_model]
    v,  # [batch_size, num_heads, kv_seq_len, d_model]
    ab=None,  # [batch_size, num_heads, q_seq_len, kv_seq_len]
    segment_ids=None,  # q of [batch_size, q_seq_len] and kv of [batch_size, kv_seq_len]
    alibi_slopes=None,  # [num_heads] — symmetric ALiBi, computed in-kernel
    kv_block_bounds=None,  # Optional [2 * num_q_blocks] int32 (batch_size=1)
    *,
    causal: bool = False,
    sm_scale: float = 1.0,
    block_sizes: BlockSizes | None = None,
    vmem_limit_bytes: int | None = None,
    debug: bool = False,
):
    batch_size, num_heads, q_seq_len, d_model = q.shape
    batch_size_k, num_heads_k, kv_seq_len, d_model_k = k.shape
    batch_size_v, num_heads_v, kv_seq_len_v, d_model_v = v.shape
    if batch_size != batch_size_k or batch_size != batch_size_v:
        raise ValueError(
            f"Batch size mismatch: got {batch_size}, {batch_size_k} and"
            f" {batch_size_v} (for q, k, v respectively)")
    if num_heads != num_heads_k or num_heads != num_heads_v:
        raise ValueError(
            f"Head count mismatch: got {num_heads}, {num_heads_k},"
            f" {num_heads_v} (for q, k, v respectively)")
    if d_model != d_model_k:
        raise ValueError(
            f"Model dimension mismatch: got {d_model} and {d_model_k} (for q and k"
            " respectively)")
    if d_model != d_model_v:
        raise NotImplementedError(
            "V model dimension unequal to KV model dimension unsupported")
    if kv_seq_len != kv_seq_len_v:
        raise ValueError(
            f"KV sequence length mismatch: got {kv_seq_len} and {kv_seq_len_v}"
        )
    if ab is not None:
        if ab.shape != (batch_size, num_heads, q_seq_len, kv_seq_len):
            raise ValueError(
                f"Attention bias shape mismatch: expected ({batch_size=},"
                f" {num_heads=}, {q_seq_len=}, {kv_seq_len=}), got {ab.shape}")
    if alibi_slopes is not None:
        if alibi_slopes.shape != (num_heads, ):
            raise ValueError(
                f"ALiBi slopes shape mismatch: expected ({num_heads=},), got"
                f" {alibi_slopes.shape}")
    if segment_ids is not None:
        if segment_ids.q.shape != (batch_size, q_seq_len):
            raise ValueError(
                f"Q segment ids shape mismatch: expected ({batch_size=},"
                f" {q_seq_len=},), got {segment_ids.q.shape}")
        if segment_ids.kv.shape != (batch_size, kv_seq_len):
            raise ValueError(
                f"KV segment ids shape mismatch: expected ({batch_size=},"
                f" {kv_seq_len=},), got {segment_ids.kv.shape}")
    if block_sizes is None:
        tuned_params = get_tuned_params(
            TuningKey(
                batch_size=batch_size,
                num_heads=num_heads,
                q_seq_len=q_seq_len,
                kv_seq_len=kv_seq_len,
                head_dim=d_model,
                q_dtype=q.dtype.name,
                kv_dtype=k.dtype.name,
            ))
        if tuned_params is not None:
            block_sizes = BlockSizes(block_q=tuned_params.block_q,
                                     block_k_major=tuned_params.block_k_major,
                                     block_k=tuned_params.block_k,
                                     block_b=tuned_params.block_b)
        else:
            block_sizes = BlockSizes.get_default(batch_size, num_heads,
                                                 q_seq_len, kv_seq_len,
                                                 d_model)
            # Dynamically estimate VMEM to decide if we can use the single-step optimization.
            estimated_vmem = calculate_vmem_usage_bytes(
                block_sizes, q.dtype, k.dtype, d_model, kv_seq_len, ab,
                segment_ids)
            vmem_limit = pltpu.get_tpu_info(
            ).vmem_capacity_bytes if vmem_limit_bytes is None else vmem_limit_bytes
            if estimated_vmem <= vmem_limit * 0.9:
                # Override block_k/block_k_major to use `_flash_attention_kernel_single_batch_single_step`.
                block_sizes = BlockSizes(block_q=block_sizes.block_q,
                                         block_b=block_sizes.block_b,
                                         block_k_major=kv_seq_len,
                                         block_k=kv_seq_len)
    return _flash_attention(q, k, v, ab, segment_ids, alibi_slopes,
                            kv_block_bounds, False, causal, sm_scale,
                            block_sizes, vmem_limit_bytes, debug)


def _flash_attention(
    q,
    k,
    v,
    ab,
    segment_ids,
    alibi_slopes,
    kv_block_bounds,
    save_residuals,
    causal,
    sm_scale,
    block_sizes,
    vmem_limit_bytes,
    debug,
):
    return _flash_attention_impl(
        q,
        k,
        v,
        ab,
        segment_ids,
        alibi_slopes,
        kv_block_bounds,
        save_residuals,
        causal,
        sm_scale,
        block_sizes.block_b,
        block_sizes.block_q,
        block_sizes.block_k_major,
        block_sizes.block_k,
        vmem_limit_bytes,
        debug,
    )


MIN_BLOCK_SIZE = 128
TRANS_B_DIM_NUMBERS = (((1, ), (1, )), ((), ()))


def below_or_on_diag(r, r_blk_size, c, c_blk_size):
    # A block is considered below or on diagonal as long as the bottom left
    # corner of the block is below or on diagonal.
    return ((r + 1) * r_blk_size - 1) > (c * c_blk_size)


def _flash_attention_kernel(q_tile_ref, *args, **kwargs):
    block_b = q_tile_ref.shape[0]
    # If we're not going to tile the softmax, then we can avoid a bunch of VPU ops.
    if kwargs["block_k"] == kwargs["kv_seq_len"]:
        kernel = _flash_attention_kernel_single_batch_single_step
    else:
        kernel = _flash_attention_kernel_single_batch
    for batch_idx in range(block_b):
        kernel((batch_idx, 0), q_tile_ref, *args, **kwargs)


def _flash_attention_kernel_single_batch(
    batch_idx: tuple[int, ...],
    q_tile_ref,
    k_tile_ref,
    v_tile_ref,
    ab_tile_ref,
    q_segment_ids_tile_ref,
    kv_segment_ids_tile_ref,
    alibi_tile_ref,  # Input arrays
    o_tile_ref,  # Output arrays
    l_ref,
    m_ref,
    m_scratch_ref,
    l_scratch_ref,
    acc_scratch_ref,
    *,
    causal,
    sm_scale,
    block_k,
    kv_seq_len,
    mask_value,
    kv_bounds_ref=None,
    num_q_blocks: int | None = None,
):
    block_k_major = k_tile_ref.shape[2]
    block_q = q_tile_ref.shape[2]
    head_dim = q_tile_ref.shape[-1]

    kv_seq_idx = pl.program_id(3)

    @pl.when(kv_seq_idx == 0)
    def start_new_sequence():
        m_scratch_ref[batch_idx] = jnp.full(m_scratch_ref.shape[2:], -jnp.inf,
                                            jnp.float32)
        l_scratch_ref[batch_idx] = jnp.zeros(l_scratch_ref.shape[2:],
                                             jnp.float32)
        acc_scratch_ref[batch_idx] = jnp.zeros(acc_scratch_ref.shape[2:],
                                               jnp.float32)

    q_seq_idx = pl.program_id(2)
    if causal:
        should_run = below_or_on_diag(q_seq_idx, block_q, kv_seq_idx,
                                      block_k_major)
    else:
        should_run = True
    if kv_bounds_ref is not None:
        lo = kv_bounds_ref[q_seq_idx]
        hi = kv_bounds_ref[num_q_blocks + q_seq_idx]
        in_bounds = (kv_seq_idx >= lo) & (kv_seq_idx < hi)
        should_run = (in_bounds if should_run is True else
                      (should_run & in_bounds))

    @pl.when(should_run)
    def run():

        @pl.loop(0, block_k_major, step=block_k, unroll=True)
        def _body(start_k):
            m_prev = m_scratch_ref[batch_idx]
            l_prev = l_scratch_ref[batch_idx]
            q = q_tile_ref[batch_idx]  # [block_q, head_dim]
            k = k_tile_ref[(*batch_idx, pl.dslice(start_k, block_k),
                            slice(None))]  # [block_k, head_dim]

            s = jax.lax.dot_general(
                q, k, TRANS_B_DIM_NUMBERS,
                preferred_element_type=jnp.float32)  # [block_q, block_k]

            # Add attention bias if needed.
            # TODO: Should the attention bias be added before or after
            # multiplication by sm_scale?
            if ab_tile_ref is not None:
                ab = ab_tile_ref[(*batch_idx, pl.dslice(None),
                                  pl.dslice(start_k,
                                            block_k))].astype(jnp.float32)
                s += ab

            if sm_scale != 1.0:
                s *= sm_scale

            if alibi_tile_ref is not None:
                # Symmetric encoder ALiBi computed per tile from block
                # indices — bias = -slope_h * |row - col|, added to the
                # already-scaled logits (matches the JinaBert reference).
                slope = alibi_tile_ref[0, 0, 0]
                bias_shape = (block_q, block_k)
                arow_ids = jax.lax.broadcasted_iota(jnp.int32, bias_shape, 0)
                arow_ids += q_seq_idx * block_q
                acol_ids = jax.lax.broadcasted_iota(jnp.int32, bias_shape, 1)
                acol_ids += kv_seq_idx * block_k_major + start_k
                distance = jnp.abs(arow_ids - acol_ids).astype(jnp.float32)
                s -= slope * distance

            mask = None
            if q_segment_ids_tile_ref is not None:
                repeats, rem = divmod(block_k, NUM_LANES)
                if rem:
                    raise NotImplementedError(
                        f"kv block size must be a multiple of {NUM_LANES}")
                q_segment_ids = jnp.tile(q_segment_ids_tile_ref[batch_idx[0]],
                                         (1, repeats))  # [block_q, block_k].
                kv_segment_ids = kv_segment_ids_tile_ref[
                    batch_idx[0], :1,
                    pl.dslice(start_k, block_k)]  # [1, block_k].
                mask = jnp.equal(q_segment_ids,
                                 kv_segment_ids).astype(jnp.bool_)

            if causal:
                mask_shape = (block_q, block_k)
                row_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 0)
                row_ids += q_seq_idx * block_q
                col_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 1)
                col_ids += kv_seq_idx * block_k_major + start_k
                causal_mask = col_ids <= row_ids
                mask = (causal_mask if mask is None else jnp.logical_and(
                    mask, causal_mask))

            s = s if mask is None else s + jnp.where(mask, 0.0, mask_value)

            m_curr = jnp.max(s, axis=1)[:,
                                        None]  # Row max, shape [block_q, 1].
            m_next = jnp.maximum(m_prev, m_curr)  # Shape [block_q, 128].

            block_k_repeats, rem = divmod(block_k, MIN_BLOCK_SIZE)
            if rem:
                raise NotImplementedError(
                    f"{block_k=} should be a multiple of {MIN_BLOCK_SIZE}")
            p = jnp.exp(s - jnp.tile(m_next, (1, block_k_repeats)))

            alpha = jnp.exp(m_prev - m_next)  # Shape [block_q, 128].

            l_corr = alpha * l_prev

            l_next = jnp.sum(p, axis=1)[:,
                                        None] + l_corr  # Shape [block_q, 128]

            head_dim_repeats, rem = divmod(head_dim, MIN_BLOCK_SIZE)
            l_broadcast = lambda l: jnp.tile(l, (1, head_dim_repeats))
            if rem:
                if head_dim_repeats == 0:
                    l_broadcast = lambda l: l[:, :head_dim]
                else:
                    raise NotImplementedError(
                        f"{head_dim=} should be a multiple of {MIN_BLOCK_SIZE} if larger"
                    )
            l_scratch_ref[batch_idx] = l_next
            m_scratch_ref[batch_idx] = m_next

            l_next_inv_safe = jnp.where(l_next == 0.0, 1.0, 1.0 / l_next)
            acc_scratch_ref[batch_idx] *= l_broadcast(l_corr * l_next_inv_safe)
            v = v_tile_ref[(*batch_idx, pl.dslice(start_k,
                                                  block_k), slice(None))]
            o_curr = jax.lax.dot(p.astype(v.dtype),
                                 v,
                                 preferred_element_type=jnp.float32)
            acc_scratch_ref[batch_idx] += o_curr * l_broadcast(l_next_inv_safe)

    @pl.when(kv_seq_idx == (kv_seq_len // block_k_major) - 1)
    def store_output():
        o_tile_ref[batch_idx] = acc_scratch_ref[batch_idx].astype(
            o_tile_ref.dtype)
        if l_ref is not None:
            l_ref[batch_idx] = l_scratch_ref[batch_idx].astype(l_ref.dtype)
        if m_ref is not None:
            m_ref[batch_idx] = m_scratch_ref[batch_idx].astype(m_ref.dtype)


# ruff: noqa #731
# ruff: noqa #741
def _flash_attention_kernel_single_batch_single_step(
    batch_idx: tuple[int, ...],
    q_tile_ref,
    k_tile_ref,
    v_tile_ref,
    ab_tile_ref,
    q_segment_ids_tile_ref,
    kv_segment_ids_tile_ref,
    alibi_tile_ref,  # Input arrays
    o_tile_ref,  # Output arrays
    l_ref: Any | None = None,
    m_ref: Any | None = None,
    *,
    causal,
    sm_scale,
    block_k,
    kv_seq_len,
    mask_value,
):
    block_k_major = k_tile_ref.shape[2]
    block_q = q_tile_ref.shape[2]

    assert kv_seq_len == block_k_major == block_k

    q = q_tile_ref[batch_idx]  # [block_q, head_dim]
    k = k_tile_ref[batch_idx]  # [block_k, head_dim]
    s = jax.lax.dot_general(
        q, k, TRANS_B_DIM_NUMBERS,
        preferred_element_type=jnp.float32)  # [block_q, block_k]

    if ab_tile_ref is not None:
        s += ab_tile_ref[batch_idx].astype(jnp.float32)
    if sm_scale != 1.0:
        s *= sm_scale

    if alibi_tile_ref is not None:
        # Symmetric encoder ALiBi, computed per tile from block indices.
        # Single-step: the kv block spans the full kv_seq_len, so the col
        # offset is 0; rows are offset by the q block index.
        slope = alibi_tile_ref[0, 0, 0]
        bias_shape = (block_q, block_k)
        arow_ids = jax.lax.broadcasted_iota(jnp.int32, bias_shape, 0)
        arow_ids += pl.program_id(2) * block_q
        acol_ids = jax.lax.broadcasted_iota(jnp.int32, bias_shape, 1)
        distance = jnp.abs(arow_ids - acol_ids).astype(jnp.float32)
        s -= slope * distance

    mask = None
    if q_segment_ids_tile_ref is not None:
        repeats, rem = divmod(block_k, NUM_LANES)
        if rem:
            raise NotImplementedError(
                f"kv block size must be a multiple of {NUM_LANES}")
        q_segment_ids = q_segment_ids_tile_ref[
            batch_idx[0]]  # [block_q, NUM_LANES].
        q_segment_ids = jnp.tile(q_segment_ids,
                                 (1, repeats))  # [block_q, block_k].
        kv_segment_ids = kv_segment_ids_tile_ref[batch_idx[0], :
                                                 1]  # [1, block_k].
        mask = jnp.equal(q_segment_ids, kv_segment_ids).astype(jnp.bool_)

    if causal:
        q_seq_idx = pl.program_id(2)
        mask_shape = (block_q, block_k)
        row_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 0)
        row_ids += q_seq_idx * block_q
        col_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 1)
        causal_mask = col_ids <= row_ids
        mask = causal_mask if mask is None else jnp.logical_and(
            mask, causal_mask)
    s = s if mask is None else s + jnp.where(mask, 0.0, mask_value)

    m = jnp.max(s, axis=1)[:, None]
    p = jnp.exp(s - m)
    l = jnp.sum(p, axis=1)[:, None]
    p /= l

    if m_ref is not None:
        m_ref[batch_idx] = lax.broadcast_in_dim(m, m_ref.shape[2:], range(2))
    if l_ref is not None:
        l_ref[batch_idx] = lax.broadcast_in_dim(l, l_ref.shape[2:], range(2))

    v = v_tile_ref[batch_idx]
    o_tile_ref[batch_idx] = jax.lax.dot(
        p.astype(v.dtype), v,
        preferred_element_type=jnp.float32).astype(o_tile_ref.dtype)


def _bytes(x: jax.Array | jax.ShapeDtypeStruct) -> int:
    return math.prod(x.shape) * x.dtype.itemsize


def _fwd_cost_estimate(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    ab: jax.Array | None,
    segment_ids: SegmentIds | None,
    *,
    causal: bool,
    sm_scale: jax.Array | None,
    kernel_inputs_specs,
    kernel_outputs_specs,
) -> pl.CostEstimate | None:
    body_cost = pl.estimate_cost(mha_reference,
                                 q,
                                 k,
                                 v,
                                 ab,
                                 segment_ids,
                                 causal=causal,
                                 sm_scale=sm_scale)
    input_bytes = sum(_bytes(x) for x in jax.tree.leaves(kernel_inputs_specs))
    output_bytes = sum(
        _bytes(x) for x in jax.tree.leaves(kernel_outputs_specs))
    return pl.CostEstimate(
        flops=body_cost.flops,
        transcendentals=body_cost.transcendentals,
        bytes_accessed=input_bytes + output_bytes,
    )


def _flash_attention_impl(
    q,
    k,
    v,
    ab,
    segment_ids,
    alibi_slopes,
    kv_block_bounds,
    save_residuals,
    causal,
    sm_scale,
    block_b,
    block_q,
    block_k_major,
    block_k,
    vmem_limit_bytes,
    debug,
):
    batch_size, num_heads, q_seq_len, head_dim = q.shape
    _, _, kv_seq_len, _ = k.shape
    _verify_block("block_q",
                  "q_seq_len",
                  block_q,
                  q_seq_len,
                  should_divide=False)
    _verify_block("block_k_major", "kv_seq_len", block_k_major, kv_seq_len)
    _verify_block("block_k", "kv_seq_len", block_k, kv_seq_len)
    _verify_block("block_b", "batch", block_b, batch_size, should_divide=False)

    num_q_blocks = pl.cdiv(q_seq_len, block_q)
    if kv_block_bounds is not None:
        if batch_size != 1:
            raise ValueError(
                f"kv_block_bounds requires batch_size == 1, got {batch_size}")
        if kv_block_bounds.shape != (2 * num_q_blocks, ):
            raise ValueError(
                f"kv_block_bounds shape mismatch: expected "
                f"({2 * num_q_blocks},), got {kv_block_bounds.shape}")
        if not jnp.issubdtype(kv_block_bounds.dtype, jnp.integer):
            raise ValueError("kv_block_bounds must have an integer dtype, got "
                             f"{kv_block_bounds.dtype}")
        kv_block_bounds = kv_block_bounds.astype(jnp.int32)
    use_kv_bounds = (kv_block_bounds is not None and block_k != kv_seq_len)

    # TODO: Tile over heads as well.
    grid = (
        pl.cdiv(batch_size, block_b),
        num_heads,
        num_q_blocks,
        kv_seq_len // block_k_major,
    )

    def _kv_should_run(q_seq_index, kv_seq_index, bounds_ref):
        cond = (below_or_on_diag(q_seq_index, block_q, kv_seq_index,
                                 block_k_major) if causal else jnp.bool_(True))
        if bounds_ref is not None:
            lo = bounds_ref[q_seq_index]
            hi = bounds_ref[num_q_blocks + q_seq_index]
            cond = cond & (kv_seq_index >= lo) & (kv_seq_index < hi)
        return cond

    def q_index_map(batch_index, head_index, q_seq_index, _, *scalar_refs):
        del scalar_refs
        return (batch_index, head_index, q_seq_index, 0)

    def kv_index_map(batch_index, head_index, q_seq_index, kv_seq_index,
                     *scalar_refs):
        bounds_ref = scalar_refs[0] if scalar_refs else None
        if causal or bounds_ref is not None:
            # If the kv block is skipped, redirect to a constant valid block
            # (0) so Pallas's pipeline coalesces consecutive identical fetches
            # and skips redundant HBM DMAs.
            next_kv_index = lax.select(
                _kv_should_run(q_seq_index, kv_seq_index, bounds_ref),
                kv_seq_index,
                0,
            )
        else:
            next_kv_index = kv_seq_index
        return (batch_index, head_index, next_kv_index, 0)

    def ab_index_map(batch_index, head_index, q_seq_index, kv_seq_index,
                     *scalar_refs):
        bounds_ref = scalar_refs[0] if scalar_refs else None
        if causal or bounds_ref is not None:
            should_run = _kv_should_run(q_seq_index, kv_seq_index, bounds_ref)
            if causal and bounds_ref is None:
                # If the ab block is skipped, prefetch the next valid ab block,
                # i.e. the 0th kv to be used for the next block_q rows.
                next_q_index = lax.select(
                    should_run,
                    q_seq_index,
                    lax.select(q_seq_index == (q_seq_len // block_q) - 1, 0,
                               q_seq_index + 1),
                )
            else:
                next_q_index = q_seq_index
            next_kv_index = lax.select(should_run, kv_seq_index, 0)
        else:
            next_q_index = q_seq_index
            next_kv_index = kv_seq_index

        return (batch_index, head_index, next_q_index, next_kv_index)

    def o_index_map(batch_index, head_index, q_seq_index, _, *scalar_refs):
        del scalar_refs
        return (batch_index, head_index, q_seq_index, 0)

    def lm_index_map(batch_index, head_index, q_seq_index, _, *scalar_refs):
        del scalar_refs
        return (batch_index, head_index, q_seq_index, 0)

    base_kernel = functools.partial(
        _flash_attention_kernel,
        causal=causal,
        mask_value=DEFAULT_MASK_VALUE,
        sm_scale=sm_scale,
        block_k=block_k,
        kv_seq_len=kv_seq_len,
    )
    if use_kv_bounds:

        def kernel(kv_bounds_ref, q_tile_ref, *args):
            return base_kernel(q_tile_ref,
                               *args,
                               kv_bounds_ref=kv_bounds_ref,
                               num_q_blocks=num_q_blocks)
    else:
        kernel = base_kernel
    out_shape = jax.ShapeDtypeStruct(shape=q.shape, dtype=q.dtype)
    out_shape = [out_shape]
    out_specs = [pl.BlockSpec((block_b, 1, block_q, head_dim), o_index_map)]

    if block_k != kv_seq_len:
        m_scratch = pltpu.VMEM((block_b, 1, block_q, MIN_BLOCK_SIZE),
                               jnp.float32)
        l_scratch = pltpu.VMEM((block_b, 1, block_q, MIN_BLOCK_SIZE),
                               jnp.float32)
        acc_scratch = pltpu.VMEM((block_b, 1, block_q, head_dim), jnp.float32)
        scratch_shapes = [m_scratch, l_scratch, acc_scratch]
    else:
        scratch_shapes = []

    if save_residuals:
        out_specs = [
            *out_specs,
            pl.BlockSpec((block_b, 1, block_q, MIN_BLOCK_SIZE), lm_index_map),
            pl.BlockSpec((block_b, 1, block_q, MIN_BLOCK_SIZE), lm_index_map),
        ]
        l = jax.ShapeDtypeStruct(
            (batch_size, num_heads, q_seq_len, MIN_BLOCK_SIZE),
            dtype=jnp.float32)
        m = jax.ShapeDtypeStruct(
            (batch_size, num_heads, q_seq_len, MIN_BLOCK_SIZE),
            dtype=jnp.float32)
        out_shape = (*out_shape, l, m)
    else:
        out_specs = [*out_specs, None, None]
        out_shape = (*out_shape, None, None)

    ab_block_spec = (pl.BlockSpec(
        (block_b, 1, block_q,
         block_k_major), ab_index_map) if ab is not None else None)

    alibi_operand = None
    alibi_spec = None
    if alibi_slopes is not None:
        # Replicate each head's slope across a full [NUM_SUBLANES, NUM_LANES]
        # tile so the per-head block satisfies Mosaic's block-shape rule (last
        # two dims must equal the array dims or be multiples of 8/128) — same
        # pattern as the kv segment-ID operand. Total size is
        # num_heads * 8 * 128 floats — negligible. The bias itself is computed
        # inside the kernel per [block_q, block_k] tile from block indices, so
        # no O(T^2) tensor is ever materialized.
        alibi_operand = jnp.broadcast_to(
            alibi_slopes.astype(jnp.float32)[:, None, None],
            (num_heads, NUM_SUBLANES, NUM_LANES))

        def alibi_index_map(batch_index, head_index, q_seq_index, kv_seq_index,
                            *scalar_refs):
            del batch_index, q_seq_index, kv_seq_index, scalar_refs
            return (head_index, 0, 0)

        alibi_spec = pl.BlockSpec((1, NUM_SUBLANES, NUM_LANES),
                                  alibi_index_map)

    q_segment_ids_spec = kv_segment_ids_spec = None
    q_segment_ids = kv_segment_ids = None
    if segment_ids is not None:

        def q_segment_ids_index_map(batch_index, head_index, q_seq_index, _,
                                    *scalar_refs):
            del head_index, scalar_refs
            return (batch_index, q_seq_index, 0)

        def kv_segment_ids_index_map(batch_index, head_index, q_seq_index,
                                     kv_seq_index, *scalar_refs):
            del head_index
            bounds_ref = scalar_refs[0] if scalar_refs else None
            if causal or bounds_ref is not None:
                next_kv_index = lax.select(
                    _kv_should_run(q_seq_index, kv_seq_index, bounds_ref),
                    kv_seq_index,
                    0,
                )
            else:
                next_kv_index = kv_seq_index
            return (batch_index, 0, next_kv_index)

        q_segment_ids_spec = pl.BlockSpec((block_b, block_q, NUM_LANES),
                                          q_segment_ids_index_map)
        kv_segment_ids_spec = pl.BlockSpec(
            (block_b, NUM_SUBLANES, block_k_major), kv_segment_ids_index_map)

        q_segment_ids = jax.lax.broadcast_in_dim(
            segment_ids.q,
            (batch_size, q_seq_len, NUM_LANES),
            (
                0,
                1,
            ),
        )
        kv_segment_ids = jax.lax.broadcast_in_dim(
            segment_ids.kv,
            (batch_size, NUM_SUBLANES, kv_seq_len),
            (
                0,
                2,
            ),
        )

    in_specs = [
        pl.BlockSpec((block_b, 1, block_q, head_dim), q_index_map),
        pl.BlockSpec((block_b, 1, block_k_major, head_dim), kv_index_map),
        pl.BlockSpec((block_b, 1, block_k_major, head_dim), kv_index_map),
        ab_block_spec,
        q_segment_ids_spec,
        kv_segment_ids_spec,
        alibi_spec,
    ]

    call_args = (q, k, v, ab, q_segment_ids, kv_segment_ids, alibi_operand)
    if use_kv_bounds:
        call_args = (kv_block_bounds, *call_args)

    o, *aux = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1 if use_kv_bounds else 0,
            grid=grid,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
        ),
        out_shape=out_shape,
        debug=debug,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=(
                "parallel",
                "parallel",
                "parallel",
                "arbitrary",
            ),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        cost_estimate=_fwd_cost_estimate(
            q,
            k,
            v,
            ab,
            segment_ids,
            causal=causal,
            sm_scale=sm_scale,
            kernel_inputs_specs=(q, k, v, ab, q_segment_ids, kv_segment_ids,
                                 alibi_operand),
            kernel_outputs_specs=out_shape,
        ),
    )(*call_args)
    if save_residuals:
        l, m = (v[..., 0] for v in aux[-2:])
        return (o, l, m)
    else:
        return o


# For autograd testing.
def mha_reference_no_custom_vjp(
    q,
    k,
    v,
    ab: jax.Array | None = None,
    segment_ids: SegmentIds | None = None,
    *,
    causal: bool = False,
    mask_value: float = DEFAULT_MASK_VALUE,
    sm_scale: float = 1.0,
    save_residuals: bool = False,
):
    logits = jnp.einsum("bhqc,bhkc->bhqk", q, k)
    if ab is not None:
        logits += ab
    if sm_scale != 1.0:
        logits *= sm_scale

    mask = None
    if segment_ids is not None:
        mask = segment_ids.q[:, :, None] == segment_ids.kv[:, None, :]
        mask = mask[:, None, :, :]

    if causal:
        _, _, q_seq_len, _ = q.shape
        _, _, kv_seq_len, _ = k.shape
        mask_shape = (q_seq_len, kv_seq_len)
        row_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 0)
        col_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 1)
        causal_mask = (col_ids <= row_ids)[None, None, :, :]
        mask = causal_mask if mask is None else jnp.logical_and(
            mask, causal_mask)

    logits = logits if mask is None else logits + jnp.where(
        mask, 0.0, mask_value)

    m = logits.max(axis=-1)
    unnormalized = jnp.exp(logits - m[..., None])
    l = unnormalized.sum(axis=-1)
    weights = unnormalized / l[..., None]
    out = jnp.einsum("bhqk,bhkc->bhqc", weights, v)
    if save_residuals:
        return out, l, m
    return out


@jax.jit(static_argnames=["causal", "mask_value", "sm_scale"])
@jax.default_matmul_precision("bfloat16")
def mha_reference(
    q,
    k,
    v,
    ab,
    segment_ids: SegmentIds | None = None,
    causal: bool = False,
    mask_value: float = DEFAULT_MASK_VALUE,
    sm_scale=1.0,
):
    return _mha_reference(
        q,
        k,
        v,
        ab,
        segment_ids,
        causal=causal,
        mask_value=mask_value,
        sm_scale=sm_scale,
        save_residuals=False,
    )


def _mha_reference(
    q,
    k,
    v,
    ab,
    segment_ids: SegmentIds | None,
    causal: bool,
    mask_value: float,
    sm_scale: float,
    save_residuals: bool,
):
    return mha_reference_no_custom_vjp(
        q,
        k,
        v,
        ab,
        segment_ids,
        causal=causal,
        mask_value=mask_value,
        sm_scale=sm_scale,
        save_residuals=save_residuals,
    )


def _verify_block(block_name, dim_name, block, dim, should_divide=True):
    if block > dim:
        raise ValueError(
            f"{block_name}={block} should be smaller or equal to {dim_name}={dim}"
        )
    if should_divide and dim % block != 0:
        raise ValueError(
            f"{dim_name}={dim} should be divisible by {block_name}={block}")
