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

import dataclasses
import enum

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from tpu_inference.kernels.experimental.batched_rpa import utils


@dataclasses.dataclass(frozen=True)
class BlockSizes:
    """Tuning parameters for the RPA kernel.

    Attributes:
        bq_sz: Query block size.
        bq_c_sz: Query chunk block size for prefill.
        bkv_sz: Key/Value block size.
        batch_size: Batch size.
    """

    bq_sz: int
    bq_c_sz: int
    bkv_sz: int
    batch_size: int


@dataclasses.dataclass(frozen=True)
class ModelConfigs:
    """Model config that will always stay constant.

    Attributes:
        num_q_heads: Number of query attention heads.
        num_kv_heads: Number of key/value attention heads.
        head_dim: Dimensionality of each attention head.
        mask_value: Attention mask value for masked positions.
        sm_scale: Softmax scaling factor.
        soft_cap: Soft-capping threshold for attention logits.
        sliding_window: Size of the sliding attention window.
    """

    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    mask_value: float
    sm_scale: float = 1.0
    soft_cap: float | None = None
    sliding_window: int | None = None

    @property
    def num_q_heads_per_kv_head(self) -> int:
        return self.num_q_heads // self.num_kv_heads


class AttentionScope(enum.StrEnum):
    """Which KV positions to attend to.

    FULL:            attend all positions (default).
    CACHE_ONLY:      attend only cached tokens, skip new tokens.
    NEW_TOKENS_ONLY: attend only new tokens, skip cached tokens.
    """

    FULL = enum.auto()
    CACHE_ONLY = enum.auto()
    NEW_TOKENS_ONLY = enum.auto()


class KVLayout(enum.StrEnum):
    """Represents the different layouts for KV cache.

    - HEAD_ALONG_SUBLANE: Number of heads on sublane, head_dim on lane.
    - SEQ_ALONG_LANE: Sequence is packed along the lane, head_dim on sublane.
    """

    HEAD_ALONG_SUBLANE = enum.auto()
    SEQ_ALONG_LANE = enum.auto()

    @property
    def symbol(self) -> str:
        match self:
            case KVLayout.HEAD_ALONG_SUBLANE:
                return "snh"
            case KVLayout.SEQ_ALONG_LANE:
                return "nhs"


class RpaCase(enum.StrEnum):
    """Represents the different cases for Ragged Paged Attention.

    - DECODE: Sequences are in decode-only mode (q_len = 1).
    - PREFILL: Sequences are in prefill-only mode (q_len > 1, static). Note that
        Batched RPA folds PREFILL into MIXED, but the enum value is kept because
        distribution still has three entries and RPA v3 / MLA use it.
    - MIXED: Sequences can be a mix of prefill and decode (q_len > 1, dynamic).
    """

    DECODE = enum.auto()
    PREFILL = enum.auto()
    MIXED = enum.auto()

    @property
    def symbol(self) -> str:
        match self:
            case RpaCase.DECODE:
                return "d"
            case RpaCase.PREFILL:
                return "p"
            case RpaCase.MIXED:
                return "m"

    def get_range(
        self, distribution: jax.Array
    ) -> tuple[jax.typing.ArrayLike, jax.typing.ArrayLike]:
        assert distribution.shape == (3, )
        match self:
            case RpaCase.DECODE:
                return 0, distribution[0]
            case RpaCase.PREFILL:
                return distribution[0], distribution[1]
            case RpaCase.MIXED:
                return distribution[1], distribution[2]


# Inputs need three slots. The fetch for a tile is issued throughout the
# preceding tile rather than all at once at its start, so it cannot be waited
# on right away -- it needs one extra tile in flight for the DMA to land.
NUM_INPUT_SLOTS = 3

# Outputs only need two. The writeback issued at step N is waited at the top of
# step N + 2, which is exactly when slot N % 2 comes back around, so the DMA
# still gets all of step N + 1 to land.
NUM_OUTPUT_SLOTS = 2


@dataclasses.dataclass(frozen=True)
class ServingConfigs:
    """Serving config that can change depending on use cases."""

    num_seqs: int
    page_size: int
    total_q_tokens: int
    num_page_indices: int
    dtype_q: jnp.dtype
    dtype_kv: jnp.dtype
    dtype_out: jnp.dtype
    per_token_scale: bool | None = None
    per_token_scale_dtype: jnp.dtype | None = None
    scale_q: int | None = None
    scale_k: int | None = None
    scale_v: int | None = None
    kv_layout: KVLayout = KVLayout.HEAD_ALONG_SUBLANE
    smem_fraction_limit_for_schedule_generation: float = 0.33
    max_schedule_size_multiplier: int = 16
    decode_query_size: int = 1
    cp_group_size: int | None = None
    attention_scope: AttentionScope = AttentionScope.FULL
    return_lse: bool = False
    skip_kv_update: bool = False
    quantize_p: bool = False

    @property
    def matmuls_are_8bit(self) -> bool:
        """True when both the qk and pv matmuls run at the 8-bit MXU rate.

        The MXU picks its data format from the LHS operand alone, evaluated after
        any in-kernel cast. qk's LHS is q, which is cast down when scale_q is set.
        pv's LHS is p, which is cast down only when quantize_p is set.
        """
        kv_is_8bit = jnp.dtype(self.dtype_kv).itemsize == 1
        qk_is_8bit = jnp.dtype(
            self.dtype_q).itemsize == 1 or (self.scale_q is not None
                                            and kv_is_8bit)
        pv_is_8bit = self.quantize_p and kv_is_8bit
        return qk_is_8bit and pv_is_8bit

    def prefill_tile_caps(self, tpu_info) -> tuple[int | None, int | None]:
        """Returns (max_bq_sz, max_bkv_sz) for the prefill tile search.

        (None, None) means uncapped. See SFS_PREFILL_MAX_* and
        V6E_PREFILL_MAX_* for where the numbers come from.
        """
        if is_sfs(tpu_info):
            if self.matmuls_are_8bit:
                return SFS_PREFILL_MAX_BQ_SZ, SFS_PREFILL_MAX_BKV_SZ_8BIT
            return SFS_PREFILL_MAX_BQ_SZ, SFS_PREFILL_MAX_BKV_SZ_16BIT
        # Only the measured combination is capped on v6e: 16-bit matmuls and
        # the default KV layout.
        if (tpu_info.generation == 6 and not self.matmuls_are_8bit
                and self.kv_layout == KVLayout.HEAD_ALONG_SUBLANE):
            return V6E_PREFILL_MAX_BQ_SZ, V6E_PREFILL_MAX_BKV_SZ
        return None, None

    @property
    def max_decode_bkv_p_new(self) -> int:
        return 1 + pl.cdiv(self.decode_query_size - 1, self.page_size)

    @property
    def pages_per_seq(self) -> int:
        return self.num_page_indices // self.num_seqs

    @property
    def page_size_log2(self) -> int:
        return (self.page_size - 1).bit_length()

    @property
    def page_size_mask(self) -> int:
        return self.page_size - 1

    @property
    def packing_q(self) -> int:
        return utils.get_dtype_packing(self.dtype_q)

    @property
    def packing_kv(self) -> int:
        return utils.get_dtype_packing(self.dtype_kv)

    @property
    def scale_channels(self) -> int:
        if self.per_token_scale:
            assert self.per_token_scale_dtype is not None
            scale_bits = jax.dtypes.itemsize_bits(self.per_token_scale_dtype)
            kv_bits = jax.dtypes.itemsize_bits(self.dtype_kv)
            return max(1, scale_bits // kv_bits)
        return 0


def is_sfs(tpu_info) -> bool:
    """Returns True on Sunfish (TPU v8i).

    Accepts an enum or a string, since the unit tests mock chip_version with a
    plain string and a strict `==` against the enum would never match.
    """
    return tpu_info.generation == 8 and tpu_info.chip_version in (
        pltpu.ChipVersion.TPU_8I,
        "v8i",
        "8i",
    )


# Prefill tile caps on SFS. EMPIRICAL, not derived: the VMEM-driven search in
# wrapper.find_best_block_sizes picks bkv=2304 on SFS, which is well past the
# measured optimum, because prefill uses only ~6% of HBM bandwidth and a larger
# tile buys no bandwidth relief while causal-mask waste and the bq_sz * bkv_sz
# softmax intermediate both grow. The optimum depends on matmul precision.
# Measured kernel latency, Qwen3.5, TP=8, one 8500-token sequence,
# page_size=256, fp8 kv cache, prefill batch_size=2:
#
#   bkv            512       1024      2048      2304 (uncapped pick)
#   bf16, c512     366.2 us  414.5 us  480.3 us  536.6 us
#   fp8,  c512     266.4 us  250.2 us  288.7 us  458.4 us
#   fp8,  c128     259.2 us  244.1 us  237.1 us
#
# (c128 is what the threshold below picks for fp8 on this shape; the c512 rows
# are from the earlier hand-tuned sweep.) Batch size at a fixed tile is flat:
# fp8 c128 bkv=1024 gives 240.1 / 244.1 / 240.6 us at batch_size 1 / 2 / 4, and
# bkv=512 at batch_size 4 (same VMEM as bkv=1024 at 2) is 252.9 us, so more
# batch is not a substitute for a bigger kv tile.
#
# Caps must be multiples of the bkv stride (256 here). Other chips are
# unmeasured and stay uncapped.
# TODO(karangoel): the cap is not the optimum at c128: bkv=1536 / 2048 at
# batch_size=1 measured 225.1 / 229.0 us (-8% / -6% vs this cap), while
# bkv=2048 at batch_size=4 is 281.2 us and bkv=4096 at 1 is 316.1 us, so the
# surface has cliffs. Revisit the cap and prefill batch_size together, on
# multi-sequence prefill and the other models, before moving either; and
# re-measure when the per-block cost of the kernel changes (b/503493392
# softmax work).
SFS_PREFILL_MAX_BQ_SZ = 512
SFS_PREFILL_MAX_BKV_SZ_8BIT = 1024
SFS_PREFILL_MAX_BKV_SZ_16BIT = 512

# Prefill tile caps and compute-block budget on v6e. EMPIRICAL, not derived:
# uncapped, the VMEM-driven search in tuned_params.find_best_block_sizes grows
# bq = bkv to 512-1280 on v6e and the generic compute threshold (1500) then
# cuts bq_c down to 8-16, which makes prefill 1.2x-2.9x slower than RPA v3.
# Measured kernel latency per call (us) on v6e, bf16 q and kv, head_dim=128,
# max_model_len=2048, page_size=128, prefill batch_size=2. A is one 1024-token
# chunk at kv_len=1024; B is two sequences in one call (776 new tokens at
# kv_len=1800 and 248 at kv_len=248):
#
#   q heads / kv heads      32/8   28/4   12/2   8/1
#   A  RPA v3                 89     91     38    23
#   A  uncapped, T=1500      171    129    105    66
#   A  these caps, T=4096     85     82     40    24
#   B  RPA v3                172    162     70    50
#   B  uncapped, T=1500      290    191    172   105
#   B  these caps, T=4096    153    148     66    47
#
# With these caps the threshold picks bq_c = 32 / 32 / 64 / 128 for the four
# shapes. Both knobs matter. bq_c at bq=256, bkv=512 (32/8, A): c8 155, c16 91,
# c32 85, c64 86, c256 86, so the generic threshold's c8 keeps the full
# slowdown even when capped. bq at c32, bkv=512 (32/8, A): bq=512 118, bq=256
# 85. A longer context does not want a bigger kv tile: 1024 new tokens at
# kv_len=7168 (max_model_len=8192, page_size=256, 32/8) is 523 for RPA v3, 873
# uncapped, 405 with these caps and 399 with bkv=1024.
#
# The threshold is not the optimum for few heads: 8/1 on B measured c32 41,
# c64 43, c128 47 (the pick), c256 46. Only bf16 matmuls with the default KV
# layout were measured, so both the caps and the threshold apply only to
# 16-bit matmuls with HEAD_ALONG_SUBLANE (leaving SEQ_ALONG_LANE and 8-bit
# matmuls uncapped at the generic 1500 threshold). bkv must stay a multiple of
# the bkv stride (256 here).
V6E_PREFILL_MAX_BQ_SZ = 256
V6E_PREFILL_MAX_BKV_SZ = 512
V6E_PREFILL_COMPUTE_THRESHOLD = 4096


@dataclasses.dataclass(frozen=True, eq=True)
class RpaConfigs:
    block: BlockSizes
    model: ModelConfigs
    serve: ServingConfigs
    mode: RpaCase
    vmem_limit_bytes: int

    # Expose block sizes for ease of use.

    @property
    def bq_sz(self) -> int:
        return self.block.bq_sz

    @property
    def bq_c_sz(self) -> int:
        return self.block.bq_c_sz

    @property
    def bkv_sz(self) -> int:
        return self.block.bkv_sz

    @property
    def batch_size(self) -> int:
        return self.block.batch_size

    def seq_range(
        self, distribution: jax.Array
    ) -> tuple[jax.typing.ArrayLike, jax.typing.ArrayLike]:
        """Sequences this kernel call schedules.

        Batched RPA has no specialised prefill-only path, so MIXED also covers the
        prefill-only segment [distribution[0], distribution[1]).
        """
        if self.mode == RpaCase.DECODE:
            return 0, distribution[0]
        if self.mode == RpaCase.MIXED:
            return distribution[0], distribution[2]
        raise ValueError(
            f"Batched RPA does not dispatch {self.mode}; use MIXED.")

    # Define derived values.

    @property
    def max_steps_ub(self) -> int:
        """Get maximum upper bound of kernel steps based on SMEM limit."""

        fixed_bytes = 0
        fixed_bytes += self.serve.num_seqs  # kv_lens
        fixed_bytes += self.serve.num_seqs + 1  # cu_q_lens
        fixed_bytes += (self.serve.num_seqs * self.serve.pages_per_seq
                        )  # page_indices
        fixed_bytes += 3  # distribution
        fixed_bytes += self.block.batch_size  # lane_lengths
        fixed_bytes += 1  # actual_steps

        word_size_bytes = 4
        fixed_bytes *= word_size_bytes

        smem_limit_bytes = (
            pltpu.get_tpu_info().smem_capacity_bytes -
            32 * 1024) * self.serve.smem_fraction_limit_for_schedule_generation
        available_bytes = smem_limit_bytes - fixed_bytes

        # Per step per batch item:
        # s_idx, q_idx, k_idx, is_last_k, do_writeback: 5 * 4 = 20
        # dma_q: 2 * 4 = 8
        # dma_kv_cache: bkv_p_cache * 3 * 4 = 12 * bkv_p_cache
        # dma_kv_new: bkv_p_new * self.dma_kv_new_size * 4
        bytes_per_step = (28 + 12 * self.bkv_p_cache +
                          4 * self.dma_kv_new_size * self.bkv_p_new)
        bytes_per_step *= self.block.batch_size
        # Add 20 bytes for the 5 total_wait fields (total_wait_kv_in, total_wait_kv_out,
        # total_wait_q_in, total_wait_o_out, total_wait_lse_out) which are 1D arrays (not multiplied by batch_size).
        bytes_per_step += 20

        max_steps_ub = available_bytes // bytes_per_step

        num_lanes = pltpu.get_tpu_info().num_lanes
        max_steps_ub = max(1, max_steps_ub // num_lanes) * num_lanes
        return int(max_steps_ub)

    @property
    def bkv_p(self) -> int:
        return pl.cdiv(self.block.bkv_sz, self.serve.page_size)

    @property
    def bkv_p_cache(self) -> int:
        if self.mode == RpaCase.PREFILL:
            return 0
        return self.bkv_p

    @property
    def bkv_p_new(self) -> int:
        if self.mode == RpaCase.DECODE or self.block.bq_sz == 1:
            return min(self.serve.max_decode_bkv_p_new, self.bkv_p)
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return self.bkv_p + 1
        return self.bkv_p

    @property
    def bkv_stride(self) -> int:
        bkv_stride = pl.cdiv(self.model.num_kv_heads * 2,
                             self.serve.packing_kv)

        if utils.has_bank_conflicts(bkv_stride):
            bkv_stride += 1
        return bkv_stride

    @property
    def aligned_q_head_dim(self) -> int:
        num_lanes = pltpu.get_tpu_info().num_lanes
        return utils.align_to(self.model.head_dim, num_lanes)

    # Actual head dimension used for compute, does not include scale factors.
    @property
    def compute_kv_head_dim(self) -> int:
        num_lanes = pltpu.get_tpu_info().num_lanes
        num_sublanes = pltpu.get_tpu_info().num_sublanes
        kv_packing = utils.get_dtype_packing(self.serve.dtype_kv)
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return utils.align_to(self.model.head_dim,
                                  num_sublanes * kv_packing)
        return utils.align_to(self.model.head_dim, num_lanes)

    # Head dimension used for storing kv in VMEM, includes scale factors if
    # per_token_scale is enabled.
    @property
    def aligned_kv_head_dim(self) -> int:
        num_lanes = pltpu.get_tpu_info().num_lanes
        num_sublanes = pltpu.get_tpu_info().num_sublanes
        kv_packing = utils.get_dtype_packing(self.serve.dtype_kv)

        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            total_head_dim = self.model.head_dim
            if self.serve.dtype_kv == jnp.uint8:
                total_head_dim = total_head_dim // 2
            # If per-token scale is enabled, we need to add num_scale_channels to the
            # head dimension to account for the scale factor. Note that if per-token
            # scale is not enabled, self.serve.scale_channels is 0.
            total_head_dim += self.serve.scale_channels

            return utils.align_to(total_head_dim, num_sublanes * kv_packing)

        return utils.align_to(self.model.head_dim, num_lanes)

    @property
    def aligned_num_kv_heads_x2(self) -> int:
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return self.model.num_kv_heads * 2
        packing_kv = self.serve.packing_kv
        return utils.align_to(self.model.num_kv_heads * 2, packing_kv)

    @property
    def aligned_num_q_heads_per_kv_head(self) -> int:
        packing_q = self.serve.packing_q
        return utils.align_to(self.model.num_q_heads_per_kv_head, packing_q)

    @property
    def kv_hbm_stride(self) -> int:
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return self.model.num_kv_heads * 2
        kv_packing = utils.get_dtype_packing(self.serve.dtype_kv)
        return utils.align_to(self.model.num_kv_heads * 2,
                              kv_packing) // kv_packing

    @property
    def fuse_accum(self) -> bool:
        return self.mode == RpaCase.DECODE

    @property
    def kv_bytes_per_token(self) -> int:
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            num_elements = self.model.num_kv_heads * 2 * self.aligned_kv_head_dim
        else:
            num_elements = self.aligned_num_kv_heads_x2 * self.aligned_kv_head_dim
        # Calculate byte size using bits to account for subbyte dtypes like fp4.
        kv_dtype_bytes = utils.get_dtype_bits(self.serve.dtype_kv)
        return int(num_elements * kv_dtype_bytes) >> 3  # 8 bits per byte

    @property
    def q_bytes_per_token(self) -> int:
        q_dtype_bytes = utils.get_dtype_bits(self.serve.dtype_q)
        return int(
            self.model.num_kv_heads * self.aligned_num_q_heads_per_kv_head *
            self.aligned_q_head_dim * q_dtype_bytes) >> 3

    @property
    def o_bytes_per_token(self) -> int:
        out_dtype_bytes = utils.get_dtype_bits(self.serve.dtype_out)
        return int(
            self.model.num_kv_heads * self.aligned_num_q_heads_per_kv_head *
            self.aligned_q_head_dim * out_dtype_bytes) >> 3

    @property
    def q_vmem_shape(self):
        q_per_kv_packing = (self.aligned_num_q_heads_per_kv_head //
                            self.serve.packing_q)
        return (
            self.block.batch_size,
            self.model.num_kv_heads,
            self.block.bq_sz,
            q_per_kv_packing,
            self.serve.packing_q,
            self.aligned_q_head_dim,
        )

    @property
    def kv_token_align(self) -> int:
        """DMA token granularity: the 128-lane tile for SEQ_ALONG_LANE, else 1.

        SEQ_ALONG_LANE packs tokens along the lane dim, so every DMA token count
        must be a multiple of the 128-lane tile. HEAD_ALONG_SUBLANE puts tokens on
        the sublane dim, where single tokens are addressable.
        """
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return pltpu.get_tpu_info().num_lanes
        return 1

    @property
    def kv_vmem_lanes(self) -> int:
        """Lane-dim size of the KV VMEM buffer; SEQ_ALONG_LANE only."""
        # o = kv from cache, n = kv from new, - = pad. Each [] is a 128-lane cell:
        #
        #   want  [onnn][nnnn]
        #   got   [o---][---n][nnnn][nn--]
        #
        # because we fetch at 128-lane boundary, we need 2 extra padding slots
        return self.block.bkv_sz + 2 * self.kv_token_align

    @property
    def kv_vmem_shape(self):
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return (
                self.block.batch_size,
                self.model.num_kv_heads * 2,
                self.aligned_kv_head_dim // self.serve.packing_kv,
                self.serve.packing_kv,
                self.kv_vmem_lanes,
            )
        return (
            self.block.batch_size,
            self.block.bkv_sz,
            self.bkv_stride,
            self.serve.packing_kv,
            self.aligned_kv_head_dim,
        )

    @property
    def dma_kv_new_size(self) -> int:
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return 5
        if (self.serve.kv_layout == KVLayout.HEAD_ALONG_SUBLANE
                and self.serve.cp_group_size is not None):
            return 5
        return 4

    @property
    def lm_scratch_shape(self):
        num_lanes = pltpu.get_tpu_info().num_lanes
        return (
            self.model.num_kv_heads,
            self.block.bq_sz * self.aligned_num_q_heads_per_kv_head,
            num_lanes,
        )

    @property
    def lse_vmem_shape(self):
        num_lanes = pltpu.get_tpu_info().num_lanes
        q_per_kv_packing = (self.aligned_num_q_heads_per_kv_head //
                            self.serve.packing_q)
        return (
            self.block.batch_size,
            self.model.num_kv_heads,
            self.block.bq_sz,
            q_per_kv_packing,
            self.serve.packing_q,
            num_lanes,
        )

    @property
    def acc_scratch_shape(self):
        return (
            self.model.num_kv_heads,
            self.block.bq_sz * self.aligned_num_q_heads_per_kv_head,
            self.compute_kv_head_dim,
        )

    @property
    def max_schedule_size_multiplier(self) -> int:
        # By default, setting an upper bound of ~5x the SMEM capacity on schedule.
        return self.serve.max_schedule_size_multiplier

    def validate_inputs(
        self,
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        kv_cache: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        attention_sink: jax.Array | None = None,
    ):
        """Validate inputs to the RPA kernel statically."""

        if not q.ndim == k.ndim == v.ndim == 3:
            raise ValueError(
                f"Expected 3D array for {q.shape=}, {k.shape=}, {v.shape=}")
        if k.shape != v.shape:
            raise ValueError(f"Expected {k.shape=} to be equal to {v.shape=}")
        if not (q.shape[0] == k.shape[0] == v.shape[0]):
            raise ValueError(
                "Expected number of sequences in Q, K, and V to be the same, but got"
                f" {q.shape[0]=}, {k.shape[0]=}, and {v.shape[0]=}")
        expected_kv_head_dim = q.shape[2]
        if self.serve.dtype_kv == jnp.uint8:
            expected_kv_head_dim = q.shape[2] // 2

        if not (k.shape[2] == v.shape[2] == expected_kv_head_dim):
            raise ValueError(
                "Expected number of head dimensions in K and V to be"
                f" {expected_kv_head_dim} (matching Q shape {q.shape[2]} with"
                f" packing for {self.serve.dtype_kv}), but got {k.shape[2]=} and"
                f" {v.shape[2]=}")

        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            if self.serve.page_size % 128 != 0:
                raise ValueError(
                    "Expected page_size to be a multiple of 128 for SEQ_ALONG_LANE"
                    f" tile alignment, but got {self.serve.page_size=}")
            expected_kv_cache_shape = (
                kv_cache.shape[0],
                self.model.num_kv_heads * 2,
                self.aligned_kv_head_dim // self.serve.packing_kv,
                self.serve.packing_kv,
                self.serve.page_size,
            )
        else:
            expected_kv_cache_shape = (
                kv_cache.shape[0],
                self.serve.page_size,
                self.aligned_num_kv_heads_x2 // self.serve.packing_kv,
                self.serve.packing_kv,
                self.aligned_kv_head_dim,
            )

        if kv_cache.shape != expected_kv_cache_shape:
            raise ValueError(f"Expected {kv_cache.shape=} to be equal to"
                             f" {expected_kv_cache_shape=}")

        # If we are using per-token quantization, we expect the kv-cache scale to be
        # in VMEM, and so it will not be in the configs.
        if self.serve.per_token_scale:
            if self.serve.kv_layout != KVLayout.SEQ_ALONG_LANE:
                raise ValueError(
                    "Expected kv_layout=KVLayout.SEQ_ALONG_LANE when per_token_scale is"
                    f" True, but got {self.serve.kv_layout=}.")
            if self.serve.scale_k is not None or self.serve.scale_v is not None:
                raise ValueError(
                    "Expected scale_k and scale_v to be None when per_token_scale is"
                    " True.")

        if not (jnp.int32 == kv_lens.dtype == page_indices.dtype ==
                cu_q_lens.dtype == distribution.dtype):
            raise ValueError(
                f"Expected int32 dtype for {kv_lens.dtype=}, {page_indices.dtype=},"
                f" {cu_q_lens.dtype=}, {distribution.dtype=}")

        if not (kv_lens.ndim == page_indices.ndim == cu_q_lens.ndim == 1):
            raise ValueError(
                f"Expected 1D array for {kv_lens.shape=}, {page_indices.shape=},"
                f" {cu_q_lens.shape=}")

        max_num_seqs = kv_lens.shape[0]
        num_page_indices = page_indices.shape[0]
        if num_page_indices % max_num_seqs != 0:
            raise ValueError(
                f"Expected {num_page_indices=} to be divisible by {max_num_seqs=}."
            )
        if cu_q_lens.shape != (max_num_seqs + 1, ):
            raise ValueError(
                f"Expected {cu_q_lens.shape=} to be ({max_num_seqs + 1},).")
        if distribution.shape != (3, ):
            raise ValueError(f"Expected {distribution.shape=} to be (3,).")
        if attention_sink is not None:
            if attention_sink.shape != (self.model.num_q_heads, ):
                raise ValueError(f"Expected {attention_sink.shape=} to be"
                                 f" ({self.model.num_q_heads},).")
            if attention_sink.dtype != jnp.float32:
                raise ValueError(
                    f"Expected {attention_sink.dtype=} to be equal to {jnp.float32=}."
                )

        # Context Parallel Support
        if self.serve.cp_group_size is not None:
            if attention_sink is not None:
                raise ValueError(
                    "Context Parallel does not support attention sink")
            if self.serve.attention_scope == AttentionScope.FULL:
                raise ValueError(
                    "Context Parallel does not support AttentionScope.FULL"
                    " where cache is sharded but current tokens is sequential")
            if self.model.sliding_window is not None:
                raise ValueError(
                    "Context Parallel does not support sliding window right now"
                )

        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            bkv_sz = self.block.bkv_sz
            page_size = self.serve.page_size
            if bkv_sz % page_size != 0:
                raise NotImplementedError(
                    f"SEQ_ALONG_LANE expects {bkv_sz=} to be aligned to {page_size=}."
                )
