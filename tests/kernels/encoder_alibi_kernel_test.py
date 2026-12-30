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
"""Numerical tests for kernel-side symmetric (encoder) ALiBi.

Compares `encoder_only_flash_attention(..., alibi_slopes)` against a dense
jnp reference (scaled logits + symmetric ALiBi bias + segment masking) on
both kernel paths (multi-step kv loop and single-step). Requires TPU.
"""

import math
from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.sharding import Mesh

from tpu_inference.kernels.flash_attention.kernel import (
    BlockSizes, SegmentIds, _encoder_default_block_sizes,
    encoder_only_flash_attention, flash_attention)
from tpu_inference.layers.common.attention_interface import \
    encoder_only_attention
from tpu_inference.layers.common.attention_metadata import AttentionMetadata

jax.config.parse_flags_with_absl()


def _alibi_slopes(n_heads: int) -> list[float]:
    """Standard ALiBi slope schedule (matches JinaBert reference)."""

    def pow2_slopes(n):
        start = 2**(-(2**-(math.log2(n) - 3)))
        return [start * (start**i) for i in range(n)]

    if math.log2(n_heads).is_integer():
        return pow2_slopes(n_heads)
    closest = 2**math.floor(math.log2(n_heads))
    return (pow2_slopes(closest) +
            _alibi_slopes(2 * closest)[0::2][:n_heads - closest])


def _reference(q, k, v, seq_lens, slopes, sm_scale):
    """Dense softmax(sm_scale * qk^T - slope * |i - j| + segment mask) @ v."""
    total_len = q.shape[0]
    seg = np.full((total_len, ), len(seq_lens), dtype=np.int32)
    offset = 0
    for seq_idx, seq_len in enumerate(seq_lens):
        seg[offset:offset + seq_len] = seq_idx
        offset += seq_len
    seg = jnp.asarray(seg)
    # precision=HIGHEST: the kernel accumulates in float32; the default MXU
    # precision (bf16 multiplies) would add ~1e-3 error to the reference.
    logits = jnp.einsum(
        "qhd,khd->hqk", q, k, precision=jax.lax.Precision.HIGHEST).astype(
            jnp.float32) * sm_scale
    distance = jnp.abs(
        jnp.arange(total_len)[:, None] - jnp.arange(total_len)[None, :])
    logits = logits - slopes[:, None, None] * distance[None].astype(
        jnp.float32)
    mask = (seg[:, None] == seg[None, :])[None]
    logits = jnp.where(mask, logits, jnp.finfo(jnp.float32).min)
    probs = jax.nn.softmax(logits, axis=-1)
    return jnp.einsum("hqk,khd->qhd",
                      probs,
                      v.astype(jnp.float32),
                      precision=jax.lax.Precision.HIGHEST)


def _assert_close(out: np.ndarray, ref: np.ndarray) -> None:
    """Tolerances sized for TPU MXU precision.

    The kernel's f32 dots use default MXU precision (bf16 multiply passes),
    while the reference runs at Precision.HIGHEST — that alone yields ~1e-3
    to ~1e-2 elementwise noise after softmax (the no-alibi path shows the
    same). A real bias/indexing bug shifts logits by O(slope * block) and
    craters cosine similarity, so the cosine gate below is the functional
    check; the elementwise bound just caps outliers.
    """
    a, b = out.ravel(), ref.ravel()
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert cos > 0.9999, f"cosine similarity too low: {cos}"
    assert float(np.mean(np.abs(out - ref))) < 2e-3
    np.testing.assert_allclose(out, ref, atol=2e-2, rtol=2e-2)


class EncoderAlibiKernelTest(parameterized.TestCase):

    @parameterized.named_parameters(
        ("multi_step_ragged", 512, 8, 64, (200, 180, 100), 128, 128, 128),
        ("multi_step_split_k", 512, 8, 64, (200, 180, 100), 128, 256, 128),
        ("single_step_full", 512, 8, 64, (512, ), 128, 512, 512),
        ("multi_step_six_heads", 384, 6, 64, (131, 97), 128, 128, 128),
        ("long_context", 8192, 8, 64, (5000, 3000), 512, 512, 512),
    )
    def test_alibi_matches_dense_reference(self, total_len, num_heads,
                                           head_dim, seq_lens, block_q,
                                           block_k_major, block_k):
        rng = np.random.default_rng(0)
        q = jnp.asarray(rng.standard_normal((total_len, num_heads, head_dim)),
                        dtype=jnp.float32)
        k = jnp.asarray(rng.standard_normal((total_len, num_heads, head_dim)),
                        dtype=jnp.float32)
        v = jnp.asarray(rng.standard_normal((total_len, num_heads, head_dim)),
                        dtype=jnp.float32)
        slopes = jnp.asarray(_alibi_slopes(num_heads), dtype=jnp.float32)
        sm_scale = head_dim**-0.5
        block_sizes = BlockSizes(block_q=block_q,
                                 block_k_major=block_k_major,
                                 block_k=block_k,
                                 block_b=1)

        out = encoder_only_flash_attention(q,
                                           k,
                                           v,
                                           jnp.asarray(seq_lens,
                                                       dtype=jnp.int32),
                                           slopes,
                                           causal=False,
                                           sm_scale=sm_scale,
                                           block_sizes=block_sizes)
        ref = _reference(q, k, v, seq_lens, slopes, sm_scale)

        num_real = sum(seq_lens)  # padding rows carry garbage by design
        _assert_close(np.asarray(out[:num_real]), np.asarray(ref[:num_real]))

    def test_no_alibi_unchanged(self):
        """slopes=None must reproduce plain segment-masked attention."""
        rng = np.random.default_rng(1)
        q = jnp.asarray(rng.standard_normal((256, 4, 64)), dtype=jnp.float32)
        k = jnp.asarray(rng.standard_normal((256, 4, 64)), dtype=jnp.float32)
        v = jnp.asarray(rng.standard_normal((256, 4, 64)), dtype=jnp.float32)
        block_sizes = BlockSizes(block_q=128,
                                 block_k_major=128,
                                 block_k=128,
                                 block_b=1)
        out = encoder_only_flash_attention(q,
                                           k,
                                           v,
                                           jnp.asarray([256], dtype=jnp.int32),
                                           None,
                                           causal=False,
                                           sm_scale=64**-0.5,
                                           block_sizes=block_sizes)
        ref = _reference(q, k, v, (256, ), jnp.zeros((4, )), 64**-0.5)
        _assert_close(np.asarray(out), np.asarray(ref))

    @parameterized.named_parameters(
        ("default_blocks_interleaved_zeros", 1024, 8, 64,
         (200, 0, 300, 0, 180)),
        ("default_blocks_sparse_2048_in_4096", 4096, 8, 64, (2048, )),
        ("default_blocks_4x1024", 4096, 8, 64, (1024, 1024, 1024, 1024)),
        ("default_blocks_sum_exceeds_len", 512, 8, 64, (300, 400)),
        ("default_blocks_negative_seq_lens", 1024, 8, 64, (-5, 600, -1, 400)),
        ("default_blocks_non_aligned_q_len", 1500, 8, 64, (700, 600)),
        ("default_blocks_int32_overflow", 1024, 8, 64, (2**30, 2**30)),
    )
    def test_default_blocks_and_smem_bounds(self, total_len, num_heads,
                                            head_dim, seq_lens):
        rng = np.random.default_rng(2)
        q = jnp.asarray(rng.standard_normal((total_len, num_heads, head_dim)),
                        dtype=jnp.float32)
        k = jnp.asarray(rng.standard_normal((total_len, num_heads, head_dim)),
                        dtype=jnp.float32)
        v = jnp.asarray(rng.standard_normal((total_len, num_heads, head_dim)),
                        dtype=jnp.float32)
        slopes = jnp.asarray(_alibi_slopes(num_heads), dtype=jnp.float32)
        sm_scale = head_dim**-0.5

        out = encoder_only_flash_attention(q,
                                           k,
                                           v,
                                           jnp.asarray(seq_lens,
                                                       dtype=jnp.int32),
                                           slopes,
                                           causal=False,
                                           sm_scale=sm_scale,
                                           block_sizes=None)
        eff = []
        rem = total_len
        for n in seq_lens:
            take = max(0, min(n, rem))
            eff.append(take)
            rem -= take
        ref = _reference(q, k, v, tuple(eff), slopes, sm_scale)
        num_real = sum(eff)
        self.assertTrue(np.all(np.isfinite(np.asarray(out))))
        _assert_close(np.asarray(out[:num_real]), np.asarray(ref[:num_real]))

    def test_encoder_only_attention_alibi_sharded_wrapper(self):
        """encoder_only_attention must shard alibi_slopes along the model axis
        and match encoder_only_flash_attention with and without slopes."""
        rng = np.random.default_rng(6)
        total_len, num_heads, head_dim = 512, 8, 64
        q = jnp.asarray(rng.standard_normal((total_len, num_heads, head_dim)),
                        dtype=jnp.float32)
        k = jnp.asarray(rng.standard_normal((total_len, num_heads, head_dim)),
                        dtype=jnp.float32)
        v = jnp.asarray(rng.standard_normal((total_len, num_heads, head_dim)),
                        dtype=jnp.float32)
        seq_lens = jnp.asarray([200, 180, 100], dtype=jnp.int32)
        slopes = jnp.asarray(_alibi_slopes(num_heads), dtype=jnp.float32)
        sm_scale = head_dim**-0.5
        md = AttentionMetadata(
            input_positions=jnp.arange(total_len, dtype=jnp.int32),
            seq_lens=seq_lens,
        )
        devices = jax.devices()
        mesh_sizes = [1, 2] if len(devices) >= 2 else [1]
        num_real = int(jnp.sum(seq_lens))
        for size in mesh_sizes:
            mesh = Mesh(np.array(devices[:size]), axis_names=("model", ))
            out_alibi = encoder_only_attention(q,
                                               k,
                                               v,
                                               md,
                                               mesh,
                                               sm_scale=sm_scale,
                                               alibi_slopes=slopes)
            ref_alibi = encoder_only_flash_attention(q,
                                                     k,
                                                     v,
                                                     seq_lens,
                                                     slopes,
                                                     causal=False,
                                                     sm_scale=sm_scale)
            np.testing.assert_allclose(np.asarray(out_alibi[:num_real]),
                                       np.asarray(ref_alibi[:num_real]),
                                       atol=1e-5,
                                       rtol=1e-5)
            out_no_alibi = encoder_only_attention(q,
                                                  k,
                                                  v,
                                                  md,
                                                  mesh,
                                                  sm_scale=sm_scale,
                                                  alibi_slopes=None)
            ref_no_alibi = encoder_only_flash_attention(q,
                                                        k,
                                                        v,
                                                        seq_lens,
                                                        None,
                                                        causal=False,
                                                        sm_scale=sm_scale)
            np.testing.assert_allclose(np.asarray(out_no_alibi[:num_real]),
                                       np.asarray(ref_no_alibi[:num_real]),
                                       atol=1e-5,
                                       rtol=1e-5)

    def test_empty_warmup_step_is_finite_zero(self):
        rng = np.random.default_rng(3)
        slopes = jnp.asarray(_alibi_slopes(8), dtype=jnp.float32)
        for q_len, expect_zero in ((256, False), (2048, True)):
            q = jnp.asarray(rng.standard_normal((q_len, 8, 64)),
                            dtype=jnp.float32)
            k = jnp.asarray(rng.standard_normal((q_len, 8, 64)),
                            dtype=jnp.float32)
            v = jnp.asarray(rng.standard_normal((q_len, 8, 64)),
                            dtype=jnp.float32)
            for seq_lens in (jnp.zeros(
                (8, ), dtype=jnp.int32), jnp.zeros((0, ), dtype=jnp.int32)):
                out = encoder_only_flash_attention(q,
                                                   k,
                                                   v,
                                                   seq_lens,
                                                   slopes,
                                                   causal=False,
                                                   sm_scale=64**-0.5,
                                                   block_sizes=None)
                out_np = np.asarray(out)
                self.assertTrue(np.all(np.isfinite(out_np)))
                if expect_zero:
                    # Multi-step path skips every KV block via kv_block_bounds
                    # and writes the zero-initialized output accumulator. The
                    # single-step path (q_len=256, block_k == kv_seq_len) runs
                    # softmax over uniformly masked logits, which is finite.
                    np.testing.assert_array_equal(out_np, 0.0)

    def test_sliding_window_and_causal_with_smem_bounds(self):
        rng = np.random.default_rng(5)
        total_len, num_heads, head_dim = 1024, 4, 64
        q = jnp.asarray(rng.standard_normal((total_len, num_heads, head_dim)),
                        dtype=jnp.float32)
        k = jnp.asarray(rng.standard_normal((total_len, num_heads, head_dim)),
                        dtype=jnp.float32)
        v = jnp.asarray(rng.standard_normal((total_len, num_heads, head_dim)),
                        dtype=jnp.float32)
        seq_lens = jnp.asarray([512, 384], dtype=jnp.int32)
        sm_scale = head_dim**-0.5
        block_sizes = BlockSizes(block_q=256,
                                 block_k_major=256,
                                 block_k=256,
                                 block_b=1)
        out_sw = encoder_only_flash_attention(q,
                                              k,
                                              v,
                                              seq_lens,
                                              None,
                                              causal=False,
                                              sm_scale=sm_scale,
                                              sliding_window=128,
                                              block_sizes=block_sizes)
        out_causal = encoder_only_flash_attention(q,
                                                  k,
                                                  v,
                                                  seq_lens,
                                                  None,
                                                  causal=True,
                                                  sm_scale=sm_scale,
                                                  block_sizes=block_sizes)
        # Compare against dense references per sequence.
        off = 0
        for n in (512, 384):
            qs = q[off:off + n].swapaxes(0, 1)
            ks = k[off:off + n].swapaxes(0, 1)
            vs = v[off:off + n].swapaxes(0, 1)
            logits = jnp.einsum(
                "hqd,hkd->hqk", qs, ks,
                precision=jax.lax.Precision.HIGHEST) * sm_scale
            pos = jnp.arange(n)
            dist = jnp.abs(pos[:, None] - pos[None, :])
            sw_logits = logits + jnp.where(dist <= 128, 0.0, -1e4)[None]
            ref_sw = jnp.einsum("hqk,hkd->hqd",
                                jax.nn.softmax(sw_logits, axis=-1),
                                vs,
                                precision=jax.lax.Precision.HIGHEST).swapaxes(
                                    0, 1)
            _assert_close(np.asarray(out_sw[off:off + n]), np.asarray(ref_sw))
            causal_mask = pos[:, None] >= pos[None, :]
            c_logits = jnp.where(causal_mask[None], logits,
                                 jnp.finfo(jnp.float32).min)
            ref_c = jnp.einsum("hqk,hkd->hqd",
                               jax.nn.softmax(c_logits, axis=-1),
                               vs,
                               precision=jax.lax.Precision.HIGHEST).swapaxes(
                                   0, 1)
            _assert_close(np.asarray(out_causal[off:off + n]),
                          np.asarray(ref_c))
            off += n

    def test_kv_block_bounds_validation_and_vmem_cap(self):
        self.assertEqual(
            _encoder_default_block_sizes(2048,
                                         vmem_limit_bytes=16 * 1024 *
                                         1024).block_q,
            256,
        )
        # v5e (32 MiB physical VMEM): when vmem_limit_bytes is None, Mosaic
        # uses a 16 MiB default scoped VMEM limit, so the heuristic halves
        # physical VMEM (<128 MiB) and selects 256x256 instead of 512x512.
        with mock.patch(
                "tpu_inference.kernels.flash_attention.kernel.pltpu.get_tpu_info",
                return_value=SimpleNamespace(vmem_capacity_bytes=32 * 1024 *
                                             1024),
        ):
            self.assertEqual(
                _encoder_default_block_sizes(2048,
                                             vmem_limit_bytes=None).block_q,
                256,
            )
            self.assertEqual(
                _encoder_default_block_sizes(2048,
                                             vmem_limit_bytes=32 * 1024 *
                                             1024).block_q,
                512,
            )
        # v6e (128 MiB physical VMEM) keeps 512x512 with vmem_limit_bytes=None.
        with mock.patch(
                "tpu_inference.kernels.flash_attention.kernel.pltpu.get_tpu_info",
                return_value=SimpleNamespace(vmem_capacity_bytes=128 * 1024 *
                                             1024),
        ):
            self.assertEqual(
                _encoder_default_block_sizes(2048,
                                             vmem_limit_bytes=None).block_q,
                512,
            )
        q = jnp.zeros((2, 4, 256, 64), jnp.float32)
        k = jnp.zeros((2, 4, 256, 64), jnp.float32)
        v = jnp.zeros((2, 4, 256, 64), jnp.float32)
        bs = BlockSizes(block_q=128, block_k_major=128, block_k=128, block_b=1)
        with self.assertRaisesRegex(ValueError, "batch_size == 1"):
            flash_attention(q,
                            k,
                            v,
                            kv_block_bounds=jnp.zeros((4, ), jnp.int32),
                            block_sizes=bs)
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            flash_attention(q[:1],
                            k[:1],
                            v[:1],
                            kv_block_bounds=jnp.zeros((2, ), jnp.int32),
                            block_sizes=bs)
        with self.assertRaisesRegex(ValueError, "integer dtype"):
            flash_attention(q[:1],
                            k[:1],
                            v[:1],
                            kv_block_bounds=jnp.zeros((4, ), jnp.float32),
                            block_sizes=bs)

    def test_non_monotonic_segment_ids_in_shared_flash_attention(self):
        # Vision models (e.g. Qwen2.5-VL) pass non-monotonic segment_ids such
        # as [1..K, 0, 0] to shared `flash_attention` without kv_block_bounds.
        rng = np.random.default_rng(4)
        t_len, num_heads, head_dim = 512, 4, 64
        q = jnp.asarray(rng.standard_normal((1, num_heads, t_len, head_dim)),
                        dtype=jnp.float32)
        k = jnp.asarray(rng.standard_normal((1, num_heads, t_len, head_dim)),
                        dtype=jnp.float32)
        v = jnp.asarray(rng.standard_normal((1, num_heads, t_len, head_dim)),
                        dtype=jnp.float32)
        seg_arr = np.array([1] * 160 + [2] * 200 + [0] * 152, dtype=np.int32)
        seg = SegmentIds(q=jnp.asarray(seg_arr[None, :]),
                         kv=jnp.asarray(seg_arr[None, :]))
        block_sizes = BlockSizes(block_q=128,
                                 block_k_major=128,
                                 block_k=128,
                                 block_b=1)
        out = flash_attention(q,
                              k,
                              v,
                              segment_ids=seg,
                              causal=False,
                              sm_scale=head_dim**-0.5,
                              block_sizes=block_sizes)
        # Dense reference over the exact same non-monotonic segment IDs.
        logits = jnp.einsum(
            "bhqd,bhkd->bhqk", q, k,
            precision=jax.lax.Precision.HIGHEST).astype(
                jnp.float32) * (head_dim**-0.5)
        mask = (seg_arr[:, None] == seg_arr[None, :])[None, None]
        logits = jnp.where(mask, logits, jnp.finfo(jnp.float32).min)
        probs = jax.nn.softmax(logits, axis=-1)
        ref = jnp.einsum("bhqk,bhkd->bhqd",
                         probs,
                         v,
                         precision=jax.lax.Precision.HIGHEST)
        _assert_close(np.asarray(out), np.asarray(ref))


if __name__ == "__main__":
    absltest.main()
