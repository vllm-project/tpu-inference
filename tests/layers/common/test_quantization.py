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

import functools

import jax
import jax.numpy as jnp
from absl.testing import absltest, parameterized
from jax._src import test_util as jtu

from tpu_inference.layers.common.quantization import (
    dequantize_tensor, dequantize_tensor_from_mxfp4_packed, quantize_kv,
    quantize_tensor, quantize_tensor_to_mxfp4_packed)


@jtu.with_config(jax_numpy_dtype_promotion="standard")
class QuantizationTest(jtu.JaxTestCase):

    def _skip_if_mxfp4_unsupported(self):
        if jax.default_backend() == "tpu" and not jtu.is_device_tpu_at_least(
                version=5):
            self.skipTest("mxfp4 requires CPU or TPUv5+")

    @parameterized.product(axis=[-1, 0, (0, 1)])
    def test_mxfp4_quantization(self, axis):
        self._skip_if_mxfp4_unsupported()

        key = jax.random.key(0)

        shape = (128, 128, 128)
        original = jax.random.normal(key, shape, jnp.bfloat16)

        tensor_q, scale = quantize_tensor_to_mxfp4_packed(original, axis)
        dequantized = dequantize_tensor_from_mxfp4_packed(
            tensor_q, scale, axis)

        self.assertAllClose(dequantized, original, rtol=0.5, atol=0.5)

    def test_mxfp4_e8m0_scale_roundtrip_exact(self):
        """Regression test for #3986: quantize with the stored e8m0 scale."""
        self._skip_if_mxfp4_unsupported()

        # abs_max = 8 -> exact scale 8/6 = 1.333 -> stored power-of-two scale = 2.
        # Under scale 2, [8, 3, -1, 1] map to exact e2m1 levels [4, 1.5, -0.5, 0.5].
        x = jnp.zeros((1, 32), jnp.float32).at[0, :4].set(
            jnp.array([8.0, 3.0, -1.0, 1.0], jnp.float32))
        tensor_q, scale = quantize_tensor_to_mxfp4_packed(x)
        dequantized = dequantize_tensor_from_mxfp4_packed(
            tensor_q, scale, out_dtype=jnp.float32)
        self.assertAllClose(dequantized[0, :4], x[0, :4], rtol=0.0, atol=0.0)

        # abs_max = 9 -> stored scale 2 -> 9/2 = 4.5 -> nearest e2m1 is 4 -> 8.0
        # (before the fix this returned 6.0).
        x9 = jnp.zeros((1, 32), jnp.float32).at[0, 0].set(9.0)
        t9, s9 = quantize_tensor_to_mxfp4_packed(x9)
        d9 = dequantize_tensor_from_mxfp4_packed(t9, s9, out_dtype=jnp.float32)
        self.assertEqual(float(d9[0, 0]), 8.0)

    @parameterized.product(
        axis=[-1, 0, (0, 1)],
        in_dtype=[jnp.bfloat16, jnp.float32],
    )
    def test_mxfp4_no_scale_shrinkage(self, axis, in_dtype):
        """Regression test for #3986: no up-to-2x magnitude shrinkage on normal data."""
        self._skip_if_mxfp4_unsupported()

        original = jax.random.normal(jax.random.key(0), (128, 128, 128),
                                     in_dtype)
        tensor_q, scale = quantize_tensor_to_mxfp4_packed(original, axis)
        dequantized = dequantize_tensor_from_mxfp4_packed(
            tensor_q, scale, axis, out_dtype=jnp.float32)
        orig_f32 = original.astype(jnp.float32)

        mag_ratio = float(
            jnp.abs(dequantized).mean() / jnp.abs(orig_f32).mean())
        rmse = float(jnp.sqrt(jnp.mean((dequantized - orig_f32)**2)))

        self.assertGreater(mag_ratio, 0.98)
        self.assertLess(mag_ratio, 1.02)
        self.assertLess(rmse, 0.15)

    def test_mxfp4_zero_and_tiny_blocks(self):
        """All-zero, tiny subnormal, and mixed subnormal+zero blocks stay finite."""
        self._skip_if_mxfp4_unsupported()

        zeros = jnp.zeros((2, 32), jnp.float32)
        tz, sz = quantize_tensor_to_mxfp4_packed(zeros)
        dz = dequantize_tensor_from_mxfp4_packed(tz, sz, out_dtype=jnp.float32)
        self.assertAllClose(dz, zeros, rtol=0.0, atol=0.0)

        tiny = jnp.full((1, 32), 1e-40, jnp.float32)
        tt, st = quantize_tensor_to_mxfp4_packed(tiny)
        dt = dequantize_tensor_from_mxfp4_packed(tt, st, out_dtype=jnp.float32)
        self.assertTrue(bool(jnp.all(jnp.isfinite(dt))))
        self.assertLess(float(jnp.max(jnp.abs(dt))), 1e-30)

        # Regression: mixed subnormal + zero block must not produce 0 * inf = NaN
        # in either pow2_scale=True (MXFP4) or pow2_scale=False (e.g. FP8).
        mixed = jnp.zeros((1, 32), jnp.float32).at[0, 0].set(1e-40)
        tm, sm = quantize_tensor_to_mxfp4_packed(mixed)
        dm = dequantize_tensor_from_mxfp4_packed(tm, sm, out_dtype=jnp.float32)
        self.assertTrue(bool(jnp.all(jnp.isfinite(dm))))
        self.assertLess(float(jnp.max(jnp.abs(dm))), 1e-30)

        q_fp8, s_fp8 = quantize_tensor(jnp.float8_e4m3fn, mixed, axis=-1)
        d_fp8 = dequantize_tensor(q_fp8, s_fp8, axis=-1, out_dtype=jnp.float32)
        self.assertTrue(bool(jnp.all(jnp.isfinite(d_fp8))))
        self.assertAllClose(d_fp8, jnp.zeros_like(mixed), rtol=0.0, atol=0.0)

    @parameterized.product(dtype=[jnp.float8_e4m3fn, jnp.int8],
                           axis=[None, -1, 1, (0, 1)])
    def test_quantization(self, dtype, axis):
        key = jax.random.key(0)

        shape = (128, 128, 128)
        original = jax.random.normal(key, shape, jnp.bfloat16)

        tensor_q, scale = quantize_tensor(dtype, original, axis)
        dequantized = dequantize_tensor(tensor_q, scale, axis)

        self.assertAllClose(dequantized, original, rtol=0.1, atol=0.1)

    @parameterized.product(dtype=[jnp.float8_e4m3fn, jnp.int8],
                           axis=[-1, 1],
                           block_size=[32, 64])
    def test_block_quantization(self, dtype, axis, block_size):
        key = jax.random.key(0)

        shape = (128, 128, 128)
        original = jax.random.normal(key, shape, jnp.bfloat16)

        tensor_q, scale = quantize_tensor(dtype, original, axis, block_size)
        dequantized = dequantize_tensor(tensor_q, scale, axis)

        self.assertAllClose(dequantized, original, rtol=0.1, atol=0.1)

    @parameterized.product(dtype=[jnp.float8_e4m3fn, jnp.int8],
                           axis=[(0, 1)],
                           block_size=[(32, 64)])
    def test_2d_block_quantization(self, dtype, axis, block_size):
        """Test 2D blockwise quantization."""
        key = jax.random.key(0)

        shape = (128, 128)
        original = jax.random.normal(key, shape, jnp.bfloat16)

        tensor_q, scale = quantize_tensor(dtype, original, axis, block_size)
        dequantized = dequantize_tensor(tensor_q,
                                        scale,
                                        axis,
                                        block_size=block_size)

        self.assertAllClose(dequantized, original, rtol=0.1, atol=0.1)

    @parameterized.product(dtype=[jnp.float8_e4m3fn, jnp.int8],
                           axis=[-1, 0, (0, 1)],
                           block_size=[32])
    def test_unaligned_dequantization(self, dtype, axis, block_size):
        key = jax.random.key(0)

        shape = (128, 128)
        original = jax.random.normal(key, shape, jnp.bfloat16)

        tensor_q, scale = quantize_tensor(dtype, original, axis, block_size)

        axes_tuple = (axis, ) if isinstance(axis, int) else axis
        axes = {ax + len(shape) if ax < 0 else ax for ax in axes_tuple}

        start_indices = (0, ) * len(shape)
        limit_indices = [100 if i in axes else s for i, s in enumerate(shape)]

        tensor_q_in = jax.lax.slice(tensor_q, start_indices, limit_indices)
        expected = jax.lax.slice(original, start_indices, limit_indices)

        dequantized = dequantize_tensor(tensor_q_in,
                                        scale,
                                        axis,
                                        block_size=(block_size, ) * len(axes))

        self.assertAllClose(dequantized, expected, rtol=0.1, atol=0.1)

    @parameterized.product(dtype=[jnp.float8_e4m3fn, jnp.int8],
                           axis=[(0, 1), (-1, 0)],
                           block_size=[32, (64, 32)])
    def test_multi_block_quantization(self, dtype, axis, block_size):
        key = jax.random.key(0)

        shape = (128, 128, 128)
        original = jax.random.normal(key, shape, jnp.bfloat16)

        tensor_q, scale = quantize_tensor(dtype, original, axis, block_size)
        dequantized = dequantize_tensor(tensor_q, scale, axis)

        self.assertAllClose(dequantized, original, rtol=0.1, atol=0.1)

    def test_unaligned_dequantization_missing_block_size_raises(self):
        key = jax.random.key(0)
        shape = (128, 128)

        original = jax.random.normal(key, shape, jnp.bfloat16)
        block_size = 32
        axis = 0

        tensor_q, scale = quantize_tensor(jnp.int8, original, axis, block_size)
        unaligned_tensor_q = jax.lax.slice(tensor_q, (0, 0), (99, 128))

        self.assertRaises(
            ValueError,
            functools.partial(dequantize_tensor, unaligned_tensor_q, scale,
                              axis))

    def test_unaligned_block_quantization_raises_error(self):
        key = jax.random.key(0)

        shape = (128, 128)
        tensor = jax.random.normal(key, shape, jnp.bfloat16)
        block_size = 100
        axis = 0

        self.assertRaises(
            ValueError,
            functools.partial(quantize_tensor, jnp.int8, tensor, axis,
                              block_size))

    @parameterized.product(kv_quant_dtype=[jnp.float8_e4m3fn, jnp.int8])
    def test_quantize_kv(self, kv_quant_dtype):
        """Tests the quantize_kv function with float8_e4m3fn dtype."""
        key = jax.random.key(0)

        shape = (128, 128)
        k_original = jax.random.normal(key, shape, jnp.bfloat16)
        v_original = jax.random.normal(key, shape, jnp.bfloat16)
        k_scale = 0.1
        v_scale = 0.2

        k_quantized, v_quantized = quantize_kv(
            kv_quant_dtype,
            k_original,
            v_original,
            k_scale,
            v_scale,
        )

        k_dequantized = k_quantized.astype(jnp.bfloat16) * k_scale
        v_dequantized = v_quantized.astype(jnp.bfloat16) * v_scale

        self.assertAllClose(k_dequantized, k_original, rtol=0.2, atol=0.2)
        self.assertAllClose(v_dequantized, v_original, rtol=0.2, atol=0.2)

    @parameterized.product(kv_quant_dtype=[jnp.float8_e4m3fn, jnp.int8])
    def test_quantize_k_only(self, kv_quant_dtype):
        """Tests the quantize_kv function with value=None."""
        key = jax.random.key(0)

        shape = (128, 128)
        k_original = jax.random.normal(key, shape, jnp.bfloat16)
        k_scale = 0.1

        k_quantized, v_quantized = quantize_kv(
            kv_quant_dtype,
            k_original,
            value=None,
            k_scale=k_scale,
        )

        k_dequantized = k_quantized.astype(jnp.bfloat16) * k_scale

        self.assertAllClose(k_dequantized, k_original, rtol=0.2, atol=0.2)
        self.assertIsNone(v_quantized)


if __name__ == "__main__":
    absltest.main(testLoader=jtu.JaxTestLoader())
