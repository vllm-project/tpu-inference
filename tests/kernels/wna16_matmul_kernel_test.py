# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax._src import test_util as jtu

from tpu_inference.kernels.wna16_matmul import kernel

jax.config.parse_flags_with_absl()


def _random_weight(key, k, n, group_size):
    """Symmetric int4 codes [k, n] in [-8, 7] and a bfloat16 group scale."""
    kc, ks = jax.random.split(key)
    codes = jax.random.randint(kc, (k, n), -8, 8, dtype=jnp.int32)
    groups = k // group_size if group_size else 1
    scale = jax.random.uniform(ks, (groups, n), jnp.float32, 0.5, 1.5) / 64
    return np.asarray(codes, np.int8), scale.astype(jnp.bfloat16)


def _reference(x, codes, scale, group_size):
    k, n = codes.shape
    rows = group_size or k
    w = (jnp.asarray(codes, jnp.float32).reshape(k // rows, rows, n) *
         scale.astype(jnp.float32)[:, None, :]).reshape(k, n)
    return jnp.dot(x.astype(jnp.float32), w, precision="highest")


class Wna16MatmulKernelTest(jtu.JaxTestCase):

    @parameterized.product(
        shape=[(1024, 1024), (2560, 1280)],
        group_size=[128, 256, 0],
        m=[1, 40, 300],
    )
    def test_matches_reference(self, shape, group_size, m):
        k, n = shape
        tiles = kernel.get_tile_sizes(k, n, group_size)
        if tiles is None:
            self.skipTest(f"unsupported {shape} {group_size}")
        tk, tn = tiles
        codes, scale = _random_weight(jax.random.key(0), k, n, group_size)
        x = jax.random.normal(jax.random.key(1), (m, k), jnp.bfloat16)
        w_packed = jnp.asarray(kernel.pack_weight(codes, tk, tn))
        w_scale = kernel.pack_scale(scale, tk, group_size)
        out = kernel.wna16_matmul(x,
                                  w_packed,
                                  w_scale,
                                  group_size=group_size,
                                  tk=tk,
                                  tn=tn,
                                  interpret=not jtu.is_device_tpu())
        self.assertEqual(out.shape, (m, n))
        self.assertEqual(out.dtype, x.dtype)
        ref = _reference(x, codes, scale, group_size)
        err = jnp.linalg.norm(out.astype(jnp.float32) - ref)
        self.assertLess(float(err / jnp.linalg.norm(ref)), 1e-2)

    @parameterized.product(group_size=[128, 256, 0], m=[3, 300])
    def test_multiple_tiles(self, group_size, m):
        # Small explicit tiles: several K steps (accumulator carry, scale slab
        # per step) and several N tiles (packing layout across tiles).
        k, n, tk, tn = 1536, 768, 512, 256
        codes, scale = _random_weight(jax.random.key(2), k, n, group_size)
        x = jax.random.normal(jax.random.key(3), (m, k), jnp.bfloat16)
        out = kernel.wna16_matmul(x,
                                  jnp.asarray(kernel.pack_weight(
                                      codes, tk, tn)),
                                  kernel.pack_scale(scale, tk, group_size),
                                  group_size=group_size,
                                  tk=tk,
                                  tn=tn,
                                  interpret=not jtu.is_device_tpu())
        ref = _reference(x, codes, scale, group_size)
        err = jnp.linalg.norm(out.astype(jnp.float32) - ref)
        self.assertLess(float(err / jnp.linalg.norm(ref)), 1e-2)

    def test_empty_batch(self):
        codes, scale = _random_weight(jax.random.key(0), 512, 256, 128)
        out = kernel.wna16_matmul(jnp.zeros((0, 512), jnp.bfloat16),
                                  jnp.asarray(
                                      kernel.pack_weight(codes, 512, 256)),
                                  kernel.pack_scale(scale, 512, 128),
                                  group_size=128,
                                  tk=512,
                                  tn=256,
                                  interpret=not jtu.is_device_tpu())
        self.assertEqual(out.shape, (0, 256))

    def test_tile_sizes(self):
        for k, n, g in ((4096, 4096, 128), (9728, 2560, 128),
                        (2560, 19456, 128), (2560, 1024, 0), (512, 256, 256)):
            tk, tn = kernel.get_tile_sizes(k, n, g)
            self.assertEqual((k % tk, n % tn, tk % 256, tn % 256), (0, ) * 4)
            self.assertEqual((tk // 2) % max(g, 1), 0)
            self.assertLessEqual(tk * tn // 2, 2 * 1024 * 1024)
        self.assertIsNone(kernel.get_tile_sizes(4096, 4096, 32))
        self.assertIsNone(kernel.get_tile_sizes(4096, 1000, 128))


if __name__ == "__main__":
    absltest.main(testLoader=jtu.JaxTestLoader())
