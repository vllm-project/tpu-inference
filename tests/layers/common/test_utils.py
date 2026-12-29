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

from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax._src import test_util as jtu
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from tpu_inference import envs
from tpu_inference.layers.common.utils import (general_device_put,
                                               truncate_sharded_tensor)


class UtilsTest(jtu.JaxTestCase):

    def setUp(self):
        super().setUp()
        devices = jax.local_devices()
        # Create a mesh with available devices.
        # If running on CPU with 1 device, mesh will be (1, 1).
        self.num_devices = len(devices)
        mesh_shape = (self.num_devices, 1)
        self.mesh = Mesh(np.array(devices).reshape(mesh_shape), ('x', 'y'))
        self.sharding = NamedSharding(self.mesh, P('x', 'y'))

    def test_general_device_put_single_tensor(self):
        tensor = jnp.ones((8, 8))
        with mock.patch.object(envs, 'TPU_MULTIHOST_BACKEND', ''):
            result = general_device_put(tensor, self.sharding)

        self.assertIsInstance(result, jax.Array)
        self.assertEqual(result.sharding, self.sharding)
        self.assertAllClose(result, tensor)

    def test_general_device_put_pytree(self):
        t1 = jnp.ones((8, 8))
        t2 = jnp.zeros((16, 4))
        tree = {'a': t1, 'b': [t2, t1]}

        with mock.patch.object(envs, 'TPU_MULTIHOST_BACKEND', ''):
            result = general_device_put(tree, self.sharding)

        self.assertIsInstance(result, dict)
        self.assertIsInstance(result['a'], jax.Array)
        self.assertIsInstance(result['b'], list)
        self.assertEqual(result['a'].sharding, self.sharding)
        self.assertEqual(result['b'][0].sharding, self.sharding)
        self.assertAllClose(result['a'], t1)

    def test_general_device_put_pytree_is_one_device_put(self):
        """A host pytree goes to the devices with one jax.device_put call,
        with the values and sharding of per-leaf puts."""
        tree = (np.arange(64, dtype=np.float32).reshape(8, 8),
                np.full((8, 4), 3,
                        dtype=np.int32), [np.ones((8, 2), dtype=np.float32)])

        with mock.patch.object(envs, 'TPU_MULTIHOST_BACKEND', ''), \
                mock.patch.object(jax, 'device_put',
                                  wraps=jax.device_put) as device_put:
            result = general_device_put(tree, self.sharding)

        device_put.assert_called_once()
        for got, want in zip(jax.tree_util.tree_leaves(result),
                             jax.tree_util.tree_leaves(tree)):
            self.assertEqual(got.sharding, self.sharding)
            self.assertEqual(got.dtype, want.dtype)
            np.testing.assert_array_equal(np.asarray(got), want)

    # Both multi-host backends ("ray" and bare jax.distributed "spmd") take
    # the jax.make_array_from_callback path.
    @parameterized.parameters('ray', 'spmd')
    def test_general_device_put_multihost_passes_dtype(self, backend):
        # A host that owns no shard never calls the callback, so the dtype
        # must be passed explicitly.
        tensor = jnp.ones((8, 8), dtype=jnp.bfloat16)

        with mock.patch.object(envs, 'TPU_MULTIHOST_BACKEND', backend):
            with mock.patch('jax.make_array_from_callback') as mock_make_array:
                mock_make_array.return_value = tensor

                general_device_put(tensor, self.sharding)

                _, kwargs = mock_make_array.call_args
                self.assertEqual(kwargs['dtype'], jnp.bfloat16)

    @parameterized.parameters('ray', 'spmd')
    def test_general_device_put_multihost_single_tensor(self, backend):
        tensor = jnp.ones((8, 8))

        with mock.patch.object(envs, 'TPU_MULTIHOST_BACKEND', backend):
            with mock.patch('jax.make_array_from_callback') as mock_make_array:
                mock_make_array.return_value = tensor

                result = general_device_put(tensor, self.sharding)

                mock_make_array.assert_called_once()
                args, _ = mock_make_array.call_args
                self.assertEqual(args[0], tensor.shape)
                self.assertEqual(args[1], self.sharding)
                # Check that x_split contains device_put result
                # Since we didn't mock device_put, it runs on the tensor slice.
                # We can check the length of x_split
                self.assertAllClose(result, tensor)

    @parameterized.parameters('ray', 'spmd')
    def test_general_device_put_multihost_pytree(self, backend):
        t1 = jnp.ones((8, 8))
        tree = [t1, t1]

        with mock.patch.object(envs, 'TPU_MULTIHOST_BACKEND', backend):
            with mock.patch('jax.make_array_from_callback') as mock_make_array:
                mock_make_array.return_value = t1

                result = general_device_put(tree, self.sharding)

                self.assertEqual(mock_make_array.call_count, 2)
                self.assertIsInstance(result, list)
                self.assertEqual(len(result), 2)

    def test_truncate_sharded_tensor(self):
        # Shape: (2, 20), n_shards=4, so each shard has size 5 on the last dim
        t = jnp.arange(40).reshape(2, 20)
        n_shards = 4
        truncate_size = 3

        result = truncate_sharded_tensor(t, truncate_size, n_shards)

        # Expected: reshape to (2, 4, 5), truncate to (2, 4, 3), reshape to (2, 12)
        expected = t.reshape(2, 4, 5)[:, :, :truncate_size].reshape(2, 12)

        self.assertEqual(result.shape, (2, 12))
        self.assertAllClose(result, expected)


if __name__ == "__main__":
    absltest.main(testLoader=jtu.JaxTestLoader())
