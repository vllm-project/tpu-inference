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
"""wNa16 with the fused wna16_matmul kernel on a sharded mesh.

The weight is packed once for the whole layer and then sharded, so these
tests check that the packed weight and its 3D scale split correctly for
row-parallel (input dim sharded, psum) and column-parallel layers, including
a merged projection.
"""

import os

# Simulated CPU devices for the multi-device mesh; must be set before JAX.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import functools
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from jax.sharding import Mesh

from tests.layers.jax.quantization.test_wna16 import (_load, _random_w4a16,
                                                      _rel_err, _w4a16_config)
from tpu_inference.kernels.wna16_matmul import kernel as wna16_kernel
from tpu_inference.layers.common.sharding import MESH_AXIS_NAMES
from tpu_inference.layers.jax.linear import (JaxLinear,
                                             JaxMergedColumnParallelLinear)
from tpu_inference.layers.jax.quantization import wna16
from tpu_inference.layers.jax.quantization.compressed_tensors import \
    CompressedTensorsConfig

_DATA, _MODEL = 2, 2


@pytest.fixture(scope="module")
def mesh():
    if len(jax.devices()) < _DATA * _MODEL:
        pytest.skip(f"needs {_DATA * _MODEL} devices")
    shape = tuple(_DATA if name == "data" else _MODEL if name == "model" else 1
                  for name in MESH_AXIS_NAMES)
    devices = np.array(jax.devices()[:_DATA * _MODEL]).reshape(shape)
    yield Mesh(devices, axis_names=MESH_AXIS_NAMES)


@pytest.fixture
def fused_kernel(monkeypatch):
    """Enable the fused kernel (interpret mode off TPU) on a 128-wide MXU."""
    monkeypatch.setenv("ENABLE_WNA16_MATMUL_KERNEL", "1")
    monkeypatch.setattr(
        wna16_kernel, "wna16_matmul",
        functools.partial(wna16_kernel.wna16_matmul,
                          interpret=jax.default_backend() != "tpu"))
    with patch.object(wna16, "_mxu_column_size", return_value=128):
        yield


def _partitioned(sharding):
    return nnx.with_partitioning(nnx.initializers.zeros_init(), sharding)


@pytest.mark.parametrize("strategy,group_size", [("group", 128),
                                                 ("channel", None)])
@pytest.mark.parametrize("parallel", ["row", "column"])
def test_linear_forward_matches_dequant(mesh, fused_kernel, parallel, strategy,
                                        group_size):
    if parallel == "row":
        n_in, out, sharding = 1024, 256, ("model", None)
    else:
        n_in, out, sharding = 256, 1024, (None, "model")
    config = CompressedTensorsConfig(
        _w4a16_config(group_size=group_size, strategy=strategy))
    rng = np.random.default_rng(6)
    tensors, dequant = _random_w4a16(rng, out, n_in, group_size or n_in)
    with jax.set_mesh(mesh):
        layer = JaxLinear(n_in,
                          out,
                          nnx.Rngs(0),
                          use_bias=False,
                          quant_config=config,
                          kernel_init=_partitioned(sharding),
                          prefix=f"mlp.{parallel}_proj")
        method = layer.quant_method
        assert method.fused_kernel is not None
        # Tiles fit the local shard, not the global weight.
        _, tk, tn = method.fused_kernel
        local_in = n_in // (_MODEL if parallel == "row" else 1)
        local_out = out // (_MODEL if parallel == "column" else 1)
        assert local_in % tk == 0 and local_out % tn == 0
        _load(layer, tensors)
        assert method.process_weights_after_loading(layer)
        assert layer.weight.shape == (n_in // 4, out // 2)
        x = jnp.asarray(rng.standard_normal((6, n_in)), dtype=jnp.bfloat16)
        y = layer(x)
    expected = np.asarray(x, np.float32) @ dequant.T
    assert y.shape == (6, out)
    assert _rel_err(y, expected) < 1e-2


def test_merged_column_parallel_matches_dequant(mesh, fused_kernel):
    # Unequal projections, so a shard boundary falls inside the second one.
    n_in, sizes = 256, [512, 1024]
    config = CompressedTensorsConfig(_w4a16_config(group_size=128))
    rng = np.random.default_rng(7)
    shards = [_random_w4a16(rng, size, n_in, 128) for size in sizes]
    with jax.set_mesh(mesh):
        layer = JaxMergedColumnParallelLinear(n_in,
                                              sizes,
                                              nnx.Rngs(0),
                                              use_bias=False,
                                              quant_config=config,
                                              kernel_init=_partitioned(
                                                  (None, "model")),
                                              prefix="mlp.gate_up_proj")
        assert layer.quant_method.fused_kernel is not None
        for shard_id in (1, 0):
            _load(layer, shards[shard_id][0], shard_id=shard_id)
        assert layer.quant_method.process_weights_after_loading(layer)
        x = jnp.asarray(rng.standard_normal((4, n_in)), dtype=jnp.bfloat16)
        y = layer(x)
    dequant = np.concatenate([d for _, d in shards], axis=0)
    expected = np.asarray(x, np.float32) @ dequant.T
    assert y.shape == (4, sum(sizes))
    assert _rel_err(y, expected) < 1e-2
