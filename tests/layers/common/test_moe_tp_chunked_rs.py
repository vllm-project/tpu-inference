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
"""tensor_parallel_gmm with chunked reduce-scatter (VLLM_MOE_CHUNK_SIZE).

With attention DP the TP MoE output is reduce-scattered over the attention
data axes. When the tokens are split into chunks, each chunk must gather only
its own tokens. The gmm_v2 kernel is replaced with a jnp stand-in, since only
the combine and the collective after it are under test. The test needs 8
devices; on CPU, run with
XLA_FLAGS=--xla_force_host_platform_device_count=8.
"""

from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from tests.layers.common.test_moe_hierarchical_dispatch import (
    _make_mesh, _mesh_id, requires_8_devices)
from tpu_inference.layers.common import fused_moe_gmm
from tpu_inference.layers.common.sharding import (ShardingAxisName,
                                                  ShardingAxisNameBase)

# Attention-DP meshes where the TP MoE reduce-scatters over attn_dp.
_TP_MESH_SIZES = [
    dict(attn_dp=4, model=2),
    dict(attn_dp=2, model=4),
]


@pytest.fixture(autouse=True)
def base_sharding_axes():
    with mock.patch.object(ShardingAxisName, "_cls", ShardingAxisNameBase):
        yield


def _fake_gmm(lhs, rhs, rhs_scale, rhs_bias, group_sizes, group_offset,
              **kwargs):
    # Mixes in every local expert; differs per device since rhs is TP-sharded.
    return (lhs @ rhs.sum(axis=0)).astype(lhs.dtype)


def _fake_dense_gather_reduce(x, indices, topk_weights, reduce_group_size):
    rows = x[indices].reshape(-1, reduce_group_size, x.shape[-1])
    return (rows * topk_weights[..., None]).sum(axis=1).astype(x.dtype)


def _tp_inputs(mesh,
               num_tokens: int = 64,
               hidden: int = 256,
               intermediate: int = 128,
               num_experts: int = 8,
               topk: int = 2):
    keys = jax.random.split(jax.random.key(3), 5)
    tokens = jax.random.normal(keys[0], (num_tokens, hidden), jnp.float32)
    experts = jax.random.randint(keys[1], (num_tokens * topk, ), 0,
                                 num_experts)
    order = jnp.argsort(experts)
    data = NamedSharding(mesh, P(ShardingAxisName.MLP_DATA))
    return dict(
        x=jax.device_put(tokens[order // topk], data),
        w1=jax.random.normal(keys[2], (num_experts, hidden, 2 * intermediate),
                             jnp.float32) / 10,
        w1_scale=None,
        w1_bias=None,
        w2=jax.random.normal(keys[3], (num_experts, intermediate, hidden),
                             jnp.float32) / 10,
        w2_scale=None,
        w2_bias=None,
        group_sizes=jnp.bincount(experts, length=num_experts),
        topk_argsort_revert_indices=jnp.argsort(order),
        topk_weights=jax.random.uniform(keys[4], (num_tokens, topk)),
        activation="silu",
        topk=topk,
        mesh=mesh,
        scatter_results=True,
    )


def _run_tp_gmm(mesh, moe_chunk_size: int):
    """Returns the output and how many times dense_gather_reduce was traced."""
    jax.clear_caches()
    gather = mock.Mock(wraps=_fake_dense_gather_reduce)
    with (mock.patch.object(fused_moe_gmm, "gmm_wrapper", _fake_gmm),
          mock.patch.object(fused_moe_gmm, "dense_gather_reduce", gather)):
        out = fused_moe_gmm.tensor_parallel_gmm(**_tp_inputs(mesh),
                                                moe_chunk_size=moe_chunk_size)
    return out, gather.call_count


@requires_8_devices
@pytest.mark.parametrize("sizes", _TP_MESH_SIZES, ids=_mesh_id)
def test_tensor_parallel_gmm_chunked_matches_unchunked(sizes):
    mesh = _make_mesh(**sizes)
    expected, unchunked_calls = _run_tp_gmm(mesh, moe_chunk_size=0)
    # 64 tokens > 8 * attn_dp, so the chunked reduce-scatter path runs, with
    # 64 // (8 * attn_dp) chunks.
    actual, chunked_calls = _run_tp_gmm(mesh, moe_chunk_size=8)
    num_chunks = 64 // (8 * mesh.shape["attn_dp"])
    assert unchunked_calls > 0
    assert chunked_calls == num_chunks * unchunked_calls
    assert expected.shape == (64, 256)
    assert actual.shape == expected.shape
    assert actual.sharding.is_equivalent_to(
        NamedSharding(mesh, P(ShardingAxisName.ATTN_DATA)), actual.ndim)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
