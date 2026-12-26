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

from dataclasses import dataclass
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from tpu_inference.layers.jax.sample.sampling_metadata import (
    DEFAULT_SAMPLING_PARAMS, TPUSupportedSamplingMetadata)

## Mocks and Fixtures


@dataclass
class MockInputBatch:
    """A mock of the InputBatch class, using NumPy arrays for CPU tensors."""

    all_greedy: bool
    num_reqs: int = 0
    temperature_cpu: np.ndarray = None
    top_k_cpu: np.ndarray = None
    top_p_cpu: np.ndarray = None
    max_num_logprobs: int = None


@pytest.fixture(scope="module")
def mesh() -> Mesh:
    """Creates a 1D JAX mesh for testing on available devices."""
    if not jax.devices():
        pytest.skip("No JAX devices available for testing.")
    return Mesh(np.array(jax.devices()), axis_names=("data", ))


## Test Cases


def test_from_input_batch_all_greedy(mesh: Mesh):
    """
    Tests TPUSupportedSamplingMetadata.from_input_batch when **all_greedy is True**.

    It should return an object with `do_sampling=False` and `None` for the tensors.
    """
    mock_batch = MockInputBatch(all_greedy=True)
    padded_num_reqs = 4
    req_indices_dp = {0: []}

    metadata = TPUSupportedSamplingMetadata.from_input_batch(
        mesh=mesh,
        input_batch=mock_batch,
        padded_num_reqs=padded_num_reqs,
        req_indices_dp=req_indices_dp)

    assert not metadata.do_sampling, "do_sampling should be False for greedy requests"
    assert metadata.temperature is None
    assert metadata.top_k is None
    assert metadata.top_p is None


def test_from_input_batch_with_sampling_and_padding(mesh: Mesh):
    """
    Tests TPUSupportedSamplingMetadata.from_input_batch with sampling enabled,
    requiring the tensors to be **padded** to the correct shape.
    """
    num_reqs = 2
    padded_num_reqs = 4

    # Input tensors must be large enough to hold the padded values.
    temp_tensor = np.array([0.7, 0.8, 0.0, 0.0], dtype=np.float32)
    top_k_tensor = np.array([10, 20, 0, 0], dtype=np.int32)
    top_p_tensor = np.array([0.9, 0.95, 0.0, 0.0], dtype=np.float32)

    mock_batch = MockInputBatch(
        all_greedy=False,
        num_reqs=num_reqs,
        temperature_cpu=temp_tensor,
        top_k_cpu=top_k_tensor,
        top_p_cpu=top_p_tensor,
    )

    req_indices_dp = {0: [0, 1]}

    expected_temp = np.array([
        0.7, 0.8, DEFAULT_SAMPLING_PARAMS["temperature"],
        DEFAULT_SAMPLING_PARAMS["temperature"]
    ],
                             dtype=np.float32)
    expected_top_k = np.array([
        10, 20, DEFAULT_SAMPLING_PARAMS["top_k"],
        DEFAULT_SAMPLING_PARAMS["top_k"]
    ],
                              dtype=np.int32)
    expected_top_p = np.array([
        0.9, 0.95, DEFAULT_SAMPLING_PARAMS["top_p"],
        DEFAULT_SAMPLING_PARAMS["top_p"]
    ],
                              dtype=np.float32)

    metadata = TPUSupportedSamplingMetadata.from_input_batch(
        mesh=mesh,
        input_batch=mock_batch,
        padded_num_reqs=padded_num_reqs,
        req_indices_dp=req_indices_dp)

    # 1. Check metadata flags and types
    assert metadata.do_sampling, "do_sampling should be True"
    assert isinstance(metadata.temperature, jnp.ndarray)
    assert isinstance(metadata.top_k, jnp.ndarray)
    assert isinstance(metadata.top_p, jnp.ndarray)

    # 2. Check shapes
    assert metadata.temperature.shape == (padded_num_reqs, )
    assert metadata.top_k.shape == (padded_num_reqs, )
    assert metadata.top_p.shape == (padded_num_reqs, )

    # 3. Check sharding (should be fully replicated)
    expected_sharding = NamedSharding(mesh, PartitionSpec(None))
    assert metadata.temperature.sharding == expected_sharding
    assert metadata.top_k.sharding == expected_sharding
    assert metadata.top_p.sharding == expected_sharding

    # 4. Check that values were correctly padded and sharded
    np.testing.assert_allclose(np.asarray(metadata.temperature), expected_temp)
    np.testing.assert_array_equal(np.asarray(metadata.top_k), expected_top_k)
    np.testing.assert_allclose(np.asarray(metadata.top_p), expected_top_p)


def test_from_input_batch_with_dp_sharding(mesh: Mesh):
    """
    Tests TPUSupportedSamplingMetadata.from_input_batch with dp_size > 1.
    This specifically verifies that active requests are routed to the correct
    DP rank padded slices, ensuring temp > 0 isn't swallowed by padding.
    """
    num_reqs = 2
    padded_num_reqs = 4

    temp_tensor = np.array([0.7, 0.8, 0.0, 0.0], dtype=np.float32)
    top_k_tensor = np.array([10, 20, 0, 0], dtype=np.int32)
    top_p_tensor = np.array([0.9, 0.95, 0.0, 0.0], dtype=np.float32)

    mock_batch = MockInputBatch(
        all_greedy=False,
        num_reqs=num_reqs,
        temperature_cpu=temp_tensor,
        top_k_cpu=top_k_tensor,
        top_p_cpu=top_p_tensor,
    )

    # Simulate dp_size = 2. Rank 0 gets req 0, Rank 1 gets req 1
    req_indices_dp = {0: [0], 1: [1]}

    # dp_size = 2 -> padded_num_reqs_per_dp_rank = 2
    # rank 0 gets indices [0] -> 0.7, followed by padding
    # rank 1 gets indices [1] -> 0.8, followed by padding
    expected_temp = np.array([
        0.7, DEFAULT_SAMPLING_PARAMS["temperature"], 0.8,
        DEFAULT_SAMPLING_PARAMS["temperature"]
    ],
                             dtype=np.float32)
    expected_top_k = np.array([
        10, DEFAULT_SAMPLING_PARAMS["top_k"], 20,
        DEFAULT_SAMPLING_PARAMS["top_k"]
    ],
                              dtype=np.int32)
    expected_top_p = np.array([
        0.9, DEFAULT_SAMPLING_PARAMS["top_p"], 0.95,
        DEFAULT_SAMPLING_PARAMS["top_p"]
    ],
                              dtype=np.float32)

    metadata = TPUSupportedSamplingMetadata.from_input_batch(
        mesh=mesh,
        input_batch=mock_batch,
        padded_num_reqs=padded_num_reqs,
        req_indices_dp=req_indices_dp)

    np.testing.assert_allclose(np.asarray(metadata.temperature), expected_temp)
    np.testing.assert_array_equal(np.asarray(metadata.top_k), expected_top_k)
    np.testing.assert_allclose(np.asarray(metadata.top_p), expected_top_p)


def test_from_input_batch_puts_sampling_params_together(mesh: Mesh):
    """temperature, top_p and top_k go to the devices in one device_array
    call, with the requested sharding."""
    from tpu_inference.layers.jax.sample import sampling_metadata
    padded_num_reqs = len(mesh.devices.flat) * 2
    mock_batch = MockInputBatch(
        all_greedy=False,
        num_reqs=1,
        temperature_cpu=np.array([0.7] + [0.0] * 7, dtype=np.float32),
        top_k_cpu=np.array([10] + [0] * 7, dtype=np.int32),
        top_p_cpu=np.array([0.9] + [0.0] * 7, dtype=np.float32),
    )
    sharding = NamedSharding(mesh, PartitionSpec("data"))
    with mock.patch.object(sampling_metadata,
                           "device_array",
                           wraps=sampling_metadata.device_array) as put:
        metadata = TPUSupportedSamplingMetadata.from_input_batch(
            mesh=mesh,
            input_batch=mock_batch,
            padded_num_reqs=padded_num_reqs,
            req_indices_dp={0: [0]},
            sharding=sharding)

    # One call for the replicated dummy tensor, one for the three params.
    assert put.call_count == 2
    for array in (metadata.temperature, metadata.top_p, metadata.top_k):
        assert array.sharding == sharding
        assert array.shape == (padded_num_reqs, )
    assert float(metadata.temperature[0]) == pytest.approx(0.7)
    assert int(metadata.top_k[0]) == 10
    assert float(metadata.top_p[0]) == pytest.approx(0.9)


def test_from_input_batch_with_dp_sharding_empty_rank(mesh: Mesh):
    """
    Tests TPUSupportedSamplingMetadata.from_input_batch with an empty DP rank.
    This simulates when num_reqs < dp_size, meaning some DP ranks receive 0 active requests
    and must be filled entirely with padding.
    """
    num_reqs = 1
    padded_num_reqs = 4

    temp_tensor = np.array([0.7, 0.0, 0.0, 0.0], dtype=np.float32)
    top_k_tensor = np.array([10, 0, 0, 0], dtype=np.int32)
    top_p_tensor = np.array([0.9, 0.0, 0.0, 0.0], dtype=np.float32)

    mock_batch = MockInputBatch(
        all_greedy=False,
        num_reqs=num_reqs,
        temperature_cpu=temp_tensor,
        top_k_cpu=top_k_tensor,
        top_p_cpu=top_p_tensor,
    )

    # Simulate dp_size = 2. Rank 0 gets req 0, Rank 1 gets NO requests.
    req_indices_dp = {0: [0], 1: []}

    # dp_size = 2 -> padded_num_reqs_per_dp_rank = 2
    # rank 0 gets indices [0] -> 0.7, followed by padding
    # rank 1 gets no active requests -> padding, padding
    expected_temp = np.array([
        0.7, DEFAULT_SAMPLING_PARAMS["temperature"],
        DEFAULT_SAMPLING_PARAMS["temperature"],
        DEFAULT_SAMPLING_PARAMS["temperature"]
    ],
                             dtype=np.float32)
    expected_top_k = np.array([
        10, DEFAULT_SAMPLING_PARAMS["top_k"], DEFAULT_SAMPLING_PARAMS["top_k"],
        DEFAULT_SAMPLING_PARAMS["top_k"]
    ],
                              dtype=np.int32)
    expected_top_p = np.array([
        0.9, DEFAULT_SAMPLING_PARAMS["top_p"],
        DEFAULT_SAMPLING_PARAMS["top_p"], DEFAULT_SAMPLING_PARAMS["top_p"]
    ],
                              dtype=np.float32)

    metadata = TPUSupportedSamplingMetadata.from_input_batch(
        mesh=mesh,
        input_batch=mock_batch,
        padded_num_reqs=padded_num_reqs,
        req_indices_dp=req_indices_dp)

    np.testing.assert_allclose(np.asarray(metadata.temperature), expected_temp)
    np.testing.assert_array_equal(np.asarray(metadata.top_k), expected_top_k)
    np.testing.assert_allclose(np.asarray(metadata.top_p), expected_top_p)


def test_from_input_batch_id_padding_needed(mesh: Mesh):
    """
    Tests the case where `num_reqs` equals `padded_num_reqs`, so **no padding** should occur.
    """
    num_reqs = 4
    padded_num_reqs = 4

    temp_tensor = np.array([0.7, 0.8, 0.6, 0.5], dtype=np.float32)
    top_k_tensor = np.array([10, 20, 30, 40], dtype=np.int32)
    top_p_tensor = np.array([0.9, 0.95, 0.85, 0.8], dtype=np.float32)

    mock_batch = MockInputBatch(
        all_greedy=False,
        num_reqs=num_reqs,
        temperature_cpu=temp_tensor,
        top_k_cpu=top_k_tensor,
        top_p_cpu=top_p_tensor,
    )

    req_indices_dp = {0: [0, 1, 2, 3]}

    metadata = TPUSupportedSamplingMetadata.from_input_batch(
        mesh=mesh,
        input_batch=mock_batch,
        padded_num_reqs=padded_num_reqs,
        req_indices_dp=req_indices_dp)

    assert metadata.do_sampling
    # Check that values are identical to the input, since no padding was needed
    np.testing.assert_allclose(np.asarray(metadata.temperature), temp_tensor)
    np.testing.assert_array_equal(np.asarray(metadata.top_k), top_k_tensor)
    np.testing.assert_allclose(np.asarray(metadata.top_p), top_p_tensor)


def test_jax_tree_util_registration():
    """
    Tests that the dataclass is correctly registered as a **JAX PyTree**,
    meaning `jax.tree_util` functions can operate on it as expected. 🌳
    """
    metadata = TPUSupportedSamplingMetadata(
        temperature=jnp.array([0.7]),
        top_k=jnp.array([10]),
        top_p=jnp.array([0.9]),
        do_sampling=True,
    )

    # Flatten the PyTree
    leaves, treedef = jax.tree_util.tree_flatten(metadata)

    # The leaves should be the "data_fields" specified in the decorator
    assert len(leaves) == 3
    np.testing.assert_array_equal(leaves[0], jnp.array([0.7]))
    np.testing.assert_array_equal(leaves[1], jnp.array([10]))
    np.testing.assert_array_equal(leaves[2], jnp.array([0.9]))

    # Reconstruct the PyTree from leaves
    new_metadata = jax.tree_util.tree_unflatten(treedef, leaves)

    # The reconstructed object should match the original
    assert new_metadata.do_sampling == metadata.do_sampling
    np.testing.assert_array_equal(new_metadata.temperature,
                                  metadata.temperature)
    np.testing.assert_array_equal(new_metadata.top_k, metadata.top_k)
    np.testing.assert_array_equal(new_metadata.top_p, metadata.top_p)


def test_from_input_batch_with_logprobs(mesh: Mesh):
    """
    Tests that the `logprobs` flag is correctly set based on `max_num_logprobs`.
    """
    req_indices_dp = {0: []}

    # Case 1: Logprobs are requested
    mock_batch_with_logprobs = MockInputBatch(all_greedy=True,
                                              max_num_logprobs=5)
    metadata_with = TPUSupportedSamplingMetadata.from_input_batch(
        mesh=mesh,
        input_batch=mock_batch_with_logprobs,
        padded_num_reqs=4,
        req_indices_dp=req_indices_dp,
    )
    assert metadata_with.logprobs, "logprobs should be True when max_num_logprobs > 0"

    # Case 2: Only the sampled token's logprob is requested
    # (max_num_logprobs is 0, e.g. logprobs=0)
    mock_batch_id_logprobs_zero = MockInputBatch(all_greedy=True,
                                                 max_num_logprobs=0)
    metadata_with_zero = TPUSupportedSamplingMetadata.from_input_batch(
        mesh=mesh,
        input_batch=mock_batch_id_logprobs_zero,
        padded_num_reqs=4,
        req_indices_dp=req_indices_dp,
    )
    assert metadata_with_zero.logprobs, "logprobs should be True when max_num_logprobs is 0"

    # Case 3: Logprobs are not requested (max_num_logprobs is None)
    mock_batch_id_logprobs_none = MockInputBatch(all_greedy=True,
                                                 max_num_logprobs=None)
    metadata_without_none = TPUSupportedSamplingMetadata.from_input_batch(
        mesh=mesh,
        input_batch=mock_batch_id_logprobs_none,
        padded_num_reqs=4,
        req_indices_dp=req_indices_dp,
    )
    assert not metadata_without_none.logprobs, "logprobs should be False when max_num_logprobs is None"


def test_from_input_batch_sampling_with_logprobs(mesh: Mesh):
    """
    Tests enabling both sampling and logprobs simultaneously.
    """
    num_reqs = 2
    padded_num_reqs = 4
    mock_batch = MockInputBatch(
        all_greedy=False,
        num_reqs=num_reqs,
        temperature_cpu=np.zeros((padded_num_reqs, ), dtype=np.float32),
        top_k_cpu=np.zeros((padded_num_reqs, ), dtype=np.int32),
        top_p_cpu=np.zeros((padded_num_reqs, ), dtype=np.float32),
        max_num_logprobs=10,
    )

    req_indices_dp = {0: [0, 1]}

    metadata = TPUSupportedSamplingMetadata.from_input_batch(
        mesh=mesh,
        input_batch=mock_batch,
        padded_num_reqs=padded_num_reqs,
        req_indices_dp=req_indices_dp)

    assert metadata.do_sampling, "do_sampling should be True"
    assert metadata.logprobs, "logprobs should be True"


def test_from_input_batch_sampling_with_zero_logprobs(mesh: Mesh):
    """
    Tests that logprobs=0 on a sampling batch still enables logprobs, so the
    sampled token's logprob is returned.
    """
    num_reqs = 2
    padded_num_reqs = 4
    mock_batch = MockInputBatch(
        all_greedy=False,
        num_reqs=num_reqs,
        temperature_cpu=np.full((padded_num_reqs, ), 0.7, dtype=np.float32),
        top_k_cpu=np.zeros((padded_num_reqs, ), dtype=np.int32),
        top_p_cpu=np.ones((padded_num_reqs, ), dtype=np.float32),
        max_num_logprobs=0,
    )

    metadata = TPUSupportedSamplingMetadata.from_input_batch(
        mesh=mesh,
        input_batch=mock_batch,
        padded_num_reqs=padded_num_reqs,
        req_indices_dp={0: [0, 1]})

    assert metadata.do_sampling, "do_sampling should be True"
    assert metadata.logprobs, "logprobs should be True when max_num_logprobs is 0"


@pytest.mark.parametrize(
    "top_k,top_p,expected",
    [
        pytest.param([-1, 0], [1.0, 1.0], (False, False), id="unfiltered"),
        pytest.param([-1, 0], [0.9, 1.0], (False, True), id="top_p_only"),
        pytest.param([5, -1], [1.0, 1.0], (True, False), id="top_k_only"),
        pytest.param([5, 0], [1.0, 0.9], (True, True), id="both"),
    ],
)
def test_from_input_batch_static_filter_flags(mesh: Mesh, top_k, top_p,
                                              expected):
    """needs_top_k / needs_top_p are computed on the host from the batch,
    and padded rows (top_k=0, top_p=1.0) never set them."""
    mock_batch = MockInputBatch(
        all_greedy=False,
        num_reqs=2,
        temperature_cpu=np.array([0.7, 0.8, 0.0, 0.0], dtype=np.float32),
        top_k_cpu=np.array(top_k + [0, 0], dtype=np.int32),
        top_p_cpu=np.array(top_p + [0.0, 0.0], dtype=np.float32),
    )
    metadata = TPUSupportedSamplingMetadata.from_input_batch(
        mesh=mesh,
        input_batch=mock_batch,
        padded_num_reqs=4,
        req_indices_dp={0: [0, 1]})
    assert (metadata.needs_top_k, metadata.needs_top_p) == expected

    full = metadata.with_all_filters()
    assert (full.needs_top_k, full.needs_top_p) == (True, True)
    assert full.top_k is metadata.top_k


def test_static_filter_flags_are_pytree_metadata():
    """The flags are static: they change the treedef, not the leaves."""
    kw = dict(temperature=jnp.ones((2, )),
              top_k=jnp.zeros((2, ), jnp.int32),
              top_p=jnp.ones((2, )),
              do_sampling=True)
    a = TPUSupportedSamplingMetadata(**kw)
    b = TPUSupportedSamplingMetadata(**kw, needs_top_k=False)
    assert len(jax.tree.leaves(a)) == len(jax.tree.leaves(b))
    assert jax.tree.structure(a) != jax.tree.structure(b)


def test_static_variants():
    """static_variants enumerates all flag specializations for sampling and
    returns [self] for greedy."""
    greedy = TPUSupportedSamplingMetadata(do_sampling=False)
    assert greedy.static_variants() == [greedy]

    sampling = TPUSupportedSamplingMetadata(
        temperature=jnp.ones((2, )),
        top_k=jnp.zeros((2, ), jnp.int32),
        top_p=jnp.ones((2, )),
        do_sampling=True,
    )
    variants = sampling.static_variants()
    assert [(v.needs_top_k, v.needs_top_p) for v in variants] == [
        (True, True),
        (True, False),
        (False, True),
        (False, False),
    ]
    assert all(v.top_k is sampling.top_k for v in variants)
