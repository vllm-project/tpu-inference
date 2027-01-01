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

from collections.abc import Sequence
from contextlib import nullcontext

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.layout import Format, Layout
from jax.sharding import Mesh, Sharding

from tpu_inference import envs

# Lazy initialized, since device might not be ready at import time.
_cpu_mesh = None


def reorder_concatenated_tensor_for_sharding(concatenated_tensor: jax.Array,
                                             split_sizes: list[int],
                                             n_shards: int, dim: int):
    """
    Reorder a replicated concatenated tensor such that when sharded on multiple chips, each shard is a concatenation of the shards of the individual tensors.
    For example, let the concatenated_tensor be:
        AAAAAAAAAAAABBBBBBBBCCCC
            12 As     8 Bs  4 Cs
    and let the split_sizes = [12, 8, 4] and n_shards = 4.
    The output is:
        AAABBCAAABBCAAABBCAAABBC
    In other words, it reorders the input tensor into 4 segements, with each segment corresponding to a shard and being AAABBC.
    Args:
        concatenated_tensor: the tensor, concatenated on the dimension specified by `dim`.
        split_sizes: each individual tensor's size on the dimension specified by `dim`.
        n_shards: num of shards.
        dim: the dimension on which the concatenated_tensor is concatenated.
    """
    # Split the concatenated tensor into individual tensors.
    if dim < 0:
        dim += concatenated_tensor.ndim
    split_tensors = []
    start_offset = 0
    old_shape = concatenated_tensor.shape
    # New shape ensures each split_tensor[i] maps to a tensor in ith shards
    new_shape = old_shape[:dim] + (n_shards, -1) + old_shape[dim + 1:]
    for split_size in split_sizes:
        split_tensor = jax.lax.slice_in_dim(concatenated_tensor,
                                            start_offset,
                                            start_offset + split_size,
                                            axis=dim)
        split_tensors.append(split_tensor.reshape(new_shape))
        start_offset += split_size
    # While maintaining 0th dim as a shard dim, we concatenate along 1th dim to
    # to create concatenated tnensor where 0th dim maps to shard dim.
    reordered_tensor = jnp.concatenate(split_tensors, axis=dim + 1)
    return reordered_tensor.reshape(old_shape)


def slice_sharded_tensor_for_concatenation(sharded_tensor: jax.Array,
                                           split_sizes: list[int],
                                           n_shards: int):
    """
    Slice the input tensor which is sharded on multiple chips (on the last dim) into individual tensors with the same sharding.
    For example, let the sharded_tensor be:
        AAABBC | AAABBC | AAABBC | AAABBC
        Shard0   Shard1   Shard2   Shard3
    and let the split_sizes = [12, 8, 4] and n_shards = 4.
    The output is a list of 3 tensors:
         AAA   |  AAA   |  AAA   |  AAA
          BB   |   BB   |   BB   |   BB
           C   |    C   |    C   |    C
        Shard0   Shard1   Shard2   Shard3
    In other words, each individual tensor is a slice of the input tensor with the same sharding.
    Args:
        sharded_tensor: the input tensor, sharded on the last dim.
        split_sizes: each individual tensor's size on the last dim.
        n_shards: num of shards.
    """
    new_shape = sharded_tensor.shape[:-1] + (n_shards, -1)
    # New shape ensures each sharded_tensor[:, i] maps to a tensor in ith shards
    sharded_tensor = sharded_tensor.reshape(new_shape)

    split_tensors = []
    start_offset = 0
    for split_size in split_sizes:
        assert split_size % n_shards == 0
        sz = split_size // n_shards  # size of this split tensor per shard
        end_offset = start_offset + sz
        # Because we are slicing over last dim, sharding dim remains intact.
        # Therefore, splitting happens locally.
        split_tensor = sharded_tensor[..., start_offset:end_offset]
        split_tensors.append(split_tensor.reshape(new_shape[:-2] + (-1, )))
        start_offset = end_offset

    return split_tensors


def truncate_sharded_tensor(sharded_tensor: jax.Array, truncate_size: int,
                            n_shards: int):
    """
    Truncate each shard of a sharded tensor to a specified size.
    For example, let the sharded_tensor be:
        AAAAA | BBBBB | CCCCC | DDDDD
        Shard0   Shard1   Shard2   Shard3
    and let truncate_size = 3 and n_shards = 4.
    The output is:
         AAA   |  BBB   |  CCC   |  DDD
        Shard0   Shard1   Shard2   Shard3
    Args:
        sharded_tensor: the input tensor, sharded on the last dim.
        truncate_size: the new size of each shard on the last dim.
        n_shards: num of shards.
    """
    new_shape = sharded_tensor.shape[:-1] + (n_shards, -1)
    sharded_tensor = sharded_tensor.reshape(new_shape)
    truncated_tensor = sharded_tensor[..., :truncate_size]
    return truncated_tensor.reshape(sharded_tensor.shape[:-2] + (-1, ))


def _as_host_sliceable(t):
    """Return a zero-copy NumPy view for CPU-resident jax.Arrays.

    Slicing a CPU jax.Array inside `make_array_from_callback` dispatches an XLA
    CPU slice per shard, copying the tensor in host RAM before TPU DMA. Taking
    one NumPy view lets all shard callbacks return zero-copy strided views.
    """
    if not isinstance(t, jax.Array):
        return t
    devices = t.devices()
    if not devices or not all(d.platform == "cpu" for d in devices):
        # Skip non-CPU arrays to avoid a costly device -> host -> device copy.
        return t
    if jnp.issubdtype(t.dtype, jax.dtypes.extended):
        # Extended JAX dtypes like PRNGKeyArray (key<fry>) cannot become NumPy arrays.
        return t
    return np.asarray(t)


def general_device_put(tensor: jax.Array | np.ndarray,
                       sharding: Sharding,
                       *,
                       layout: Layout | None = None,
                       source_mesh: Mesh | None = None) -> jax.Array:
    """
    Put a tensor onto devices with the given sharding.
    This method handles both single-host and multi-host cases.

    `source_mesh` specifies the mesh on which the input tensor is currently located.
    """

    is_multihost = (envs.TPU_MULTIHOST_BACKEND == "ray"
                    or not getattr(sharding, "is_fully_addressable", True))
    if not is_multihost and layout is None:
        # Every leaf takes the jax.device_put path of _put, so the whole
        # pytree goes in one call instead of a Python loop of per-leaf calls.
        # This only saves Python dispatch: JAX still issues one host-to-device
        # transfer per leaf. Values and shardings are the same.
        return jax.device_put(tensor, sharding)

    def _put(t):
        already_sharded = (isinstance(t, jax.Array)
                           and not t.is_fully_addressable)
        # If we are not in multi-host setup, or the tensor is already sharded across
        # hosts, we can use jax.device_put directly.
        if not is_multihost or already_sharded:
            target = (Format(layout, sharding)
                      if layout is not None else sharding)
            return jax.device_put(t, target)

        # NOTE: at here, num_global_devices != num_local_devices
        # meaning we are in multi-host setup. Each host will run the same process
        # and each process only need to handle the devices accessible to this host.
        ctx = nullcontext() if source_mesh is None else jax.set_mesh(
            source_mesh)
        full_slice = (slice(None), ) * len(t.shape)
        sliceable_t = None

        def _slice_fn(index):
            nonlocal sliceable_t
            # Short-circuit replicated placement (and 0-D arrays like PRNG keys).
            if index == full_slice:
                return t
            if sliceable_t is None:
                # When source_mesh is set, slicing must run inside jax.set_mesh(source_mesh).
                sliceable_t = (_as_host_sliceable(t)
                               if source_mesh is None else t)
            return sliceable_t[index]

        # `t[i]` needs to be operated in the same mesh as `t`, which is provided as
        # `source_mesh`.
        # Pass dtype explicitly: a host that owns no shard of `t` never calls
        # the callback, so JAX cannot infer the dtype and raises ValueError.
        with ctx:
            global_array = jax.make_array_from_callback(
                t.shape,
                sharding,
                _slice_fn,
                dtype=t.dtype,
            )
        if layout is not None:
            dst_mesh = sharding.mesh
            with jax.set_mesh(dst_mesh):
                global_array = jax.device_put(global_array,
                                              Format(layout, sharding))
        return global_array

    return jax.tree_util.tree_map(_put, tensor)


def local_cpu_devices(jax_module=jax):
    """Returns host-local CPU devices, falling back to global CPU devices when mocked."""
    if hasattr(jax_module.devices, "_mock_name") and not hasattr(
            jax_module.local_devices, "_mock_name"):
        return jax_module.devices("cpu")
    local_devs = jax_module.local_devices(backend="cpu")
    return local_devs if local_devs else jax_module.devices("cpu")


def cpu_mesh() -> Mesh:
    global _cpu_mesh
    if _cpu_mesh is None:
        _cpu_mesh = Mesh(local_cpu_devices()[:1], ("cpu", ))
    return _cpu_mesh


def cpu_mesh_context():
    """A context to enforce using CPU mesh, used for loading weights on CPU."""
    return jax.set_mesh(cpu_mesh())


def as_axes(spec: str | Sequence[str] | None) -> tuple[str, ...]:
    """Turn an axis spec (None, one axis name or several) into a tuple of axis
    names."""
    if spec is None:
        return ()
    return (spec, ) if isinstance(spec, str) else tuple(spec)
