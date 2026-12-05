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

import dataclasses
import functools
import itertools
from dataclasses import dataclass
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh

from tpu_inference.runner.input_batch import InputBatch
from tpu_inference.utils import device_array

DEFAULT_SAMPLING_PARAMS = dict(
    temperature=-1.0,
    top_k=0,
    top_p=1.0,
)


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "temperature",
        "top_k",
        "top_p",
        "_cache_collision_dummy",
        "distributed_sampling_supported",
    ],
    meta_fields=["do_sampling", "logprobs", "needs_top_k", "needs_top_p"],
)
@dataclass
class TPUSupportedSamplingMetadata:
    temperature: Optional[jnp.ndarray] = None
    top_k: Optional[jnp.ndarray] = None
    top_p: Optional[jnp.ndarray] = None
    _cache_collision_dummy: Optional[jnp.ndarray] = None
    do_sampling: bool = False
    logprobs: bool = False
    # Precomputed result of sampling._can_sample_distributed for this batch,
    # set by sampling.with_distributed_sampling_support. None: compute it in
    # sample().
    distributed_sampling_supported: Optional[jnp.ndarray] = None
    # Static (trace-time) flags: whether any request in the batch uses top-k
    # (k > 0) / top-p (p < 1.0). When False, the corresponding full-vocab
    # 32-step binary search is not traced at all. Computed on the host in
    # `from_input_batch`; default True keeps the unconditional behavior.
    needs_top_k: bool = True
    needs_top_p: bool = True

    def with_all_filters(self) -> "TPUSupportedSamplingMetadata":
        """Returns a copy with needs_top_k = needs_top_p = True.

        Use before passing to a jitted function that is only precompiled for
        the default flags, so that the flags never trigger a recompilation.
        """
        if self.needs_top_k and self.needs_top_p:
            return self
        return dataclasses.replace(self, needs_top_k=True, needs_top_p=True)

    def static_variants(self) -> list["TPUSupportedSamplingMetadata"]:
        """Returns one copy of this metadata per static-flag specialization.

        `from_input_batch` can produce any (needs_top_k, needs_top_p)
        combination, so jitted functions that receive its output must be
        precompiled for each of them. Greedy metadata never reads the flags.
        """
        if not self.do_sampling:
            return [self]
        return [
            dataclasses.replace(self, needs_top_k=k, needs_top_p=p)
            for k, p in itertools.product((True, False), repeat=2)
        ]

    @classmethod
    def from_input_batch(
        cls,
        mesh: Mesh,
        input_batch: InputBatch,
        padded_num_reqs: int,
        req_indices_dp: dict,
        sharding: Optional[jax.sharding.Sharding] = None,
    ) -> "TPUSupportedSamplingMetadata":
        # max_num_logprobs is None when no request asked for logprobs. A value
        # of 0 (e.g. logprobs=0 or chat logprobs=true without top_logprobs)
        # still needs the sampled token's logprob, matching vLLM's sampler.
        needs_logprobs = input_batch.max_num_logprobs is not None

        # Use a dummy tensor with a unique shape for each logprobs config.
        # This avoids persistent cache collisions.
        dummy_shape = (1 if needs_logprobs else 2, )
        cache_collision_dummy = np.zeros(dummy_shape, dtype=np.int32)
        # Use replicated sharding for dummy tensor.
        cache_collision_dummy = device_array(
            mesh,
            cache_collision_dummy,
            sharding=jax.sharding.NamedSharding(mesh,
                                                jax.sharding.PartitionSpec()))

        if input_batch.all_greedy:
            return cls(do_sampling=False,
                       logprobs=needs_logprobs,
                       _cache_collision_dummy=cache_collision_dummy)

        def fill_slice(cpu_tensor_np: np.ndarray,
                       fill_val: float) -> np.ndarray:
            out_tensor = np.full((padded_num_reqs, ),
                                 fill_val,
                                 dtype=cpu_tensor_np.dtype)

            dp_size = len(req_indices_dp)
            assert padded_num_reqs % dp_size == 0, f"padded_num_reqs ({padded_num_reqs}) must be divisible by dp_size ({dp_size})"
            padded_num_reqs_per_dp_rank = padded_num_reqs // dp_size
            for dp_rank in range(dp_size):
                req_indices = req_indices_dp.get(dp_rank, [])
                if req_indices:
                    start_idx = dp_rank * padded_num_reqs_per_dp_rank
                    out_tensor[start_idx:start_idx +
                               len(req_indices)] = cpu_tensor_np[req_indices]

            return out_tensor

        temp_tensor = fill_slice(input_batch.temperature_cpu,
                                 DEFAULT_SAMPLING_PARAMS["temperature"])
        top_k_tensor = fill_slice(input_batch.top_k_cpu,
                                  DEFAULT_SAMPLING_PARAMS["top_k"])
        top_p_tensor = fill_slice(input_batch.top_p_cpu,
                                  DEFAULT_SAMPLING_PARAMS["top_p"])

        # Slice persistent device tensors to a fixed pre-compiled padded shape.
        return cls(
            temperature=device_array(mesh,
                                     temp_tensor[:padded_num_reqs],
                                     sharding=sharding),
            top_p=device_array(mesh,
                               top_p_tensor[:padded_num_reqs],
                               sharding=sharding),
            top_k=device_array(mesh,
                               top_k_tensor[:padded_num_reqs],
                               sharding=sharding),
            _cache_collision_dummy=cache_collision_dummy,
            do_sampling=not input_batch.all_greedy,
            logprobs=needs_logprobs,
            # Padded rows use top_k=0 / top_p=1.0, so they never set a flag.
            needs_top_k=bool(np.any(top_k_tensor > 0)),
            needs_top_p=bool(np.any(top_p_tensor < 1.0)),
        )
