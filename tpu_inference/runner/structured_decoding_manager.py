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

from typing import TYPE_CHECKING, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from tpu_inference.utils import device_array

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput

    from tpu_inference.runner.tpu_runner import TPUModelRunner


class StructuredDecodingManager:

    def __init__(self, runner: "TPUModelRunner"):
        self.runner = runner
        self._dirty_rows: list[int] = []
        self._tracked_bitmask_buf: Optional[np.ndarray] = None
        self._tracked_req_buf: Optional[np.ndarray] = None
        self._device_arange: Optional[jax.Array] = None
        self._arange_cache_key: Optional[tuple] = None

    @jax.jit(static_argnums=(0, ))
    def structured_decode_fn(self, require_struct_decoding: jax.Array,
                             grammar_bitmask: jax.Array, logits: jax.Array,
                             arange: jax.Array) -> jax.Array:
        return jax.lax.cond(
            jnp.any(require_struct_decoding),
            lambda: self._apply_grammar_bitmask_kernel(
                logits, grammar_bitmask, require_struct_decoding, arange),
            lambda: logits)

    @jax.jit(static_argnums=(0, ))
    def _apply_grammar_bitmask_kernel(self, logits: jax.Array,
                                      grammar_bitmask: jax.Array,
                                      require_struct_decoding: jax.Array,
                                      arange: jax.Array) -> jax.Array:

        # Unpack the bitmask for the entire batch at once.
        # grammar_bitmask: (B, N) where B=num_reqs, N=cdiv(vocab_size, 32)
        # arange: (32,)
        # (B, N, 1) and (1, 1, 32) broadcast to (B, N, 32)
        unpacked_bitmask = (jnp.right_shift(grammar_bitmask[:, :, None],
                                            arange[None, None, :]) & 1) == 0

        # Reshape to (B, vocab_size) and apply to logits in a single select.
        # (B, N * 32) -> (B, vocab_size)
        unpacked_bitmask = unpacked_bitmask.reshape(
            logits.shape[0], -1)[:, :self.runner.vocab_size]

        return jnp.where(require_struct_decoding & unpacked_bitmask, -jnp.inf,
                         logits)

    def _get_device_arange(self) -> jax.Array:
        """Cache `structured_decode_arange` on device to avoid per-step H2D."""
        key = (self.runner.mesh, self.runner.structured_decode_arange,
               device_array)
        if self._device_arange is None or self._arange_cache_key is None or any(
                a is not b for a, b in zip(key, self._arange_cache_key)):
            self._device_arange = device_array(
                self.runner.mesh, self.runner.structured_decode_arange)
            self._arange_cache_key = key
        return self._device_arange

    def prepare_structured_decoding_input(
        self, logits: jax.Array, grammar_output: "GrammarOutput"
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        grammar_bitmask = grammar_output.grammar_bitmask
        assert grammar_bitmask is not None
        num_reqs, _ = logits.shape

        bitmask_buf = self.runner.grammar_bitmask_cpu
        req_buf = self.runner.require_structured_out_cpu

        # Reset pre-allocated host tensors: full zero once per buffer instance,
        # then O(active) clearing of only rows written on the previous step.
        if (bitmask_buf is not self._tracked_bitmask_buf
                or req_buf is not self._tracked_req_buf):
            bitmask_buf.fill(0)
            req_buf.fill(False)
            self._dirty_rows.clear()
            self._tracked_bitmask_buf = bitmask_buf
            self._tracked_req_buf = req_buf
        elif self._dirty_rows:
            bitmask_buf[self._dirty_rows] = 0
            req_buf[self._dirty_rows] = False
            self._dirty_rows.clear()

        # Rows of grammar_bitmask are ordered as
        # structured_output_request_ids (see vllm GrammarOutput). Do not
        # re-sort the ids: request ids are arbitrary strings, so sorting
        # them would pair a request with another request's mask.
        req_id_to_index = self.runner.input_batch.req_id_to_index
        for mask_idx, req_id in enumerate(
                grammar_output.structured_output_request_ids):
            batch_index = req_id_to_index.get(req_id)
            if batch_index is None:
                continue
            bitmask_buf[batch_index] = grammar_bitmask[mask_idx]
            # It's not guaranteed that all requests in this batch require
            # structured output, so create a bool tensor to represent
            # the requests that need structured output.
            req_buf[batch_index] = True
            self._dirty_rows.append(batch_index)

        require_structured_out_dev, grammar_bitmask_dev = device_array(
            self.runner.mesh,
            (req_buf[:num_reqs], bitmask_buf[:num_reqs]),
        )

        return (require_structured_out_dev, grammar_bitmask_dev,
                self._get_device_arange())
