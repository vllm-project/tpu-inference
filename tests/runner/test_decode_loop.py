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

import re
from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tpu_inference import envs
from tpu_inference.layers.common.attention_metadata import (
    AttentionMetadata, GroupedAttentionMetadata, MambaMetadata)
from tpu_inference.layers.common.sharding import MESH_AXIS_NAMES
from tpu_inference.layers.jax.sample import sampling
from tpu_inference.layers.jax.sample.sampling_metadata import \
    TPUSupportedSamplingMetadata
from tpu_inference.runner import decode_loop as decode_loop_module
from tpu_inference.runner.decode_loop import (TpuSamplingState,
                                              _decode_core_impl, _split_rngs,
                                              _update_loop_state,
                                              continue_decode)


def test_update_loop_state_basic():
    # 2 requests, DP = 1, pad_len = 0
    next_tokens = jnp.array([42, 99], dtype=jnp.int32)  # 99 is EOS
    active_mask = jnp.array([True, True], dtype=jnp.bool_)
    input_positions = jnp.array([10, 20], dtype=jnp.int32)
    seq_lens = jnp.array([11, 21], dtype=jnp.int32)
    eos_token_id = (99, )
    padding_token_id = -1
    dp_size = 1
    pad_len = 0

    (
        new_active_mask,
        next_input_ids,
        new_positions,
        new_seq_lens,
        step_record_tokens,
        any_hit_eos,
    ) = _update_loop_state(
        next_tokens,
        active_mask,
        input_positions,
        seq_lens,
        eos_token_id,
        padding_token_id,
        dp_size,
        pad_len,
    )

    assert np.array_equal(new_active_mask, [True, False])
    assert np.array_equal(next_input_ids, [42, -1])
    assert np.array_equal(new_positions, [11, 20])
    assert np.array_equal(new_seq_lens, [12, 21])
    assert np.array_equal(step_record_tokens, [42, 99])
    assert any_hit_eos


def test_update_loop_state_dp_padding():
    # 4 requests total (2 per DP rank), DP = 2, pad_len = 1
    next_tokens = jnp.array([42, 99, 43, 44], dtype=jnp.int32)  # 99 is EOS
    active_mask = jnp.array([True, True, True, True], dtype=jnp.bool_)
    input_positions = jnp.array([10, 20, 30, 40], dtype=jnp.int32)
    # seq_lens: [11, 21, 0,  31, 41, 0]  (last one in each DP rank is padding)
    seq_lens = jnp.array([11, 21, 0, 31, 41, 0], dtype=jnp.int32)
    eos_token_id = (99, )
    padding_token_id = -1
    dp_size = 2
    pad_len = 1

    (
        new_active_mask,
        next_input_ids,
        new_positions,
        new_seq_lens,
        step_record_tokens,
        any_hit_eos,
    ) = _update_loop_state(
        next_tokens,
        active_mask,
        input_positions,
        seq_lens,
        eos_token_id,
        padding_token_id,
        dp_size,
        pad_len,
    )

    assert np.array_equal(new_active_mask, [True, False, True, True])
    assert np.array_equal(next_input_ids, [42, -1, 43, 44])
    assert np.array_equal(new_positions, [11, 20, 31, 41])
    assert np.array_equal(new_seq_lens, [12, 21, 0, 32, 42, 0])
    assert np.array_equal(step_record_tokens, [42, 99, 43, 44])
    assert any_hit_eos


def test_split_rngs():
    rng = jax.random.PRNGKey(42)
    static_size = 5
    dynamic_size = 3

    step_keys, final_key = _split_rngs(rng, static_size, dynamic_size)

    assert step_keys.shape[0] == static_size
    assert final_key.shape == rng.shape


def test_continue_decode_early_exit():
    batch_size = 2
    max_decode_steps = 5
    static_max_decode_steps = 5

    init_tokens = jnp.array([10, 20], dtype=jnp.int32)
    active_mask = jnp.array([True, True], dtype=jnp.bool_)

    # attn_metadata
    input_positions = jnp.array([0, 0], dtype=jnp.int32)
    block_tables = jnp.zeros((2, 16), dtype=jnp.int32)
    seq_lens = jnp.array([1, 1], dtype=jnp.int32)
    query_start_loc = jnp.array([0, 1, 2], dtype=jnp.int32)
    request_distribution = jnp.array([0, 0], dtype=jnp.int32)

    attn_metadata = AttentionMetadata(
        input_positions=input_positions,
        block_tables=block_tables,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        request_distribution=request_distribution,
        mamba=None,
    )

    init_state = TpuSamplingState(
        current_tokens=init_tokens,
        active_mask=active_mask,
        attn_metadata=attn_metadata,
        step_counter=jnp.array(0, dtype=jnp.int32),
    )

    kv_caches = [jnp.zeros((2, 10))]  # dummy kv caches

    def mock_model_fn(state, kv_caches, current_tokens, attn_metadata, *args,
                      **kwargs):
        # Pass position in hidden_states so compute_logits can use it
        hidden_states = attn_metadata.input_positions.astype(jnp.float32)[:,
                                                                          None,
                                                                          None]
        return kv_caches, hidden_states, None, None

    def mock_compute_logits_fn(state, hidden_states, _):
        # Reshape to (batch_size, 1) and pad to (batch_size, 100)
        pos = hidden_states[:, 0, 0]
        logits = jnp.zeros((batch_size, 100))
        logits = logits.at[:, 0].set(pos)
        return logits

    def mock_sample_fn(rng, mesh, logits, sampling_metadata, **kwargs):
        pos = logits[:, 0].astype(jnp.int32)
        token_table = jnp.array(
            [
                [42, 43],  # pos 0
                [44, 99],  # pos 1 (req 1 hits EOS)
                [99, 99],  # pos 2 (req 0 hits EOS)
            ],
            dtype=jnp.int32,
        )
        batch_idx = jnp.arange(batch_size)
        next_tokens = token_table[pos, batch_idx]
        return next_tokens, None

    rng = jax.random.PRNGKey(0)

    (
        token_buffer,
        final_kv_caches,
        final_state,
        current_rng,
        all_expert_indices,
        logprobs_tensors,
    ) = continue_decode(
        state={},
        model_fn=mock_model_fn,
        compute_logits_fn=mock_compute_logits_fn,
        sample_fn=mock_sample_fn,
        init_state=init_state,
        kv_caches=kv_caches,
        max_decode_steps=max_decode_steps,
        static_max_decode_steps=static_max_decode_steps,
        eos_token_id=(99, ),
        padding_token_id=-1,
        rng=rng,
        mesh=None,
        sampling_metadata=None,
    )

    # Verify early exit at step 2 (because step 1 hit EOS)
    assert int(final_state.step_counter) == 2

    # Expected tokens:
    # Step 0: [42, 43]
    # Step 1: [44, 99]
    # Step 2: [-1, -1] (padding)
    # Step 3: [-1, -1] (padding)
    # Step 4: [-1, -1] (padding)
    expected_tokens = np.array(
        [
            [42, 43],
            [44, 99],
            [-1, -1],
            [-1, -1],
            [-1, -1],
        ],
        dtype=np.int32,
    )
    assert np.array_equal(token_buffer, expected_tokens)

    # Verify final state (state at the start of step 2, which did not run)
    assert np.array_equal(final_state.active_mask, [True, False])
    assert np.array_equal(final_state.current_tokens, [44, -1])
    assert np.array_equal(final_state.attn_metadata.input_positions, [2, 1])
    assert np.array_equal(final_state.attn_metadata.seq_lens, [3, 2])
    assert all_expert_indices is None
    assert logprobs_tensors is None


def test_continue_decode_with_experts():
    batch_size = 2
    max_decode_steps = 3
    static_max_decode_steps = 3

    init_tokens = jnp.array([10, 20], dtype=jnp.int32)
    active_mask = jnp.array([True, True], dtype=jnp.bool_)

    attn_metadata = AttentionMetadata(
        input_positions=jnp.array([0, 0], dtype=jnp.int32),
        block_tables=jnp.zeros((2, 16), dtype=jnp.int32),
        seq_lens=jnp.array([1, 1], dtype=jnp.int32),
        query_start_loc=jnp.array([0, 1, 2], dtype=jnp.int32),
        request_distribution=jnp.array([0, 0], dtype=jnp.int32),
        mamba=None,
    )

    init_state = TpuSamplingState(
        current_tokens=init_tokens,
        active_mask=active_mask,
        attn_metadata=attn_metadata,
        step_counter=jnp.array(0, dtype=jnp.int32),
    )

    kv_caches = [jnp.zeros((2, 10))]

    def mock_model_fn(state, kv_caches, current_tokens, attn_metadata, *args,
                      **kwargs):
        hidden_states = current_tokens.astype(jnp.float32)[:, None, None]
        pos = attn_metadata.input_positions
        experts = (jnp.ones(
            (2, batch_size, 4), dtype=jnp.int32) * pos[None, :, None])
        return kv_caches, hidden_states, None, experts

    def mock_compute_logits_fn(state, hidden_states, _):
        return jnp.zeros((batch_size, 100))

    def mock_sample_fn(rng, mesh, logits, sampling_metadata, **kwargs):
        return jnp.array([42, 43], dtype=jnp.int32), None

    rng = jax.random.PRNGKey(0)

    (
        token_buffer,
        final_kv_caches,
        final_state,
        current_rng,
        all_expert_indices,
        logprobs_tensors,
    ) = continue_decode(
        state={},
        model_fn=mock_model_fn,
        compute_logits_fn=mock_compute_logits_fn,
        sample_fn=mock_sample_fn,
        init_state=init_state,
        kv_caches=kv_caches,
        max_decode_steps=max_decode_steps,
        static_max_decode_steps=static_max_decode_steps,
        eos_token_id=(99, ),
        padding_token_id=-1,
        rng=rng,
        mesh=None,
        sampling_metadata=None,
        collect_expert_indices=True,
    )

    assert int(final_state.step_counter) == 3
    assert all_expert_indices is not None
    assert all_expert_indices.shape == (3, 2, 2, 4)

    expected_experts = np.zeros((3, 2, 2, 4), dtype=np.int32)
    expected_experts[1] = 1
    expected_experts[2] = 2

    assert np.array_equal(all_expert_indices, expected_experts)
    assert logprobs_tensors is None


def test_continue_decode_no_exit_on_eos():
    batch_size = 2
    max_decode_steps = 5
    static_max_decode_steps = 5

    init_tokens = jnp.array([10, 20], dtype=jnp.int32)
    active_mask = jnp.array([True, True], dtype=jnp.bool_)

    attn_metadata = AttentionMetadata(
        input_positions=jnp.array([0, 0], dtype=jnp.int32),
        block_tables=jnp.zeros((2, 16), dtype=jnp.int32),
        seq_lens=jnp.array([1, 1], dtype=jnp.int32),
        query_start_loc=jnp.array([0, 1, 2], dtype=jnp.int32),
        request_distribution=jnp.array([0, 0], dtype=jnp.int32),
        mamba=None,
    )

    init_state = TpuSamplingState(
        current_tokens=init_tokens,
        active_mask=active_mask,
        attn_metadata=attn_metadata,
        step_counter=jnp.array(0, dtype=jnp.int32),
    )

    kv_caches = [jnp.zeros((2, 10))]

    def mock_model_fn(state, kv_caches, current_tokens, attn_metadata, *args,
                      **kwargs):
        hidden_states = attn_metadata.input_positions.astype(jnp.float32)[:,
                                                                          None,
                                                                          None]
        return kv_caches, hidden_states, None, None

    def mock_compute_logits_fn(state, hidden_states, _):
        pos = hidden_states[:, 0, 0]
        logits = jnp.zeros((batch_size, 100))
        logits = logits.at[:, 0].set(pos)
        return logits

    def mock_sample_fn(rng, mesh, logits, sampling_metadata, **kwargs):
        pos = logits[:, 0].astype(jnp.int32)
        token_table = jnp.array(
            [
                [42, 43],  # pos 0
                [44, 99],  # pos 1 (req 1 hits EOS)
                [99, 50],  # pos 2 (req 0 hits EOS)
                [60, 61],  # pos 3
                [70, 71],  # pos 4
            ],
            dtype=jnp.int32,
        )
        batch_idx = jnp.arange(batch_size)
        next_tokens = token_table[pos, batch_idx]
        return next_tokens, None

    rng = jax.random.PRNGKey(0)

    (
        token_buffer,
        final_kv_caches,
        final_state,
        current_rng,
        all_expert_indices,
        logprobs_tensors,
    ) = continue_decode(
        state={},
        model_fn=mock_model_fn,
        compute_logits_fn=mock_compute_logits_fn,
        sample_fn=mock_sample_fn,
        init_state=init_state,
        kv_caches=kv_caches,
        max_decode_steps=max_decode_steps,
        static_max_decode_steps=static_max_decode_steps,
        eos_token_id=(99, ),
        padding_token_id=-1,
        rng=rng,
        mesh=None,
        sampling_metadata=None,
        continue_decode_eos_check_interval=-1,
    )

    # Verify loop ran all 5 steps despite EOS hit
    assert int(final_state.step_counter) == 5

    # Expected tokens:
    # Step 0: [42, 43]
    # Step 1: [44, 99] (req 1 hits EOS)
    # Step 2: [99, -1] (req 0 hits EOS; req 1 inactive -> -1)
    # Step 3: [-1, -1] (both inactive)
    # Step 4: [-1, -1] (both inactive)
    expected_tokens = np.array(
        [
            [42, 43],
            [44, 99],
            [99, -1],
            [-1, -1],
            [-1, -1],
        ],
        dtype=np.int32,
    )
    assert np.array_equal(token_buffer, expected_tokens)
    assert np.array_equal(final_state.active_mask, [False, False])


_DECODE_CORE_STATIC_ARGNAMES = (
    "model_fn",
    "compute_logits_fn",
    "sample_fn",
    "mesh",
    "static_max_decode_steps",
    "eos_token_id",
    "padding_token_id",
    "dp_size",
    "pad_len",
    "collect_expert_indices",
    "layer_name_to_kvcache_index",
    "is_first_rank",
    "is_last_rank",
    "max_logprobs",
    "logprobs_mode",
    "continue_decode_eos_check_interval",
)


def _decode_core_kwargs(continue_decode_eos_check_interval):
    """Arguments of _decode_core_impl for a 2-row loop with stub fns."""
    batch_size = 2

    def mock_model_fn(state, kv_caches, current_tokens, attn_metadata, *args,
                      **kwargs):
        hidden_states = attn_metadata.input_positions.astype(jnp.float32)[:,
                                                                          None,
                                                                          None]
        return kv_caches, hidden_states, None, None

    def mock_compute_logits_fn(state, hidden_states, _):
        logits = jnp.zeros((batch_size, 100))
        return logits.at[:, 0].set(hidden_states[:, 0, 0])

    def mock_sample_fn(rng, mesh, logits, sampling_metadata, **kwargs):
        pos = logits[:, 0].astype(jnp.int32)
        token_table = jnp.array(
            [[42, 43], [44, 99], [99, 50], [60, 61], [70, 71]],
            dtype=jnp.int32)
        return token_table[pos, jnp.arange(batch_size)], None

    step_rngs, _ = _split_rngs(jax.random.PRNGKey(0), 5, 5)
    return dict(
        state={},
        kv_caches=[jnp.zeros((2, 10))],
        step_rngs=step_rngs,
        sampling_metadata=None,
        inputs_embeds=None,
        lora_metadata=None,
        intermediate_tensors=None,
        block_tables=jnp.zeros((2, 16), dtype=jnp.int32),
        query_start_loc=jnp.array([0, 1, 2], dtype=jnp.int32),
        request_distribution=jnp.array([0, 0], dtype=jnp.int32),
        mamba_state_indices=None,
        current_tokens=jnp.array([10, 20], dtype=jnp.int32),
        active_mask=jnp.array([True, True], dtype=jnp.bool_),
        input_positions=jnp.array([0, 0], dtype=jnp.int32),
        seq_lens=jnp.array([1, 1], dtype=jnp.int32),
        model_fn=mock_model_fn,
        compute_logits_fn=mock_compute_logits_fn,
        sample_fn=mock_sample_fn,
        mesh=None,
        max_decode_steps=5,
        static_max_decode_steps=5,
        eos_token_id=(99, ),
        padding_token_id=-1,
        dp_size=1,
        pad_len=0,
        collect_expert_indices=False,
        layer_name_to_kvcache_index=(),
        is_first_rank=True,
        is_last_rank=True,
        max_logprobs=0,
        logprobs_mode="raw",
        continue_decode_eos_check_interval=continue_decode_eos_check_interval,
    )


def _lower_decode_core(continue_decode_eos_check_interval):
    """Lower the fused loop with stub model/sampler fns and return its HLO."""
    # jit directly rather than through continue_decode(): its jit carries
    # compiler_options, which JAX rejects on a nested jit under .lower().
    lowered = jax.jit(
        _decode_core_impl, static_argnames=_DECODE_CORE_STATIC_ARGNAMES).lower(
            **_decode_core_kwargs(continue_decode_eos_check_interval))
    return lowered.compile().as_text()


def _reduce_or_paths(continue_decode_eos_check_interval):
    """op_name paths of the compiled loop's batch OR-reductions."""
    paths = []
    for line in _lower_decode_core(
            continue_decode_eos_check_interval).splitlines():
        match = re.search(r'op_name="([^"]*/reduce_or)"', line)
        if match and " reduce(" in line:
            paths.append(match.group(1))
    return paths


def test_continue_decode_no_exit_on_eos_drops_eos_reduction():
    """With the EOS check disabled, the loop body must not reduce the
    per-request EOS hits on every step (a cross-DP all-reduce on every decode
    step in the multi-device program). The only batch reduction left is the
    all-done test, which runs under a lax.cond every _ALL_DONE_CHECK_EVERY
    steps.
    """
    assert any("/cond/" not in path for path in _reduce_or_paths(1))
    no_exit_paths = _reduce_or_paths(-1)
    assert no_exit_paths
    assert all("/while/body/cond/" in path for path in no_exit_paths)


def _run_no_exit_on_eos(eos_positions, max_decode_steps):
    """continue_decode with the EOS check disabled on two rows that emit
    100 + position until the step listed in eos_positions (None: never)."""
    batch_size = len(eos_positions)
    eos_at = jnp.array([-1 if p is None else p for p in eos_positions],
                       dtype=jnp.int32)
    init_state = TpuSamplingState(
        current_tokens=jnp.full((batch_size, ), 10, dtype=jnp.int32),
        active_mask=jnp.ones((batch_size, ), dtype=jnp.bool_),
        attn_metadata=AttentionMetadata(
            input_positions=jnp.zeros((batch_size, ), dtype=jnp.int32),
            block_tables=jnp.zeros((batch_size, 16), dtype=jnp.int32),
            seq_lens=jnp.ones((batch_size, ), dtype=jnp.int32),
            query_start_loc=jnp.arange(batch_size + 1, dtype=jnp.int32),
            request_distribution=jnp.array([0, 0], dtype=jnp.int32),
            mamba=None,
        ),
        step_counter=jnp.array(0, dtype=jnp.int32),
    )

    def mock_model_fn(state, kv_caches, current_tokens, attn_metadata, *args,
                      **kwargs):
        hidden_states = attn_metadata.input_positions.astype(jnp.float32)[:,
                                                                          None,
                                                                          None]
        return kv_caches, hidden_states, None, None

    def mock_compute_logits_fn(state, hidden_states, _):
        logits = jnp.zeros((batch_size, 100))
        return logits.at[:, 0].set(hidden_states[:, 0, 0])

    def mock_sample_fn(rng, mesh, logits, sampling_metadata, **kwargs):
        pos = logits[:, 0].astype(jnp.int32)
        return jnp.where(pos == eos_at, 99, 100 + pos), None

    return continue_decode(
        state={},
        model_fn=mock_model_fn,
        compute_logits_fn=mock_compute_logits_fn,
        sample_fn=mock_sample_fn,
        init_state=init_state,
        kv_caches=[jnp.zeros((2, 10))],
        max_decode_steps=max_decode_steps,
        static_max_decode_steps=max_decode_steps,
        eos_token_id=(99, ),
        padding_token_id=-1,
        rng=jax.random.PRNGKey(0),
        mesh=None,
        sampling_metadata=None,
        continue_decode_eos_check_interval=-1,
    )


def test_continue_decode_no_exit_on_eos_stops_once_every_row_is_done():
    """Both rows hit EOS by step 2: the window stops at the first all-done
    test (after step _ALL_DONE_CHECK_EVERY - 1) instead of running all 20
    steps. The skipped steps would only have recorded padding."""
    token_buffer, _, final_state, _, _, _ = _run_no_exit_on_eos([2, 1], 20)

    steps = int(final_state.step_counter)
    assert steps == decode_loop_module._ALL_DONE_CHECK_EVERY
    expected = np.full((20, 2), -1, dtype=np.int32)
    expected[:3, 0] = [100, 101, 99]
    expected[:2, 1] = [100, 99]
    np.testing.assert_array_equal(token_buffer, expected)
    np.testing.assert_array_equal(final_state.active_mask, [False, False])
    # Finished rows stop advancing, as they would over the whole window.
    np.testing.assert_array_equal(final_state.attn_metadata.input_positions,
                                  [2, 1])


def test_continue_decode_no_exit_on_eos_runs_while_a_row_is_active():
    """A row that never hits EOS keeps the window running to the end."""
    token_buffer, _, final_state, _, _, _ = _run_no_exit_on_eos([2, None], 20)

    assert int(final_state.step_counter) == 20
    np.testing.assert_array_equal(token_buffer[:, 1], 100 + np.arange(20))
    np.testing.assert_array_equal(final_state.active_mask, [False, True])


def _primitive_names(jaxpr):
    """Primitive names in a jaxpr, including nested sub-jaxprs."""
    names = set()
    for eqn in jaxpr.eqns:
        names.add(eqn.primitive.name)
        for param in eqn.params.values():
            for sub in param if isinstance(param, (list, tuple)) else [param]:
                sub = getattr(sub, "jaxpr", sub)
                if hasattr(sub, "eqns"):
                    names |= _primitive_names(sub)
    return names


def test_continue_decode_checks_sampling_support_once():
    """sample() checks that every row fits the distributed candidate sampler.
    The check reduces over the batch, which is a cross-DP all-reduce in the
    multi-device program. The sampling params are fixed for the whole loop, so
    the check must run once before the while_loop, not on every step.
    """
    batch_size = 2

    def mock_model_fn(state, kv_caches, current_tokens, attn_metadata, *args,
                      **kwargs):
        hidden_states = attn_metadata.input_positions.astype(jnp.float32)[:,
                                                                          None,
                                                                          None]
        return kv_caches, hidden_states, None, None

    def mock_compute_logits_fn(state, hidden_states, _):
        logits = jnp.zeros((batch_size, 100))
        return logits.at[:, 0].set(hidden_states[:, 0, 0])

    def mock_sample_fn(rng, mesh, logits, sampling_metadata, **kwargs):
        supported = sampling._can_sample_distributed(sampling_metadata)
        tokens = jnp.where(supported, jnp.argmax(logits, axis=-1), 0)
        return tokens.astype(jnp.int32), None

    def run(sampling_metadata):
        step_rngs, _ = _split_rngs(jax.random.PRNGKey(0), 5, 5)
        return _decode_core_impl(
            state={},
            kv_caches=[jnp.zeros((2, 10))],
            step_rngs=step_rngs,
            sampling_metadata=sampling_metadata,
            inputs_embeds=None,
            lora_metadata=None,
            intermediate_tensors=None,
            block_tables=jnp.zeros((2, 16), dtype=jnp.int32),
            query_start_loc=jnp.array([0, 1, 2], dtype=jnp.int32),
            request_distribution=jnp.array([0, 0], dtype=jnp.int32),
            mamba_state_indices=None,
            current_tokens=jnp.array([10, 20], dtype=jnp.int32),
            active_mask=jnp.array([True, True], dtype=jnp.bool_),
            input_positions=jnp.array([0, 0], dtype=jnp.int32),
            seq_lens=jnp.array([1, 1], dtype=jnp.int32),
            model_fn=mock_model_fn,
            compute_logits_fn=mock_compute_logits_fn,
            sample_fn=mock_sample_fn,
            mesh=None,
            max_decode_steps=5,
            static_max_decode_steps=5,
            eos_token_id=(99, ),
            padding_token_id=-1,
            dp_size=1,
            pad_len=0,
            collect_expert_indices=False,
            layer_name_to_kvcache_index=(),
            is_first_rank=True,
            is_last_rank=True,
            max_logprobs=0,
            logprobs_mode="raw",
            continue_decode_eos_check_interval=-1,
        )

    metadata = TPUSupportedSamplingMetadata(
        temperature=jnp.full((batch_size, ), 0.7, dtype=jnp.float32),
        top_k=jnp.full((batch_size, ), 20, dtype=jnp.int32),
        top_p=jnp.full((batch_size, ), 0.9, dtype=jnp.float32),
        do_sampling=True,
    )
    jaxpr = jax.make_jaxpr(run)(metadata).jaxpr
    loops = [eqn for eqn in jaxpr.eqns if eqn.primitive.name == "while"]
    assert len(loops) == 1
    assert "reduce_and" in _primitive_names(jaxpr)
    assert "reduce_and" not in _primitive_names(
        loops[0].params["body_jaxpr"].jaxpr)


def test_continue_decode_exit_on_eos_interval():
    batch_size = 2
    max_decode_steps = 10
    static_max_decode_steps = 10

    init_tokens = jnp.array([10, 20], dtype=jnp.int32)
    active_mask = jnp.array([True, True], dtype=jnp.bool_)

    attn_metadata = AttentionMetadata(
        input_positions=jnp.array([0, 0], dtype=jnp.int32),
        block_tables=jnp.zeros((2, 16), dtype=jnp.int32),
        seq_lens=jnp.array([1, 1], dtype=jnp.int32),
        query_start_loc=jnp.array([0, 1, 2], dtype=jnp.int32),
        request_distribution=jnp.array([0, 0], dtype=jnp.int32),
        mamba=None,
    )

    init_state = TpuSamplingState(
        current_tokens=init_tokens,
        active_mask=active_mask,
        attn_metadata=attn_metadata,
        step_counter=jnp.array(0, dtype=jnp.int32),
    )

    kv_caches = [jnp.zeros((2, 10))]

    def mock_model_fn(state, kv_caches, current_tokens, attn_metadata, *args,
                      **kwargs):
        hidden_states = attn_metadata.input_positions.astype(jnp.float32)[:,
                                                                          None,
                                                                          None]
        return kv_caches, hidden_states, None, None

    def mock_compute_logits_fn(state, hidden_states, _):
        pos = hidden_states[:, 0, 0]
        logits = jnp.zeros((batch_size, 100))
        logits = logits.at[:, 0].set(pos)
        return logits

    def mock_sample_fn(rng, mesh, logits, sampling_metadata, **kwargs):
        pos = logits[:, 0].astype(jnp.int32)
        # Token table: step 0 (pos 0) produces 99 (EOS) for req 1
        token_table = jnp.array(
            [
                [42, 99],  # pos 0: req 1 hits EOS
                [43, -1],  # pos 1
                [44, -1],  # pos 2
                [45, -1],  # pos 3
                [46, -1],  # pos 4
            ],
            dtype=jnp.int32,
        )
        batch_idx = jnp.arange(batch_size)
        next_tokens = token_table[pos, batch_idx]
        return next_tokens, None

    rng = jax.random.PRNGKey(0)

    (
        token_buffer,
        final_kv_caches,
        final_state,
        current_rng,
        all_expert_indices,
        logprobs_tensors,
    ) = continue_decode(
        state={},
        model_fn=mock_model_fn,
        compute_logits_fn=mock_compute_logits_fn,
        sample_fn=mock_sample_fn,
        init_state=init_state,
        kv_caches=kv_caches,
        max_decode_steps=max_decode_steps,
        static_max_decode_steps=static_max_decode_steps,
        eos_token_id=(99, ),
        padding_token_id=-1,
        rng=rng,
        mesh=None,
        sampling_metadata=None,
        continue_decode_eos_check_interval=3,  # Only check exit every 3 steps
    )

    # EOS hit at step 0. Step checks at i=1, i=2 do not exit. Step check at i=3 (3 % 3 == 0) exits.
    assert int(final_state.step_counter) == 3


def _single_device_mesh():
    shape = (1, ) * len(MESH_AXIS_NAMES)
    return jax.sharding.Mesh(
        np.array(jax.devices()[:1]).reshape(shape), MESH_AXIS_NAMES)


def _run_decode_core_for_logprobs(logprobs_mode, raw_top, processed_top):
    """Run one fused decode step and return its top-1 logprob token ids.

    The stub compute_logits and sample fns peak at different vocab indices, so
    the returned index says which of the two the loop fed to the logprobs jit.
    """
    batch_size = 2
    vocab_size = 100

    def mock_model_fn(state, kv_caches, current_tokens, attn_metadata, *args,
                      **kwargs):
        hidden_states = attn_metadata.input_positions.astype(jnp.float32)[:,
                                                                          None,
                                                                          None]
        return kv_caches, hidden_states, None, None

    def mock_compute_logits_fn(state, hidden_states, _):
        return jnp.zeros((batch_size, vocab_size)).at[:, raw_top].set(10.0)

    def mock_sample_fn(rng, mesh, logits, sampling_metadata, **kwargs):
        processed_logits = jnp.zeros(
            (batch_size, vocab_size)).at[:, processed_top].set(10.0)
        next_tokens = jnp.zeros((batch_size, ), dtype=jnp.int32)
        return next_tokens, processed_logits

    step_rngs, _ = _split_rngs(jax.random.PRNGKey(0), 1, 1)
    # The logprobs jits pin out_shardings=P(), so they need a mesh in context.
    # The runner always enters one (see TPUModelRunner.execute_model); mirror
    # that here instead of tracing the loop with an empty mesh.
    mesh = _single_device_mesh()
    with jax.set_mesh(mesh):
        outputs = _decode_core_impl(
            state={},
            kv_caches=[jnp.zeros((2, 10))],
            step_rngs=step_rngs,
            sampling_metadata=TPUSupportedSamplingMetadata(logprobs=True),
            inputs_embeds=None,
            lora_metadata=None,
            intermediate_tensors=None,
            block_tables=jnp.zeros((2, 16), dtype=jnp.int32),
            query_start_loc=jnp.array([0, 1, 2], dtype=jnp.int32),
            request_distribution=jnp.array([0, 0], dtype=jnp.int32),
            mamba_state_indices=None,
            current_tokens=jnp.array([10, 20], dtype=jnp.int32),
            active_mask=jnp.array([True, True], dtype=jnp.bool_),
            input_positions=jnp.array([0, 0], dtype=jnp.int32),
            seq_lens=jnp.array([1, 1], dtype=jnp.int32),
            model_fn=mock_model_fn,
            compute_logits_fn=mock_compute_logits_fn,
            sample_fn=mock_sample_fn,
            mesh=mesh,
            max_decode_steps=1,
            static_max_decode_steps=1,
            eos_token_id=(99, ),
            padding_token_id=-1,
            dp_size=1,
            pad_len=0,
            collect_expert_indices=False,
            layer_name_to_kvcache_index=(),
            is_first_rank=True,
            is_last_rank=True,
            max_logprobs=1,
            logprobs_mode=logprobs_mode,
            continue_decode_eos_check_interval=-1,
        )
    # logprob_token_ids buffer is (steps, batch, max_logprobs + 1); column 0 is
    # the sampled token, column 1 the top-1 index.
    return np.asarray(outputs[8])[0, :, 1]


@pytest.mark.parametrize("logprobs_mode", ["raw_logprobs", "raw_logits"])
def test_decode_loop_raw_modes_use_compute_logits(logprobs_mode):
    raw_top, processed_top = 7, 13
    top1 = _run_decode_core_for_logprobs(logprobs_mode, raw_top, processed_top)
    assert np.all(top1 == raw_top)


@pytest.mark.parametrize("logprobs_mode",
                         ["processed_logprobs", "processed_logits"])
def test_decode_loop_processed_modes_use_sample_output(logprobs_mode):
    """Every processed mode must read sample()'s logits, not the raw ones.

    A literal `== "processed_logprobs"` here silently fed raw logits for
    `processed_logits`, disagreeing with `_sample_from_logits`.
    """
    raw_top, processed_top = 7, 13
    top1 = _run_decode_core_for_logprobs(logprobs_mode, raw_top, processed_top)
    assert np.all(top1 == processed_top)


@pytest.mark.parametrize("uses_mrope", [False, True])
def test_continue_decode_grouped_attention_metadata_gdn(uses_mrope):
    """Hybrid GDN + full-attention models pass GroupedAttentionMetadata with
    per-group block_tables, mamba_state_indices, and padded_num_reqs into
    continue_decode (with 1-D positions for Qwen3-Next and 2-D M-RoPE
    positions for Qwen3.5).
    """
    batch_size = 2
    max_decode_steps = 3
    static_max_decode_steps = 3
    padded_num_reqs = 8

    init_tokens = jnp.array([10, 20], dtype=jnp.int32)
    active_mask = jnp.array([True, True], dtype=jnp.bool_)
    if uses_mrope:
        input_positions = jnp.zeros((3, batch_size), dtype=jnp.int32)
    else:
        input_positions = jnp.zeros((batch_size, ), dtype=jnp.int32)
    seq_lens = jnp.array([1, 1], dtype=jnp.int32)
    query_start_loc = jnp.array([0, 1, 2], dtype=jnp.int32)
    request_distribution = jnp.array([2, 2, 2], dtype=jnp.int32)
    mamba_state_indices = jnp.array([3, 7], dtype=jnp.int32)

    bt_attn = jnp.ones((2, 16), dtype=jnp.int32)
    bt_gdn = jnp.full((2, 4), 2, dtype=jnp.int32)

    grouped_attn = GroupedAttentionMetadata(
        groups=(
            AttentionMetadata(
                input_positions=input_positions,
                block_tables=bt_attn,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                request_distribution=request_distribution,
                mamba=MambaMetadata(state_indices=mamba_state_indices),
                padded_num_reqs=padded_num_reqs,
            ),
            AttentionMetadata(
                input_positions=input_positions,
                block_tables=bt_gdn,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                request_distribution=request_distribution,
                mamba=MambaMetadata(state_indices=mamba_state_indices),
                padded_num_reqs=padded_num_reqs,
            ),
        ),
        layer_names_per_group=(("layer.0", ), ("layer.1", )),
    )

    init_state = TpuSamplingState(
        current_tokens=init_tokens,
        active_mask=active_mask,
        attn_metadata=grouped_attn,
        step_counter=jnp.array(0, dtype=jnp.int32),
    )

    kv_caches = [jnp.zeros((2, 10)), jnp.zeros((2, 4))]

    def mock_model_fn(state, kv_caches, current_tokens, attn_metadata,
                      inputs_embeds, positions, *args, **kwargs):
        assert isinstance(attn_metadata, GroupedAttentionMetadata)
        attn_layer0 = attn_metadata["layer.0"]
        attn_layer1 = attn_metadata["layer.1"]
        assert attn_layer0.padded_num_reqs == padded_num_reqs
        assert attn_layer1.padded_num_reqs == padded_num_reqs
        shared_am = kwargs.get("shared_attention_metadata")
        assert shared_am is not None
        assert shared_am.padded_num_reqs == padded_num_reqs
        pos_1d = positions[0] if positions.ndim == 2 else positions
        hidden_states = (pos_1d + attn_layer1.mamba.state_indices).astype(
            jnp.float32)[:, None, None]
        experts = jnp.ones((1, batch_size, 2), dtype=jnp.int32)
        return kv_caches, hidden_states, None, experts

    def mock_compute_logits_fn(state, hidden_states, _):
        return jnp.zeros((batch_size, 100))

    def mock_sample_fn(rng, mesh, logits, sampling_metadata, **kwargs):
        return jnp.array([42, 43], dtype=jnp.int32), None

    (
        token_buffer,
        final_kv_caches,
        final_state,
        current_rng,
        all_expert_indices,
        logprobs_tensors,
    ) = continue_decode(
        state={},
        model_fn=mock_model_fn,
        compute_logits_fn=mock_compute_logits_fn,
        sample_fn=mock_sample_fn,
        init_state=init_state,
        kv_caches=kv_caches,
        max_decode_steps=max_decode_steps,
        static_max_decode_steps=static_max_decode_steps,
        eos_token_id=(99, ),
        padding_token_id=-1,
        rng=jax.random.PRNGKey(0),
        mesh=None,
        sampling_metadata=None,
        collect_expert_indices=True,
    )

    assert int(final_state.step_counter) == 3
    assert isinstance(final_state.attn_metadata, GroupedAttentionMetadata)
    assert final_state.attn_metadata[
        "layer.0"].padded_num_reqs == padded_num_reqs
    expected_positions = ([[3, 3], [3, 3], [3, 3]] if uses_mrope else [3, 3])
    assert np.array_equal(
        final_state.attn_metadata["layer.0"].input_positions,
        expected_positions,
    )
    assert np.array_equal(final_state.attn_metadata["layer.1"].seq_lens,
                          [4, 4])
    assert all_expert_indices is not None
    assert all_expert_indices.shape == (3, 1, 2, 2)


def test_continue_decode_expert_shape_in_jit():
    trace_count = 0

    def mock_model_fn(state, kv_caches, current_tokens, attn_metadata, *args,
                      **kwargs):
        nonlocal trace_count
        trace_count += 1
        batch_size = current_tokens.shape[0]
        hidden_states = current_tokens.astype(jnp.float32)[:, None, None]
        experts = jnp.ones((2, batch_size, 4), dtype=jnp.int32)
        return kv_caches, hidden_states, None, experts

    def mock_compute_logits_fn(state, hidden_states, _):
        batch_size = hidden_states.shape[0]
        return jnp.zeros((batch_size, 100))

    def mock_sample_fn(rng, mesh, logits, sampling_metadata, **kwargs):
        batch_size = logits.shape[0]
        return jnp.full((batch_size, ), 42, dtype=jnp.int32), None

    def _make_init_state(batch_size: int) -> TpuSamplingState:
        attn_metadata = AttentionMetadata(
            input_positions=jnp.zeros((batch_size, ), dtype=jnp.int32),
            block_tables=jnp.zeros((batch_size, 16), dtype=jnp.int32),
            seq_lens=jnp.ones((batch_size, ), dtype=jnp.int32),
            query_start_loc=jnp.arange(batch_size + 1, dtype=jnp.int32),
            request_distribution=jnp.array(
                [batch_size, batch_size, batch_size], dtype=jnp.int32),
            mamba=None,
        )
        return TpuSamplingState(
            current_tokens=jnp.ones((batch_size, ), dtype=jnp.int32),
            active_mask=jnp.ones((batch_size, ), dtype=jnp.bool_),
            attn_metadata=attn_metadata,
            step_counter=jnp.array(0, dtype=jnp.int32),
        )

    kv_caches = [jnp.zeros((2, 10))]
    rng = jax.random.PRNGKey(0)

    # First call: traces once for eval_shape inside _decode_core_impl and once
    # for the lax.while_loop body during _get_decode_core() compilation.
    _, kv_caches, _, rng, all_expert_indices, _ = continue_decode(
        state={},
        model_fn=mock_model_fn,
        compute_logits_fn=mock_compute_logits_fn,
        sample_fn=mock_sample_fn,
        init_state=_make_init_state(2),
        kv_caches=kv_caches,
        max_decode_steps=3,
        static_max_decode_steps=3,
        eos_token_id=(99, ),
        padding_token_id=-1,
        rng=rng,
        mesh=None,
        sampling_metadata=None,
        collect_expert_indices=True,
        lora_metadata={"adapter": 1},
    )
    assert all_expert_indices is not None
    assert all_expert_indices.shape == (3, 2, 2, 4)
    first_call_traces = trace_count
    assert first_call_traces == 2

    # Second call with identical shapes: _get_decode_core() hits JAX's JIT
    # cache directly, so neither eval_shape nor mock_model_fn runs in Python.
    _, kv_caches, _, rng, all_expert_indices_2, _ = continue_decode(
        state={},
        model_fn=mock_model_fn,
        compute_logits_fn=mock_compute_logits_fn,
        sample_fn=mock_sample_fn,
        init_state=_make_init_state(2),
        kv_caches=[jnp.zeros((2, 10))],
        max_decode_steps=3,
        static_max_decode_steps=3,
        eos_token_id=(99, ),
        padding_token_id=-1,
        rng=rng,
        mesh=None,
        sampling_metadata=None,
        collect_expert_indices=True,
        lora_metadata={"adapter": 1},
    )
    assert all_expert_indices_2 is not None
    assert all_expert_indices_2.shape == (3, 2, 2, 4)
    assert trace_count == first_call_traces

    # Third call with a different current_tokens batch size (4 instead of 2):
    # JIT cache misses and traces the new bucket shape.
    _, _, _, _, all_expert_indices_3, _ = continue_decode(
        state={},
        model_fn=mock_model_fn,
        compute_logits_fn=mock_compute_logits_fn,
        sample_fn=mock_sample_fn,
        init_state=_make_init_state(4),
        kv_caches=[jnp.zeros((2, 10))],
        max_decode_steps=3,
        static_max_decode_steps=3,
        eos_token_id=(99, ),
        padding_token_id=-1,
        rng=rng,
        mesh=None,
        sampling_metadata=None,
        collect_expert_indices=True,
        lora_metadata={"adapter": 1},
    )
    assert all_expert_indices_3 is not None
    assert all_expert_indices_3.shape == (3, 2, 4, 4)
    assert trace_count > first_call_traces


def _run_recording_attention_seq_lens(skip_finished_rows_kv,
                                      eos_at=(2, -1),
                                      **loop_kwargs):
    """2 rows, 5 steps: row 0 samples EOS at position 2, row 1 never. The
    stub model stores each step's attention seq_lens in the KV caches: the
    per-layer metadata's in the first and the shared metadata's (which vLLM
    models read) in the second, so the returned caches hold the last step's."""
    batch_size = 2
    eos_at = jnp.array(eos_at, dtype=jnp.int32)
    init_state = TpuSamplingState(
        current_tokens=jnp.array([10, 20], dtype=jnp.int32),
        active_mask=jnp.array([True, True], dtype=jnp.bool_),
        attn_metadata=AttentionMetadata(
            input_positions=jnp.array([0, 0], dtype=jnp.int32),
            block_tables=jnp.zeros((2, 16), dtype=jnp.int32),
            seq_lens=jnp.array([1, 1], dtype=jnp.int32),
            query_start_loc=jnp.array([0, 1, 2], dtype=jnp.int32),
            request_distribution=jnp.array([0, 0], dtype=jnp.int32),
            mamba=None,
        ),
        step_counter=jnp.array(0, dtype=jnp.int32),
    )

    def mock_model_fn(state, kv_caches, current_tokens, attn_metadata, *args,
                      **kwargs):
        hidden_states = attn_metadata.input_positions.astype(jnp.float32)[:,
                                                                          None,
                                                                          None]
        return ([
            attn_metadata.seq_lens,
            kwargs["shared_attention_metadata"].seq_lens
        ], hidden_states, None, None)

    def mock_compute_logits_fn(state, hidden_states, _):
        logits = jnp.zeros((batch_size, 100))
        return logits.at[:, 0].set(hidden_states[:, 0, 0])

    def mock_sample_fn(rng, mesh, logits, sampling_metadata, **kwargs):
        pos = logits[:, 0].astype(jnp.int32)
        return jnp.where(pos == eos_at, 99, 100 + pos), None

    return continue_decode(
        state={},
        model_fn=mock_model_fn,
        compute_logits_fn=mock_compute_logits_fn,
        sample_fn=mock_sample_fn,
        init_state=init_state,
        kv_caches=[
            jnp.zeros((batch_size, ), dtype=jnp.int32) for _ in range(2)
        ],
        max_decode_steps=5,
        static_max_decode_steps=5,
        eos_token_id=(99, ),
        padding_token_id=-1,
        rng=jax.random.PRNGKey(0),
        mesh=None,
        sampling_metadata=None,
        continue_decode_eos_check_interval=-1,
        skip_finished_rows_kv=skip_finished_rows_kv,
        **loop_kwargs,
    )


def test_continue_decode_finished_rows_skip_kv():
    """A finished row reads no KV (attention seq_lens 1); the carried
    seq_lens, the tokens and the active rows do not change."""
    tokens_off, kv_off, state_off, _, _, _ = (
        _run_recording_attention_seq_lens(False))
    tokens_on, kv_on, state_on, _, _, _ = (
        _run_recording_attention_seq_lens(True))

    # Last step: row 0 finished at step 2, row 1 is at seq_len 5. Both the
    # per-layer and the shared attention metadata carry the clamp.
    for recorded in (0, 1):
        np.testing.assert_array_equal(kv_off[recorded], [3, 5])
        np.testing.assert_array_equal(kv_on[recorded], [1, 5])
    np.testing.assert_array_equal(tokens_on, tokens_off)
    np.testing.assert_array_equal(state_on.attn_metadata.seq_lens,
                                  state_off.attn_metadata.seq_lens)
    np.testing.assert_array_equal(state_on.attn_metadata.seq_lens, [3, 6])
    np.testing.assert_array_equal(state_on.active_mask, [False, True])


def test_fixed_trip_count_rows_past_window_keep_their_kv():
    """With fixed_trip_count a row past its window is re-run inactive on its
    last in-window step and must read its full KV, so the finished-row KV
    skip leaves it alone (a seq_lens of 1 would write over slot 0 of the
    row's first page while the request is still running)."""
    loop_kwargs = dict(eos_at=(-1, -1),
                       fixed_trip_count=True,
                       row_decode_steps=jnp.array([2, 5], dtype=jnp.int32))
    tokens_off, kv_off, state_off, _, _, _ = (
        _run_recording_attention_seq_lens(False, **loop_kwargs))
    tokens_on, kv_on, state_on, _, _, _ = (_run_recording_attention_seq_lens(
        True, **loop_kwargs))

    # Last step: row 0 re-runs its last in-window step (seq_lens 2), row 1
    # is at seq_len 5.
    for recorded in (0, 1):
        np.testing.assert_array_equal(kv_off[recorded], [2, 5])
        np.testing.assert_array_equal(kv_on[recorded], [2, 5])
    np.testing.assert_array_equal(tokens_on, tokens_off)
    np.testing.assert_array_equal(state_on.active_mask, [True, True])


@pytest.mark.parametrize("dp_size,pad_len", [(1, 0), (2, 0), (2, 1)])
def test_finished_rows_attention_seq_lens(dp_size, pad_len):
    active = jnp.array([True, False, False, True])
    rows_per_rank = 4 // dp_size
    seq_lens_2d = np.full((dp_size, rows_per_rank + pad_len), 7, np.int32)
    seq_lens_2d[0, 1] = 0  # An empty row keeps seq_lens 0.
    seq_lens = jnp.asarray(seq_lens_2d.ravel())

    out = np.asarray(
        decode_loop_module._finished_rows_attention_seq_lens(
            active, seq_lens, dp_size, pad_len)).reshape(dp_size, -1)

    finished = ~np.asarray(active).reshape(dp_size, rows_per_rank)
    expected = seq_lens_2d.copy()
    expected[:, :rows_per_rank][finished
                                & (seq_lens_2d[:, :rows_per_rank] > 0)] = 1
    np.testing.assert_array_equal(out, expected)


def _skip_kv_config(prefix_caching=False,
                    kv_transfer=False,
                    speculative=False,
                    prefill_cp_size=1,
                    hybrid=False):
    return SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=prefix_caching),
        kv_transfer_config=object() if kv_transfer else None,
        speculative_config=object() if speculative else None,
        sharding_config=SimpleNamespace(prefill_cp_size=prefill_cp_size),
        model_config=SimpleNamespace(is_hybrid=hybrid),
    )


def test_finished_rows_can_skip_kv():
    can_skip = decode_loop_module.finished_rows_can_skip_kv
    mesh = SimpleNamespace(shape={"data": 1, "model": 8})
    assert can_skip(_skip_kv_config(), mesh)
    assert not can_skip(_skip_kv_config(prefix_caching=True), mesh)
    assert not can_skip(_skip_kv_config(prefix_caching=None), mesh)
    # A KV connector may save or send the slot the pad KV overwrites.
    assert not can_skip(_skip_kv_config(kv_transfer=True), mesh)
    assert not can_skip(_skip_kv_config(speculative=True), mesh)
    assert not can_skip(_skip_kv_config(prefill_cp_size=2), mesh)
    assert not can_skip(_skip_kv_config(hybrid=True), mesh)
    assert not can_skip(_skip_kv_config(),
                        SimpleNamespace(shape={
                            "dcp": 2,
                            "model": 4
                        }))
    assert not can_skip(_skip_kv_config(),
                        SimpleNamespace(shape={
                            "pcp": 2,
                            "model": 4
                        }))
    with mock.patch.object(envs, "USE_BATCHED_RPA_KERNEL", True):
        assert not can_skip(_skip_kv_config(), mesh)
