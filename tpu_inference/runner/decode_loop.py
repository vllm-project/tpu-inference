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

import functools
from dataclasses import dataclass
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
from vllm.v1.outputs import LogprobsTensors

from tpu_inference import envs
from tpu_inference.layers.common.attention_metadata import (
    AttentionMetadata, GroupedAttentionMetadata, MambaMetadata,
    SharedAttentionMetadata)
from tpu_inference.models.common.compiler_options import (
    get_sampling_compiler_options, get_step_fn_compiler_options)

# How often the fused decode loop tests whether every row has finished when
# CONTINUE_DECODE_EOS_CHECK_INTERVAL <= 0 (no per-step any-EOS exit).
_ALL_DONE_CHECK_EVERY = 8


def _all_done(i, new_mask):
    """On-device bool scalar: no row is active after step i.

    Evaluated after steps _ALL_DONE_CHECK_EVERY - 1, 2 * _ALL_DONE_CHECK_EVERY
    - 1, ... and False on the other steps. The test reduces over the batch (an
    all-reduce across DP ranks), so it runs under a lax.cond on the replicated
    step counter instead of on every step. Stopping there only skips
    iterations that would record padding: finished rows no longer advance
    their positions or sequence lengths.
    """
    return jax.lax.cond((i + 1) % _ALL_DONE_CHECK_EVERY == 0,
                        lambda m: jnp.logical_not(jnp.any(m)),
                        lambda m: jnp.zeros((), dtype=jnp.bool_), new_mask)


def _unpack_attn_metadata(
    attn: AttentionMetadata | GroupedAttentionMetadata,
) -> tuple[
        AttentionMetadata,
        jax.Array | tuple[jax.Array | None, ...] | None,
        tuple[tuple[str, ...], ...] | None,
]:
    if isinstance(attn, GroupedAttentionMetadata):
        first_attn = attn.groups[0]
        block_tables = tuple(g.block_tables for g in attn.groups)
        return first_attn, block_tables, attn.layer_names_per_group
    return attn, attn.block_tables, None


def _build_attn_metadata(
    *,
    input_positions: jax.Array,
    block_tables: jax.Array | tuple[jax.Array | None, ...] | None,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    mamba_state_indices: jax.Array | None,
    padded_num_reqs: int,
    layer_names_per_group: tuple[tuple[str, ...], ...] | None,
) -> AttentionMetadata | GroupedAttentionMetadata:
    mamba = (MambaMetadata(state_indices=mamba_state_indices)
             if mamba_state_indices is not None else None)
    if layer_names_per_group is None:
        return AttentionMetadata(
            input_positions=input_positions,
            block_tables=block_tables,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
            mamba=mamba,
            padded_num_reqs=padded_num_reqs,
        )
    return GroupedAttentionMetadata(
        groups=tuple(
            AttentionMetadata(
                input_positions=input_positions,
                block_tables=bt,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                request_distribution=request_distribution,
                mamba=mamba,
                padded_num_reqs=padded_num_reqs,
            ) for bt in block_tables),
        layer_names_per_group=layer_names_per_group,
    )


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "current_tokens",
        "active_mask",
        "attn_metadata",
        "step_counter",
    ],
    meta_fields=[],
)
@dataclass
class TpuSamplingState:
    # (batch_size,)
    current_tokens: jax.Array
    # (batch_size,)
    active_mask: jax.Array
    # AttentionMetadata or GroupedAttentionMetadata PyTree
    attn_metadata: AttentionMetadata | GroupedAttentionMetadata
    # scalar
    step_counter: jax.Array


@functools.partial(
    jax.jit,
    static_argnames=["eos_token_id", "padding_token_id", "dp_size", "pad_len"])
def _update_loop_state(
    next_tokens: jax.Array,
    active_mask: jax.Array,
    input_positions: jax.Array,
    seq_lens: jax.Array,
    eos_token_id: tuple[int, ...],
    padding_token_id: int,
    dp_size: int,
    pad_len: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    eos_arr = jnp.atleast_1d(jnp.array(eos_token_id, dtype=jnp.int32))
    is_eos = jnp.any(next_tokens[:, None] == eos_arr[None, :], axis=-1)
    new_active_mask = jnp.logical_and(active_mask, jnp.logical_not(is_eos))
    next_input_ids = jnp.where(new_active_mask, next_tokens, padding_token_id)
    increment = new_active_mask.astype(jnp.int32)
    new_positions = input_positions + increment

    # Fix DP padding bug by exposing DP dimension as 2D before padding
    increment_2d = increment.reshape(dp_size, -1)
    seq_lens_2d = seq_lens.reshape(dp_size, -1)
    if pad_len > 0:
        padded_increment_2d = jnp.pad(increment_2d, ((0, 0), (0, pad_len)))
    else:
        padded_increment_2d = increment_2d[:, :seq_lens_2d.shape[1]]
    new_seq_lens = (seq_lens_2d + padded_increment_2d).ravel()

    # Compute the token to record in generated_tokens
    step_record_tokens = jnp.where(active_mask, next_tokens, padding_token_id)

    any_hit_eos = jnp.any(jnp.logical_and(active_mask, is_eos))

    return new_active_mask, next_input_ids, new_positions, new_seq_lens, step_record_tokens, any_hit_eos


def finished_rows_can_skip_kv(vllm_config: Any, mesh: Any) -> bool:
    """Whether the fused decode loop may stop finished rows reading their KV.

    A row that sampled EOS stays in the batch until the window ends, and its
    attention output is discarded (its later tokens are padding). Giving it
    seq_lens=1 in the attention metadata skips reading its KV; the pad KV of
    that step then goes to slot 0 of the row's own first page instead of the
    slot after its last token. Neither slot is read again, which holds when no
    page is shared between requests and only the per-sequence attention
    kernel reads this metadata, so this is False when any of these is on:
    prefix caching, a KV connector (`kv_transfer_config`, which may save or
    send the overwritten slot), speculative decoding, prefill or decode
    context parallelism, the batched RPA kernel, or a hybrid (linear
    attention) model.
    """
    cache_config = getattr(vllm_config, "cache_config", None)
    if getattr(cache_config, "enable_prefix_caching", True) is not False:
        return False
    if getattr(vllm_config, "kv_transfer_config", None) is not None:
        return False
    if getattr(vllm_config, "speculative_config", None) is not None:
        return False
    sharding_config = getattr(vllm_config, "sharding_config", None)
    if (getattr(sharding_config, "prefill_cp_size", 1) or 1) != 1:
        return False
    mesh_shape = dict(getattr(mesh, "shape", None) or {})
    if mesh_shape.get("pcp", 1) != 1 or mesh_shape.get("dcp", 1) != 1:
        return False
    if envs.USE_BATCHED_RPA_KERNEL:
        return False
    model_config = getattr(vllm_config, "model_config", None)
    return not getattr(model_config, "is_hybrid", False)


def _finished_rows_attention_seq_lens(active_mask: jax.Array,
                                      seq_lens: jax.Array, dp_size: int,
                                      pad_len: int) -> jax.Array:
    """seq_lens for the attention metadata: 1 for the rows that finished
    before this step (and have seq_lens > 0), laid out per DP rank as
    _update_loop_state lays out its increment. The carried seq_lens are not
    changed."""
    finished_2d = jnp.logical_not(active_mask).reshape(dp_size, -1)
    seq_lens_2d = seq_lens.reshape(dp_size, -1)
    if pad_len > 0:
        finished_2d = jnp.pad(finished_2d, ((0, 0), (0, pad_len)))
    else:
        finished_2d = finished_2d[:, :seq_lens_2d.shape[1]]
    finished = finished_2d.ravel()
    return jnp.where(jnp.logical_and(finished, seq_lens > 0),
                     jnp.ones_like(seq_lens), seq_lens)


@functools.partial(jax.jit, static_argnums=(1, ))
def _split_rngs(rng, static_size, dynamic_size):
    all_rngs = jax.random.split(rng, static_size + 1)
    # Keep the per-step keys as an array (not a Python tuple): the decode loop
    # is a lax.while_loop, so step keys are indexed by a *traced* step counter,
    # which requires array indexing.
    return all_rngs[:static_size], all_rngs[dynamic_size]


def _decode_core_impl(
    *,
    state,
    kv_caches,
    step_rngs,
    sampling_metadata,
    inputs_embeds,
    lora_metadata,
    intermediate_tensors,
    block_tables,
    query_start_loc,
    request_distribution,
    mamba_state_indices,
    current_tokens,
    active_mask,
    input_positions,
    seq_lens,
    model_fn,
    compute_logits_fn,
    sample_fn,
    mesh,
    max_decode_steps,
    static_max_decode_steps,
    eos_token_id,
    padding_token_id,
    dp_size,
    pad_len,
    layer_name_to_kvcache_index,
    is_first_rank,
    is_last_rank,
    max_logprobs,
    logprobs_mode,
    collect_expert_indices: bool = False,
    continue_decode_eos_check_interval: int = 1,
    padded_num_reqs: int = -1,
    layer_names_per_group: tuple[tuple[str, ...], ...] | None = None,
    fixed_trip_count: bool = False,
    row_decode_steps: jax.Array | None = None,
    skip_finished_rows_kv: bool = False,
):
    has_logprobs = False if sampling_metadata is None else sampling_metadata.logprobs
    from tpu_inference.layers.jax.sample.sampling import (
        distributed_sampling_allowed, with_distributed_sampling_support)
    allow_distributed_sampling = distributed_sampling_allowed(
        has_logprobs, logprobs_mode)
    if sampling_metadata is not None:
        # The sampling params do not change inside the loop. Check once here
        # whether every row fits the distributed candidate sampler; inside
        # sample() that check is a cross-DP all-reduce on every decode step.
        sampling_metadata = with_distributed_sampling_support(
            sampling_metadata)

    # Discover the per-step expert-indices shape at JIT trace time without
    # executing a step. Gated by collect_expert_indices so the abstract trace is
    # skipped for the common non-MoE path. Because _decode_core_impl is wrapped
    # in @jax.jit, this block only executes during compilation/tracing and has
    # zero runtime overhead once compiled.
    has_experts = False
    expert_shape = None
    expert_dtype = None
    if collect_expert_indices:

        def _model_experts_only(
            state_arg,
            kv_caches_arg,
            current_tokens_arg,
            input_positions_arg,
            seq_lens_arg,
            block_tables_arg,
            query_start_loc_arg,
            request_distribution_arg,
            mamba_state_indices_arg,
            inputs_embeds_arg,
            lora_metadata_arg,
            intermediate_tensors_arg,
        ):
            am = _build_attn_metadata(
                input_positions=input_positions_arg,
                block_tables=block_tables_arg,
                seq_lens=seq_lens_arg,
                query_start_loc=query_start_loc_arg,
                request_distribution=request_distribution_arg,
                mamba_state_indices=mamba_state_indices_arg,
                padded_num_reqs=padded_num_reqs,
                layer_names_per_group=layer_names_per_group,
            )
            shared_am = SharedAttentionMetadata(
                input_positions=input_positions_arg,
                seq_lens=seq_lens_arg,
                query_start_loc=query_start_loc_arg,
                request_distribution=request_distribution_arg,
                padded_num_reqs=padded_num_reqs,
            )
            _, _, _, experts = model_fn(
                state_arg,
                kv_caches_arg,
                current_tokens_arg,
                am,
                inputs_embeds_arg,
                input_positions_arg,
                layer_name_to_kvcache_index,
                lora_metadata_arg,
                intermediate_tensors_arg,
                is_first_rank,
                is_last_rank,
                shared_attention_metadata=shared_am,
            )
            return experts

        expert_struct = jax.eval_shape(
            _model_experts_only,
            state,
            kv_caches,
            current_tokens,
            input_positions,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            mamba_state_indices,
            inputs_embeds,
            lora_metadata,
            intermediate_tensors,
        )
        if expert_struct is not None:
            has_experts = True
            expert_shape = tuple(expert_struct.shape)
            expert_dtype = expert_struct.dtype

    def _run_one_step(step_idx, ct, am, pos, sl, kvc):
        step_rng = step_rngs[step_idx]
        # The finished-row clamp keys on the step's active mask. With
        # fixed_trip_count that mask also turns off rows that are only past
        # their window; such a row re-runs its last in-window step and must
        # read and rewrite its full KV, so the clamp is off in that mode.
        attn_sl = (_finished_rows_attention_seq_lens(am, sl, dp_size, pad_len)
                   if skip_finished_rows_kv and not fixed_trip_count else sl)
        attn_metadata = _build_attn_metadata(
            input_positions=pos,
            block_tables=block_tables,
            seq_lens=attn_sl,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
            mamba_state_indices=mamba_state_indices,
            padded_num_reqs=padded_num_reqs,
            layer_names_per_group=layer_names_per_group,
        )
        shared_attn_metadata = SharedAttentionMetadata(
            input_positions=pos,
            seq_lens=attn_sl,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
            padded_num_reqs=padded_num_reqs,
        )
        kvc, hidden_states, _, expert_indices_step = model_fn(
            state,
            kvc,
            ct,
            attn_metadata,
            inputs_embeds,
            pos,
            layer_name_to_kvcache_index,
            lora_metadata,
            intermediate_tensors,
            is_first_rank,
            is_last_rank,
            shared_attention_metadata=shared_attn_metadata,
        )
        logits = compute_logits_fn(state, hidden_states, None)
        logits = logits.astype(jnp.float32)
        next_tokens, processed_logits = sample_fn(
            step_rng,
            mesh,
            logits,
            sampling_metadata,
            allow_distributed_sampling=allow_distributed_sampling)
        (new_active_mask, next_input_ids, new_positions, new_seq_lens,
         step_record_tokens, any_hit_eos) = _update_loop_state(
             next_tokens,
             am,
             pos,
             sl,
             eos_token_id,
             padding_token_id,
             dp_size,
             pad_len,
         )

        lp_ids_step = None
        lp_val_step = None
        lp_ranks_step = None
        if has_logprobs:
            from tpu_inference.layers.jax.sample.sampling import (
                compute_and_gather_logprobs, logprobs_use_processed_logits)
            logprobs_logits = (processed_logits
                               if logprobs_use_processed_logits(logprobs_mode)
                               else logits)
            step_logprobs = compute_and_gather_logprobs(
                logprobs_logits, next_tokens, max_logprobs)
            lp_ids_step = step_logprobs.logprob_token_ids
            lp_val_step = step_logprobs.logprobs
            lp_ranks_step = step_logprobs.selected_token_ranks

        return (next_input_ids, new_active_mask, new_positions, new_seq_lens,
                kvc, step_record_tokens, expert_indices_step, lp_ids_step,
                lp_val_step, lp_ranks_step, any_hit_eos)

    batch_size = current_tokens.shape[0]
    token_buffer = jnp.full((static_max_decode_steps, batch_size),
                            padding_token_id,
                            dtype=current_tokens.dtype)
    expert_buffer = None
    if has_experts:
        expert_buffer = jnp.zeros((static_max_decode_steps, ) + expert_shape,
                                  dtype=expert_dtype)

    logprob_token_ids_buffer = None
    logprobs_buffer = None
    selected_token_ranks_buffer = None
    if has_logprobs:
        logprob_token_ids_buffer = jnp.zeros(
            (static_max_decode_steps, batch_size, max_logprobs + 1),
            dtype=jnp.int32)
        logprobs_buffer = jnp.zeros(
            (static_max_decode_steps, batch_size, max_logprobs + 1),
            dtype=jnp.float32)
        selected_token_ranks_buffer = jnp.zeros(
            (static_max_decode_steps, batch_size), dtype=jnp.int32)

    def _pack(i, ct, am, pos, sl, kvc, tb, eb, lp_ids, lp_val, lp_ranks, eos):
        base = [i, ct, am, pos, sl, kvc, tb]
        if has_experts:
            base.append(eb)
        if has_logprobs:
            base.extend([lp_ids, lp_val, lp_ranks])
        base.append(eos)
        return tuple(base)

    def _unpack(carry):
        i, ct, am, pos, sl, kvc, tb = carry[:7]
        idx = 7
        eb = None
        if has_experts:
            eb = carry[idx]
            idx += 1

        lp_ids = None
        lp_val = None
        lp_ranks = None
        if has_logprobs:
            lp_ids = carry[idx]
            lp_val = carry[idx + 1]
            lp_ranks = carry[idx + 2]
            idx += 3

        eos = carry[idx]
        return i, ct, am, pos, sl, kvc, tb, eb, lp_ids, lp_val, lp_ranks, eos

    # See fixed_trip_count below: the bound is then static, and it is the trip
    # count when the EOS early exit is off.
    loop_bound = (static_max_decode_steps
                  if fixed_trip_count else max_decode_steps)

    def cond_fn(carry):
        i = carry[0]
        eos_flag = carry[-1]
        not_done = i < loop_bound
        if continue_decode_eos_check_interval <= 0:
            # eos_flag carries "every row is done" in this mode (_all_done);
            # it stays False under fixed_trip_count.
            return jnp.logical_and(not_done, jnp.logical_not(eos_flag))
        should_check_eos = (i % continue_decode_eos_check_interval == 0)
        return jnp.logical_and(
            not_done,
            jnp.logical_not(jnp.logical_and(eos_flag, should_check_eos)),
        )

    def body_fn(carry):
        (i, ct, am, pos, sl, kvc, tb, eb, lp_ids_buf, lp_val_buf, lp_ranks_buf,
         eos_flag) = _unpack(carry)
        (next_ct, new_mask, new_pos, new_sl, kvc, rec_tokens, experts,
         lp_ids_step, lp_val_step, lp_ranks_step,
         hit) = _run_one_step(i, ct, am, pos, sl, kvc)
        tb = tb.at[i].set(rec_tokens)
        if has_experts:
            eb = eb.at[i].set(experts)
        if has_logprobs:
            lp_ids_buf = lp_ids_buf.at[i].set(lp_ids_step)
            lp_val_buf = lp_val_buf.at[i].set(lp_val_step)
            lp_ranks_buf = lp_ranks_buf.at[i].set(lp_ranks_step)
        if continue_decode_eos_check_interval <= 0:
            # No per-step any-EOS exit in this mode, so the compiler can drop
            # the per-step `any_hit_eos` reduction, a cross-DP all-reduce over
            # every device on each decode iteration. The flag carries the
            # periodic all-done test instead, except under fixed_trip_count:
            # its trip count must not depend on the data, so the flag stays
            # False and the loop runs exactly loop_bound iterations.
            if fixed_trip_count:
                new_eos_flag = eos_flag
            else:
                new_eos_flag = _all_done(i, new_mask)
        else:
            new_eos_flag = jnp.logical_or(eos_flag, hit)
        return _pack(i + 1, next_ct, new_mask, new_pos, new_sl, kvc, tb, eb,
                     lp_ids_buf, lp_val_buf, lp_ranks_buf, new_eos_flag)

    init_carry = _pack(
        jnp.array(0, dtype=jnp.int32),
        current_tokens,
        active_mask,
        input_positions,
        seq_lens,
        kv_caches,
        token_buffer,
        expert_buffer if has_experts else None,
        logprob_token_ids_buffer,
        logprobs_buffer,
        selected_token_ranks_buffer,
        jnp.array(False),
    )
    if fixed_trip_count:
        # Data-independent loop bound: run up to static_max_decode_steps
        # iterations, exactly that many when continue_decode_eos_check_interval
        # <= 0 (an EOS check still stops the loop early, as in the stock loop).
        # Each row has its own window: row r may sample and advance only in
        # the first row_window[r] iterations (row_decode_steps[r] capped at
        # max_decode_steps, or max_decode_steps for every row when
        # row_decode_steps is None). Each later iteration re-runs the row's
        # inputs of its last in-window step with the row inactive (nothing
        # recorded, no EOS hit, nothing advanced), so it rewrites the same KV
        # values into the same slots and never touches a position past the
        # row's window (e.g. past max_model_len). Rows inside their window
        # step exactly as in the stock loop. Each row's loop state is kept as
        # of the end of its window.
        if row_decode_steps is None:
            row_window = jnp.full(current_tokens.shape, max_decode_steps,
                                  jnp.int32)
        else:
            row_window = jnp.minimum(row_decode_steps, max_decode_steps)

        def seq_lens_layout(row_mask):
            # Lay a per-row mask out like seq_lens, the way _update_loop_state
            # lays out `increment`. Padding entries of seq_lens never change,
            # so their mask value does not matter.
            row_mask = row_mask.reshape(dp_size, -1)
            if pad_len > 0:
                row_mask = jnp.pad(row_mask, ((0, 0), (0, pad_len)),
                                   constant_values=True)
            else:
                row_mask = row_mask[:, :seq_lens.shape[0] // dp_size]
            return row_mask.ravel()

        def fixed_cond_fn(carry):
            return cond_fn(carry[0])

        def fixed_body_fn(carry):
            inner, replay = carry
            i, ct, am, pos, sl = inner[:5]
            in_window = i < row_window
            in_window_sl = seq_lens_layout(in_window)

            # Rows are the last axis of ct, am and pos (also for M-RoPE
            # positions); seq_lens uses its own layout.
            def pick(on, off, masks):
                return tuple(
                    jnp.where(m, a, b) for m, a, b in zip(masks, on, off))

            step_masks = (in_window, in_window, in_window_sl)
            step_ct, step_pos, step_sl = pick((ct, pos, sl), replay,
                                              step_masks)
            step_am = jnp.logical_and(am, in_window)
            new_inner = body_fn((i, step_ct, step_am, step_pos, step_sl) +
                                tuple(inner[5:]))
            kept = pick(tuple(new_inner[1:5]), (ct, am, pos, sl),
                        (in_window, in_window, in_window, in_window_sl))
            new_inner = (new_inner[0], ) + kept + tuple(new_inner[5:])
            return new_inner, pick((ct, pos, sl), replay, step_masks)

        final_carry, _ = jax.lax.while_loop(
            fixed_cond_fn, fixed_body_fn,
            (init_carry, (current_tokens, input_positions, seq_lens)))
    else:
        final_carry = jax.lax.while_loop(cond_fn, body_fn, init_carry)
    (step_idx_final, current_tokens, active_mask, positions, seq_lens,
     kv_caches, token_buffer, expert_buffer, lp_ids_buffer, lp_val_buffer,
     lp_ranks_buffer, _) = _unpack(final_carry)
    if fixed_trip_count:
        # Report only the steps that could produce tokens.
        step_idx_final = jnp.minimum(step_idx_final, max_decode_steps)

    return (step_idx_final, current_tokens, active_mask, positions, seq_lens,
            kv_caches, token_buffer, expert_buffer, lp_ids_buffer,
            lp_val_buffer, lp_ranks_buffer)


@functools.lru_cache(maxsize=1)
def _get_decode_core():
    """Build the fused-decode loop jit on first use.

    The compiler options are hoisted here from the model's step fn: JAX forbids
    `compiler_options` on a nested jit, and the step fn is called from inside
    this loop's `while_loop` body. They must come from
    `get_step_fn_compiler_options()` rather than a literal, so the fused program
    is compiled with exactly the same options as the non-fused decode path --
    that function also returns the SparseCore offload thresholds whenever
    `SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES` is non-zero (it defaults to
    "auto"), which a hardcoded literal silently dropped.

    Built lazily, not at import: the "auto" path queries the TPU VMEM size and
    needs initialized devices. Cached so the jit is constructed once rather than
    per call, which would rebuild the dispatch wrapper on every decode step.
    """
    return functools.partial(
        jax.jit,
        static_argnames=(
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
            "padded_num_reqs",
            "layer_names_per_group",
            "fixed_trip_count",
            "skip_finished_rows_kv",
        ),
        donate_argnames=("kv_caches", ),
        compiler_options={
            **get_step_fn_compiler_options(),
            **get_sampling_compiler_options(),
        },
    )(_decode_core_impl)


def _sample_in_loop(*args, **kwargs):
    """`sample` as the fused loop calls it.

    The loop consumes the sampled tokens itself (the next step's inputs and
    the token buffer, all inside the same jit), so they can stay sharded over
    the data axes. A module-level function, so that the `sample_fn` static
    argument stays the same object across calls.
    """
    from tpu_inference.layers.jax.sample.sampling import sample
    return sample.__wrapped__(*args, shard_tokens=True, **kwargs)


def continue_decode(
    state: dict,
    model_fn: Callable,
    compute_logits_fn: Callable,
    sample_fn: Callable,
    init_state: TpuSamplingState,
    kv_caches: Any,
    max_decode_steps: int,
    static_max_decode_steps: int,
    eos_token_id: tuple[int, ...],
    padding_token_id: int,
    rng: jax.Array,
    *,
    mesh: Any,
    sampling_metadata: Any,
    inputs_embeds: jax.Array | None = None,
    layer_name_to_kvcache_index: tuple[tuple[str, int], ...] = (),
    lora_metadata: dict | None = None,
    intermediate_tensors: dict[str, jax.Array] | None = None,
    is_first_rank: bool = True,
    is_last_rank: bool = True,
    dp_size: int = 1,
    collect_expert_indices: bool = False,
    max_logprobs: int = 0,
    logprobs_mode: str = "raw",
    continue_decode_eos_check_interval: int = 1,
    fixed_trip_count: bool = False,
    row_decode_steps: jax.Array | None = None,
    skip_finished_rows_kv: bool = False,
) -> tuple[jax.Array, Any, TpuSamplingState, jax.Array, jax.Array | None,
           Optional["LogprobsTensors"]]:
    """Run the TPU decode loop as one fused, kv-cache-donating program.

    Args:
      state: Model state dict (weights; passed through, not donated).
      model_fn: Stable model forward callable.
      compute_logits_fn: Stable logits callable.
      sample_fn: Stable sampling callable with signature
        (rng, mesh, logits, sampling_metadata, allow_distributed_sampling=...)
        -> (next_tokens, _). Must be a stable object (not a per-call closure)
        so the jit cache persists; per-call sampling data is threaded via
        `sampling_metadata`. `sample` itself is swapped for
        `_sample_in_loop`, which samples with `shard_tokens=True` because
        the loop consumes the tokens inside its own jit.
      init_state: Initial TpuSamplingState.
      kv_caches: KV caches. Donated into the fused loop and returned updated.
      max_decode_steps: Number of steps that may sample and advance requests
        (the safe window). Traced, so one executable serves every window. It
        bounds the loop unless fixed_trip_count is set.
      static_max_decode_steps: Static maximum number of steps. Sizes the
        per-step buffers and the RNG split, and bounds the loop when
        fixed_trip_count is set.
      eos_token_id: EOS token ID(s).
      padding_token_id: Padding token ID.
      rng: RNG key.
      mesh: Device mesh (static; stable runner object).
      sampling_metadata: Per-call sampling metadata pytree (traced).
      inputs_embeds: Optional input embeddings.
      layer_name_to_kvcache_index: Mapping from layer name to KV cache index.
      lora_metadata: Optional LoRA metadata.
      intermediate_tensors: Optional intermediate tensors.
      is_first_rank: Whether this is the first PP rank.
      is_last_rank: Whether this is the last PP rank.
      dp_size: Data parallel size.
      collect_expert_indices: Whether model_fn returns routed-expert indices
        (caller derives this from
        vllm_config.aux_output_config.enable_return_routed_experts). When True the
        expert-indices shape is discovered via jax.eval_shape inside the JIT
        at trace time (no runtime overhead) to presize the accumulation buffer.
      max_logprobs: Minimum number of logprobs to retain per token.
      logprobs_mode: Logprobs mode from model config. The processed modes
        (see PROCESSED_LOGPROBS_MODES) read sample()'s transformed logits;
        the raw modes read compute_logits' output.
      fixed_trip_count: If True, the loop is bounded by
        static_max_decode_steps instead of max_decode_steps, but only the
        first max_decode_steps iterations may sample or advance a request.
        The trip count is data-independent (always static_max_decode_steps)
        only with continue_decode_eos_check_interval <= 0: an EOS check still
        stops the loop at the next check after any row hits EOS, as in the
        stock loop. Each later iteration re-runs the model on exactly
        the inputs of the last such step, so it writes the same KV values to
        the same slots and touches no position the stock loop would not.
        generated_tokens, the final state and step_counter equal those of a
        fixed_trip_count=False run (rows past step_counter in the other
        per-step buffers stay don't-care). Recurrent per-request state (e.g.
        Mamba) is not preserved by the re-runs, so this must not be combined
        with such models when max_decode_steps < static_max_decode_steps.
      row_decode_steps: Optional (batch_size,) int32 array, laid out like
        init_state.current_tokens; requires fixed_trip_count. Gives each row
        its own window: row r may sample and advance only in the first
        min(row_decode_steps[r], max_decode_steps) iterations, and is
        re-run, as above, on the inputs of its own last in-window step
        after that, while rows with a longer window keep stepping. Row r's
        generated tokens, final state and KV writes then equal those of a
        stock run whose window is that row's own window; its entries in
        generated_tokens past that window are padding, so the caller must
        trim each row to its own window. step_counter is unchanged (at most
        max_decode_steps). The same recurrent-state caveat applies to rows
        whose window is shorter than static_max_decode_steps.
      continue_decode_eos_check_interval: How often the loop observes the
        any-row-hit-EOS early exit (<= 0: never).
      skip_finished_rows_kv: Rows that already finished read no KV in
        attention; only valid where finished_rows_can_skip_kv() holds.
        Ignored with fixed_trip_count, whose rows past their window are
        re-run inactive and must read their full KV.

    Returns:
      Tuple of (generated_tokens, final_kv_caches, final_state, final_rng,
      all_expert_indices, logprobs_tensors). generated_tokens is a fixed-size
      (static_max_decode_steps, batch_size) array and all_expert_indices, when
      not None, is (static_max_decode_steps, ...); rows beyond
      final_state.step_counter are padding (step_counter is at most
      max_decode_steps, and an early EOS exit may stop before that), so the
      caller must trim with final_state.step_counter.
    """
    from tpu_inference.layers.jax.sample.sampling import sample
    if sample_fn is sample:
        sample_fn = _sample_in_loop
    if row_decode_steps is not None and not fixed_trip_count:
        raise ValueError("row_decode_steps requires fixed_trip_count=True")

    first_attn, block_tables, layer_names_per_group = _unpack_attn_metadata(
        init_state.attn_metadata)
    batch_size = init_state.current_tokens.shape[0]
    seq_lens_size = first_attn.seq_lens.shape[0]
    pad_len = (seq_lens_size - batch_size) // dp_size

    step_rngs, current_rng = _split_rngs(rng, static_max_decode_steps,
                                         max_decode_steps)

    mamba_state_indices = (first_attn.mamba.state_indices
                           if first_attn.mamba is not None else None)
    (step_counter, current_tokens, active_mask, positions, seq_lens, kv_caches,
     token_buffer, expert_buffer, lp_ids_buffer, lp_val_buffer,
     lp_ranks_buffer) = _get_decode_core()(
         state=state,
         kv_caches=kv_caches,
         step_rngs=step_rngs,
         sampling_metadata=sampling_metadata,
         inputs_embeds=inputs_embeds,
         lora_metadata=lora_metadata,
         intermediate_tensors=intermediate_tensors,
         block_tables=block_tables,
         query_start_loc=first_attn.query_start_loc,
         request_distribution=first_attn.request_distribution,
         mamba_state_indices=mamba_state_indices,
         current_tokens=init_state.current_tokens,
         active_mask=init_state.active_mask,
         input_positions=first_attn.input_positions,
         seq_lens=first_attn.seq_lens,
         model_fn=model_fn,
         compute_logits_fn=compute_logits_fn,
         sample_fn=sample_fn,
         mesh=mesh,
         max_decode_steps=max_decode_steps,
         static_max_decode_steps=static_max_decode_steps,
         eos_token_id=eos_token_id,
         padding_token_id=padding_token_id,
         dp_size=dp_size,
         pad_len=pad_len,
         collect_expert_indices=collect_expert_indices,
         layer_name_to_kvcache_index=layer_name_to_kvcache_index,
         is_first_rank=is_first_rank,
         is_last_rank=is_last_rank,
         max_logprobs=max_logprobs,
         logprobs_mode=logprobs_mode,
         continue_decode_eos_check_interval=continue_decode_eos_check_interval,
         padded_num_reqs=first_attn.padded_num_reqs,
         layer_names_per_group=layer_names_per_group,
         fixed_trip_count=fixed_trip_count,
         row_decode_steps=row_decode_steps,
         skip_finished_rows_kv=skip_finished_rows_kv,
     )

    final_state = TpuSamplingState(
        current_tokens=current_tokens,
        active_mask=active_mask,
        attn_metadata=_build_attn_metadata(
            input_positions=positions,
            block_tables=block_tables,
            seq_lens=seq_lens,
            query_start_loc=first_attn.query_start_loc,
            request_distribution=first_attn.request_distribution,
            mamba_state_indices=mamba_state_indices,
            padded_num_reqs=first_attn.padded_num_reqs,
            layer_names_per_group=layer_names_per_group,
        ),
        step_counter=step_counter.astype(jnp.int32),
    )

    all_expert_indices = expert_buffer

    logprobs_tensors = None
    if sampling_metadata is not None and sampling_metadata.logprobs:
        logprobs_tensors = LogprobsTensors(
            logprob_token_ids=lp_ids_buffer,
            logprobs=lp_val_buffer,
            selected_token_ranks=lp_ranks_buffer,
        )

    return (token_buffer, kv_caches, final_state, current_rng,
            all_expert_indices, logprobs_tensors)
