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
"""
JAX-based rejection sampler for speculative decoding on TPU.

This implementation follows the same algorithm as the GPU version but is
designed for JAX/TPU compatibility. It currently only supports greedy sampling.
"""

from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec

from tpu_inference.layers.common.binary_search import topk_mask, topp_mask
from tpu_inference.layers.common.sharding import ShardingAxisName
from tpu_inference.layers.jax.sample.sampling import _prefiltered_top_k
from tpu_inference.layers.jax.sample.sampling_metadata import \
    TPUSupportedSamplingMetadata

# Placeholder token ID for rejected tokens
PLACEHOLDER_TOKEN_ID = -1
GREEDY_TEMPERATURE = -1


class RejectionSampler:
    """
    JAX-based rejection sampler for speculative decoding.

    The implementation follows the algorithm described in
    https://arxiv.org/abs/2211.17192.
    """

    def __init__(self, mesh):
        self.mesh = mesh

    def __call__(
        self,
        # [num_tokens] - flattened format
        draft_token_ids: jnp.ndarray,
        # [batch_size] - number of draft tokens per request
        num_draft_tokens: jnp.ndarray,
        # [num_tokens, vocab_size] - flattened format
        draft_probs: Optional[jnp.ndarray],
        # [num_tokens, vocab_size] - flattened format
        target_logits: jnp.ndarray,
        # [batch_size]
        bonus_token_ids: jnp.ndarray,
        sampling_metadata: TPUSupportedSamplingMetadata,
        key: Optional[jax.random.PRNGKey] = None,
    ) -> jnp.ndarray:
        """
        Perform rejection sampling on draft tokens with flattened inputs.

        Args:
            draft_token_ids: Draft token IDs in flattened format [num_tokens].
            num_draft_tokens: Number of draft tokens per request [batch_size].
            draft_probs: Draft probabilities in flattened format [num_tokens, vocab_size].
            target_probs: Target probabilities in flattened format [num_tokens, vocab_size].
            bonus_token_ids: Bonus token IDs [batch_size].
            sampling_metadata: Additional metadata needed for sampling.
            key: JAX random key for non-greedy sampling.

        Returns:
            output_token_ids: A tensor containing the final output token IDs.
        """
        return self.forward(
            draft_token_ids=draft_token_ids,
            num_draft_tokens=num_draft_tokens,
            draft_probs=draft_probs,
            target_logits=target_logits,
            bonus_token_ids=bonus_token_ids,
            sampling_metadata=sampling_metadata,
            key=key,
        )

    @jax.jit(static_argnums=(0, ))
    def forward(
        self,
        # [num_tokens] - flattened format
        draft_token_ids: jnp.ndarray,
        # [batch_size] - number of draft tokens per request
        num_draft_tokens: jnp.ndarray,
        # [num_tokens, vocab_size] - flattened format
        draft_probs: Optional[jnp.ndarray],
        # [num_tokens, vocab_size] - flattened format
        target_logits: jnp.ndarray,
        # [batch_size]
        bonus_token_ids: jnp.ndarray,
        sampling_metadata: TPUSupportedSamplingMetadata,
        key: Optional[jax.random.PRNGKey] = None,
    ) -> jnp.ndarray:
        """
        Perform rejection sampling on draft tokens with flattened inputs.

        Args:
            draft_token_ids: Draft token IDs in flattened format [num_tokens].
            num_draft_tokens: Number of draft tokens per request [batch_size].
            draft_probs: Draft probabilities in flattened format [num_tokens, vocab_size].
            target_logits: Target logits in flattened format [num_tokens, vocab_size].
            bonus_token_ids: Bonus token IDs [batch_size].
            sampling_metadata: Additional metadata needed for sampling.
            key: JAX random key for non-greedy sampling.

        Returns:
            output_token_ids: A tensor containing the final output token IDs.
        """
        # `do_sampling` / `logprobs` are static (pytree meta fields)
        do_sampling = sampling_metadata.do_sampling
        logprobs = sampling_metadata.logprobs
        needs_top_k = sampling_metadata.needs_top_k
        needs_top_p = sampling_metadata.needs_top_p

        def _forward(draft_token_ids, num_draft_tokens, draft_probs,
                     target_logits, bonus_token_ids, temperature, top_k, top_p,
                     cache_collision_dummy, key):
            # Reassemble the metadata from its sharded array fields. Each shard
            # sees only its DP rank's slice of the per-request params.
            metadata = TPUSupportedSamplingMetadata(
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                _cache_collision_dummy=cache_collision_dummy,
                do_sampling=do_sampling,
                logprobs=logprobs,
                needs_top_k=needs_top_k,
                needs_top_p=needs_top_p,
            )

            if cache_collision_dummy is not None:
                # Force a dependency on the dummy tensor's shape to ensure
                # unique HLO.
                target_logits = target_logits + 0 * jnp.sum(
                    cache_collision_dummy)

            if key is not None:
                axis_id = jax.lax.axis_index(ShardingAxisName.ATTN_DATA)
                key = jax.random.fold_in(key, axis_id)

            def _run_full_vocab(_):
                target_probs = (_compute_probs(target_logits, num_draft_tokens,
                                               metadata)
                                if do_sampling else target_logits)
                return rejection_sample(
                    draft_token_ids,
                    num_draft_tokens,
                    draft_probs,
                    target_probs,
                    bonus_token_ids,
                    do_sampling,
                    key=key,
                )

            if (do_sampling and draft_probs is None and metadata.needs_top_k
                    and key is not None):
                can_cand = _can_use_candidate_rejection(
                    draft_probs, num_draft_tokens, metadata)

                def _run_cand(_):
                    toks, incomplete = _candidate_random_rejection_sample(
                        draft_token_ids,
                        num_draft_tokens,
                        target_logits,
                        bonus_token_ids,
                        metadata,
                        key,
                    )
                    return jax.lax.cond(incomplete,
                                        _run_full_vocab,
                                        lambda _: toks,
                                        operand=None)

                return jax.lax.cond(can_cand,
                                    _run_cand,
                                    _run_full_vocab,
                                    operand=None)

            return _run_full_vocab(None)

        data = PartitionSpec(ShardingAxisName.ATTN_DATA)

        def _spec(value, spec):
            return spec if value is not None else None

        output_token_ids = jax.shard_map(
            _forward,
            mesh=self.mesh,
            in_specs=(
                _spec(draft_token_ids, data),  # draft_token_ids
                _spec(num_draft_tokens, data),
                _spec(draft_probs, data),
                _spec(target_logits, data),
                _spec(bonus_token_ids, data),
                _spec(sampling_metadata.temperature, data),
                _spec(sampling_metadata.top_k, data),
                _spec(sampling_metadata.top_p, data),
                # _cache_collision_dummy: small, replicated across shards.
                _spec(sampling_metadata._cache_collision_dummy,
                      PartitionSpec()),
                _spec(key, PartitionSpec()),  # key
            ),
            out_specs=data,
        )(
            draft_token_ids,
            num_draft_tokens,
            draft_probs,
            target_logits,
            bonus_token_ids,
            sampling_metadata.temperature,
            sampling_metadata.top_k,
            sampling_metadata.top_p,
            sampling_metadata._cache_collision_dummy,
            key,
        )
        return output_token_ids

    @staticmethod
    def parse_output(
        output_token_ids: jnp.ndarray,
        vocab_size: int,
        num_draft_tokens_cpu: np.ndarray,
        batch_size: int,
        padded_tokens_length: int,
        dp_size: int,
        req_indices_dp: dict,
    ) -> list[list[int]]:
        """Parse the output of the rejection sampler.

        Args:
            output_token_ids: The sampled token IDs in shape
                [num_tokens + batch_size]. The first num_tokens elements are
                the main tokens, and the last batch_size elements are bonus tokens.
                Rejected tokens are replaced with `PLACEHOLDER_TOKEN_ID`.
            vocab_size: The size of the vocabulary.
            num_draft_tokens_cpu: Number of draft tokens per request [batch_size]
                as a numpy array on CPU.
            batch_size: The number of requests in the batch.
            padded_tokens_length: The padded length of the main tokens in the output.

        Returns:
            A list of lists of token IDs.
        """
        # Convert JAX array to numpy for easier manipulation
        output_token_ids_np_dp = np.asarray(output_token_ids)

        assert padded_tokens_length % dp_size == 0
        assert output_token_ids_np_dp.size % dp_size == 0
        padded_tokens_length = padded_tokens_length // dp_size
        per_rank_output_size = output_token_ids_np_dp.size // dp_size

        outputs = [[] for _ in range(batch_size)]
        for rank in range(dp_size):
            output_token_ids_np = output_token_ids_np_dp[rank *
                                                         per_rank_output_size:
                                                         (1 + rank) *
                                                         per_rank_output_size]
            assert output_token_ids_np.size == per_rank_output_size

            # Split main tokens and bonus tokens
            main_tokens = output_token_ids_np[:
                                              padded_tokens_length]  # [num_tokens]
            bonus_tokens = output_token_ids_np[padded_tokens_length:]
            padded_num_seqs_per_rank = bonus_tokens.size
            cur_rank_num_draft_tokens = num_draft_tokens_cpu[
                rank * padded_num_seqs_per_rank:(rank + 1) *
                padded_num_seqs_per_rank]

            # Reconstruct per-sequence outputs

            start_idx = 0
            req_indices = req_indices_dp[rank]
            for i, req_idx in enumerate(req_indices):

                seq_length = int(cur_rank_num_draft_tokens[i])
                end_idx = start_idx + seq_length

                # Get main tokens for this sequence
                seq_main_tokens = main_tokens[start_idx:end_idx]

                # Filter out placeholder tokens
                valid_main_tokens = seq_main_tokens[
                    (seq_main_tokens != PLACEHOLDER_TOKEN_ID)
                    & (seq_main_tokens < vocab_size)]

                # Add bonus token if it's valid
                bonus_token = bonus_tokens[i]
                if bonus_token != PLACEHOLDER_TOKEN_ID and bonus_token < vocab_size:
                    seq_tokens = np.concatenate(
                        [valid_main_tokens, [bonus_token]])
                else:
                    seq_tokens = valid_main_tokens

                # reorders per-rank outputs back to the original batch ordering
                outputs[req_idx] = seq_tokens.tolist()
                start_idx = end_idx

        return outputs


_MAX_CANDIDATE_TOP_K = 64
_CANDIDATE_CAPACITY = 128


def _can_use_candidate_rejection(
    draft_probs: Optional[jax.Array],
    num_draft_tokens: jax.Array,
    sampling_metadata: TPUSupportedSamplingMetadata,
) -> jax.Array:
    """True when every active row can run in O(T * C) candidate space."""
    if draft_probs is not None or not sampling_metadata.needs_top_k:
        return jnp.array(False)
    if sampling_metadata.top_k is None:
        return jnp.array(False)
    # Padded request slots carry num_draft_tokens == 0 and default top_k == 0.
    has_draft = num_draft_tokens > 0
    row_ok = (~has_draft) | ((sampling_metadata.top_k >= 1) &
                             (sampling_metadata.top_k <= _MAX_CANDIDATE_TOP_K))
    return jnp.all(row_ok)


def _topp_mask_sorted_candidates(
    cand_logits: jax.Array,
    top_p: jax.Array,
) -> jax.Array:
    """Exact top-p masking on descending-sorted candidates `[T, C]`."""
    probs = jax.nn.softmax(cand_logits, axis=-1)
    cum_probs = jnp.cumsum(probs, axis=-1)
    exceeds = cum_probs >= top_p[:, None]
    last_idx = cand_logits.shape[-1] - 1
    cutoff_idx = jnp.where(jnp.any(exceeds, axis=-1),
                           jnp.argmax(exceeds, axis=-1), last_idx)
    threshold = jnp.take_along_axis(cand_logits, cutoff_idx[:, None], axis=-1)
    keep = (cand_logits >= threshold) | (top_p[:, None] >= 1.0)
    return jnp.where(keep, cand_logits, -jnp.inf)


def _candidate_random_rejection_sample(
    draft_token_ids: jax.Array,
    num_draft_tokens: jax.Array,
    target_logits: jax.Array,
    bonus_token_ids: jax.Array,
    sampling_metadata: TPUSupportedSamplingMetadata,
    key: jax.random.PRNGKey,
) -> tuple[jax.Array, jax.Array]:
    """Fast O(T * C) random rejection sampling over top-128 candidates.

    Avoids full-vocabulary binary-search top-k/top-p, softmax, and Gumbel-Max
    recovery when all active requests use `1 <= top_k <= 64` and `draft_probs`
    is None. Returns `(output_token_ids, incomplete)` where `incomplete`
    triggers an exact full-vocabulary fallback if >128 tokens tie at the top-k
    cutoff.
    """
    total_tokens, vocab_size = target_logits.shape
    batch_size = num_draft_tokens.shape[0]
    cap = min(_CANDIDATE_CAPACITY, vocab_size)

    logits_f32 = target_logits.astype(jnp.float32)
    if vocab_size >= 4096 and total_tokens > 0:
        cand_logits, cand_ids = _prefiltered_top_k(logits_f32, cap)
    else:
        cand_logits, cand_ids = jax.lax.top_k(logits_f32, cap)

    segment_ids, group_indices = _get_segment_info(num_draft_tokens,
                                                   total_tokens)
    top_k = sampling_metadata.top_k[segment_ids]
    top_p = sampling_metadata.top_p[segment_ids]
    temperatures = sampling_metadata.temperature[segment_ids]

    safe_k = jnp.clip(top_k, 1, cap)
    kth_val = jnp.take_along_axis(cand_logits, (safe_k - 1)[:, None], axis=-1)
    # Tie-overflow check on active draft tokens: if the cap-th candidate
    # reaches the k-th value and cap < vocab_size, more than `cap` tokens may
    # tie at the cutoff, so fall back to the full-vocabulary path.
    active_tok = group_indices < num_draft_tokens[segment_ids]
    incomplete = (jnp.any(active_tok & (cand_logits[:, -1] >= kth_val[:, 0]))
                  if cap < vocab_size else jnp.array(False))

    cand_logits = jnp.where(cand_logits >= kth_val, cand_logits, -jnp.inf)
    if sampling_metadata.needs_top_p:
        cand_logits = _topp_mask_sorted_candidates(cand_logits, top_p)
    cand_logits = cand_logits / (temperatures[:, None] + 1e-9)
    cand_probs = jax.nn.softmax(cand_logits, axis=-1)

    uniform_key, recover_key = jax.random.split(key)
    valid_draft = (draft_token_ids >= 0) & (draft_token_ids < vocab_size)
    safe_draft_ids = jnp.where(valid_draft, draft_token_ids, 0)
    matches_draft = valid_draft[:, None] & (cand_ids == safe_draft_ids[:,
                                                                       None])
    target_token_probs = jnp.sum(jnp.where(matches_draft, cand_probs, 0.0),
                                 axis=-1)

    uniform_probs = jax.random.uniform(uniform_key, shape=(total_tokens, ))
    ratio = target_token_probs / (1.0 + 1e-9)
    accepted = valid_draft & (ratio >= uniform_probs)

    rejections = ~accepted
    large_value = total_tokens
    rejection_indices = jnp.where(rejections, group_indices, large_value)
    first_rejection_idx_per_segment = jax.ops.segment_min(
        data=rejection_indices.astype(jnp.int32),
        segment_ids=segment_ids,
        num_segments=batch_size,
        indices_are_sorted=True,
    )
    max_int = jnp.iinfo(jnp.int32).max
    first_rejection_idx_per_segment = jnp.where(
        first_rejection_idx_per_segment == max_int, large_value,
        first_rejection_idx_per_segment)

    # Sample recovered tokens strictly over the `cap` candidates.
    new_dist = jnp.where(matches_draft, 0.0, cand_probs)
    q = jax.random.exponential(recover_key, shape=new_dist.shape)
    rec_pos = jnp.argmax(new_dist / (q + 1e-9), axis=-1)
    rec_tok = jnp.take_along_axis(cand_ids, rec_pos[:, None],
                                  axis=-1).squeeze(-1)
    recovered_token_ids = jnp.where(jnp.any(new_dist > 0.0, axis=-1), rec_tok,
                                    jnp.int32(0))

    first_rejection_idx_broadcast = jnp.repeat(
        first_rejection_idx_per_segment,
        num_draft_tokens,
        total_repeat_length=total_tokens)
    main_tokens = jnp.where(
        group_indices < first_rejection_idx_broadcast, draft_token_ids,
        jnp.where(group_indices == first_rejection_idx_broadcast,
                  recovered_token_ids, PLACEHOLDER_TOKEN_ID))
    all_accepted = first_rejection_idx_per_segment == large_value
    should_get_bonus = all_accepted | (num_draft_tokens == 0)
    bonus_tokens = jnp.where(should_get_bonus, bonus_token_ids,
                             PLACEHOLDER_TOKEN_ID)
    return jnp.concatenate([main_tokens, bonus_tokens]), incomplete


def _compute_probs(
    logits: jnp.ndarray,
    num_draft_tokens: jnp.ndarray,
    sampling_metadata: TPUSupportedSamplingMetadata,
) -> jnp.ndarray:
    """
    Apply top-k, top-p, and temperature to logits and compute probabilities.
    """
    total_tokens = logits.shape[0]
    segment_ids, _ = _get_segment_info(num_draft_tokens, total_tokens)

    # Expand sampling params from [batch_size] to [num_tokens]
    top_k = sampling_metadata.top_k[segment_ids]
    top_p = sampling_metadata.top_p[segment_ids]
    temperatures = sampling_metadata.temperature[segment_ids]

    # Apply top-k and top-p masking
    logits = logits.astype(jnp.float32)
    if sampling_metadata.needs_top_k:
        # Only apply top-k masking if k > 0 for each token
        should_apply_topk = jnp.expand_dims(top_k > 0, axis=-1)
        topk_masked = topk_mask(logits, top_k, replace_val=-jnp.inf)
        logits = jnp.where(should_apply_topk, topk_masked, logits)

    if sampling_metadata.needs_top_p:
        # Only apply top-p masking if p < 1.0 for each token
        should_apply_topp = jnp.expand_dims(top_p < 1.0, axis=-1)
        topp_masked = topp_mask(logits, top_p, replace_val=-jnp.inf)
        logits = jnp.where(should_apply_topp, topp_masked, logits)

    # Apply temperature scaling
    temperatures = jnp.expand_dims(temperatures, axis=-1)
    # Add epsilon to avoid division by zero
    logits /= (temperatures + 1e-9)

    return jax.nn.softmax(logits, axis=-1)


def _get_segment_info(num_draft_tokens: jax.Array, total_tokens: int):
    """Helper to create segment IDs and per-segment indices."""
    batch_size = num_draft_tokens.shape[0]

    # `segment_ids` assigns a unique ID to each token, corresponding to its
    # sequence in the batch. E.g., [0, 0, 0, 1, 1, 2, 2, 2, 2] for sequences [3, 2, 4].
    segment_ids = jnp.repeat(jnp.arange(batch_size),
                             num_draft_tokens,
                             total_repeat_length=total_tokens)

    # `group_indices` creates a within-segment index for each token.
    # E.g., [0, 1, 2, 0, 1, 0, 1, 2, 3] for the example above.
    segment_starts = jnp.concatenate(
        [jnp.array([0]), jnp.cumsum(num_draft_tokens)[:-1]])
    broadcast_starts = jnp.repeat(segment_starts,
                                  num_draft_tokens,
                                  total_repeat_length=total_tokens)
    group_indices = jnp.arange(total_tokens) - broadcast_starts
    return segment_ids, group_indices


def _sample_recovered_tokens(
    draft_token_ids: jax.Array,
    draft_probs: Optional[jax.Array],
    target_probs: jax.Array,
    key: jax.random.PRNGKey,
) -> jax.Array:
    """
    Sample recovered tokens using the Gumbel-Max trick.
    This is used when a draft token is rejected in random sampling.
    """
    if draft_probs is not None:
        # The new distribution is p' = max(p_target - p_draft, 0)
        new_dist = jnp.maximum(target_probs - draft_probs, 0)
    else:
        # If no draft probs, the new distribution is the target distribution
        # with the draft token's probability zeroed out.
        vocab_size = target_probs.shape[-1]
        mask = jax.nn.one_hot(draft_token_ids, vocab_size, dtype=jnp.bool)
        new_dist = target_probs * ~mask

    # Gumbel-Max trick to sample from the new distribution:
    # y = argmax(log(p') + g) where g ~ Gumbel(0,1)
    # This is equivalent to argmax(p' / q) where q ~ Exponential(1)
    q = jax.random.exponential(key, shape=new_dist.shape)

    # Add a small epsilon to avoid division by zero
    recovered_token_ids = jnp.argmax(new_dist / (q + 1e-9), axis=-1)
    return recovered_token_ids


def rejection_sample(
    # [num_tokens] - flattened format
    draft_token_ids: jnp.ndarray,
    # [batch_size] - JAX array
    num_draft_tokens: jnp.ndarray,
    # [num_tokens, vocab_size] - flattened format
    draft_probs: Optional[jnp.ndarray],
    # [num_tokens, vocab_size] - flattened format
    target_probs: jnp.ndarray,
    # [batch_size]
    bonus_token_ids: jnp.ndarray,
    do_sampling: bool,
    key: Optional[jax.random.PRNGKey] = None,
) -> jnp.ndarray:
    """
    Perform rejection sampling on draft tokens with flattened inputs.

    Args:
        draft_token_ids: Draft token IDs in flattened format [num_tokens].
        num_draft_tokens: Number of draft tokens per request [batch_size].
        draft_probs: Draft probabilities in flattened format [num_tokens, vocab_size].
        target_probs: Target probabilities in flattened format [num_tokens, vocab_size].
        bonus_token_ids: Bonus token IDs [batch_size].
        do_sampling: Whether to perform sampling.
        key: JAX random key for non-greedy sampling.

    Returns:
        output_token_ids: Output token IDs [num_tokens + batch_size].
    """
    if do_sampling is False:
        greedy_output = _greedy_rejection_sample_with_segment(
            draft_token_ids, target_probs, num_draft_tokens, bonus_token_ids)
        return greedy_output

    # Random path
    if key is None:
        raise ValueError(
            "A random key must be provided for non-greedy sampling.")

    random_output = _random_rejection_sample_with_segment(
        draft_token_ids,
        draft_probs,
        target_probs,
        num_draft_tokens,
        bonus_token_ids,
        key,
    )

    return random_output


def _random_rejection_sample_with_segment(
    draft_token_ids: jax.Array,
    draft_probs: Optional[jax.Array],
    target_probs: jax.Array,
    num_draft_tokens: jax.Array,
    bonus_token_ids: jax.Array,
    key: jax.random.PRNGKey,
) -> jax.Array:
    """
    Performs random speculative decoding validation in a vectorized, jittable manner.
    """
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]

    # Split random key
    uniform_key, recover_key = jax.random.split(key)

    # --- Step 1: Get Segment Info ---
    segment_ids, group_indices = _get_segment_info(num_draft_tokens,
                                                   total_tokens)

    # --- Step 2: Acceptance/Rejection Logic ---
    # Reject padded (-1) draft slots from `Scheduler` `pad_spec_decode`;
    # otherwise JAX wraps -1 to `vocab_size - 1` in `take_along_axis`.
    vocab_size = target_probs.shape[-1]
    valid_draft = (draft_token_ids >= 0) & (draft_token_ids < vocab_size)
    safe_draft_ids = jnp.where(valid_draft, draft_token_ids, 0)
    if draft_probs is not None:
        draft_token_probs = jnp.take_along_axis(draft_probs,
                                                safe_draft_ids[:, None],
                                                axis=-1).squeeze(-1)
    else:
        draft_token_probs = 1.0

    target_token_probs = jnp.take_along_axis(target_probs,
                                             safe_draft_ids[:, None],
                                             axis=-1).squeeze(-1)

    uniform_probs = jax.random.uniform(uniform_key, shape=(total_tokens, ))

    # Acceptance condition: p_target(d) / p_draft(d) >= u
    ratio = target_token_probs / (draft_token_probs + 1e-9)
    accepted = valid_draft & (ratio >= uniform_probs)

    # --- Step 3: Find First Rejection ---
    rejections = ~accepted
    large_value = total_tokens
    rejection_indices = jnp.where(rejections, group_indices, large_value)

    first_rejection_idx_per_segment = jax.ops.segment_min(
        data=rejection_indices.astype(jnp.int32),
        segment_ids=segment_ids,
        num_segments=batch_size,
        indices_are_sorted=True,
    )

    max_int = jnp.iinfo(jnp.int32).max
    first_rejection_idx_per_segment = jnp.where(
        first_rejection_idx_per_segment == max_int, large_value,
        first_rejection_idx_per_segment)

    # --- Step 4: Sample Recovered Tokens ---
    recovered_token_ids = _sample_recovered_tokens(draft_token_ids,
                                                   draft_probs, target_probs,
                                                   recover_key)

    # --- Step 5: Generate Main Token Output ---
    first_rejection_idx_broadcast = jnp.repeat(
        first_rejection_idx_per_segment,
        num_draft_tokens,
        total_repeat_length=total_tokens)

    main_tokens = jnp.where(
        group_indices < first_rejection_idx_broadcast, draft_token_ids,
        jnp.where(group_indices == first_rejection_idx_broadcast,
                  recovered_token_ids, PLACEHOLDER_TOKEN_ID))

    # --- Step 6: Handle Bonus Tokens ---
    all_accepted = first_rejection_idx_per_segment == large_value
    no_draft_tokens = num_draft_tokens == 0
    should_get_bonus = all_accepted | no_draft_tokens
    bonus_tokens = jnp.where(should_get_bonus, bonus_token_ids,
                             PLACEHOLDER_TOKEN_ID)

    # --- Step 7: Concatenate ---
    return jnp.concatenate([main_tokens, bonus_tokens])


# TODO(pooyam): Optimize/Profile this implementation further. Currently, I just want working e2e. There might be overheads with `parse_output` that can be optimized on TPU.
# I should Benchmark against the following approaches:
# - Using `jax.lax.segment_xyz`` to work with flattened inputs instead of batched inputs.
# - Using vectorized implementation using `cumprod` and other masking tricks.
# - A pallas kernel similar to the Triton implementation.
# - Scan based approach.
# Overall, I expect XLA to optimize the scan-based approach pretty well, but
# it would be good to compare performance against other methods.
def _greedy_rejection_sample_with_segment(
    draft_token_ids: jax.Array,
    target_probs: jax.Array,
    num_draft_tokens: jax.Array,
    bonus_token_ids: jax.Array,
) -> jax.Array:
    """
    Performs greedy speculative decoding validation in a vectorized, jittable manner.

    This function compares draft tokens with the target model's outputs. For each
    sequence in the batch, it accepts tokens as long as the draft and target match.
    When a mismatch occurs, it takes the target model's token and invalidates the
    rest of the tokens in that sequence by setting them to -1.

    Args:
        draft_token_ids: A 1D JAX array (num_tokens,) of integers representing the
                         concatenated draft tokens for all sequences in the batch.
        target_probs: A 2D JAX array (num_tokens, vocab_size) of floats representing
                      the concatenated target model's probabilities.
        num_draft_tokens: A 1D JAX array (batch_size,) of integers specifying the
                          number of draft tokens for each sequence in the batch.
        bonus_token_ids: A 1D JAX array (batch_size,) of integers representing the
                         bonus token for each sequence.

    Returns:
        A 1D JAX array (num_tokens + batch_size,) containing the validated token
        sequence followed by bonus tokens (or -1 if not accepted).
    """
    # Get target argmax
    target_logits_argmax = jnp.argmax(target_probs, axis=-1)

    # --- Step 1: Create Segment IDs and Per-Segment Indices ---
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    segment_ids, group_indices = _get_segment_info(num_draft_tokens,
                                                   total_tokens)

    # --- Step 2: Find the First Mismatch in Each Segment ---

    # Find all mismatches between draft and target tokens.
    mismatches = draft_token_ids != target_logits_argmax

    # To find the *first* mismatch, we use a trick with segment_min.
    # We create an array where mismatched positions hold their `group_index`
    # and matched positions hold a large value.
    large_value = total_tokens
    mismatch_indices = jnp.where(mismatches, group_indices, large_value)

    # `segment_min` finds the minimum `mismatch_index` for each segment. This
    # effectively gives us the `group_index` of the first mismatch.
    # For sequences with no mismatches, the result will be `large_value`.
    first_mismatch_idx_per_segment = jax.ops.segment_min(
        data=mismatch_indices.astype(jnp.int32),
        segment_ids=segment_ids,
        num_segments=batch_size,
        indices_are_sorted=True,
    )

    # Handle empty segments (where num_draft_tokens is 0). `segment_min` returns
    # the dtype's max value for empty segments; we replace it with our large_value
    # for consistency.
    max_int = jnp.iinfo(jnp.int32).max
    first_mismatch_idx_per_segment = jnp.where(
        first_mismatch_idx_per_segment == max_int, large_value,
        first_mismatch_idx_per_segment)

    # --- Step 3: Broadcast Mismatch Info and Generate Main Token Output ---

    # Broadcast the first mismatch index back to the original token dimension.
    first_mismatch_idx_broadcast = jnp.repeat(first_mismatch_idx_per_segment,
                                              num_draft_tokens,
                                              total_repeat_length=total_tokens)

    # The final logic for main tokens:
    # A token is valid if its `group_index` is less than or equal to the
    # index of the first mismatch in its segment.
    # - If `group_index < first_mismatch_idx`, the draft was correct.
    # - If `group_index == first_mismatch_idx`, this is the correction token.
    # - If `group_index > first_mismatch_idx`, the token is invalid (-1).
    main_tokens = jnp.where(group_indices <= first_mismatch_idx_broadcast,
                            target_logits_argmax, PLACEHOLDER_TOKEN_ID)

    # --- Step 4: Handle Bonus Tokens ---

    # A sequence gets its bonus token if there were no mismatches
    # (first_mismatch_idx_per_segment == large_value)
    all_accepted = first_mismatch_idx_per_segment == large_value

    # For sequences with no draft tokens, we should still give them the bonus token
    # since there's nothing to reject
    no_draft_tokens = num_draft_tokens == 0
    should_get_bonus = all_accepted | no_draft_tokens

    bonus_tokens = jnp.where(should_get_bonus, bonus_token_ids,
                             PLACEHOLDER_TOKEN_ID)

    # --- Step 5: Concatenate Main Tokens and Bonus Tokens ---

    output = jnp.concatenate([main_tokens, bonus_tokens])

    return output
