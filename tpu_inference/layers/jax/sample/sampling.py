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

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Dict, List, Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental.layout import Layout, with_layout_constraint
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.v1.outputs import LogprobsTensors

from tpu_inference import envs
from tpu_inference.layers.common.binary_search import topk_mask, topp_mask
from tpu_inference.layers.common.sharding import ShardingAxisName
from tpu_inference.layers.jax.sample.sampling_metadata import \
    TPUSupportedSamplingMetadata
from tpu_inference.logger import init_logger
from tpu_inference.models.common.compiler_options import \
    get_sampling_compiler_options
from tpu_inference.utils import TPU_SECOND_LAST_MINOR

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import VllmSchedulerOutput

    from tpu_inference.runner.input_batch import CachedRequestState

logger = init_logger(__name__)

_SAMPLING_EPS = 1e-5

# Largest chunk size the top-k prefilter tries.
_MAX_PREFILTER_CHUNK = 256
# Empirical v6e/TPU crossover where chunked prefilter outperforms lax.top_k.
_AUTO_TOPK_PREFILTER_MIN_LOGITS = 8193


def _distributed_sampling_max_top_k() -> int:
    """Static top-k capacity used to shape the compiled candidate sampler."""
    max_top_k = envs.DISTRIBUTED_SAMPLING_MAX_TOP_K
    if max_top_k < 1:
        raise ValueError("DISTRIBUTED_SAMPLING_MAX_TOP_K must be >= 1, got "
                         f"{max_top_k}")
    return max_top_k


def _distributed_sampling_candidates_per_shard() -> int:
    # Retaining twice the supported top-k reduces tie-overflow fallbacks while
    # preserving the existing 128 candidates for the default max_top_k of 64.
    return 2 * _distributed_sampling_max_top_k()


def _mesh_axes(
    mesh: Mesh,
    axes: str | tuple[str | None, ...] | list[str | None] | None,
) -> tuple[str, ...]:
    """Axes from `axes` that are present in `mesh`."""
    axes = axes if isinstance(axes, (tuple, list)) else (axes, )
    return tuple(axis for axis in axes if axis in mesh.axis_names)


def _distributed_sampling_fits(mesh: Mesh, vocab_size: int) -> bool:
    """Whether each vocab shard can provide the static candidate capacity."""
    tensor_axes = _mesh_axes(mesh, ShardingAxisName.MLP_TENSOR)
    if not tensor_axes:
        return False
    num_vocab_shards = math.prod(mesh.shape[axis] for axis in tensor_axes)
    if vocab_size % num_vocab_shards != 0:
        return False
    local_vocab_size = vocab_size // num_vocab_shards
    return local_vocab_size >= _distributed_sampling_candidates_per_shard()


def logprobs_use_processed_logits(logprobs_mode) -> bool:
    return logprobs_mode in PROCESSED_LOGPROBS_MODES


def distributed_sampling_allowed(logprobs: bool, logprobs_mode) -> bool:
    """Whether sampling can return raw logits for the requested logprob mode."""
    return not (logprobs and logprobs_use_processed_logits(logprobs_mode))


def _can_sample_distributed(
        tpu_sampling_metadata: TPUSupportedSamplingMetadata) -> jax.Array:
    """Whether every row is supported by distributed candidate sampling."""
    if tpu_sampling_metadata.distributed_sampling_supported is not None:
        return tpu_sampling_metadata.distributed_sampling_supported
    is_greedy = tpu_sampling_metadata.temperature < _SAMPLING_EPS
    max_top_k = _distributed_sampling_max_top_k()
    has_topk = ((tpu_sampling_metadata.top_k > 0)
                & (tpu_sampling_metadata.top_k <= max_top_k))
    has_topp_only = ((tpu_sampling_metadata.top_k <= 0)
                     & (tpu_sampling_metadata.top_p < 1.0))
    supported = (has_topk | has_topp_only) & (tpu_sampling_metadata.top_p
                                              > 0.0)
    return jnp.all(is_greedy | supported)


def _topk_prefilter_enabled(num_values: Optional[int] = None) -> bool:
    """Whether candidate sampling uses the chunked top-k prefilter."""
    override = envs.ENABLE_TOPK_PREFILTER
    if override is not None:
        return bool(override)
    if num_values is None:
        return False
    return num_values >= _AUTO_TOPK_PREFILTER_MIN_LOGITS


def _topk_prefilter_chunk(num_values: int, k: int) -> int:
    """Returns the chunk size that sorts the fewest values, or 0 to skip.

    Multiples of 8 (`TPU_SECOND_LAST_MINOR`) fill whole float32 TPU tiles, so
    they are tried first (they were faster in micro-benchmarks). If none
    divides the shard, any divisor is used (e.g. chunk 11 for 12628 values),
    which still beats lax.top_k.
    """
    tile = TPU_SECOND_LAST_MINOR
    multiples_of_tile = range(tile, _MAX_PREFILTER_CHUNK + 1, tile)
    any_size = range(2, _MAX_PREFILTER_CHUNK + 1)
    for candidates in (multiples_of_tile, any_size):
        best_chunk, best_cost = 0, num_values
        for candidate in candidates:
            if num_values % candidate or num_values // candidate < k:
                continue
            cost = num_values // candidate + k * candidate
            if cost < best_cost:
                best_chunk, best_cost = candidate, cost
        if best_chunk:
            return best_chunk
    return 0


def _prefiltered_top_k(
        values: jax.Array,
        k: int,
        chunk: Optional[int] = None) -> tuple[jax.Array, jax.Array]:
    """Same values as `lax.top_k(values, k)`, but only the k chunks with the
    largest maxima (which hold every top-k value) go through the final top-k.

    Chunk c holds values c, c + num_chunks, c + 2 * num_chunks, ..., so the
    chunk maxima are an elementwise max across rows. On TPU7x this layout is
    faster than contiguous chunks.

    Like `lax.top_k`, the values come back in descending order;
    `_merge_topk_candidates` relies on this. Indices of tied values may differ
    from `lax.top_k`.
    """
    batch, num_values = values.shape
    if chunk is None:
        chunk = _topk_prefilter_chunk(num_values, k)
    if chunk == 0:
        logger.warning_once(
            "Top-k prefilter skipped: no chunk size up to %d helps for %d "
            "values per vocab shard, so sampling uses lax.top_k.",
            _MAX_PREFILTER_CHUNK, num_values)
        return lax.top_k(values, k)
    num_chunks = num_values // chunk
    # chunks[b, r, c] = values[b, r * num_chunks + c].
    chunks = values.reshape(batch, chunk, num_chunks)
    _, chunk_ids = lax.top_k(jnp.max(chunks, axis=1), k)
    candidates = jnp.take_along_axis(chunks, chunk_ids[:, None, :], axis=2)
    top_values, positions = lax.top_k(candidates.reshape(batch, chunk * k), k)
    top_ids = ((positions // k) * num_chunks +
               jnp.take_along_axis(chunk_ids, positions % k, axis=1))
    return top_values, top_ids


def _topp_mask_sorted(values: jax.Array, top_p: jax.Array,
                      replace_val: float) -> jax.Array:
    """`topp_mask` for a few candidates: one sort instead of 32 passes."""
    sorted_values = -lax.sort(-values, dimension=values.ndim - 1)
    cumulative = jnp.cumsum(jax.nn.softmax(sorted_values, axis=-1), axis=-1)
    cutoff = jnp.sum(cumulative < top_p[:, None], axis=-1, keepdims=True)
    cutoff = jnp.minimum(cutoff, values.shape[-1] - 1)
    threshold = jnp.take_along_axis(sorted_values, cutoff, axis=-1)
    return jnp.where(values >= threshold, values, replace_val)


def _shard_topk_candidates(values: jax.Array,
                           k: int) -> tuple[jax.Array, jax.Array]:
    """Each vocab shard's top-k candidates, in descending order."""
    if _topk_prefilter_enabled(values.shape[-1]):
        return _prefiltered_top_k(values, k)
    return lax.top_k(values, k)


def with_distributed_sampling_support(
    tpu_sampling_metadata: TPUSupportedSamplingMetadata
) -> TPUSupportedSamplingMetadata:
    """Precomputes the every-row check for a batch that is sampled many times.

    The check reduces over all rows. When the rows are sharded over data
    parallel ranks, that is a cross-device all-reduce, so a loop that samples
    the same batch on every step should compute it once, outside the loop.
    """
    if not tpu_sampling_metadata.do_sampling:
        return tpu_sampling_metadata
    return replace(tpu_sampling_metadata,
                   distributed_sampling_supported=_can_sample_distributed(
                       tpu_sampling_metadata))


@dataclass
class PromptLogprobsReqSnap:
    """Per-request state snapshotted at step N for use in get_output()."""
    req_id: str
    req_state: "CachedRequestState"  # Stable request state reference; CPU buffer is pre-allocated.
    req_offset: int  # Absolute row index into the full-batch logprobs tensor.
    start_idx: int  # Number of computed tokens.
    num_logits: int  # Number of rows to copy from the TPU tensor to the CPU accumulator.
    is_last_chunk: bool  # True if this is the final chunk of the prompt logprobs.
    num_k: int  # Number of top logprobs to retain for this request.


@dataclass
class PromptLogprobsAsyncData:
    """Holds async-copied prompt logprob tensors + per-request snapshots for get_output()."""
    tensors: LogprobsTensors  # Result of _jax_logprobs_copy_to_host_async (pending transfer).
    req_snaps: List[PromptLogprobsReqSnap]


def _jax_logprobs_copy_to_host_async(
        logprobs_tensors: LogprobsTensors) -> LogprobsTensors:
    """Initiate non-blocking TPU-to-host copies for all logprobs arrays."""
    return LogprobsTensors(
        logprob_token_ids=jax.copy_to_host_async(
            logprobs_tensors.logprob_token_ids),
        logprobs=jax.copy_to_host_async(logprobs_tensors.logprobs),
        selected_token_ranks=jax.copy_to_host_async(
            logprobs_tensors.selected_token_ranks),
    )


def _apply_sampling_transforms(
    logits: jax.Array,
    tpu_sampling_metadata: TPUSupportedSamplingMetadata,
) -> jax.Array:
    """Apply temperature scaling, top-k, and top-p filtering to logits.

    This extracts the common logit processing logic used by both the sampling
    path and the processed-logprobs path so that the transformations are
    applied identically.

    Args:
        logits: (B, vocab_size) raw logits in float32.
        tpu_sampling_metadata: Sampling parameters (temperature, top_k, top_p).

    Returns:
        Processed logits with temperature, top-k, and top-p applied.
    """
    if not tpu_sampling_metadata.do_sampling:
        return logits

    # Temperature scaling
    temperatures = tpu_sampling_metadata.temperature.astype(logits.dtype)
    temperatures = jnp.expand_dims(temperatures, axis=-1)
    logits = logits / temperatures

    if tpu_sampling_metadata.needs_top_k:
        # Only apply top-k masking if k > 0 for each token
        top_k = tpu_sampling_metadata.top_k
        should_apply_topk = jnp.expand_dims(top_k > 0, axis=-1)
        topk_masked = topk_mask(logits, top_k, replace_val=-1e12)
        logits = jnp.where(should_apply_topk, topk_masked, logits)

    if tpu_sampling_metadata.needs_top_p:
        # Only apply top-p masking if p < 1.0 for each token
        top_p = tpu_sampling_metadata.top_p
        should_apply_topp = jnp.expand_dims(top_p < 1.0, axis=-1)
        topp_masked = topp_mask(logits, top_p, replace_val=-1e12)
        logits = jnp.where(should_apply_topp, topp_masked, logits)

    return logits


def _apply_sampling_transforms_microbatched(
    logits: jax.Array,
    tpu_sampling_metadata: TPUSupportedSamplingMetadata,
) -> jax.Array:
    """Apply sampling transforms in sequential, scratchpad-sized chunks.

    The top-k and top-p implementations repeatedly reduce over the complete
    vocabulary. Processing large request batches at once can push their working
    set out of fast TPU memory. Keep the existing path for small or non-divisible
    batches, and split larger divisible batches into fixed-size chunks.
    """
    if not tpu_sampling_metadata.do_sampling:
        return logits

    batch_size = logits.shape[0]
    microbatch_size = envs.SAMPLING_MICROBATCH_SIZE
    if (microbatch_size <= 0 or batch_size <= microbatch_size
            or batch_size % microbatch_size != 0):
        return _apply_sampling_transforms(logits, tpu_sampling_metadata)

    num_microbatches = batch_size // microbatch_size
    microbatch_logits = logits.reshape(
        (num_microbatches, microbatch_size, logits.shape[-1]))
    microbatch_temperature = tpu_sampling_metadata.temperature.reshape(
        (num_microbatches, microbatch_size))
    microbatch_top_k = tpu_sampling_metadata.top_k.reshape(
        (num_microbatches, microbatch_size))
    microbatch_top_p = tpu_sampling_metadata.top_p.reshape(
        (num_microbatches, microbatch_size))

    def transform_microbatch(inputs):
        chunk_logits, temperature, top_k, top_p = inputs
        chunk_metadata = replace(
            tpu_sampling_metadata,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        return _apply_sampling_transforms(chunk_logits, chunk_metadata)

    processed_logits = jax.lax.map(
        transform_microbatch,
        (microbatch_logits, microbatch_temperature, microbatch_top_k,
         microbatch_top_p),
    )
    return processed_logits.reshape(logits.shape)


def _compute_logsumexp(
    local_logits: jax.Array,
    safe_temperature: jax.Array,
    vocab_axes: tuple[str, ...],
) -> tuple[jax.Array, jax.Array]:
    """Computes full-vocabulary (global_max, global_sum_exp) of scaled logits."""
    scaled_logits = local_logits.astype(jnp.float32) / safe_temperature[:,
                                                                        None]
    local_max = jnp.max(scaled_logits, axis=-1)
    global_max = lax.pmax(local_max, vocab_axes) if vocab_axes else local_max
    local_sum_exp = jnp.sum(jnp.exp(scaled_logits - global_max[:, None]),
                            axis=-1)
    global_sum_exp = (lax.psum(local_sum_exp, vocab_axes)
                      if vocab_axes else local_sum_exp)
    return global_max, global_sum_exp


def _apply_candidate_topp(
    candidate_values: jax.Array,
    top_p: jax.Array,
    needs_top_p: bool,
) -> jax.Array:
    """Applies top-p masking over post-top-k candidates when needed."""
    if not needs_top_p:
        return candidate_values
    if envs.ENABLE_TOPK_PREFILTER is not False:
        return _topp_mask_sorted(candidate_values, top_p, -1e12)
    return topp_mask(candidate_values, top_p, replace_val=-1e12)


def _merge_topk_candidates(
    candidate_values: jax.Array,
    candidate_ids: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    needs_top_p: bool = True,
    single_shard_sorted: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Applies exact threshold top-k and top-p to gathered candidates.

    The production top-k retains every value tied with the requested rank. A
    larger per-shard candidate set lets this path retain those ties too. The
    result is incomplete only when a shard's last retained value reaches the
    global threshold, because that shard may have omitted more qualifying
    values.
    """
    max_top_k = _distributed_sampling_max_top_k()
    if single_shard_sorted:
        if candidate_values.shape[-1] < max_top_k + 1:
            raise ValueError("Single-shard candidate dimension too small")
        global_topk = candidate_values[:, :max_top_k]
        # Single-shard candidates are already sorted descending, so the extra
        # element at the end bounds every omitted token in the vocabulary.
        shard_tails = candidate_values[:, -1:]
    else:
        candidates_per_shard = _distributed_sampling_candidates_per_shard()
        if candidate_values.shape[-1] % candidates_per_shard != 0:
            raise ValueError(
                "Candidate dimension must contain complete shards")
        global_topk, _ = lax.top_k(candidate_values, max_top_k)
        shard_candidates = candidate_values.reshape(candidate_values.shape[0],
                                                    -1, candidates_per_shard)
        # Each shard's candidates are sorted in descending order, so the last one
        # is the smallest.
        shard_tails = shard_candidates[:, :, -1]

    threshold = jnp.take_along_axis(global_topk, top_k[:, None] - 1,
                                    axis=-1)[:, 0]
    incomplete = jnp.any(shard_tails >= threshold[:, None], axis=-1)
    topk_values = jnp.where(candidate_values >= threshold[:, None],
                            candidate_values, -1e12)
    filtered_values = _apply_candidate_topp(topk_values, top_p, needs_top_p)
    return filtered_values, candidate_ids, incomplete


def _filter_topp_only_candidates(
    candidate_values: jax.Array,
    top_p: jax.Array,
    global_max: jax.Array,
    global_sum_exp: jax.Array,
    candidates_per_shard: int,
    single_shard_sorted: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Applies exact full-vocab-normalized top-p masking to candidates.

    A row is incomplete when candidate mass falls short of `top_p` or when any
    vocab shard's tail candidate reaches the cutoff threshold, indicating an
    omitted vocabulary token could belong to or exceed the nucleus.
    """
    if single_shard_sorted:
        sorted_values = candidate_values
        shard_tails = candidate_values[:, -1:]
    else:
        shard_candidates = candidate_values.reshape(candidate_values.shape[0],
                                                    -1, candidates_per_shard)
        shard_tails = shard_candidates[:, :, -1]
        sorted_values = -lax.sort(-candidate_values,
                                  dimension=candidate_values.ndim - 1)

    cand_probs = (jnp.exp(sorted_values - global_max[:, None]) /
                  global_sum_exp[:, None])
    cumulative = jnp.cumsum(cand_probs, axis=-1)
    cutoff = jnp.sum(cumulative < top_p[:, None], axis=-1, keepdims=True)
    cutoff = jnp.minimum(cutoff, sorted_values.shape[-1] - 1)
    threshold = jnp.take_along_axis(sorted_values, cutoff, axis=-1)

    incomplete = (cumulative[:, -1] < top_p) | jnp.any(
        shard_tails >= threshold, axis=-1)
    filtered_values = jnp.where(candidate_values >= threshold,
                                candidate_values, -1e12)
    return filtered_values, incomplete


def _distributed_topk_sample(
    rng: jax.Array,
    mesh: Mesh,
    logits: jax.Array,
    temperature: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    needs_top_k: bool = True,
    needs_top_p: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Samples from the exact requested global filters using sharded candidates.

    Every TP shard contributes a static number of local candidates. The
    requested global top-k (or full-vocab normalized top-p) threshold retains all
    boundary ties. On single-vocab-shard meshes, each shard already holds the
    full vocabulary so only `max_top_k + 1` sorted candidates are needed without
    `all_gather` or a second `top_k`. Callers fall back if a shard may have
    omitted additional qualifying values.

    Returns sampled global token IDs and a replicated scalar indicating that
    the gathered candidates may be incomplete.
    """
    vocab_axes = tuple(
        axis for axis in _mesh_axes(mesh, ShardingAxisName.MLP_TENSOR)
        if mesh.shape[axis] > 1)
    batch_axes = tuple(axis
                       for axis in _mesh_axes(mesh, ShardingAxisName.ATTN_DATA)
                       if mesh.shape[axis] > 1 and axis not in vocab_axes)
    batch_shards = math.prod(mesh.shape[axis] for axis in batch_axes)
    if logits.shape[0] % batch_shards != 0:
        batch_axes = ()

    single_shard = not vocab_axes
    max_top_k = _distributed_sampling_max_top_k()
    candidates_per_shard = (max_top_k + 1 if single_shard else
                            _distributed_sampling_candidates_per_shard())

    if needs_top_k and needs_top_p:
        has_topp_only = jnp.any((top_k <= 0) & (top_p < 1.0)
                                & (temperature >= _SAMPLING_EPS))
    else:
        has_topp_only = jnp.array(False)

    def local_sample(local_logits, local_temperature, need_lse):
        local_vocab_size = local_logits.shape[-1]
        if local_vocab_size < candidates_per_shard:
            raise ValueError(
                "Distributed top-k sampling requires at least "
                f"{candidates_per_shard} logits per vocabulary shard")

        # Greedy rows do not consume the categorical result. A safe positive
        # temperature avoids reversing their candidate ordering.
        safe_temperature = jnp.where(
            local_temperature < _SAMPLING_EPS,
            jnp.ones_like(local_temperature),
            local_temperature,
        )
        # Constrain local_logits so the vocabulary reduction dimension is major
        # and the batch dimension is minor across TPU vector lanes for top_k.
        local_logits = with_layout_constraint(local_logits,
                                              Layout(major_to_minor=(1, 0)))
        # Division by a positive float32 is monotone non-decreasing, so scaling
        # only the selected per-shard candidates preserves the top-k value
        # multiset (ties introduced by rounding are handled on scaled values in
        # `_merge_topk_candidates` / `_filter_topp_only_candidates`).
        raw_values, local_ids = _shard_topk_candidates(local_logits,
                                                       candidates_per_shard)
        local_values = raw_values / safe_temperature[:, None]

        if vocab_axes:
            shard_index = lax.axis_index(vocab_axes)
            local_ids = (local_ids + shard_index * local_vocab_size).astype(
                jnp.int32)
            candidate_values = lax.all_gather(
                local_values,
                vocab_axes,
                axis=-1,
                tiled=True,
            )
            candidate_ids = lax.all_gather(
                local_ids,
                vocab_axes,
                axis=-1,
                tiled=True,
            )
        else:
            candidate_values = local_values
            candidate_ids = local_ids.astype(jnp.int32)

        if not needs_top_p:
            zero = jnp.zeros_like(safe_temperature)
            return candidate_values, candidate_ids, zero, zero

        def compute_lse(_):
            return _compute_logsumexp(local_logits, safe_temperature,
                                      vocab_axes)

        if not needs_top_k:
            global_max, global_sum_exp = compute_lse(None)
        else:

            def zero_lse(_):
                zero = jnp.zeros_like(safe_temperature)
                return zero, jnp.ones_like(safe_temperature)

            global_max, global_sum_exp = lax.cond(need_lse, compute_lse,
                                                  zero_lse, None)

        return candidate_values, candidate_ids, global_max, global_sum_exp

    candidate_values, candidate_ids, global_max, global_sum_exp = jax.shard_map(
        local_sample,
        mesh=mesh,
        in_specs=(P(batch_axes, vocab_axes), P(batch_axes), P()),
        out_specs=(P(batch_axes, None), P(batch_axes,
                                          None), P(batch_axes), P(batch_axes)),
        check_vma=False,
    )(logits, temperature, has_topp_only)

    safe_top_k = jnp.clip(top_k, 1, max_top_k)
    if needs_top_k:
        filtered_values, candidate_ids, incomplete = _merge_topk_candidates(
            candidate_values,
            candidate_ids,
            safe_top_k,
            top_p,
            needs_top_p=needs_top_p,
            single_shard_sorted=single_shard,
        )
        if needs_top_p:

            def apply_mixed_topp_only(_):
                topp_filtered, topp_incomplete = _filter_topp_only_candidates(
                    candidate_values,
                    top_p,
                    global_max,
                    global_sum_exp,
                    candidates_per_shard,
                    single_shard_sorted=single_shard,
                )
                is_topp_only = (top_k <= 0) & (top_p < 1.0)
                return (
                    jnp.where(is_topp_only[:, None], topp_filtered,
                              filtered_values),
                    jnp.where(is_topp_only, topp_incomplete, incomplete),
                )

            filtered_values, incomplete = lax.cond(
                has_topp_only,
                apply_mixed_topp_only,
                lambda _: (filtered_values, incomplete),
                None,
            )
    elif needs_top_p:
        filtered_values, incomplete = _filter_topp_only_candidates(
            candidate_values,
            top_p,
            global_max,
            global_sum_exp,
            candidates_per_shard,
            single_shard_sorted=single_shard,
        )
    else:
        filtered_values = candidate_values
        incomplete = jnp.ones(candidate_values.shape[0], dtype=jnp.bool_)

    incomplete = jnp.logical_and(incomplete, temperature >= _SAMPLING_EPS)
    sampled_positions = jax.random.categorical(rng, filtered_values)
    sampled_ids = jnp.take_along_axis(candidate_ids,
                                      sampled_positions[:, None],
                                      axis=-1)[:, 0]
    return sampled_ids, jnp.any(incomplete)


@jax.jit(
    static_argnames=["mesh", "allow_distributed_sampling"],
    compiler_options=get_sampling_compiler_options(),
)
def sample(
    rng: jax.Array,
    mesh: Mesh,
    logits: jax.Array,
    tpu_sampling_metadata: TPUSupportedSamplingMetadata,
    allow_distributed_sampling: bool = True,
) -> jax.Array:
    # (B, vocab_size)
    if tpu_sampling_metadata._cache_collision_dummy is not None:
        # Force a dependency on the dummy tensor's shape to ensure unique HLO.
        logits = logits + 0 * jnp.sum(
            tpu_sampling_metadata._cache_collision_dummy)

    use_distributed_candidates = (allow_distributed_sampling
                                  and (tpu_sampling_metadata.needs_top_k
                                       or tpu_sampling_metadata.needs_top_p)
                                  and _distributed_sampling_fits(
                                      mesh, logits.shape[-1]))
    batch_data_axes = _mesh_axes(mesh, ShardingAxisName.ATTN_DATA)
    if not use_distributed_candidates and tpu_sampling_metadata.do_sampling:
        # Unshard the logits explicitly to avoid latency increase.
        logits = jax.lax.with_sharding_constraint(
            logits, NamedSharding(mesh, P(batch_data_axes, None)))

    greedy_tokens = jnp.argmax(logits, axis=-1)
    logits = logits.astype(jnp.float32)
    if not tpu_sampling_metadata.do_sampling:
        ret_tokens = greedy_tokens
        ret_logits = logits
    else:
        is_greedy = tpu_sampling_metadata.temperature < _SAMPLING_EPS

        def sample_full_vocab(_):
            full_logits = jax.lax.with_sharding_constraint(
                logits, NamedSharding(mesh, P(batch_data_axes, None)))
            processed_logits = _apply_sampling_transforms_microbatched(
                full_logits, tpu_sampling_metadata)
            sampled_tokens = jax.random.categorical(rng, processed_logits)
            tokens = jnp.where(is_greedy, greedy_tokens, sampled_tokens)
            output_logits = jnp.where(is_greedy[:, None], full_logits,
                                      processed_logits)
            return tokens, output_logits

        if use_distributed_candidates:
            # Candidate shapes use a trace-time maximum; each request's top-k
            # remains dynamic. Greedy and padded rows do not consume a sample.
            supported = _can_sample_distributed(tpu_sampling_metadata)

            def sample_candidates(_):
                sampled_tokens, incomplete_candidates = (
                    _distributed_topk_sample(
                        rng,
                        mesh,
                        logits,
                        tpu_sampling_metadata.temperature,
                        tpu_sampling_metadata.top_k,
                        tpu_sampling_metadata.top_p,
                        needs_top_k=tpu_sampling_metadata.needs_top_k,
                        needs_top_p=tpu_sampling_metadata.needs_top_p,
                    ))

                def use_candidate_result(_):
                    tokens = jnp.where(is_greedy, greedy_tokens,
                                       sampled_tokens)
                    # Processed-logit modes disable this path. Returning the
                    # raw input supports raw logprobs without materializing
                    # full-vocabulary filtered logits.
                    return tokens, logits

                return lax.cond(incomplete_candidates,
                                sample_full_vocab,
                                use_candidate_result,
                                operand=None)

            ret_tokens, ret_logits = lax.cond(
                supported,
                sample_candidates,
                sample_full_vocab,
                operand=None,
            )
        else:
            ret_tokens, ret_logits = sample_full_vocab(None)
    # Replicate the result so that in multi-controller jax setup
    # (i.e. Ray based multi-host setup), we won't hit error like
    # RuntimeError: Fetching value for `jax.Array` that spans non-addressable
    # (non process local) devices is not possible.
    next_tokens = jax.lax.with_sharding_constraint(ret_tokens,
                                                   NamedSharding(mesh, P()))
    return next_tokens, ret_logits


def compute_logprobs(logits: jax.Array) -> jax.Array:
    return jax.nn.log_softmax(logits, axis=-1)


# Replicate outputs via out_shardings=P() so multi-host device_get() succeeds
# under DP attention (ATTN_DATA). Callers must run under jax.set_mesh().
@jax.jit(static_argnames=("max_logprobs", ), out_shardings=P())
def compute_and_gather_logprobs(
    logits: jax.Array,
    next_tokens: jax.Array,
    max_logprobs: int,
) -> LogprobsTensors:
    """Compute logprobs from logits and gather the requested top-k."""
    logprobs = compute_logprobs(logits)
    return gather_logprobs(logprobs, next_tokens, max_logprobs)


@jax.jit(static_argnames=("max_logprobs", ), out_shardings=P())
def compute_and_gather_prompt_logprobs(
    logits: jax.Array,
    prompt_target_ids: jax.Array,
    max_logprobs: int,
) -> LogprobsTensors:
    """Same math as compute_and_gather_logprobs, for prompt positions.

    Kept separate because the second argument means something different here:
    the next prompt token at each packed position, not the sampled token per
    request. Build it with `_build_prompt_target_ids` -- get it wrong and you
    get a plausible logprob back rather than an error.
    """
    return compute_and_gather_logprobs(logits, prompt_target_ids, max_logprobs)


def _build_prompt_target_ids(
    total_padded_tokens: int,
    req_snaps: List[PromptLogprobsReqSnap],
    mesh: Optional[Mesh] = None,
) -> jax.Array:
    """Build the next-token target for every row of the packed logits buffer.

    The host has the whole prompt, so it can look one token past the end of a
    chunk; the packed device buffer cannot. Rows no request claims stay 0 and
    are never read back.
    """
    targets = np.zeros((total_padded_tokens, ), dtype=np.int32)
    for snap in req_snaps:
        if snap.num_logits <= 0:
            continue
        s = snap.start_idx + 1
        o = snap.req_offset
        targets[o:o + snap.num_logits] = np.asarray(
            snap.req_state.prompt_token_ids[s:s + snap.num_logits],
            dtype=np.int32)
    if mesh is not None:
        return jax.device_put(targets, NamedSharding(mesh, P()))
    return jax.device_put(targets)


def compute_prompt_logprobs(
    full_logits: Optional[jax.Array],
    num_prompt_logprobs: Dict[str, int],
    requests: Dict[str, "CachedRequestState"],
    scheduler_output: "VllmSchedulerOutput",
    req_ids_dp: Optional[Dict[int, List[str]]],
    dp_size: int,
    max_logprobs: int,
) -> Optional[PromptLogprobsAsyncData]:
    """Dispatches prompt logprob computation on TPU and snapshots per-request state.
    Returns PromptLogprobsAsyncData containing the async-copied tensors and
    the snapshotted state needed to safely slice them in get_output().
    """
    if not num_prompt_logprobs or full_logits is None:
        return None

    # Snapshot all mutable per-request state before update_states(N+1) runs.
    padded_tokens_per_dp = full_logits.shape[0] // dp_size
    req_snaps: List[PromptLogprobsReqSnap] = []
    if req_ids_dp:
        for dp_rank, req_id_list in req_ids_dp.items():
            dp_token_offset = dp_rank * padded_tokens_per_dp
            local_token_offset = 0
            for req_id in req_id_list:
                num_scheduled = scheduler_output.num_scheduled_tokens[req_id]
                if req_id in num_prompt_logprobs:
                    num_k = num_prompt_logprobs[req_id]
                    req_state = requests[req_id]
                    start_idx = req_state.num_computed_tokens
                    num_remaining = req_state.num_prompt_tokens - (start_idx +
                                                                   1)
                    if num_scheduled <= num_remaining:
                        num_logits = num_scheduled
                        is_last_chunk = False
                    else:
                        num_logits = num_remaining
                        is_last_chunk = True
                    req_snaps.append(
                        PromptLogprobsReqSnap(
                            req_id=req_id,
                            req_state=req_state,
                            req_offset=dp_token_offset + local_token_offset,
                            start_idx=start_idx,
                            num_logits=num_logits,
                            is_last_chunk=is_last_chunk,
                            num_k=num_k,
                        ))
                local_token_offset += num_scheduled

    # Gather compact [total_padded_tokens, max_logprobs+1] tensors on TPU and
    # start async transfer to host (overlaps with next step's execute_model).
    # We use the statically precompiled max_logprobs instead of the dynamic user max_k
    # to avoid triggering JAX recompilation. The correct num_k is preserved in req_snaps.
    # Must follow the loop: the targets come from req_snaps.
    sharding = getattr(full_logits, "sharding", None)
    mesh = getattr(sharding, "mesh", None)
    prompt_target_ids = _build_prompt_target_ids(full_logits.shape[0],
                                                 req_snaps,
                                                 mesh=mesh)
    prompt_lp_tensors = compute_and_gather_prompt_logprobs(
        full_logits, prompt_target_ids, max_logprobs)
    prompt_lp_tensors = _jax_logprobs_copy_to_host_async(prompt_lp_tensors)

    return PromptLogprobsAsyncData(tensors=prompt_lp_tensors,
                                   req_snaps=req_snaps)


def gather_logprobs(
    logprobs: jax.Array,
    token_ids: jax.Array,
    num_logprobs: int,
) -> LogprobsTensors:
    """
    Gather logprobs for topk and sampled/prompt token.

    Args:
        logprobs: (num tokens) x (vocab) tensor
        token_ids: prompt tokens (if prompt logprobs)
                    or sampled tokens (if sampled
                    logprobs); 1D token ID tensor
                    with (num tokens) elements
        num_logprobs: minimum number of logprobs to
                    retain per token


    Returns:
        Top-k int indices tensor, (num tokens) x (num_logprobs + 1)
        Top-k float logprobs tensor, (num tokens) x (num_logprobs + 1)
        Sampled token rank tensor, (num tokens)
    """
    # Find the topK values.
    topk_logprobs, topk_indices = jax.lax.top_k(logprobs, k=num_logprobs)

    # Get with the logprob of the prompt or sampled token.
    token_ids = jnp.expand_dims(token_ids, axis=-1)
    token_logprobs = jnp.take_along_axis(logprobs, token_ids, axis=-1)

    # Compute the ranks of the actual token.
    token_ranks = jnp.sum(logprobs >= token_logprobs, axis=-1)

    # Concatenate together with the topk.
    indices = jnp.concatenate((token_ids, topk_indices), axis=1)
    logprobs = jnp.concatenate((token_logprobs, topk_logprobs), axis=1)

    # Use int32 to reduce the tensor size.
    indices = jnp.int32(indices)

    return LogprobsTensors(indices, logprobs, token_ranks)
