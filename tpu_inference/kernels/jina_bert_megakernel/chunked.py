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
"""Contiguous Next-Fit chunked execution for the JinaBert megakernel.

A single megakernel call holds the residual stream in VMEM and therefore caps
tokens per call at `MAX_TOKENS_PER_CALL` (2048). Because encoder requests in a
step never attend to each other, any multi-request step with T > 2048 tokens
(where every individual request is at most `chunk_size` <= 2048 tokens) can be
partitioned greedily on request boundaries into contiguous slices of at most
`chunk_size` tokens and executed in one device loop without scatter/gather.
"""

import functools
from typing import Any, Sequence

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from tpu_inference.kernels.jina_bert_megakernel import kernel as mk


def clip_seq_lens(seq_lens: jax.Array,
                  num_tokens: int) -> tuple[jax.Array, jax.Array]:
    """Clips per-request lengths to `[0, num_tokens]` -> `(eff, starts)`.

    Matches `build_tile_metadata`'s handling of negative entries, interleaved
    zeros, and `sum(seq_lens) > num_tokens`, while clamping each entry before
    `cumsum` so large sentinels cannot overflow signed `int32`.
    """
    src = seq_lens.astype(
        jnp.int32) if seq_lens.dtype.itemsize < 4 else seq_lens
    lens = jnp.clip(src, 0, num_tokens).astype(jnp.int32)
    if lens.shape[0] == 0:
        return lens, lens
    cu_end = jnp.minimum(jnp.cumsum(lens, dtype=jnp.int32), num_tokens)
    cu_start = jnp.concatenate([jnp.zeros((1, ), jnp.int32), cu_end[:-1]])
    return cu_end - cu_start, cu_start


def max_next_fit_chunks(num_tokens: int, chunk_size: int,
                        max_seqs: int) -> int:
    """Tight upper bound on Next-Fit chunks when every request <= chunk_size.

    Every consecutive pair of Next-Fit chunks holds >= chunk_size + 1 tokens,
    so `m` chunks need `num_tokens >= (m // 2) * (chunk_size + 1) + (m % 2)`.
    """
    if num_tokens <= 0 or max_seqs <= 0:
        return 0
    if num_tokens <= chunk_size:
        return 1
    bound = max(1, 2 * (num_tokens // (chunk_size + 1)),
                2 * ((num_tokens - 1) // (chunk_size + 1)) + 1)
    return min(max_seqs, bound)


def _check_max_request_len(seq_lens: jax.Array, num_tokens: int,
                           max_request_tokens: int) -> None:
    """Eagerly checks that no clipped request exceeds `max_request_tokens`.

    No-op when tracing (either `seq_lens` is a tracer or captured as a closure
    inside `jit` / `lax.cond`), where `JinaBertEncoder` enforces the bound via
    `max_model_len` or `lax.cond`.
    """
    if isinstance(seq_lens, jax.core.Tracer) or seq_lens.shape[0] == 0:
        return
    eff_lens, _ = clip_seq_lens(seq_lens, num_tokens)
    max_req = jnp.max(eff_lens)
    if isinstance(max_req, jax.core.Tracer):
        return
    max_req_len = int(max_req)
    if max_req_len > max_request_tokens:
        raise ValueError(
            f"Each request must be at most {max_request_tokens} tokens for "
            f"the chunked JinaBert megakernel, got a request of {max_req_len} "
            f"tokens. Serve with --max-model-len <= {max_request_tokens} or "
            "use the per-layer XLA path.")


def plan_next_fit_chunks(
    eff_lens: jax.Array,
    cu_start: jax.Array,
    chunk_size: int,
    max_chunks: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Packs contiguous requests into chunks of at most `chunk_size` tokens.

    Assumes every `eff_lens[r] <= chunk_size`. Zero-length slots are skipped
    without splitting or opening empty chunks. Uses a 2-scalar `lax.scan`
    carry so no array is copied inside the loop.

    Returns:
      n_chunks: int32 scalar in `[0, max_chunks]`.
      chunk_starts: int32 `[max_chunks]`, start token index in `x` per chunk.
      req_chunk: int32 `[R]`, chunk index in `[0, n_chunks)` for each non-zero
        request, or `-1` for zero-length slots.
    """

    def _pack_step(carry, n):
        cur_chunk, cur_fill = carry
        non_empty = n > 0
        is_first = non_empty & (cur_fill == 0)
        new_chunk = non_empty & (cur_fill > 0) & (cur_fill + n > chunk_size)
        assigned_chunk = jnp.where(new_chunk, cur_chunk + 1, cur_chunk)
        assigned_offset = jnp.where(new_chunk, jnp.int32(0), cur_fill)
        next_fill = jnp.where(non_empty, assigned_offset + n, cur_fill)
        out_chunk = jnp.where(non_empty, assigned_chunk, jnp.int32(-1))
        return (assigned_chunk, next_fill), (out_chunk, is_first | new_chunk)

    (final_chunk, final_fill), (req_chunk, is_chunk_start) = lax.scan(
        _pack_step, (jnp.int32(0), jnp.int32(0)), eff_lens)
    n_chunks = jnp.where(final_fill > 0, final_chunk + 1, jnp.int32(0))
    dest = jnp.where(is_chunk_start, req_chunk, jnp.int32(max_chunks))
    chunk_starts = jnp.zeros((max_chunks, ),
                             dtype=jnp.int32).at[dest].set(cu_start,
                                                           mode="drop")
    return n_chunks, chunk_starts, req_chunk


def _chunked_body(x_in: jax.Array, seq_lens_in: jax.Array,
                  weights_in: mk.JinaBertPackedWeights, *,
                  alibi_slopes: tuple[float, ...], eps: float, precision: str,
                  tile: int | None, interpret: Any, version: str | None,
                  chunk_size: int) -> jax.Array:
    num_tokens, d = x_in.shape
    max_chunks = max_next_fit_chunks(num_tokens, chunk_size,
                                     seq_lens_in.shape[0])
    if max_chunks == 0:
        return jnp.zeros_like(x_in)

    chunk_impl = mk._single_call_impl(num_tokens=chunk_size,
                                      hidden_size=d,
                                      intermediate_size=weights_in.wd.shape[1],
                                      num_layers=weights_in.wqkv.shape[0],
                                      alibi_slopes=alibi_slopes,
                                      eps=eps,
                                      precision=precision,
                                      tile=tile,
                                      interpret=interpret,
                                      version=version)

    eff_lens, cu_start = clip_seq_lens(seq_lens_in, num_tokens)
    n_chunks, chunk_starts, req_chunk = plan_next_fit_chunks(
        eff_lens, cu_start, chunk_size, max_chunks)
    # Pad by chunk_size trailing rows so dynamic_slice / dynamic_update_slice
    # never clamp for chunks starting past num_tokens - chunk_size. Keep
    # x_pad separate from out_pad because chunk c's trailing padding write
    # overlaps chunk c + 1's unread inputs.
    x_pad = jnp.pad(x_in, ((0, chunk_size), (0, 0)))
    out_pad = jnp.zeros_like(x_pad)

    def chunk_body(c, out_acc):
        st = chunk_starts[c]
        c_lens = jnp.where(req_chunk == c, eff_lens, 0)
        x_c = lax.dynamic_slice(x_pad, (st, 0), (chunk_size, d))
        y_c = chunk_impl(x_c, c_lens, weights_in)
        return lax.dynamic_update_slice(out_acc, y_c, (st, 0))

    out_pad = lax.fori_loop(0, n_chunks, chunk_body, out_pad)
    return out_pad[:num_tokens]


@functools.partial(jax.jit,
                   static_argnames=("alibi_slopes", "eps", "precision", "tile",
                                    "interpret", "version", "chunk_size"))
def _chunked_encoder_megakernel(x_in: jax.Array, seq_lens_in: jax.Array,
                                weights_in: mk.JinaBertPackedWeights, *,
                                alibi_slopes: tuple[float, ...], eps: float,
                                precision: str, tile: int | None,
                                interpret: Any, version: str | None,
                                chunk_size: int) -> jax.Array:
    return _chunked_body(x_in,
                         seq_lens_in,
                         weights_in,
                         alibi_slopes=alibi_slopes,
                         eps=eps,
                         precision=precision,
                         tile=tile,
                         interpret=interpret,
                         version=version,
                         chunk_size=chunk_size)


def jina_bert_encoder_megakernel_chunked(
        x: jax.Array,
        seq_lens: jax.Array,
        weights: mk.JinaBertPackedWeights,
        *,
        alibi_slopes: Sequence[float],
        eps: float = 1e-12,
        precision: str = "default",
        mesh: Mesh | None = None,
        tile: int | None = None,
        interpret: Any = False,
        version: str | None = None,
        chunk_size: int = mk.MAX_TOKENS_PER_CALL) -> jax.Array:
    """Runs steps > `chunk_size` via contiguous Next-Fit megakernel chunks.

    Because encoder requests do not attend across request boundaries, any step
    whose individual requests are each at most `chunk_size` tokens can be
    partitioned on request boundaries and executed in one device loop while
    keeping VMEM constant at the `chunk_size`-token budget.

    Callers must ensure every effective request length in `seq_lens` (clipped
    to `x.shape[0]`) is at most `chunk_size`.
    """
    if chunk_size < 1 or chunk_size > mk.MAX_TOKENS_PER_CALL:
        raise ValueError(
            f"chunk_size must be in [1, {mk.MAX_TOKENS_PER_CALL}], "
            f"got {chunk_size}.")
    alibi_slopes = tuple(float(s) for s in alibi_slopes)
    mk._check_inputs(x,
                     seq_lens,
                     weights,
                     alibi_slopes,
                     precision,
                     tile,
                     version,
                     max_tokens=None)
    _check_max_request_len(seq_lens, x.shape[0], chunk_size)
    if mesh is not None and mesh.size != 1:
        raise NotImplementedError(
            "The JinaBert encoder megakernel runs on a single TPU chip "
            f"(TP=1); got a mesh with {mesh.size} devices. Set "
            "USE_JINA_BERT_MEGAKERNEL=0 to use the XLA path.")
    if x.shape[0] <= chunk_size:
        return mk.jina_bert_encoder_megakernel(
            x,
            seq_lens,
            weights,
            alibi_slopes=alibi_slopes,
            eps=eps,
            precision=precision,
            mesh=mesh,
            tile=tile,
            interpret=interpret,
            version=version,
        )
    if interpret is True:
        interpret = pltpu.InterpretParams()
    if mesh is None:
        return _chunked_encoder_megakernel(x,
                                           seq_lens,
                                           weights,
                                           alibi_slopes=alibi_slopes,
                                           eps=float(eps),
                                           precision=precision,
                                           tile=tile,
                                           interpret=interpret,
                                           version=version,
                                           chunk_size=chunk_size)
    impl = functools.partial(_chunked_body,
                             alibi_slopes=alibi_slopes,
                             eps=float(eps),
                             precision=precision,
                             tile=tile,
                             interpret=interpret,
                             version=version,
                             chunk_size=chunk_size)
    return jax.shard_map(impl,
                         mesh=mesh,
                         in_specs=(P(), P(), P()),
                         out_specs=P(),
                         check_vma=False)(x, seq_lens, weights)
