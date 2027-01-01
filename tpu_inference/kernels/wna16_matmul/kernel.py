# SPDX-License-Identifier: Apache-2.0
"""Fused W4A16 matmul for symmetric int4 weights with wide groups.

``y = x @ (c * s)`` for int4 codes ``c`` in [-8, 7] with one scale per group of
``group_size`` input rows and output column (``group_size >= 128``), or per
output channel (``group_size == 0``). The full-precision weight is never built:

* Unpack without converts: the codes are stored eight per int32 word (see
  ``pack_weight``). For ``j`` in 0..3, ``((w >> 4j) & 0x000F000F) | 0x43004300``
  bitcast to bfloat16 gives two values ``128 + (c + 8)`` per 32-bit lane
  (bfloat16 ``0x4300`` is 128.0 and the biased code lands in the low mantissa
  bits): three integer ops per two weights and no int-to-float convert. The
  constant 136 is removed through the row sums of ``x``.
* Group scales after the MXU: each group's partial sum is scaled,
  ``y += s_g * (x_g @ (c_g + 136) - 136 * sum(x_g))``.
* Scale slabs per grid step: the scale is laid out ``(K / tk, tk / group, N)``
  and each grid step receives the ``(tk / group, tn)`` slab of its K tile, so a
  K tile can span many groups (often all of K) instead of one group per step.

This targets decode on TPUs whose MXU is 128 wide (v5e), where
``group_size >= 128`` otherwise runs as an XLA dequantize-then-matmul.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_MAGIC_OR = 0x43004300
# Biased code (c + 8) plus the 128.0 of the bfloat16 exponent bits.
_CODE_OFFSET = 136.0
# Largest packed weight tile (bytes) picked by get_tile_sizes; with double
# buffering this stays well inside the default scoped VMEM.
_MAX_WEIGHT_TILE_BYTES = 2 * 1024 * 1024
# Widest output tile; bounds the float32 accumulator to _MAX_ROW_TILE x 2048.
_MAX_COL_TILE = 2048
_MAX_ROW_TILE = 256
# Activation block budget (bytes, one buffer); deep K tiles get fewer rows.
_MAX_X_TILE_BYTES = 4 * 1024 * 1024
# Scoped VMEM for the kernel. Worst case at the tile caps: double-buffered
# weight (4 MiB), x (8 MiB) and output (2 MiB) blocks, the f32 accumulator
# (2 MiB) and the unpacked bfloat16 quarter tiles (8 MiB). This is above the
# 16 MiB default on v5e and within the VMEM of every TPU generation (v7x 64).
_VMEM_LIMIT_BYTES = 48 * 1024 * 1024


def get_tile_sizes(in_features: int, out_features: int,
                   group_size: int) -> tuple[int, int] | None:
    """(tk, tn) for a weight of shape (in_features, out_features), or None if
    the shape is not supported (the caller then keeps its default path).

    tk and tn are multiples of 256 (each bfloat16 half tile must be a multiple
    of 128 lanes), and for grouped weights tk / 2 holds whole groups. Picks the
    largest weight tile under ``_MAX_WEIGHT_TILE_BYTES`` with tn at most
    ``_MAX_COL_TILE``, preferring the deeper tk (fewer accumulation steps).
    """
    if group_size % 128:
        return None
    k_step = max(256, 2 * group_size)
    best = None
    for tn in range(256, min(out_features, _MAX_COL_TILE) + 1, 256):
        if out_features % tn:
            continue
        for tk in range(k_step, in_features + 1, k_step):
            if in_features % tk or tk * tn // 2 > _MAX_WEIGHT_TILE_BYTES:
                continue
            if best is None or (tk * tn, tk) > (best[0] * best[1], best[0]):
                best = (tk, tn)
    return best


def pack_weight(codes: np.ndarray, tk: int, tn: int) -> np.ndarray:
    """Pack int4 codes ``[in, out]`` (values in [-8, 7]) as int32
    ``[in / 4, out / 2]``.

    Per (tk, tn) tile, word ``[p, j]`` of the ``(tk / 4, tn / 2)`` word tile
    holds, for ``i = 2h + g``, the biased code of row ``h * tk / 2 + 2p`` and
    column ``g * tn / 2 + j`` in bits ``4i .. 4i + 3``, and that of row
    ``h * tk / 2 + 2p + 1`` in bits ``16 + 4i .. 16 + 4i + 3``. A bitcast of
    the word tile to bfloat16 then yields four ``(tk / 2, tn / 2)`` quarter
    tiles in natural row order. Runs on the host, once at load.
    """
    k, n = codes.shape
    assert k % tk == 0 and n % tn == 0 and tk % 4 == 0 and tn % 2 == 0
    biased = (np.asarray(codes).astype(np.int32) + 8).astype(np.uint32)
    # (k tile, h, p, row parity, n tile, g, j)
    t = biased.reshape(k // tk, 2, tk // 4, 2, n // tn, 2, tn // 2)
    word = np.zeros((k // tk, tk // 4, n // tn, tn // 2), np.uint32)
    for h in range(2):
        for g in range(2):
            i = 2 * h + g
            word |= t[:, h, :, 0, :, g, :] << np.uint32(4 * i)
            word |= t[:, h, :, 1, :, g, :] << np.uint32(16 + 4 * i)
    return word.reshape(k // 4, n // 2).view(np.int32)


def pack_scale(scale: jax.Array, tk: int, group_size: int) -> jax.Array:
    """Scale ``[in / group_size, out]`` -> ``(in / tk, tk / group_size, out)``
    (one slab per K tile); a per-channel ``[1, out]`` scale is kept as is."""
    if not group_size:
        return scale
    return scale.reshape(-1, tk // group_size, scale.shape[-1])


def _quarter_tiles(w_ref, tk: int, tn: int):
    """[(row0, col0, bfloat16 tile of c + 136)] covering the (tk, tn) tile."""
    w = w_ref[...]
    tiles = []
    for h in range(2):
        for g in range(2):
            i = 2 * h + g
            t = ((w >> (4 * i)) & 0x000F000F) | _MAGIC_OR
            tiles.append(
                (h * tk // 2, g * tn // 2, pltpu.bitcast(t, jnp.bfloat16)))
    return tiles


def _kernel(x_ref, w_ref, s_ref, o_ref, acc_ref, *xs_ref, group_size: int,
            tk: int, tn: int):
    # xs_ref (the (tm, 128) row-sum scratch) exists only on the per-channel
    # path; the grouped path removes the offset per group instead.
    k = pl.program_id(2)

    @pl.when(k == 0)
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)
        if not group_size:
            xs_ref[0][...] = jnp.zeros_like(xs_ref[0])

    x = x_ref[...]
    if group_size:
        # Row sums of x per group, shared by the two column quarter tiles.
        xsums = [
            x[:, lo:lo + group_size].astype(jnp.float32).sum(-1, keepdims=True)
            for lo in range(0, tk, group_size)
        ]
    for r0, c0, q in _quarter_tiles(w_ref, tk, tn):
        rows, cols = q.shape
        cs = slice(c0, c0 + cols)
        if not group_size:
            acc_ref[:, cs] += jnp.dot(x[:, r0:r0 + rows],
                                      q,
                                      preferred_element_type=jnp.float32)
            continue
        acc = acc_ref[:, cs]
        for j in range(rows // group_size):
            lo = r0 + j * group_size
            part = jnp.dot(x[:, lo:lo + group_size],
                           q[j * group_size:(j + 1) * group_size],
                           preferred_element_type=jnp.float32)
            gi = lo // group_size
            sg = s_ref[gi:gi + 1, cs].astype(jnp.float32)
            acc = acc + (part - _CODE_OFFSET * xsums[gi]) * sg
        acc_ref[:, cs] = acc
    if not group_size:
        xs_ref[0][...] += jnp.broadcast_to(
            x.astype(jnp.float32).sum(-1, keepdims=True), xs_ref[0].shape)

    @pl.when(k == pl.num_programs(2) - 1)
    def _():
        if group_size:
            o_ref[...] = acc_ref[...].astype(o_ref.dtype)
        else:
            s = s_ref[...].astype(jnp.float32)
            y = (acc_ref[...] - _CODE_OFFSET * xs_ref[0][:, :1]) * s
            o_ref[...] = y.astype(o_ref.dtype)


@functools.partial(jax.jit,
                   static_argnames=("group_size", "tk", "tn", "interpret"))
def wna16_matmul(x: jax.Array,
                 w_packed: jax.Array,
                 w_scale: jax.Array,
                 *,
                 group_size: int,
                 tk: int,
                 tn: int,
                 interpret: bool = False) -> jax.Array:
    """``x @ dequant(w)`` for the outputs of ``pack_weight`` / ``pack_scale``.

    Args:
        x: Activation ``[m, in]``.
        w_packed: int32 ``[in / 4, out / 2]`` from ``pack_weight``.
        w_scale: ``(in / tk, tk / group_size, out)`` from ``pack_scale``, or
            ``[1, out]`` for ``group_size == 0`` (per output channel).
        group_size: Input rows per scale (a multiple of 128), 0 for per
            channel.
        tk, tn: Tile sizes used for ``pack_weight``.
        interpret: Run the Pallas kernel in interpret mode (CPU tests).

    Returns:
        ``[m, out]`` in the dtype of ``x``.
    """
    m, k = x.shape
    n = w_scale.shape[-1]
    assert k % tk == 0 and n % tn == 0, (k, tk, n, tn)
    assert w_packed.shape == (k // 4, n // 2), (w_packed.shape, k, n)
    if group_size:
        assert (tk // 2) % group_size == 0, (tk, group_size)
        assert w_scale.shape == (k // tk, tk // group_size, n), w_scale.shape
        s_spec = pl.BlockSpec((None, tk // group_size, tn), lambda i, j, kk:
                              (kk, 0, j))
    else:
        assert w_scale.shape == (1, n), w_scale.shape
        s_spec = pl.BlockSpec((1, tn), lambda i, j, kk: (0, j))
    if m == 0:
        return jnp.zeros((0, n), x.dtype)
    row_cap = max(8, _MAX_X_TILE_BYTES // (tk * x.dtype.itemsize) // 8 * 8)
    tm = min(_MAX_ROW_TILE, row_cap, -(-m // 8) * 8)
    mp = -(-m // tm) * tm
    xp = jnp.pad(x, ((0, mp - m), (0, 0))) if mp != m else x
    out = pl.pallas_call(
        functools.partial(_kernel, group_size=group_size, tk=tk, tn=tn),
        grid=(mp // tm, n // tn, k // tk),
        in_specs=[
            pl.BlockSpec((tm, tk), lambda i, j, kk: (i, kk)),
            pl.BlockSpec((tk // 4, tn // 2), lambda i, j, kk: (kk, j)),
            s_spec,
        ],
        out_specs=pl.BlockSpec((tm, tn), lambda i, j, kk: (i, j)),
        out_shape=jax.ShapeDtypeStruct((mp, n), x.dtype),
        scratch_shapes=[pltpu.VMEM((tm, tn), jnp.float32)] +
        ([] if group_size else [pltpu.VMEM((tm, 128), jnp.float32)]),
        compiler_params=None if interpret else pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES),
        interpret=interpret,
    )(xp, w_packed, w_scale)
    return out[:m] if mp != m else out
