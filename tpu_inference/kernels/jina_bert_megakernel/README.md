# JinaBert v2 encoder megakernel

All encoder layers of `jinaai/jina-embeddings-v2-small-en` (4 layers,
hidden 512, 8 heads of 64, GeGLU MLP with intermediate 2048, post-LN,
symmetric ALiBi) run as one Pallas TPU kernel: one launch per step for the
whole encoder. `JinaBertEncoder` in `tpu_inference/models/jax/jina_bert.py`
uses it by default; embeddings and mean pooling stay outside the kernel.

| Environment variable             | Default   | Meaning                                        |
| -------------------------------- | --------- | ---------------------------------------------- |
| `USE_JINA_BERT_MEGAKERNEL`       | `1`       | `0` selects the per-layer path                 |
| `JINA_BERT_MEGAKERNEL_PRECISION` | `default` | matmul precision, see below                    |
| `JINA_BERT_MEGAKERNEL_VERSION`   | `v2`      | `v1` selects the first kernel                  |
| `JINA_BERT_MEGAKERNEL_CHUNKING`  | `1`       | `0` disables chunked megakernel steps (`>2048`) |

The per-layer path (XLA matmuls and the encoder flash-attention kernel) is
kept unchanged. The model also falls back to it, with a warning, where the
megakernel does not apply: see [Known limits](#known-limits). The pooling
switches (`TPU_POOLING_FAST_PATH`, `JINA_BERT_DEVICE_POOLING`) are described
in `docs/models/jina_embeddings_v2.md`.

## Public API

- `pack_jina_bert_weights(layers, *, precision="default", head_dim=64)`:
  packs per-layer encoder weights into `JinaBertPackedWeights` (fused QKV
  with `1/sqrt(64)` folded into Q, stacked across layers).
- `jina_bert_encoder_megakernel(x, seq_lens, weights, *, alibi_slopes, eps=1e-12, precision="default", mesh=None, tile=None, interpret=False, version=None)`:
  runs all layers in one grid-less `pallas_call`.
- `jina_bert_encoder_megakernel_chunked(...)`: contiguous Next-Fit chunked
  wrapper for multi-request steps longer than `MAX_TOKENS_PER_CALL` (2048).
- `resolve_kernel_version`, `estimate_vmem_bytes`,
  `unsupported_geometry_reason`, `unsupported_vmem_reason`: kernel version
  selection and geometry/VMEM checks.

## Design

A megakernel in the sense of <https://inferact.ai/blog/tpu-megakernels>.
The design is inspired by that post and by
[Inferact/tpu-megakernels](https://github.com/Inferact/tpu-megakernels)
(Apache-2.0); no code is taken from either.

- **One grid-less `pallas_call`.** The residual stream `[T, 512]` is
  copied into VMEM once and stays there across all layers; apart from small
  per-step metadata, the only HBM traffic is the input, the output and the
  weights.
- **Weight streaming.** Each layer's weights are copied HBM -> VMEM with
  async DMAs into a 2-slot buffer; layer `l + 1` is prefetched while layer
  `l` computes.
- **Two passes per layer** over token tiles (128 rows if `T <= 128`, else
  256):
  1. QKV projection with a fused `[512, 1536]` weight. The softmax scale
     `1/sqrt(64) = 2^-3` is folded into the Q columns and bias (exact).
  2. Per query tile: flash-style online softmax over only the KV tiles that
     can hold tokens of the same requests (per-tile `[kv_lo, kv_hi)` bounds
     in SMEM). The ALiBi bias and the same-request mask are computed in the
     kernel from iotas and segment ids, so there is no `O(T^2)` bias tensor
     in HBM. Then output projection + residual + LayerNorm, the GeGLU MLP in
     512-column chunks + residual + LayerNorm, written back in place.
- **Packed steps.** Segment ids come from `seq_lens` exactly as in the
  per-layer path (requests back to back from token 0, zero entries are
  unused slots, tokens past `sum(seq_lens)` are padding). Tiles after the
  last real token are skipped; rows at padding positions are unspecified.
- **Heads in 128-lane pairs.** Q is stored per head, zeroed outside that
  head's 64 lanes, so `Q K^T` contracts over an aligned 128-lane slice (the
  zero lanes cost nothing extra on the MXU) without unaligned lane slicing.

### Version 2 (`kernel_v2.py`, default)

Same contract, packed weights, MXU operands and float32 numerics as v1;
the attention inner loop (≈70% of the kernel at 2048 tokens) does less
per (query tile, KV tile) step and input-independent work leaves it:

- **ALiBi bias tables once per step.** v1 recomputes the token distance,
  the mask and `slope_h * -|i - j|` in every (layer, query tile, KV tile)
  step. v2 builds per-head-pair bias tables for every active tile offset
  once per call, while the input and layer-0 weight DMAs are in flight; a
  KV step adds one table.
- **No mask work inside one request.** Tile pairs that lie in a single
  request (all pairs of a 1x1024 or 1x2048 step) skip the segment mask;
  other pairs build a `0 / -2e30` mask once and share it across heads.
- **Head pairs stacked along rows.** The two heads of a 128-lane pair form
  one `[2 * tile, 128]` query operand, so each K^T and V MXU weight load
  serves both heads (half of v1's weight loads).
- **Softmax in base 2** (scores scaled by `log2(e)` in float32 after the
  MXU, bias tables pre-scaled), and a GELU with the A&S constants folded.

Static bundle counts from the compiled v6e LLO at 2048 tokens (`default`;
not a runtime measurement): an unmasked KV step drops from 2273 to 1659
bundles, a masked one to 1832, and an MLP tile from 6331 to 5946. v2 needs
tiles of 128 or 256 rows (other `tile` overrides run v1) and more VMEM for
the bias tables (see below). When `version=None` (auto), if v2's buffers do
not fit the chip's VMEM but v1's do, `resolve_kernel_version` selects v1.

The packed weight layout (`pack_jina_bert_weights`) is built once after
checkpoint loading, in `JinaBertForMaskedLM.load_weights`. It is a derived
copy; the checkpoint params and their loading are unchanged. If
`load_weights` was bypassed (e.g. `--load-format dummy`), the weights are
packed inside the step instead.

## Matmul precision

Parameters and activations are float32. The matmul precision is explicit:

- **`default`**: MXU operands are rounded to bfloat16, one MXU pass, float32
  accumulation. This is what `lax.Precision.DEFAULT` does to float32
  matmuls on TPU, so it matches the per-layer path's XLA matmuls. It
  applies to every matmul: QKV, `Q K^T`, `P V`, output projection and both
  MLP matmuls. The packed matmul weights are stored in bfloat16.
- **`highest`**: float32 operands with `lax.Precision.HIGHEST`
  (`#tpu.contract_precision<fp32>`), i.e. full-fp32 matmuls.

In both modes the residual stream, biases, LayerNorm (eps 1e-12), softmax,
GELU and all accumulations are float32. GELU is the exact erf form, with
erf from Abramowitz & Stegun 7.1.26 (`|error| <= 1.5e-7`).

Measured in the Pallas interpreter against a dense float32 reference
(`reference.py`, random weights at realistic scales, the interpretable
cases of `tests/kernels/jina_bert_megakernel_test.py`):

| Precision | Kernel | Max abs error | Min per-token cosine | Min pooled cosine |
| --------- | ------ | ------------- | -------------------- | ----------------- |
| `default` | v1     | 7.9e-2        | 0.99977              | 0.99989           |
| `default` | v2     | 8.4e-2        | 0.99978              | 0.99990           |
| `highest` | v1     | 1.8e-5        | 1.0000000            | 1.0000000         |
| `highest` | v2     | 1.7e-5        | 1.0000000            | 1.0000000         |

At `default` the differences between v1 and v2 are bfloat16 rounding
noise (the MXU operands are the same; the float32 softmax and GELU round
slightly differently), and go either way case by case.

## VMEM budget

From `estimate_vmem_bytes`, for the kernel's own buffers (MiB):

| Tokens | v1 `default` | v1 `highest` | v2 `default` | v2 `highest` |
| ------ | ------------ | ------------ | ------------ | ------------ |
| 128    | 18.9         | 35.6         | 19.8         | 36.6         |
| 512    | 23.6         | 41.9         | 30.4         | 48.9         |
| 1024   | 26.9         | 47.2         | 41.7         | 62.2         |
| 2048   | 33.4         | 57.7         | 64.2         | 88.7         |

The double-buffered weights take 16 MiB (`default`) or 32 MiB (`highest`)
at every size. At 2048 tokens the residual stream, Q, K and V take 12 MiB
or 20 MiB in v1; v2 adds 30 MiB of float32 ALiBi bias tables (8 heads x 15
tile offsets x 256 x 256). The kernel asks Mosaic for
`min(need + 32 MiB, 85% of VMEM)`, which is within v6e's 128 MiB.

## Chunked steps (`chunked.py`)

A single megakernel call holds the residual stream (and, in v2, the ALiBi bias
tables) in VMEM, capping each call at `MAX_TOKENS_PER_CALL = 2048` tokens.
Because encoder requests never attend across request boundaries, steps longer
than 2048 tokens whose individual requests are each at most 2048 tokens run
through `jina_bert_encoder_megakernel_chunked`:

- **Next-Fit contiguous packing (`plan_next_fit_chunks`).** A 2-scalar
  `lax.scan` greedily groups arrival-order requests into chunks of at most
  `chunk_size` tokens without reordering requests.
- **Zero scatter/gather.** Because each chunk stays contiguous in `x`,
  `lax.fori_loop` iterates only over `0 .. n_chunks - 1` (skipping inactive
  padding), reading each chunk via `lax.dynamic_slice` from a
  `[T + chunk_size, D]` padded buffer and writing outputs via
  `lax.dynamic_update_slice`.
- **Constant VMEM.** Every loop iteration launches the unchanged single-call
  megakernel on `[chunk_size, D]`, keeping VMEM constant while lifting
  `--max-num-batched-tokens` to whatever fits in HBM (validated up to 32,768
  tokens on v6e-1).

## Known limits

- **At most 2048 tokens per megakernel call (and per request).** A single
  `jina_bert_encoder_megakernel` call raises `ValueError` at trace time above
  2048 tokens. For longer multi-request steps with
  `JINA_BERT_MEGAKERNEL_CHUNKING=1`, `JinaBertEncoder` runs
  `jina_bert_encoder_megakernel_chunked` whenever every request in the step
  is at most 2048 tokens, and falls back to the per-layer XLA path for steps
  containing a request over 2048 tokens (or when chunking is disabled).
- **Where the model falls back to the per-layer path**, with a warning:
  - a mesh with more than one device (the kernel is single-chip, TP=1);
  - a model dtype other than float32;
  - head geometries other than an even number of 64-wide heads, or an
    intermediate size that is not a multiple of 512;
  - models whose buffers would not fit VMEM at 2048 tokens.
- If v2's buffers do not fit VMEM (e.g. 64 MiB/core chips at 2048 tokens)
  but v1's do, auto selection (`version=None`) and the model use v1.
- Attention work is still quadratic within a request; only tile pairs from
  different requests are skipped.

## Tests

- `tests/kernels/jina_bert_megakernel_test.py`: kernel vs the dense
  reference (`reference.py`) for both kernel versions and both precisions,
  chunked Next-Fit planning/execution, input validation, `mesh=`
  sharding/rejection, zero-slope masking, tile metadata, weight packing, and
  VMEM budget/fallback checks. Small cases also run on CPU in the Pallas
  interpreter.
- `tests/models/jax/test_jina_bert_megakernel.py`: megakernel vs the
  per-layer path on the real checkpoint, with the same weights and inputs,
  for both kernel versions and both precisions. It covers single sequences
  of 1 to 2048 tokens and packed steps, and reports max abs error and min
  per-token and pooled cosine (TPU only).
- `tests/models/jax/test_jina_bert.py`: ONNX parity. It runs through the
  megakernel by default.
