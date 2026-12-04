# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""MM-encoder JIT manager — TPU subclass of vLLM's EncoderCudaGraphManager.

The GPU manager (``vllm/v1/worker/encoder_cudagraph.py``) records one
``torch.cuda.CUDAGraph`` per token budget and replays it by mutating
persistent device buffers in place. TPU/XLA has no CUDA graph; its
equivalent is the XLA compile cache keyed on input *shape*. So instead of
re-forking the manager we **subclass** it and override only the two
device-bound methods, inheriting everything algorithmic:

  Inherited unchanged
    * ``__init__`` budget derivation + validation (reads the upstream
      ``compilation_config.encoder_cudagraph_*`` knobs).
    * ``_find_smallest_fitting_budget_given_tokens``.
    * ``_execute_local`` — the greedy smallest-first bin-packing loop.
    * ``supports_modality`` / ``get_cumulative_stats`` / ``capture``.

  Overridden for XLA
    * ``_generate_budgets`` — keeps power-of-two budgets. Each budget is a
      separate XLA compile at warmup, so upstream's finer CUDA-graph grid
      (vllm-project/vllm#65227) would multiply compile time on TPU.
    * ``_capture_budget_graph`` — prime the ``jax.jit`` cache for a budget
      (the XLA analog of CUDA-graph capture) instead of recording a graph.
    * ``_run_budget_graph`` — host-pad the replay buffers to the budget's
      template shape, then call the once-built ``jax.jit`` closure. The XLA
      cache hits on the per-budget shape signature regardless of the actual
      ``image_grid_thw`` values.
    * ``execute`` — run the inherited ``_execute_local`` in plain-torch
      context (NO outer torchax env): item selection and replay-buffer prep
      stay as normal torch (they index model Parameters), while the per-budget
      JIT and the eager fallback each enter the torchax env locally and emit
      ``jax.Array``. The encoder outputs flow as jax arrays end-to-end, so the
      result is already the ``list[jax.Array]`` the caller expects.

The inherited ``_execute_local`` calls ``model.encoder_eager_forward`` and
``model.postprocess_encoder_output``. On TPU the model's own weights are
meta/empty — the real params live in ``params_and_buffers`` — so we pass a
thin ``_TorchaxEncoderModelAdapter`` as the ``model`` to the parent: it
bridges ``encoder_eager_forward`` through ``functional_call`` (returning a
``jax.Array``), provides a jax-array ``postprocess_encoder_output`` that
scatters per-item slices, and delegates every other protocol method to the
real vLLM model.

The JIT closure is built once at init (the v7 cache-share lesson — see
``round2_bench/perf_report.html`` §6.6 for the per-call PjitFunction trap
this avoids).
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any, Callable, Hashable

import jax
import jax.numpy as jnp
import torch
import torchax
from torchax.interop import jax_view, torch_view
from torchax.ops.mappings import t2j
from vllm.ir import enable_torch_wrap
from vllm.model_executor.models.interfaces import supports_encoder_cudagraph
from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

try:
    from vllm.v1.worker.encoder_cudagraph import CaptureAxisKeys
except ImportError:
    CaptureAxisKeys = tuple[Hashable, ...]

from tpu_inference.logger import init_logger
from tpu_inference.runner import utils as runner_utils
from tpu_inference.utils import to_torch_dtype

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


class _TorchaxEncoderModelAdapter:
    """Wrap the vLLM model so the inherited ``_execute_local`` eager
    fallback runs through the torchax runner with externally-held weights.

    The inherited bin-packing loop calls ``model.encoder_eager_forward`` for
    single items that exceed the largest budget. On TPU the model module's
    parameters are meta/empty (the real arrays live in
    ``params_and_buffers``), so a direct call would use wrong weights. This
    adapter overrides only ``encoder_eager_forward`` — routing it through
    ``torch.func.functional_call`` on the torchax-wrapped runner — and
    delegates every other ``SupportsEncoderCudaGraph`` method (config, item
    specs, item selection, replay-buffer prep, postprocess) to the real
    model via ``__getattr__``.
    """

    def __init__(self, vllm_model: Any, vllm_runner: torch.nn.Module,
                 params_and_buffers: Any):
        self._model = vllm_model
        self._runner = vllm_runner
        self._params = params_and_buffers
        self._jit_forward = jax.jit(self._build_forward_fn())

    # ----- JIT forward closure -----

    def _build_forward_fn(self) -> Callable:
        """Build the closure that gets ``jax.jit``-wrapped exactly once.

        Inputs: ``params_jax`` (the model weights) + ``values_jax`` (the
        full padded buffer dict including ``pixel_values``).

        Inside: bridge jax -> torchax with ``torch_view``, dispatch via
        ``functional_call(call_method="encoder_cudagraph_forward")``,
        bridge torchax output back to jax with ``jax_view``.
        """
        vllm_runner = self._runner

        def _forward(params_jax: Any, values_jax: dict[str, jax.Array]):
            params_torchax = torch_view(params_jax)
            values_torchax = {
                k: jax.tree.map(torch_view, v)
                for k, v in values_jax.items()
            }
            out_torch = torch.func.functional_call(
                vllm_runner,
                params_torchax,
                kwargs={
                    "call_method": "encoder_cudagraph_forward",
                    "call_args": (values_torchax, ),
                    "call_kwargs": {},
                },
                tie_weights=False,
            )
            return jax_view(out_torch)

        return _forward

    def run_budget_forward(self, padded_torch: dict[str, Any]) -> jax.Array:
        # Convert + JIT — INSIDE the env (the closure bridges torchax<->jax).
        with torchax.default_env(), enable_torch_wrap(False):
            padded_jax = {
                k: jax.tree.map(self._t2j_if_tensor, v)
                for k, v in padded_torch.items()
            }
            return self._jit_forward(self._params, padded_jax)

    def encoder_eager_forward(self,
                              mm_kwargs: dict[str, Any],
                              path: str = "default") -> jax.Array:
        # ``path`` mirrors the vLLM SupportsEncoderCudaGraph contract; the
        # TPU adapters only serve the single default encoder path.
        # Bridge plain-torch mm_kwargs -> torchax, dispatch the model's eager
        # vision forward via functional_call (binds the real TPU weights),
        # and return a jax.Array. The torchax env is entered locally here so
        # the inherited _execute_local can stay in plain-torch context (its
        # replay-buffer prep indexes model Parameters, which must NOT run
        # under the torchax dispatch).
        # ``enable_torch_wrap(False)`` is required for the same reason as in
        # ``run_budget_forward``: with the torch custom-op layer on, vllm.ir
        # ops (e.g. ``vllm_ir.rms_norm`` in the ViT block norms) reach torchax
        # as opaque OpOverloads it has no lowering for, and dispatch dies with
        # "torchax Tensors can only do math within the torchax environment".
        # ``inference_mode(False)`` + ``no_grad``: vLLM's _execute_local calls
        # this under ``torch.inference_mode()`` (vllm-project/vllm#65227).
        # Inference mode skips the autograd dispatch keys where composite ops
        # (chunk, split, view, layer_norm, ...) decompose, so on the weights
        # (torchax tensors created outside inference mode) they reach torchax
        # undecomposed and fail with "aten::chunk has no lowering". torchax
        # does not use torch autograd, so plain no_grad keeps the same intent.
        with torch.inference_mode(False), torch.no_grad(), \
                torchax.default_env(), enable_torch_wrap(False):
            torchax_kwargs = {
                k: jax.tree.map(self._torchax_view_if_torch, v)
                for k, v in mm_kwargs.items()
            }
            out_torch = torch.func.functional_call(
                self._runner,
                torch_view(self._params),
                kwargs={
                    "call_method": "encoder_eager_forward",
                    "call_args": (torchax_kwargs, ),
                    "call_kwargs": {},
                },
                tie_weights=False,
            )
            return jax_view(out_torch)

    def postprocess_encoder_output(self,
                                   output: jax.Array | dict[str, jax.Array],
                                   indices: list[int],
                                   per_item_out_tokens: list[int],
                                   dest,
                                   clone: bool = False,
                                   batch_mm_kwargs=None) -> None:
        # jax-array analog of the model's default postprocess (which calls
        # scatter_output_slices + torch .clone()). The encoder output is a
        # jax.Array here, so slice per item and scatter; jax arrays are
        # immutable, so ``clone`` is a no-op.
        # Newer vLLM's unified _execute_local passes a per-path dict
        # ({"default": array} on TPU — single path); older vLLM passes the
        # bare array.
        if isinstance(output, dict):
            output = output["default"]
        offset = 0
        for idx in indices:
            n = per_item_out_tokens[idx]
            dest[idx] = output[offset:offset + n]
            offset += n

    @staticmethod
    def _t2j_if_tensor(v: torch.Tensor | jax.Array) -> jax.Array:
        """Tree-map helper — convert leaf torch.Tensors to jax.Array."""
        if isinstance(v, torch.Tensor):
            return t2j(v, use_dlpack=False)
        return v

    @staticmethod
    def _torchax_view_if_torch(v):
        """Tree-map helper for the eager path."""
        if isinstance(v, torch.Tensor):
            return torch_view(t2j(v, use_dlpack=False))
        return v

    def __getattr__(self, name: str) -> Any:
        # Delegate all non-overridden protocol methods to the real model.
        return getattr(self._model, name)


class JaxEncoderModelAdapter:
    """Wrap a JAX/flax SupportsEncoderCudaGraph model for MMEncoderJITManager.
    Mirrors ``_TorchaxEncoderModelAdapter`` but routes budget execution and
    eager fallback directly through the JAX model.
    """

    def __init__(self, jax_model: Any):
        self._model = jax_model

    def run_budget_forward(self, padded_torch: dict[str, Any]) -> jax.Array:
        jax_inputs = {}
        for k, v in padded_torch.items():
            if isinstance(v, torch.Tensor):
                if v.dtype == torch.bfloat16:
                    jax_inputs[k] = jnp.asarray(v.contiguous().view(
                        torch.int16).numpy().view(jnp.bfloat16))
                else:
                    jax_inputs[k] = jnp.asarray(v.numpy())
            else:
                jax_inputs[k] = v
        return self._model.encoder_cudagraph_forward(jax_inputs)

    def encoder_eager_forward(self,
                              mm_kwargs: dict[str, Any],
                              path: str = "default") -> jax.Array:
        # ``path`` mirrors the vLLM SupportsEncoderCudaGraph contract; the
        # underlying JAX models serve the single default encoder path.
        return self._model.encoder_eager_forward(mm_kwargs)

    def postprocess_encoder_output(self,
                                   output: jax.Array | dict[str, jax.Array],
                                   indices: list[int],
                                   per_item_out_tokens: list[int],
                                   dest,
                                   clone: bool = False,
                                   batch_mm_kwargs=None) -> None:
        # Normalize newer vLLM's per-path dict ({"default": array} on TPU)
        # before delegating to the single-path JAX model implementation.
        if isinstance(output, dict):
            output = output["default"]
        self._model.postprocess_encoder_output(output, indices,
                                               per_item_out_tokens, dest,
                                               clone, batch_mm_kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)


class MMEncoderJITManager(EncoderCudaGraphManager):
    """Per-budget XLA-cache manager for the vision encoder forward."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        vllm_runner: torch.nn.Module | None,
        vllm_model: Any,
        params_and_buffers: Any,
    ):
        """
        Args:
          vllm_config: The vllm config object. Budget knobs are read by the
              inherited ``EncoderCudaGraphManager.__init__`` from
              ``compilation_config.encoder_cudagraph_token_budgets`` /
              ``encoder_cudagraph_max_vision_items_per_batch`` /
              ``encoder_cudagraph_max_frames_per_batch`` (same as GPU).
          vllm_runner: The torchax-wrapped ``_VllmRunner`` (provides
              ``forward(call_method=..., call_args=...)``-style dispatch
              required by ``torch.func.functional_call``). Pass ``None``
              for the JAX/flax path — selects ``JaxEncoderModelAdapter``.
          vllm_model: The underlying vllm model (e.g.
              ``Qwen3VLForConditionalGeneration``) or a JAX flax model.
              Must implement ``SupportsEncoderCudaGraph``.
          params_and_buffers: The model's loaded weights as a pytree of
              JAX arrays. Bound into ``functional_call`` per request.
              Pass ``None`` for the JAX/flax path.
        """
        # The parent calls model.{get_encoder_cudagraph_config,
        # get_encoder_cudagraph_budget_range}; the inherited _execute_local
        # later calls model.{select_encoder_cudagraph_items,
        # encoder_eager_forward, postprocess_encoder_output}. Route eager
        # forward and budget execution through the appropriate adapter.
        if vllm_runner is None:
            # JAX/flax path
            adapter = JaxEncoderModelAdapter(vllm_model)
        else:
            # torchax path: functional_call through the torchax runner.
            adapter = _TorchaxEncoderModelAdapter(vllm_model, vllm_runner,
                                                  params_and_buffers)

        # Reuse upstream budget derivation + validation. Capture inputs are
        # built on CPU; the JIT path moves them to TPU via t2j, so we never
        # run the encoder on a CUDA device.
        torch_dtype = to_torch_dtype(vllm_config.model_config.dtype)
        super().__init__(
            vllm_config=vllm_config,
            device=torch.device("cpu"),
            dtype=torch_dtype,
            model=adapter,
        )

        # Capture templates per (budget, axis_keys) — shape signature
        # reference for host-side padding. The values inside templates are
        # dummy; only tensor.shape / tensor.dtype matter (to us and to XLA's
        # cache key).
        capture_device = torch.device("cpu")
        capture_dtype = torch_dtype
        self.budget_templates: dict[int | tuple[int, CaptureAxisKeys],
                                    dict[str, torch.Tensor]] = {}
        for budget in self.token_budgets:
            for axis_keys in itertools.product(*self._capture_axes):
                capture = self._call_prepare_capture_inputs(
                    budget=budget,
                    max_batch_size=self.max_batch_size,
                    max_frames_per_batch=self.max_frames_per_batch,
                    device=capture_device,
                    dtype=capture_dtype,
                    path="default",
                    axis_keys=axis_keys,
                )
                self.budget_templates[(budget, axis_keys)] = capture.values
                if budget not in self.budget_templates:
                    self.budget_templates[budget] = capture.values

        logger.info(
            "[mm_encoder_jit] budgets=%s capture_axes=%s max_batch_size=%d "
            "max_frames_per_batch=%d template_count=%d", self.token_budgets,
            self._capture_axes, self.max_batch_size, self.max_frames_per_batch,
            len(self.budget_templates))

    @staticmethod
    def _generate_budgets(
        min_budget: int,
        max_budget: int,
        cap: int | None = None,
    ) -> list[int]:
        """Power-of-two token budgets from min_budget up to max_budget.

        Upstream (vllm-project/vllm#65227) switched to a finer grid, which is
        cheap for CUDA graphs (shared capture buffers) but costs one XLA compile
        per budget here, so keep the power-of-two grid. `cap` (from
        `encoder_cudagraph_max_token_budget`) limits the largest budget, as
        upstream does.
        """
        if cap is not None:
            max_budget = min(max_budget, max(cap, min_budget))
        budgets: list[int] = []
        b = min_budget
        while b <= max_budget:
            budgets.append(b)
            b *= 2
        # Always include max_budget if it is not a power-of-two step.
        if not budgets or budgets[-1] < max_budget:
            budgets.append(max_budget)
        return budgets

    def _call_prepare_capture_inputs(self, budget: int, max_batch_size: int,
                                     max_frames_per_batch: int,
                                     device: torch.device, dtype: torch.dtype,
                                     path: str, axis_keys: CaptureAxisKeys):
        """Invoke prepare_encoder_cudagraph_capture_inputs on the model adapter,
        tolerating older models whose signature accepts fewer arguments."""
        fn = self.model.prepare_encoder_cudagraph_capture_inputs
        try:
            return fn(
                budget,
                max_batch_size,
                max_frames_per_batch,
                device,
                dtype,
                path,
                axis_keys,
            )
        except TypeError:
            try:
                return fn(budget, max_batch_size, max_frames_per_batch, device,
                          dtype, path)
            except TypeError:
                return fn(budget, max_batch_size, max_frames_per_batch, device,
                          dtype)

    def _get_template_for_budget(
        self, token_budget: int, axis_keys: CaptureAxisKeys = ()
    ) -> dict[str, torch.Tensor] | None:
        key = (token_budget, tuple(axis_keys))
        if key in self.budget_templates:
            return self.budget_templates[key]
        if token_budget in self.budget_templates:
            return self.budget_templates[token_budget]
        # If no exact axis_keys match, fall back to any template matching the budget
        for k, tmpl in self.budget_templates.items():
            b = k[0] if isinstance(k, tuple) else k
            if b == token_budget:
                return tmpl
        return None

    # ----- Padding (per-key) -----

    def _pad_to_template(
            self,
            replay_values: dict[str, torch.Tensor],
            budget: int,
            axis_keys: CaptureAxisKeys = (),
    ) -> dict[str, torch.Tensor]:
        """Copy each replay tensor into a template-shaped buffer.

        Mirrors the GPU manager's per-key copy in ``_run_budget_graph``: the
        buffer starts zeroed and ``EncoderCudaGraphManager._get_padding_logic``
        resolves the per-key copy helper from ``EncoderCudaGraphConfig.padding_logics``,
        defaulting to repeat-last padding for cumulative sequence-length keys
        (``cu_seqlens``, ``cu_window_seqlens``) and ``_copy_padded_buffer``
        (zero tail) otherwise. Here we pad *every* template key because the jit
        call needs a fresh, fully materialised input dict each step (no
        persistent buffers).

        Honouring ``_get_padding_logic`` is required for correctness, not just
        parity: models like Qwen2.5-VL leave ``cu_window_seqlens`` UNPADDED at
        replay time. A zero tail there makes ``lens = cu[1:] - cu[:-1]`` go
        negative and the ViT attention build garbage segment ids; repeat-last
        padding repeats the final cumulative offset instead, representing empty
        trailing sequences.
        """
        template = self._get_template_for_budget(budget, axis_keys)
        if template is None:
            raise KeyError(
                f"[mm_encoder_jit] No template found for budget={budget} axis_keys={axis_keys}"
            )
        padded: dict[str, torch.Tensor] = {}
        for key, tmpl in template.items():
            src = replay_values.get(key)
            if src is None:
                # Some keys (e.g. ``sequence_lengths``) are backend-conditional
                # — replay returned None, template also has None / unused.
                padded[key] = tmpl
                continue
            if not hasattr(src, "shape") or src.ndim == 0:
                # Scalars (e.g. ``max_seqlen``) — use template value directly
                # so the JIT sees a static budget-sized scalar.
                padded[key] = tmpl
                continue
            if src.shape == tmpl.shape:
                # Already template-shaped (e.g. cu_seqlens padded by
                # max_batch_size at metadata-prep time). Still cast to the
                # template dtype — a differing dtype would change the jit
                # signature and force a recompile per request.
                padded[key] = (src if src.dtype == tmpl.dtype else src.to(
                    dtype=tmpl.dtype))
                continue
            # Only the leading dim is padded; the trailing dims must match
            # exactly or the slice-copy below writes the wrong layout.
            if (src.shape[0] > tmpl.shape[0]
                    or src.shape[1:] != tmpl.shape[1:]):
                reason = ("leading-dim overflow" if src.shape[0]
                          > tmpl.shape[0] else "trailing-dim mismatch")
                raise ValueError(
                    f"[mm_encoder_jit] replay buffer does not fit its budget "
                    f"template ({reason}): key={key} "
                    f"src_shape={tuple(src.shape)} "
                    f"template_shape={tuple(tmpl.shape)} budget={budget} "
                    f"max_batch_size={self.max_batch_size}; the batch was "
                    f"packed into a token budget whose capture inputs do not "
                    f"fit this key.")
            # General case: zeroed buffer + the model's per-key padding logic
            # (with upstream's repeat-last default for cumulative offset keys).
            buf = torch.zeros_like(tmpl)
            padding_logic = EncoderCudaGraphManager._get_padding_logic(
                self.config, key)
            padding_logic(buf, src.to(dtype=tmpl.dtype, device=tmpl.device))
            padded[key] = buf
        return padded

    def _prepare_padded_torch(
            self,
            mm_kwargs: dict[str, Any],
            token_budget: int,
            axis_keys: CaptureAxisKeys = (),
    ) -> dict[str, torch.Tensor]:
        """Build the full padded (plain-torch) buffer dict for one batch.

        Runs entirely OUTSIDE the torchax env: the model's
        ``prepare_encoder_cudagraph_replay_buffers`` indexes model
        Parameters (``fast_pos_embed_interpolate``), which must dispatch as
        normal torch, not through torchax. The t2j conversion to jax happens
        later, inside ``_run_budget_graph``'s env block.

        TODO(lk-chen): cache the non-pixel metadata tensors keyed on
        (token_budget, grid_thw) to skip the expensive
        fast_pos_embed_interpolate + rot_pos_emb host CPU work on repeated
        requests with the same resolution. pixel_values must always come from
        a fresh call. Invalidate when token_budget or grid_thw changes.
        """
        replay = self.model.prepare_encoder_cudagraph_replay_buffers(
            mm_kwargs, self.max_batch_size, self.max_frames_per_batch)
        return self._pad_to_template(replay.values, token_budget, axis_keys)

    # ----- Overrides of the CUDA-graph device hooks -----

    def _capture_budget_graph(
            self,
            token_budget: int,
            path: str = "default",
            axis_keys: CaptureAxisKeys = (),
    ) -> None:
        """XLA-cache analog of ``torch.cuda.graph`` capture.

        Primes the ``jax.jit`` cache for ``(token_budget, axis_keys)`` by
        calling the forward closure once on the budget's dummy template, so
        the first runtime call is a cache hit instead of paying compile time.
        Invoked by the inherited ``capture()`` loop (optional — the cache also
        fills lazily on first ``execute``).
        """
        template = self._get_template_for_budget(token_budget, axis_keys)
        if template is None:
            return
        out = self.model.run_budget_forward(template)
        jax.block_until_ready(out)
        # Mark captured so inherited capture()/get_cumulative_stats count it.
        # Support both int and tuple keys to remain compatible with tests and parent.
        self.budget_graphs[token_budget] = template
        if axis_keys:
            self.budget_graphs[(token_budget, tuple(axis_keys))] = template

    def _run_budget_graph(
            self,
            mm_kwargs: dict[str, Any],
            token_budget: int,
            path: str = "default",
            axis_keys: CaptureAxisKeys = (),
    ) -> jax.Array | None:
        """XLA-cache analog of CUDA-graph replay.

        Host-pads the replay buffers to the budget template shape (plain
        torch, outside the env) and delegates to the adapter's
        ``run_budget_forward``. Returns a **jax.Array** that the inherited
        ``_execute_local`` slices via the adapter's jax-friendly
        ``postprocess_encoder_output`` — no outer torchax env required.
        """
        num_items = len(self._get_item_specs(mm_kwargs))
        template = self._get_template_for_budget(token_budget, axis_keys)
        if template is None:
            # No template for this budget (rarely happen — budget comes
            # from _find_smallest_fitting_budget over self.token_budgets).
            self.graph_misses += num_items
            return None

        # Prep in plain torch (touches model Parameters) — OUTSIDE the env.
        padded_torch = self._prepare_padded_torch(mm_kwargs, token_budget,
                                                  axis_keys)
        out_jax = self.model.run_budget_forward(padded_torch)
        self.graph_hits += num_items
        return out_jax

    def execute(self, mm_kwargs: dict[str, Any]) -> list[jax.Array]:
        """Run the encoder on one MM batch and return per-item outputs.

        Reuses the inherited greedy bin-packing ``_execute_local`` wholesale.
        It runs in plain-torch context (no outer torchax env): item
        selection and replay-buffer prep stay as normal torch (they index
        model Parameters), while the per-budget JIT forward and the eager
        fallback each enter the torchax env locally and return ``jax.Array``.
        The encoder outputs flow as jax arrays through the adapter's
        ``postprocess_encoder_output`` / ``scatter_output_slices``, so the
        result is already a ``list[jax.Array]`` — matching what the caller
        expects from ``runner.embed_multimodal_fn(...)``.
        """
        return self._execute_local(mm_kwargs)

    def precompile_vision_encoder(self, run_compilation: Callable) -> None:
        seen = set()
        for k in self.budget_templates.keys():
            if isinstance(k, tuple):
                budget, axis_keys = k
            else:
                budget, axis_keys = k, ()
            if (budget, axis_keys) in seen:
                continue
            seen.add((budget, axis_keys))
            run_compilation(
                "mm_encoder_jit",
                self._capture_budget_graph,
                budget,
                axis_keys=axis_keys,
                call_kwargs={"axis_keys": axis_keys},
                budget=budget,
                axis_keys_tag=axis_keys,
            )


def _warn_mm_encoder_jit_disabled(vllm_config: VllmConfig,
                                  vllm_model: Any) -> None:
    """Warn that the multimodal encoder may compile at request time.

    Without the token-budget path, the encoder's XLA programs are keyed on
    the multimodal input shapes, so an input layout not seen before (e.g. a
    new ``image_grid_thw`` combination) may trigger a compilation while the
    request is being served. Skipped when budgets could not apply: the
    encoder never runs, precompilation is off (``enforce_eager``), or the
    model's budget config has no modality with a positive prompt limit.
    """
    mm_config = getattr(vllm_config.model_config, "multimodal_config", None)
    if (mm_config is None or mm_config.language_model_only
            or runner_utils.mm_disabled_by_limits(mm_config)):
        # The encoder never runs, so there is nothing to compile.
        return
    if vllm_config.model_config.enforce_eager:
        # Precompilation is skipped; request-time compilation is expected.
        return
    try:
        encoder_config = vllm_model.get_encoder_cudagraph_config()
    except Exception as e:  # noqa: BLE001
        # Budgets are unsupported in this configuration (e.g. ValueError), or
        # the config can't be built with the flag off. This is only a hint, so
        # it must never block model loading.
        logger.debug("[mm_encoder_jit] Skipping the budget hint: %r", e)
        return
    if not any(
            mm_config.get_limit_per_prompt(modality) > 0
            for modality in encoder_config.modalities):
        return
    logger.warning_once(
        "[mm_encoder_jit] %s supports token-budget padding for its "
        "multimodal encoder, but compilation_config.cudagraph_mm_encoder is "
        "disabled. Unseen multimodal input layouts may trigger compilation "
        "at request time, which can stall requests on TPU. Enable budget "
        "padding with --compilation-config '{\"cudagraph_mm_encoder\": "
        "true}'.",
        type(vllm_model).__name__)


def maybe_create_mm_encoder_jit_manager(
    vllm_config: "VllmConfig",
    vllm_model: Any,
    vllm_runner: "torch.nn.Module | None",
    params_and_buffers: Any,
) -> "MMEncoderJITManager | None":
    if not supports_encoder_cudagraph(vllm_model):
        return None
    if not vllm_config.compilation_config.cudagraph_mm_encoder:
        _warn_mm_encoder_jit_disabled(vllm_config, vllm_model)
        return None
    return MMEncoderJITManager(
        vllm_config=vllm_config,
        vllm_runner=vllm_runner,
        vllm_model=vllm_model,
        params_and_buffers=params_and_buffers,
    )
