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
"""Patch vllm models to be TPU friendly or JITtable.

Currently, it provides a way to JIT compile specific submodules of a
multimodal model using `torchax.interop.JittableModule`. This is useful
for offloading heavy vision or audio encoders to an Jitted graph while keeping
the rest of the model in eager mode.

"""

import functools
import importlib
from typing import TYPE_CHECKING, Sequence

import jax
import torchax
from torchax.interop import JittableModule, jax_jit, torch_view

from tpu_inference import envs
from tpu_inference.logger import init_logger
from tpu_inference.models.vllm.experimental.gemma4_mm_patcher import \
    maybe_apply_gemma4_mm_patches
from tpu_inference.models.vllm.experimental.qwen3_omni_patcher import \
    maybe_apply_qwen3_omni_patches
from tpu_inference.models.vllm.experimental.qwen3_vl_patcher import \
    maybe_apply_qwen3_vl_patches

if TYPE_CHECKING:
    from tpu_inference.models.vllm.vllm_model_wrapper import _VllmRunner

logger = init_logger(__name__)


class _FunctionalJittableModule(JittableModule):
    """JittableModule that forwards parameters bound by ``torch.func.functional_call``.

    Upstream ``JittableModule`` always passes load-time ``self.params`` and
    ``self.buffers``, which overrides outer ``functional_call`` tracers and
    inlines submodule weights as HLO constants when nested inside ``jax.jit``.
    """

    def __init__(self, m, extra_jit_args=None, dedup_parameters: bool = False):
        super().__init__(m,
                         extra_jit_args=extra_jit_args,
                         dedup_parameters=dedup_parameters)
        self._param_targets = {
            k: self._resolve_attr_target(k)
            for k in self.params
        }
        self._buffer_targets = {
            k: self._resolve_attr_target(k)
            for k in self.buffers
        }

    def _resolve_attr_target(self,
                             dotted_key: str) -> tuple[object, str, object]:
        parts = dotted_key.split(".")
        parent = self._model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        attr_name = parts[-1]
        return parent, attr_name, getattr(parent, attr_name)

    @staticmethod
    def _resolve_store(
        store: dict[str, torchax.torch.Tensor],
        targets: dict[str, tuple[object, str, object]],
    ) -> dict[str, torchax.torch.Tensor]:
        resolved = {}
        for k, fallback in store.items():
            parent, attr_name, init_val = targets[k]
            cur = getattr(parent, attr_name)
            resolved[k] = (cur if (cur is not init_val and isinstance(
                cur,
                (torchax.tensor.Tensor, torchax.tensor.View))) else fallback)
        return resolved

    def _current_params_and_buffers(
        self,
    ) -> tuple[dict[str, torchax.torch.Tensor], dict[str,
                                                     torchax.torch.Tensor]]:
        return (
            self._resolve_store(self.params, self._param_targets),
            self._resolve_store(self.buffers, self._buffer_targets),
        )

    def drop_unconverted_tensors(self) -> list[str]:
        """Drop params/buffers still holding raw torch.Tensors.

        JittableModule.__init__ scans dir(module) via extract_all_buffers,
        which picks up unregistered plain tensor attributes (such as
        RMSNorm(has_weight=False).weight) absent from params_and_buffers.
        """
        dropped: list[str] = []
        for store, targets in (
            (self.params, self._param_targets),
            (self.buffers, self._buffer_targets),
        ):
            for k in list(store):
                if not isinstance(
                        store[k],
                    (torchax.tensor.Tensor, torchax.tensor.View)):
                    del store[k]
                    targets.pop(k, None)
                    dropped.append(k)
        return dropped

    def make_jitted(self, key: str):
        jitted = jax_jit(
            functools.partial(self.functional_call, key),
            kwargs_for_jax_jit=self._extra_jit_args,
        )

        def call(*args, **kwargs):
            params, buffers = self._current_params_and_buffers()
            return jitted(params, buffers, *args, **kwargs)

        self._jitted[key] = call

    def jittable_call(self, method_name: str, *args, **kwargs):
        if method_name not in self._jitted:
            self.make_jitted(method_name)
        return self._jitted[method_name](*args, **kwargs)


def patch_mm_model(
    model: "_VllmRunner",
    params_and_buffers: dict[str, torchax.torch.Tensor],
    *,
    jitted_mm_module_keys: Sequence[str],
    register_mm_module_custom_pytree_classes: Sequence[str],
) -> tuple["_VllmRunner", dict[str, torchax.torch.Tensor]]:
    """Jit some modules in the multimodal.

    We add a wrapper to change the submodule call,
    which the params_and_buffers path would change.

    Caution: the submodule params_and_buffers would be put into
    the wrapper directly. params_and_buffers should be sharded to tpu
    and would not be used in the function args.

    Args:
        model: The vLLM runner model. Should not be used after calling.
        params_and_buffers: The parameters and buffers of the model. Should not be used after calling.
        jitted_mm_module_keys: A list of module paths (e.g., "model.vision_tower.encoder")
          to be wrapped with `torchax.interop.JittableModule` for JAX JIT compilation.
        register_mm_module_custom_pytree_classes: A list of fully qualified class names
          (e.g., "transformers.modeling_outputs.BaseModelOutputWithPast") to register as
          JAX pytrees, allowing them to pass through JIT boundaries.
          The class need to has functions `keys` and `values` and can be construct with them
          like a dict.

    Returns:
        The patched model and the updated parameters and buffers.
    """
    # Monkey patch vLLM's _merge_multimodal_embeddings to support JAX/torchax
    # broadcasting limitations with boolean masks.
    if envs.VLLM_TPU_PATCH_MM_EMBEDDINGS:
        try:
            import vllm.model_executor.models.utils as vllm_utils

            # Save the original to avoid recursion if patched multiple times
            if not hasattr(vllm_utils,
                           "_original_merge_multimodal_embeddings"):
                vllm_utils._original_merge_multimodal_embeddings = vllm_utils._merge_multimodal_embeddings

                def _jax_compatible_merge_multimodal_embeddings(
                        inputs_embeds, multimodal_embeddings, is_multimodal):
                    if len(multimodal_embeddings) == 0:
                        return inputs_embeds

                    import torch

                    mm_embeds_flat = vllm_utils._flatten_embeddings(
                        multimodal_embeddings)
                    input_dtype = inputs_embeds.dtype
                    mm_embeds_flat = mm_embeds_flat.to(dtype=input_dtype)

                    # PyTorch boolean indexing (inputs[mask] = values) requires dynamic
                    # host-synchronization. We use static math ops (cumsum, where)
                    # which trace perfectly via torchax into JAX without deadlocking.

                    # Create a dummy row to handle indices for non-multimodal tokens.
                    dummy_row = torch.zeros_like(mm_embeds_flat[0:1])
                    # Prepend the dummy row.
                    flattened_padded = torch.cat([dummy_row, mm_embeds_flat],
                                                 dim=0)

                    # For non-multimodal tokens, cumsum points to 0.
                    # For multimodal tokens, it points to their 1-based index in the padded array.
                    gather_indices = is_multimodal.to(
                        torch.int64).cumsum(dim=0)
                    update_values = flattened_padded[gather_indices]

                    condition = is_multimodal.unsqueeze(-1)
                    new_embeds = torch.where(condition, update_values,
                                             inputs_embeds)

                    return new_embeds

                vllm_utils._merge_multimodal_embeddings = _jax_compatible_merge_multimodal_embeddings
                logger.info(
                    "Patched vLLM's _merge_multimodal_embeddings with static JAX logic."
                )
        except Exception as e:
            logger.warning(
                f"Failed to patch vLLM's _merge_multimodal_embeddings: {e}")

    if not jitted_mm_module_keys:
        return model, params_and_buffers

    logger.warning_once(
        "JIT compilation for multi-modal (MM) modules is an experimental feature."
    )

    # Flatten custom pytree to jax for jit
    # eg. transformers.modeling_outputs.BaseModelOutputWithPast
    def _flatten_model_output(obj):
        return obj.values(), obj.keys()

    def _unflatten_model_output(aux, children, obj_type):
        keys = aux
        return obj_type(**dict(zip(keys, children)))

    for class_path in register_mm_module_custom_pytree_classes:
        module_path, class_name = class_path.rsplit(".", 1)
        module = importlib.import_module(module_path)
        class_to_register = getattr(module, class_name)
        jax.tree_util.register_pytree_node(
            class_to_register,
            _flatten_model_output,
            functools.partial(_unflatten_model_output,
                              obj_type=class_to_register),
        )
        logger.info("Register pytree node for %s", class_path)

    # Substitute the module with JittableModule, which jit the forward function
    for module_key in jitted_mm_module_keys:
        # module_key expect to be start with model
        # eg. "model.vision_tower.encoder" -> "vllm_model.vision_tower.encoder"

        cur_module = model.vllm_model
        module_names = module_key.split('.')
        if len(module_names) <= 1:
            raise ValueError(
                f"jit submodule only, but not the whole model. get {module_names=}"
            )

        # Start from 1 because 'model' is our root
        for name in module_names[1:-1]:
            cur_module = getattr(cur_module, name)

        target_module_name = module_names[-1]
        # Pass static JIT arguments for Qwen3-VL visual submodule
        extra_jit_args = {
            "static_argnums": (3, ),
            "static_argnames": ("grid_thw", ),
        }

        jitted_module = _FunctionalJittableModule(
            getattr(cur_module, target_module_name),
            extra_jit_args=extra_jit_args)
        setattr(cur_module, target_module_name, jitted_module)

        # params_and_buffers is a dict. for each key with prefix of the module,
        # add `._model` to the prefix since JittableModule wrapper put origin into _model.
        new_params_and_buffers = {}
        prefix = f"vllm_model.{'.'.join(module_names[1:])}"
        new_prefix = f"{prefix}._model"
        for k, v in params_and_buffers.items():
            if not k.startswith(prefix):
                new_params_and_buffers[k] = v
                continue

            new_key = k.replace(prefix, new_prefix, 1)
            new_params_and_buffers[new_key] = v
            # Also update the params and buffers in the JittableModule
            # They are not using params_and_buffs in the function args
            inner_k = k.replace(prefix + ".", "")
            if inner_k in jitted_module.params:
                jitted_module.params[inner_k] = torch_view(v)
            elif inner_k in jitted_module.buffers:
                jitted_module.buffers[inner_k] = torch_view(v)
            else:
                raise ValueError(f"Unexpect key {k} in params_and_buffers")

        dropped = jitted_module.drop_unconverted_tensors()
        if dropped:
            logger.debug(
                "Dropped %d unconverted tensor attributes from jitted module %s: %s",
                len(dropped),
                module_key,
                dropped,
            )

        params_and_buffers = new_params_and_buffers
        logger.info("Jit module %s", module_key)

    return model, params_and_buffers


def apply_model_specific_patches(vllm_model) -> None:
    """A consolidated entrypoint to apply model-specific JIT patches.
    """
    maybe_apply_qwen3_vl_patches(vllm_model)
    maybe_apply_qwen3_omni_patches(vllm_model)
    maybe_apply_gemma4_mm_patches(vllm_model)
