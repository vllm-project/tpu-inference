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

import contextlib
import contextvars
import copy
import functools
import time
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from functools import partial
from typing import Any, List, Optional, Tuple
from unittest.mock import patch

import jax
import numpy as np
import torch
import torch.nn
import torchax
import vllm.envs as vllm_envs
from flax.typing import PRNGKey
from jax.experimental.layout import Format, Layout
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from torchax.interop import jax_view, torch_view
from torchax.ops.mappings import TORCH_DTYPE_TO_JAX, t2j
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.ir import enable_torch_wrap
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.pooler import Pooler
from vllm.model_executor.model_loader import get_model as vllm_get_model
from vllm.model_executor.models import supports_lora, supports_multimodal
from vllm.model_executor.models.interfaces_base import is_pooling_model
from vllm.v1.outputs import PoolerOutput
from vllm.v1.pool.metadata import PoolingMetadata
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import \
    set_eagle3_aux_hidden_state_layers

from tpu_inference import envs
from tpu_inference.distributed.jax_parallel_state import \
    get_pp_group as jax_get_pp_group
from tpu_inference.layers.common.attention_metadata import (
    AttentionMetadata, SharedAttentionMetadata)
from tpu_inference.layers.common.sharding import ShardingAxisName
from tpu_inference.layers.common.utils import local_cpu_devices
from tpu_inference.layers.vllm.process_weights.cleanup_sharding import \
    shard_model_to_tpu
from tpu_inference.layers.vllm.quantization import get_tpu_quantization_config
from tpu_inference.logger import init_logger
from tpu_inference.lora.lora_manager import (TPULRUCacheWorkerLoRAManager,
                                             parse_lora_module_path_env)
from tpu_inference.models.common.compiler_options import \
    get_step_fn_compiler_options
from tpu_inference.models.common.interface import PoolerFunc
from tpu_inference.models.jax.jax_intermediate_tensor import \
    JaxIntermediateTensors
from tpu_inference.models.vllm import transformers_backend
from tpu_inference.models.vllm.experimental.model_patcher import (
    apply_model_specific_patches, patch_mm_model)
from tpu_inference.models.vllm.experimental.vision_tower_jit import (
    maybe_jit_embed_multimodal_func, maybe_precompile_vision_encoder_fn,
    maybe_prepare_for_jit)
from tpu_inference.models.vllm.vllm_model_wrapper_context import (
    get_vllm_model_wrapper_context, set_vllm_model_wrapper_context)
from tpu_inference.runner.lora_utils import replace_lora_metadata
from tpu_inference.runner.mm_encoder_jit_manager import (
    MMEncoderJITManager, maybe_create_mm_encoder_jit_manager)

logger = init_logger(__name__)


_GQA_HEAD_PADDING_HF_TEXT_CONFIG: contextvars.ContextVar[Optional[Any]] = (
    contextvars.ContextVar(
        "tpu_gqa_head_padding_hf_text_config",
        default=None,
    ))


def _get_gqa_padding_spec(
    hf_text_cfg: Optional[Any] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Returns ``(orig_heads, padded_heads, num_kv_heads, head_dim)`` when GQA
    head padding is active for ``hf_text_cfg`` (or the active load context).
    """
    from tpu_inference.platforms.tpu_platform import _PaddedNumHeads

    if hf_text_cfg is None:
        hf_text_cfg = _GQA_HEAD_PADDING_HF_TEXT_CONFIG.get()
    if hf_text_cfg is None:
        return None
    padded_heads = getattr(hf_text_cfg, "num_attention_heads", None)
    if not isinstance(padded_heads, _PaddedNumHeads):
        return None
    orig_heads = padded_heads.unpadded_num_heads
    num_kv_heads = getattr(hf_text_cfg, "num_key_value_heads", None)
    head_dim = getattr(hf_text_cfg, "head_dim", None)
    if (isinstance(orig_heads, int) and isinstance(num_kv_heads, int)
            and isinstance(head_dim, int) and orig_heads > 0
            and num_kv_heads > 0 and head_dim > 0
            and int(padded_heads) > orig_heads
            and orig_heads % num_kv_heads == 0
            and int(padded_heads) % num_kv_heads == 0):
        return (int(orig_heads), int(padded_heads), int(num_kv_heads),
                int(head_dim))
    return None


def _zero_pad_gqa_heads(
    tensor: torch.Tensor,
    *,
    num_kv_heads: int,
    orig_num_heads: int,
    padded_num_heads: int,
    head_dim: int,
    dim: int,
) -> torch.Tensor:
    """Zero-pads query heads per KV group along ``dim`` of ``tensor``."""
    orig_q_per_kv = orig_num_heads // num_kv_heads
    padded_q_per_kv = padded_num_heads // num_kv_heads
    extra_q_per_kv = padded_q_per_kv - orig_q_per_kv
    dim = dim % tensor.ndim
    prefix_shape = tensor.shape[:dim]
    suffix_shape = tensor.shape[dim + 1:]
    grouped = tensor.reshape(
        *prefix_shape,
        num_kv_heads,
        orig_q_per_kv,
        head_dim,
        *suffix_shape,
    )
    pad = torch.zeros(
        (
            *prefix_shape,
            num_kv_heads,
            extra_q_per_kv,
            head_dim,
            *suffix_shape,
        ),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    padded = torch.cat([grouped, pad], dim=dim + 1)
    return padded.reshape(
        *prefix_shape,
        padded_num_heads * head_dim,
        *suffix_shape,
    )


def _pad_qkv_loaded_weight(
    layer: Any,
    loaded_weight: torch.Tensor,
    loaded_shard_id: Optional[str] = None,
    hf_text_cfg: Optional[Any] = None,
) -> torch.Tensor:
    """Zero-pads query heads per KV group in QKVParallelLinear when GQA heads are padded."""
    spec = _get_gqa_padding_spec(hf_text_cfg)
    if spec is None:
        return loaded_weight
    orig_heads, padded_heads, num_kv_heads, head_dim = spec
    total_heads = getattr(layer, "total_num_heads", None)
    if total_heads is None:
        total_heads = getattr(layer, "num_heads", 0)
    total_kv_heads = getattr(layer, "total_num_kv_heads", None)
    if total_kv_heads is None:
        total_kv_heads = getattr(layer, "num_kv_heads", 0)
    layer_head_size = getattr(layer, "head_size", 0)
    if (not isinstance(total_heads, int)
            or not isinstance(total_kv_heads, int)
            or not isinstance(layer_head_size, int)
            or int(total_heads) != padded_heads
            or int(total_kv_heads) != num_kv_heads
            or int(layer_head_size) != head_dim):
        return loaded_weight

    if loaded_shard_id is None:
        orig_q_size = orig_heads * head_dim
        kv_size = num_kv_heads * head_dim
        if loaded_weight.shape[0] == orig_q_size + 2 * kv_size:
            raise ValueError(
                "TPU_PAD_GQA_HEADS=1 does not support fused QKV checkpoints "
                "(loaded_shard_id=None) where Q, K, and V are packed into a "
                "single tensor. Disable TPU_PAD_GQA_HEADS for this model.")
        return loaded_weight

    if loaded_shard_id == "q" and loaded_weight.ndim in (1, 2):
        orig_q_size = orig_heads * head_dim
        if loaded_weight.shape[0] == orig_q_size:
            return _zero_pad_gqa_heads(
                loaded_weight,
                num_kv_heads=num_kv_heads,
                orig_num_heads=orig_heads,
                padded_num_heads=padded_heads,
                head_dim=head_dim,
                dim=0,
            )
    return loaded_weight


def _pad_row_loaded_weight(
    param: torch.Tensor,
    loaded_weight: torch.Tensor,
    hf_text_cfg: Optional[Any] = None,
) -> torch.Tensor:
    """Zero-pads input query heads per KV group in RowParallelLinear when GQA heads are padded."""
    spec = _get_gqa_padding_spec(hf_text_cfg)
    if spec is None:
        return loaded_weight
    orig_heads, padded_heads, num_kv_heads, head_dim = spec
    if (param.ndim == 2 and loaded_weight.ndim == 2
            and loaded_weight.shape[1] == orig_heads * head_dim
            and param.shape[1] == padded_heads * head_dim):
        return _zero_pad_gqa_heads(
            loaded_weight,
            num_kv_heads=num_kv_heads,
            orig_num_heads=orig_heads,
            padded_num_heads=padded_heads,
            head_dim=head_dim,
            dim=1,
        )
    return loaded_weight


@contextlib.contextmanager
def _gqa_head_padding_weight_loaders(
    hf_text_cfg: Optional[Any],
) -> Iterator[None]:
    """Temporarily wraps vLLM QKV/RowParallelLinear weight loaders during weight loading."""
    if _get_gqa_padding_spec(hf_text_cfg) is None:
        yield
        return

    from vllm.model_executor.layers import linear as vllm_linear

    orig_qkv_loader = vllm_linear.QKVParallelLinear.weight_loader
    orig_qkv_loader_v2 = vllm_linear.QKVParallelLinear.weight_loader_v2
    orig_row_loader = vllm_linear.RowParallelLinear.weight_loader
    orig_row_loader_v2 = vllm_linear.RowParallelLinear.weight_loader_v2

    @functools.wraps(orig_qkv_loader)
    def _padded_qkv_weight_loader(
        self: Any,
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
        loaded_shard_id: Optional[str] = None,
    ) -> Any:
        loaded_weight = _pad_qkv_loaded_weight(self, loaded_weight,
                                               loaded_shard_id)
        return orig_qkv_loader(self, param, loaded_weight, loaded_shard_id)

    @functools.wraps(orig_qkv_loader_v2)
    def _padded_qkv_weight_loader_v2(
        self: Any,
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
        loaded_shard_id: Optional[str] = None,
    ) -> Any:
        loaded_weight = _pad_qkv_loaded_weight(self, loaded_weight,
                                               loaded_shard_id)
        return orig_qkv_loader_v2(self, param, loaded_weight, loaded_shard_id)

    @functools.wraps(orig_row_loader)
    def _padded_row_weight_loader(
        self: Any,
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
    ) -> Any:
        loaded_weight = _pad_row_loaded_weight(param, loaded_weight)
        return orig_row_loader(self, param, loaded_weight)

    @functools.wraps(orig_row_loader_v2)
    def _padded_row_weight_loader_v2(
        self: Any,
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
    ) -> Any:
        loaded_weight = _pad_row_loaded_weight(param, loaded_weight)
        return orig_row_loader_v2(self, param, loaded_weight)

    token = _GQA_HEAD_PADDING_HF_TEXT_CONFIG.set(hf_text_cfg)
    try:
        with (
                patch.object(vllm_linear.QKVParallelLinear, "weight_loader",
                             _padded_qkv_weight_loader),
                patch.object(vllm_linear.QKVParallelLinear, "weight_loader_v2",
                             _padded_qkv_weight_loader_v2),
                patch.object(vllm_linear.RowParallelLinear, "weight_loader",
                             _padded_row_weight_loader),
                patch.object(vllm_linear.RowParallelLinear, "weight_loader_v2",
                             _padded_row_weight_loader_v2),
        ):
            yield
    finally:
        _GQA_HEAD_PADDING_HF_TEXT_CONFIG.reset(token)


def _to_row_major(arr: jax.Array, key: str) -> jax.Array:
    """Materializes ``arr`` in row-major layout.

    XLA:TPU picks the layout of a device array from its shape alone. For a
    narrow 2-D table -- the rope ``cos_sin_cache`` ([max_position, 64]), the
    hash-MoE ``hash_indices_table`` ([vocab_size, 6]) -- the minor-most
    dimension would be padded out to a full 128-lane tile, so XLA prefers the
    transposed layout {0,1}, which needs no padding. Consumers of the table
    (the rope kernels and any other custom call, an XLA gather) want the
    default {1,0}, so the compiler inserts a ``copy(t[N,c]{0,1}) -> t[N,c]{1,0}``
    of the whole table into the step function -- on every forward pass.
    Committing the buffer in {1,0} at load time moves that relayout to load
    time; the buffer then pays the lane padding permanently (2x HBM for a
    64-wide f32 table, 21x for a 6-wide one).
    """
    fmt = getattr(arr, "format", None)
    if fmt is None or fmt.layout is None:
        return arr
    row_major = Layout(tuple(range(arr.ndim)))
    if fmt.layout.major_to_minor == row_major.major_to_minor:
        return arr
    out = jax.device_put(arr, Format(row_major, arr.sharding))
    logger.info(
        "Relaid out %s %s from layout %s to %s at load time to avoid a "
        "per-step XLA layout copy", key, arr.shape, fmt.layout.major_to_minor,
        row_major.major_to_minor)
    return out


class _VllmRunner(torch.nn.Module):

    def __init__(self, vllm_model: torch.nn.Module):
        super().__init__()
        self.vllm_model = vllm_model
        has_pooler = is_pooling_model(vllm_model)
        self.pooler = vllm_model.pooler if has_pooler else None

    def forward(self, **kwargs) -> torch.Tensor:
        if "hidden_state" in kwargs:
            return self.compute_logits(kwargs["hidden_state"])
        elif "call_method" in kwargs:
            method_name = kwargs["call_method"]
            call_args = kwargs.get("call_args", tuple())
            call_kwargs = kwargs.get("call_kwargs", {})
            method = getattr(self.vllm_model, method_name)
            return method(*call_args, **call_kwargs)
        else:
            return self.compute_hidden_state(kwargs)

    def compute_hidden_state(self, kwargs: dict) -> torch.Tensor:
        return self.vllm_model(**kwargs)

    def compute_logits(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return self.vllm_model.compute_logits(hidden_state)


class VllmModelWrapper:
    """ Wraps a vLLM Pytorch model and let it run on the JAX engine. """

    rng: PRNGKey
    mesh: Mesh
    model: _VllmRunner

    def __init__(self,
                 vllm_config: VllmConfig,
                 rng: PRNGKey,
                 mesh: Mesh,
                 is_draft_model: bool = False):
        self.vllm_config = vllm_config
        self.rng = rng
        self.mesh = mesh
        self.is_draft_model = is_draft_model
        self._mm_encoder_jit_manager: MMEncoderJITManager | None = None

        self.vllm_config.quant_config = get_tpu_quantization_config(
            self.vllm_config, self.mesh)
        self._apply_pp_patch()

    def _apply_pp_patch(self):
        # patch `get_pp_group` in vLLM to jax's get_pp_group.
        import sys

        import vllm.distributed as vllm_dist
        import vllm.distributed.parallel_state as vllm_ps

        vllm_ps.get_pp_group = jax_get_pp_group
        vllm_dist.get_pp_group = jax_get_pp_group

        for module_name, module in sys.modules.items():
            if module_name.startswith("vllm.model_executor.models"):
                if hasattr(module, "get_pp_group"):
                    setattr(module, "get_pp_group", jax_get_pp_group)

    def load_weights(self,
                     shared_params: Optional[dict[str, jax.Array]] = None):
        loading_start = time.time()
        # Set up to load the model into CPU first.
        # Cache device slice config since device config cannot be deepcopied
        modified_slice_config = False
        if hasattr(
                self.vllm_config.device_config,
                'slice') and self.vllm_config.device_config.slice is not None:
            slice_config = self.vllm_config.device_config.slice
            modified_slice_config = True
            self.vllm_config.device_config.slice = None
        cached_static_forward_context = self.vllm_config.compilation_config.static_forward_context.copy(
        )
        self.vllm_config.compilation_config.static_forward_context.clear()

        cached_static_all_moe_layers = self.vllm_config.compilation_config.static_all_moe_layers.copy(
        )
        self.vllm_config.compilation_config.static_all_moe_layers.clear()

        vllm_config_for_load = copy.deepcopy(self.vllm_config)
        self.vllm_config.compilation_config.static_forward_context.update(
            cached_static_forward_context)
        self.vllm_config.compilation_config.static_all_moe_layers.extend(
            cached_static_all_moe_layers)
        if modified_slice_config:
            self.vllm_config.device_config.slice = slice_config
        assert self.vllm_config.model_config.dtype in TORCH_DTYPE_TO_JAX, "The model_config.dtype must be a PyTorch dtype."
        vllm_config_for_load.device_config.device = "cpu"
        # Remove the dynamically added sharding_config attribute to avoid errors
        # when vLLM's replace() function checks for dataclass fields.
        # This is safe because vllm_config_for_load is only used for model loading
        # which doesn't need sharding_config, and self.vllm_config still has it.
        if hasattr(vllm_config_for_load, 'sharding_config'):
            delattr(vllm_config_for_load, 'sharding_config')
        # Clearing the cached compilation config, otherwise vllm model init will fail

        # When expert parallelism is enabled, vLLM loads weight in sharding
        # aware manner. Since tpu-inference has its own sharding logic, this
        # may casue errors. Therefore, we disable it during weight loading.
        vllm_config_for_load.parallel_config.enable_expert_parallel = False

        use_random_weights = (
            vllm_config_for_load.load_config.load_format == "dummy")
        use_pathways_dummy = (use_random_weights
                              and vllm_envs.VLLM_TPU_USING_PATHWAYS)
        if use_pathways_dummy:
            logger.info("Pathways dummy mode: will generate random weights "
                        "directly on TPU, skipping CPU allocation.")
            vllm_config_for_load.load_config.load_format = "pathways_dummy"
        elif use_random_weights:
            logger.info(
                "Initializing vLLM model with random weights, weight loading skipped."
            )
        # The DummyModelLoader in vLLM calls torch._sync for torch_xla path when
        # it detects the tpu platform, but we don't need it and it causes crash
        # without proper setup.  Not needed for pathways_dummy since it skips
        # DummyModelLoader entirely.
        load_context = patch("torch._sync", return_value=None) if (
            use_random_weights and not use_pathways_dummy) else nullcontext()

        # By default load weights to the CPU device first. If we are running
        # under Pathways, this would cause weights to be loaded on a CPU-only
        # node, so we'll need to remove this context.
        jax_context = jax.default_device(
            local_cpu_devices(jax)
            [0]) if not vllm_envs.VLLM_TPU_USING_PATHWAYS else nullcontext()
        # Load the vLLM model and wrap it into a new model whose forward
        # function can calculate the hidden_state and logits.

        # global_view(): vLLM's Transformers modeling backend otherwise sizes
        # its attention and fused-QKV splits per TP shard, which does not match
        # the global arrays tpu-inference runs on (see transformers_backend).
        model_config_for_load = (
            vllm_config_for_load.speculative_config.draft_model_config
            if self.is_draft_model else vllm_config_for_load.model_config)
        hf_text_cfg_for_load = getattr(model_config_for_load, "hf_text_config",
                                       None)
        with (
                load_context,
                jax_context,
                set_current_vllm_config(self.vllm_config),
                transformers_backend.global_view(),
                _gqa_head_padding_weight_loaders(hf_text_cfg_for_load),
        ):
            vllm_model = vllm_get_model(vllm_config=vllm_config_for_load,
                                        model_config=model_config_for_load)
        lora_manager = None
        if vllm_config_for_load.lora_config is not None:
            # Replace layers in the model with LoRA layers.
            with torchax.default_env():
                # Argument "device" in load_lora_model is used to set the device
                # used in punica wrapper.
                lora_manager, vllm_model = load_lora_model(
                    vllm_model, vllm_config_for_load, device="jax")
            replace_set_lora(vllm_model)

        static_forward_context = vllm_config_for_load.compilation_config.static_forward_context
        if self.is_draft_model:
            for layer in static_forward_context.values():
                if isinstance(layer, AttentionLayerBase):
                    layer.is_draft_layer = True
        self.vllm_config.compilation_config.static_forward_context.update(
            static_forward_context)
        self.vllm_config.compilation_config.static_all_moe_layers.extend(
            vllm_config_for_load.compilation_config.static_all_moe_layers)

        if shared_params:
            assert self.is_draft_model, "Shared params should only be applied to draft model."
            logger.info("Applying weight sharing with target model.")
            for name, param in vllm_model.named_parameters():
                full_name = f"vllm_model.{name}"
                if full_name in shared_params:
                    target_param = shared_params[full_name]
                    if param.shape != target_param.shape:
                        logger.warning(
                            f"Shape mismatch for shared parameter {full_name}: "
                            f"draft {param.shape} vs target {target_param.shape}. "
                            "Skipping sharing.")
                        continue
                    logger.info(f"Sharing parameter: {full_name}")
                    # torch_view creates a torchax tensor sharing memory with the JAX array
                    param.data = torchax.interop.torch_view(target_param)

        if self.vllm_config.speculative_config and self.vllm_config.speculative_config.method == "eagle3" and not self.is_draft_model:
            set_eagle3_aux_hidden_state_layers(
                vllm_model, self.vllm_config.speculative_config)

        self.model = _VllmRunner(vllm_model)
        params_and_buffers = shard_model_to_tpu(self.model, self.mesh)

        # Slice rotary cos_sin_cache buffers to max_model_len to save HBM usage
        # and reduce the per-step overhead of the XLA layout copy. Assumes rope
        # positions are 1-D and bounded by max_model_len (standard text RoPE);
        # MRoPE video positions are structural and can exceed max_model_len, so
        # skip the slice there to avoid an out-of-bounds cos_sin_cache gather.
        slice_rope_cache = envs.SLICE_ROPE_CACHE and \
            not self.vllm_config.model_config.uses_mrope
        max_len = self.vllm_config.model_config.max_model_len
        for key, val in list(params_and_buffers.items()):
            if not key.endswith("rotary_emb.cos_sin_cache"):
                continue
            arr = jax_view(val)
            if slice_rope_cache and arr.shape[0] > max_len:
                arr = arr[:max_len]
                logger.info(
                    "Sliced rope cache %s rows %d -> %d. Assumes "
                    "positions are 1-D and bounded by max_model_len "
                    "(%d); MRoPE (video) can exceed it and is excluded", key,
                    jax_view(val).shape[0], max_len, max_len)
            if envs.ROPE_CACHE_ROW_MAJOR:
                arr = _to_row_major(arr, key)
            params_and_buffers[key] = torch_view(arr)

        if envs.HASH_TABLE_ROW_MAJOR:
            for key, val in list(params_and_buffers.items()):
                if key.endswith("hash_indices_table"):
                    params_and_buffers[key] = torch_view(
                        _to_row_major(jax_view(val), key))

        self._pooler: Pooler | None = self.model.pooler

        if self.vllm_config.model_config.is_multimodal_model:
            # NOTE: It patch mm models to be JITtable within some submodule.
            # Caution: the submodule params_and_buffers would be put into
            # the wrapper directly. params_and_buffers should be sharded to tpu
            # and would not be used in the function args.
            self.model, params_and_buffers = patch_mm_model(
                self.model,
                params_and_buffers,
                jitted_mm_module_keys=envs.JITTED_MM_MODULE_KEYS,
                register_mm_module_custom_pytree_classes=envs.
                REGISTER_MM_MODULE_CUSTOM_PYTREE_CLASSES,
            )

        # NOTE: Apply Qwen3-VL model specific patches
        apply_model_specific_patches(self.model.vllm_model)

        loading_end = time.time()
        total_loading_time = loading_end - loading_start
        # Warning: Please DO NOT remove the below logging line.
        # If you are making changes, inform/reach out to https://github.com/sethiay.
        logger.info(
            f"Total time to load model weights from storage to TPU: {total_loading_time:.2f} seconds."
        )
        # Returning to the jax land, so we need to wrap it into a JaxValue.
        params = jax_view(params_and_buffers)
        self._mm_encoder_jit_manager = maybe_create_mm_encoder_jit_manager(
            vllm_config=self.vllm_config,
            vllm_model=self.model.vllm_model,
            vllm_runner=self.model,
            params_and_buffers=params,
        )
        return params, lora_manager

    def jit_step_func(self):

        def step_fun_impl(
            params_and_buffers,  # This has been wrapped into torchax TorchValue
            kv_caches: List[jax.Array],
            input_ids: jax.Array,
            attn_metadata: AttentionMetadata,
            input_embeds: jax.Array,
            input_positions: jax.Array,
            layer_name_to_kvcache_index: Sequence[Tuple[str, int]],
            lora_metadata,
            intermediate_tensors: JaxIntermediateTensors = None,
            is_first_rank: bool = True,
            is_last_rank: bool = True,
            shared_attention_metadata: SharedAttentionMetadata | None = None,
            *args,
        ) -> Tuple[List[jax.Array], jax.Array, List[jax.Array]] | Tuple[
                List[jax.Array], jax.Array, List[jax.Array], jax.Array]:
            layer_name_to_kvcache_index = dict(layer_name_to_kvcache_index)
            lora_metadata = torch_view(lora_metadata)
            # Pass num_tokens (padded) to set_forward_context. vLLM's
            # set_forward_context requires it whenever the DP-metadata path runs
            # -- which for MoE models is now gated on
            # parallel_config.use_sequence_parallel_moe (enable_expert_parallel +
            # tensor_parallel_size > 1), not just data_parallel_size > 1. Without
            # it, that path asserts `num_tokens is not None`. input_positions is
            # (num_tokens,) or (3, num_tokens) for mRoPE, so shape[-1] is the
            # padded token count.
            num_tokens = input_positions.shape[-1]
            with torchax.default_env(), set_vllm_model_wrapper_context(
                    kv_caches=kv_caches,
                    mesh=self.mesh,
                    layer_name_to_kvcache_index=layer_name_to_kvcache_index,
                    vllm_config=self.vllm_config,
                    shared_attn_metadata=shared_attention_metadata
            ), set_forward_context(attn_metadata=attn_metadata,
                                   vllm_config=self.vllm_config,
                                   num_tokens=num_tokens):
                # We need to wrap args from jax land into TorchValue with
                # torch_view in order to call the Torch function.
                original_lora_metadata = replace_lora_metadata(
                    self.model, lora_metadata, self.vllm_config.lora_config)
                if not is_first_rank:
                    intermediate_tensors = intermediate_tensors.to_torch()
                output_from_torch = torch.func.functional_call(
                    self.model,
                    torch_view(params_and_buffers),
                    kwargs={
                        "input_ids": torch_view(input_ids),
                        "positions": torch_view(input_positions),
                        "intermediate_tensors": intermediate_tensors,
                        "inputs_embeds": torch_view(input_embeds),
                    },
                    tie_weights=False,
                )
                replace_lora_metadata(self.model, original_lora_metadata,
                                      self.vllm_config.lora_config)
                vllm_model_wrapper_context = get_vllm_model_wrapper_context()
                new_kv_caches = vllm_model_wrapper_context.kv_caches

                expert_indices_list = getattr(vllm_model_wrapper_context,
                                              "expert_indices_list", [])

            # Wrap the output(hidden states or intermediate tensor)
            # from torch land into a JaxValue for the jax code to consume.
            aux_hidden_states = []
            if not is_last_rank:
                output = JaxIntermediateTensors.from_torch(output_from_torch)
            else:
                if self.vllm_config.speculative_config and self.vllm_config.speculative_config.method == "eagle3":
                    output, aux_hidden_states = jax_view(output_from_torch)
                else:
                    output = jax_view(output_from_torch)

            if expert_indices_list:
                import jax.numpy as jnp
                expert_indices = jnp.stack(expert_indices_list, axis=0)
                # Replicate across mesh for multi-host device_get().
                expert_indices = jax.lax.with_sharding_constraint(
                    expert_indices, NamedSharding(self.mesh, PartitionSpec()))
            else:
                expert_indices = None
            return new_kv_caches, output, aux_hidden_states, expert_indices

        def draft_step_fun_impl(
            params_and_buffers,
            kv_caches: List[jax.Array],
            input_ids: jax.Array,
            hidden_states: jax.Array,
            attn_metadata: AttentionMetadata,
            layer_name_to_kvcache_index: Sequence[Tuple[str, int]],
            spec_step_idx: int = 0,
        ) -> Tuple[List[jax.Array], jax.Array, List[jax.Array],
                   Optional[jax.Array]]:
            layer_name_to_kvcache_index = dict(layer_name_to_kvcache_index)
            # See step_fun_impl above: vLLM's set_forward_context requires
            # num_tokens for the MoE sequence-parallel DP-metadata path.
            num_tokens = attn_metadata.input_positions.shape[-1]
            with torchax.default_env(), set_vllm_model_wrapper_context(
                    kv_caches=kv_caches,
                    mesh=self.mesh,
                    layer_name_to_kvcache_index=layer_name_to_kvcache_index,
                    vllm_config=self.vllm_config,
            ), set_forward_context(attn_metadata=attn_metadata,
                                   vllm_config=self.vllm_config,
                                   num_tokens=num_tokens):
                kwargs = {
                    "input_ids": torch_view(input_ids),
                    "positions": torch_view(attn_metadata.input_positions),
                    "hidden_states": torch_view(hidden_states),
                    "inputs_embeds": None,
                }
                if self.vllm_config.speculative_config.method == "mtp":
                    kwargs["spec_step_idx"] = spec_step_idx

                output_from_torch = torch.func.functional_call(
                    self.model,
                    torch_view(params_and_buffers),
                    kwargs=kwargs,
                    tie_weights=False,
                )
                vllm_model_wrapper_context = get_vllm_model_wrapper_context()
                new_kv_caches = vllm_model_wrapper_context.kv_caches

            if self.vllm_config.speculative_config.method == "mtp":
                hidden_states = jax_view(output_from_torch)
                hidden_prenorm = hidden_states
            else:
                hidden_states, hidden_prenorm = jax_view(output_from_torch)
            return new_kv_caches, hidden_states, [hidden_prenorm], None

        draft_step_fun = jax.jit(
            draft_step_fun_impl,
            donate_argnames=("kv_caches", ),
            out_shardings=(
                None,  # kv_caches - keep original sharding
                NamedSharding(self.mesh,
                              PartitionSpec(ShardingAxisName.ATTN_DATA, None)),
                None,  # list of aux hidden states
                None,  # expert ids
            ),
            static_argnames=("layer_name_to_kvcache_index", "spec_step_idx"),
        )

        step_fun_jit = partial(
            jax.jit,
            donate_argnames=("kv_caches", ),
            out_shardings=(
                None,  # kv_caches - keep original sharding
                NamedSharding(self.mesh,
                              PartitionSpec(ShardingAxisName.ATTN_DATA, None)),
                None,  # empty list
                None,  # expert ids
            ),
            static_argnames=(
                "layer_name_to_kvcache_index",
                "is_first_rank",
                "is_last_rank",
            ),
        )

        step_fun_no_options = step_fun_jit(step_fun_impl)

        step_fun_with_options = step_fun_jit(
            step_fun_impl,
            compiler_options=get_step_fn_compiler_options(),
        )

        if self.is_draft_model:
            self.step_fn_no_options = draft_step_fun
            return draft_step_fun
        else:
            self.step_fn_no_options = step_fun_no_options
            return step_fun_with_options

    def wrap_precompile_vision_encoder_fn(
        self,
        params: Any,
    ) -> Optional[Any]:
        """Return a precompile function for the vision encoder, or None.

        Registers budget-capture tasks against the existing manager so
        compile_manager can AOT-prime the XLA cache at startup.
        """
        if not self.vllm_config.model_config.is_multimodal_model:
            return None
        if self._mm_encoder_jit_manager is not None:
            return self._mm_encoder_jit_manager.precompile_vision_encoder

        embed_multimodal_fn = self.wrap_embed_multimodal_func()
        return maybe_precompile_vision_encoder_fn(params, embed_multimodal_fn,
                                                  self.model.vllm_model,
                                                  self.vllm_config)

    def wrap_embed_multimodal_func(self):
        if not self.vllm_config.model_config.is_multimodal_model:
            return None

        def embed_multimodal_func_jax(
            params_and_buffers: Any,
            **kwargs,
        ) -> Any:
            call_kwargs = {
                k: jax.tree.map(torch_view, v)
                for k, v in kwargs.items()
            }

            with torchax.default_env():
                output_from_torch = torch.func.functional_call(
                    self.model,
                    torch_view(params_and_buffers),
                    kwargs={
                        "call_method": "embed_multimodal",
                        "call_args": (),
                        "call_kwargs": call_kwargs,
                    },
                    tie_weights=False,
                )

            return jax_view(output_from_torch)

        def embed_multimodal_func_torch(params_and_buffers: Any,
                                        modality: str | None = None,
                                        **kwargs) -> Any:
            # Route to JIT manager when modality is specified and supported.
            # modality=None means the call comes from the precompile path
            # (vision_tower_jit), which should always use the base JAX path.
            if modality is not None:
                mm_jit = self._mm_encoder_jit_manager
                if mm_jit is not None and mm_jit.supports_modality(modality):
                    return mm_jit.execute(kwargs)

            # embed_multimodal_func_jax requires kwargs to be jax.Array such that jit can work
            # Here we move_to_jax, then call (maybe jit'ed) embed_multimodal_func_jax.
            with torchax.default_env(), enable_torch_wrap(False):

                kwargs = maybe_prepare_for_jit(kwargs, self.model.vllm_model)

                def move(v: torch.Tensor) -> torch.Tensor:
                    if not isinstance(v, torch.Tensor):
                        logger.warning(f"Expect torch.Tensor, got {type(v)}")
                        return v
                    return t2j(v, use_dlpack=False)

                # Ensure all tensors are moved into accelerator so the
                # computation with weights can work properly.
                call_kwargs = {
                    k: jax.tree.map(move, v)
                    for k, v in kwargs.items()
                }

                return maybe_jit_embed_multimodal_func(
                    embed_multimodal_func_jax,
                    self.model.vllm_model)(params_and_buffers, **call_kwargs)

        return embed_multimodal_func_torch

    def wrap_embed_input_ids_func(self):
        if not self.vllm_config.model_config.is_multimodal_model:
            return None

        # The function cannot be JITted directly due to its dynamic implementation
        def embed_input_ids_func(
            params_and_buffers: Any,
            input_ids: jax.Array,
            mm_embeds: list[jax.Array] | jax.Array | None = None,
            *,
            is_multimodal: jax.Array | None = None,
        ) -> jax.Array:
            with torchax.default_env():
                if mm_embeds is not None:
                    if isinstance(mm_embeds, list):
                        torch_mm_embeds = [torch_view(x) for x in mm_embeds]
                    else:
                        torch_mm_embeds = torch_view(mm_embeds)
                    call_args = (torch_view(input_ids), torch_mm_embeds)
                else:
                    call_args = (torch_view(input_ids), )

                output_from_torch = torch.func.functional_call(
                    self.model,
                    torch_view(params_and_buffers),
                    kwargs={
                        "call_method": "embed_input_ids",
                        "call_args": call_args,
                        "call_kwargs": {
                            "is_multimodal": torch_view(is_multimodal)
                        } if is_multimodal is not None else {},
                    },
                    tie_weights=False,
                )

                return jax_view(output_from_torch)

        return embed_input_ids_func

    def jit_compute_logits_func(self):

        # TODO: revisit if the sharding below is the best way to shard the
        # output logits.
        @jax.jit(out_shardings=(NamedSharding(
            self.mesh,
            PartitionSpec(ShardingAxisName.MLP_DATA,
                          ShardingAxisName.MLP_TENSOR))))
        def compute_logits_func(
            params_and_buffers: Any,
            hidden_states: jax.Array,
            lora_metadata,
        ) -> jax.Array:
            lora_metadata = torch_view(lora_metadata)
            with torchax.default_env(), set_vllm_model_wrapper_context(
                    kv_caches=None, mesh=self.mesh):
                original_lora_metadata = replace_lora_metadata(
                    self.model, lora_metadata, self.vllm_config.lora_config)
                logits = torch.func.functional_call(
                    self.model,
                    torch_view(params_and_buffers),
                    kwargs={
                        "hidden_state": torch_view(hidden_states),
                    },
                    tie_weights=False,
                )
                replace_lora_metadata(self.model, original_lora_metadata,
                                      self.vllm_config.lora_config)
            return jax_view(logits)

        return compute_logits_func

    def jit_combine_hidden_states_func(self):

        @jax.jit(out_shardings=(NamedSharding(
            self.mesh,
            PartitionSpec(ShardingAxisName.MLP_DATA,
                          ShardingAxisName.MLP_TENSOR))))
        def combine_hidden_states_func(params_and_buffers: Any,
                                       hidden_states: jax.Array) -> jax.Array:
            with torchax.default_env(), set_vllm_model_wrapper_context(
                    kv_caches=None, mesh=self.mesh):
                logits = torch.func.functional_call(
                    self.model,
                    torch_view(params_and_buffers),
                    kwargs={
                        "call_method": "combine_hidden_states",
                        "call_args": (),
                        "call_kwargs": {
                            "hidden_states": torch_view(hidden_states),
                        },
                    },
                )
            return jax_view(logits)

        return combine_hidden_states_func

    def build_pooler_func(self) -> PoolerFunc:

        def compute_pooler_output(
            hidden_states: jax.Array,
            pooling_metadata: PoolingMetadata,
            seq_lens: np.ndarray,
            num_scheduled_tokens: np.ndarray | None = None,
        ) -> PoolerOutput:
            assert self._pooler is not None, "Model does not support pooling"

            # Fallback assignment: for pooling-only models running outside chunked prefill pipelines,
            # we ensure the pooler receives the complete set of hidden states by using seq_lens.
            if num_scheduled_tokens is None:
                num_scheduled_tokens = seq_lens

            torch_states: torch.Tensor = torch_view(hidden_states)
            with torchax.default_env():
                torch_states = torch_states.to('cpu', non_blocking=True)

                # Ensure correct alignment for chunked prefill
                pooling_metadata.build_pooling_cursor(
                    num_scheduled_tokens,
                    torch.tensor(seq_lens),
                    device=torch_states.device,
                )
                outputs: torch.Tensor | list[torch.Tensor] = self._pooler(
                    torch_states,
                    pooling_metadata,
                )

                # DispatchPooler returns a dense [num_reqs, hidden] tensor
                # when all requests share a task (vllm-project/vllm#62940),
                # but ModelRunnerOutput.pooler_output must be a per-request
                # list: the scheduler does `if pooler_outputs` on it.
                if isinstance(outputs, torch.Tensor):
                    outputs = list(outputs.unbind(0))

                return outputs

        return compute_pooler_output


def load_lora_model(model: torch.nn.Module, vllm_config: VllmConfig,
                    device: str) -> torch.nn.Module:
    if not supports_lora(model):
        raise ValueError(
            f"{model.__class__.__name__} does not support LoRA yet.")

    if supports_multimodal(model):
        logger.warning("Regarding multimodal models, vLLM currently "
                       "only supports adding LoRA to language model.")

    # The target_modules list is used by vLLM's LoRA manager to identify
    # which modules in the base model should have LoRA adapters attached.
    # Overriding it here allows targeting custom module paths specified via env var on TPU.
    env_modules = parse_lora_module_path_env()
    if env_modules is not None and vllm_config.lora_config:
        vllm_config.lora_config.target_modules = env_modules
        logger.info(
            f"Overriding vLLM Engine LoRA target_modules with LORA_MODULE_PATH: {env_modules}"
        )

    # Add LoRA Manager to the Model Runner
    lora_manager = TPULRUCacheWorkerLoRAManager(
        vllm_config,
        device,
        model.embedding_modules,
    )
    return lora_manager, lora_manager.create_lora_manager(model, vllm_config)


# The reason why replace the method is that the set_lora and reset_lora need to
# run under torchax env.
def replace_set_lora(model):

    def _tpu_set_lora(
        self,
        index: int,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
    ):
        # Use torch.no_grad() to prevent RuntimeError during leaf variable in-place updates
        with torchax.default_env(), torch.no_grad():
            self._original_set_lora(index, lora_a, lora_b)

    def _tpu_reset_lora(self, index: int):
        with torchax.default_env(), torch.no_grad():
            self._original_reset_lora(index)

    for _, module in model.named_modules():
        if isinstance(module, BaseLayerWithLoRA):
            module._original_set_lora = module.set_lora
            module._original_reset_lora = module.reset_lora
            module.set_lora = _tpu_set_lora.__get__(module, module.__class__)
            module.reset_lora = _tpu_reset_lora.__get__(
                module, module.__class__)
