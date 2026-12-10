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

import ctypes
import ctypes.util
import gc
from typing import Optional, Union

import jax
import jax.numpy as jnp
import torch
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from torch.nn.parameter import Parameter
from torchax.interop import jax_view, torch_view
from torchax.ops.mappings import t2j
from vllm.model_executor.layers import linear as vllm_linear
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import (FusedMoEMethodBase,
                                                  RoutedExperts)
from vllm.model_executor.layers.quantization import fp8 as vllm_fp8
from vllm.model_executor.layers.quantization import \
    register_quantization_config
from vllm.model_executor.layers.quantization.base_config import \
    QuantizeMethodBase
from vllm.model_executor.layers.quantization.utils.quant_utils import \
    is_layer_skipped

from tpu_inference import envs
from tpu_inference.layers.common.moe import \
    FusedMoEMethodBase as TpuFusedMoEMethodBase
from tpu_inference.layers.common.process_weights.linear_weights import (
    LinearWeights, process_linear_weights, shard_linear_weights,
    to_parameter_list)
from tpu_inference.layers.common.process_weights.moe_weights import (
    FusedMoEWeights, process_quantized_moe_weights, shard_moe_weights)
from tpu_inference.layers.common.quant_methods import FP8
from tpu_inference.layers.common.quantization import fp8 as common_fp8
from tpu_inference.layers.common.sharding import ShardingAxisName
from tpu_inference.layers.vllm.interface.moe import (
    select_moe_backend_from_fused_moe_config, vllm_moe_apply)
from tpu_inference.layers.vllm.process_weights.cleanup_sharding import \
    _tensor_is_in_cpu
from tpu_inference.layers.vllm.quantization.base import VllmQuantizationMethod
from tpu_inference.layers.vllm.quantization.configs import (
    VllmQuantConfig, VllmQuantLinearConfig)
from tpu_inference.layers.vllm.quantization.unquantized import (
    VllmQuantizedBf16LinearMethod, VllmUnquantizedFusedMoEMethod,
    VllmUnquantizedLinearMethod, _load_weight_for_layer,
    should_quantize_bf16_linear)
from tpu_inference.logger import init_logger

P = PartitionSpec

logger = init_logger(__name__)


# TODO: Use custom op with overriding weight loading class so we will have a better
# and cleaner interface.
def _free_torch_storage(tensor: Optional[torch.Tensor]) -> None:
    """Safely frees the underlying CPU memory storage of a PyTorch tensor.

    Tries `untyped_storage().resize_(0)` first, with fallback to `set_(torch.storage.UntypedStorage())`
    for 0-dim scalars or float8 dtypes that cannot be resized in-place.
    """
    if tensor is None:
        return
    try:
        tensor.untyped_storage().resize_(0)
    except Exception:
        tensor.set_(torch.storage.UntypedStorage())


def _release_host_memory() -> None:
    """Frees CPU host memory and trims malloc arena if incremental FP8 loading is enabled."""
    if not envs.VLLM_INCREMENTAL_FP8_LOADING:
        return
    gc.collect()
    jax.effects_barrier()
    try:
        # Dynamically locate the system standard C library (e.g. libc.so.6 on Linux)
        # to invoke glibc's malloc_trim(0) and return freed CPU pages to the kernel.
        libc_name = ctypes.util.find_library("c")
        if libc_name:
            ctypes.CDLL(libc_name).malloc_trim(0)
    except Exception as e:
        logger.debug(f"[fp8-incremental] malloc_trim failed: {e}")


@register_quantization_config(FP8)
class VllmFp8Config(vllm_fp8.Fp8Config, VllmQuantConfig):

    @classmethod
    def get_name(cls):
        return FP8

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[Union[vllm_linear.LinearMethodBase, QuantizeMethodBase]]:
        match layer:
            case vllm_linear.LinearBase():
                linear_config = self.get_linear_config(layer)
                if is_layer_skipped(
                        prefix=prefix,
                        ignored_layers=self.ignored_layers,
                        fused_mapping=self.packed_modules_mapping,
                ):
                    if should_quantize_bf16_linear(
                            prefix, self.packed_modules_mapping):
                        return VllmQuantizedBf16LinearMethod(linear_config)
                    return VllmUnquantizedLinearMethod(linear_config)
                return VllmFp8LinearMethod(self, linear_config)
            case RoutedExperts():
                if is_layer_skipped(
                        prefix=prefix,
                        ignored_layers=self.ignored_layers,
                        fused_mapping=self.packed_modules_mapping,
                ):
                    return VllmUnquantizedFusedMoEMethod(layer.moe_config)
                if self.is_checkpoint_fp8_serialized:
                    layer.moe_config = self.get_moe_config(layer)
                    return VllmFp8MoEMethod(self, layer, self.mesh)
                else:
                    raise NotImplementedError(
                        "FP8OnelineMoEMethod is not supported.")
            case Attention():
                logger.warning_once("FP8KVCacheMethod is not implemented. "
                                    "Skipping quantization for this layer.")
                return None
            case _:
                return None


class VllmFp8LinearMethod(
        vllm_fp8.Fp8LinearMethod,
        common_fp8.Fp8LinearMethod,
        VllmQuantizationMethod,
):

    # Dynamically register this method to support weight_loader_v2 in vLLM.
    # This avoids hardcoding TPU-specific methods in the upstream vLLM repository.
    if "VllmFp8LinearMethod" not in vllm_linear.WEIGHT_LOADER_V2_SUPPORTED:
        vllm_linear.WEIGHT_LOADER_V2_SUPPORTED.append("VllmFp8LinearMethod")

    def __init__(
        self,
        quant_config: VllmFp8Config,
        linear_config: VllmQuantLinearConfig,
    ):

        # Per https://github.com/vllm-project/vllm/pull/32929,
        # init_fp8_linear_kernel is now called by super().__init__
        # but does not support TPU backends as expected.
        # use_marlin was also changed to be determined via isinstance(self.fp8_linear, MarlinFP8ScaledMMLinearKernel).
        # We need to monkeypatch init_fp8_linear_kernel and explicitly set use_marlin = True
        # in order to bypass using native vLLM's vllm/vllm/model_executor/layers/quantization/utils/quant_utils.py:scaled_quantize.
        vllm_fp8.init_fp8_linear_kernel = lambda *args, **kwargs: None

        # Per https://github.com/vllm-project/vllm/pull/69778,
        # Fp8LinearMethod.create_weights calls expose_input_quant_key(layer, self.fp8_linear)
        # for blockwise FP8, where self.fp8_linear is None on TPU.
        if not getattr(vllm_fp8.expose_input_quant_key, "_tpu_safe_wrapper",
                       False):
            original_expose = vllm_fp8.expose_input_quant_key

            def safe_expose_input_quant_key(layer, kernel):
                if kernel is None:
                    return
                original_expose(layer, kernel)

            safe_expose_input_quant_key._tpu_safe_wrapper = True
            vllm_fp8.expose_input_quant_key = safe_expose_input_quant_key

        super().__init__(quant_config)
        self.use_marlin = True

        self.linear_config = linear_config
        if self.linear_config.enable_quantized_matmul_kernel and not self.linear_config.requant_block_size:
            raise ValueError(
                "You should set REQUANTIZE_BLOCK_SIZE to enable quantized matmul kernel. Please set the value or disable the quantized matmul kernel."
            )
        if not self.linear_config.enable_quantized_matmul_kernel and self.linear_config.requant_block_size:
            raise ValueError(
                "Blockwise quantization is supported by quantized matmul kernel. Please enable quantized_matmul_kernel or unset the quantize block size to trigger XLA per-channel quantization."
            )

    def maybe_process_weights(self, layer: torch.nn.Module, param_name: str,
                              args, kwargs):
        if not envs.VLLM_INCREMENTAL_FP8_LOADING:
            return

        logger.info_once(
            "[fp8-incremental] VLLM_INCREMENTAL_FP8_LOADING is enabled")

        self.maybe_process_linear_weights(
            layer,
            param_name,
            args,
            kwargs,
            self.linear_config.num_proj,
            log_prefix="fp8-incremental",
        )

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        # Per https://github.com/vllm-project/vllm/pull/33892, use_marlin is set again
        # in vllm/model_executor/layers/quantization/fp8.py `create_weights`.
        # The flag is set on whether a specific type of GPU kernel is being used which
        # means it is set to False for TPU.
        # We need to return it back to True here.
        super().create_weights(layer, input_size_per_partition,
                               output_partition_sizes, input_size, output_size,
                               params_dtype, **extra_weight_attrs)
        self.use_marlin = True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if not hasattr(layer, "weight") or not _tensor_is_in_cpu(layer.weight):
            return
        assert isinstance(layer, vllm_linear.LinearBase)

        loading_sharding = NamedSharding(
            self.linear_config.mesh,
            PartitionSpec(*self.linear_config.weight_sharding[::-1]),
        )

        p_weight = layer.weight

        weight = _load_weight_for_layer(layer, "weight", loading_sharding)
        weight = jnp.transpose(weight)
        _free_torch_storage(p_weight)
        delattr(layer, "weight")

        if self.block_quant:
            weight_scale_inv = layer.weight_scale_inv
            # Float8_e8m0fnu (ue8m0) scales cannot be converted via numpy in t2j.
            # TODO: consider get rid of the f32 conversion, to optimize the HBM usage.
            if weight_scale_inv.dtype == torch.float8_e8m0fnu:
                layer.weight_scale_inv = Parameter(weight_scale_inv.to(
                    torch.float32),
                                                   requires_grad=False)
            weight_scale = _load_weight_for_layer(layer, "weight_scale_inv",
                                                  loading_sharding)
            weight_scale = jnp.transpose(weight_scale)
            _free_torch_storage(layer.weight_scale_inv)
            delattr(layer, "weight_scale_inv")
        else:
            weight_scale_tensor = layer.weight_scale
            if weight_scale_tensor.dtype == torch.float8_e8m0fnu:
                layer.weight_scale = Parameter(weight_scale_tensor.to(
                    torch.float32),
                                               requires_grad=False)
            scale_sharding = NamedSharding(self.linear_config.mesh, P(None))
            weight_scale = _load_weight_for_layer(layer, "weight_scale",
                                                  scale_sharding)
            _free_torch_storage(layer.weight_scale)
            delattr(layer, "weight_scale")

        if layer.bias is not None and not layer.skip_bias_add:
            if layer.return_bias:
                logger.warning_once("Bias might return incorrect value.")
            bias = t2j(layer.bias, use_dlpack=False)
            delattr(layer, "bias")
        else:
            bias = None

        if self.block_quant:
            weights = common_fp8.process_blockwise_fp8_linear_weights(
                weight,
                weight_scale,
                bias=bias,
                weight_block_size=tuple(self.weight_block_size),
                requant_block_size=self.linear_config.requant_block_size,
                output_sizes=tuple(self.linear_config.output_sizes),
                requant_weight_dtype=self.linear_config.requant_weight_dtype,
                fuse_matmuls=self.linear_config.fuse_matmuls,
                n_shards=self.linear_config.n_shards,
                enable_kernel=self.linear_config.enable_quantized_matmul_kernel
            )
        else:
            if self.linear_config.fuse_matmuls and weight_scale.ndim == 1:
                # Handle fused scales for non-block quantized weights (e.g. Mistral Small 4).
                # Models might provide a single 1D scale vector for a fused layer
                # (like qkv_proj where there are multiple output partitions).
                # We need to replicate these scales so that `process_linear_weights`
                # can slice them correctly alongside the concatenated weights.
                weight_scale = jnp.concatenate([
                    jnp.full((size, ), s) for size, s in zip(
                        self.linear_config.output_sizes, weight_scale)
                ])

            weights = process_linear_weights(
                LinearWeights(
                    weight=weight,
                    weight_scale=weight_scale,
                    zero_point=None,
                    bias=bias,
                ),
                fused=self.linear_config.fuse_matmuls,
                output_sizes=tuple(self.linear_config.output_sizes),
                reorder_size=self.linear_config.n_shards,
                per_tensor=weight_scale.ndim == 0,
            )

        has_bias = bias is not None
        del weight, weight_scale, bias

        weights = torch_view(
            shard_linear_weights(
                weights,
                mesh=self.linear_config.mesh,
                weight_p_spec=self.linear_config.weight_sharding,
                bias_p_spec=self.linear_config.bias_sharding,
                per_tensor=not self.block_quant,
            ))

        if self.linear_config.fuse_matmuls:
            layer.weight = Parameter(weights.weight, requires_grad=False)
            layer.weight_scale = Parameter(weights.weight_scale,
                                           requires_grad=False)
            if has_bias:
                layer.bias = Parameter(weights.bias, requires_grad=False)
        else:
            layer.weight = to_parameter_list(weights.weight)
            layer.weight_scale = to_parameter_list(weights.weight_scale)
            if has_bias:
                layer.bias = to_parameter_list(weights.bias)

        _release_host_memory()

    def apply(self,
              layer: torch.nn.Module,
              x: torch.Tensor,
              bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        with jax.named_scope(layer._get_name()):
            x_jax = jax_view(x)
            bias_jax = jax_view(
                bias) if bias is not None and not layer.skip_bias_add else None
            if self.linear_config.fuse_matmuls:
                weight_jax = jax_view(layer.weight)
                weight_scale_jax = jax_view(layer.weight_scale)
                out = self._apply_fused(x_jax, weight_jax, weight_scale_jax,
                                        bias_jax)
            else:
                assert isinstance(layer.weight, torch.nn.ParameterList)
                assert isinstance(layer.weight_scale, torch.nn.ParameterList)
                # jax_view cannot handle ParameterList directly, so we explicitly
                # convert them to list of jax.Array.
                weight_and_scale = [
                    (jax_view(w), jax_view(s))
                    for w, s in zip(layer.weight, layer.weight_scale)
                ]
                if bias is not None and not layer.skip_bias_add:
                    assert isinstance(bias, torch.nn.ParameterList)
                    bias_jax = [jax_view(b) for b in bias]
                out = self._apply_split(x_jax,
                                        weight_and_scale,
                                        bias_jax,
                                        mesh=self.linear_config.mesh)
            return torch_view(out)


class VllmFp8MoEMethod(vllm_fp8.Fp8MoEMethod, VllmQuantizationMethod):

    def __init__(self,
                 quant_config: vllm_fp8.Fp8Config,
                 layer: torch.nn.Module,
                 mesh: Mesh,
                 ep_axis_name: str = "model"):
        FusedMoEMethodBase.__init__(self, layer.moe_config)
        self.quant_config = quant_config
        self.weight_block_size = self.quant_config.weight_block_size
        self.block_quant: bool = self.weight_block_size is not None
        self.weight_scale_name = ("weight_scale_inv"
                                  if self.block_quant else "weight_scale")
        self.weight_scale_refine = None
        self.moe_block_shape = self.weight_block_size
        if self.block_quant:
            assert self.weight_block_size is not None
            # activation_key is only consulted for non-"auto" (CUDA) moe_backend.
            self.moe_block_shape, self.weight_scale_refine = (
                vllm_fp8.resolve_fp8_moe_weight_block_shape(
                    self.moe,
                    self.weight_block_size,
                    vllm_fp8.kFp8Dynamic128Sym,
                    self.quant_config.is_checkpoint_fp8_serialized,
                ))

        self.fp8_backend = None
        self.per_act_token_quant = False

        self.mesh = mesh
        self.moe_backend = select_moe_backend_from_fused_moe_config(self.moe)
        TpuFusedMoEMethodBase.__init__(self, self.moe_backend, ep_axis_name)

    @property
    def is_monolithic(self) -> bool:
        return True

    def maybe_process_weights(self, layer: torch.nn.Module, param_name: str,
                              args, kwargs):
        """Check if all weights are loaded for the MoE layer.

        If so, process and shard the weights.
        """
        if not envs.VLLM_INCREMENTAL_FP8_LOADING:
            return

        logger.info_once(
            "[fp8-incremental] VLLM_INCREMENTAL_FP8_LOADING is enabled")

        if not self.block_quant:
            raise NotImplementedError(
                "Incremental loading for non-block FP8 MoE is not supported.")

        expert_id = kwargs.get("expert_id")
        shard_id = kwargs.get("shard_id")
        assert expert_id is not None, "Expecting expert_id argument"
        assert shard_id is not None, "Expecting shard_id argument"

        layer._loaded_weights.add((param_name, expert_id, shard_id))

        # For block-quantized FP8 MoE, each expert has 6 parameter shards:
        # w1_weight, w1_weight_scale_inv, w3_weight, w3_weight_scale_inv,
        # w2_weight, and w2_weight_scale_inv.
        expected_shards = 6 * layer.global_num_experts

        if len(layer._loaded_weights) >= expected_shards:
            logger.debug(
                f"[fp8-incremental] Start sharding weights for MoE layer {type(layer)}"
            )
            self.process_weights_after_loading(layer)
            logger.debug(
                f"[fp8-incremental] Complete sharding weights for MoE layer {type(layer)}"
            )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if not hasattr(layer, "w13_weight") or not _tensor_is_in_cpu(
                layer.w13_weight):
            return
        assert isinstance(layer, RoutedExperts)
        assert not self.moe.has_bias

        ep_sharding = NamedSharding(self.mesh, P(ShardingAxisName.EXPERT))

        # process_quantized_moe_weights below opens by putting each of these
        # four at exactly `ep_sharding`, so building them there in the first
        # place gives the same array without a full-size stop on one device.
        on_host = envs.MOE_STAGE_WEIGHTS_ON_HOST

        w13_weight = _load_weight_for_layer(layer,
                                            "w13_weight",
                                            ep_sharding,
                                            stage_on_host=on_host)
        w2_weight = _load_weight_for_layer(layer,
                                           "w2_weight",
                                           ep_sharding,
                                           stage_on_host=on_host)

        scale_w13_name = f"w13_{self.weight_scale_name}"
        scale_w2_name = f"w2_{self.weight_scale_name}"
        w13_weight_scale = _load_weight_for_layer(layer,
                                                  scale_w13_name,
                                                  ep_sharding,
                                                  stage_on_host=on_host)
        w2_weight_scale = _load_weight_for_layer(layer,
                                                 scale_w2_name,
                                                 ep_sharding,
                                                 stage_on_host=on_host)

        p_w13_scale = getattr(layer, scale_w13_name)
        p_w2_scale = getattr(layer, scale_w2_name)

        input_weights = FusedMoEWeights(
            w13_weight=w13_weight,
            w13_weight_scale=w13_weight_scale,
            w13_bias=None,
            w2_weight=w2_weight,
            w2_weight_scale=w2_weight_scale,
            w2_bias=None,
        )

        weight_block_size = None
        if self.weight_block_size is not None:
            weight_block_size = tuple(self.weight_block_size)

        weights = process_quantized_moe_weights(
            input_weights,
            moe_backend=self.moe_backend,
            mesh=self.mesh,
            activation=layer.activation.value,
            # Convert to tuple so jax jit can hash it
            weight_block_size=weight_block_size,
        )

        # Free CPU memory now that weights have been safely transferred to TPU
        _free_torch_storage(layer.w13_weight)
        _free_torch_storage(layer.w2_weight)
        _free_torch_storage(p_w13_scale)
        _free_torch_storage(p_w2_scale)
        delattr(layer, "w13_weight")
        delattr(layer, "w2_weight")
        delattr(layer, scale_w13_name)
        delattr(layer, scale_w2_name)

        del w13_weight, w2_weight, w13_weight_scale, w2_weight_scale, input_weights

        weights = torch_view(
            shard_moe_weights(weights, self.moe_backend, self.mesh))

        layer.w13_weight = Parameter(weights.w13_weight, requires_grad=False)
        layer.w2_weight = Parameter(weights.w2_weight, requires_grad=False)

        # Use setattr to dynamically assign the correct scale parameter name
        # based on the quantization type. vLLM uses 'weight_scale_inv' for
        # block-quantized scales and 'weight_scale' for per-tensor/per-channel scales.
        setattr(
            layer,
            scale_w13_name,
            Parameter(weights.w13_weight_scale, requires_grad=False),
        )
        setattr(
            layer,
            scale_w2_name,
            Parameter(weights.w2_weight_scale, requires_grad=False),
        )
        _release_host_memory()

    def apply_monolithic(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:

        # Use getattr to retrieve the scales dynamically since the attribute
        # name varies depending on if block quantization is active.
        weights = FusedMoEWeights(
            w13_weight=jax_view(layer.w13_weight),
            w13_weight_scale=jax_view(
                getattr(layer, f"w13_{self.weight_scale_name}")),
            w13_bias=jax_view(layer.w13_bias) if self.moe.has_bias else None,
            w2_weight=jax_view(layer.w2_weight),
            w2_weight_scale=jax_view(
                getattr(layer, f"w2_{self.weight_scale_name}")),
            w2_bias=jax_view(layer.w2_bias) if self.moe.has_bias else None,
        )
        return vllm_moe_apply(layer=layer,
                              weights=weights,
                              quant_method_instance=self,
                              x=x,
                              router_logits=router_logits,
                              input_ids=input_ids)
