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
"""Native JAX compressed-tensors W4A8 linear and fused-MoE quantization methods.

Serves compressed-tensors ``pack-quantized`` checkpoints with symmetric int4
weights (group or channel strategy) and dynamic symmetric 8-bit activations
(FP8 on TPU v6e/v7+ where ``fp8_ops_per_second > 0``, INT8 on TPU v5e where
``int8_ops_per_second > 0``).

Both linear and MoE paths unpack ``weight_packed`` (int32, 8 int4 values per
word biased by +8) to ``jnp.int4`` so HBM holds 0.5 bytes/weight, and execute
through ``tokamax`` ``gmm_v2`` with ``maybe_quantize_lhs=True`` so activation
quantization is fused in VMEM with the int4 matmul.
"""

from typing import Iterable, Optional

import jax
import jax.numpy as jnp
import torch
from flax import nnx
from jax.sharding import PartitionSpec as P

from tpu_inference.layers.common.moe import MoEBackend, moe_apply
from tpu_inference.layers.common.process_weights.moe_weights import (
    FusedMoEWeights, process_moe_weights, shard_moe_weights,
    shard_moe_weights_to_tpu)
from tpu_inference.layers.common.quantization import u32_unpack_i4
from tpu_inference.layers.common.sharding import ShardingAxisName
from tpu_inference.layers.common.utils import cpu_mesh, cpu_mesh_context
from tpu_inference.layers.jax import JaxModule
from tpu_inference.layers.jax.moe.moe import JaxMoE, JaxRoutedExperts
from tpu_inference.layers.jax.quantization import QuantizeMethodBase
from tpu_inference.layers.jax.quantization.wna16 import (
    WNA16LinearMethod, WNA16MergedLinearMethod)
from tpu_inference.logger import init_logger
from tpu_inference.models.jax.utils.weight_utils import \
    jax_array_from_reshaped_torch
from tpu_inference.utils import get_mesh_shape_product

logger = init_logger(__name__)

_PACK_FACTOR = 8  # int4 values per int32 word

W4A8_QUANT_METHOD_SUPPORTED_MOE_BACKENDS = [
    MoEBackend.GMM_EP,
    MoEBackend.GMM_TP,
]

_MOE_PROJ_TO_ATTR_PREFIX = {
    "gate_proj": "w_gate",
    "up_proj": "w_up",
    "down_proj": "w_down",
}

_MOE_TENSOR_SUFFIXES = ("weight_packed", "weight_scale", "weight_shape")


class W4A8LinearMethod(WNA16LinearMethod):
    """Symmetric int4 weight + dynamic 8-bit activation for ``JaxEinsum``.

    Inherits host-side int4 unpacking and 3D ``[num_groups, 1, out]`` scale
    formatting from ``WNA16LinearMethod`` and sets ``maybe_quantize_x = True``
    so ``gmm_v2`` dynamically quantizes activations to FP8 (v6e/v7+) or INT8
    (v5e) for groups at least as wide as the MXU.
    """

    maybe_quantize_x: bool = True


class W4A8MergedLinearMethod(WNA16MergedLinearMethod):
    """Symmetric int4 weight + dynamic 8-bit activation for fused linears."""

    maybe_quantize_x: bool = True


class W4A8FusedMoEMethod(QuantizeMethodBase):
    """Compressed-tensors symmetric int4 W4A8 method for JAX MoE layers.

    Stages per-expert ``weight_packed``, ``weight_scale`` and ``weight_shape``
    on CPU, unpacks to ``jnp.int4`` without expanding to dense bf16 in HBM,
    fuses gate+up into ``w13``, and executes on ``GMM_TP`` / ``GMM_EP`` via
    ``gmm_v2`` (which defaults to ``maybe_quantize_lhs=True`` for dynamic 8-bit
    activation quantization).
    """

    def __init__(self, group_size: Optional[int]):
        self.group_size = group_size
        self.extra_backend_kwargs: dict = {}

    @staticmethod
    def _staging_param_names() -> tuple[str, ...]:
        return tuple(f"{prefix}_{suffix}"
                     for prefix in _MOE_PROJ_TO_ATTR_PREFIX.values()
                     for suffix in _MOE_TENSOR_SUFFIXES)

    def _resolve_group_sizes(self, hidden_size: int,
                             intermediate_size: int) -> tuple[int, int]:
        gs_13 = (hidden_size if (self.group_size is None
                                 or self.group_size <= 0) else self.group_size)
        gs_2 = (intermediate_size if
                (self.group_size is None
                 or self.group_size <= 0) else self.group_size)
        if hidden_size % gs_13:
            raise ValueError(
                f"W4A8 MoE hidden_size ({hidden_size}) is not divisible by "
                f"group_size ({gs_13}).")
        if intermediate_size % gs_2:
            raise ValueError(
                f"W4A8 MoE intermediate_size ({intermediate_size}) is not "
                f"divisible by group_size ({gs_2}).")
        return gs_13, gs_2

    @staticmethod
    def _check_gmm_tp_divisibility(intermediate_size: int, gs_2: int,
                                   tp_size: int) -> None:
        """Reject shapes GMM_TP cannot shard before any expert is loaded.

        GMM_TP shards ``w2`` and its ``[E, F // gs_2, 1, D]`` scale along F
        across ``MLP_TENSOR``, so every shard must hold whole w2 groups.
        Channelwise w2 (a single group) replicates its scale and only needs F
        itself to split evenly.
        """
        if tp_size <= 1:
            return
        if intermediate_size % tp_size:
            raise NotImplementedError(
                f"W4A8 MoE on GMM_TP needs intermediate_size "
                f"({intermediate_size}) divisible by the MLP tensor-parallel "
                f"size ({tp_size}).")
        num_groups = intermediate_size // gs_2
        if num_groups > 1 and num_groups % tp_size:
            raise NotImplementedError(
                f"W4A8 MoE on GMM_TP needs intermediate_size // group_size "
                f"({intermediate_size} // {gs_2} = {num_groups}) divisible by "
                f"the MLP tensor-parallel size ({tp_size}) so each shard of "
                f"down_proj holds whole quantization groups. Use expert "
                f"parallelism (GMM_EP) or a tensor-parallel size that divides "
                f"{num_groups}.")

    def create_weights_jax(self, layer: JaxRoutedExperts | JaxMoE,
                           *weight_args, rngs, **extra_weight_attrs) -> None:
        if layer.moe_backend not in W4A8_QUANT_METHOD_SUPPORTED_MOE_BACKENDS:
            raise NotImplementedError(
                f"Unsupported moe backend: {layer.moe_backend}! Currently "
                f"supported: {W4A8_QUANT_METHOD_SUPPORTED_MOE_BACKENDS}")

        E = layer.num_local_experts
        D = layer.hidden_size
        F = layer.intermediate_size_moe
        gs_13, gs_2 = self._resolve_group_sizes(D, F)
        if layer.moe_backend == MoEBackend.GMM_TP:
            self._check_gmm_tp_divisibility(
                F, gs_2,
                get_mesh_shape_product(layer.mesh,
                                       ShardingAxisName.MLP_TENSOR))
        self._gs_13 = gs_13
        self._gs_2 = gs_2

        for param_name in (
                "kernel_gating_EDF",
                "kernel_up_proj_EDF",
                "kernel_down_proj_EFD",
        ):
            param = getattr(layer, param_name, None)
            assert isinstance(
                param, nnx.Param
            ), f"Expected nnx.Param for {param_name}, got {type(param)}"
            delattr(layer, param_name)

        packed_d = -(-D // _PACK_FACTOR)
        packed_f = -(-F // _PACK_FACTOR)
        specs = [
            ("w_gate_weight_packed", (E, F, packed_d), jnp.int32),
            ("w_gate_weight_scale", (E, F, D // gs_13), jnp.bfloat16),
            ("w_gate_weight_shape", (E, 2), jnp.int32),
            ("w_up_weight_packed", (E, F, packed_d), jnp.int32),
            ("w_up_weight_scale", (E, F, D // gs_13), jnp.bfloat16),
            ("w_up_weight_shape", (E, 2), jnp.int32),
            ("w_down_weight_packed", (E, D, packed_f), jnp.int32),
            ("w_down_weight_scale", (E, D, F // gs_2), jnp.bfloat16),
            ("w_down_weight_shape", (E, 2), jnp.int32),
        ]
        # These staging buffers hold checkpoint-layout tensors (and the 2D
        # weight_shape), not (E, D, F) kernels; the flag tells dummy loaders
        # to split them per expert without transposing.
        for name, shape, dtype in specs:
            param = nnx.Param(jnp.zeros(shape, dtype=dtype),
                              eager_sharding=False,
                              _weights_to_load=[None for _ in range(E)],
                              _staged_in_checkpoint_layout=True)
            param.set_metadata("mesh", cpu_mesh())
            setattr(layer, name, param)

    def load_weights(self, *, layer: JaxRoutedExperts | JaxMoE,
                     original_load_weights_fn,
                     weights: Iterable[tuple[str, torch.Tensor]]) -> set:
        """Stage per-expert compressed-tensors W4A8 tensors on CPU."""
        del original_load_weights_fn
        D = layer.hidden_size
        F = layer.intermediate_size_moe
        expected_shapes = {
            "gate_proj": (F, D),
            "up_proj": (F, D),
            "down_proj": (D, F),
        }

        unexpected = []
        for torch_name, torch_weight in weights:
            rel_name = (torch_name.split(layer.prefix, 1)[-1] if layer.prefix
                        and layer.prefix in torch_name else torch_name)
            parts = rel_name.strip(".").split(".")
            if len(parts) < 3:
                unexpected.append(torch_name)
                continue
            expert_str, proj_name, suffix = parts[-3], parts[-2], parts[-1]
            attr_prefix = _MOE_PROJ_TO_ATTR_PREFIX.get(proj_name)
            if attr_prefix is None or suffix not in _MOE_TENSOR_SUFFIXES:
                unexpected.append(torch_name)
                continue
            expert_id = int(expert_str)
            attr_name = f"{attr_prefix}_{suffix}"
            jax_param = getattr(layer, attr_name)

            if suffix == "weight_packed" and (torch_weight.is_floating_point()
                                              or torch_weight.is_complex()
                                              or torch_weight.dtype
                                              == torch.bool):
                raise TypeError(
                    f"Packed int4 tensor {torch_name} must be an integer "
                    f"dtype, got {torch_weight.dtype}.")

            if suffix == "weight_shape":
                actual = tuple(int(v) for v in torch_weight.tolist())
                expected = expected_shapes[proj_name]
                if actual != expected:
                    raise ValueError(
                        f"{torch_name} is {list(actual)}, expected "
                        f"{list(expected)}.")

            with cpu_mesh_context():
                reshaped = (1, ) + tuple(torch_weight.shape)
                jax_weight = jax_array_from_reshaped_torch(
                    torch_weight,
                    reshape_dims=reshaped,
                    permute_dims=tuple(range(len(reshaped))))
            jax_param._weights_to_load[expert_id] = jax_weight

        if unexpected:
            raise ValueError(
                "W4A8FusedMoEMethod received unexpected checkpoint tensors: "
                f"{unexpected}")

        loaded_names = set()
        for name in self._staging_param_names():
            param = getattr(layer, name)
            if all(w is not None for w in param._weights_to_load):
                loaded_names.add(name)
        return loaded_names

    def process_weights_after_loading(
            self, layer: JaxRoutedExperts | JaxMoE) -> bool:
        if layer.moe_backend not in W4A8_QUANT_METHOD_SUPPORTED_MOE_BACKENDS:
            raise NotImplementedError(
                f"Unsupported moe backend: {layer.moe_backend}! Currently "
                f"supported: {W4A8_QUANT_METHOD_SUPPORTED_MOE_BACKENDS}")

        if any(
                any(w is None for w in getattr(layer, name)._weights_to_load)
                for name in self._staging_param_names()):
            return False

        D = layer.hidden_size
        F = layer.intermediate_size_moe
        w13_interleave = layer.activation == "swigluoai"
        w13_reorder_size = get_mesh_shape_product(layer.mesh,
                                                  ShardingAxisName.MLP_TENSOR)

        with cpu_mesh_context():
            gate_packed = jnp.concatenate(
                layer.w_gate_weight_packed._weights_to_load, axis=0)
            up_packed = jnp.concatenate(
                layer.w_up_weight_packed._weights_to_load, axis=0)
            down_packed = jnp.concatenate(
                layer.w_down_weight_packed._weights_to_load, axis=0)

            s_gate = jnp.concatenate(
                layer.w_gate_weight_scale._weights_to_load, axis=0)
            s_up = jnp.concatenate(layer.w_up_weight_scale._weights_to_load,
                                   axis=0)
            s_down = jnp.concatenate(
                layer.w_down_weight_scale._weights_to_load, axis=0)

            w_gate = u32_unpack_i4(gate_packed)[:, :, :D]
            w_up = u32_unpack_i4(up_packed)[:, :, :D]
            w_down = u32_unpack_i4(down_packed)[:, :, :F]

            w13_weight = jnp.concatenate([w_gate, w_up], axis=1)
            w13_weight_scale = jnp.concatenate([s_gate, s_up], axis=1)

            weights = FusedMoEWeights(
                w13_weight=w13_weight,
                w13_weight_scale=w13_weight_scale,
                w13_bias=None,
                w2_weight=w_down,
                w2_weight_scale=s_down,
                w2_bias=None,
            )
            weights = process_moe_weights(
                weights,
                moe_backend=layer.moe_backend,
                w13_reorder_size=w13_reorder_size,
                w13_interleave=w13_interleave,
            )

            for name in self._staging_param_names():
                delattr(layer, name)

        # Transfer from cpu_mesh onto the TPU mesh before applying final
        # backend layouts and shardings.
        weights = shard_moe_weights_to_tpu(weights,
                                           layer.mesh,
                                           source_mesh=cpu_mesh())
        weights = shard_moe_weights(weights,
                                    moe_backend=layer.moe_backend,
                                    mesh=layer.mesh)

        layer.kernel_gating_upproj_EDF = nnx.Param(weights.w13_weight)
        layer.kernel_gating_upproj_EDF_weight_scale = nnx.Param(
            weights.w13_weight_scale)
        layer.kernel_down_proj_EFD = nnx.Param(weights.w2_weight)
        layer.kernel_down_proj_EFD_weight_scale = nnx.Param(
            weights.w2_weight_scale)
        return True

    def apply_jax(self, layer: JaxModule, x: jax.Array, *,
                  router_logits: jax.Array) -> jax.Array:
        assert isinstance(layer, (JaxMoE, JaxRoutedExperts))
        if layer.moe_backend not in W4A8_QUANT_METHOD_SUPPORTED_MOE_BACKENDS:
            raise NotImplementedError(
                f"Unsupported moe backend: {layer.moe_backend}! Currently "
                f"supported: {W4A8_QUANT_METHOD_SUPPORTED_MOE_BACKENDS}")

        x_TD = jnp.asarray(x, layer.dtype)
        x_TD = jax.lax.with_sharding_constraint(
            x_TD,
            jax.sharding.NamedSharding(layer.mesh,
                                       P(*layer.activation_ffw_td)))

        weights = FusedMoEWeights(
            w13_weight=layer.kernel_gating_upproj_EDF[...],
            w13_weight_scale=layer.kernel_gating_upproj_EDF_weight_scale[...],
            w13_bias=None,
            w2_weight=layer.kernel_down_proj_EFD[...],
            w2_weight_scale=layer.kernel_down_proj_EFD_weight_scale[...],
            w2_bias=None,
        )
        return moe_apply(layer, x_TD, router_logits, weights,
                         layer.moe_backend, layer.mesh,
                         self.extra_backend_kwargs)
