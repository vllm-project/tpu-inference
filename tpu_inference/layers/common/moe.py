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

from enum import Enum
from typing import TYPE_CHECKING, Tuple, Union

import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from vllm.model_executor.layers.fused_moe import RoutedExperts

from tpu_inference import envs
from tpu_inference.kernels.fused_moe.v1.kernel import fused_ep_moe
from tpu_inference.kernels.fused_moe.v1_sco import \
    fused_ep_moe as fused_ep_moe_sco
from tpu_inference.kernels.fused_moe.v1_sco import (get_dtype_packing,
                                                    sco_is_supported)
from tpu_inference.layers.common import fused_ep_moe_v2, routing_moe
from tpu_inference.layers.common.fused_moe_gmm import fused_moe_func
from tpu_inference.logger import init_logger
from tpu_inference.utils import to_jax_dtype

if TYPE_CHECKING:
    from tpu_inference.layers.common.process_weights.moe_weights import (
        FusedMoEWeights, UnfusedMoEWeights)
    from tpu_inference.layers.jax.moe.moe import JaxMoE, JaxRoutedExperts
else:
    FusedMoEWeights = None
    UnfusedMoEWeights = None
    JaxMoE = None
    JaxRoutedExperts = None

logger = init_logger(__name__)


class MoEBackend(Enum):
    # FUSED_MOE is using the Fused MoE kernel found in tpu-inference/tpu_inference/kernels/fused_moe/v1/kernel.py
    # and is production ready.
    # NOTE: for FusedMOE on the JAX/Flax path, we expect the MoE quant method (e.g. UnquantizedFusedMoEMethod) to
    # create a new `kernel_gating_upproj_E2DF` param that replaces `kernel_gating_EDF` and `kernel_up_proj_EDF`
    # and thus runs the forward pass on the fused weight.  `kernel_down_proj_EFD` is unchanged.
    FUSED_MOE = "fused_moe"

    # GMM_EP is using the GMM kernel found in tpu-inference/tpu_inference/layers/common/fused_moe_gmm.py
    # and is `expert_sharded_gmm` the GMM calls.  Production ready.
    # NOTE: for GMM_EP JAX/Flax path, we expect the MoE quant method (e.g. UnquantizedFusedMoEMethod) to
    # create a new `kernel_gating_upproj_EDF` param that replaces `kernel_gating_EDF` and `kernel_up_proj_EDF`
    # and thus runs the forward pass on the fused weight.  `kernel_down_proj_EFD` is unchanged.
    GMM_EP = "gmm_ep"

    # Same as GMM_EP but uses `tensor_sharded_gmm_*` for the GMM calls and is production ready
    GMM_TP = "gmm_tp"

    # FUSED_EP_MOE_V2 is tokamax's fused expert-parallel kernel (fused_ep_moe_v2), wrapped in
    # tpu-inference/tpu_inference/layers/common/fused_ep_moe_v2.py. Selected by USE_FUSED_EP_MOE_V2.
    # It uses GMM_EP's weight layout (see weights_like); layers it can't run raise an error.
    FUSED_EP_MOE_V2 = "fused_ep_moe_v2"

    # ROUTING_MOE is tokamax's routing_moe kernel, wrapped in
    # tpu-inference/tpu_inference/layers/common/routing_moe.py. Selected by USE_ROUTING_MOE.
    # It uses GMM_EP's weight layout (see weights_like); layers it can't run raise an error.
    ROUTING_MOE = "routing_moe"

    # DENSE_MAT uses a simple dense matmul for the MoE backend,  is intended for testing, and is
    # only used in the JAX path for now
    # NOTE: for DENSE_MAT in the JAX/Flax path, there are no changes for weights for the unfused backends (DENSE_MAT and MEGABLOX_GMM).
    # That is, `kernel_gating_EDF`, `kernel_up_proj_EDF`, and `kernel_down_proj_EFD` are unchanged.
    DENSE_MAT = "dense_mat"
    # Also only used in the JAX path for now
    MEGABLX_GMM = "megablox_gmm"

    @classmethod
    def fused_moe_backends(cls):
        """Returns those backends that use fused weights"""
        return {
            cls.FUSED_MOE, cls.GMM_EP, cls.GMM_TP, cls.FUSED_EP_MOE_V2,
            cls.ROUTING_MOE
        }

    def weights_like(self) -> "MoEBackend":
        """The backend whose weight layout and sharding this one uses."""
        if self in (MoEBackend.FUSED_EP_MOE_V2, MoEBackend.ROUTING_MOE):
            return MoEBackend.GMM_EP
        return self


_SCO_TILE_KEYS = ("bt", "bf", "bd1", "bd2", "btc", "bfc", "bd1c", "bd2c")


def _should_use_sco_kernel(
    mesh: Mesh,
    x: jax.Array,
    weights: FusedMoEWeights,
    layer: Union[RoutedExperts, JaxRoutedExperts, JaxMoE],
    subc_quant_w1_sz: int | None,
    subc_quant_w2_sz: int | None,
    extra_backend_kwargs: dict,
) -> bool:
    """Return True if USE_MOE_EP_SCO_KERNEL can run this layer and shape."""
    if not envs.USE_MOE_EP_SCO_KERNEL:
        return False
    ep_axis_name = extra_backend_kwargs.get("ep_axis_name", "model")
    if len(mesh.shape) != 2 or ep_axis_name not in mesh.axis_names:
        return False
    if any(mesh.shape[axis] != 1 for axis in mesh.axis_names
           if axis != ep_axis_name):
        return False
    ep_size = mesh.shape[ep_axis_name]
    if ep_size <= 0 or x.shape[0] % ep_size != 0:
        return False
    tiles = (tuple(extra_backend_kwargs[k] for k in _SCO_TILE_KEYS) if all(
        extra_backend_kwargs.get(k) is not None
        for k in _SCO_TILE_KEYS) else None)
    return sco_is_supported(
        hidden_size=weights.w13_weight.shape[-2],
        intermediate_size=weights.w2_weight.shape[1],
        num_experts=weights.w2_weight.shape[0],
        top_k=layer.top_k,
        t_packing=get_dtype_packing(x.dtype),
        w_packing=get_dtype_packing(weights.w13_weight.dtype),
        ep_size=ep_size,
        local_num_tokens=x.shape[0] // ep_size,
        tiles=tiles,
        subc_quant_w1_sz=subc_quant_w1_sz,
        subc_quant_w2_sz=subc_quant_w2_sz,
        has_scales=(weights.w13_weight_scale is not None
                    or weights.w2_weight_scale is not None),
        has_bias=(weights.w13_bias is not None or weights.w2_bias is not None),
    )


def moe_apply(
    layer: Union[RoutedExperts, JaxRoutedExperts, JaxMoE],
    x: jax.Array,
    gating_output: Union[jax.Array, Tuple[jax.Array, jax.Array]],
    weights: Union[FusedMoEWeights, UnfusedMoEWeights],
    moe_backend: MoEBackend,
    mesh: Mesh,
    extra_backend_kwargs: dict,
) -> jax.Array:
    extra_backend_kwargs = dict(
        extra_backend_kwargs) if extra_backend_kwargs else {}
    scatter_results = extra_backend_kwargs.pop("scatter_results", False)
    moe_chunk_size = extra_backend_kwargs.pop("moe_chunk_size", 0)
    # When set, the GMM backends skip their tensor-/expert-parallel all-reduce
    # and return per-shard partial sums, so the reduction can be deferred and
    # fused with a later collective (e.g. a shared-expert all-reduce).
    defer_all_reduce = extra_backend_kwargs.pop("defer_all_reduce", False)
    # GMM_EP, ROUTING_MOE and FUSED_EP_MOE_V2: keep the output token-sharded
    # over EXPERT_DATA (sequence-parallel residual stream).
    keep_token_sharding = extra_backend_kwargs.pop("keep_token_sharding",
                                                   False)

    if defer_all_reduce and moe_backend not in {
            MoEBackend.GMM_EP, MoEBackend.GMM_TP
    }:
        raise ValueError(
            "defer_all_reduce can only be True for GMM_EP and GMM_TP backends")

    with jax.named_scope(layer._get_name()):
        activation = layer.activation if isinstance(
            layer.activation, str) else layer.activation.value
        if activation == "silu":
            swiglu_limit = getattr(layer, "swiglu_limit", None)
            if swiglu_limit is not None and swiglu_limit > 0:
                activation = "silu_and_mul_with_clamp"
        match moe_backend:
            case MoEBackend.FUSED_MOE:
                subc_quant_w1_sz = None
                subc_quant_w2_sz = None
                if weights.w13_weight_scale is not None and weights.w2_weight_scale is not None:
                    padded_hidden_size = weights.w13_weight.shape[-2]
                    # NB: w13_weight_scale: (num_experts, 2, hidden_size // subc_quant_w1_sz, 1, intermediate_size)
                    assert padded_hidden_size % weights.w13_weight_scale.shape[
                        2] == 0
                    subc_quant_w1_sz = padded_hidden_size // weights.w13_weight_scale.shape[
                        2]
                    intermediate_size = weights.w13_weight.shape[-1]
                    # NB: w2_weight_scale: (num_experts, intermediate_size // subc_quant_w2_sz, 1, hidden_size)
                    assert intermediate_size % weights.w2_weight_scale.shape[
                        1] == 0
                    subc_quant_w2_sz = intermediate_size // weights.w2_weight_scale.shape[
                        1]

                actual_hidden_size = x.shape[-1]
                padding_size = weights.w13_weight.shape[-2] - actual_hidden_size
                x = jnp.pad(x, ((0, 0), (0, padding_size)))
                use_sco = _should_use_sco_kernel(
                    mesh=mesh,
                    x=x,
                    weights=weights,
                    layer=layer,
                    subc_quant_w1_sz=subc_quant_w1_sz,
                    subc_quant_w2_sz=subc_quant_w2_sz,
                    extra_backend_kwargs=extra_backend_kwargs,
                )
                if envs.USE_MOE_EP_SCO_KERNEL and not use_sco:
                    logger.warning_once(
                        "[MoE]: USE_MOE_EP_SCO_KERNEL enabled but shape/"
                        "hardware is unsupported; falling back to v1 "
                        "fused_ep_moe.")
                moe_fn = fused_ep_moe_sco if use_sco else fused_ep_moe
                output = moe_fn(
                    mesh=mesh,
                    tokens=x,
                    w1=weights.w13_weight,
                    w2=weights.w2_weight,
                    gating_output=gating_output,
                    top_k=layer.top_k,
                    renormalize_topk_logits=layer.renormalize,
                    act_fn=activation,
                    scoring_fn=layer.scoring_func,
                    subc_quant_w1_sz=subc_quant_w1_sz,
                    subc_quant_w2_sz=subc_quant_w2_sz,
                    w1_scale=weights.w13_weight_scale,
                    w2_scale=weights.w2_weight_scale,
                    b1=weights.w13_bias,
                    b2=weights.w2_bias,
                    **extra_backend_kwargs,
                )[:, :actual_hidden_size]
            case MoEBackend.GMM_EP | MoEBackend.GMM_TP:
                # Check if activation_dtype was passed via kwargs or as an environment variable
                activation_dtype = extra_backend_kwargs.get(
                    "activation_dtype", envs.MOE_ALL_GATHER_ACTIVATION_DTYPE)
                all_gather_fp8 = (bool(activation_dtype)
                                  and to_jax_dtype(activation_dtype)
                                  == jnp.float8_e4m3fn)

                output = fused_moe_func(
                    hidden_states=x,
                    w1=weights.w13_weight,
                    w2=weights.w2_weight,
                    w1_scale=weights.w13_weight_scale,
                    w2_scale=weights.w2_weight_scale,
                    w1_bias=weights.w13_bias,
                    w2_bias=weights.w2_bias,
                    gating_output=gating_output,
                    topk=layer.top_k,
                    renormalize=layer.renormalize,
                    mesh=mesh,
                    use_ep=layer.use_ep,
                    activation=activation,
                    scoring_fn=layer.scoring_func,
                    all_gather_fp8=all_gather_fp8,
                    enable_rs_kernel=envs.ENABLE_RS_KERNEL,
                    use_gmm_fused_rs_kernel=envs.USE_GMM_FUSED_RS_KERNEL,
                    onehot_moe_permute_threshold=envs.
                    ONEHOT_MOE_PERMUTE_THRESHOLD,
                    scatter_results=scatter_results,
                    defer_all_reduce=defer_all_reduce,
                    hash_based_topk_indices=extra_backend_kwargs.get(
                        "hash_based_topk_indices", None),
                    expert_score_correction_bias=extra_backend_kwargs.get(
                        "e_score_correction_bias", None),
                    moe_chunk_size=moe_chunk_size,
                    num_valid_tokens=extra_backend_kwargs.get(
                        "num_valid_tokens", None),
                    keep_token_sharding=keep_token_sharding,
                )
            case MoEBackend.FUSED_EP_MOE_V2:
                reason = fused_ep_moe_v2.unsupported_reason(
                    mesh, weights.w13_weight, weights.w2_weight,
                    weights.w13_weight_scale, weights.w2_weight_scale,
                    activation, layer.scoring_func,
                    extra_backend_kwargs.get("hash_based_topk_indices", None))
                if reason is not None:
                    raise ValueError(
                        f"fused_ep_moe_v2 can't run this MoE layer: {reason}. "
                        "Unset USE_FUSED_EP_MOE_V2 to use the GMM EP kernel.")
                # num_valid_tokens is a traced array, so compare it to None
                # rather than testing its truth value.
                for name, ignored in (
                    ("moe_chunk_size", moe_chunk_size > 0),
                    ("num_valid_tokens",
                     extra_backend_kwargs.get("num_valid_tokens") is not None),
                ):
                    if ignored:
                        logger.warning_once(
                            "[MoE]: fused_ep_moe_v2 ignores %s.", name)
                output = fused_ep_moe_v2.fused_ep_moe_v2_func(
                    hidden_states=x,
                    w1=weights.w13_weight,
                    w2=weights.w2_weight,
                    w1_scale=weights.w13_weight_scale,
                    w2_scale=weights.w2_weight_scale,
                    w1_bias=weights.w13_bias,
                    w2_bias=weights.w2_bias,
                    gating_output=gating_output,
                    topk=layer.top_k,
                    renormalize=layer.renormalize,
                    mesh=mesh,
                    scoring_fn=layer.scoring_func,
                    score_bias=extra_backend_kwargs.get(
                        "e_score_correction_bias", None),
                    keep_token_sharding=keep_token_sharding,
                )
            case MoEBackend.ROUTING_MOE:
                reason = routing_moe.unsupported_reason(mesh)
                if reason is not None:
                    raise ValueError(
                        f"routing_moe can't run this MoE layer: {reason}. "
                        "Unset USE_ROUTING_MOE to use the GMM EP kernel.")
                # num_valid_tokens is a traced array, so compare it to None
                # rather than testing its truth value.
                for name, ignored in (
                    ("moe_chunk_size", moe_chunk_size > 0),
                    ("num_valid_tokens",
                     extra_backend_kwargs.get("num_valid_tokens") is not None),
                ):
                    if ignored:
                        logger.warning_once("[MoE]: routing_moe ignores %s.",
                                            name)
                output = routing_moe.routing_moe_func(
                    hidden_states=x,
                    w1=weights.w13_weight,
                    w2=weights.w2_weight,
                    w1_scale=weights.w13_weight_scale,
                    w2_scale=weights.w2_weight_scale,
                    gating_output=gating_output,
                    topk=layer.top_k,
                    renormalize=layer.renormalize,
                    mesh=mesh,
                    activation=activation,
                    scoring_fn=layer.scoring_func,
                    w1_bias=weights.w13_bias,
                    w2_bias=weights.w2_bias,
                    hash_based_topk_indices=extra_backend_kwargs.get(
                        "hash_based_topk_indices", None),
                    expert_score_correction_bias=extra_backend_kwargs.get(
                        "e_score_correction_bias", None),
                    keep_token_sharding=keep_token_sharding,
                )
            case MoEBackend.DENSE_MAT:
                # NOTE: circular import avoidance
                from tpu_inference.layers.jax.moe.dense_moe import \
                    dense_moe_func
                assert isinstance(
                    gating_output,
                    tuple), "Expected the gating output to be a tuple"
                assert len(
                    gating_output
                ) == 2, "Expected the gating output to be have 2 entries: weights and indices"
                return dense_moe_func(
                    weights=weights,
                    x_TD=x,
                    gating_output=gating_output,
                    cast_dtype=layer.dtype,
                    num_local_experts=layer.num_local_experts,
                    apply_expert_weight_before_computation=layer.
                    apply_expert_weight_before_computation,
                    activation_ffw_ted=layer.activation_ffw_ted,
                    activation_ffw_td=layer.activation_ffw_td,
                    hidden_act=layer.hidden_act,
                    mesh=mesh)

            case MoEBackend.MEGABLX_GMM:
                # NOTE: circular import avoidance
                from tpu_inference.layers.jax.moe.sparse_moe import \
                    sparse_moe_func

                return sparse_moe_func(weights=weights,
                                       x_TD=x,
                                       gating_output=gating_output,
                                       layer=layer,
                                       mesh=mesh)

        return output


# TODO(#3041): Inherit from vLLM's FusedMoEMethodBase, so it can take FusedMoeConfig
# as init arg, and unify more logic.
class FusedMoEMethodBase:
    """Base class that prepare TPU specific configs"""

    def __init__(self, moe_backend: MoEBackend, ep_axis_name: str):
        self.extra_backend_kwargs: dict = {
            "moe_chunk_size": envs.VLLM_MOE_CHUNK_SIZE
        }
        if moe_backend == MoEBackend.FUSED_MOE:
            self.extra_backend_kwargs["ep_axis_name"] = ep_axis_name
