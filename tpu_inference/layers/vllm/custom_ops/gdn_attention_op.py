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

import jax
import jax.numpy as jnp
import torch
# NOTE: we don't specify this in our requirements.txt but it should be coming
# from upstream vLLM
from einops import rearrange
from torchax.interop import jax_view, torch_view
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import \
    QwenGatedDeltaNetAttention

from tpu_inference.core.mamba_prefix_caching import \
    mamba_prefix_caching_enabled
from tpu_inference.layers.common.attention_backend import (
    GDNLinearAttentionBackend, attention_backend_name,
    create_linear_attention_backend)
from tpu_inference.layers.common.gdn_attention import (resolve_gdn_state_slots,
                                                       run_jax_gdn_attention)
from tpu_inference.layers.common.sharding import ShardingAxisName
from tpu_inference.layers.common.utils import (
    reorder_concatenated_tensor_for_sharding, truncate_sharded_tensor)
from tpu_inference.logger import init_logger
from tpu_inference.models.vllm.vllm_model_wrapper_context import \
    get_vllm_model_wrapper_context
from tpu_inference.utils import get_mesh_shape_product

logger = init_logger(__name__)


def gdn_attention_core_tpu(
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    core_attn_out: torch.Tensor | None,
    layer_name: str,
    mesh: jax.sharding.Mesh,
    z: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> torch.Tensor | None:
    """
    This acts as main bridge between PyTorch and JAX for the GDN core attention.
    Uses a robust, token-by-token scan to inherently handle any mix of
    ragged prefill and decode sequences without dynamic shape compilation errors.

    Some key details:
    1. Cache Mapping: We'll read vLLM's  `block_tables` and `query_start_loc`
       and translate them into static index arrays (`req_indices` and `state_indices`).
    2. JAX Scan: We use `jax.lax.scan` to perform a robust, token-by-token loop over
       the flat inputs. This allows us to handle ANY mix of prefill and decode tokens
       in a single compiled XLA graph.
    3. Conditional Updates: The `valid_mask` ensures that padded dummy tokens
       (used to keep the tensor shape static) do not corrupt the recurrent state
       in the cache.
    """
    fc = get_forward_context()
    if isinstance(fc.attn_metadata, dict):
        attn_metadata = fc.attn_metadata.get(
            layer_name, next(iter(fc.attn_metadata.values())))
    else:
        attn_metadata = fc.attn_metadata

    padded_num_reqs = attn_metadata.padded_num_reqs
    request_distribution = attn_metadata.request_distribution
    query_start_loc = attn_metadata.query_start_loc
    seq_lens = attn_metadata.seq_lens

    layer_module = fc.no_compile_layers[layer_name]
    vllm_context = get_vllm_model_wrapper_context()

    n_kq = layer_module.num_k_heads
    n_v = layer_module.num_v_heads
    d_k = layer_module.head_k_dim
    d_v = layer_module.head_v_dim
    kernel_size = layer_module.conv_kernel_size

    j_mixed_qkv = jax_view(mixed_qkv)  # [num_tokens, dim]
    j_b = jax_view(b)
    j_a = jax_view(a)

    j_conv_weight = jax_view(layer_module.conv1d.weight)
    j_conv_bias = jax_view(layer_module.conv1d.bias
                           ) if layer_module.conv1d.bias is not None else None
    j_A_log = jax_view(layer_module.A_log)
    j_dt_bias = jax_view(layer_module.dt_bias)

    # The j_mixed_qkv and j_conv_weight are not in an interleaved layout.
    # E.g. they are in [Q Q | K K | V V] layout. We need [Q K | Q K | Q K] layout.
    # Use reorder_concatenated_tensor_for_sharding to reorder into correct layout
    key_dim = n_kq * d_k
    value_dim = n_v * d_v
    tp_size = get_mesh_shape_product(mesh, ShardingAxisName.ATTN_HEAD)
    dp_size = get_mesh_shape_product(mesh, ShardingAxisName.ATTN_DATA)

    j_mixed_qkv = reorder_concatenated_tensor_for_sharding(
        j_mixed_qkv, [key_dim, key_dim, value_dim], tp_size, -1)
    j_conv_weight = reorder_concatenated_tensor_for_sharding(
        j_conv_weight, [key_dim, key_dim, value_dim], tp_size, 0)

    layer_idx = vllm_context.layer_name_to_kvcache_index[layer_name]
    conv_state, recurrent_state = vllm_context.kv_caches[layer_idx]
    state_len = conv_state.shape[1]
    if state_len > kernel_size - 1:
        conv_state_in = conv_state[:, :kernel_size - 1, :]
    else:
        conv_state_in = conv_state

    padded_num_reqs_per_dp = padded_num_reqs // dp_size

    query_start_loc_sliced = truncate_sharded_tensor(
        query_start_loc, padded_num_reqs_per_dp + 1, dp_size)
    seq_lens_sliced = truncate_sharded_tensor(seq_lens, padded_num_reqs_per_dp,
                                              dp_size)

    cache_config = vllm_context.vllm_config.cache_config
    spec_config = vllm_context.vllm_config.speculative_config
    num_spec_tokens = spec_config.num_speculative_tokens if spec_config else 0
    mamba_block_size = (cache_config.mamba_block_size
                        if mamba_prefix_caching_enabled(cache_config) else 0)
    slots = resolve_gdn_state_slots(
        attn_metadata,
        seq_lens=seq_lens_sliced,
        query_start_loc=query_start_loc_sliced,
        padded_num_reqs_per_dp=padded_num_reqs_per_dp,
        dp_size=dp_size,
        num_local_rows=conv_state.shape[0] // dp_size,
        mamba_block_size=mamba_block_size,
        num_spec_tokens=num_spec_tokens,
    )

    extra_gdn_kwargs = {}
    if z is not None and norm_weight is not None:
        extra_gdn_kwargs["j_z"] = jax_view(z)
        extra_gdn_kwargs["j_norm_weight"] = jax_view(norm_weight)
        extra_gdn_kwargs["norm_eps"] = norm_eps

    linear_attention_backend = layer_module.linear_attention_backend
    (new_conv_state_extracted,
     new_recurrent_state), j_output = run_jax_gdn_attention(
         j_mixed_qkv,
         j_b,
         j_a,
         conv_state_in,
         recurrent_state,
         j_conv_weight,
         j_conv_bias,
         j_A_log,
         j_dt_bias,
         slots.state_indices,
         query_start_loc_sliced,
         request_distribution,
         seq_lens_sliced,
         n_kq,
         n_v,
         d_k,
         d_v,
         kernel_size,
         mesh=mesh,
         conv1d_gdn_kernel=linear_attention_backend.conv1d_gdn_kernel(),
         **slots.kernel_kwargs(),
         **extra_gdn_kwargs,
     )
    if state_len > kernel_size - 1:
        remaining_old_state = conv_state[:, kernel_size - 1:, :]
        new_conv_state = jnp.concatenate(
            [new_conv_state_extracted, remaining_old_state], axis=1)
    else:
        new_conv_state = new_conv_state_extracted

    new_conv_state, new_recurrent_state = slots.apply_boundary_copies(
        new_conv_state, new_recurrent_state, mesh)

    vllm_context.kv_caches[layer_idx] = (new_conv_state, new_recurrent_state)

    if core_attn_out is None:
        return torch_view(j_output)
    j_output_flat = j_output.reshape(core_attn_out.shape)
    core_attn_out.copy_(torch_view(j_output_flat))
    return None


@QwenGatedDeltaNetAttention.register_oot
class VllmGatedDeltaNetAttention(QwenGatedDeltaNetAttention):

    def __init__(self, config, vllm_config, *args, **kwargs) -> None:
        super().__init__(config, vllm_config, *args, **kwargs)
        # The linear attention backend --attention-backend selects, whose
        # kernel gdn_attention_core_tpu runs.
        self.linear_attention_backend = create_linear_attention_backend(
            attention_backend_name(vllm_config))

    def forward(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor | None = None,
    ):
        """
        Implements the exact same logic as in vLLM (https://github.com/vllm-project/vllm/blob/9c81f35/vllm/model_executor/layers/mamba/gdn_linear_attn.py#L508)
        but omits the reshape in Part 3 for z/core_attn_out that is causing an unnecessary all-gather.

        Forward pass with three parts:
        1. Input projection
        2. Core attention (custom op)
        3. Output projection
        """
        vllm_model_wrapper_context = get_vllm_model_wrapper_context()
        mesh = vllm_model_wrapper_context.mesh
        num_tokens = hidden_states.size(0)
        backend = getattr(self, "linear_attention_backend", None)
        norm_weight = getattr(self.norm, "weight", None)
        can_fuse_norm = (
            num_tokens >= 128
            and isinstance(backend, GDNLinearAttentionBackend)
            and getattr(self.norm, "group_size", None) is None
            and getattr(self.norm, "norm_before_gate", False)
            and getattr(self.norm, "activation", "silu") in ("silu", "swish")
            and getattr(norm_weight, "shape", None) == (self.head_v_dim, ))
        # ============================================================
        # Part 1: Input Projection
        # ============================================================
        if hasattr(self, "in_proj_qkv"):
            # LoRA path (Qwen3.5 only): separate in_proj_qkv and in_proj_z
            mixed_qkv, _ = self.in_proj_qkv(hidden_states)
            ba, _ = self.in_proj_ba(hidden_states)
            z, _ = self.in_proj_z(hidden_states)
            if not can_fuse_norm:
                z = z.reshape(z.size(0), -1, self.head_v_dim)
            b, a = ba.chunk(2, dim=-1)
            b = b.contiguous()
            a = a.contiguous()
        else:
            mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
            ba, _ = self.in_proj_ba(hidden_states)

            if self.gqa_interleaved_layout:
                # Qwen3-Next: unpack the interleaved GQA layout
                query, key, value, z, b, a = self.fix_query_key_value_ordering(
                    mixed_qkvz, ba)
                query, key, value = map(
                    lambda x: rearrange(x, "l p d -> l (p d)"),
                    (query, key, value))
                mixed_qkv = torch.cat((query, key, value), dim=-1)
                if can_fuse_norm:
                    z = rearrange(z, "... h d -> ... (h d)")
            else:
                # Qwen3.5: weights are already in [q, k, v, z] and [b, a] order
                qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
                z_size = self.value_dim // self.tp_size
                mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
                if not can_fuse_norm:
                    z = z.reshape(z.size(0), -1, self.head_v_dim)
                b, a = ba.chunk(2, dim=-1)
                b = b.contiguous()
                a = a.contiguous()

        # ============================================================
        # Part 2: Core Attention (Custom Op) & Part 3: Output Projection
        # ============================================================
        if can_fuse_norm:
            core_attn_out = gdn_attention_core_tpu(
                mixed_qkv,
                b,
                a,
                None,
                self.prefix,
                mesh=mesh,
                z=z,
                norm_weight=self.norm.weight,
                norm_eps=self.norm.eps,
            )
        else:
            # Note: we should not use torch.empty here like other attention backends,
            # see discussions in https://github.com/vllm-project/vllm/pull/28182
            core_attn_out = torch.zeros(
                (num_tokens, self.num_v_heads // self.tp_size,
                 self.head_v_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )

            gdn_attention_core_tpu(mixed_qkv,
                                   b,
                                   a,
                                   core_attn_out,
                                   self.prefix,
                                   mesh=mesh)

            core_attn_out = self.norm(core_attn_out, z)
            core_attn_out = rearrange(core_attn_out, "... h d -> ... (h d)")
        if output is not None:
            output[:num_tokens], _ = self.out_proj(core_attn_out)
            return output
        else:
            return self.out_proj(core_attn_out)[0]
