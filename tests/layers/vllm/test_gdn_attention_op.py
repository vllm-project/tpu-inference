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

from unittest.mock import MagicMock, patch

import jax
import numpy as np
import pytest
import torch
from jax.sharding import Mesh

from tpu_inference.core.mamba_prefix_caching import set_mamba_prefix_caching
from tpu_inference.layers.vllm.custom_ops.gdn_attention_op import \
    VllmGatedDeltaNetAttention
from tpu_inference.models.vllm.vllm_model_wrapper_context import \
    set_vllm_model_wrapper_context


@pytest.fixture
def mesh():
    """Provides a mock 1D JAX mesh for testing."""
    devices = np.array(jax.local_devices())[0:1]
    if not devices.any():
        devices = np.array([jax.devices("cpu")[0]])
    return Mesh(devices.reshape((-1, 1, 1)), ("data", "attn_dp", "model"))


class TestVllmGatedDeltaNetAttention:

    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.gdn_attention_core_tpu"
    )
    def test_forward_cuda_lora(self, mock_gdn_attention_core_tpu, mesh):
        attn = VllmGatedDeltaNetAttention.__new__(VllmGatedDeltaNetAttention)
        attn.head_v_dim = 16
        attn.num_v_heads = 4
        attn.tp_size = 1
        attn.prefix = "test_layer"

        # Mocks for LoRA path (uses in_proj_qkv and in_proj_z)
        attn.in_proj_qkv = MagicMock()
        attn.in_proj_z = MagicMock()
        attn.in_proj_ba = MagicMock()
        attn.norm = MagicMock()
        attn.out_proj = MagicMock()

        num_tokens = 2
        hidden_states = torch.randn(num_tokens, 64)
        output = torch.zeros(5, 64)

        attn.in_proj_qkv.return_value = (torch.randn(num_tokens, 96), None)
        attn.in_proj_z.return_value = (torch.randn(num_tokens, 64), None)
        attn.in_proj_ba.return_value = (torch.randn(num_tokens, 32), None)

        norm_out = torch.randn(num_tokens, 4, 16)
        attn.norm.return_value = norm_out
        attn.out_proj.return_value = (torch.ones(num_tokens, 64) * 5, None)

        with set_vllm_model_wrapper_context(kv_caches=[],
                                            mesh=mesh,
                                            layer_name_to_kvcache_index={}):
            attn.forward(hidden_states, output)

        attn.in_proj_qkv.assert_called_once_with(hidden_states)
        attn.in_proj_z.assert_called_once_with(hidden_states)
        attn.in_proj_ba.assert_called_once_with(hidden_states)

        assert mock_gdn_attention_core_tpu.call_count == 1
        core_args = mock_gdn_attention_core_tpu.call_args[0]
        core_kwargs = mock_gdn_attention_core_tpu.call_args[1]

        assert core_args[0].shape == (num_tokens, 96)  # mixed_qkv
        assert core_args[1].shape == (num_tokens, 16)  # b
        assert core_args[2].shape == (num_tokens, 16)  # a
        assert core_args[3].shape == (num_tokens, 4, 16)  # core_attn_out
        assert core_args[3].dtype == hidden_states.dtype
        assert core_args[4] == "test_layer"
        assert core_kwargs["mesh"] == mesh

        attn.norm.assert_called_once()
        # Verify z was correctly reshaped: [num_tokens, -1, head_v_dim]
        assert attn.norm.call_args[0][1].shape == (num_tokens, 4, 16)

        attn.out_proj.assert_called_once()
        # Verify reshaped output from norm went to out_proj
        assert attn.out_proj.call_args[0][0].shape == (num_tokens, 64)

        # Check that output buffer was updated only up to num_tokens
        assert torch.all(output[:num_tokens] == 5)
        assert torch.all(output[num_tokens:] == 0)

    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.gdn_attention_core_tpu"
    )
    def test_forward_cuda_non_lora_no_gqa(self, mock_gdn_attention_core_tpu,
                                          mesh):
        attn = VllmGatedDeltaNetAttention.__new__(VllmGatedDeltaNetAttention)
        attn.head_v_dim = 16
        attn.num_v_heads = 4
        attn.tp_size = 1
        attn.prefix = "test_layer"
        attn.gqa_interleaved_layout = False
        attn.key_dim = 32
        attn.value_dim = 64

        # Mocks for non-LoRA no GQA path
        attn.in_proj_qkvz = MagicMock()
        attn.in_proj_ba = MagicMock()
        attn.norm = MagicMock()
        attn.out_proj = MagicMock()

        num_tokens = 2
        hidden_states = torch.randn(num_tokens, 64)
        output = torch.zeros(5, 64)

        qkv_size = (attn.key_dim * 2 + attn.value_dim) // attn.tp_size  # 128
        z_size = attn.value_dim // attn.tp_size  # 64
        mixed_qkvz = torch.randn(num_tokens, qkv_size + z_size)

        attn.in_proj_qkvz.return_value = (mixed_qkvz, None)
        attn.in_proj_ba.return_value = (torch.randn(num_tokens, 32), None)

        norm_out = torch.randn(num_tokens, 4, 16)
        attn.norm.return_value = norm_out
        attn.out_proj.return_value = (torch.ones(num_tokens, 64) * 5, None)

        with set_vllm_model_wrapper_context(kv_caches=[],
                                            mesh=mesh,
                                            layer_name_to_kvcache_index={}):
            attn.forward(hidden_states, output)

        attn.in_proj_qkvz.assert_called_once_with(hidden_states)
        attn.in_proj_ba.assert_called_once_with(hidden_states)

        assert mock_gdn_attention_core_tpu.call_count == 1
        core_args = mock_gdn_attention_core_tpu.call_args[0]
        core_kwargs = mock_gdn_attention_core_tpu.call_args[1]

        # mixed_qkv should be separated accurately
        assert core_args[0].shape == (num_tokens, 128)
        assert core_args[1].shape == (num_tokens, 16)
        assert core_args[2].shape == (num_tokens, 16)
        assert core_args[3].shape == (num_tokens, 4, 16)
        assert core_args[4] == "test_layer"
        assert core_kwargs["mesh"] == mesh

        attn.norm.assert_called_once()
        # Verify z was split and reshaped correctly
        assert attn.norm.call_args[0][1].shape == (num_tokens, 4, 16)

        attn.out_proj.assert_called_once()
        assert attn.out_proj.call_args[0][0].shape == (num_tokens, 64)

        assert torch.all(output[:num_tokens] == 5)
        assert torch.all(output[num_tokens:] == 0)

    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.gdn_attention_core_tpu"
    )
    def test_forward_cuda_non_lora_gqa(self, mock_gdn_attention_core_tpu,
                                       mesh):
        attn = VllmGatedDeltaNetAttention.__new__(VllmGatedDeltaNetAttention)
        attn.head_v_dim = 16
        attn.num_v_heads = 4
        attn.tp_size = 1
        attn.prefix = "test_layer"
        attn.gqa_interleaved_layout = True

        # Mocks for non-LoRA GQA path
        attn.in_proj_qkvz = MagicMock()
        attn.in_proj_ba = MagicMock()
        attn.fix_query_key_value_ordering = MagicMock()
        attn.norm = MagicMock()
        attn.out_proj = MagicMock()

        num_tokens = 2
        hidden_states = torch.randn(num_tokens, 64)
        output = torch.zeros(5, 64)

        attn.in_proj_qkvz.return_value = (torch.randn(num_tokens, 192), None)
        attn.in_proj_ba.return_value = (torch.randn(num_tokens, 32), None)

        query = torch.randn(num_tokens, 4, 8)
        key = torch.randn(num_tokens, 4, 8)
        value = torch.randn(num_tokens, 4, 8)
        z = torch.randn(num_tokens, 4, 16)
        b = torch.randn(num_tokens, 16)
        a = torch.randn(num_tokens, 16)

        attn.fix_query_key_value_ordering.return_value = (query, key, value, z,
                                                          b, a)

        norm_out = torch.randn(num_tokens, 4, 16)
        attn.norm.return_value = norm_out
        attn.out_proj.return_value = (torch.ones(num_tokens, 64) * 5, None)

        with set_vllm_model_wrapper_context(kv_caches=[],
                                            mesh=mesh,
                                            layer_name_to_kvcache_index={}):
            attn.forward(hidden_states, output)

        attn.in_proj_qkvz.assert_called_once_with(hidden_states)
        attn.in_proj_ba.assert_called_once_with(hidden_states)
        attn.fix_query_key_value_ordering.assert_called_once()

        assert mock_gdn_attention_core_tpu.call_count == 1
        core_args = mock_gdn_attention_core_tpu.call_args[0]
        core_kwargs = mock_gdn_attention_core_tpu.call_args[1]

        # mixed_qkv should be cat of rearranged query, key, value
        # rearranged from "l p d -> l (p d)", e.g. 2x(4*8) = 2x32 -> cat into 2x96
        assert core_args[0].shape == (num_tokens, 96)
        assert core_args[1].shape == (num_tokens, 16)
        assert core_args[2].shape == (num_tokens, 16)
        assert core_args[3].shape == (num_tokens, 4, 16)
        assert core_args[4] == "test_layer"
        assert core_kwargs["mesh"] == mesh

        attn.norm.assert_called_once()
        # Verify unpacked z is natively used
        assert attn.norm.call_args[0][1].shape == (num_tokens, 4, 16)

        attn.out_proj.assert_called_once()
        assert attn.out_proj.call_args[0][0].shape == (num_tokens, 64)

        assert torch.all(output[:num_tokens] == 5)
        assert torch.all(output[num_tokens:] == 0)

    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.torch_view",
        side_effect=lambda t: torch.as_tensor(np.array(t)),
    )
    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.jax_view",
        side_effect=lambda t: jax.numpy.array(t.detach().cpu().numpy())
        if isinstance(t, torch.Tensor) else t,
    )
    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.run_jax_gdn_attention"
    )
    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.get_forward_context"
    )
    def test_gdn_attention_core_tpu_align_mode(self, mock_get_fc, mock_run_jax,
                                               mock_jax_v, mock_torch_v, mesh):
        from tpu_inference.layers.common.attention_metadata import \
            AttentionMetadata
        from tpu_inference.layers.vllm.custom_ops.gdn_attention_op import \
            gdn_attention_core_tpu

        layer_name = "test_layer"
        num_tokens = 4
        n_kq = 2
        n_v = 4
        d_k = 16
        d_v = 16
        kernel_size = 4
        mamba_block_size = 16

        # Layer mock
        layer_module = MagicMock()
        layer_module.num_k_heads = n_kq
        layer_module.num_v_heads = n_v
        layer_module.head_k_dim = d_k
        layer_module.head_v_dim = d_v
        layer_module.conv_kernel_size = kernel_size
        layer_module.conv1d.weight = torch.randn((n_kq * d_k) * 2 + n_v * d_v,
                                                 1, kernel_size)
        layer_module.conv1d.bias = None
        layer_module.A_log = torch.randn(n_v)
        layer_module.dt_bias = torch.randn(n_v)
        set_mamba_prefix_caching(layer_module.cache_config, True)
        layer_module.cache_config.mamba_block_size = mamba_block_size

        # AttentionMetadata: 2 requests
        # Request 0: computed 16 tokens, scheduled 16 tokens -> crosses from block 0 to block 1
        # Request 1: computed 0 tokens, scheduled 16 tokens -> first block 0
        block_tables = jax.numpy.array([[10, 11], [20, 21]],
                                       dtype=jax.numpy.int32)
        seq_lens = jax.numpy.array([32, 16], dtype=jax.numpy.int32)
        query_start_loc = jax.numpy.array([0, 16, 32], dtype=jax.numpy.int32)
        request_distribution = jax.numpy.array([0, 2, 2],
                                               dtype=jax.numpy.int32)

        attn_metadata = AttentionMetadata(
            input_positions=jax.numpy.zeros(32, dtype=jax.numpy.int32),
            block_tables=block_tables,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
            padded_num_reqs=2,
        )

        fc = MagicMock()
        fc.attn_metadata = {layer_name: attn_metadata}
        fc.no_compile_layers = {layer_name: layer_module}
        mock_get_fc.return_value = fc

        # KV cache tensors
        conv_dim = (n_kq * d_k) * 2 + n_v * d_v
        conv_state = jax.numpy.zeros((30, kernel_size - 1, conv_dim))
        recurrent_state = jax.numpy.zeros((30, n_v, d_k, d_v))

        mock_run_jax.return_value = (
            (conv_state[:2], recurrent_state[:2]),
            jax.numpy.zeros((num_tokens, n_v * d_v)),
        )

        mixed_qkv = torch.randn(num_tokens, conv_dim)
        b = torch.randn(num_tokens, n_v)
        a = torch.randn(num_tokens, n_v)
        core_attn_out = torch.zeros(num_tokens, n_v, d_v)

        vllm_config = MagicMock()
        set_mamba_prefix_caching(vllm_config.cache_config, True)
        vllm_config.cache_config.block_size = mamba_block_size
        vllm_config.cache_config.mamba_block_size = mamba_block_size
        vllm_config.speculative_config = None

        with set_vllm_model_wrapper_context(
                kv_caches=[(conv_state, recurrent_state)],
                mesh=mesh,
                layer_name_to_kvcache_index={layer_name: 0},
                vllm_config=vllm_config,
        ):
            gdn_attention_core_tpu(mixed_qkv, b, a, core_attn_out, layer_name,
                                   mesh)

        assert mock_run_jax.call_count == 1
        call_kwargs = mock_run_jax.call_args[1]
        call_args = mock_run_jax.call_args[0]

        # state_indices (write slots) should be [11, 20]
        # read_state_indices (read slots) should be [10, 20]
        actual_state_indices = call_args[9]  # 10th positional arg
        actual_read_state_indices = call_kwargs["read_state_indices"]

        np.testing.assert_array_equal(np.array(actual_state_indices), [11, 20])
        np.testing.assert_array_equal(np.array(actual_read_state_indices),
                                      [10, 20])

    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.torch_view",
        side_effect=lambda t: torch.as_tensor(np.array(t)),
    )
    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.jax_view",
        side_effect=lambda t: jax.numpy.array(t.detach().cpu().numpy())
        if isinstance(t, torch.Tensor) else t,
    )
    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.run_jax_gdn_attention"
    )
    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.get_forward_context"
    )
    def test_gdn_attention_core_tpu_non_align_mode(self, mock_get_fc,
                                                   mock_run_jax, mock_jax_v,
                                                   mock_torch_v, mesh):
        from tpu_inference.layers.common.attention_metadata import (
            AttentionMetadata, MambaMetadata)
        from tpu_inference.layers.vllm.custom_ops.gdn_attention_op import \
            gdn_attention_core_tpu

        layer_name = "test_layer"
        num_tokens = 4
        n_kq = 2
        n_v = 4
        d_k = 16
        d_v = 16
        kernel_size = 4

        # Layer mock (mamba_cache_mode is none)
        layer_module = MagicMock()
        layer_module.num_k_heads = n_kq
        layer_module.num_v_heads = n_v
        layer_module.head_k_dim = d_k
        layer_module.head_v_dim = d_v
        layer_module.conv_kernel_size = kernel_size
        layer_module.conv1d.weight = torch.randn((n_kq * d_k) * 2 + n_v * d_v,
                                                 1, kernel_size)
        layer_module.conv1d.bias = None
        layer_module.A_log = torch.randn(n_v)
        layer_module.dt_bias = torch.randn(n_v)
        set_mamba_prefix_caching(layer_module.cache_config, False)

        # AttentionMetadata: compact slot pool indices
        mamba_state_indices = jax.numpy.array([3, 7], dtype=jax.numpy.int32)
        seq_lens = jax.numpy.array([32, 16], dtype=jax.numpy.int32)
        query_start_loc = jax.numpy.array([0, 16, 32], dtype=jax.numpy.int32)
        request_distribution = jax.numpy.array([0, 2, 2],
                                               dtype=jax.numpy.int32)

        attn_metadata = AttentionMetadata(
            input_positions=jax.numpy.zeros(32, dtype=jax.numpy.int32),
            block_tables=None,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
            mamba=MambaMetadata(state_indices=mamba_state_indices),
            padded_num_reqs=2,
        )

        fc = MagicMock()
        fc.attn_metadata = {layer_name: attn_metadata}
        fc.no_compile_layers = {layer_name: layer_module}
        mock_get_fc.return_value = fc

        # KV cache tensors
        conv_dim = (n_kq * d_k) * 2 + n_v * d_v
        conv_state = jax.numpy.zeros((30, kernel_size - 1, conv_dim))
        recurrent_state = jax.numpy.zeros((30, n_v, d_k, d_v))

        mock_run_jax.return_value = (
            (conv_state[:2], recurrent_state[:2]),
            jax.numpy.zeros((num_tokens, n_v * d_v)),
        )

        mixed_qkv = torch.randn(num_tokens, conv_dim)
        b = torch.randn(num_tokens, n_v)
        a = torch.randn(num_tokens, n_v)
        core_attn_out = torch.zeros(num_tokens, n_v, d_v)

        vllm_config = MagicMock()
        set_mamba_prefix_caching(vllm_config.cache_config, False)
        vllm_config.speculative_config = None

        with set_vllm_model_wrapper_context(
                kv_caches=[(conv_state, recurrent_state)],
                mesh=mesh,
                layer_name_to_kvcache_index={layer_name: 0},
                vllm_config=vllm_config,
        ):
            gdn_attention_core_tpu(mixed_qkv, b, a, core_attn_out, layer_name,
                                   mesh)

        assert mock_run_jax.call_count == 1
        call_kwargs = mock_run_jax.call_args[1]
        call_args = mock_run_jax.call_args[0]

        # state_indices and read_state_indices should both be [3, 7]
        actual_state_indices = call_args[9]  # 10th positional arg
        actual_read_state_indices = call_kwargs["read_state_indices"]

        np.testing.assert_array_equal(np.array(actual_state_indices), [3, 7])
        np.testing.assert_array_equal(np.array(actual_read_state_indices),
                                      [3, 7])
        assert "read_offsets" not in call_kwargs
        assert "num_spec_tokens" not in call_kwargs

    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.torch_view",
        side_effect=lambda x: torch.from_numpy(np.array(x)),
    )
    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.jax_view",
        side_effect=lambda x: jax.numpy.array(x.detach().numpy())
        if isinstance(x, torch.Tensor) else x,
    )
    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.run_jax_gdn_attention"
    )
    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.get_forward_context"
    )
    def test_gdn_attention_core_tpu_spec_decode_forwards_read_offsets(
            self, mock_get_fc, mock_run_jax, mock_jax_v, mock_torch_v, mesh):
        from tpu_inference.layers.common.attention_metadata import (
            AttentionMetadata, MambaMetadata)
        from tpu_inference.layers.vllm.custom_ops.gdn_attention_op import \
            gdn_attention_core_tpu

        layer_name = "test_layer"
        num_tokens = 8
        n_kq = 2
        n_v = 4
        d_k = 16
        d_v = 16
        kernel_size = 4

        layer_module = MagicMock()
        layer_module.num_k_heads = n_kq
        layer_module.num_v_heads = n_v
        layer_module.head_k_dim = d_k
        layer_module.head_v_dim = d_v
        layer_module.conv_kernel_size = kernel_size
        layer_module.conv1d.weight = torch.randn((n_kq * d_k) * 2 + n_v * d_v,
                                                 1, kernel_size)
        layer_module.conv1d.bias = None
        layer_module.A_log = torch.randn(n_v)
        layer_module.dt_bias = torch.randn(n_v)
        set_mamba_prefix_caching(layer_module.cache_config, False)

        mamba_state_indices = jax.numpy.array([4, 8], dtype=jax.numpy.int32)
        read_offsets = jax.numpy.array([2, 1], dtype=jax.numpy.int32)
        seq_lens = jax.numpy.array([12, 10], dtype=jax.numpy.int32)
        query_start_loc = jax.numpy.array([0, 4, 8], dtype=jax.numpy.int32)
        request_distribution = jax.numpy.array([2, 2, 2],
                                               dtype=jax.numpy.int32)

        attn_metadata = AttentionMetadata(
            input_positions=jax.numpy.zeros(num_tokens, dtype=jax.numpy.int32),
            block_tables=None,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
            mamba=MambaMetadata(state_indices=mamba_state_indices,
                                read_offsets=read_offsets),
            padded_num_reqs=2,
        )

        fc = MagicMock()
        fc.attn_metadata = {layer_name: attn_metadata}
        fc.no_compile_layers = {layer_name: layer_module}
        mock_get_fc.return_value = fc

        conv_dim = (n_kq * d_k) * 2 + n_v * d_v
        conv_state = jax.numpy.zeros((30, kernel_size - 1, conv_dim))
        recurrent_state = jax.numpy.zeros((30, n_v, d_k, d_v))
        mock_run_jax.return_value = (
            (conv_state[:2], recurrent_state[:2]),
            jax.numpy.zeros((num_tokens, n_v * d_v)),
        )

        mixed_qkv = torch.randn(num_tokens, conv_dim)
        b = torch.randn(num_tokens, n_v)
        a = torch.randn(num_tokens, n_v)
        core_attn_out = torch.zeros(num_tokens, n_v, d_v)

        vllm_config = MagicMock()
        set_mamba_prefix_caching(vllm_config.cache_config, False)
        vllm_config.speculative_config.num_speculative_tokens = 3

        with set_vllm_model_wrapper_context(
                kv_caches=[(conv_state, recurrent_state)],
                mesh=mesh,
                layer_name_to_kvcache_index={layer_name: 0},
                vllm_config=vllm_config,
        ):
            gdn_attention_core_tpu(mixed_qkv, b, a, core_attn_out, layer_name,
                                   mesh)

        assert mock_run_jax.call_count == 1
        call_kwargs = mock_run_jax.call_args[1]
        np.testing.assert_array_equal(
            np.array(call_kwargs["read_state_indices"]), [6, 9])
        np.testing.assert_array_equal(np.array(call_kwargs["read_offsets"]),
                                      [0, 0])
        assert call_kwargs["num_spec_tokens"] == 3

    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.torch_view",
        side_effect=lambda t: torch.as_tensor(np.array(t)),
    )
    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.jax_view",
        side_effect=lambda t: jax.numpy.array(t.detach().cpu().numpy())
        if isinstance(t, torch.Tensor) else t,
    )
    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.run_jax_gdn_attention"
    )
    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.get_forward_context"
    )
    def test_gdn_attention_core_tpu_align_mode_with_spec_decode(
            self, mock_get_fc, mock_run_jax, mock_jax_v, mock_torch_v, mesh):
        """Align mode + spec decode checkpoints verify windows into scratch
        slots and copies block-boundary states into the scheduler's mamba
        blocks after the kernel runs."""
        from tpu_inference.layers.common.attention_metadata import (
            MAMBA_READ_OFFSET_FROM_BLOCK_TABLE, AttentionMetadata,
            MambaMetadata)
        from tpu_inference.layers.vllm.custom_ops.gdn_attention_op import \
            gdn_attention_core_tpu

        layer_name = "test_layer"
        num_tokens = 8
        n_kq, n_v, d_k, d_v, kernel_size = 2, 4, 16, 16, 4
        conv_dim = (n_kq * d_k) * 2 + n_v * d_v

        layer_module = MagicMock()
        layer_module.num_k_heads = n_kq
        layer_module.num_v_heads = n_v
        layer_module.head_k_dim = d_k
        layer_module.head_v_dim = d_v
        layer_module.conv_kernel_size = kernel_size
        layer_module.conv1d.weight = torch.randn(conv_dim, 1, kernel_size)
        layer_module.conv1d.bias = None
        layer_module.A_log = torch.randn(n_v)
        layer_module.dt_bias = torch.randn(n_v)

        # 2 verify windows of 4 tokens (1 target + 3 drafts):
        #   req 0: computed 14 -> seq_len 18, crosses block 0 boundary (16) at
        #          window position 1 (scratch slot 20 + 1 = 21 -> block id 3),
        #          resumes from scratch checkpoint 20 + 2 = 22.
        #   req 1: computed 16 -> seq_len 20, resumes from block 0 (id 5) via
        #          MAMBA_READ_OFFSET_FROM_BLOCK_TABLE, does not cross block 1
        #          boundary (32).
        attn_metadata = AttentionMetadata(
            input_positions=jax.numpy.zeros(num_tokens, dtype=jax.numpy.int32),
            block_tables=jax.numpy.array([[3, 4], [5, 6]],
                                         dtype=jax.numpy.int32),
            seq_lens=jax.numpy.array([18, 20], dtype=jax.numpy.int32),
            query_start_loc=jax.numpy.array([0, 4, 8], dtype=jax.numpy.int32),
            request_distribution=jax.numpy.array([2, 2, 2],
                                                 dtype=jax.numpy.int32),
            mamba=MambaMetadata(
                state_indices=jax.numpy.array([20, 24], dtype=jax.numpy.int32),
                read_offsets=jax.numpy.array(
                    [2, MAMBA_READ_OFFSET_FROM_BLOCK_TABLE],
                    dtype=jax.numpy.int32),
            ),
            padded_num_reqs=2,
        )

        fc = MagicMock()
        fc.attn_metadata = {layer_name: attn_metadata}
        fc.no_compile_layers = {layer_name: layer_module}
        mock_get_fc.return_value = fc

        conv_state = jax.numpy.zeros((30, kernel_size - 1, conv_dim))
        recurrent_state = jax.numpy.zeros((30, n_v, d_k, d_v))
        # Kernel writes checkpoints into scratch slots; put distinctive values
        # at req 0's boundary checkpoint (slot 21) and req 1's scratch group
        # (slots 24..27) so we verify req 0's boundary lands in block 3 while
        # req 1's blocks remain untouched.
        kernel_conv = conv_state.at[21].set(7.0).at[24:28].set(11.0)
        kernel_rec = recurrent_state.at[21].set(9.0).at[24:28].set(13.0)
        mock_run_jax.return_value = (
            (kernel_conv, kernel_rec),
            jax.numpy.zeros((num_tokens, n_v * d_v)),
        )

        vllm_config = MagicMock()
        set_mamba_prefix_caching(vllm_config.cache_config, True)
        vllm_config.cache_config.mamba_block_size = 16
        vllm_config.speculative_config.num_speculative_tokens = 3

        kv_caches = [(conv_state, recurrent_state)]
        with set_vllm_model_wrapper_context(
                kv_caches=kv_caches,
                mesh=mesh,
                layer_name_to_kvcache_index={layer_name: 0},
                vllm_config=vllm_config,
        ):
            gdn_attention_core_tpu(torch.randn(num_tokens, conv_dim),
                                   torch.randn(num_tokens, n_v),
                                   torch.randn(num_tokens, n_v),
                                   torch.zeros(num_tokens, n_v, d_v),
                                   layer_name, mesh)

        call_args, call_kwargs = mock_run_jax.call_args
        np.testing.assert_array_equal(np.asarray(call_args[9]), [20, 24])
        np.testing.assert_array_equal(
            np.asarray(call_kwargs["read_state_indices"]), [22, 5])
        np.testing.assert_array_equal(np.asarray(call_kwargs["read_offsets"]),
                                      [0, 0])
        assert call_kwargs["num_spec_tokens"] == 3

        updated_conv, updated_rec = kv_caches[0]
        assert np.all(np.asarray(updated_conv[3]) == 7.0)
        assert np.all(np.asarray(updated_rec[3]) == 9.0)
        assert np.all(np.asarray(updated_conv[4]) == 0.0)
        assert np.all(np.asarray(updated_rec[4]) == 0.0)
        assert np.all(np.asarray(updated_conv[5:7]) == 0.0)
        assert np.all(np.asarray(updated_rec[5:7]) == 0.0)

    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.torch_view",
        side_effect=lambda t: torch.as_tensor(np.array(t)),
    )
    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.jax_view",
        side_effect=lambda t: jax.numpy.array(t.detach().cpu().numpy())
        if isinstance(t, torch.Tensor) else t,
    )
    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.run_jax_gdn_attention"
    )
    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.get_forward_context"
    )
    def test_gdn_attention_core_tpu_align_spec_padded_conv_state_boundary_copy(
            self, mock_get_fc, mock_run_jax, mock_jax_v, mock_torch_v, mesh):
        """When conv_state has padded width (state_len > kernel_size - 1),
        boundary copy runs after re-concatenating the trailing slice."""
        from tpu_inference.layers.common.attention_metadata import (
            AttentionMetadata, MambaMetadata)
        from tpu_inference.layers.vllm.custom_ops.gdn_attention_op import \
            gdn_attention_core_tpu

        layer_name = "test_layer"
        num_tokens = 4
        n_kq, n_v, d_k, d_v, kernel_size = 2, 4, 16, 16, 4
        conv_dim = (n_kq * d_k) * 2 + n_v * d_v
        padded_state_len = kernel_size + 1  # > kernel_size - 1

        layer_module = MagicMock()
        layer_module.num_k_heads = n_kq
        layer_module.num_v_heads = n_v
        layer_module.head_k_dim = d_k
        layer_module.head_v_dim = d_v
        layer_module.conv_kernel_size = kernel_size
        layer_module.conv1d.weight = torch.randn(conv_dim, 1, kernel_size)
        layer_module.conv1d.bias = None
        layer_module.A_log = torch.randn(n_v)
        layer_module.dt_bias = torch.randn(n_v)

        attn_metadata = AttentionMetadata(
            input_positions=jax.numpy.zeros(num_tokens, dtype=jax.numpy.int32),
            block_tables=jax.numpy.array([[3, 4]], dtype=jax.numpy.int32),
            seq_lens=jax.numpy.array([18], dtype=jax.numpy.int32),
            query_start_loc=jax.numpy.array([0, 4], dtype=jax.numpy.int32),
            request_distribution=jax.numpy.array([1, 1, 1],
                                                 dtype=jax.numpy.int32),
            mamba=MambaMetadata(
                state_indices=jax.numpy.array([20], dtype=jax.numpy.int32),
                read_offsets=jax.numpy.array([2], dtype=jax.numpy.int32),
            ),
            padded_num_reqs=1,
        )

        fc = MagicMock()
        fc.attn_metadata = {layer_name: attn_metadata}
        fc.no_compile_layers = {layer_name: layer_module}
        mock_get_fc.return_value = fc

        conv_state = jax.numpy.zeros((30, padded_state_len, conv_dim))
        conv_state = conv_state.at[21, kernel_size - 1:, :].set(3.0)
        recurrent_state = jax.numpy.zeros((30, n_v, d_k, d_v))
        kernel_conv = jax.numpy.zeros(
            (30, kernel_size - 1, conv_dim)).at[21].set(7.0)
        kernel_rec = recurrent_state.at[21].set(9.0)
        mock_run_jax.return_value = (
            (kernel_conv, kernel_rec),
            jax.numpy.zeros((num_tokens, n_v * d_v)),
        )

        vllm_config = MagicMock()
        set_mamba_prefix_caching(vllm_config.cache_config, True)
        vllm_config.cache_config.mamba_block_size = 16
        vllm_config.speculative_config.num_speculative_tokens = 3

        kv_caches = [(conv_state, recurrent_state)]
        with set_vllm_model_wrapper_context(
                kv_caches=kv_caches,
                mesh=mesh,
                layer_name_to_kvcache_index={layer_name: 0},
                vllm_config=vllm_config,
        ):
            gdn_attention_core_tpu(torch.randn(num_tokens, conv_dim),
                                   torch.randn(num_tokens, n_v),
                                   torch.randn(num_tokens, n_v),
                                   torch.zeros(num_tokens, n_v, d_v),
                                   layer_name, mesh)

        updated_conv, updated_rec = kv_caches[0]
        assert updated_conv.shape == (30, padded_state_len, conv_dim)
        assert np.all(np.asarray(updated_conv[3, :kernel_size - 1]) == 7.0)
        assert np.all(np.asarray(updated_conv[3, kernel_size - 1:]) == 3.0)
        assert np.all(np.asarray(updated_rec[3]) == 9.0)

    @pytest.mark.parametrize(
        "enabled,use_gdn_backend,dim_first,expect_4d_fp32",
        [
            (True, True, False, True),
            (False, True, False, False),
            (True, False, False, False),
            (True, True, True, False),
        ],
    )
    def test_fp32_4d_conv_state_shape_and_dtype(self, enabled, use_gdn_backend,
                                                dim_first, expect_4d_fp32):
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import \
            QwenGatedDeltaNetAttention

        import tpu_inference.envs as envs
        from tpu_inference.layers.common.attention_backend import \
            GDNLinearAttentionBackend

        attn = VllmGatedDeltaNetAttention.__new__(VllmGatedDeltaNetAttention)
        attn.linear_attention_backend = (GDNLinearAttentionBackend()
                                         if use_gdn_backend else MagicMock())

        with (
                patch.object(QwenGatedDeltaNetAttention,
                             "get_state_shape",
                             return_value=((3, 64), (8, 16, 16))),
                patch.object(QwenGatedDeltaNetAttention,
                             "get_state_dtype",
                             return_value=(torch.bfloat16, torch.float32)),
                patch.object(envs, "GDN_FP32_4D_CONV_STATE", enabled),
                patch(
                    "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.is_conv_state_dim_first",
                    return_value=dim_first),
        ):
            conv_shape, _ = attn.get_state_shape()
            conv_dtype, _ = attn.get_state_dtype()

        assert conv_shape == ((3, 1, 64) if expect_4d_fp32 else (3, 64))
        assert conv_dtype == (torch.float32
                              if expect_4d_fp32 else torch.bfloat16)

    def test_kv_cache_manager_conv_state_sharding(self, mesh):
        import jax.numpy as jnp
        from jax.sharding import PartitionSpec
        from vllm.config import set_current_vllm_config
        from vllm.v1.kv_cache_interface import (KVCacheConfig,
                                                KVCacheGroupSpec,
                                                KVCacheTensor, MambaSpec)

        from tpu_inference.layers.common.sharding import ShardingAxisName
        from tpu_inference.runner.kv_cache_manager import KVCacheManager

        for conv_shape, conv_dtype, expected_spec in (
            (
                (3, 1, 64),
                torch.float32,
                PartitionSpec(
                    ShardingAxisName.ATTN_DATA,
                    None,
                    None,
                    ShardingAxisName.ATTN_HEAD,
                ),
            ),
            (
                (3, 64),
                torch.bfloat16,
                PartitionSpec(
                    ShardingAxisName.ATTN_DATA,
                    None,
                    ShardingAxisName.ATTN_HEAD,
                ),
            ),
        ):
            runner = MagicMock()
            runner.mesh = mesh
            runner.model_config.use_mla = False
            runner.model_config.architectures = ["Qwen3_5MoeForCausalLM"]
            runner.vllm_config.model_config = runner.model_config
            runner.vllm_config.kv_transfer_config = None
            runner.vllm_config.speculative_config = None
            runner.vllm_config.offload_config.uva.cpu_offload_gb = 0
            runner.cache_config.block_size = 16
            runner.cache_config.num_gpu_blocks_override = None
            runner.cache_config.mamba_cache_mode = "none"
            runner.max_num_reqs = 4
            runner.kv_caches = []
            runner.layer_name_to_kvcache_index = {}

            mgr = KVCacheManager(runner)
            mgr._mamba_num_blocks = 5
            spec = MambaSpec(
                shapes=(conv_shape, (4, 8, 8)),
                dtypes=(conv_dtype, torch.float32),
                block_size=16,
            )
            page_bytes = spec.page_size_bytes
            kv_cfg = KVCacheConfig(
                num_blocks=8,
                kv_cache_tensors=[
                    KVCacheTensor(
                        size=8 * page_bytes,
                        layers=["layer.0"],
                        layer_stride=8 * page_bytes,
                        block_stride=page_bytes,
                    )
                ],
                kv_cache_groups=[KVCacheGroupSpec(["layer.0"], spec)],
            )
            with (
                    set_current_vllm_config(runner.vllm_config),
                    patch(
                        "tpu_inference.runner.kv_cache_manager.utils.hbm_usage_gb",
                        return_value=[(0.0, 0.0)],
                    ),
            ):
                mgr.initialize_kv_cache(kv_cfg)
            conv_arr, ssm_arr = runner.kv_caches[0]
            assert conv_arr.shape == (5, *conv_shape)
            assert conv_arr.dtype == (jnp.float32 if conv_dtype
                                      == torch.float32 else jnp.bfloat16)
            assert conv_arr.sharding.spec == expected_spec
            assert ssm_arr.shape == (5, 4, 8, 8)

    def test_run_jax_gdn_attention_and_copy_slots_4d_conv_state(self):
        import jax.numpy as jnp
        from jax.sharding import PartitionSpec

        from tpu_inference.layers.common.gdn_attention import (
            copy_gdn_state_slots, run_jax_gdn_attention)
        from tpu_inference.layers.common.sharding import (MESH_AXIS_NAMES,
                                                          ShardingAxisName)

        devices = np.array([jax.devices()[0]]).reshape(
            (1, ) * len(MESH_AXIS_NAMES))
        full_mesh = Mesh(devices, MESH_AXIS_NAMES)
        expected_spec = PartitionSpec(
            ShardingAxisName.ATTN_DATA,
            None,
            None,
            ShardingAxisName.ATTN_HEAD,
        )

        n_kq, n_v, d_k, d_v, kernel_size = 2, 4, 16, 16, 4
        conv_dim = (n_kq * d_k) * 2 + n_v * d_v
        num_blocks, num_tokens = 6, 4

        conv_state = jnp.zeros((num_blocks, kernel_size - 1, 1, conv_dim),
                               dtype=jnp.float32)
        recurrent_state = jnp.zeros((num_blocks, n_v, d_k, d_v),
                                    dtype=jnp.float32)

        def stub_kernel(qkv, b, a, c_state, r_state, *args, **kwargs):
            assert c_state.shape == (num_blocks, kernel_size - 1, 1, conv_dim)
            assert c_state.dtype == jnp.float32
            return ((c_state.at[2].set(5.0), r_state.at[2].set(9.0)),
                    jnp.ones((qkv.shape[0], n_v * d_v), dtype=qkv.dtype))

        (new_conv, new_rec), out = run_jax_gdn_attention(
            j_mixed_qkv=jnp.zeros((num_tokens, conv_dim), dtype=jnp.bfloat16),
            j_b=jnp.zeros((num_tokens, n_v), dtype=jnp.bfloat16),
            j_a=jnp.zeros((num_tokens, n_v), dtype=jnp.bfloat16),
            conv_state=conv_state,
            recurrent_state=recurrent_state,
            j_conv_weight=jnp.zeros((conv_dim, 1, kernel_size),
                                    dtype=jnp.bfloat16),
            j_conv_bias=None,
            j_A_log=jnp.zeros((n_v, ), dtype=jnp.float32),
            j_dt_bias=jnp.zeros((n_v, ), dtype=jnp.float32),
            state_indices=jnp.array([1, 2], dtype=jnp.int32),
            query_start_loc=jnp.array([0, 2, 4], dtype=jnp.int32),
            distribution=jnp.array([0, 2, 2], dtype=jnp.int32),
            seq_lens=jnp.array([2, 2], dtype=jnp.int32),
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            mesh=full_mesh,
            conv1d_gdn_kernel=stub_kernel,
        )
        assert new_conv.shape == (num_blocks, kernel_size - 1, 1, conv_dim)
        assert new_conv.dtype == jnp.float32
        assert new_conv.sharding.spec == expected_spec
        assert np.all(np.asarray(new_conv[2]) == 5.0)
        assert out.shape == (num_tokens, n_v * d_v)

        copied_conv, copied_rec = copy_gdn_state_slots(
            new_conv,
            new_rec,
            src=jnp.array([2, 1], dtype=jnp.int32),
            dst=jnp.array([4, 5], dtype=jnp.int32),
            mask=jnp.array([True, False]),
            mesh=full_mesh,
        )
        assert copied_conv.shape == (num_blocks, kernel_size - 1, 1, conv_dim)
        assert copied_conv.dtype == jnp.float32
        assert copied_conv.sharding.spec == expected_spec
        assert np.all(np.asarray(copied_conv[4]) == 5.0)
        assert np.all(np.asarray(copied_rec[4]) == 9.0)
        assert np.all(np.asarray(copied_conv[5]) == 0.0)
        assert np.all(np.asarray(copied_rec[5]) == 0.0)

    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.torch_view",
        side_effect=lambda t: torch.as_tensor(np.array(t)),
    )
    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.jax_view",
        side_effect=lambda t: jax.numpy.array(t.detach().cpu().numpy())
        if isinstance(t, torch.Tensor) else t,
    )
    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.run_jax_gdn_attention"
    )
    @patch(
        "tpu_inference.layers.vllm.custom_ops.gdn_attention_op.get_forward_context"
    )
    def test_gdn_attention_core_tpu_padded_4d_conv_state_boundary_copy(
            self, mock_get_fc, mock_run_jax, mock_jax_v, mock_torch_v, mesh):
        """Padded 4D float32 conv_state slices, re-concatenates, and copies
        boundary checkpoints without dropping the extra dimension."""
        from tpu_inference.layers.common.attention_metadata import (
            AttentionMetadata, MambaMetadata)
        from tpu_inference.layers.vllm.custom_ops.gdn_attention_op import \
            gdn_attention_core_tpu

        layer_name = "test_layer"
        num_tokens = 4
        n_kq, n_v, d_k, d_v, kernel_size = 2, 4, 16, 16, 4
        conv_dim = (n_kq * d_k) * 2 + n_v * d_v
        padded_state_len = kernel_size + 1  # > kernel_size - 1

        layer_module = MagicMock()
        layer_module.num_k_heads = n_kq
        layer_module.num_v_heads = n_v
        layer_module.head_k_dim = d_k
        layer_module.head_v_dim = d_v
        layer_module.conv_kernel_size = kernel_size
        layer_module.conv1d.weight = torch.randn(conv_dim, 1, kernel_size)
        layer_module.conv1d.bias = None
        layer_module.A_log = torch.randn(n_v)
        layer_module.dt_bias = torch.randn(n_v)

        attn_metadata = AttentionMetadata(
            input_positions=jax.numpy.zeros(num_tokens, dtype=jax.numpy.int32),
            block_tables=jax.numpy.array([[3, 4]], dtype=jax.numpy.int32),
            seq_lens=jax.numpy.array([18], dtype=jax.numpy.int32),
            query_start_loc=jax.numpy.array([0, 4], dtype=jax.numpy.int32),
            request_distribution=jax.numpy.array([1, 1, 1],
                                                 dtype=jax.numpy.int32),
            mamba=MambaMetadata(
                state_indices=jax.numpy.array([20], dtype=jax.numpy.int32),
                read_offsets=jax.numpy.array([2], dtype=jax.numpy.int32),
            ),
            padded_num_reqs=1,
        )

        fc = MagicMock()
        fc.attn_metadata = {layer_name: attn_metadata}
        fc.no_compile_layers = {layer_name: layer_module}
        mock_get_fc.return_value = fc

        conv_state = jax.numpy.zeros((30, padded_state_len, 1, conv_dim),
                                     dtype=jax.numpy.float32)
        conv_state = conv_state.at[21, kernel_size - 1:, :, :].set(3.0)
        recurrent_state = jax.numpy.zeros((30, n_v, d_k, d_v),
                                          dtype=jax.numpy.float32)
        kernel_conv = jax.numpy.zeros((30, kernel_size - 1, 1, conv_dim),
                                      dtype=jax.numpy.float32).at[21].set(7.0)
        kernel_rec = recurrent_state.at[21].set(9.0)
        mock_run_jax.return_value = (
            (kernel_conv, kernel_rec),
            jax.numpy.zeros((num_tokens, n_v * d_v)),
        )

        vllm_config = MagicMock()
        set_mamba_prefix_caching(vllm_config.cache_config, True)
        vllm_config.cache_config.mamba_block_size = 16
        vllm_config.speculative_config.num_speculative_tokens = 3

        kv_caches = [(conv_state, recurrent_state)]
        with set_vllm_model_wrapper_context(
                kv_caches=kv_caches,
                mesh=mesh,
                layer_name_to_kvcache_index={layer_name: 0},
                vllm_config=vllm_config,
        ):
            gdn_attention_core_tpu(torch.randn(num_tokens, conv_dim),
                                   torch.randn(num_tokens, n_v),
                                   torch.randn(num_tokens, n_v),
                                   torch.zeros(num_tokens, n_v, d_v),
                                   layer_name, mesh)

        passed_conv_in = mock_run_jax.call_args[0][3]
        assert passed_conv_in.shape == (30, kernel_size - 1, 1, conv_dim)
        assert passed_conv_in.dtype == jax.numpy.float32

        updated_conv, updated_rec = kv_caches[0]
        assert updated_conv.shape == (30, padded_state_len, 1, conv_dim)
        assert updated_conv.dtype == jax.numpy.float32
        assert np.all(np.asarray(updated_conv[3, :kernel_size - 1]) == 7.0)
        assert np.all(np.asarray(updated_conv[3, kernel_size - 1:]) == 3.0)
        assert np.all(np.asarray(updated_rec[3]) == 9.0)

    def test_tokamax_fused_conv1d_gdn_donates_4d_fp32_conv_state(self):
        import functools

        import jax.numpy as jnp
        from jax.experimental.pallas import tpu as pltpu

        from tpu_inference.layers.common.attention_backend import \
            GDNLinearAttentionBackend

        chip = getattr(pltpu.ChipVersion, "TPU_7X", pltpu.ChipVersion.TPU_V6E)
        tpu_info = pltpu.get_tpu_info_for_chip(chip, 1)
        n_kq, n_v, d_k, d_v, kernel_size = 2, 4, 128, 128, 4
        dim = n_kq * d_k * 2 + n_v * d_v
        batch_size = 4
        num_seqs = 4
        num_blocks = 8

        qkv = jax.ShapeDtypeStruct((batch_size, dim), jnp.bfloat16)
        b = jax.ShapeDtypeStruct((batch_size, n_v), jnp.bfloat16)
        a = jax.ShapeDtypeStruct((batch_size, n_v), jnp.bfloat16)
        rec_state = jax.ShapeDtypeStruct((num_blocks, n_v, d_k, d_v),
                                         jnp.float32)
        conv_weight = jax.ShapeDtypeStruct((dim, 1, kernel_size), jnp.bfloat16)
        conv_bias = jax.ShapeDtypeStruct((dim, ), jnp.bfloat16)
        a_log = jax.ShapeDtypeStruct((n_v, ), jnp.float32)
        dt_bias = jax.ShapeDtypeStruct((n_v, ), jnp.float32)
        q_loc = jax.ShapeDtypeStruct((num_seqs + 1, ), jnp.int32)
        state_indices = jax.ShapeDtypeStruct((num_seqs, ), jnp.int32)
        distribution = jax.ShapeDtypeStruct((3, ), jnp.int32)
        seq_lens = jax.ShapeDtypeStruct((num_seqs, ), jnp.int32)
        read_state_indices = jax.ShapeDtypeStruct((num_seqs, ), jnp.int32)

        fn_jitted = functools.partial(
            GDNLinearAttentionBackend().conv1d_gdn_kernel(),
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )

        def _check_conv_chain(jaxpr, conv_invar, conv_outvar) -> int:
            cur = conv_invar
            pallas_calls = 0
            for eqn in jaxpr.eqns:
                if cur not in eqn.invars:
                    continue
                idx = eqn.invars.index(cur)
                if eqn.primitive.name == "pallas_call":
                    aliases = dict(eqn.params["input_output_aliases"])
                    assert idx in aliases, (
                        f"conv_state invar {idx} not aliased in pallas_call: "
                        f"{aliases}")
                    cur = eqn.outvars[aliases[idx]]
                    pallas_calls += 1
                elif eqn.primitive.name == "cond":
                    assert idx >= 1
                    branch_in_idx = idx - 1
                    matching_outs = [
                        j for j, v in enumerate(eqn.outvars)
                        if v.aval == cur.aval
                    ]
                    assert len(matching_outs) == 1
                    out_idx = matching_outs[0]
                    for branch in eqn.params["branches"]:
                        pallas_calls += _check_conv_chain(
                            branch.jaxpr,
                            branch.jaxpr.invars[branch_in_idx],
                            branch.jaxpr.outvars[out_idx],
                        )
                    cur = eqn.outvars[out_idx]
                else:
                    raise AssertionError(
                        f"Unexpected op {eqn.primitive.name} on conv_state")
            assert cur is conv_outvar
            return pallas_calls

        with (
                patch.object(pltpu, "get_tpu_info", return_value=tpu_info),
                patch("jax._src.tpu_info.get_tpu_info", return_value=tpu_info),
        ):
            conv_4d_f32 = jax.ShapeDtypeStruct(
                (num_blocks, kernel_size - 1, 1, dim), jnp.float32)
            args_4d = (
                qkv,
                b,
                a,
                conv_4d_f32,
                rec_state,
                conv_weight,
                conv_bias,
                a_log,
                dt_bias,
                q_loc,
                state_indices,
                distribution,
                seq_lens,
                read_state_indices,
            )
            outer_jaxpr = jax.make_jaxpr(fn_jitted)(*args_4d)
            jit_eqns = [
                e for e in outer_jaxpr.jaxpr.eqns
                if e.primitive.name in ("jit", "pjit")
            ]
            assert len(jit_eqns) == 1
            jit_eqn = jit_eqns[0]
            assert outer_jaxpr.jaxpr.eqns == [jit_eqn]
            assert jit_eqn.params["donated_invars"][3] is True
            assert jit_eqn.params["donated_invars"][4] is True
            assert jit_eqn.invars[3] is outer_jaxpr.jaxpr.invars[3]
            assert outer_jaxpr.jaxpr.outvars[0] is jit_eqn.outvars[0]

            inner_jaxpr = jit_eqn.params["jaxpr"].jaxpr
            pallas_calls = _check_conv_chain(
                inner_jaxpr,
                inner_jaxpr.invars[3],
                inner_jaxpr.outvars[0],
            )
            assert pallas_calls >= 1
