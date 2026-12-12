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

import math
import tempfile
from unittest.mock import MagicMock, patch

import jax
import pytest
import torch
import torch.nn.functional as F
import torchax
from jax._src import test_util as jtu
from jax.sharding import NamedSharding, PartitionSpec
from torchax.interop import jax_view, torch_view
from torchax.ops.mappings import j2t, t2j
from vllm.config import ParallelConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (destroy_model_parallel,
                                             ensure_model_parallel_initialized,
                                             init_distributed_environment,
                                             model_parallel_is_initialized)
from vllm.engine.arg_utils import EngineArgs
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers import linear as vllm_linear
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import (ColumnParallelLinear,
                                               LinearBase,
                                               MergedColumnParallelLinear,
                                               QKVParallelLinear,
                                               RowParallelLinear)

from tests.layers.common import utils as test_utils
from tpu_inference import envs
from tpu_inference.layers.common.moe import MoEBackend
from tpu_inference.layers.common.quantization.configs import QuantLinearConfig
from tpu_inference.layers.common.sharding import ShardingAxisName
from tpu_inference.layers.vllm.interface.moe import FusedMoEFactory
from tpu_inference.layers.vllm.quantization import get_tpu_quantization_config
from tpu_inference.layers.vllm.quantization.fp8 import (VllmFp8Config,
                                                        VllmFp8LinearMethod,
                                                        VllmFp8MoEMethod)

P = PartitionSpec
MODELS = [
    "Qwen/Qwen3-0.6B-FP8",
]


def ref_quantize_fp8(x: torch.Tensor,
                     dtype: torch.dtype,
                     per_tensor: bool = False):
    dtype_info = torch.finfo(dtype)
    dtype_max = float(dtype_info.max)
    dtype_min = float(dtype_info.min)

    dim = () if per_tensor else 1
    x_abs_max = torch.amax(torch.abs(x), dim=dim, keepdim=True)
    if per_tensor:
        x_abs_max = torch.squeeze(x_abs_max, dim=-1)
    x_s = x_abs_max / dtype_max
    x_q = torch.clip(x / x_s, dtype_min, dtype_max).to(dtype)
    return x_q, x_s.to(torch.float32)


def ref_fp8_activation(
        x: torch.Tensor,
        dtype: torch.dtype = torch.float8_e4m3fn) -> torch.Tensor:
    x_q, x_scale = ref_quantize_fp8(x, dtype=dtype, per_tensor=False)
    return x_q.to(torch.float32) * x_scale


def ref_dequantize_fp8_block_2d(w_q: torch.Tensor, scale_blocks: torch.Tensor,
                                block_m: int, block_n: int) -> torch.Tensor:
    out, inn = w_q.shape
    scale_out, scale_inn = scale_blocks.shape
    padded_out, padded_inn = scale_out * block_m, scale_inn * block_n

    w_q = F.pad(w_q, (0, padded_inn - inn, 0, padded_out - out))

    w_q = w_q.to(torch.float32).view(scale_out, block_m, scale_inn, block_n)
    scale_e = scale_blocks[:, None, :, None]
    w_deq = w_q * scale_e

    w_deq = w_deq.reshape(padded_out, padded_inn)
    return w_deq[:out, :inn]


def return_ref_and_layer_output(layer: torch.nn.Module, batch_size: int = 16):
    assert isinstance(layer, LinearBase)
    quant_method = layer.quant_method
    assert isinstance(quant_method, VllmFp8LinearMethod)
    quant_method.requant_block_size = None
    quant_method.requant_weight_dtype = jax.numpy.float8_e4m3fn

    input_tensor = torch.rand(
        batch_size, layer.input_size, dtype=torch.bfloat16) / 10
    input_tensor = input_tensor.to('cpu')

    x_deq = ref_fp8_activation(input_tensor, torch.float8_e4m3fn)

    assert hasattr(layer.quant_method, "weight_block_size")
    wbs = layer.quant_method.weight_block_size
    block_m, block_n = int(wbs[0]), int(wbs[1])

    w_deq = ref_dequantize_fp8_block_2d(layer.weight.data,
                                        layer.weight_scale_inv.data, block_m,
                                        block_n)

    ref_output = torch.einsum('bd,fd->bf', x_deq.to(torch.float32),
                              w_deq.to(torch.float32))

    if layer.bias is not None:
        ref_output = ref_output + layer.bias.data

    ref_output = ref_output.to(input_tensor.dtype)

    with torchax.default_env():
        quant_method.process_weights_after_loading(layer)

        jax_input_tensor = torch_view(t2j(input_tensor, use_dlpack=False))
        layer_output = layer(jax_input_tensor)
        layer_output = j2t(layer_output.to(torch.float32)).to(torch.bfloat16)

    return ref_output, layer_output


def ref_quantize_fp8_block_2d(w: torch.Tensor, block_m: int, block_n: int,
                              dtype: torch.dtype):
    dtype_info = torch.finfo(dtype)
    dtype_max = float(dtype_info.max)
    dtype_min = float(dtype_info.min)

    out, inn = w.shape
    scale_out, scale_inn = math.ceil(out / block_m), math.ceil(inn / block_n)
    padded_out, padded_inn = scale_out * block_m, scale_inn * block_n

    w = F.pad(w, (0, padded_inn - inn, 0, padded_out - out))
    w_view = w.view(scale_out, block_m, scale_inn, block_n)

    abs_max = torch.amax(torch.abs(w_view), dim=(1, 3), keepdim=True)
    scale = abs_max / dtype_max
    w_q = torch.clamp(w_view / scale, dtype_min, dtype_max).to(dtype)

    w_q = w_q.reshape(padded_out, padded_inn)
    w_q = w_q[:out, :inn]

    scale_blocks = scale.squeeze(1).squeeze(-1).to(torch.float32)
    return w_q, scale_blocks


def quantize_to_fp8_block_3d(weight: torch.Tensor, block_m: int, block_n: int,
                             dtype: torch.dtype):
    dtype_info = torch.finfo(dtype)
    dtype_max = float(dtype_info.max)
    dtype_min = float(dtype_info.min)

    num_experts, out, inn = weight.shape

    assert out % block_m == 0 and inn % block_n == 0

    weight_view = weight.view(num_experts, out // block_m, block_m,
                              inn // block_n, block_n)

    abs_max = torch.amax(torch.abs(weight_view), dim=(2, 4), keepdim=True)
    scale = abs_max / dtype_max
    w_q = torch.clamp(weight_view / scale, dtype_min, dtype_max).to(dtype)

    w_q = w_q.reshape(num_experts, out, inn)
    scale_blocks = scale.squeeze(2).squeeze(-1).to(torch.float32)
    return w_q, scale_blocks


def initialize_layer_weights(layer: torch.nn.Module):
    # Seed so weights and inputs don't depend on test order.
    torch.manual_seed(42)
    assert isinstance(layer, LinearBase)
    assert isinstance(layer.quant_method, VllmFp8LinearMethod)
    layer.quant_method.linear_config.requant_block_size = None
    layer.quant_method.linear_config.requant_weight_dtype = jax.numpy.float8_e4m3fn

    assert hasattr(layer.quant_method, "weight_block_size")
    block_m, block_n = layer.quant_method.weight_block_size

    w_f32 = (
        torch.rand(layer.output_size, layer.input_size, dtype=torch.float32) /
        10)

    w_q, w_scale_blocks = ref_quantize_fp8_block_2d(w_f32, block_m, block_n,
                                                    torch.float8_e4m3fn)

    layer.weight.data = w_q
    assert hasattr(layer, "weight_scale_inv")

    layer.weight_scale_inv.data = w_scale_blocks
    assert layer.weight_scale_inv.data.shape == w_scale_blocks.shape

    if layer.bias is not None:
        layer.bias.data = torch.rand_like(layer.bias.data) / 10.0


@pytest.fixture(autouse=True)
def mock_get_pp_group():
    with patch("tpu_inference.distributed.jax_parallel_state.get_pp_group",
               return_value=MagicMock(is_first_rank=True,
                                      is_last_rank=True,
                                      rank_in_group=0,
                                      world_size=1)):
        yield


@pytest.fixture(autouse=True)
def setup_environment():
    # This is a fake config used for init dist env.
    # RowParallelLinear needs dist env to be initialized.
    engine_args = EngineArgs(model=MODELS[0],
                             max_model_len=64,
                             max_num_batched_tokens=64,
                             max_num_seqs=4,
                             trust_remote_code=True)

    vllm_config = engine_args.create_engine_config()

    with set_current_vllm_config(vllm_config):
        temp_file = tempfile.mkstemp()[1]
        init_distributed_environment(
            1,
            0,
            local_rank=0,
            distributed_init_method=f"file://{temp_file}",
            backend="gloo")
        if model_parallel_is_initialized():
            destroy_model_parallel()
        ensure_model_parallel_initialized(1, 1)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("mesh", [
    test_utils.get_spmd_mesh(1),
    test_utils.get_spmd_mesh(jax.local_device_count())
])
def test_quant_override(model, mesh):

    engine_args = EngineArgs(model=model,
                             max_model_len=64,
                             max_num_batched_tokens=64,
                             max_num_seqs=4,
                             trust_remote_code=True)
    vllm_config = engine_args.create_engine_config()
    vllm_config.model_config.dtype = torch.bfloat16

    quant_config = get_tpu_quantization_config(vllm_config, mesh)
    assert isinstance(quant_config, VllmFp8Config)
    assert quant_config.vllm_config == vllm_config
    assert quant_config.mesh == mesh


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("num_devices", [1, jax.local_device_count()])
@pytest.mark.parametrize("enable_sp", [False, True])
@pytest.mark.parametrize("enable_attn_dp", [False, True])
def test_row_parallel_linear(model, bias, num_devices, enable_sp,
                             enable_attn_dp):
    # Skip if enable_attn_dp is True but we don't have enough devices
    if enable_attn_dp and num_devices < 2:
        pytest.skip("enable_attn_dp requires at least 2 devices")

    mesh = test_utils.get_spmd_mesh(num_devices, enable_attn_dp)
    dtype = torch.bfloat16

    engine_args = EngineArgs(model=model,
                             max_model_len=64,
                             max_num_batched_tokens=64,
                             max_num_seqs=4,
                             trust_remote_code=True)
    vllm_config = engine_args.create_engine_config()
    vllm_config.additional_config["enable_sp"] = enable_sp

    vllm_config.model_config.dtype = dtype
    quant_config = get_tpu_quantization_config(vllm_config, mesh)
    with set_current_vllm_config(vllm_config):
        linear_layer = RowParallelLinear(
            input_size=4096,
            output_size=8192,
            bias=bias,
            params_dtype=dtype,
            return_bias=False,
            quant_config=quant_config,
        )

    initialize_layer_weights(linear_layer)
    ref_output, layer_output = return_ref_and_layer_output(linear_layer)
    torch.testing.assert_close(ref_output, layer_output)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("num_devices", [1, jax.local_device_count()])
@pytest.mark.parametrize("enable_sp", [False, True])
@pytest.mark.parametrize("enable_attn_dp", [False, True])
def test_column_parallel_linear(model, bias, num_devices, enable_sp,
                                enable_attn_dp):
    # Skip if enable_attn_dp is True but we don't have enough devices
    if enable_attn_dp and num_devices < 2:
        pytest.skip("enable_attn_dp requires at least 2 devices")

    mesh = test_utils.get_spmd_mesh(num_devices, enable_attn_dp)
    dtype = torch.bfloat16

    engine_args = EngineArgs(model=model,
                             max_model_len=64,
                             max_num_batched_tokens=64,
                             max_num_seqs=4,
                             trust_remote_code=True)
    vllm_config = engine_args.create_engine_config()
    vllm_config.additional_config["enable_sp"] = enable_sp

    vllm_config.model_config.dtype = dtype
    quant_config = get_tpu_quantization_config(vllm_config, mesh)
    with set_current_vllm_config(vllm_config):
        linear_layer = ColumnParallelLinear(
            input_size=4096,
            output_size=8192,
            bias=bias,
            params_dtype=dtype,
            return_bias=False,
            quant_config=quant_config,
        )

    initialize_layer_weights(linear_layer)
    ref_output, layer_output = return_ref_and_layer_output(linear_layer)
    torch.testing.assert_close(ref_output, layer_output)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("num_devices", [1, jax.local_device_count()])
@pytest.mark.parametrize("enable_sp", [False, True])
@pytest.mark.parametrize("fuse_matmuls", [False, True])
@pytest.mark.parametrize("enable_attn_dp", [False, True])
def test_qkv_parallel_linear(model, bias, num_devices, enable_sp, fuse_matmuls,
                             enable_attn_dp):
    # Skip if enable_attn_dp is True but we don't have enough devices
    if enable_attn_dp and num_devices < 2:
        pytest.skip("enable_attn_dp requires at least 2 devices")

    mesh = test_utils.get_spmd_mesh(num_devices, enable_attn_dp)
    dtype = torch.bfloat16

    engine_args = EngineArgs(model=model,
                             max_model_len=64,
                             max_num_batched_tokens=64,
                             max_num_seqs=4,
                             trust_remote_code=True)
    vllm_config = engine_args.create_engine_config()
    vllm_config.additional_config["enable_sp"] = enable_sp

    vllm_config.model_config.dtype = torch.bfloat16
    quant_config = get_tpu_quantization_config(vllm_config, mesh)
    with set_current_vllm_config(vllm_config):
        linear_layer = QKVParallelLinear(
            hidden_size=4096,
            head_size=128,
            total_num_heads=32,
            total_num_kv_heads=8,
            bias=bias,
            params_dtype=dtype,
            return_bias=False,
            quant_config=quant_config,
        )
        assert isinstance(linear_layer.quant_method.linear_config,
                          QuantLinearConfig)
        linear_layer.quant_method.linear_config.fuse_matmuls = fuse_matmuls

    initialize_layer_weights(linear_layer)
    ref_output, layer_output = return_ref_and_layer_output(linear_layer)
    torch.testing.assert_close(ref_output, layer_output)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("num_devices", [1, jax.local_device_count()])
@pytest.mark.parametrize("fuse_matmuls", [False, True])
@pytest.mark.parametrize("enable_sp", [False, True])
@pytest.mark.parametrize("enable_attn_dp", [False, True])
def test_merged_column_parallel_linear(model, bias, num_devices, fuse_matmuls,
                                       enable_sp, enable_attn_dp):
    # Skip if enable_attn_dp is True but we don't have enough devices
    if enable_attn_dp and num_devices < 2:
        pytest.skip("enable_attn_dp requires at least 2 devices")

    mesh = test_utils.get_spmd_mesh(num_devices, enable_attn_dp)
    dtype = torch.bfloat16

    engine_args = EngineArgs(model=model,
                             max_model_len=64,
                             max_num_batched_tokens=64,
                             max_num_seqs=4,
                             trust_remote_code=True)
    vllm_config = engine_args.create_engine_config()
    vllm_config.additional_config["enable_sp"] = enable_sp

    vllm_config.model_config.dtype = torch.bfloat16
    quant_config = get_tpu_quantization_config(vllm_config, mesh)
    with set_current_vllm_config(vllm_config):
        linear_layer = MergedColumnParallelLinear(
            input_size=4096,
            output_sizes=[14336] * 2,
            bias=bias,
            params_dtype=dtype,
            return_bias=False,
            quant_config=quant_config,
        )
        assert isinstance(linear_layer.quant_method.linear_config,
                          QuantLinearConfig)
        linear_layer.quant_method.linear_config.fuse_matmuls = fuse_matmuls

    initialize_layer_weights(linear_layer)
    ref_output, layer_output = return_ref_and_layer_output(linear_layer)
    torch.testing.assert_close(ref_output, layer_output)


@pytest.mark.parametrize("use_ep", [True, False])
@pytest.mark.parametrize("num_devices", [1, jax.local_device_count()])
@pytest.mark.parametrize("num_tokens", [8, 32])
@pytest.mark.parametrize("intermediate_size", [1024, 2048])
@pytest.mark.parametrize("hidden_size", [128, 512])
@pytest.mark.parametrize("num_experts", [8])
@pytest.mark.parametrize("topk", [2])
@pytest.mark.parametrize("enable_attn_dp", [False, True])
def test_fused_moe(use_ep, num_devices, num_tokens, intermediate_size,
                   hidden_size, num_experts, topk, enable_attn_dp):
    # Skip if enable_attn_dp is True but we don't have enough devices
    if enable_attn_dp and num_devices < 2:
        pytest.skip("enable_attn_dp requires at least 2 devices")

    mesh = test_utils.get_spmd_mesh(num_devices, enable_attn_dp)

    torch.manual_seed(42)
    dtype = torch.bfloat16

    a = torch.randn((num_tokens, hidden_size), dtype=dtype) / 10
    w1 = torch.randn(
        (num_experts, 2 * intermediate_size, hidden_size), dtype=dtype) / 100
    w2 = torch.randn(
        (num_experts, hidden_size, intermediate_size), dtype=dtype) / 100
    score = torch.randn((num_tokens, num_experts), dtype=dtype)

    engine_args = EngineArgs(model=MODELS[0],
                             max_model_len=64,
                             max_num_batched_tokens=64,
                             max_num_seqs=4,
                             trust_remote_code=True)
    vllm_config = engine_args.create_engine_config()
    vllm_config.model_config.dtype = dtype
    vllm_config.parallel_config = ParallelConfig(
        tensor_parallel_size=mesh.devices.size, enable_expert_parallel=use_ep)

    quant_config = get_tpu_quantization_config(vllm_config, mesh)
    with set_current_vllm_config(vllm_config):
        vllm_fused_moe = FusedMoEFactory(
            num_experts=num_experts,
            top_k=topk,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            renormalize=False,
            tp_size=1,
            dp_size=1,
            quant_config=quant_config,
            has_bias=False,
        )
        vllm_fused_moe.moe_config.moe_parallel_config.use_ep = use_ep

    block_m, block_n = vllm_fused_moe.routed_experts.quant_method.quant_config.weight_block_size

    w1_weight, w1_weight_scale = quantize_to_fp8_block_3d(
        w1, block_m, block_n, torch.float8_e4m3fn)
    w2_weight, w2_weight_scale = quantize_to_fp8_block_3d(
        w2, block_m, block_n, torch.float8_e4m3fn)

    vllm_fused_moe.routed_experts.w13_weight.data = w1_weight
    vllm_fused_moe.routed_experts.w2_weight.data = w2_weight
    vllm_fused_moe.routed_experts.w13_weight_scale_inv.data = w1_weight_scale
    vllm_fused_moe.routed_experts.w2_weight_scale_inv.data = w2_weight_scale

    expected = test_utils.ref_moe(a, score, w1, w2, None, None,
                                  vllm_fused_moe.routed_experts.top_k,
                                  vllm_fused_moe.routed_experts.renormalize,
                                  vllm_fused_moe.activation.value)

    with torchax.default_env(), set_forward_context(None, vllm_config):
        assert isinstance(vllm_fused_moe.routed_experts.quant_method,
                          VllmFp8MoEMethod)
        if use_ep:
            assert vllm_fused_moe.routed_experts.quant_method.moe_backend == MoEBackend.GMM_EP
        else:
            assert vllm_fused_moe.routed_experts.quant_method.moe_backend == MoEBackend.GMM_TP

        jax_a = a.to('jax')
        jax_score = score.to('jax')

        vllm_fused_moe.routed_experts.quant_method.process_weights_after_loading(
            vllm_fused_moe.routed_experts)
        actual = vllm_fused_moe(jax_a, jax_score)

        torch.testing.assert_close(expected,
                                   actual,
                                   check_device=False,
                                   atol=2e-2,
                                   rtol=0.0)


@pytest.mark.parametrize("requant_block_size", (128, 512))
@pytest.mark.parametrize("requant_weight_dtype",
                         (jax.numpy.float8_e4m3fn, jax.numpy.float4_e2m1fn))
def test_blockwise_quant(requant_block_size, requant_weight_dtype):
    if not jtu.is_device_tpu_at_least(version=7):
        pytest.skip("Expect TPUv7+")
    mesh = test_utils.get_spmd_mesh()
    dtype = torch.bfloat16

    engine_args = EngineArgs(model=MODELS[0],
                             max_model_len=64,
                             max_num_batched_tokens=64,
                             max_num_seqs=4,
                             trust_remote_code=True)
    vllm_config = engine_args.create_engine_config()

    vllm_config.model_config.dtype = dtype
    quant_config = get_tpu_quantization_config(vllm_config, mesh)
    with set_current_vllm_config(vllm_config):
        linear_layer = RowParallelLinear(
            input_size=4096,
            output_size=5120,
            bias=False,
            params_dtype=dtype,
            return_bias=False,
            quant_config=quant_config,
        )

    initialize_layer_weights(linear_layer)
    quant_method = linear_layer.quant_method
    quant_method.linear_config.requant_block_size = requant_block_size
    quant_method.linear_config.requant_weight_dtype = requant_weight_dtype
    quant_method.linear_config.enable_quantized_matmul_kernel = True

    quant_method.process_weights_after_loading(linear_layer)
    weight_jax = jax_view(linear_layer.weight)
    weight_scale_jax = jax_view(linear_layer.weight_scale)
    assert weight_jax.shape == (4096, 5120)
    assert weight_scale_jax.shape == (1, 4096 // requant_block_size, 1, 5120)
    assert weight_jax.dtype == requant_weight_dtype

    # TODO: Check output similarity between quantized and unquantized ones.
    input_tensor = torch.rand(
        16, linear_layer.input_size, dtype=torch.bfloat16) / 10
    input_tensor = input_tensor.to('cpu')
    jax_input_tensor = torch_view(t2j(input_tensor, use_dlpack=False))
    quantized_output = linear_layer(jax_input_tensor)
    assert quantized_output.shape == (16, 5120)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("input_size,output_size", [
    (7168, 576),
])
def test_unaligned_block_quantization(model, input_size, output_size):
    mesh = test_utils.get_spmd_mesh(1)

    torch.manual_seed(42)
    dtype = torch.bfloat16

    engine_args = EngineArgs(model=model,
                             max_model_len=64,
                             max_num_batched_tokens=64,
                             max_num_seqs=4,
                             trust_remote_code=True)
    vllm_config = engine_args.create_engine_config()

    vllm_config.model_config.dtype = dtype
    quant_config = get_tpu_quantization_config(vllm_config, mesh)
    with set_current_vllm_config(vllm_config):
        linear_layer = RowParallelLinear(
            input_size=input_size,
            output_size=output_size,
            bias=False,
            params_dtype=dtype,
            return_bias=False,
            quant_config=quant_config,
        )

    initialize_layer_weights(linear_layer)
    ref_output, layer_output = return_ref_and_layer_output(linear_layer)
    torch.testing.assert_close(ref_output, layer_output)


def test_fp8_incremental_loading_trigger():
    """Test that maybe_process_weights tracks shards and triggers sharding on exact last shard."""
    mesh = test_utils.get_spmd_mesh(1)
    engine_args = EngineArgs(model=MODELS[0], max_model_len=64)
    vllm_config = engine_args.create_engine_config()
    quant_config = get_tpu_quantization_config(vllm_config, mesh)

    with set_current_vllm_config(vllm_config):
        mock_linear_config = MagicMock()
        mock_linear_config.num_proj = 1
        method = VllmFp8LinearMethod(quant_config, mock_linear_config)

    layer = MagicMock(spec=vllm_linear.ColumnParallelLinear)
    layer.named_parameters.return_value = [("weight", MagicMock()),
                                           ("weight_scale", MagicMock())]
    layer._loaded_weights = set()

    with patch.object(method, "process_weights_after_loading") as mock_process:
        with patch.object(envs, "VLLM_INCREMENTAL_FP8_LOADING", True):
            # First shard: weight
            method.maybe_process_weights(layer, "weight", (), {})
            assert mock_process.call_count == 0
            assert "weight" in layer._loaded_weights

            # Second shard: weight_scale (last shard)
            method.maybe_process_weights(layer, "weight_scale", (), {})
            assert mock_process.call_count == 1


def test_fp8_incremental_loading_already_processed_noop():
    """Test that process_weights_after_loading is a no-op if weight is no longer in CPU or missing."""
    mesh = test_utils.get_spmd_mesh(1)
    engine_args = EngineArgs(model=MODELS[0], max_model_len=64)
    vllm_config = engine_args.create_engine_config()
    quant_config = get_tpu_quantization_config(vllm_config, mesh)

    with set_current_vllm_config(vllm_config):
        layer = ColumnParallelLinear(
            input_size=128,
            output_size=256,
            bias=False,
            quant_config=quant_config,
        )

    method = layer.quant_method
    delattr(layer, "weight")
    # Should safely return without error when weight is missing
    method.process_weights_after_loading(layer)


def test_fp8_e8m0_scale_parameter_conversion():
    """Test that float8_e8m0fnu scale conversion converts to float32 and retains Parameter type."""
    mesh = test_utils.get_spmd_mesh(1)
    engine_args = EngineArgs(model=MODELS[0], max_model_len=64)
    vllm_config = engine_args.create_engine_config()
    quant_config = get_tpu_quantization_config(vllm_config, mesh)

    with set_current_vllm_config(vllm_config):
        layer = ColumnParallelLinear(
            input_size=128,
            output_size=256,
            bias=False,
            quant_config=quant_config,
        )

    method = layer.quant_method
    method.block_quant = False
    initialize_layer_weights(layer)

    layer.weight_scale = torch.nn.Parameter(torch.tensor(
        1.0, dtype=torch.float8_e8m0fnu),
                                            requires_grad=False)

    method.process_weights_after_loading(layer)

    assert isinstance(layer.weight_scale, torch.nn.Parameter)
    assert layer.weight_scale.dtype == torch.float32


def test_fp8_moe_incremental_loading_trigger():
    """Test that VllmFp8MoEMethod triggers sharding only when expected 6E shards arrive."""
    mesh = test_utils.get_spmd_mesh(1)
    mock_moe_config = MagicMock()
    mock_moe_config.num_experts = 4
    mock_moe_config.moe_backend = "auto"
    layer = MagicMock()
    layer.moe_config = mock_moe_config
    layer.global_num_experts = 4
    layer._loaded_weights = set()

    fp8_config = MagicMock()
    fp8_config.weight_block_size = [128, 128]

    with patch(
            "tpu_inference.layers.vllm.quantization.fp8.select_moe_backend_from_fused_moe_config"
    ):
        method = VllmFp8MoEMethod(fp8_config, layer, mesh)

    with patch.object(method, "process_weights_after_loading") as mock_process:
        with patch.object(envs, "VLLM_INCREMENTAL_FP8_LOADING", True):
            # Load 23 shards (1 short of expected 24)
            for expert_id in range(4):
                for shard_id in range(5):
                    method.maybe_process_weights(layer, "w13_weight", (), {
                        "expert_id": expert_id,
                        "shard_id": shard_id
                    })
            method.maybe_process_weights(layer, "w2_weight", (), {
                "expert_id": 0,
                "shard_id": 5
            })
            method.maybe_process_weights(layer, "w2_weight", (), {
                "expert_id": 1,
                "shard_id": 5
            })
            method.maybe_process_weights(layer, "w2_weight", (), {
                "expert_id": 2,
                "shard_id": 5
            })

            assert mock_process.call_count == 0

            # 24th shard triggers process_weights_after_loading
            method.maybe_process_weights(layer, "w2_weight", (), {
                "expert_id": 3,
                "shard_id": 5
            })
            assert mock_process.call_count == 1


class _StopAfterLoads(Exception):
    """Ends process_weights_after_loading once the weights are on the mesh."""


def _make_fp8_moe_method_and_layer(mesh):
    mock_moe_config = MagicMock()
    mock_moe_config.num_experts = 4
    mock_moe_config.moe_backend = "auto"
    mock_moe_config.has_bias = False

    fp8_config = MagicMock()
    fp8_config.weight_block_size = [128, 128]

    with patch(
            "tpu_inference.layers.vllm.quantization.fp8.select_moe_backend_from_fused_moe_config"
    ):
        method = VllmFp8MoEMethod(fp8_config,
                                  MagicMock(moe_config=mock_moe_config), mesh)

    # A real RoutedExperts without its (heavy) constructor, so the isinstance
    # check in process_weights_after_loading sees what it expects.
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.activation = MagicMock(value="silu")
    layer.w13_weight = torch.randn(4, 16, 8).to(torch.float8_e4m3fn)
    layer.w2_weight = torch.randn(4, 8, 8).to(torch.float8_e4m3fn)
    layer.w13_weight_scale_inv = torch.randn(4, 16, 1)
    layer.w2_weight_scale_inv = torch.randn(4, 8, 1)
    return method, layer


@pytest.mark.parametrize("stage_on_host", [True, False])
def test_fp8_moe_weight_loads_follow_moe_stage_weights_on_host(stage_on_host):
    """All four fp8 MoE weights stage per MOE_STAGE_WEIGHTS_ON_HOST."""
    mesh = test_utils.get_spmd_mesh(jax.local_device_count())
    method, layer = _make_fp8_moe_method_and_layer(mesh)

    with patch("tpu_inference.layers.vllm.quantization.fp8._load_weight_for_layer"
               ) as mock_load, \
         patch("tpu_inference.layers.vllm.quantization.fp8.process_quantized_moe_weights",
               side_effect=_StopAfterLoads), \
         patch.object(envs, "MOE_STAGE_WEIGHTS_ON_HOST", stage_on_host):
        with pytest.raises(_StopAfterLoads):
            method.process_weights_after_loading(layer)

    loaded = {call.args[1]: call for call in mock_load.call_args_list}
    assert set(loaded) == {
        "w13_weight",
        "w2_weight",
        "w13_weight_scale_inv",
        "w2_weight_scale_inv",
    }
    for call in loaded.values():
        assert call.kwargs["stage_on_host"] is stage_on_host
        # Host staging is only sound because the weight is built at the very
        # sharding process_quantized_moe_weights would have put it at.
        assert call.args[2] == NamedSharding(mesh, P(ShardingAxisName.EXPERT))


def test_fp8_moe_weight_loads_do_not_stage_on_host_by_default(
        monkeypatch: pytest.MonkeyPatch):
    """Host staging is opt-in, so an untouched environment loads as before."""
    monkeypatch.delenv("MOE_STAGE_WEIGHTS_ON_HOST", raising=False)
    mesh = test_utils.get_spmd_mesh(jax.local_device_count())
    method, layer = _make_fp8_moe_method_and_layer(mesh)

    with patch("tpu_inference.layers.vllm.quantization.fp8._load_weight_for_layer"
               ) as mock_load, \
         patch("tpu_inference.layers.vllm.quantization.fp8.process_quantized_moe_weights",
               side_effect=_StopAfterLoads):
        with pytest.raises(_StopAfterLoads):
            method.process_weights_after_loading(layer)

    assert mock_load.call_args_list
    for call in mock_load.call_args_list:
        assert call.kwargs["stage_on_host"] is False
