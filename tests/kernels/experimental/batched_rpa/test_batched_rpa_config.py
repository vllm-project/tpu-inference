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
"""Tests for batched RPA config and block size calculations across TPU generations."""

from unittest.mock import MagicMock, patch

import jax.numpy as jnp
import pytest

from tpu_inference.kernels.experimental.batched_rpa import (configs,
                                                            tuned_params)


def _create_mock_tpu_info(
    generation: int,
    chip_version: str = "v8i",
    num_lanes: int = 128,
    mxu_column_size: int = 128,
    vmem_capacity_bytes: int = 64 * 1024 * 1024,
    fp8_ops_per_second: int = 2,
    bf16_ops_per_second: int = 1,
):
    mock = MagicMock()
    mock.generation = generation
    mock.chip_version = chip_version
    mock.num_lanes = num_lanes
    mock.mxu_column_size = mxu_column_size
    mock.vmem_capacity_bytes = vmem_capacity_bytes
    mock.fp8_ops_per_second = fp8_ops_per_second
    mock.bf16_ops_per_second = bf16_ops_per_second
    return mock


@pytest.mark.parametrize(
    "generation,chip_version,is_8bit,expected_bq_c_min",
    [
        (8, "v8i", True, 1),
        (8, "v8i", False, 1),
        (8, "v8t", True, 1),
        (8, "v8t", False, 1),
        (7, "v7x", True, 1),
        (7, "v7x", False, 1),
        (5, "v5p", False, 1),
    ],
)
def test_calculate_block_sizes_generation(generation, chip_version, is_8bit,
                                          expected_bq_c_min):
    dtype = jnp.float8_e4m3fn if is_8bit else jnp.bfloat16
    model_cfg = configs.ModelConfigs(
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        mask_value=-1e9,
    )
    serve_cfg = configs.ServingConfigs(
        num_seqs=8,
        page_size=16,
        total_q_tokens=8,
        num_page_indices=128,
        dtype_q=dtype,
        dtype_kv=dtype,
        dtype_out=jnp.bfloat16,
    )
    vmem_limit = 64 * 1024 * 1024
    with patch(
            "jax.experimental.pallas.tpu.get_tpu_info",
            return_value=_create_mock_tpu_info(generation,
                                               chip_version=chip_version),
    ):
        decode_blocks, prefill_blocks = tuned_params.calculate_block_sizes(
            model_cfg, serve_cfg, vmem_limit)
        assert decode_blocks.bq_sz >= decode_blocks.bq_c_sz >= expected_bq_c_min
        assert prefill_blocks.bq_sz >= prefill_blocks.bq_c_sz >= expected_bq_c_min


def _v6e_tpu_info():
    # Values reported by pltpu.get_tpu_info() on a v6e chip.
    info = _create_mock_tpu_info(
        6,
        chip_version="v6e",
        num_lanes=128,
        mxu_column_size=256,
        vmem_capacity_bytes=128 * 1024 * 1024,
        fp8_ops_per_second=1,
        bf16_ops_per_second=1,
    )
    info.num_sublanes = 8
    return info


def _v6e_serve_cfg(**overrides):
    # Qwen3-4B on v6e-1 as the daily benchmark serves it: max_model_len=2048,
    # max_num_seqs=128, max_num_batched_tokens=1024.
    kwargs = dict(
        num_seqs=128,
        page_size=128,
        total_q_tokens=1024,
        num_page_indices=128 * 16,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.bfloat16,
        dtype_out=jnp.bfloat16,
    )
    kwargs.update(overrides)
    return configs.ServingConfigs(**kwargs)


@pytest.mark.parametrize(
    "num_q_heads,num_kv_heads,expected_bq_c_sz",
    [
        (32, 8, 32),  # Qwen3-4B / Qwen3-8B / Llama-3.1-8B at TP=1
        (28, 4, 32),  # Qwen2.5-7B at TP=1
        (12, 2, 64),  # Qwen2.5-1.5B at TP=1
        (8, 1, 128),  # one TP=8 shard of a 64-head model
    ],
)
def test_v6e_prefill_block_sizes(num_q_heads, num_kv_heads, expected_bq_c_sz):
    model_cfg = configs.ModelConfigs(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=128,
        mask_value=-1e9,
    )
    tpu_info = _v6e_tpu_info()
    with patch("jax.experimental.pallas.tpu.get_tpu_info",
               return_value=tpu_info):
        _, prefill_blocks = tuned_params.calculate_block_sizes(
            model_cfg, _v6e_serve_cfg(), tpu_info.vmem_capacity_bytes)
    assert prefill_blocks == configs.BlockSizes(
        bq_sz=256,
        bq_c_sz=expected_bq_c_sz,
        bkv_sz=512,
        batch_size=2,
    )


def test_v6e_prefill_caps_only_cover_the_measured_combination():
    tpu_info = _v6e_tpu_info()
    caps = (configs.V6E_PREFILL_MAX_BQ_SZ, configs.V6E_PREFILL_MAX_BKV_SZ)
    assert _v6e_serve_cfg().prefill_tile_caps(tpu_info) == caps
    # bf16 matmuls over an fp8 KV cache are still 16-bit matmuls.
    assert _v6e_serve_cfg(
        dtype_kv=jnp.float8_e4m3fn).prefill_tile_caps(tpu_info) == caps
    # Unmeasured on v6e: stays uncapped.
    assert _v6e_serve_cfg(kv_layout=configs.KVLayout.SEQ_ALONG_LANE
                          ).prefill_tile_caps(tpu_info) == (None, None)
    assert _v6e_serve_cfg(
        dtype_q=jnp.float8_e4m3fn,
        dtype_kv=jnp.float8_e4m3fn,
        quantize_p=True,
    ).prefill_tile_caps(tpu_info) == (None, None)
    # Other generations without measurements are unchanged.
    assert _v6e_serve_cfg().prefill_tile_caps(
        _create_mock_tpu_info(7, chip_version="v7x")) == (None, None)
    assert _v6e_serve_cfg().prefill_tile_caps(
        _create_mock_tpu_info(5, chip_version="v5p")) == (None, None)


@pytest.mark.parametrize(
    "serve_overrides",
    [
        dict(kv_layout=configs.KVLayout.SEQ_ALONG_LANE),
        dict(dtype_q=jnp.float8_e4m3fn,
             dtype_kv=jnp.float8_e4m3fn,
             quantize_p=True),
    ],
    ids=["seq_along_lane", "8bit_matmuls"],
)
def test_v6e_unmeasured_combinations_keep_generic_threshold(serve_overrides):
    model_cfg = configs.ModelConfigs(
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        mask_value=-1e9,
    )
    serve_cfg = _v6e_serve_cfg(**serve_overrides)
    v6e_info = _v6e_tpu_info()
    # Same hardware parameters, but generation 7 uses the generic 1500
    # threshold and no tile caps.
    generic_info = _v6e_tpu_info()
    generic_info.generation = 7
    generic_info.chip_version = "v7x"

    with patch("jax.experimental.pallas.tpu.get_tpu_info",
               return_value=v6e_info):
        _, v6e_prefill = tuned_params.calculate_block_sizes(
            model_cfg, serve_cfg, v6e_info.vmem_capacity_bytes)
    with patch("jax.experimental.pallas.tpu.get_tpu_info",
               return_value=generic_info):
        _, generic_prefill = tuned_params.calculate_block_sizes(
            model_cfg, serve_cfg, generic_info.vmem_capacity_bytes)

    assert v6e_prefill == generic_prefill
