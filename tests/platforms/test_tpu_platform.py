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

import copy
import json
import os
import pickle
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, patch

import jax.numpy as jnp
import pytest
import torch
from vllm.config import CacheConfig, ModelConfig, VllmConfig

from tpu_inference import envs
from tpu_inference.core.mamba_prefix_caching import (
    mamba_prefix_caching_enabled, set_mamba_prefix_caching)
from tpu_inference.platforms.tpu_platform import TpuPlatform, _PaddedNumHeads


class TestTpuPlatform:

    @pytest.fixture(autouse=True)
    def _restore_multiprocess_dp_env(self):
        saved = os.environ.get("TPU_MULTIPROCESS_DP")
        yield
        if saved is None:
            os.environ.pop("TPU_MULTIPROCESS_DP", None)
        else:
            os.environ["TPU_MULTIPROCESS_DP"] = saved

    @pytest.fixture
    def vllm_config(self):
        cache_config = CacheConfig(block_size=16,
                                   gpu_memory_utilization=0.9,
                                   cache_dtype="fp8")

        vllm_config = MagicMock(spec=VllmConfig)
        vllm_config.cache_config = cache_config
        vllm_config.model_config = MagicMock(dtype='bfloat16')
        vllm_config.model_config.use_mla = False
        vllm_config.model_config.is_hybrid = False
        vllm_config.model_config.multimodal_config = None
        vllm_config.scheduler_config = MagicMock(is_multimodal_model=False)
        vllm_config.parallel_config = MagicMock()
        vllm_config.parallel_config.data_parallel_size = 1
        vllm_config.parallel_config.pipeline_parallel_size = 1
        vllm_config.sharding_config = MagicMock()
        vllm_config.compilation_config = MagicMock(backend="eager")
        vllm_config.kv_transfer_config = None
        vllm_config.speculative_config = None
        vllm_config.additional_config = {}
        vllm_config.scheduler_config.async_scheduling = False
        return vllm_config

    @pytest.mark.parametrize("chip_name,expected_dtype", [
        ("v6e", torch.float8_e5m2),
        ("v5e", torch.float8_e4m3fn),
    ])
    def test_fp8_dtype(self, chip_name, expected_dtype):
        mock_chip_type = MagicMock()
        mock_chip_type.name = chip_name

        with patch('tpu_inference.platforms.tpu_platform.init_logger'), \
             patch('tpu_info.device.get_local_chips', return_value=(mock_chip_type, None)), \
             patch('vllm.envs.VLLM_TPU_USING_PATHWAYS', False):
            assert TpuPlatform.fp8_dtype() == expected_dtype

    def test_basic_properties(self):
        assert not TpuPlatform.is_async_output_supported(True)
        assert not TpuPlatform.can_update_inplace()
        assert not TpuPlatform.is_pin_memory_available()
        assert TpuPlatform.use_all_gather()
        assert TpuPlatform.supports_v1(MagicMock())
        assert TpuPlatform.is_kv_cache_dtype_supported("fp8", MagicMock())
        assert TpuPlatform.use_sync_weight_loader()
        assert TpuPlatform.support_hybrid_kv_cache()
        assert TpuPlatform.inference_mode()
        assert TpuPlatform.get_lora_vocab_padding_size() == 1
        assert TpuPlatform.current_device().type == "cpu"

        expected_punica = "tpu_inference.lora.torch_punica_tpu.PunicaWrapperTPU"
        assert TpuPlatform.get_punica_wrapper() == expected_punica

        expected_communicator = "vllm.distributed.device_communicators.tpu_communicator.TpuCommunicator"
        assert TpuPlatform.get_device_communicator_cls(
        ) == expected_communicator

    def test_additional_env_vars_covers_moe_stage_weights_on_host(self):
        """A weight-loading flag the workers never see is a flag that does
        nothing.

        Ray copies only vLLM-prefixed variables plus this list into the worker
        actors, and process_weights_after_loading runs there -- which is why
        the MOE_REQUANTIZE_* flags beside it are listed too.
        """
        assert "MOE_STAGE_WEIGHTS_ON_HOST" in TpuPlatform.additional_env_vars
        assert "MOE_STAGE_WEIGHTS_ON_HOST" in envs.environment_variables

    def test_additional_env_vars_covers_moe_hierarchical_dispatch(self):
        """The dispatch gather is traced in the workers, so they must see the
        flag."""
        assert "MOE_HIERARCHICAL_DISPATCH" in TpuPlatform.additional_env_vars
        assert "MOE_HIERARCHICAL_DISPATCH" in envs.environment_variables

    def test_additional_env_vars_covers_moe_hierarchical_collect(self):
        """The collect is traced in the workers, so they must see the flag."""
        assert "MOE_HIERARCHICAL_COLLECT" in TpuPlatform.additional_env_vars
        assert "MOE_HIERARCHICAL_COLLECT" in envs.environment_variables

    def test_additional_env_vars_covers_moe_fold_routing(self):
        """The dispatch gather is traced in the workers, so they must see the
        flag."""
        assert ("MOE_FOLD_ROUTING_INTO_DISPATCH"
                in TpuPlatform.additional_env_vars)
        assert "MOE_FOLD_ROUTING_INTO_DISPATCH" in envs.environment_variables

    def test_additional_env_vars_covers_full_kvcache_for_sliding_window(self):
        """The workers build the KV cache specs, so they must see the flag."""
        assert ("USE_FULL_KVCACHE_FOR_SLIDING_WINDOW"
                in TpuPlatform.additional_env_vars)
        assert "USE_FULL_KVCACHE_FOR_SLIDING_WINDOW" in envs.environment_variables

    @pytest.mark.parametrize(
        "name", ["MOE_TC_PERMUTE", "MOE_TC_PERMUTE_CAPACITY_FACTOR"])
    def test_additional_env_vars_covers_moe_tc_permute(self, name):
        """Workers trace the TensorCore permute, so they need both env vars."""
        assert name in TpuPlatform.additional_env_vars
        assert name in envs.environment_variables

    @pytest.mark.parametrize(
        "name", ["MOE_RAGGED_A2A", "MOE_RAGGED_A2A_CAPACITY_FACTOR"])
    def test_additional_env_vars_covers_moe_ragged_a2a(self, name):
        """Workers trace ragged all-to-all MoE routing, so they need its env
        vars."""
        assert name in TpuPlatform.additional_env_vars
        assert name in envs.environment_variables

    @pytest.mark.parametrize("name", [
        "USE_FUSED_EP_MOE_V2", "FUSED_EP_MOE_V2_CAPACITY",
        "FUSED_EP_MOE_V2_SHARDED_PLAN"
    ])
    def test_additional_env_vars_covers_fused_ep_moe_v2(self, name):
        """Workers pick the MoE backend and trace the kernel, so they need
        its env vars."""
        assert name in TpuPlatform.additional_env_vars
        assert name in envs.environment_variables

    @pytest.mark.parametrize("name",
                             ["USE_ROUTING_MOE", "ROUTING_MOE_REMOTE_SCATTER"])
    def test_additional_env_vars_covers_routing_moe(self, name):
        """Workers pick the MoE backend and trace the kernel, so they need
        its env vars."""
        assert name in TpuPlatform.additional_env_vars
        assert name in envs.environment_variables

    def test_get_device_total_memory(self):
        with pytest.raises(NotImplementedError):
            TpuPlatform.get_device_total_memory()

    @patch('tpu_inference.platforms.tpu_platform.jax.local_devices')
    def test_mem_get_info(self, mock_local_devices):
        mock_dev1 = MagicMock()
        mock_dev1.memory_stats.return_value = {
            'bytes_limit': 1000,
            'bytes_in_use': 200
        }
        mock_dev2 = MagicMock()
        mock_dev2.memory_stats.return_value = {
            'bytes_limit': 1000,
            'bytes_in_use': 300
        }
        mock_local_devices.return_value = [mock_dev1, mock_dev2]

        free_mem, total_mem = TpuPlatform.mem_get_info()

        assert total_mem == 2000
        assert free_mem == 1500

    def test_get_infinity_values(self):
        min_val, max_val = TpuPlatform.get_infinity_values(jnp.float32)
        assert min_val == jnp.finfo(jnp.float32).min
        assert max_val == jnp.finfo(jnp.float32).max

    @patch('tpu_inference.platforms.tpu_platform.vllm_envs')
    def test_get_device_name_pathways(self, mock_envs):
        mock_envs.VLLM_TPU_USING_PATHWAYS = True
        assert TpuPlatform.get_device_name() == "TPU v6 lite"

    @patch('tpu_inference.platforms.tpu_platform.vllm_envs')
    def test_get_device_name_exception(self, mock_envs):
        mock_envs.VLLM_TPU_USING_PATHWAYS = False
        mock_device = MagicMock()
        mock_device.get_local_chips.side_effect = Exception("TPU Error")

        with patch.dict('sys.modules', {
                'tpu_info': MagicMock(),
                'tpu_info.device': mock_device
        }):
            assert TpuPlatform.get_device_name() == "TPU"

    def test_validate_request_random_seed(self):
        from vllm.sampling_params import SamplingParams, SamplingType
        params = MagicMock(spec=SamplingParams)
        params.sampling_type = SamplingType.RANDOM_SEED
        with pytest.raises(ValueError,
                           match="JAX does not support per-request seed"):
            TpuPlatform.validate_request(MagicMock(), params)

    def test_validate_request_valid(self):
        from vllm.sampling_params import SamplingParams, SamplingType
        params = MagicMock(spec=SamplingParams)
        params.sampling_type = SamplingType.GREEDY
        # Should execute cleanly without raising
        TpuPlatform.validate_request(MagicMock(), params)

    def test_get_attn_backend_cls_mla(self):
        with patch.dict('sys.modules',
                        {'tpu_inference.layers.vllm.backends': MagicMock()}):
            with patch(
                    "vllm.v1.attention.backends.registry.AttentionBackendEnum"
            ) as mock_attn_enum:
                mock_attn_enum.FLASH_ATTN_MLA = MagicMock()
                mock_attn_enum.FLASH_ATTN_MLA.get_path.return_value = "mla_path"

                config = MagicMock()
                config.use_mla = True

                res = TpuPlatform.get_attn_backend_cls(MagicMock(), config)
                assert res == "mla_path"

    def test_get_attn_backend_cls_fallback(self):
        with patch.dict('sys.modules',
                        {'tpu_inference.layers.vllm.backends': MagicMock()}):
            with patch(
                    "vllm.v1.attention.backends.registry.AttentionBackendEnum"
            ) as mock_attn_enum:
                mock_attn_enum.FLASH_ATTN = MagicMock()
                mock_attn_enum.FLASH_ATTN.get_path.return_value = "flash_path"

                config = MagicMock()
                config.use_mla = False

                selected = MagicMock()
                selected.name = "OTHER"

                res = TpuPlatform.get_attn_backend_cls(selected, config)
                assert res == "flash_path"

    @patch('tpu_inference.platforms.tpu_platform.vllm_envs')
    def test_check_and_update_config_pathways_assert(self, mock_envs,
                                                     vllm_config):
        mock_envs.VLLM_TPU_USING_PATHWAYS = True
        mock_envs.VLLM_ENABLE_V1_MULTIPROCESSING = True

        with pytest.raises(AssertionError,
                           match="VLLM_ENABLE_V1_MULTIPROCESSING must be 0"):
            TpuPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize("impl_type,resolved,expected_flag", [
        ("auto", "flax_nnx", False),
        ("flax_nnx", None, False),
        ("vllm", None, True),
    ])
    @patch("tpu_inference.platforms.tpu_platform.envs.TPU_MULTIHOST_BACKEND",
           "")
    @patch("tpu_inference.platforms.tpu_platform.ShardingConfigManager")
    @patch(
        "tpu_inference.core.sched.dp_scheduler.update_vllm_config_for_dp_scheduler"
    )
    def test_check_and_update_config_mm_device_do_normalize(
            self, mock_update, mock_sharding, vllm_config, impl_type, resolved,
            expected_flag):
        """mm_device_do_normalize must be forced off for JAX-native multimodal
        models: they consume the processor's pixel_values directly and have no
        device-side FusedInputNorm, so leaving it on feeds the ViT
        unnormalized pixels (silently wrong outputs). The vllm (torchax) path
        keeps the flag: FusedInputNorm lives in the vLLM model."""
        vllm_config.parallel_config.pipeline_parallel_size = 1
        vllm_config.scheduler_config.is_multimodal_model = True
        vllm_config.compilation_config.mode = "dummy"
        vllm_config.compilation_config.backend = ""
        vllm_config.model_config.max_model_len = 4096
        mm_cfg = MagicMock()
        mm_cfg.mm_device_do_normalize = True
        vllm_config.model_config.multimodal_config = mm_cfg

        with patch(
                "tpu_inference.platforms.tpu_platform.envs.MODEL_IMPL_TYPE",
                impl_type), \
             patch("tpu_inference.models.common.model_loader."
                   "resolve_model_architecture",
                   return_value=resolved):
            TpuPlatform.check_and_update_config(vllm_config)

        assert mm_cfg.mm_device_do_normalize == expected_flag

    @pytest.mark.parametrize("is_hybrid,unsupported,expected_prefix_caching", [
        (True, None, True),
        (True, "dp", True),
        (True, "spec", False),
        (True, "continue_decode", True),
        (False, None, True),
    ])
    @patch("tpu_inference.platforms.tpu_platform.envs.TPU_MULTIHOST_BACKEND",
           "")
    @patch("tpu_inference.platforms.tpu_platform.ShardingConfigManager")
    @patch(
        "tpu_inference.core.sched.dp_scheduler.update_vllm_config_for_dp_scheduler"
    )
    # The real patch rewrites vLLM's Scheduler for the rest of the pytest
    # process; tests/core/test_sched_utils.py then applies it a second time.
    @patch(
        "tpu_inference.core.sched.utils.patch_vllm_scheduler_for_continue_decode"
    )
    def test_check_and_update_config_hybrid_prefix_caching(
            self, mock_continue_decode_patch, mock_update, mock_sharding,
            vllm_config, is_hybrid, unsupported, expected_prefix_caching):
        """Hybrid (mamba/linear-attention) models keep prefix caching.

        Their recurrent state is addressed by block id in
        `mamba_cache_mode="align"`. It is turned off only for the setups that
        addressing scheme cannot serve, so those keep working rather than
        failing at runtime.
        """
        vllm_config.parallel_config.pipeline_parallel_size = 1
        vllm_config.scheduler_config.is_multimodal_model = False
        vllm_config.compilation_config.mode = "dummy"
        vllm_config.compilation_config.backend = ""
        vllm_config.model_config.is_hybrid = is_hybrid
        vllm_config.model_config.max_model_len = 4096
        vllm_config.cache_config.enable_prefix_caching = True
        # Simulate vLLM's hybrid config-verify having derived the mamba cache
        # fields from the prefix-caching-enabled state (post-init assignment
        # keeps user_specified_mamba_block_size False).
        set_mamba_prefix_caching(vllm_config.cache_config, True)
        vllm_config.cache_config.mamba_block_size = 256

        # check_and_update_config replaces sharding_config with the manager's
        # output, so the DP size has to come from the patched manager.
        mock_sharding.from_vllm_config.return_value.total_dp_size = (
            2 if unsupported == "dp" else 1)
        vllm_config.speculative_config = (SimpleNamespace(
            method="eagle3") if unsupported == "spec" else None)
        vllm_config.additional_config = {
            "enable_continue_decode": unsupported == "continue_decode"
        }

        TpuPlatform.check_and_update_config(vllm_config)

        assert (vllm_config.cache_config.enable_prefix_caching ==
                expected_prefix_caching)
        if not expected_prefix_caching:
            # Derived mamba fields must be reset to their prefix-caching-off
            # defaults or vLLM's "--mamba-block-size can only be set with
            # --enable-prefix-caching" validator rejects the config.
            assert not mamba_prefix_caching_enabled(vllm_config.cache_config)
            assert vllm_config.cache_config.mamba_block_size == 4096

    @patch("tpu_inference.platforms.tpu_platform.envs.TPU_MULTIHOST_BACKEND",
           "")
    @patch("tpu_inference.platforms.tpu_platform.ShardingConfigManager")
    @patch(
        "tpu_inference.core.sched.dp_scheduler.update_vllm_config_for_dp_scheduler"
    )
    def test_check_and_update_config_rejects_mamba_cache_mode_all(
            self, mock_update, mock_sharding, vllm_config):
        """'all' keeps a state per block of the sequence, not per request.

        The TPU pool is sized for resident state only, so accepting 'all'
        would hand out block ids past the end of each layer's array -- which
        JAX clips silently instead of raising. Fail at config time instead.
        """
        vllm_config.parallel_config.pipeline_parallel_size = 1
        vllm_config.scheduler_config.is_multimodal_model = False
        vllm_config.compilation_config.mode = "dummy"
        vllm_config.compilation_config.backend = ""
        vllm_config.model_config.is_hybrid = True
        vllm_config.cache_config.enable_prefix_caching = True
        vllm_config.cache_config.mamba_cache_mode = "all"
        vllm_config.speculative_config = None

        with pytest.raises(NotImplementedError,
                           match="'all' is not supported on TPU"):
            TpuPlatform.check_and_update_config(vllm_config)

    @patch("tpu_inference.platforms.tpu_platform.envs.TPU_MULTIHOST_BACKEND",
           "")
    @patch("tpu_inference.platforms.tpu_platform.ShardingConfigManager")
    @patch(
        "tpu_inference.core.sched.dp_scheduler.update_vllm_config_for_dp_scheduler"
    )
    def test_check_and_update_config_hybrid_prefix_match_unit_raises(
            self, mock_update, mock_sharding, vllm_config):
        vllm_config.parallel_config.pipeline_parallel_size = 1
        vllm_config.scheduler_config.is_multimodal_model = False
        vllm_config.compilation_config.mode = "dummy"
        vllm_config.compilation_config.backend = ""
        vllm_config.model_config.is_hybrid = True
        vllm_config.cache_config.enable_prefix_caching = True
        set_mamba_prefix_caching(vllm_config.cache_config, True)
        vllm_config.cache_config.block_size = 16
        vllm_config.cache_config.prefix_match_unit = 8
        vllm_config.speculative_config = None

        with pytest.raises(
                NotImplementedError,
                match=
                "Prefix match unit smaller than the block size is not supported"
        ):
            TpuPlatform.check_and_update_config(vllm_config)

    @patch("tpu_inference.platforms.tpu_platform.envs.TPU_MULTIHOST_BACKEND",
           "")
    @patch("tpu_inference.platforms.tpu_platform.ShardingConfigManager")
    @patch(
        "tpu_inference.core.sched.dp_scheduler.update_vllm_config_for_dp_scheduler"
    )
    def test_check_and_update_config_single_host_uni(self, mock_update,
                                                     mock_sharding,
                                                     vllm_config):
        vllm_config.parallel_config.pipeline_parallel_size = 1
        vllm_config.scheduler_config.is_multimodal_model = True
        vllm_config.scheduler_config.disable_chunked_mm_input = False
        vllm_config.compilation_config.mode = "dummy"
        vllm_config.compilation_config.backend = ""
        vllm_config.cache_config = None  # Skip block size checks to isolate logic

        TpuPlatform.check_and_update_config(vllm_config)

        assert vllm_config.parallel_config.distributed_executor_backend == "uni"
        assert vllm_config.scheduler_config.disable_chunked_mm_input is False

        mock_sharding.from_vllm_config.assert_called_once_with(vllm_config)
        assert vllm_config.sharding_config == mock_sharding.from_vllm_config.return_value
        mock_update.assert_called_once_with(vllm_config)

    @patch("tpu_inference.platforms.tpu_platform.envs.TPU_MULTIHOST_BACKEND",
           "")
    @patch("tpu_inference.platforms.tpu_platform.ShardingConfigManager")
    @patch(
        "tpu_inference.core.sched.dp_scheduler.update_vllm_config_for_dp_scheduler"
    )
    def test_check_and_update_config_single_host_multiproc(
            self, mock_update, mock_sharding, vllm_config):
        vllm_config.parallel_config.pipeline_parallel_size = 2
        vllm_config.cache_config = None

        with patch.dict(
                'sys.modules',
            {'tpu_inference.executors.multiproc_executor': MagicMock()}):
            from tpu_inference.executors.multiproc_executor import \
                MultiprocExecutor
            TpuPlatform.check_and_update_config(vllm_config)
            assert vllm_config.parallel_config.distributed_executor_backend == MultiprocExecutor

    @patch("tpu_inference.platforms.tpu_platform.envs.TPU_MULTIHOST_BACKEND",
           "ray")
    @patch("tpu_inference.platforms.tpu_platform.ShardingConfigManager")
    @patch(
        "tpu_inference.core.sched.dp_scheduler.update_vllm_config_for_dp_scheduler"
    )
    def test_check_and_update_config_ray_v2(self, mock_update, mock_sharding,
                                            vllm_config):
        vllm_config.cache_config = None

        with patch.dict(
                'sys.modules', {
                    'tpu_inference.executors.ray_distributed_executor_v2':
                    MagicMock(),
                    'vllm.v1.executor.ray_executor_v2': MagicMock()
                }):
            from tpu_inference.executors.ray_distributed_executor_v2 import \
                RayDistributedExecutorV2
            TpuPlatform.check_and_update_config(vllm_config)
            assert vllm_config.parallel_config.distributed_executor_backend == RayDistributedExecutorV2

    @patch("tpu_inference.platforms.tpu_platform.envs.TPU_MULTIHOST_BACKEND",
           "unknown_backend")
    @patch("tpu_inference.platforms.tpu_platform.ShardingConfigManager")
    @patch(
        "tpu_inference.core.sched.dp_scheduler.update_vllm_config_for_dp_scheduler"
    )
    def test_check_and_update_config_unknown(self, mock_update, mock_sharding,
                                             vllm_config):
        vllm_config.cache_config = None
        TpuPlatform.check_and_update_config(vllm_config)

        # Fallback behaviour defaults to `uni`
        assert vllm_config.parallel_config.distributed_executor_backend == "uni"

    @patch("tpu_inference.platforms.tpu_platform.envs.TPU_MULTIHOST_BACKEND",
           "")
    @patch("tpu_inference.platforms.tpu_platform.ShardingConfigManager")
    @patch(
        "tpu_inference.core.sched.dp_scheduler.update_vllm_config_for_dp_scheduler"
    )
    @patch("tpu_inference.platforms.tpu_platform.logger")
    def test_check_and_update_config_block_size(self, mock_logger, mock_update,
                                                mock_sharding, vllm_config):
        mock_pallas = MagicMock()
        mock_pallas.get_page_size.return_value = 16
        mock_pallas.get_min_page_size.return_value = 64

        vllm_config.cache_config = MagicMock()
        vllm_config.cache_config.user_specified_block_size = False
        vllm_config.cache_config.block_size = 16
        vllm_config.model_config.use_mla = False

        with patch.dict(
                'sys.modules', {
                    'tpu_inference.layers.vllm.backends.flash_attn':
                    MagicMock(PallasAttentionBackend=mock_pallas)
                }):
            TpuPlatform.check_and_update_config(vllm_config)
            # The test should check and update min_page_size and override block_size if min_page_size is larger
            assert vllm_config.cache_config.block_size == 64

    def test_update_block_size_for_backend(self, vllm_config):
        # Current implementation explicitly performs 'pass'. Ensure it returns safely.
        TpuPlatform.update_block_size_for_backend(vllm_config)

    @pytest.mark.parametrize("enable_batch_rpa,expected_block_size", [
        (True, 64),
        (False, 64),
    ])
    def test_update_block_size_for_backend_align_hybrid_block_size(
            self, vllm_config, enable_batch_rpa, expected_block_size):
        vllm_config.model_config.architecture = "Qwen3_5ForConditionalGeneration"
        vllm_config.model_config.is_hybrid = True
        vllm_config.model_config.use_mla = True
        vllm_config.model_config.get_num_kv_heads.return_value = 2
        vllm_config.model_config.get_head_size.return_value = 256
        vllm_config.model_config.dtype = torch.uint8
        vllm_config.parallel_config.tensor_parallel_size = 8
        vllm_config.cache_config.block_size = 64

        mock_backend = MagicMock()
        mock_backend.get_mamba_state_shape_from_config.return_value = ((3,
                                                                        1536),
                                                                       (8, 128,
                                                                        128))
        mock_backend.get_mamba_state_dtype_from_config.return_value = (
            torch.bfloat16, torch.float32)
        mock_backend.get_supported_kernel_block_sizes.return_value = [256]

        with patch.object(TpuPlatform, '_find_non_ssm_backends', return_value=[mock_backend]), \
             patch('vllm.model_executor.models.ModelRegistry.resolve_model_cls', return_value=(mock_backend, MagicMock())), \
             patch("tpu_inference.envs.USE_BATCHED_RPA_KERNEL", enable_batch_rpa):
            TpuPlatform.update_block_size_for_backend(vllm_config)

        assert vllm_config.cache_config.block_size == expected_block_size

    def test_update_block_size_for_backend_prefix_match_unit_raises(
            self, vllm_config):
        vllm_config.cache_config.block_size = 16
        vllm_config.cache_config.mamba_block_size = 16
        vllm_config.model_config.is_hybrid = True
        set_mamba_prefix_caching(vllm_config.cache_config, True)
        vllm_config.cache_config.prefix_match_unit = 8

        with pytest.raises(
                NotImplementedError,
                match=
                "Prefix match unit smaller than the block size is not supported"
        ):
            TpuPlatform.update_block_size_for_backend(vllm_config)

    @patch(
        "tpu_inference.core.hybrid_coordinator.maybe_install_hybrid_coordinator_hooks"
    )
    def test_update_block_size_for_backend_align_hooks_and_spec_limit(
            self, mock_maybe_install, vllm_config):
        """update_block_size_for_backend syncs mamba_block_size, installs
        hybrid coordinator hooks inside spawned EngineCoreProc, and rejects
        num_speculative_tokens >= block_size."""
        vllm_config.cache_config.block_size = 16
        vllm_config.cache_config.mamba_block_size = 32
        vllm_config.model_config.is_hybrid = True
        set_mamba_prefix_caching(vllm_config.cache_config, True)
        vllm_config.cache_config.prefix_match_unit = None

        TpuPlatform.update_block_size_for_backend(vllm_config)
        assert vllm_config.cache_config.mamba_block_size == 16
        mock_maybe_install.assert_called_once_with(vllm_config)

        vllm_config.speculative_config = SimpleNamespace(
            method="ngram", num_speculative_tokens=16)
        with pytest.raises(
                ValueError,
                match=r"num_speculative_tokens \(16\) < mamba_block_size \(16\)"
        ):
            TpuPlatform.update_block_size_for_backend(vllm_config)

    @pytest.mark.parametrize(
        "method,batched_rpa,pp_size,expect_align",
        [
            ("ngram", True, 1, True),
            ("ngram", False, 1, False),
            ("mtp", True, 1, True),
            ("mtp", False, 1, False),
            ("eagle3", True, 1, False),
            ("ngram", True, 2, False),
            ("mtp", True, 2, False),
        ],
    )
    @patch("tpu_inference.platforms.tpu_platform.envs.TPU_MULTIHOST_BACKEND",
           "")
    @patch("tpu_inference.platforms.tpu_platform.ShardingConfigManager")
    @patch(
        "tpu_inference.core.sched.dp_scheduler.update_vllm_config_for_dp_scheduler"
    )
    @patch(
        "tpu_inference.core.hybrid_coordinator.install_hybrid_coordinator_hooks"
    )
    def test_align_mode_kept_for_ngram_and_mtp_spec_decode_disabled_for_others(
            self, mock_install_hooks, mock_dp_update, mock_sharding,
            vllm_config, method, batched_rpa, pp_size, expect_align):
        """Mamba prefix caching (align mode) is supported with n-gram and MTP
        spec decode on PP=1 when USE_BATCHED_RPA_KERNEL=1, and disabled
        otherwise."""
        vllm_config.model_config.is_hybrid = True
        vllm_config.model_config.max_model_len = 2048
        vllm_config.parallel_config.pipeline_parallel_size = pp_size
        set_mamba_prefix_caching(vllm_config.cache_config, True)
        vllm_config.cache_config.mamba_block_size = 16
        vllm_config.cache_config.prefix_match_unit = None
        vllm_config.speculative_config = SimpleNamespace(
            method=method, num_speculative_tokens=3)

        with patch(
                "tpu_inference.executors.multiproc_executor.MultiprocExecutor"
        ), patch(
                "tpu_inference.platforms.tpu_platform.envs.USE_BATCHED_RPA_KERNEL",
                batched_rpa):
            TpuPlatform.check_and_update_config(vllm_config)

        assert vllm_config.cache_config.enable_prefix_caching is expect_align
        assert mamba_prefix_caching_enabled(
            vllm_config.cache_config, vllm_config.model_config) is expect_align
        if expect_align:
            assert vllm_config.cache_config.mamba_block_size == 16
            mock_install_hooks.assert_called_once_with(vllm_config)
        else:
            assert vllm_config.cache_config.mamba_block_size == 2048
            mock_install_hooks.assert_not_called()

    @pytest.mark.parametrize(
        "initial_async,method,expect_async",
        [
            (True, "ngram", False),
            (None, "ngram", False),
            (True, "eagle3", True),
            (True, None, True),
        ],
    )
    @patch("tpu_inference.platforms.tpu_platform.envs.TPU_MULTIHOST_BACKEND",
           "")
    @patch("tpu_inference.platforms.tpu_platform.ShardingConfigManager")
    def test_ngram_spec_decode_disables_async_scheduling_before_dp_scheduler(
            self, mock_sharding, vllm_config, initial_async, method,
            expect_async):
        """N-gram proposer runs synchronously on host CPU, so async_scheduling
        must be disabled before DPScheduler selects its per-rank scheduler."""
        from vllm.v1.core.sched.async_scheduler import AsyncScheduler
        from vllm.v1.core.sched.scheduler import Scheduler

        mock_sharding.from_vllm_config.return_value.total_dp_size = 2
        set_mamba_prefix_caching(vllm_config.cache_config, False)
        vllm_config.scheduler_config.async_scheduling = initial_async
        vllm_config.scheduler_config.scheduler_cls = None
        vllm_config.speculative_config = (SimpleNamespace(
            method=method, num_speculative_tokens=3)
                                          if method is not None else None)

        TpuPlatform.check_and_update_config(vllm_config)
        assert vllm_config.scheduler_config.async_scheduling is expect_async
        expected_cls = AsyncScheduler if expect_async else Scheduler
        assert (vllm_config.scheduler_config._original_scheduler_cls
                is expected_cls)

    def test_check_and_update_config_mla_checks(self):
        vllm_config = MagicMock()
        vllm_config.model_config.use_mla = True
        vllm_config.parallel_config.data_parallel_size = 1
        vllm_config.additional_config = {}

        expected_msg = r"MLA models require both the NEW_MODEL_DESIGN=1 environment.*"

        # Test both unset NEW_MODEL_DESIGN and unset additional_config to ensure they are both
        # required
        with patch("tpu_inference.envs.NEW_MODEL_DESIGN", False):
            with pytest.raises(ValueError, match=expected_msg):
                TpuPlatform.check_and_update_config(vllm_config)

        # Next, test set NEW_MODEL_DESIGN and unset additional_config to ensure it is required
        with patch("tpu_inference.envs.NEW_MODEL_DESIGN", True):
            vllm_config.additional_config = {}
            with pytest.raises(ValueError, match=expected_msg):
                TpuPlatform.check_and_update_config(vllm_config)

            # Test where sharding_strategy exists but missing `enable_dp_attention`
            vllm_config.additional_config = {
                "sharding": {
                    "sharding_strategy": {
                        "debug_key": True
                    }
                }
            }
            with pytest.raises(ValueError, match=expected_msg):
                TpuPlatform.check_and_update_config(vllm_config)

            # Test where `enable_dp_attention` exists but is explicitly set to False
            vllm_config.additional_config = {
                "sharding": {
                    "sharding_strategy": {
                        "enable_dp_attention": False
                    }
                }
            }
            with pytest.raises(ValueError, match=expected_msg):
                TpuPlatform.check_and_update_config(vllm_config)

        # Lastly, test both set NEW_MODEL_DESIGN and set additional_config -> success
        with patch("tpu_inference.envs.NEW_MODEL_DESIGN", True):
            with patch.object(TpuPlatform, "_initialize_sharding_config"):
                with patch("vllm.config.CompilationMode"):
                    vllm_config.additional_config = {
                        "sharding": {
                            "sharding_strategy": {
                                "enable_dp_attention": True
                            }
                        }
                    }
                    try:
                        TpuPlatform.check_and_update_config(vllm_config)
                    except Exception as e:
                        # We only care if it's the germane ValueError
                        if isinstance(e, ValueError) and ("MLA models require"
                                                          in str(e)):
                            pytest.fail(
                                f"MLA check failed even when config was correct: {e}"
                            )

    def test_check_and_update_config_mla_disabled_via_env(self, vllm_config):
        vllm_config.additional_config = {}

        mock_model_config = MagicMock(spec=ModelConfig)
        mock_model_config.is_deepseek_mla = True

        real_use_mla_getter = ModelConfig.use_mla.fget
        type(mock_model_config).use_mla = PropertyMock(
            side_effect=lambda: real_use_mla_getter(mock_model_config))

        vllm_config.model_config = mock_model_config

        with patch("vllm.envs.VLLM_MLA_DISABLE", True):
            # Assert vLLM logic evaluates to False as expected when env var is set
            assert vllm_config.model_config.use_mla is False

            # Neither NEW_MODEL_DESIGN nor enable_dp_attention are set
            # which should be fine since MLA is disabled
            with patch("tpu_inference.envs.NEW_MODEL_DESIGN", False):
                with patch.object(TpuPlatform, "_initialize_sharding_config"):
                    with patch("vllm.config.CompilationMode"):
                        try:
                            TpuPlatform.check_and_update_config(vllm_config)
                        except Exception as e:
                            if isinstance(e, ValueError
                                          ) and "MLA models require" in str(e):
                                pytest.fail(
                                    f"MLA check failed unexpectedly when VLLM_MLA_DISABLE was set: {e}"
                                )

    @staticmethod
    def _dp_config(data_parallel_size, enable_dp_attention, api_process_rank):
        vllm_config = MagicMock()
        vllm_config.parallel_config.data_parallel_size = data_parallel_size
        vllm_config.parallel_config._api_process_rank = api_process_rank
        vllm_config.additional_config = {
            "sharding": {
                "sharding_strategy": {
                    "enable_dp_attention": enable_dp_attention
                }
            }
        }
        return vllm_config

    @pytest.mark.parametrize(
        "api_rank,dp_size,dp_attn,pathways,expected",
        [
            (-1, 2, False, False, "1"),  # online serve (rank -1), DP>1 -> on
            (0, 2, False, False, "0"),  # offline LLM() (rank 0) -> off
            (-1, 1, False, False, "0"),  # no DP -> off
            (-1, 2, True, False, "0"),  # attention DP -> off
            (-1, 2, False, True, "0"),  # Pathways -> off
        ],
    )
    def test_resolve_multiprocess_dp_derives_when_unset(
            self, monkeypatch, api_rank, dp_size, dp_attn, pathways, expected):
        monkeypatch.delenv("TPU_MULTIPROCESS_DP", raising=False)
        monkeypatch.setattr(
            "tpu_inference.platforms.tpu_platform.vllm_envs."
            "VLLM_TPU_USING_PATHWAYS", pathways)
        vllm_config = self._dp_config(dp_size, dp_attn, api_rank)

        TpuPlatform._resolve_multiprocess_dp(vllm_config)

        # DP <= 1 is a no-op (left unset); otherwise it pins a concrete value.
        assert os.environ.get("TPU_MULTIPROCESS_DP") == (expected if dp_size
                                                         > 1 else None)

    @pytest.mark.parametrize("preset", ["0", "1"])
    def test_resolve_multiprocess_dp_preserves_explicit(
            self, monkeypatch, preset):
        # An explicit setting in a supported (online) context must not be
        # overwritten.
        monkeypatch.setenv("TPU_MULTIPROCESS_DP", preset)
        monkeypatch.setattr(
            "tpu_inference.platforms.tpu_platform.vllm_envs."
            "VLLM_TPU_USING_PATHWAYS", False)
        vllm_config = self._dp_config(data_parallel_size=2,
                                      enable_dp_attention=False,
                                      api_process_rank=-1)

        TpuPlatform._resolve_multiprocess_dp(vllm_config)

        assert os.environ["TPU_MULTIPROCESS_DP"] == preset

    def test_resolve_multiprocess_dp_explicit_online_worker_ok(
            self, monkeypatch):
        # An online API-server worker has _api_process_rank >= 0 (not -1) but
        # inherits the explicit "1"; it must NOT be misread as offline and must
        # not raise.
        monkeypatch.setenv("TPU_MULTIPROCESS_DP", "1")
        monkeypatch.setattr(
            "tpu_inference.platforms.tpu_platform.vllm_envs."
            "VLLM_TPU_USING_PATHWAYS", False)
        vllm_config = self._dp_config(data_parallel_size=2,
                                      enable_dp_attention=False,
                                      api_process_rank=2)

        TpuPlatform._resolve_multiprocess_dp(vllm_config)  # must not raise

        assert os.environ["TPU_MULTIPROCESS_DP"] == "1"

    @pytest.mark.parametrize(
        "dp_attn,pathways",
        [
            (True, False),  # attention DP
            (False, True),  # Pathways
        ])
    def test_resolve_multiprocess_dp_explicit_incompatible_raises(
            self, monkeypatch, dp_attn, pathways):
        # An explicit TPU_MULTIPROCESS_DP=1 with attention DP or on Pathways
        # must fail loudly rather than be silently downgraded.
        monkeypatch.setenv("TPU_MULTIPROCESS_DP", "1")
        monkeypatch.setattr(
            "tpu_inference.platforms.tpu_platform.vllm_envs."
            "VLLM_TPU_USING_PATHWAYS", pathways)
        vllm_config = self._dp_config(data_parallel_size=2,
                                      enable_dp_attention=dp_attn,
                                      api_process_rank=-1)

        with pytest.raises(ValueError, match="TPU_MULTIPROCESS_DP=1"):
            TpuPlatform._resolve_multiprocess_dp(vllm_config)

    def test_resolve_multiprocess_dp_explicit_incompatible_no_dp_ok(
            self, monkeypatch):
        # With DP <= 1 there is no multi-process DP, so an explicit opt-in in
        # an otherwise-unsupported context is irrelevant and must not raise.
        monkeypatch.setenv("TPU_MULTIPROCESS_DP", "1")
        vllm_config = self._dp_config(data_parallel_size=1,
                                      enable_dp_attention=True,
                                      api_process_rank=0)

        TpuPlatform._resolve_multiprocess_dp(vllm_config)  # must not raise

    @patch("tpu_inference.platforms.tpu_platform.ShardingConfigManager")
    @patch(
        "tpu_inference.core.sched.dp_scheduler.update_vllm_config_for_dp_scheduler"
    )
    @patch(
        "tpu_inference.core.sched.utils.patch_vllm_scheduler_for_continue_decode"
    )
    def test_check_and_update_config_continue_decode_success(
            self, mock_patch, mock_dp_update, mock_sharding, vllm_config):
        vllm_config.additional_config = {"enable_continue_decode": True}
        vllm_config.parallel_config.pipeline_parallel_size = 1
        vllm_config.model_config.runner_type = "generate"  # not pooling
        vllm_config.scheduler_config.async_scheduling = False
        vllm_config.cache_config = None

        TpuPlatform.check_and_update_config(vllm_config)

        mock_patch.assert_called_once()

    @pytest.mark.parametrize(
        "pp_size, runner_type, async_sched, spec_config, expected_error",
        [
            (2, "generate", False, None,
             "continue_decode is not supported with pipeline parallelism"),
            (1, "pooling", False, None,
             "continue_decode is not supported for pooling models"),
            (1, "generate", False, SimpleNamespace(method="eagle3"),
             "continue_decode is not supported with speculative decoding"),
        ],
    )
    @patch("tpu_inference.platforms.tpu_platform.ShardingConfigManager")
    @patch(
        "tpu_inference.core.sched.dp_scheduler.update_vllm_config_for_dp_scheduler"
    )
    @patch(
        "tpu_inference.core.sched.utils.patch_vllm_scheduler_for_continue_decode"
    )
    def test_check_and_update_config_continue_decode_errors(
        self,
        mock_patch,
        mock_dp_update,
        mock_sharding,
        vllm_config,
        pp_size,
        runner_type,
        async_sched,
        spec_config,
        expected_error,
    ):
        vllm_config.additional_config = {"enable_continue_decode": True}
        vllm_config.parallel_config.pipeline_parallel_size = pp_size
        vllm_config.model_config.runner_type = runner_type
        vllm_config.scheduler_config.async_scheduling = async_sched
        vllm_config.speculative_config = spec_config
        vllm_config.cache_config = None

        with pytest.raises(ValueError, match=expected_error):
            TpuPlatform.check_and_update_config(vllm_config)
        mock_patch.assert_not_called()


class TestTorchAcceleratorGetMemoryInfoShim:
    """tpu_platform patches torch.accelerator.get_memory_info at import time so
    the torchax path (PrivateUse1 "jax" device) answers from the JAX device
    instead of raising "PyTorch is not linked with support for jax devices"."""

    @staticmethod
    def _jax_device(stats):
        device = MagicMock()
        device.memory_stats.return_value = stats
        return device

    def test_shim_is_installed(self):
        import tpu_inference.platforms.tpu_platform as tpu_platform
        assert torch.accelerator.get_memory_info is (
            tpu_platform._patched_get_memory_info)

    def test_jax_device_error_falls_back_to_jax_memory_stats(self):
        import tpu_inference.platforms.tpu_platform as tpu_platform
        stats = {"bytes_limit": 1000, "bytes_in_use": 250}
        with patch.object(
                tpu_platform,
                "_orig_get_memory_info",
                side_effect=RuntimeError(
                    "PyTorch is not linked with support for jax devices")), \
             patch.object(tpu_platform.jax, "local_devices",
                          return_value=[self._jax_device(stats)]):
            assert torch.accelerator.get_memory_info() == (750, 1000)

    def test_missing_memory_stats_yields_zero_budget(self):
        import tpu_inference.platforms.tpu_platform as tpu_platform
        with patch.object(
                tpu_platform,
                "_orig_get_memory_info",
                side_effect=RuntimeError(
                    "PyTorch is not linked with support for jax devices")), \
             patch.object(tpu_platform.jax, "local_devices",
                          return_value=[self._jax_device(None)]):
            assert torch.accelerator.get_memory_info() == (0, 0)

    def test_unrelated_runtime_error_is_reraised(self):
        import tpu_inference.platforms.tpu_platform as tpu_platform
        with patch.object(tpu_platform,
                          "_orig_get_memory_info",
                          side_effect=RuntimeError("CUDA out of memory")), \
             pytest.raises(RuntimeError, match="CUDA out of memory"):
            torch.accelerator.get_memory_info()

    def test_success_path_passes_through(self):
        import tpu_inference.platforms.tpu_platform as tpu_platform
        with patch.object(tpu_platform,
                          "_orig_get_memory_info",
                          return_value=(1, 2)) as orig:
            assert torch.accelerator.get_memory_info(0) == (1, 2)
            orig.assert_called_once_with(0)


class TestDisableUniprocStartupThreadCap:
    """vllm#58946 startup thread cap is disabled for the TPU UniProc path."""

    def _fake_engine_utils(self, monkeypatch, with_helper=True):
        import contextlib
        import sys
        import types
        fake = types.ModuleType("vllm.v1.engine.utils")
        calls = []
        if with_helper:

            @contextlib.contextmanager
            def _orig(executor_class, local_engine_count):
                calls.append((executor_class, local_engine_count))
                yield

            fake._configure_uniproc_startup_threads = _orig
        monkeypatch.setitem(sys.modules, "vllm.v1.engine.utils", fake)
        return fake, calls

    def test_replaces_vllm_helper_with_noop(self, monkeypatch):
        import tpu_inference.platforms.tpu_platform as tpu_platform
        fake, calls = self._fake_engine_utils(monkeypatch)

        tpu_platform._disable_uniproc_startup_thread_cap()

        assert (fake._configure_uniproc_startup_threads
                is tpu_platform._no_uniproc_startup_threads)
        threads = torch.get_num_threads()
        with fake._configure_uniproc_startup_threads(object, 1):
            assert torch.get_num_threads() == threads
        assert calls == []

    def test_is_idempotent(self, monkeypatch):
        import tpu_inference.platforms.tpu_platform as tpu_platform
        fake, _ = self._fake_engine_utils(monkeypatch)

        tpu_platform._disable_uniproc_startup_thread_cap()
        tpu_platform._disable_uniproc_startup_thread_cap()

        assert (fake._configure_uniproc_startup_threads
                is tpu_platform._no_uniproc_startup_threads)

    def test_noop_when_vllm_has_no_helper(self, monkeypatch):
        import tpu_inference.platforms.tpu_platform as tpu_platform
        fake, _ = self._fake_engine_utils(monkeypatch, with_helper=False)

        tpu_platform._disable_uniproc_startup_thread_cap()

        assert not hasattr(fake, "_configure_uniproc_startup_threads")


class TestEnvOverrideSamplingParamsCircularImport:
    """`from vllm import SamplingParams` in a fresh process loads
    `vllm.sampling_params`, which imports `vllm.config` -> `current_platform`
    -> `tpu_inference.env_override` before `SamplingParams` is defined on
    `vllm.sampling_params`. `env_override` must not raise `AttributeError`
    (which `from vllm.platforms import current_platform` turns into
    `ImportError: cannot import name 'current_platform'`)."""

    def test_partially_initialized_sampling_params_does_not_raise(
            self, monkeypatch):
        import importlib
        import sys
        import types

        import tpu_inference.env_override as env_override

        fake_vllm = types.ModuleType("vllm")
        partial_sampling_params = types.ModuleType("vllm.sampling_params")
        fake_vllm.sampling_params = partial_sampling_params

        monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
        monkeypatch.setitem(sys.modules, "vllm.sampling_params",
                            partial_sampling_params)

        # Should not raise AttributeError when SamplingParams is not yet
        # defined on vllm.sampling_params.
        importlib.reload(env_override)

    def test_env_override_does_not_eagerly_import_vllm(self, monkeypatch):
        """Regression test for #3962: env_override must not eagerly import
        vllm or vllm.sampling_params, preventing circular import loops and
        opaque type re-registration errors during platform resolution."""
        import importlib
        import sys

        from tpu_inference import env_override

        monkeypatch.delitem(sys.modules, "vllm.sampling_params", raising=False)
        monkeypatch.delitem(sys.modules,
                            "vllm.utils.torch_utils",
                            raising=False)
        importlib.reload(env_override)
        assert "vllm.sampling_params" not in sys.modules
        assert "vllm.utils.torch_utils" not in sys.modules


class TestGqaHeadPadding:
    """Tests for opt-in GQA query-head padding (TPU_PAD_GQA_HEADS)."""

    @staticmethod
    def _make_vllm_config(
        *,
        num_attention_heads: int = 14,
        num_key_value_heads: int | None = 2,
        hidden_size: int = 896,
        tp_size: int = 8,
        quantization: str | None = None,
        use_mla: bool = False,
        lora_config: object | None = None,
        architectures: list[str] | None = None,
        separate_hf_config: bool = False,
        draft_model_config: object | None = None,
    ) -> SimpleNamespace:
        hf_text_kwargs: dict[str, object] = {
            "num_attention_heads": num_attention_heads,
            "hidden_size": hidden_size,
        }
        if num_key_value_heads is not None:
            hf_text_kwargs["num_key_value_heads"] = num_key_value_heads
        if architectures is not None:
            hf_text_kwargs["architectures"] = architectures
        hf_text_config = SimpleNamespace(**hf_text_kwargs)
        hf_config = (SimpleNamespace(**hf_text_kwargs)
                     if separate_hf_config else hf_text_config)
        model_config = SimpleNamespace(
            hf_text_config=hf_text_config,
            hf_config=hf_config,
            quantization=quantization,
            use_mla=use_mla,
        )
        speculative_config = (
            SimpleNamespace(draft_model_config=draft_model_config)
            if draft_model_config is not None else None)
        return SimpleNamespace(
            model_config=model_config,
            parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
            lora_config=lora_config,
            speculative_config=speculative_config,
        )

    def test_additional_env_vars_covers_tpu_pad_gqa_heads(self):
        assert "TPU_PAD_GQA_HEADS" in TpuPlatform.additional_env_vars
        assert "TPU_PAD_GQA_HEADS" in envs.environment_variables

    def test_gqa_head_padding_disabled_by_default(self, monkeypatch):
        monkeypatch.delenv("TPU_PAD_GQA_HEADS", raising=False)
        vllm_config = self._make_vllm_config()
        hf_text_config = vllm_config.model_config.hf_text_config
        TpuPlatform._maybe_pad_gqa_attention_heads(vllm_config)
        assert hf_text_config.num_attention_heads == 14
        assert not isinstance(hf_text_config.num_attention_heads,
                              _PaddedNumHeads)

    def test_gqa_head_padding_enabled_pads_to_tp_multiple(self, monkeypatch):
        monkeypatch.setenv("TPU_PAD_GQA_HEADS", "1")
        monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")
        vllm_config = self._make_vllm_config()
        hf_text_config = vllm_config.model_config.hf_text_config

        TpuPlatform._maybe_pad_gqa_attention_heads(vllm_config)
        assert hf_text_config.num_attention_heads == 16
        assert isinstance(hf_text_config.num_attention_heads, _PaddedNumHeads)
        assert hf_text_config.num_attention_heads.unpadded_num_heads == 14
        assert hf_text_config.head_dim == 64
        assert int(hf_text_config.hidden_size) == 896
        # Paired _PaddedHiddenSize // _PaddedNumHeads preserves head_dim (64)
        # while plain integer divisors (e.g. TP=16) keep standard floor div.
        assert hf_text_config.hidden_size // hf_text_config.num_attention_heads == 64
        assert hf_text_config.hidden_size // 16 == 56
        assert hf_text_config.hidden_size // 8 == 112
        assert divmod(hf_text_config.hidden_size, 16) == (56, 0)

        # Verify pickle and deepcopy roundtrips
        for copied_cfg in (
                copy.deepcopy(hf_text_config),
                pickle.loads(pickle.dumps(hf_text_config)),
        ):
            assert int(copied_cfg.hidden_size) == 896
            assert int(copied_cfg.num_attention_heads) == 16
            assert isinstance(copied_cfg.num_attention_heads, _PaddedNumHeads)
            assert copied_cfg.num_attention_heads.unpadded_num_heads == 14
            assert copied_cfg.hidden_size // copied_cfg.num_attention_heads == 64
            assert copied_cfg.hidden_size // 16 == 56

        # Verify idempotency on repeated invocation
        TpuPlatform._maybe_pad_gqa_attention_heads(vllm_config)
        assert hf_text_config.num_attention_heads == 16
        assert hf_text_config.num_attention_heads.unpadded_num_heads == 14

    def test_gqa_head_padding_qwen2_config_deepcopy_pickle_to_dict(
            self, monkeypatch):
        from transformers import Qwen2Config

        monkeypatch.setenv("TPU_PAD_GQA_HEADS", "1")
        monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")
        qwen_cfg = Qwen2Config(
            hidden_size=896,
            num_attention_heads=14,
            num_key_value_heads=2,
            num_hidden_layers=2,
            intermediate_size=4864,
        )
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=qwen_cfg,
                hf_config=qwen_cfg,
                quantization=None,
                use_mla=False,
            ),
            parallel_config=SimpleNamespace(tensor_parallel_size=8),
            lora_config=None,
            speculative_config=None,
        )

        TpuPlatform._maybe_pad_gqa_attention_heads(vllm_config)
        assert qwen_cfg.num_attention_heads == 16
        assert isinstance(qwen_cfg.num_attention_heads, _PaddedNumHeads)
        assert qwen_cfg.num_attention_heads.unpadded_num_heads == 14
        assert qwen_cfg.head_dim == 64
        assert qwen_cfg.hidden_size // qwen_cfg.num_attention_heads == 64
        assert qwen_cfg.hidden_size // 16 == 56

        deepcopied = copy.deepcopy(qwen_cfg)
        assert isinstance(deepcopied.num_attention_heads, _PaddedNumHeads)
        assert deepcopied.num_attention_heads.unpadded_num_heads == 14
        assert deepcopied.hidden_size // deepcopied.num_attention_heads == 64
        assert deepcopied.hidden_size // 16 == 56

        unpickled = pickle.loads(pickle.dumps(qwen_cfg))
        assert isinstance(unpickled.num_attention_heads, _PaddedNumHeads)
        assert unpickled.num_attention_heads.unpadded_num_heads == 14
        assert unpickled.hidden_size // unpickled.num_attention_heads == 64
        assert unpickled.hidden_size // 16 == 56

        as_dict = qwen_cfg.to_dict()
        assert as_dict["num_attention_heads"] == 16
        assert as_dict["hidden_size"] == 896
        assert as_dict["head_dim"] == 64
        parsed = json.loads(qwen_cfg.to_json_string())
        assert parsed["num_attention_heads"] == 16
        assert parsed["hidden_size"] == 896

    def test_gqa_head_padding_draft_model_config(self, monkeypatch):
        monkeypatch.setenv("TPU_PAD_GQA_HEADS", "1")
        monkeypatch.setenv("MODEL_IMPL_TYPE", "auto")
        monkeypatch.setenv("DRAFT_MODEL_IMPL_TYPE", "vllm")
        draft_hf = SimpleNamespace(
            num_attention_heads=14,
            num_key_value_heads=2,
            hidden_size=896,
            architectures=["Qwen2ForCausalLM"],
        )
        draft_model_config = SimpleNamespace(
            hf_text_config=draft_hf,
            hf_config=draft_hf,
            quantization=None,
            use_mla=False,
        )
        vllm_config = self._make_vllm_config(
            num_attention_heads=32,
            num_key_value_heads=8,
            hidden_size=4096,
            tp_size=8,
            draft_model_config=draft_model_config,
        )

        TpuPlatform._maybe_pad_gqa_attention_heads(vllm_config)
        assert vllm_config.model_config.hf_text_config.num_attention_heads == 32
        assert not isinstance(
            vllm_config.model_config.hf_text_config.num_attention_heads,
            _PaddedNumHeads)
        assert draft_hf.num_attention_heads == 16
        assert isinstance(draft_hf.num_attention_heads, _PaddedNumHeads)
        assert draft_hf.num_attention_heads.unpadded_num_heads == 14
        assert draft_hf.head_dim == 64

    def test_gqa_head_padding_does_not_mutate_separate_vlm_hf_config(
            self, monkeypatch):
        monkeypatch.setenv("TPU_PAD_GQA_HEADS", "1")
        monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")
        vllm_config = self._make_vllm_config(separate_hf_config=True)
        hf_text_config = vllm_config.model_config.hf_text_config
        hf_config = vllm_config.model_config.hf_config

        TpuPlatform._maybe_pad_gqa_attention_heads(vllm_config)
        assert hf_text_config.num_attention_heads == 16
        assert isinstance(hf_text_config.num_attention_heads, _PaddedNumHeads)
        assert hf_text_config.num_attention_heads.unpadded_num_heads == 14
        assert hf_config.num_attention_heads == 14
        assert not isinstance(hf_config.num_attention_heads, _PaddedNumHeads)

    def test_verify_with_parallel_config_hook_and_arch_config_refresh(
            self, monkeypatch):
        from vllm.config.model import ModelConfig as _VllmModelConfig

        class _FakeModelConfig:

            def __init__(self, num_heads: int = 14):
                self.hf_text_config = SimpleNamespace(
                    num_attention_heads=num_heads,
                    num_key_value_heads=2,
                    hidden_size=896,
                )
                self.hf_config = self.hf_text_config
                self.quantization = None
                self.use_mla = False
                self.arch_refresh_calls = 0
                self.model_arch_config = self.get_model_arch_config()

            def get_model_arch_config(self):
                self.arch_refresh_calls += 1
                return SimpleNamespace(
                    total_num_attention_heads=int(
                        self.hf_text_config.num_attention_heads))

            def verify_with_parallel_config(self, parallel_config):
                tp = parallel_config.tensor_parallel_size
                if self.model_arch_config.total_num_attention_heads % tp != 0:
                    raise ValueError(
                        "Total number of attention heads must be divisible by "
                        "tensor parallel size.")

        orig_verify = _VllmModelConfig.verify_with_parallel_config
        try:
            _VllmModelConfig.verify_with_parallel_config = (
                _FakeModelConfig.verify_with_parallel_config)

            # Unset default: hook does not pad and validation raises ValueError.
            monkeypatch.delenv("TPU_PAD_GQA_HEADS", raising=False)
            TpuPlatform.pre_register_and_update()
            cfg_disabled = _FakeModelConfig()
            with pytest.raises(ValueError, match="divisible"):
                _VllmModelConfig.verify_with_parallel_config(
                    cfg_disabled, SimpleNamespace(tensor_parallel_size=8))

            # Enabled: hook pads before validation and refreshes model_arch_config.
            monkeypatch.setenv("TPU_PAD_GQA_HEADS", "1")
            monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")
            TpuPlatform.pre_register_and_update()
            cfg_enabled = _FakeModelConfig()
            _VllmModelConfig.verify_with_parallel_config(
                cfg_enabled, SimpleNamespace(tensor_parallel_size=8))
            assert cfg_enabled.hf_text_config.num_attention_heads == 16
            assert cfg_enabled.model_arch_config.total_num_attention_heads == 16
            assert cfg_enabled.arch_refresh_calls == 2
        finally:
            _VllmModelConfig.verify_with_parallel_config = orig_verify

    def test_gqa_head_padding_rejects_flax_nnx_explicit_and_auto(
            self, monkeypatch):
        monkeypatch.setenv("TPU_PAD_GQA_HEADS", "1")

        # Explicit MODEL_IMPL_TYPE=flax_nnx fails fast.
        monkeypatch.setenv("MODEL_IMPL_TYPE", "flax_nnx")
        vllm_config = self._make_vllm_config(
            architectures=["Qwen2ForCausalLM"])
        with pytest.raises(ValueError, match="MODEL_IMPL_TYPE=vllm"):
            TpuPlatform._maybe_pad_gqa_attention_heads(vllm_config)
        assert vllm_config.model_config.hf_text_config.num_attention_heads == 14

        # Default MODEL_IMPL_TYPE=auto on Qwen2ForCausalLM resolves to flax_nnx
        # and fails fast without mutating hf_config.
        monkeypatch.setenv("MODEL_IMPL_TYPE", "auto")
        vllm_config_auto = self._make_vllm_config(
            architectures=["Qwen2ForCausalLM"])
        with pytest.raises(ValueError, match="MODEL_IMPL_TYPE=vllm"):
            TpuPlatform._maybe_pad_gqa_attention_heads(vllm_config_auto)
        assert (vllm_config_auto.model_config.hf_text_config.
                num_attention_heads == 14)

        # Draft model under default DRAFT_MODEL_IMPL_TYPE=auto fails fast.
        monkeypatch.setenv("DRAFT_MODEL_IMPL_TYPE", "auto")
        draft_hf = SimpleNamespace(
            num_attention_heads=14,
            num_key_value_heads=2,
            hidden_size=896,
            architectures=["Qwen2ForCausalLM"],
        )
        vllm_config_draft = self._make_vllm_config(
            num_attention_heads=32,
            num_key_value_heads=8,
            hidden_size=4096,
            draft_model_config=SimpleNamespace(
                hf_text_config=draft_hf,
                hf_config=draft_hf,
                quantization=None,
                use_mla=False,
            ),
        )
        with pytest.raises(ValueError, match="DRAFT_MODEL_IMPL_TYPE=vllm"):
            TpuPlatform._maybe_pad_gqa_attention_heads(vllm_config_draft)
        assert draft_hf.num_attention_heads == 14

    @pytest.mark.parametrize("quantization", ["awq", "fp8"])
    def test_gqa_head_padding_rejects_quantized_checkpoint(
            self, monkeypatch, quantization):
        monkeypatch.setenv("TPU_PAD_GQA_HEADS", "1")
        monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")
        vllm_config = self._make_vllm_config(quantization=quantization)
        with pytest.raises(ValueError, match="quantized"):
            TpuPlatform._maybe_pad_gqa_attention_heads(vllm_config)
        assert vllm_config.model_config.hf_text_config.num_attention_heads == 14

    def test_gqa_head_padding_rejects_use_mla(self, monkeypatch):
        monkeypatch.setenv("TPU_PAD_GQA_HEADS", "1")
        monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")
        vllm_config = self._make_vllm_config(use_mla=True)
        with pytest.raises(ValueError, match="MLA"):
            TpuPlatform._maybe_pad_gqa_attention_heads(vllm_config)

    def test_gqa_head_padding_rejects_lora_config(self, monkeypatch):
        monkeypatch.setenv("TPU_PAD_GQA_HEADS", "1")
        monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")
        vllm_config = self._make_vllm_config(
            lora_config=SimpleNamespace(max_loras=1))
        with pytest.raises(ValueError, match="LoRA"):
            TpuPlatform._maybe_pad_gqa_attention_heads(vllm_config)

    def test_gqa_head_padding_skips_heterogeneous_configs(
            self, monkeypatch, caplog):
        monkeypatch.setenv("TPU_PAD_GQA_HEADS", "1")
        monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")

        class _HeterogeneousConfig:
            num_attention_heads = 14
            hidden_size = 896

            @property
            def num_key_value_heads(self):
                raise RuntimeError("AmbiguousGlobalPerLayerAttributeError")

        cfg = _HeterogeneousConfig()
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=cfg,
                hf_config=cfg,
                quantization=None,
                use_mla=False,
            ),
            parallel_config=SimpleNamespace(tensor_parallel_size=8),
            lora_config=None,
            speculative_config=None,
        )
        TpuPlatform._maybe_pad_gqa_attention_heads(vllm_config)
        assert cfg.num_attention_heads == 14
        assert not isinstance(cfg.num_attention_heads, _PaddedNumHeads)

        # Also test explicit is_heterogeneous=True flag.
        vllm_config_flag = self._make_vllm_config()
        vllm_config_flag.model_config.hf_text_config.is_heterogeneous = True
        TpuPlatform._maybe_pad_gqa_attention_heads(vllm_config_flag)
        assert (vllm_config_flag.model_config.hf_text_config.
                num_attention_heads == 14)

    def test_gqa_head_padding_skips_mha_without_num_key_value_heads(
            self, monkeypatch):
        monkeypatch.setenv("TPU_PAD_GQA_HEADS", "1")
        monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")
        # MHA config omitting num_key_value_heads where orig_num_heads < tp_size
        # and tp_size % orig_num_heads == 0.
        vllm_config = self._make_vllm_config(
            num_attention_heads=4,
            num_key_value_heads=None,
            hidden_size=256,
            tp_size=8,
        )
        hf_text_config = vllm_config.model_config.hf_text_config
        TpuPlatform._maybe_pad_gqa_attention_heads(vllm_config)
        assert hf_text_config.num_attention_heads == 4
        assert not isinstance(hf_text_config.num_attention_heads,
                              _PaddedNumHeads)

    def test_gqa_head_padding_skips_ineligible_geometry(self, monkeypatch):
        monkeypatch.setenv("TPU_PAD_GQA_HEADS", "1")
        monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")
        # tp_size=3 is not divisible by num_key_value_heads=2.
        vllm_config = self._make_vllm_config(
            num_attention_heads=14,
            num_key_value_heads=2,
            hidden_size=896,
            tp_size=3,
        )
        hf_text_config = vllm_config.model_config.hf_text_config
        TpuPlatform._maybe_pad_gqa_attention_heads(vllm_config)
        assert hf_text_config.num_attention_heads == 14
        assert not isinstance(hf_text_config.num_attention_heads,
                              _PaddedNumHeads)

    def test_check_and_update_config_enforces_lora_and_role_after_verify_hook(
            self, monkeypatch):
        """End-to-end two-step startup sequence: verify_with_parallel_config
        pads hf_text_config first (without lora_config or target/draft role),
        then TpuPlatform.check_and_update_config enforces LoRA rejection and
        exact target/draft MODEL_IMPL_TYPE validation on the padded config."""
        from vllm.config.model import ModelConfig as _VllmModelConfig

        def _fake_verify(self, parallel_config):
            tp = parallel_config.tensor_parallel_size
            if self.hf_text_config.num_attention_heads % tp != 0:
                raise ValueError("num_attention_heads not divisible by tp")

        orig_verify = _VllmModelConfig.verify_with_parallel_config
        try:
            _VllmModelConfig.verify_with_parallel_config = _fake_verify
            monkeypatch.setenv("TPU_PAD_GQA_HEADS", "1")
            TpuPlatform.pre_register_and_update()

            # 1. LoRA rejection after verify_with_parallel_config pads.
            monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")
            monkeypatch.delenv("DRAFT_MODEL_IMPL_TYPE", raising=False)
            lora_vllm_cfg = self._make_vllm_config(
                lora_config=SimpleNamespace(max_loras=1))
            _VllmModelConfig.verify_with_parallel_config(
                lora_vllm_cfg.model_config, lora_vllm_cfg.parallel_config)
            assert (lora_vllm_cfg.model_config.hf_text_config.
                    num_attention_heads == 16)
            with pytest.raises(ValueError, match="LoRA"):
                TpuPlatform.check_and_update_config(lora_vllm_cfg)

            # 2. Deferred target role validation: DRAFT_MODEL_IMPL_TYPE=vllm
            # defers validation during verify_with_parallel_config, then
            # check_and_update_config rejects the flax_nnx target model.
            monkeypatch.setenv("MODEL_IMPL_TYPE", "flax_nnx")
            monkeypatch.setenv("DRAFT_MODEL_IMPL_TYPE", "vllm")
            target_bad_cfg = self._make_vllm_config(
                architectures=["Qwen2ForCausalLM"])
            _VllmModelConfig.verify_with_parallel_config(
                target_bad_cfg.model_config, target_bad_cfg.parallel_config)
            assert (target_bad_cfg.model_config.hf_text_config.
                    num_attention_heads == 16)
            with pytest.raises(ValueError, match="MODEL_IMPL_TYPE=vllm"):
                TpuPlatform.check_and_update_config(target_bad_cfg)

            # 3. Deferred draft role validation: MODEL_IMPL_TYPE=vllm defers
            # validation during verify_with_parallel_config, then
            # check_and_update_config rejects the flax_nnx draft model.
            monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")
            monkeypatch.setenv("DRAFT_MODEL_IMPL_TYPE", "flax_nnx")
            draft_hf = SimpleNamespace(
                num_attention_heads=14,
                num_key_value_heads=2,
                hidden_size=896,
                architectures=["Qwen2ForCausalLM"],
            )
            draft_model_config = SimpleNamespace(
                hf_text_config=draft_hf,
                hf_config=draft_hf,
                quantization=None,
                use_mla=False,
            )
            draft_bad_cfg = self._make_vllm_config(
                num_attention_heads=32,
                num_key_value_heads=8,
                hidden_size=4096,
                draft_model_config=draft_model_config,
            )
            _VllmModelConfig.verify_with_parallel_config(
                draft_model_config, draft_bad_cfg.parallel_config)
            assert draft_hf.num_attention_heads == 16
            with pytest.raises(ValueError, match="DRAFT_MODEL_IMPL_TYPE=vllm"):
                TpuPlatform.check_and_update_config(draft_bad_cfg)
        finally:
            _VllmModelConfig.verify_with_parallel_config = orig_verify
