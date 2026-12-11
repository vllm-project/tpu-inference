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

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm.config import (CacheConfig, ModelConfig, ParallelConfig,
                         SchedulerConfig, VllmConfig, set_current_vllm_config)
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.sampling_params import SamplingType
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_planning import (get_kv_cache_config_from_groups,
                                            get_kv_cache_groups)
from vllm.v1.core.single_type_kv_cache_manager import (FullAttentionManager,
                                                       MambaManager,
                                                       SlidingWindowManager)
from vllm.v1.kv_cache_interface import (AttentionSpec, KVCacheConfig,
                                        KVCacheGroup, KVCacheTensor, MambaSpec,
                                        MLAAttentionSpec)
from vllm.v1.request import Request

from tpu_inference import utils as common_utils
from tpu_inference.core.mamba_prefix_caching import (
    mamba_manager_params, mamba_prefix_caching_enabled,
    set_mamba_prefix_caching)
from tpu_inference.core.runner_slot_mamba import RunnerSlotMambaManager
from tpu_inference.layers.common.sharding import (ShardingAxisName,
                                                  ShardingAxisNameBase)
from tpu_inference.runner.input_batch import CachedRequestState
from tpu_inference.runner.kv_cache import (_get_mamba_cache_allocator,
                                           get_attention_page_size_bytes)
from tpu_inference.runner.kv_cache_manager import (
    DEFAULT_MAMBA_CACHE_MULTIPLIER, KVCacheManager, mamba_blocks_per_request,
    mamba_pool_size)
from tpu_inference.runner.tpu_runner import TPUModelRunner


class TestKVCacheManager:

    def _setup_runner(self, use_mla: bool = False):
        # Mock JAX dependencies
        self.mock_rng_key = MagicMock()

        self.mock_devices = [MagicMock(coords=i) for i in range(4)]
        self.mock_rng_key = MagicMock()

        # create 1x1 mesh
        devices = np.asarray(jax.devices()[:1])
        axis_names = ('data', 'attn_dp', 'model', 'expert')
        mesh_shape = (1, 1, 1, 1)
        self.mock_mesh = jax.sharding.Mesh(devices.reshape(mesh_shape),
                                           axis_names)

        with patch('jax.devices', return_value=self.mock_devices), \
             patch('jax.make_mesh', return_value=self.mock_mesh), \
             patch('jax.experimental.mesh_utils.create_device_mesh', return_value=self.mock_mesh), \
             patch('tpu_inference.runner.tpu_runner.TPUModelRunner._create_new_model_mesh', return_value=self.mock_mesh), \
             patch('tpu_inference.runner.tpu_runner.TPUModelRunner._init_mesh', return_value=self.mock_mesh), \
             patch('jax.random.key', return_value=self.mock_rng_key), \
             patch('tpu_inference.runner.tpu_runner.get_model', return_value=MagicMock()):

            model_config = ModelConfig()
            cache_config = CacheConfig(
                block_size=16,
                gpu_memory_utilization=0.9,
                cache_dtype="auto",
            )
            scheduler_config = SchedulerConfig(max_num_seqs=16,
                                               max_model_len=1024,
                                               is_encoder_decoder=False)
            parallel_config = ParallelConfig(
                pipeline_parallel_size=1,
                tensor_parallel_size=1,
            )
            vllm_config = VllmConfig(
                model_config=model_config,
                cache_config=cache_config,
                scheduler_config=scheduler_config,
                parallel_config=parallel_config,
                observability_config={},
                additional_config={},
            )
            self.runner = TPUModelRunner(vllm_config,
                                         devices=self.mock_devices)
            self.runner.mesh = self.mock_mesh

    @staticmethod
    def _make_group(layer_names, spec, manager_config=None):
        if manager_config is None:
            if isinstance(spec, MambaSpec):
                manager_config = MambaManager.config()
            else:
                manager_config = FullAttentionManager.config()
        return KVCacheGroup(
            kv_cache_specs={name: spec
                            for name in layer_names},
            manager_config=manager_config,
            block_size=spec.block_size,
            dcp_sharded=not isinstance(spec, MambaSpec),
        )

    def _create_mamba_kv_cache_config(self, num_blocks, page_size_bytes,
                                      layer_names):
        mamba_spec = MagicMock(spec=MambaSpec)
        mamba_spec.block_size = self.runner.vllm_config.cache_config.block_size
        mamba_spec.page_size_bytes = page_size_bytes
        mamba_spec.shapes = [(4, 128), (8, 64, 32)]
        mamba_spec.dtypes = [torch.bfloat16, torch.float32]

        kv_cache_groups = [
            self._make_group(layer_names, mamba_spec),
        ]
        kv_cache_tensors = [
            KVCacheTensor(
                size=num_blocks * page_size_bytes,
                layers=layer_names,
                layer_stride=num_blocks * page_size_bytes,
                block_stride=page_size_bytes,
            )
        ]
        return KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_groups,
        )

    @pytest.fixture(autouse=True)
    def setup_runner_fixture(self):
        self._setup_runner(use_mla=False)
        with set_current_vllm_config(self.runner.vllm_config):
            yield

    def test_insert_request_with_kv_cache(self):
        # This test refines the insertion test by first extracting a KV cache
        # using get_kv_cache_for_block_ids, simulating a prefill->decode
        # transfer, and then inserting it. This ensures the extraction and
        # insertion logic are compatible.

        # 1. ===== Setup source runner for prefill simulation =====
        self.runner.block_size = 64
        num_layers = 2
        num_kv_heads = 16
        head_size = 128
        num_blocks = 50
        # This is needed for the padding logic in insert_request_with_kv_cache
        self.runner.vllm_config.cache_config.num_gpu_blocks = num_blocks

        prompt_len = 64

        # Populate a source KV cache with data. This represents the state
        # of the prefill runner's KV cache.
        source_kv_cache_shape = (num_blocks, self.runner.block_size,
                                 2 * num_kv_heads // 2, 2, head_size)
        prod_val = int(np.prod(source_kv_cache_shape))
        source_kv_caches = [
            jnp.arange(prod_val,
                       dtype=jnp.bfloat16).reshape(source_kv_cache_shape),
            jnp.arange(prod_val, 2 * prod_val,
                       dtype=jnp.bfloat16).reshape(source_kv_cache_shape)
        ]
        self.runner.kv_caches = source_kv_caches

        # Create a mock for sampling_params to avoid TypeErrors in add_request
        mock_sampling_params = MagicMock()
        mock_sampling_params.sampling_type = SamplingType.GREEDY
        mock_sampling_params.temperature = 0.0
        mock_sampling_params.top_p = 1.0
        mock_sampling_params.top_k = -1  # Common value for greedy
        mock_sampling_params.min_tokens = 0
        mock_sampling_params.logprobs = None
        mock_sampling_params.logit_bias = None
        mock_sampling_params.allowed_token_ids = set()
        mock_sampling_params.bad_words_token_ids = None
        mock_sampling_params.all_stop_token_ids = set()

        # 2. ===== Simulate prefill execution state =====
        prefill_block_ids = [5]
        # Create a request state for prefill.
        prefill_request_state = CachedRequestState(
            req_id="test_req_1",
            prompt_token_ids=list(range(prompt_len)),
            prefill_token_ids=list(range(prompt_len)),
            output_token_ids=[],
            sampling_params=mock_sampling_params,
            block_ids=tuple([prefill_block_ids]),
            num_computed_tokens=0,
            lora_request=None,
            mm_features=[],
            pooling_params=None,
            generator=None,
        )

        # Add the request to the input_batch to simulate it being scheduled.
        self.runner.input_batch.add_request(prefill_request_state)

        # 3. ===== Extract KV cache using get_kv_cache_for_block_ids =====
        # Extract the full KV cache for the allocated block.
        full_block_kv_cache = self.runner.get_kv_cache_for_block_ids(
            block_ids=prefill_block_ids)

        # Since get_kv_cache_for_block_ids returns the full block, but the
        # prompt only fills part of it, we need to slice it to the actual
        # prompt length for the insertion test to be accurate.
        extracted_kv_cache_slices = [
            layer_cache[:prompt_len] for layer_cache in full_block_kv_cache
        ]

        # 4. ===== Setup destination runner for decode simulation =====
        # Reset runner state to simulate a fresh decode runner.
        self.runner.requests = {}
        req_index = self.runner.input_batch.remove_request("test_req_1")
        if req_index is not None:
            self.runner.input_batch.condense([req_index])

        # Initialize destination KV caches with zeros.
        dest_kv_cache_shape = (num_blocks, self.runner.block_size,
                               2 * num_kv_heads // 2, 2, head_size)
        self.runner.kv_caches = [
            jnp.zeros(dest_kv_cache_shape, dtype=jnp.bfloat16)
            for _ in range(num_layers)
        ]

        # Create a mock request as it would be after prefill + 1 token.
        decode_request = MagicMock(spec=Request)
        decode_request.request_id = "test_req_1"
        decode_request.num_tokens = prompt_len + 1  # Total tokens
        decode_request.num_computed_tokens = prompt_len
        decode_request.prompt_token_ids = list(range(prompt_len))
        decode_request.all_token_ids = [123, 232, 908]
        decode_request.output_token_ids = [100]
        decode_request.sampling_params = mock_sampling_params

        decode_request.lora_request = None
        decode_request.mm_kwargs, decode_request.mm_positions = [], []
        decode_request.pooling_params, decode_request.generator = None, None

        # Prepare the KV cache slices for insertion. They must be padded to the
        # full block size and have a leading dimension for the number of blocks.

        # Allocate new block IDs for the decode runner.
        decode_block_ids = [[10]]
        # 5. ===== Call the method to be tested =====
        self.runner.insert_request_with_kv_cache(decode_request,
                                                 extracted_kv_cache_slices,
                                                 decode_block_ids)

        # 6. ===== Assertions =====
        assert "test_req_1" in self.runner.requests
        assert "test_req_1" in self.runner.input_batch.req_id_to_index
        assert self.runner.requests[
            "test_req_1"].num_computed_tokens == prompt_len
        assert self.runner.requests["test_req_1"].output_token_ids == [908]

        # Verify the content of the inserted KV cache.
        target_block_id = decode_block_ids[0][0]
        for i, layer_kv_cache in enumerate(self.runner.kv_caches):
            updated_block_content = layer_kv_cache[target_block_id]

            # The extracted slice should be padded to the block size.
            padding_size = self.runner.block_size - prompt_len
            expected_padded_slice = jnp.pad(extracted_kv_cache_slices[i],
                                            ((0, padding_size), (0, 0), (0, 0),
                                             (0, 0)),
                                            mode='constant')
            np.testing.assert_array_equal(updated_block_content,
                                          expected_padded_slice)

    @pytest.mark.parametrize("num_kv_heads", [16, 32])
    @pytest.mark.parametrize("head_size", [64, 100, 200])
    def test_get_kv_cache_spec_with_compilation_cfg(self, num_kv_heads,
                                                    head_size):
        # tests we create kv cache spec from compilation config
        # create a static forward context with
        # 10 full attention layers +
        # 10 sliding window attention layers
        # 1 layer with shared kv cache.
        attn_type = AttentionType.DECODER
        sliding_window = 10
        static_forward_context = {}
        for i in range(10):
            static_forward_context[f'layer.{i}'] = MagicMock(
                spec=Attention,
                num_kv_heads=num_kv_heads,
                head_size=head_size,
                attn_type=attn_type,
                sliding_window=None,
                kv_sharing_target_layer_name=None,
            )
        for i in range(10, 20):
            static_forward_context[f'layer.{i}'] = MagicMock(
                spec=Attention,
                num_kv_heads=num_kv_heads,
                head_size=head_size,
                attn_type=attn_type,
                sliding_window=sliding_window,
                kv_sharing_target_layer_name=None,
            )
        static_forward_context['layer.20'] = MagicMock(
            spec=Attention,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            attn_type=attn_type,
            sliding_window=None,
            kv_sharing_target_layer_name='layer.0',
        )
        self.runner.vllm_config.compilation_config.static_forward_context = \
            static_forward_context

        layer_configs = self.runner.get_kv_cache_layer_configs()

        block_size = self.runner.vllm_config.cache_config.block_size
        num_kv_heads = common_utils.get_padded_num_heads(
            num_kv_heads, self.runner.mesh.shape["model"])
        head_size = common_utils.get_padded_head_dim(head_size)

        expected_attn_spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=torch.bfloat16,
            page_size_padded=get_attention_page_size_bytes(
                self.runner.mesh, block_size, num_kv_heads, head_size,
                self.runner.kv_cache_dtype, False))
        expected_full_attn_cfg = FullAttentionManager.layer_config(
            expected_attn_spec)
        expected_sliding_window_cfg = SlidingWindowManager.layer_config(
            expected_attn_spec, sliding_window=sliding_window)
        assert len(layer_configs) == 20
        for i in range(10):
            assert layer_configs[f'layer.{i}'] == expected_full_attn_cfg
        for i in range(10, 20):
            assert layer_configs[f'layer.{i}'] == expected_sliding_window_cfg
        assert 'layer.20' not in layer_configs
        assert self.runner.kv_cache_manager.shared_kv_cache_layers == {
            'layer.20': 'layer.0'
        }
        # Uniform head dims: no extra page padding.
        assert self.runner.kv_cache_manager._hybrid_uniform_page_size_bytes \
            is None

    def test_get_kv_cache_spec_with_compilation_cfg_propagates_is_draft(self):
        target_attn = MagicMock(
            spec=Attention,
            num_kv_heads=8,
            head_size=128,
            attn_type=AttentionType.DECODER,
            sliding_window=None,
            kv_sharing_target_layer_name=None,
            is_draft_layer=False,
        )
        draft_attn = MagicMock(
            spec=Attention,
            num_kv_heads=8,
            head_size=128,
            attn_type=AttentionType.DECODER,
            sliding_window=None,
            kv_sharing_target_layer_name=None,
            is_draft_layer=True,
        )
        self.runner.vllm_config.compilation_config.static_forward_context = {
            "layer.0": target_attn,
            "draft.0": draft_attn,
        }

        layer_configs = self.runner.get_kv_cache_layer_configs()
        assert layer_configs["layer.0"].is_draft is False
        assert layer_configs["draft.0"].is_draft is True

    def test_get_kv_cache_spec_with_compilation_cfg_mla(self):
        # tests we create kv cache spec from compilation config with mla
        self.runner.kv_cache_manager.use_mla = True

        # Mock hf_text_config to have kv_lora_rank and qk_rope_head_dim
        mock_hf_text_config = MagicMock()
        mock_hf_text_config.kv_lora_rank = 400
        mock_hf_text_config.qk_rope_head_dim = 40
        # kv_cache_manager calls compute_kv_share_map(),
        # which reads these attributes. MagicMock auto-creates them as
        # Mocks otherwise (truthy, not int) and breaks the `> 0` check.
        mock_hf_text_config.num_kv_shared_layers = 0
        mock_hf_text_config.layer_types = []
        self.runner.model_config.hf_text_config = mock_hf_text_config

        num_kv_heads = 16
        head_size = 512  # Aggregated padding amount may be passed to the model instead.
        expected_head_size = 640  # 640 = align(512, 128) + alignto(40, 128)
        attn_type = AttentionType.DECODER
        static_forward_context = {}
        # Mock one layer, as the logic is the same for all
        mock_attn_module = MagicMock(
            spec=Attention,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            attn_type=attn_type,
            sliding_window=None,
            kv_sharing_target_layer_name=None,
        )
        mock_attn_module.use_mla = True
        static_forward_context['layer.0'] = mock_attn_module
        self.runner.vllm_config.compilation_config.static_forward_context = \
            static_forward_context

        layer_configs = self.runner.get_kv_cache_layer_configs()

        assert len(layer_configs) == 1
        layer_cfg = layer_configs['layer.0']
        assert layer_cfg.manager_cls is FullAttentionManager
        spec = layer_cfg.spec
        assert isinstance(spec, MLAAttentionSpec)
        assert spec.num_kv_heads == 1
        assert spec.head_size == expected_head_size

    # Gemma 4 style layout, scaled down: sliding-window layers with many small
    # KV heads, full-attention layers with few large KV heads.
    _SLIDING_KV_HEADS, _SLIDING_HEAD_SIZE = 16, 256
    _FULL_KV_HEADS, _FULL_HEAD_SIZE = 4, 512
    _SLIDING_WINDOW = 64

    def _make_mixed_head_dim_layers(self, sliding_window=_SLIDING_WINDOW):
        """Builds 4 sliding + 2 full-attention layers with different head
        dims, plus one KV-sharing sliding layer."""
        layers = {}
        for i in range(6):
            is_sliding = i < 4
            layers[f'layer.{i}'] = MagicMock(
                spec=Attention,
                num_kv_heads=(self._SLIDING_KV_HEADS
                              if is_sliding else self._FULL_KV_HEADS),
                head_size=(self._SLIDING_HEAD_SIZE
                           if is_sliding else self._FULL_HEAD_SIZE),
                attn_type=AttentionType.DECODER,
                sliding_window=sliding_window if is_sliding else None,
                kv_sharing_target_layer_name=None,
            )
        layers['layer.shared'] = MagicMock(
            spec=Attention,
            num_kv_heads=self._SLIDING_KV_HEADS,
            head_size=self._SLIDING_HEAD_SIZE,
            attn_type=AttentionType.DECODER,
            sliding_window=sliding_window,
            kv_sharing_target_layer_name='layer.0',
        )
        return layers

    def _attn_page_size(self, num_kv_heads: int, head_size: int) -> int:
        return get_attention_page_size_bytes(
            self.runner.mesh, self.runner.vllm_config.cache_config.block_size,
            common_utils.get_padded_num_heads(num_kv_heads,
                                              self.runner.mesh.shape["model"]),
            common_utils.get_padded_head_dim(head_size),
            self.runner.kv_cache_dtype, False)

    @pytest.fixture
    def mixed_head_dims_enabled(self, monkeypatch):
        """Opts in to keeping sliding window with mixed head dims."""
        monkeypatch.setenv("USE_FULL_KVCACHE_FOR_SLIDING_WINDOW", "0")

    @pytest.mark.usefixtures("mixed_head_dims_enabled")
    def test_get_kv_cache_spec_mixed_head_dims_keeps_sliding_window(self):
        layers = self._make_mixed_head_dim_layers()
        self.runner.vllm_config.compilation_config.static_forward_context = \
            layers

        layer_configs = self.runner.get_kv_cache_layer_configs()

        sliding_page = self._attn_page_size(self._SLIDING_KV_HEADS,
                                            self._SLIDING_HEAD_SIZE)
        full_page = self._attn_page_size(self._FULL_KV_HEADS,
                                         self._FULL_HEAD_SIZE)
        assert sliding_page != full_page
        expected_page = sliding_page + full_page
        manager = self.runner.kv_cache_manager
        assert manager._hybrid_uniform_page_size_bytes == expected_page

        assert len(layer_configs) == 6
        for i in range(4):
            layer_cfg = layer_configs[f'layer.{i}']
            assert layer_cfg.manager_cls is SlidingWindowManager
            assert layer_cfg.manager_config.params.sliding_window == \
                self._SLIDING_WINDOW
            spec = layer_cfg.spec
            assert type(spec) is AttentionSpec
            assert spec.num_kv_heads == self._SLIDING_KV_HEADS
            assert spec.head_size == self._SLIDING_HEAD_SIZE
            assert spec.page_size_padded == expected_page
        for i in range(4, 6):
            layer_cfg = layer_configs[f'layer.{i}']
            assert layer_cfg.manager_cls is FullAttentionManager
            spec = layer_cfg.spec
            assert type(spec) is AttentionSpec
            assert spec.num_kv_heads == self._FULL_KV_HEADS
            assert spec.head_size == self._FULL_HEAD_SIZE
            assert spec.page_size_padded == expected_page
        # vLLM requires one page size across groups.
        assert {cfg.spec.page_size_bytes
                for cfg in layer_configs.values()} == {expected_page}
        assert 'layer.shared' not in layer_configs
        assert self.runner.kv_cache_manager.shared_kv_cache_layers == {
            'layer.shared': 'layer.0'
        }

    @pytest.mark.parametrize("reason",
                             ["default_off", "hybrid_manager_disabled"])
    def test_get_kv_cache_spec_mixed_head_dims_fallback(
            self, monkeypatch, reason):
        # By default (full KV cache for sliding-window layers), and with a
        # disabled hybrid KV cache manager even when opted in, sliding window
        # is off and all layers are full attention with their own page size.
        if reason == "default_off":
            monkeypatch.delenv("USE_FULL_KVCACHE_FOR_SLIDING_WINDOW",
                               raising=False)
        else:
            monkeypatch.setenv("USE_FULL_KVCACHE_FOR_SLIDING_WINDOW", "0")
            monkeypatch.setattr(self.runner.vllm_config.scheduler_config,
                                "disable_hybrid_kv_cache_manager", True)
        layers = self._make_mixed_head_dim_layers()
        self.runner.vllm_config.compilation_config.static_forward_context = \
            layers

        layer_configs = self.runner.get_kv_cache_layer_configs()

        assert self.runner.kv_cache_manager._hybrid_uniform_page_size_bytes \
            is None
        assert len(layer_configs) == 6
        for i in range(6):
            layer_cfg = layer_configs[f'layer.{i}']
            assert layer_cfg.manager_cls is FullAttentionManager
            spec = layer_cfg.spec
            assert type(spec) is AttentionSpec
            assert spec.page_size_padded == self._attn_page_size(
                layers[f'layer.{i}'].num_kv_heads,
                layers[f'layer.{i}'].head_size)
            assert layers[f'layer.{i}'].sliding_window is None

    @pytest.mark.usefixtures("mixed_head_dims_enabled")
    def test_get_kv_cache_spec_mixed_head_dims_without_sliding_window(self):
        # Mixed head dims but no sliding-window layer: nothing to keep, so the
        # page sizes are left alone.
        layers = self._make_mixed_head_dim_layers(sliding_window=None)
        self.runner.vllm_config.compilation_config.static_forward_context = \
            layers

        layer_configs = self.runner.get_kv_cache_layer_configs()

        assert self.runner.kv_cache_manager._hybrid_uniform_page_size_bytes \
            is None
        for i in range(6):
            layer_cfg = layer_configs[f'layer.{i}']
            assert layer_cfg.manager_cls is FullAttentionManager
            spec = layer_cfg.spec
            assert type(spec) is AttentionSpec
            assert spec.page_size_padded == self._attn_page_size(
                layers[f'layer.{i}'].num_kv_heads,
                layers[f'layer.{i}'].head_size)

    @pytest.mark.usefixtures("mixed_head_dims_enabled")
    def test_get_kv_cache_spec_mixed_head_dims_mla_unaffected(self):
        self.runner.kv_cache_manager.use_mla = True
        mock_hf_text_config = MagicMock()
        mock_hf_text_config.kv_lora_rank = 512
        mock_hf_text_config.qk_rope_head_dim = 64
        mock_hf_text_config.num_kv_shared_layers = 0
        mock_hf_text_config.layer_types = []
        self.runner.model_config.hf_text_config = mock_hf_text_config
        layers = self._make_mixed_head_dim_layers()
        self.runner.vllm_config.compilation_config.static_forward_context = \
            layers

        layer_configs = self.runner.get_kv_cache_layer_configs()

        assert self.runner.kv_cache_manager._hybrid_uniform_page_size_bytes \
            is None
        assert len(layer_configs) == 6
        assert all(
            isinstance(cfg.spec, MLAAttentionSpec)
            for cfg in layer_configs.values())

    @pytest.mark.usefixtures("mixed_head_dims_enabled")
    def test_pad_pages_for_mixed_head_dims_skips_mamba(self):
        layers = self._make_mixed_head_dim_layers()
        layers['linear_attn'] = MagicMock(spec=MambaBase)

        manager = self.runner.kv_cache_manager
        assert not manager._maybe_pad_pages_for_mixed_head_dims(layers)
        assert manager._hybrid_uniform_page_size_bytes is None

    @pytest.mark.usefixtures("mixed_head_dims_enabled")
    def test_initialize_kv_cache_mixed_head_dims_matches_num_blocks(self):
        # The TPU allocation for the padded specs must cover exactly the
        # blocks vLLM budgets for.
        layers = self._make_mixed_head_dim_layers()
        self.runner.vllm_config.compilation_config.static_forward_context = \
            layers
        layer_configs = self.runner.get_kv_cache_layer_configs()
        page_size = self.runner.kv_cache_manager._hybrid_uniform_page_size_bytes
        sliding_page = self._attn_page_size(self._SLIDING_KV_HEADS,
                                            self._SLIDING_HEAD_SIZE)
        full_page = self._attn_page_size(self._FULL_KV_HEADS,
                                         self._FULL_HEAD_SIZE)

        # vLLM groups 4 sliding + 2 full layers into 2 sliding groups and 1
        # full group of 2 layers each; every group aliases the same bytes,
        # sized with the uniform page size.
        num_blocks = 100
        layers_per_group = 2
        group_layers = [['layer.0', 'layer.1'], ['layer.2', 'layer.3'],
                        ['layer.4', 'layer.5']]
        kv_cache_groups = [
            KVCacheGroup.from_layers({n: layer_configs[n]
                                      for n in names})
            for names in group_layers
        ]
        tensor_size = layers_per_group * num_blocks * page_size
        kv_cache_tensors = [
            KVCacheTensor(
                size=tensor_size,
                layers=names,
                layer_stride=num_blocks * page_size,
                block_stride=page_size,
                offset=0,
            ) for names in group_layers
        ]
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_groups,
        )

        self.runner.initialize_kv_cache(kv_cache_config)

        # One array per (layer slot, shape): 2 slots x 2 shapes, each with
        # num_blocks blocks, filling exactly the bytes vLLM reserved.
        kv_caches = self.runner.kv_caches
        assert len(kv_caches) == 2 * layers_per_group
        assert all(cache.shape[0] == num_blocks for cache in kv_caches)
        total_bytes = sum(cache.nbytes for cache in kv_caches)
        assert total_bytes == (num_blocks * layers_per_group *
                               (sliding_page + full_page))
        assert total_bytes == tensor_size

        # Same-shape sliding layers in different groups share an array; the
        # full-attention layers get their own.
        index = self.runner.layer_name_to_kvcache_index
        for j in range(layers_per_group):
            sliding_idx = index[group_layers[0][j]]
            full_idx = index[group_layers[2][j]]
            assert index[group_layers[1][j]] == sliding_idx
            assert full_idx != sliding_idx
            assert kv_caches[sliding_idx].nbytes == num_blocks * sliding_page
            assert kv_caches[full_idx].nbytes == num_blocks * full_page
        assert len({index[name] for name in group_layers[2]}) == 2
        assert index['layer.shared'] == index['layer.0']

    # Attention layouts as (num_layers, num_kv_heads, head_size, sliding)
    # per attention type (`sliding` is bool or an explicit window size), and
    # whether every layer slot holds every shape (then the allocation fills
    # vLLM's budget exactly; otherwise it stays below it).
    _MIXED_KV_LAYOUTS = {
        # Gemma 4 ratio: 5 sliding layers per full-attention layer.
        "gemma4_ratio": ([(10, 16, 256, True), (2, 4, 512, False)], True),
        # Head dims and head counts that the TPU pads.
        "padded_dims": ([(4, 3, 80, True), (2, 1, 192, False)], True),
        # Three distinct shapes: two sliding-window shapes sharing one window
        # size (vLLM buckets them together so each slot holds only one of the
        # two sliding shapes plus the full shape) and one with distinct
        # windows (separate buckets so every slot holds all three shapes).
        "three_shapes": ([(4, 8, 128, True), (4, 2, 256, True),
                          (2, 4, 512, False)], False),
        "three_shapes_distinct_windows": ([(4, 8, 128, 64), (4, 2, 256, 128),
                                           (2, 4, 512, False)], True),
        # Full-attention layers are the majority and have the smaller pages.
        "full_majority": ([(2, 4, 512, True), (6, 2, 128, False)], True),
        # 5 sliding + 2 full: vLLM forms sliding groups of 2, 2 and 1 layers.
        "single_layer_group": ([(5, 16, 256, True), (2, 4, 512, False)], True),
        # 4 sliding + 3 full: vLLM pads the full group to 4 layers, so the
        # last slot holds only the sliding shape.
        "padded_group": ([(4, 16, 256, True), (3, 4, 512, False)], False),
    }

    def _make_layers_from_layout(self, layout, sliding_window=64):
        """Builds attention layers per `layout`, plus a KV-sharing layer."""

        def _win(sliding):
            if isinstance(sliding, bool):
                return sliding_window if sliding else None
            return sliding

        layers = {}
        for num_layers, num_kv_heads, head_size, sliding in layout:
            for _ in range(num_layers):
                layers[f'layer.{len(layers)}'] = MagicMock(
                    spec=Attention,
                    num_kv_heads=num_kv_heads,
                    head_size=head_size,
                    attn_type=AttentionType.DECODER,
                    sliding_window=_win(sliding),
                    kv_sharing_target_layer_name=None,
                )
        num_kv_heads, head_size, sliding = layout[0][1:]
        layers['layer.shared'] = MagicMock(
            spec=Attention,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            attn_type=AttentionType.DECODER,
            sliding_window=_win(sliding),
            kv_sharing_target_layer_name='layer.0',
        )
        return layers

    @pytest.mark.usefixtures("mixed_head_dims_enabled")
    @pytest.mark.parametrize("block_size", [16, 64])
    @pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
    @pytest.mark.parametrize("layout_name", list(_MIXED_KV_LAYOUTS))
    def test_mixed_head_dims_allocation_within_vllm_budget(
            self, layout_name, kv_dtype, block_size):
        """The TPU allocation stays within the bytes vLLM plans for.

        Runs the padded specs through vLLM's own grouping and KV cache
        planning, then checks the invariant documented in
        `_maybe_pad_pages_for_mixed_head_dims` on the arrays that
        `initialize_kv_cache` actually allocates.
        """
        layout, every_slot_full = self._MIXED_KV_LAYOUTS[layout_name]
        vllm_config = self.runner.vllm_config
        vllm_config.cache_config.block_size = block_size
        # What vLLM resolves for specs of mixed shapes when the backend does
        # not declare a layout.
        vllm_config.cache_config.kv_cache_layout = "LBNHC"
        self.runner.kv_cache_dtype = kv_dtype
        layers = self._make_layers_from_layout(layout)
        vllm_config.compilation_config.static_forward_context = layers

        layer_configs = self.runner.get_kv_cache_layer_configs()
        manager = self.runner.kv_cache_manager
        # Specs carry the padded shapes; key the TPU page sizes by them.
        tp_size = self.runner.mesh.shape["model"]
        page_size_of = {
            (common_utils.get_padded_num_heads(heads, tp_size),
             common_utils.get_padded_head_dim(size)):
            self._attn_page_size(heads, size)
            for _, heads, size, _ in layout
        }
        padded_page = sum(page_size_of.values())
        assert manager._hybrid_uniform_page_size_bytes == padded_page
        assert all(cfg.spec.page_size_bytes == padded_page
                   for cfg in layer_configs.values())

        groups = get_kv_cache_groups(vllm_config, layer_configs)
        max_group_len = max(len(g.layer_names) for g in groups)
        num_blocks = 8
        kv_cache_config = get_kv_cache_config_from_groups(
            vllm_config, groups, num_blocks)
        assert kv_cache_config.num_blocks == num_blocks
        reserved = max(t.size for t in kv_cache_config.kv_cache_tensors)

        self.runner.initialize_kv_cache(kv_cache_config)

        kv_caches = self.runner.kv_caches
        index = self.runner.layer_name_to_kvcache_index
        # Every layer gets an array of its own shape with num_blocks blocks.
        for name, cfg in layer_configs.items():
            spec = cfg.spec
            cache = kv_caches[index[name]]
            assert cache.shape[0] == num_blocks
            assert cache.nbytes == num_blocks * page_size_of[
                (spec.num_kv_heads, spec.head_size)]
        assert index['layer.shared'] == index['layer.0']

        # Group the arrays by the byte region (layer slot) vLLM placed their
        # layers in; all KV cache groups alias these regions.
        arrays_per_region = {}
        for tensor in kv_cache_config.kv_cache_tensors:
            for j, name in enumerate(tensor.layers):
                region = tensor.offset + j * tensor.layer_stride
                arrays_per_region.setdefault(region, set()).add(index[name])
        assert len(arrays_per_region) == max_group_len
        region_budget = num_blocks * padded_page
        all_full = True
        for region, arrays in arrays_per_region.items():
            used = sum(kv_caches[i].nbytes for i in arrays)
            assert used <= region_budget, region
            all_full &= used == region_budget
        # Layers in different slots never share an array.
        assert sum(len(a) for a in arrays_per_region.values()) == len(
            {index[name]
             for name in layer_configs})
        assert all_full == every_slot_full

        total = sum(cache.nbytes for cache in kv_caches)
        assert total <= reserved
        assert (total == reserved) == every_slot_full

    @pytest.mark.usefixtures("mixed_head_dims_enabled")
    def test_mixed_head_dims_budget_check_raises_before_allocating(self):
        """Any allocation larger than vLLM's plan is rejected up front."""
        layout = self._MIXED_KV_LAYOUTS["gemma4_ratio"][0]
        vllm_config = self.runner.vllm_config
        vllm_config.cache_config.kv_cache_layout = "LBNHC"
        vllm_config.compilation_config.static_forward_context = \
            self._make_layers_from_layout(layout)
        layer_configs = self.runner.get_kv_cache_layer_configs()
        groups = get_kv_cache_groups(vllm_config, layer_configs)
        num_blocks = 8
        kv_cache_config = get_kv_cache_config_from_groups(
            vllm_config, groups, num_blocks)

        # Simulate the allocator using one byte more per page than the specs
        # report.
        def larger_page(*args, **kwargs):
            return get_attention_page_size_bytes(*args, **kwargs) + 1

        with patch('tpu_inference.runner.kv_cache_manager.'
                   'get_attention_page_size_bytes',
                   side_effect=larger_page), \
             patch('tpu_inference.runner.kv_cache_manager.'
                   'create_kv_caches') as mock_create, \
             pytest.raises(RuntimeError, match="exceeds the bytes vLLM"):
            self.runner.initialize_kv_cache(kv_cache_config)
        mock_create.assert_not_called()

    def test_get_kv_cache_spec_without_compilation_cfg(self):
        # tests if there's no compilation config, we use full attention kv
        # cache for each layer.
        model_config = self.runner.vllm_config.model_config
        parallel_config = self.runner.vllm_config.parallel_config
        head_size = model_config.get_head_size()
        num_kv_heads = model_config.get_total_num_kv_heads()
        num_layers = model_config.get_num_layers(parallel_config)

        self.runner.vllm_config.compilation_config.static_forward_context = {}
        layer_configs = self.runner.get_kv_cache_layer_configs()

        assert len(layer_configs) == num_layers
        block_size = self.runner.vllm_config.cache_config.block_size
        num_kv_heads = common_utils.get_padded_num_heads(
            num_kv_heads, self.runner.mesh.shape["model"])
        head_size = common_utils.get_padded_head_dim(head_size)
        expected_full_attn_cfg = FullAttentionManager.layer_config(
            AttentionSpec(block_size=block_size,
                          num_kv_heads=num_kv_heads,
                          head_size=head_size,
                          dtype=torch.bfloat16,
                          page_size_padded=get_attention_page_size_bytes(
                              self.runner.mesh, block_size, num_kv_heads,
                              head_size, self.runner.kv_cache_dtype, False)))
        for i in range(num_layers):
            assert layer_configs[f'layer.{i}'] == expected_full_attn_cfg
        assert len(self.runner.kv_cache_manager.shared_kv_cache_layers) == 0

    def test_get_kv_cache_spec_without_compilation_cfg_ngram_spec_decode(self):
        # Model-free speculative decoding (e.g. ngram) sets speculative_config
        # with draft_model_config=None; get_kv_cache_layer_configs must skip
        # draft layer registration instead of dereferencing
        # draft_model_config.hf_config.
        model_config = self.runner.vllm_config.model_config
        parallel_config = self.runner.vllm_config.parallel_config
        num_layers = model_config.get_num_layers(parallel_config)

        self.runner.vllm_config.compilation_config.static_forward_context = {}
        self.runner.speculative_config = MagicMock(
            method="ngram",
            draft_model_config=None,
        )
        layer_configs = self.runner.get_kv_cache_layer_configs()

        assert len(layer_configs) == num_layers
        for i in range(num_layers):
            assert f"layer.{i}" in layer_configs
        assert len(self.runner.kv_cache_manager.shared_kv_cache_layers) == 0

    def test_get_kv_cache_spec_without_compilation_cfg_none_text_config_attrs(
            self):
        # Regression: when the HF text_config declares one of the head-shape
        # attributes (num_global_key_value_heads / global_head_dim /
        # num_key_value_heads / head_dim) but sets it to None, the
        # non-compilation-config branch must fall back to the model_config
        # base values. Without the fix, None propagates into
        # common_utils.get_padded_num_heads / get_padded_head_dim and raises.
        #
        # Real example: Gemma-4 E2B's HF config has
        # num_global_key_value_heads=None.
        mock_hf_text_config = MagicMock()
        mock_hf_text_config.num_global_key_value_heads = None
        mock_hf_text_config.global_head_dim = None
        mock_hf_text_config.num_key_value_heads = None
        mock_hf_text_config.head_dim = None
        # Mix sliding and full so both branches of the if/else execute.
        mock_hf_text_config.layer_types = [
            "full_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
        ]
        self.runner.model_config.hf_text_config = mock_hf_text_config

        self.runner.vllm_config.compilation_config.static_forward_context = {}
        layer_configs = self.runner.get_kv_cache_layer_configs()

        model_config = self.runner.vllm_config.model_config
        parallel_config = self.runner.vllm_config.parallel_config
        num_layers = model_config.get_num_layers(parallel_config)
        expected_num_kv_heads = common_utils.get_padded_num_heads(
            model_config.get_total_num_kv_heads(),
            self.runner.mesh.shape["model"])
        expected_head_size = common_utils.get_padded_head_dim(
            model_config.get_head_size())

        assert len(layer_configs) == num_layers
        for i in range(num_layers):
            spec = layer_configs[f"layer.{i}"].spec
            assert spec.num_kv_heads == expected_num_kv_heads, (
                f"layer.{i}: num_kv_heads={spec.num_kv_heads} "
                f"(expected base fallback {expected_num_kv_heads})")
            assert spec.head_size == expected_head_size, (
                f"layer.{i}: head_size={spec.head_size} "
                f"(expected base fallback {expected_head_size})")

    def test_get_kv_cache_spec_registers_kv_share_redirects(self):
        # JAX-path KV-share: when num_kv_shared_layers > 0, shared layers
        # must NOT get a kv_cache_spec entry (no slot allocated) and must
        # be registered in shared_kv_cache_layers with the correct
        # {shared_idx: source_idx} mapping derived from layer_types.
        model_config = self.runner.vllm_config.model_config
        parallel_config = self.runner.vllm_config.parallel_config
        num_layers = model_config.get_num_layers(parallel_config)
        # Need at least 4 layers for a meaningful 2-shared test
        # (2 non-shared + 2 shared).
        assert num_layers >= 4, (
            f"setup_runner_fixture must yield num_layers >= 4 for this "
            f"test; got {num_layers}")
        num_shared = 2

        mock_hf_text_config = MagicMock()
        # compute_kv_share_map reads text_config.num_hidden_layers directly;
        # set it to match the runner's num_layers so the helper derives
        # first_shared = num_layers - num_shared correctly. Without this
        # MagicMock auto-creates num_hidden_layers as a Mock, which
        # silently produces an empty redirect map.
        mock_hf_text_config.num_hidden_layers = num_layers
        mock_hf_text_config.num_kv_shared_layers = num_shared
        # Alternating full/sliding so each shared layer has a same-type
        # predecessor in the non-shared range.
        layer_types = [
            "full_attention" if i % 2 == 0 else "sliding_attention"
            for i in range(num_layers)
        ]
        mock_hf_text_config.layer_types = layer_types
        # E2B-style: head-shape attrs are None, runner falls back to
        # model_config base values.
        mock_hf_text_config.num_global_key_value_heads = None
        mock_hf_text_config.global_head_dim = None
        mock_hf_text_config.num_key_value_heads = None
        mock_hf_text_config.head_dim = None
        self.runner.model_config.hf_text_config = mock_hf_text_config

        self.runner.vllm_config.compilation_config.static_forward_context = {}
        layer_configs = self.runner.get_kv_cache_layer_configs()

        # Non-shared layers have specs; shared layers do not.
        first_shared = num_layers - num_shared
        assert len(layer_configs) == first_shared
        for i in range(first_shared):
            assert f"layer.{i}" in layer_configs
        for i in range(first_shared, num_layers):
            assert f"layer.{i}" not in layer_configs

        # Each shared layer redirects to the last preceding same-type layer.
        shared = self.runner.kv_cache_manager.shared_kv_cache_layers
        expected = {}
        prev_types = layer_types[:first_shared]
        for i in range(first_shared, num_layers):
            src = (len(prev_types) - 1 -
                   prev_types[::-1].index(layer_types[i]))
            expected[f"layer.{i}"] = f"layer.{src}"
        assert shared == expected, f"got {shared}, expected {expected}"

    def test_get_kv_cache_spec_without_compilation_cfg_mla(self):
        self.runner.kv_cache_manager.use_mla = True
        model_config = self.runner.vllm_config.model_config
        parallel_config = self.runner.vllm_config.parallel_config
        num_layers = model_config.get_num_layers(parallel_config)

        mock_hf_text_config = MagicMock()
        mock_hf_text_config.kv_lora_rank = 400
        mock_hf_text_config.qk_rope_head_dim = 40
        # kv_cache_manager calls compute_kv_share_map(),
        # which reads these attributes. MagicMock auto-creates them as
        # Mocks otherwise (truthy, not int) and breaks the `> 0` check.
        mock_hf_text_config.num_kv_shared_layers = 0
        mock_hf_text_config.layer_types = []
        self.runner.model_config.hf_text_config = mock_hf_text_config
        expected_head_size = 640  # 640 = align(512, 128) + alignto(40, 128)

        self.runner.vllm_config.compilation_config.static_forward_context = {}
        with patch('vllm.config.ModelConfig.get_num_layers',
                   return_value=num_layers):
            layer_configs = self.runner.get_kv_cache_layer_configs()

        assert len(layer_configs) == num_layers
        for i in range(num_layers):
            spec = layer_configs[f"layer.{i}"].spec
            assert isinstance(spec, MLAAttentionSpec)
            assert spec.num_kv_heads == 1
            assert spec.head_size == expected_head_size

    def test_initialize_kv_cache(self):
        # create a kv cache config with 10 layers full attention and 10 layers
        # sliding window attention.
        block_size = self.runner.vllm_config.cache_config.block_size
        num_kv_heads = 8
        head_size = 128
        sliding_window = 100
        num_blocks = 100
        kv_packing = 2  #bf16
        attn_spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=torch.bfloat16,
        )
        kv_cache_groups = [
            self._make_group([f'layer.{i}' for i in range(10)], attn_spec),
            self._make_group(
                [f'layer.{i}' for i in range(10, 20)], attn_spec,
                SlidingWindowManager.config(sliding_window=sliding_window)),
        ]
        kv_cache_tensors = []
        page_size_bytes = attn_spec.page_size_bytes
        for i in range(10):
            kv_cache_tensors.append(
                KVCacheTensor(
                    size=num_blocks * page_size_bytes,
                    layers=[f'layer.{i}', f'layer.{i+10}'],
                    layer_stride=num_blocks * page_size_bytes,
                    block_stride=page_size_bytes,
                ))
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_groups,
        )

        original_input_batch = self.runner.input_batch
        self.runner.initialize_kv_cache(kv_cache_config)

        # assert kv cache config with multiple kv cache groups will reinit
        # input batch.
        assert original_input_batch != self.runner.input_batch
        assert len(self.runner.kv_caches) == 10
        for i in range(10):
            assert self.runner.kv_caches[i].shape == (num_blocks, block_size,
                                                      num_kv_heads * 2 //
                                                      kv_packing, kv_packing,
                                                      head_size)
            assert self.runner.layer_name_to_kvcache_index[f'layer.{i}'] == i
            assert self.runner.layer_name_to_kvcache_index[
                f'layer.{i + 10}'] == i

    def test_initialize_kv_cache_aliased_groups(self):
        # In the new vLLM layout, multi-group models produce one KVCacheTensor
        # per group, where all groups alias the backing memory from offset 0.
        block_size = self.runner.vllm_config.cache_config.block_size
        num_kv_heads = 8
        head_size = 128
        sliding_window = 100
        num_blocks = 100
        kv_packing = 2  # bf16
        attn_spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=torch.bfloat16,
        )
        num_layers_per_group = 10
        group_0_layers = [f'layer.{i}' for i in range(num_layers_per_group)]
        group_1_layers = [
            f'layer.{i + num_layers_per_group}'
            for i in range(num_layers_per_group)
        ]
        kv_cache_groups = [
            self._make_group(group_0_layers, attn_spec),
            self._make_group(
                group_1_layers, attn_spec,
                SlidingWindowManager.config(sliding_window=sliding_window)),
        ]
        page_size_bytes = attn_spec.page_size_bytes
        tensor_size = num_layers_per_group * num_blocks * page_size_bytes
        layer_stride = num_blocks * page_size_bytes
        kv_cache_tensors = [
            KVCacheTensor(
                size=tensor_size,
                layers=group_0_layers,
                layer_stride=layer_stride,
                block_stride=page_size_bytes,
                offset=0,
            ),
            KVCacheTensor(
                size=tensor_size,
                layers=group_1_layers,
                layer_stride=layer_stride,
                block_stride=page_size_bytes,
                offset=0,
            ),
        ]
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_groups,
        )

        self.runner.initialize_kv_cache(kv_cache_config)

        # Groups alias from offset 0, so only 10 KV caches should be allocated.
        assert len(self.runner.kv_caches) == num_layers_per_group
        for i in range(num_layers_per_group):
            assert self.runner.kv_caches[i].shape == (num_blocks, block_size,
                                                      num_kv_heads * 2 //
                                                      kv_packing, kv_packing,
                                                      head_size)
            assert self.runner.layer_name_to_kvcache_index[f'layer.{i}'] == i
            assert self.runner.layer_name_to_kvcache_index[
                f'layer.{i + num_layers_per_group}'] == i

    def test_initialize_kv_cache_aliased_groups_unequal_layers(self):
        # When groups have unequal number of layers (e.g. Gemma 3 with 9 sliding
        # window layers and 10 full attention layers), the shared layout slots
        # must accommodate the maximum number of layers without dropping excess layers.
        block_size = self.runner.vllm_config.cache_config.block_size
        num_kv_heads = 8
        head_size = 128
        sliding_window = 100
        num_blocks = 100
        attn_spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=torch.bfloat16,
        )
        group_0_layers = [f'layer.{i}' for i in range(9)]
        group_1_layers = [f'layer.{i}' for i in range(9, 19)]  # 10 layers
        kv_cache_groups = [
            self._make_group(
                group_0_layers, attn_spec,
                SlidingWindowManager.config(sliding_window=sliding_window)),
            self._make_group(group_1_layers, attn_spec),
        ]
        page_size_bytes = attn_spec.page_size_bytes
        layer_stride = num_blocks * page_size_bytes
        kv_cache_tensors = [
            KVCacheTensor(
                size=10 * num_blocks * page_size_bytes,
                layers=group_0_layers,
                layer_stride=layer_stride,
                block_stride=page_size_bytes,
                offset=0,
            ),
            KVCacheTensor(
                size=10 * num_blocks * page_size_bytes,
                layers=group_1_layers,
                layer_stride=layer_stride,
                block_stride=page_size_bytes,
                offset=0,
            ),
        ]
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_groups,
        )

        self.runner.initialize_kv_cache(kv_cache_config)

        # 10 total caches should be allocated (9 from group 0 + 1 extra for the 10th layer of group 1)
        assert len(self.runner.kv_caches) == 10
        for i in range(9):
            assert self.runner.layer_name_to_kvcache_index[f'layer.{i}'] == i
            assert self.runner.layer_name_to_kvcache_index[
                f'layer.{i + 9}'] == i
        # The 10th layer of group 1 must have its own cache allocated at index 9
        assert self.runner.layer_name_to_kvcache_index['layer.18'] == 9

    def test_initialize_kv_cache_capped_by_override(self):
        # create a kv cache config with 1 layer full attention.
        block_size = self.runner.vllm_config.cache_config.block_size
        num_kv_heads = 8
        head_size = 128
        num_blocks = 100
        kv_packing = 2  #bf16
        full_attn_spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=torch.bfloat16,
        )
        kv_cache_groups = [
            self._make_group(['layer.0'], full_attn_spec),
        ]
        page_size_bytes = full_attn_spec.page_size_bytes
        kv_cache_tensors = [
            KVCacheTensor(
                size=num_blocks * page_size_bytes,
                layers=['layer.0'],
                layer_stride=num_blocks * page_size_bytes,
                block_stride=page_size_bytes,
            )
        ]
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_groups,
        )

        # Set num_gpu_blocks_override to a smaller value!
        override_blocks = 50
        self.runner.cache_config.num_gpu_blocks_override = override_blocks

        self.runner.initialize_kv_cache(kv_cache_config)

        # Assert that the allocated KV cache has size equal to override_blocks, not num_blocks!
        assert len(self.runner.kv_caches) == 1
        assert self.runner.kv_caches[0].shape == (override_blocks, block_size,
                                                  num_kv_heads * 2 //
                                                  kv_packing, kv_packing,
                                                  head_size)

    def test_get_kv_cache_spec_with_eagle3(self):
        # tests we create kv cache spec for eagle3 draft model
        self.runner.vllm_config.compilation_config.static_forward_context = {}
        mock_hf_config = SimpleNamespace(
            num_key_value_heads=4,
            hidden_size=1024,
            num_attention_heads=8,
        )
        mock_draft_model_config = SimpleNamespace(hf_config=mock_hf_config)
        self.runner.speculative_config = SimpleNamespace(
            method="eagle3",
            draft_model_config=mock_draft_model_config,
        )

        layer_configs = self.runner.get_kv_cache_layer_configs()

        assert "draft_layer.0" in layer_configs
        draft_cfg = layer_configs["draft_layer.0"]
        assert draft_cfg.is_draft
        assert draft_cfg.manager_cls is FullAttentionManager
        draft_spec = draft_cfg.spec
        assert isinstance(draft_spec, AttentionSpec)
        assert draft_spec.block_size == self.runner.vllm_config.cache_config.block_size
        assert draft_spec.num_kv_heads == common_utils.get_padded_num_heads(
            4, self.runner.mesh.shape["model"])
        assert draft_spec.head_size == common_utils.get_padded_head_dim(128)
        assert draft_spec.dtype == torch.bfloat16

    def test_get_kv_cache_spec_with_eagle3_mla(self):
        # tests we create kv cache spec for eagle3 draft model with mla
        self.runner.kv_cache_manager.use_mla = True

        self.runner.vllm_config.compilation_config.static_forward_context = {}
        mock_hf_config = SimpleNamespace(
            num_key_value_heads=4,
            hidden_size=1024,
            num_attention_heads=8,
            num_layers=16,
        )
        model_layers = 1
        mock_hf_text_config = MagicMock()
        mock_hf_text_config.kv_lora_rank = 400
        mock_hf_text_config.qk_rope_head_dim = 40
        # kv_cache_manager calls compute_kv_share_map(),
        # which reads these attributes. MagicMock auto-creates them as
        # Mocks otherwise (truthy, not int) and breaks the `> 0` check.
        mock_hf_text_config.num_kv_shared_layers = 0
        mock_hf_text_config.layer_types = []
        self.runner.model_config.hf_text_config = mock_hf_text_config
        mock_draft_model_config = SimpleNamespace(hf_config=mock_hf_config)
        self.runner.speculative_config = SimpleNamespace(
            method="eagle3",
            draft_model_config=mock_draft_model_config,
        )

        layer_configs = self.runner.get_kv_cache_layer_configs()

        # Without compilation context, it will create specs for the main model layers
        # as well as the draft model layer.
        assert len(layer_configs) > model_layers

        assert "draft_layer.0" in layer_configs
        draft_cfg = layer_configs["draft_layer.0"]
        assert draft_cfg.is_draft
        assert isinstance(draft_cfg.spec, MLAAttentionSpec)

        for i in range(model_layers):
            assert f"layer.{i}" in layer_configs
            spec = layer_configs[f"layer.{i}"].spec
            assert isinstance(spec, MLAAttentionSpec)
            assert spec.num_kv_heads == 1

    @patch('tpu_inference.models.common.kv_share.compute_mtp_kv_share_map')
    def test_get_kv_cache_spec_with_gemma4_mtp(self, mock_compute_map):
        # tests we create kv cache spec for gemma4 mtp draft model (KV-sharing)
        self.runner.vllm_config.compilation_config.static_forward_context = {}

        mock_speculative_config = MagicMock()
        mock_speculative_config.method = "mtp"
        mock_draft_model_config = MagicMock()
        mock_hf_config = MagicMock()
        mock_hf_config.model_type = "gemma4_mtp"
        mock_draft_model_config.hf_config = mock_hf_config
        mock_speculative_config.draft_model_config = mock_draft_model_config
        self.runner.speculative_config = mock_speculative_config

        # Target config
        mock_text_config = MagicMock()
        mock_text_config.num_global_key_value_heads = None
        mock_text_config.global_head_dim = None
        mock_text_config.num_key_value_heads = None
        mock_text_config.head_dim = None
        mock_text_config.layer_types = []
        self.runner.model_config.hf_text_config = mock_text_config

        # Mock redirect map
        fake_redirects = {
            "draft_layer.0": "layer.2",
            "draft_layer.1": "layer.5",
        }
        mock_compute_map.return_value = fake_redirects

        # Clear any existing shared layers
        self.runner.kv_cache_manager.shared_kv_cache_layers = {}

        layer_configs = self.runner.get_kv_cache_layer_configs()

        # Assertions
        mock_compute_map.assert_called_once_with(mock_hf_config,
                                                 mock_text_config)

        # Draft layers should NOT be in layer_configs because they are shared
        assert "draft_layer.0" not in layer_configs
        assert "draft_layer.1" not in layer_configs

        # Redirects should be registered in shared_kv_cache_layers
        shared_layers = self.runner.kv_cache_manager.shared_kv_cache_layers
        assert shared_layers["draft_layer.0"] == "layer.2"
        assert shared_layers["draft_layer.1"] == "layer.5"

    def test_get_kv_cache_spec_with_mtp_qwen35_text_config(self):
        # Non-Gemma4 MTP (e.g. Qwen3.5) registers draft_layer.0 using
        # draft_hf_config.text_config (including explicit head_dim !=
        # hidden_size // num_attention_heads).
        self.runner.vllm_config.compilation_config.static_forward_context = {}
        mock_text_config = SimpleNamespace(
            num_key_value_heads=2,
            hidden_size=4096,
            num_attention_heads=32,  # 4096 // 32 == 128, but head_dim is 256
            head_dim=256,
        )
        mock_hf_config = SimpleNamespace(
            model_type="qwen3_5_moe",
            n_predict=2,
            text_config=mock_text_config,
        )
        mock_draft_model_config = SimpleNamespace(
            hf_config=mock_hf_config,
            hf_text_config=mock_text_config,
        )
        self.runner.speculative_config = SimpleNamespace(
            method="mtp",
            draft_model_config=mock_draft_model_config,
        )

        layer_configs = self.runner.get_kv_cache_layer_configs()

        for layer_name in ("draft_layer.0", "draft_layer.1"):
            assert layer_name in layer_configs
            assert layer_configs[layer_name].is_draft is True
            draft_spec = layer_configs[layer_name].spec
            assert isinstance(draft_spec, AttentionSpec)
            assert draft_spec.block_size == self.runner.vllm_config.cache_config.block_size
            assert draft_spec.num_kv_heads == common_utils.get_padded_num_heads(
                2, self.runner.mesh.shape["model"])
            assert draft_spec.head_size == common_utils.get_padded_head_dim(
                256)
            assert draft_spec.dtype == torch.bfloat16
        assert "draft_layer.2" not in layer_configs

    def test_initialize_kv_cache_hybrid_mamba_with_draft_layer_tensor(self):
        # When draft_layer.0 is added to a hybrid model (e.g. Qwen3.5 with 10
        # target full-attn + 1 draft full-attn and 30 mamba layers), vLLM's
        # grouping puts draft_layer.0 in a trailing 1-layer KVCacheTensor.
        # initialize_kv_cache must exclude draft_layer tensors from the
        # non_mtp_tensors shared-layer-count assertion and allocate a KV cache
        # for draft_layer.0.
        num_blocks = 8
        block_size = self.runner.vllm_config.cache_config.block_size
        num_kv_heads = 8
        head_size = 128
        attn_dtype = torch.bfloat16
        attn_page_size = get_attention_page_size_bytes(self.runner.mesh,
                                                       block_size,
                                                       num_kv_heads, head_size,
                                                       attn_dtype, False)
        mamba_shapes = ((4, 128), (8, 32, 32))
        mamba_dtypes = (torch.bfloat16, torch.float32)
        mamba_unpadded = sum(
            int(np.prod(shape)) * torch.tensor([], dtype=dtype).element_size()
            for shape, dtype in zip(mamba_shapes, mamba_dtypes))
        uniform_page_size = attn_page_size + mamba_unpadded
        tensor_size = uniform_page_size * num_blocks

        mamba_spec = MambaSpec(
            block_size=block_size,
            shapes=mamba_shapes,
            dtypes=mamba_dtypes,
            page_size_padded=uniform_page_size,
        )
        attn_spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=attn_dtype,
            page_size_padded=uniform_page_size,
        )
        kv_cache_groups = [
            self._make_group(["layer.0"], mamba_spec),
            self._make_group(["layer.1", "draft_layer.0"], attn_spec),
        ]
        kv_cache_tensors = [
            KVCacheTensor(
                size=tensor_size,
                layers=["layer.0", "layer.1"],
                layer_stride=tensor_size,
                block_stride=uniform_page_size,
            ),
            KVCacheTensor(
                size=tensor_size,
                layers=["draft_layer.0"],
                layer_stride=tensor_size,
                block_stride=uniform_page_size,
            ),
        ]
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_groups,
        )

        with patch("tpu_inference.runner.kv_cache_manager.utils.hbm_usage_gb",
                   return_value=[(0, 0)]):
            self.runner.initialize_kv_cache(kv_cache_config)

        assert len(self.runner.kv_caches) == 3
        assert "draft_layer.0" in self.runner.layer_name_to_kvcache_index
        draft_idx = self.runner.layer_name_to_kvcache_index["draft_layer.0"]
        assert self.runner.kv_caches[draft_idx].shape[0] == num_blocks

    def test_delete_kv_cache(self):
        """Test that delete_kv_cache deletes JAX arrays and clears state."""
        # First, initialize KV cache using the same setup as
        # test_initialize_kv_cache.
        block_size = self.runner.vllm_config.cache_config.block_size
        num_kv_heads = 8
        head_size = 128
        num_blocks = 100
        full_attn_spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=torch.bfloat16,
        )
        kv_cache_groups = [
            self._make_group([f'layer.{i}' for i in range(10)],
                             full_attn_spec),
        ]
        page_size_bytes = full_attn_spec.page_size_bytes
        kv_cache_tensors = [
            KVCacheTensor(
                size=num_blocks * page_size_bytes,
                layers=[f'layer.{i}'],
                layer_stride=num_blocks * page_size_bytes,
                block_stride=page_size_bytes,
            ) for i in range(10)
        ]
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_groups,
        )

        self.runner.initialize_kv_cache(kv_cache_config)
        assert len(self.runner.kv_caches) == 10
        assert len(self.runner.layer_name_to_kvcache_index) == 10

        # Now reset.
        self.runner.delete_kv_cache()

        assert len(self.runner.kv_caches) == 0
        assert len(self.runner.layer_name_to_kvcache_index) == 0

    def test_delete_kv_cache_mamba(self):
        """Test that delete_kv_cache successfully deletes Mamba states (tuples)."""
        num_blocks = 100
        page_size_bytes = 16 * 1024
        layer_names = ['layer.0', 'layer.1']
        kv_cache_config = self._create_mamba_kv_cache_config(
            num_blocks, page_size_bytes, layer_names)

        if not hasattr(self.runner.vllm_config, 'sharding_config'
                       ) or self.runner.vllm_config.sharding_config is None:
            self.runner.vllm_config.sharding_config = MagicMock()
            self.runner.vllm_config.sharding_config.total_dp_size = 1

        with patch('dataclasses.replace') as mock_replace:
            mock_replaced_spec = MagicMock()
            mock_replaced_spec.page_size_bytes = page_size_bytes
            mock_replace.return_value = mock_replaced_spec
            self.runner.initialize_kv_cache(kv_cache_config)

        assert len(self.runner.kv_caches) == 2

        # Now delete.
        self.runner.delete_kv_cache()
        assert len(self.runner.kv_caches) == 0
        assert len(self.runner.layer_name_to_kvcache_index) == 0

    def test_reinitialize_kv_cache(self):
        """Test that reinitialize_kv_cache reallocates fresh KV cache."""
        block_size = self.runner.vllm_config.cache_config.block_size
        num_kv_heads = 8
        head_size = 128
        num_blocks = 100
        kv_packing = 2  # bf16
        full_attn_spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=torch.bfloat16,
        )
        kv_cache_groups = [
            self._make_group([f'layer.{i}' for i in range(10)],
                             full_attn_spec),
        ]
        page_size_bytes = full_attn_spec.page_size_bytes
        kv_cache_tensors = [
            KVCacheTensor(
                size=num_blocks * page_size_bytes,
                layers=[f'layer.{i}'],
                layer_stride=num_blocks * page_size_bytes,
                block_stride=page_size_bytes,
            ) for i in range(10)
        ]
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_groups,
        )

        self.runner.initialize_kv_cache(kv_cache_config)
        assert len(self.runner.kv_caches) == 10

        # Reset and then reinitialize.
        self.runner.delete_kv_cache()
        assert len(self.runner.kv_caches) == 0

        self.runner.reinitialize_kv_cache()
        assert len(self.runner.kv_caches) == 10
        for i in range(10):
            assert self.runner.kv_caches[i].shape == (num_blocks, block_size,
                                                      num_kv_heads * 2 //
                                                      kv_packing, kv_packing,
                                                      head_size)
            assert self.runner.layer_name_to_kvcache_index[f'layer.{i}'] == i

    def test_reinitialize_kv_cache_without_init_raises(self):
        """Test that reinitialize raises if initialize was never called."""
        # kv_cache_config is not set on a fresh runner.
        with pytest.raises(RuntimeError, match="Cannot reinitialize KV cache"):
            self.runner.reinitialize_kv_cache()

    def test_delete_kv_cache_no_op_when_empty(self):
        """Test that delete_kv_cache is safe to call when no KV cache exists."""
        assert len(self.runner.kv_caches) == 0
        # Should not raise.
        self.runner.delete_kv_cache()
        assert len(self.runner.kv_caches) == 0

    def test_get_kv_cache_spec_with_compilation_cfg_mamba(self):
        mock_attn_module = MagicMock(spec=MambaBase)

        mock_mamba_spec = MagicMock(spec=MambaSpec)
        mock_layer_cfg = MambaManager.layer_config(mock_mamba_spec)
        mock_attn_module.get_kv_cache_config.return_value = mock_layer_cfg

        def get_layers_side_effect(vllm_config, attn_cls):
            if MambaBase in attn_cls:
                return {'layer.0': mock_attn_module}
            return {}

        self.runner.vllm_config.compilation_config.static_forward_context = {
            'layer.0': mock_attn_module
        }

        with patch(
                'tpu_inference.runner.kv_cache_manager.get_layers_from_vllm_config',
                side_effect=get_layers_side_effect):
            layer_configs = self.runner.get_kv_cache_layer_configs()

        assert len(layer_configs) == 1
        assert layer_configs['layer.0'] == mock_layer_cfg

    @pytest.mark.parametrize("flag", [False, True])
    def test_get_kv_cache_spec_gdn_runner_slot_flag(self, monkeypatch, flag):
        """SKIP_MAMBA_SCHEDULER_BLOCKS: GDN specs go to vLLM as
        RunnerSlotMambaManager (prefix caching off, no MTP, no KV connector)."""
        if flag:
            monkeypatch.setenv("SKIP_MAMBA_SCHEDULER_BLOCKS", "1")
        else:
            monkeypatch.delenv("SKIP_MAMBA_SCHEDULER_BLOCKS", raising=False)
        gdn_spec = MambaSpec(shapes=((3, 64), (8, 64, 16)),
                             dtypes=(torch.bfloat16, torch.float32),
                             block_size=1024,
                             mamba_type=MambaAttentionBackendEnum.GDN_ATTN)
        mock_gdn_module = MagicMock(spec=MambaBase)
        mock_gdn_module.get_kv_cache_config.return_value = (
            MambaManager.layer_config(gdn_spec))

        def get_layers_side_effect(vllm_config, attn_cls):
            if MambaBase in attn_cls:
                return {'layer.0': mock_gdn_module}
            return {}

        self.runner.vllm_config.compilation_config.static_forward_context = {
            'layer.0': mock_gdn_module
        }
        # Runner slots need Mamba prefix caching off. Since
        # vllm-project/vllm#63830 that is `enable_prefix_caching`, which
        # `CacheConfig` turns on by default.
        set_mamba_prefix_caching(self.runner.vllm_config.cache_config, False)

        with patch(
                'tpu_inference.runner.kv_cache_manager.get_layers_from_vllm_config',
                side_effect=get_layers_side_effect):
            layer_configs = self.runner.get_kv_cache_layer_configs()

        expected_cls = RunnerSlotMambaManager if flag else MambaManager
        assert layer_configs['layer.0'].manager_cls is expected_cls
        assert layer_configs['layer.0'].spec == gdn_spec

    def test_get_kv_cache_layer_configs_align_spec_decode_zeroes_num_speculative_blocks(
            self):
        """Align mode + spec decode forces MambaManager num_speculative_blocks=0."""
        gdn_spec = MambaSpec(shapes=((3, 64), (8, 64, 16)),
                             dtypes=(torch.bfloat16, torch.float32),
                             block_size=16,
                             mamba_type=MambaAttentionBackendEnum.GDN_ATTN)
        mock_gdn = MagicMock(spec=MambaBase)
        mock_gdn.get_kv_cache_config.side_effect = lambda _: MambaManager.layer_config(
            gdn_spec,
            **mamba_manager_params(MambaManager, True),
            num_speculative_blocks=3)
        self.runner.vllm_config.compilation_config.static_forward_context = {
            'layer.0': mock_gdn
        }
        set_mamba_prefix_caching(self.runner.vllm_config.cache_config, True)
        self.runner.vllm_config.speculative_config = SimpleNamespace(
            method="ngram",
            num_speculative_tokens=3,
            prefill_skip_draft_verification=False)

        with patch(
                'tpu_inference.runner.kv_cache_manager.get_layers_from_vllm_config',
                side_effect=lambda _, cls: {'layer.0': mock_gdn}
                if MambaBase in cls else {}):
            cfg = self.runner.get_kv_cache_layer_configs()['layer.0']
            assert cfg.manager_config.params.num_speculative_blocks == 0
            self.runner.vllm_config.speculative_config = None
            cfg_no_spec = self.runner.get_kv_cache_layer_configs()['layer.0']
            assert cfg_no_spec.manager_config.params.num_speculative_blocks == 3

    def test_initialize_kv_cache_align_spec_decode_publishes_scheduler_mamba_blocks(
            self):
        """initialize_kv_cache allocates physical rows while publishing
        physical - scratch to scheduler targets and wiring InputBatch scratch."""
        from tpu_inference.core.hybrid_coordinator import get_mamba_num_blocks
        num_blocks, page_size_bytes = 120, 16 * 1024
        kv_cache_config = self._create_mamba_kv_cache_config(
            num_blocks, page_size_bytes, ['layer.0', 'layer.1'])
        self.runner.vllm_config.sharding_config = MagicMock(total_dp_size=1)
        set_mamba_prefix_caching(self.runner.cache_config, True)
        self.runner.cache_config.mamba_block_size = 16
        self.runner.speculative_config = SimpleNamespace(
            method="ngram", num_speculative_tokens=3)
        self.runner.vllm_config.speculative_config = (
            self.runner.speculative_config)
        self.runner.input_batch.is_spec_decode = True
        self.runner.input_batch.num_speculative_tokens = 3

        with patch(
                'dataclasses.replace',
                return_value=MagicMock(page_size_bytes=page_size_bytes)
        ), patch(
                'tpu_inference.runner.input_batch.envs.USE_BATCHED_RPA_KERNEL',
                True):
            self.runner.initialize_kv_cache(kv_cache_config)

        expected_sched = num_blocks - self.runner.max_num_reqs * 4  # 56
        assert self.runner.kv_caches[0][0].shape[0] == num_blocks
        assert self.runner.kv_cache_manager.actual_mamba_num_blocks == num_blocks
        assert kv_cache_config.mamba_num_blocks == expected_sched
        assert self.runner.cache_config.mamba_num_blocks == expected_sched
        assert get_mamba_num_blocks() == expected_sched
        assert self.runner.input_batch._mamba_first_group_local == expected_sched

    def test_initialize_kv_cache_mamba(self):
        # Mamba prefix caching off (vLLM HEAD keys it on enable_prefix_caching).
        set_mamba_prefix_caching(self.runner.cache_config, False)
        num_blocks = 100
        page_size_bytes = 16 * 1024
        layer_names = ['layer.0', 'layer.1']
        kv_cache_config = self._create_mamba_kv_cache_config(
            num_blocks, page_size_bytes, layer_names)

        if not hasattr(self.runner.vllm_config, 'sharding_config'
                       ) or self.runner.vllm_config.sharding_config is None:
            self.runner.vllm_config.sharding_config = MagicMock()
            self.runner.vllm_config.sharding_config.total_dp_size = 1

        with patch('dataclasses.replace') as mock_replace:
            mock_replaced_spec = MagicMock()
            mock_replaced_spec.page_size_bytes = page_size_bytes
            mock_replace.return_value = mock_replaced_spec
            self.runner.initialize_kv_cache(kv_cache_config)

        assert len(self.runner.kv_caches) == 2
        for i in range(2):
            mamba_states = self.runner.kv_caches[i]
            assert isinstance(mamba_states, tuple)
            assert len(mamba_states) == 2

            # Mamba layers get max_num_reqs + 1 blocks (not tensor_num_blocks)
            # because mamba state is recurrent — one slot per active request.
            expected_num_blocks = self.runner.max_num_reqs + 1
            assert mamba_states[0].shape == (expected_num_blocks, 4, 128)
            assert mamba_states[1].shape == (expected_num_blocks, 8, 64, 32)

            assert self.runner.layer_name_to_kvcache_index[f'layer.{i}'] == i

    def test_reinitialize_kv_cache_reuses_mamba_allocators(self):
        num_blocks = 100
        page_size_bytes = 16 * 1024
        layer_names = ['layer.0', 'layer.1']
        kv_cache_config = self._create_mamba_kv_cache_config(
            num_blocks, page_size_bytes, layer_names)

        if not hasattr(self.runner.vllm_config, 'sharding_config'
                       ) or self.runner.vllm_config.sharding_config is None:
            self.runner.vllm_config.sharding_config = MagicMock()
            self.runner.vllm_config.sharding_config.total_dp_size = 1

        _get_mamba_cache_allocator.cache_clear()
        try:
            with patch('dataclasses.replace') as mock_replace:
                mock_replaced_spec = MagicMock()
                mock_replaced_spec.page_size_bytes = page_size_bytes
                mock_replace.return_value = mock_replaced_spec

                self.runner.initialize_kv_cache(kv_cache_config)
                self.runner.delete_kv_cache()
                self.runner.reinitialize_kv_cache()

            cache_info = _get_mamba_cache_allocator.cache_info()
            assert cache_info.misses == 2
            assert cache_info.hits == 6
        finally:
            _get_mamba_cache_allocator.cache_clear()

    def test_reinitialize_kv_cache_rewires_input_batch_mamba_state(self):
        """Reinit must re-apply the input batch's mamba wiring.

        `maybe_reinitialize_input_batch` hands back a fresh `InputBatch` on
        every `initialize_kv_cache` for a hybrid model, and that batch comes up
        with `has_mamba_layers=False` and a slot pool sized from the
        `max_num_reqs` estimate rather than the pool that was just allocated.
        """
        num_blocks = 100
        page_size_bytes = 16 * 1024
        layer_names = ['layer.0', 'layer.1']
        kv_cache_config = self._create_mamba_kv_cache_config(
            num_blocks, page_size_bytes, layer_names)

        if not hasattr(self.runner.vllm_config, 'sharding_config'
                       ) or self.runner.vllm_config.sharding_config is None:
            self.runner.vllm_config.sharding_config = MagicMock()
            self.runner.vllm_config.sharding_config.total_dp_size = 1

        with patch('dataclasses.replace') as mock_replace:
            mock_replaced_spec = MagicMock()
            mock_replaced_spec.page_size_bytes = page_size_bytes
            mock_replace.return_value = mock_replaced_spec

            self.runner.initialize_kv_cache(kv_cache_config)
            actual_blocks = self.runner.kv_cache_manager.actual_mamba_num_blocks
            assert actual_blocks is not None
            expected_slots = actual_blocks // self.runner.dp_size
            assert self.runner.input_batch.has_mamba_layers
            assert self.runner.input_batch._mamba_local_slots == expected_slots

            # Stand in for the fresh InputBatch the manager builds on reinit.
            self.runner.input_batch.has_mamba_layers = False
            self.runner.input_batch.init_mamba_pools(actual_blocks +
                                                     self.runner.dp_size)
            assert self.runner.input_batch._mamba_local_slots != expected_slots

            self.runner.delete_kv_cache()
            self.runner.reinitialize_kv_cache()

        assert self.runner.input_batch.has_mamba_layers
        assert self.runner.input_batch._mamba_local_slots == expected_slots

    def test_initialize_kv_cache_no_duplicate_shared_layers(self):
        block_size = self.runner.vllm_config.cache_config.block_size
        num_kv_heads = 8
        head_size = 128
        num_blocks = 100
        kv_packing = 2  #bf16

        full_attn_spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=torch.bfloat16,
        )
        layer_names = [f'layer.{i}' for i in range(4)]
        kv_cache_groups = [
            self._make_group(layer_names, full_attn_spec),
        ]

        page_size_bytes = full_attn_spec.page_size_bytes
        kv_cache_tensors = [
            KVCacheTensor(
                size=num_blocks * page_size_bytes,
                layers=layer_names,
                layer_stride=num_blocks * page_size_bytes,
                block_stride=page_size_bytes,
            )
        ]

        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_groups,
        )

        if not hasattr(self.runner.vllm_config, 'sharding_config'
                       ) or self.runner.vllm_config.sharding_config is None:
            self.runner.vllm_config.sharding_config = MagicMock()
            self.runner.vllm_config.sharding_config.total_dp_size = 1

        self.runner.initialize_kv_cache(kv_cache_config)

        # it should initialize 1 KV cache shared by all 4 layers
        assert len(self.runner.kv_caches) == 1

        assert self.runner.kv_caches[0].shape == (num_blocks, block_size,
                                                  num_kv_heads * 2 //
                                                  kv_packing, kv_packing,
                                                  head_size)

        # Ensure all layer indices map to the same underlying KV cache (0)
        for i in range(4):
            assert self.runner.layer_name_to_kvcache_index[f'layer.{i}'] == 0
        assert self.runner.kv_cache_manager.actual_mamba_num_blocks is None

    def test_initialize_kv_cache_mamba_duplicate_fallback(self):
        num_blocks = 100
        page_size_bytes = 16 * 1024
        layer_names = [f'layer.{i}' for i in range(4)]
        kv_cache_config = self._create_mamba_kv_cache_config(
            num_blocks, page_size_bytes, layer_names)

        if not hasattr(self.runner.vllm_config, 'sharding_config'
                       ) or self.runner.vllm_config.sharding_config is None:
            self.runner.vllm_config.sharding_config = MagicMock()
            self.runner.vllm_config.sharding_config.total_dp_size = 1

        with patch('tpu_inference.runner.kv_cache_manager.logger.warning_once'
                   ) as mock_warning_once, patch(
                       'dataclasses.replace') as mock_replace:
            mock_replaced_spec = MagicMock()
            mock_replaced_spec.page_size_bytes = page_size_bytes
            mock_replace.return_value = mock_replaced_spec
            self.runner.initialize_kv_cache(kv_cache_config)

        # Even though DUPLICATE_SHARED_KV_CACHE_LAYERS=False, Mamba does not
        # support shared layers right now, so we force it to fallback to True.
        assert len(self.runner.kv_caches) == 4

        # Verify the warning is triggered exactly once for the fallback
        mock_warning_once.assert_called_once_with(
            "MambaSpec does not support shared layers for now, defaulting to single KV cache per layer..."
        )

        for i in range(4):
            mamba_states = self.runner.kv_caches[i]
            assert isinstance(mamba_states, tuple)
            assert len(mamba_states) == 2
            assert self.runner.layer_name_to_kvcache_index[f'layer.{i}'] == i

    def test_get_kv_cache_spec_hybrid_mamba_cache_config_updates(self):
        self.runner.cache_config.block_size = 1056
        self.runner.cache_config.mamba_block_size = 1056
        self.runner.kv_cache_dtype = torch.float8_e4m3fn
        self.runner.cache_config.mamba_page_size_padded = 533504

        class DummyMamba(MambaBase):

            def __init__(self):
                super().__init__()

            def get_state_shape(self):
                return ((3, 12288), (64, 128, 128))

            def get_state_dtype(self):
                return (torch.bfloat16, torch.float32)

            @property
            def mamba_type(self):
                return "dummy"

        mock_mamba = DummyMamba()
        mock_attn = MagicMock(spec=Attention)
        mock_attn.attn_type = AttentionType.DECODER
        mock_attn.num_kv_heads = 2
        mock_attn.head_size = 256
        mock_attn.sliding_window = None
        mock_attn.kv_sharing_target_layer_name = None

        layers = {
            'linear_attn': mock_mamba,
            'full_attn': mock_attn,
        }
        self.runner.vllm_config.compilation_config.static_forward_context = layers

        # Unpadded mamba page size for DummyMamba: (3*12288)*2 + (64*128*128)*4
        expected_mamba_unpadded = 3 * 12288 * 2 + 64 * 128 * 128 * 4
        expected_attn_page_size = 1081344  # what update_mamba_page_size_padded
        # previously set. For this 1:1 hybrid the new uniform page size is
        # attn_page + mamba_unpadded.
        expected_uniform = expected_attn_page_size + expected_mamba_unpadded

        with patch(
                'tpu_inference.runner.kv_cache_manager.get_layers_from_vllm_config',
                return_value=layers):
            layer_configs = self.runner.get_kv_cache_layer_configs()

            # Every layer spec (both mamba and attn) is padded to the
            # per-shared_by sum so vLLM sees a uniform page size and sizes
            # its block pool to match per-layer TPU allocation.
            assert self.runner.cache_config.mamba_page_size_padded == \
                expected_uniform

            mamba_spec = layer_configs['linear_attn'].spec
            assert isinstance(mamba_spec, MambaSpec)
            assert mamba_spec.page_size_padded == expected_uniform

            attn_spec = layer_configs['full_attn'].spec
            assert isinstance(attn_spec, AttentionSpec)
            assert attn_spec.page_size_padded == expected_uniform
            # Uniform check: vLLM would fail otherwise.
            assert attn_spec.page_size_bytes == mamba_spec.page_size_bytes

    def test_get_kv_cache_spec_hybrid_uniform_page_size_qwen35_ratio(self):
        """Verify update_mamba_page_size_padded for a 10:30 attn:mamba model.

        For Qwen3.5 (10 full-attn layers + 30 linear-attn layers), vLLM's
        hybrid grouping produces `group_size=10` and 4 kv-cache groups
        (1 attn + 3 mamba). The fix pads each layer spec to
        `attn_page + 3 * mamba_unpadded` so vLLM's num_blocks matches
        per-layer TPU allocation.
        """
        self.runner.cache_config.block_size = 1056
        self.runner.cache_config.mamba_block_size = 1056
        self.runner.kv_cache_dtype = torch.float8_e4m3fn
        self.runner.cache_config.mamba_page_size_padded = None

        class DummyMamba(MambaBase):

            def __init__(self):
                super().__init__()

            def get_state_shape(self):
                return ((3, 12288), (64, 128, 128))

            def get_state_dtype(self):
                return (torch.bfloat16, torch.float32)

            @property
            def mamba_type(self):
                return "dummy"

        layers: dict = {}
        for i in range(30):
            layers[f'linear_attn.{i}'] = DummyMamba()
        for i in range(10):
            mock_attn = MagicMock(spec=Attention)
            mock_attn.attn_type = AttentionType.DECODER
            mock_attn.num_kv_heads = 2
            mock_attn.head_size = 256
            mock_attn.sliding_window = None
            mock_attn.kv_sharing_target_layer_name = None
            layers[f'full_attn.{i}'] = mock_attn

        mamba_unpadded = 3 * 12288 * 2 + 64 * 128 * 128 * 4
        attn_page = 1081344
        expected_uniform = attn_page + 3 * mamba_unpadded

        self.runner.vllm_config.compilation_config.static_forward_context = \
            layers

        with patch(
                'tpu_inference.runner.kv_cache_manager.get_layers_from_vllm_config',
                return_value=layers):
            layer_configs = self.runner.get_kv_cache_layer_configs()

        assert self.runner.cache_config.mamba_page_size_padded == \
            expected_uniform, (
                f"expected {expected_uniform}, "
                f"got {self.runner.cache_config.mamba_page_size_padded}")
        for name, cfg in layer_configs.items():
            spec = cfg.spec
            assert spec.page_size_bytes == expected_uniform, (
                f"layer {name} has page_size_bytes={spec.page_size_bytes} "
                f"but expected uniform={expected_uniform}")

    # --- JAX (flax_nnx) hybrid attention+mamba hooks -----------------------

    _JAX_MAMBA_SHAPES = ((3, 64), (8, 64, 16))
    _JAX_MAMBA_DTYPES = (torch.bfloat16, torch.float32)
    # (3 * 64) * 2 B + (8 * 64 * 16) * 4 B
    _JAX_MAMBA_UNPADDED = 3 * 64 * 2 + 8 * 64 * 16 * 4

    def _jax_hybrid_model_cls(self, *, layer_types_hook=True, is_hybrid=True):
        shapes = self._JAX_MAMBA_SHAPES
        dtypes = self._JAX_MAMBA_DTYPES

        class FakeHybridJaxModel:

            @classmethod
            def is_hybrid_config(cls, hf_text_config):
                return is_hybrid

            @classmethod
            def get_mamba_state_shape_from_config(cls, vllm_config):
                return shapes

            @classmethod
            def get_mamba_state_dtype_from_config(cls, vllm_config):
                return dtypes

        if layer_types_hook:

            def get_hybrid_layer_types(cls, vllm_config):
                # Every 4th layer is full attention (Qwen3.5-style).
                num_layers = vllm_config.model_config.get_num_layers(
                    vllm_config.parallel_config)
                return [
                    "attention" if (i + 1) % 4 == 0 else "mamba"
                    for i in range(num_layers)
                ]

            FakeHybridJaxModel.get_hybrid_layer_types = classmethod(
                get_hybrid_layer_types)
        return FakeHybridJaxModel

    def _register_jax_model(self,
                            monkeypatch,
                            model_cls,
                            *,
                            set_mamba_block_size=True):
        from tpu_inference.models.common import model_loader
        monkeypatch.setitem(model_loader._MODEL_REGISTRY,
                            self.runner.model_config.architecture, model_cls)
        if (set_mamba_block_size
                and self.runner.cache_config.mamba_block_size is None):
            self.runner.cache_config.mamba_block_size = (
                self.runner.cache_config.block_size)

    def _jax_attn_page_size(self):
        model_config = self.runner.model_config
        num_kv_heads = common_utils.get_padded_num_heads(
            model_config.get_total_num_kv_heads(),
            self.runner.mesh.shape["model"])
        head_size = common_utils.get_padded_head_dim(
            model_config.get_head_size())
        return get_attention_page_size_bytes(
            self.runner.mesh, self.runner.cache_config.block_size,
            num_kv_heads, head_size, self.runner.kv_cache_dtype, False)

    def _get_jax_layer_configs(self):
        self.runner.vllm_config.compilation_config.static_forward_context = {}
        # No real devices on CPU: skip compact-mamba pool sizing.
        with patch(
                "tpu_inference.runner.kv_cache_manager.utils.hbm_usage_bytes",
                side_effect=RuntimeError("no TPU")):
            return self.runner.get_kv_cache_layer_configs()

    def _assert_jax_hybrid_layer_configs(self, layer_configs, expected_kinds):
        num_attn = expected_kinds.count("attention")
        num_mamba = expected_kinds.count("mamba")
        min_count, max_count = min(num_attn,
                                   num_mamba), max(num_attn, num_mamba)
        group_size = max_count if max_count < min_count * 1.5 else min_count
        expected_uniform = (
            -(-num_attn // group_size) * self._jax_attn_page_size() +
            -(-num_mamba // group_size) * self._JAX_MAMBA_UNPADDED)

        expected_prefix_caching = mamba_prefix_caching_enabled(
            self.runner.cache_config)
        expected_mgr_params = mamba_manager_params(MambaManager,
                                                   expected_prefix_caching)
        assert len(layer_configs) == len(expected_kinds)
        for i, kind in enumerate(expected_kinds):
            layer_cfg = layer_configs[f"layer.{i}"]
            spec = layer_cfg.spec
            if kind == "mamba":
                assert layer_cfg.manager_cls is MambaManager
                assert type(spec) is MambaSpec
                assert spec.shapes == self._JAX_MAMBA_SHAPES
                assert spec.dtypes == self._JAX_MAMBA_DTYPES
                assert spec.block_size == (
                    self.runner.cache_config.mamba_block_size)
                params = layer_cfg.manager_config.params
                for field, value in expected_mgr_params.items():
                    assert getattr(params, field) == value
                assert params.num_speculative_blocks == 0
            else:
                assert layer_cfg.manager_cls is FullAttentionManager
                assert type(spec) is AttentionSpec
            assert spec.page_size_padded == expected_uniform
            assert spec.page_size_bytes == expected_uniform
        assert (self.runner.cache_config.mamba_page_size_padded ==
                expected_uniform)
        assert (self.runner.kv_cache_manager._hybrid_uniform_page_size_bytes ==
                expected_uniform)

    def test_get_kv_cache_spec_jax_hybrid_via_layer_types_hook(
            self, monkeypatch):
        """Opted-in JAX models get mamba specs for their mamba layers, with
        one padded page size shared by every layer."""
        self._register_jax_model(monkeypatch, self._jax_hybrid_model_cls())
        num_layers = self.runner.model_config.get_num_layers(
            self.runner.parallel_config)

        layer_configs = self._get_jax_layer_configs()

        expected_kinds = [
            "attention" if (i + 1) % 4 == 0 else "mamba"
            for i in range(num_layers)
        ]
        self._assert_jax_hybrid_layer_configs(layer_configs, expected_kinds)
        # 1:3 attention:mamba => group_size = num_attn and 3 mamba groups.
        assert self.runner.cache_config.mamba_page_size_padded == (
            self._jax_attn_page_size() + 3 * self._JAX_MAMBA_UNPADDED)

    def test_get_kv_cache_spec_jax_hybrid_installs_coordinator_hooks(
            self, monkeypatch):
        """Building hybrid specs installs the dual-pool coordinator hooks in
        the calling process, even when `model_config.is_hybrid` is False
        (multi-architecture wrapper classes whose verifier set
        `mamba_block_size`)."""
        self._register_jax_model(monkeypatch, self._jax_hybrid_model_cls())
        set_mamba_prefix_caching(self.runner.cache_config, True)
        with patch.object(type(self.runner.model_config),
                          "is_hybrid",
                          False,
                          create=True):
            with patch("tpu_inference.core.hybrid_coordinator."
                       "install_hybrid_coordinator_hooks") as mock_install:
                self._get_jax_layer_configs()
        mock_install.assert_called_once_with(self.runner.vllm_config)

    def test_get_kv_cache_spec_jax_hybrid_via_hf_layer_types(
            self, monkeypatch):
        """Without `get_hybrid_layer_types`, layer kinds come from the HF
        config's `layer_types`, keeping sparse/unknown attention spellings as
        attention layers."""
        self._register_jax_model(
            monkeypatch, self._jax_hybrid_model_cls(layer_types_hook=False))
        num_layers = self.runner.model_config.get_num_layers(
            self.runner.parallel_config)
        attention_spellings = [
            "full_attention",
            "sliding_attention",
            "deepseek_sparse_attention",
            "indexed_attention",
            "qwen_sparse_attention",
            "future_attention",
        ]
        recurrent_spellings = ["linear_attention", "mamba"]
        layer_types = [
            attention_spellings[i // 2 % len(attention_spellings)] if i %
            2 else recurrent_spellings[(i // 2) % len(recurrent_spellings)]
            for i in range(num_layers)
        ]
        monkeypatch.setattr(self.runner.model_config.hf_text_config,
                            "layer_types",
                            layer_types,
                            raising=False)

        layer_configs = self._get_jax_layer_configs()

        expected_kinds = [
            "attention" if i % 2 else "mamba" for i in range(num_layers)
        ]
        self._assert_jax_hybrid_layer_configs(layer_configs, expected_kinds)

    def test_get_kv_cache_spec_jax_hybrid_runner_slot_flag(self, monkeypatch):
        """Mamba layer configs go through
        `maybe_runner_slot_mamba_layer_config`, as on the torchax path."""
        self._register_jax_model(monkeypatch, self._jax_hybrid_model_cls())
        sentinel = MagicMock()
        with patch(
                "tpu_inference.runner.kv_cache_manager."
                "maybe_runner_slot_mamba_layer_config",
                return_value=sentinel) as mock_runner_slot:
            layer_configs = self._get_jax_layer_configs()

        mock_runner_slot.assert_called_once()
        layer_cfg_arg, config_arg = mock_runner_slot.call_args.args
        assert layer_cfg_arg.manager_cls is MambaManager
        assert type(layer_cfg_arg.spec) is MambaSpec
        assert config_arg is self.runner.vllm_config
        assert layer_configs["layer.0"] is sentinel
        assert layer_configs["layer.3"].manager_cls is FullAttentionManager

    def test_get_kv_cache_spec_jax_hybrid_mamba_block_size_without_prefix_caching(
            self, monkeypatch):
        """With prefix caching off, MambaSpec uses
        `cache_config.mamba_block_size` (max_model_len) so each mamba group
        reserves one block per request."""
        set_mamba_prefix_caching(self.runner.cache_config, False)
        self.runner.cache_config.mamba_block_size = self.runner.max_model_len
        assert self.runner.max_model_len != self.runner.cache_config.block_size
        self._register_jax_model(monkeypatch, self._jax_hybrid_model_cls())

        layer_configs = self._get_jax_layer_configs()

        assert any(
            type(cfg.spec) is MambaSpec for cfg in layer_configs.values())
        assert any(
            type(cfg.spec) is AttentionSpec for cfg in layer_configs.values())
        for cfg in layer_configs.values():
            if type(cfg.spec) is MambaSpec:
                assert cfg.spec.block_size == self.runner.max_model_len
            else:
                assert type(cfg.spec) is AttentionSpec
                assert cfg.spec.block_size == (
                    self.runner.cache_config.block_size)

        kv_cache_config = KVCacheConfig(
            num_blocks=100,
            kv_cache_tensors=[],
            kv_cache_groups=[
                self._make_group(
                    ["layer.0"],
                    layer_configs["layer.0"].spec,
                    manager_config=layer_configs["layer.0"].manager_config),
                self._make_group(
                    ["layer.3"],
                    layer_configs["layer.3"].spec,
                    manager_config=layer_configs["layer.3"].manager_config),
            ],
        )
        self.runner.kv_cache_manager.maybe_reinitialize_input_batch(
            kv_cache_config)

        block_tables = self.runner.input_batch.block_table.block_tables
        assert len(block_tables) == 2
        assert block_tables[0].max_num_blocks_per_req == 1
        assert block_tables[1].max_num_blocks_per_req == (
            self.runner.max_model_len // self.runner.cache_config.block_size)

    def test_get_kv_cache_spec_jax_hybrid_gdn_runner_slot_manager(
            self, monkeypatch):
        """With SKIP_MAMBA_SCHEDULER_BLOCKS=1 and prefix caching off, GDN
        models (`linear_conv_kernel_dim` present) get `GDN_ATTN` and switch to
        `RunnerSlotMambaManager`, while non-GDN models keep `MAMBA2` and
        `MambaManager`."""
        monkeypatch.setattr("tpu_inference.envs.SKIP_MAMBA_SCHEDULER_BLOCKS",
                            True)
        set_mamba_prefix_caching(self.runner.cache_config, False)
        self.runner.cache_config.mamba_block_size = self.runner.max_model_len
        self._register_jax_model(monkeypatch, self._jax_hybrid_model_cls())

        monkeypatch.delattr(self.runner.model_config.hf_text_config,
                            "linear_conv_kernel_dim",
                            raising=False)
        non_gdn_configs = self._get_jax_layer_configs()
        assert (non_gdn_configs["layer.0"].spec.mamba_type ==
                MambaAttentionBackendEnum.MAMBA2)
        assert non_gdn_configs["layer.0"].manager_cls is MambaManager

        monkeypatch.setattr(self.runner.model_config.hf_text_config,
                            "linear_conv_kernel_dim",
                            4,
                            raising=False)
        gdn_configs = self._get_jax_layer_configs()
        assert (gdn_configs["layer.0"].spec.mamba_type ==
                MambaAttentionBackendEnum.GDN_ATTN)
        assert gdn_configs["layer.0"].manager_cls is RunnerSlotMambaManager

    def test_get_kv_cache_spec_jax_hybrid_align_spec_decode_zeroes_num_speculative_blocks(
            self, monkeypatch):
        """Align mode + spec decode forces MambaManager num_speculative_blocks=0,
        while non-align spec decode preserves it (matching the torchax path)."""
        self._register_jax_model(monkeypatch, self._jax_hybrid_model_cls())
        self.runner.vllm_config.speculative_config = SimpleNamespace(
            method="ngram",
            num_speculative_tokens=3,
            prefill_skip_draft_verification=False)

        set_mamba_prefix_caching(self.runner.cache_config, True)
        self.runner.cache_config.mamba_block_size = (
            self.runner.cache_config.block_size)
        align_configs = self._get_jax_layer_configs()
        assert (align_configs["layer.0"].manager_config.params.
                num_speculative_blocks == 0)

        set_mamba_prefix_caching(self.runner.cache_config, False)
        self.runner.cache_config.mamba_block_size = self.runner.max_model_len
        non_align_configs = self._get_jax_layer_configs()
        assert (non_align_configs["layer.0"].manager_config.params.
                num_speculative_blocks == 3)

    @pytest.mark.parametrize("variant", ["not_opted_in", "not_hybrid"])
    def test_get_kv_cache_spec_jax_non_hybrid_unchanged(
            self, monkeypatch, variant):
        """JAX models that do not opt in keep plain attention layer configs."""
        self.runner.vllm_config.compilation_config.static_forward_context = {}
        expected = self.runner.get_kv_cache_layer_configs()
        expected_padded = self.runner.cache_config.mamba_page_size_padded

        from tpu_inference.runner.kv_cache_manager import KVCacheManager
        self.runner.kv_cache_manager = KVCacheManager(self.runner)
        model_cls = (type("PlainJaxModel", (), {}) if variant == "not_opted_in"
                     else self._jax_hybrid_model_cls(is_hybrid=False))
        self._register_jax_model(monkeypatch,
                                 model_cls,
                                 set_mamba_block_size=False)

        layer_configs = self._get_jax_layer_configs()

        assert layer_configs == expected
        assert all(cfg.manager_cls is FullAttentionManager
                   and type(cfg.spec) is AttentionSpec
                   for cfg in layer_configs.values())
        assert self.runner.kv_cache_manager._hybrid_uniform_page_size_bytes is None
        assert (
            self.runner.cache_config.mamba_page_size_padded == expected_padded)

    def test_get_kv_cache_spec_jax_hybrid_errors(self, monkeypatch):
        """Misconfigured hybrid JAX models fail loudly instead of silently
        falling back to attention specs or attention block sizes."""
        # 1) mamba_block_size not set (e.g. missing MODELS_CONFIG_MAP hook).
        self._register_jax_model(monkeypatch,
                                 self._jax_hybrid_model_cls(),
                                 set_mamba_block_size=False)
        with pytest.raises(ValueError, match="mamba_block_size is unset"):
            self._get_jax_layer_configs()

        # 2) All-attention or all-mamba layer kinds.
        num_layers = self.runner.model_config.get_num_layers(
            self.runner.parallel_config)
        for kind in ("attention", "mamba"):
            bad_cls = self._jax_hybrid_model_cls(layer_types_hook=False)
            bad_cls.get_hybrid_layer_types = classmethod(
                lambda cls, vllm_config, k=kind: [k] * num_layers)
            self._register_jax_model(monkeypatch, bad_cls)
            with pytest.raises(
                    ValueError,
                    match=
                    "needs >=1 mamba layer and exactly one attention shape"):
                self._get_jax_layer_configs()

        # 3) Missing mamba state classmethods raises AttributeError.
        incomplete_cls = self._jax_hybrid_model_cls()
        del incomplete_cls.get_mamba_state_shape_from_config
        self._register_jax_model(monkeypatch, incomplete_cls)
        with pytest.raises(AttributeError):
            self._get_jax_layer_configs()

    def test_get_kv_cache_spec_jax_hybrid_matches_torchax_page_size(
            self, monkeypatch):
        """The JAX and torchax paths share the page-size padding helper, so
        the same topology yields the same uniform page size."""
        from tpu_inference.runner.kv_cache_manager import KVCacheManager
        attn_page = 1024 * 1024
        jax_manager = KVCacheManager(self.runner)
        torchax_manager = KVCacheManager(self.runner)

        class DummyMamba(MambaBase):

            def __init__(self):
                super().__init__()

            def get_state_shape(self):
                return TestKVCacheManager._JAX_MAMBA_SHAPES

            def get_state_dtype(self):
                return TestKVCacheManager._JAX_MAMBA_DTYPES

            @property
            def mamba_type(self):
                return "dummy"

        self.runner.cache_config.mamba_block_size = (
            self.runner.cache_config.block_size)
        layers = {f"linear_attn.{i}": DummyMamba() for i in range(30)}
        for i in range(10):
            mock_attn = MagicMock(spec=Attention)
            mock_attn.num_kv_heads = 2
            mock_attn.head_size = 256
            layers[f"full_attn.{i}"] = mock_attn

        with patch(
                "tpu_inference.runner.kv_cache_manager."
                "get_attention_page_size_bytes",
                return_value=attn_page), \
             patch(
                "tpu_inference.runner.kv_cache_manager.utils.hbm_usage_bytes",
                side_effect=RuntimeError("no TPU")):
            torchax_manager.update_mamba_page_size_padded(layers)
            torchax_uniform = torchax_manager._hybrid_uniform_page_size_bytes
            jax_manager._set_hybrid_uniform_page_size(attn_page,
                                                      self._JAX_MAMBA_UNPADDED,
                                                      10, 30)

        assert torchax_uniform == attn_page + 3 * self._JAX_MAMBA_UNPADDED
        assert jax_manager._hybrid_uniform_page_size_bytes == torchax_uniform

    def test_jax_hybrid_helper_functions(self, monkeypatch):
        """Unit-test JAX hybrid helpers: registry lookup without import, PP
        slicing, validation errors, recurrent layer types, and mamba_type."""
        from tpu_inference.runner.kv_cache_manager import (
            _MODEL_LOADER_MODULE, _get_jax_hybrid_layer_kinds,
            _get_jax_mamba_type, _get_jax_model_class,
            _hf_recurrent_layer_types)

        assert _hf_recurrent_layer_types() == frozenset(
            {"linear_attention", "mamba"})

        hybrid_cls = self._jax_hybrid_model_cls()
        self._register_jax_model(monkeypatch, hybrid_cls)
        assert _get_jax_model_class(self.runner.vllm_config) is hybrid_cls
        assert _get_jax_model_class(SimpleNamespace(model_config=None)) is None
        with patch.dict("sys.modules", {_MODEL_LOADER_MODULE: None}):
            assert _get_jax_model_class(self.runner.vllm_config) is None
        assert _get_jax_model_class(
            SimpleNamespace(model_config=SimpleNamespace(
                architecture="UnknownForCausalLM"))) is None

        # PP slicing uses get_layers_start_end_indices when len(kinds) > num_layers.
        class _PPHybridModel(hybrid_cls):

            @classmethod
            def get_hybrid_layer_types(cls, vllm_config):
                return [
                    "attention", "attention", "mamba", "mamba", "mamba",
                    "attention", "mamba", "attention"
                ]

        self._register_jax_model(monkeypatch, _PPHybridModel)
        with monkeypatch.context() as mp:
            mp.setattr(type(self.runner.model_config),
                       "get_layers_start_end_indices",
                       lambda _self, _parallel_config: (4, 8),
                       raising=False)
            assert _get_jax_hybrid_layer_kinds(
                self.runner.vllm_config,
                num_layers=4) == ["mamba", "attention", "mamba", "attention"]

        # Truncation when get_layers_start_end_indices is absent.
        assert _get_jax_hybrid_layer_kinds(
            self.runner.vllm_config,
            num_layers=4) == ["attention", "attention", "mamba", "mamba"]

        # Errors: too few layers, invalid kinds, and missing layer_types.
        with pytest.raises(ValueError, match="cover 8 layers"):
            _get_jax_hybrid_layer_kinds(self.runner.vllm_config, num_layers=9)

        class _BadKinds(hybrid_cls):

            @classmethod
            def get_hybrid_layer_types(cls, vllm_config):
                return ["attention", "linear_attention"]

        self._register_jax_model(monkeypatch, _BadKinds)
        with pytest.raises(ValueError, match="invalid layer kinds"):
            _get_jax_hybrid_layer_kinds(self.runner.vllm_config, num_layers=2)

        no_hook_cls = self._jax_hybrid_model_cls(layer_types_hook=False)
        self._register_jax_model(monkeypatch, no_hook_cls)
        monkeypatch.delattr(self.runner.model_config.hf_text_config,
                            "layer_types",
                            raising=False)
        with pytest.raises(ValueError, match="layer_types"):
            _get_jax_hybrid_layer_kinds(self.runner.vllm_config, num_layers=2)

        # mamba_type hooks and validation errors.
        class _EnumMambaModel(hybrid_cls):

            @classmethod
            def get_mamba_type_from_config(cls, vllm_config):
                return MambaAttentionBackendEnum.LINEAR

        assert (_get_jax_mamba_type(
            _EnumMambaModel,
            self.runner.vllm_config) == MambaAttentionBackendEnum.LINEAR)

        class _StrMambaModel(hybrid_cls):

            @classmethod
            def get_mamba_type_from_config(cls, vllm_config):
                return "gdn_attn"

        assert (_get_jax_mamba_type(
            _StrMambaModel,
            self.runner.vllm_config) == MambaAttentionBackendEnum.GDN_ATTN)

        class _BadMambaModel(hybrid_cls):

            @classmethod
            def get_mamba_type_from_config(cls, vllm_config):
                return "unknown_mamba"

        with pytest.raises(ValueError, match="invalid mamba_type"):
            _get_jax_mamba_type(_BadMambaModel, self.runner.vllm_config)

    def _run_compact_mamba_override(self,
                                    manager,
                                    *,
                                    attn_page,
                                    unpadded_mamba,
                                    num_attn_layers=15,
                                    num_mamba_layers=45):
        """Helper: invoke `_maybe_set_compact_mamba_num_blocks_override` with
        the Qwen3.5-shaped layer counts (15 attn + 45 mamba layers). Sizing is
        expressed in layer counts, so it holds whether vLLM splits the mamba
        layers into 3 groups or collapses them into 1."""
        manager._maybe_set_compact_mamba_num_blocks_override(
            attn_page_size_bytes=attn_page,
            unpadded_mamba_page_size_bytes=unpadded_mamba,
            num_attn_layers=num_attn_layers,
            num_mamba_layers=num_mamba_layers,
        )

    def test_compact_mamba_override_sizes_mamba_by_active_slots(self):
        """Without prefix caching a request needs exactly one mamba slot, so
        the pool is `max_num_reqs + 1` (the +1 is the null block) and the
        attention pool takes every byte that is left."""
        # Mamba prefix caching off (vLLM HEAD keys it on enable_prefix_caching).
        set_mamba_prefix_caching(self.runner.cache_config, False)
        from tpu_inference.runner.kv_cache_manager import KVCacheManager
        manager = KVCacheManager(self.runner)
        manager.use_mla = False  # divisor is computed from ATTN_DATA.

        # 304 GiB across 4 mock devices (sum is total_limit).
        avail_per_device = 304 * (2**30) // 4
        attn_page = 2**20  # 1 MiB / block / attn layer
        unpadded_mamba = 4 * (2**20)  # 4 MiB / slot / mamba layer
        max_num_reqs = 256

        self.runner.cache_config.gpu_memory_utilization = 1.0
        self.runner.cache_config.num_gpu_blocks_override = None
        self.runner.model_config.max_model_len = 2048
        self.runner.scheduler_config = MagicMock(max_num_seqs=max_num_reqs)
        self.runner.max_num_reqs = max_num_reqs

        with patch(
                "tpu_inference.runner.kv_cache_manager.utils.hbm_usage_bytes",
                return_value=[(0, avail_per_device)] * 4):
            self._run_compact_mamba_override(manager,
                                             attn_page=attn_page,
                                             unpadded_mamba=unpadded_mamba)

        assert manager._mamba_num_blocks == max_num_reqs + 1
        # Attention pool is sized to fill the remaining per-tensor budget.
        # group_size=15 ⇒ avail_per_tensor = 304 GiB / 15.
        # mamba_per_tensor = 3 × 257 × 4 MiB.
        # N_attn = (avail_per_tensor − mamba_per_tensor) / (1 × 1 MiB).
        avail_per_tensor = (304 * 2**30) // 15
        expected_attn = (avail_per_tensor - 3 *
                         (max_num_reqs + 1) * unpadded_mamba) // attn_page
        assert (
            self.runner.cache_config.num_gpu_blocks_override == expected_attn)

    def test_compact_mamba_override_skipped_when_hbm_probe_fails(self):
        """`hbm_usage_bytes` raises on CPU-only test machines (no real
        devices to query). Compact-mamba must skip the override silently —
        no `_mamba_num_blocks`, no `num_gpu_blocks_override` — so vLLM
        keeps its uniform sizing. The page-size padding done elsewhere
        still keeps per-layer block IDs in range."""
        from tpu_inference.runner.kv_cache_manager import KVCacheManager
        manager = KVCacheManager(self.runner)
        manager.use_mla = False
        manager._hybrid_uniform_page_size_bytes = 2**20

        self.runner.cache_config.num_gpu_blocks_override = None
        self.runner.scheduler_config = MagicMock(max_num_seqs=256)
        self.runner.max_num_reqs = 256

        with patch(
                "tpu_inference.runner.kv_cache_manager.utils.hbm_usage_bytes",
                side_effect=RuntimeError("no devices")):
            self._run_compact_mamba_override(manager,
                                             attn_page=2**20,
                                             unpadded_mamba=4 * 2**20)

        assert manager._mamba_num_blocks is None
        assert self.runner.cache_config.num_gpu_blocks_override is None

    def test_compact_mamba_override_keeps_pinned_attention_pool(self):
        """A user-pinned `num_gpu_blocks_override` is the attention pool's
        size, full stop. Mamba is still sized compactly around it — its slots
        are per-request, so handing it the pinned attention count instead
        would burn HBM on slots no request can reach."""
        # Mamba prefix caching off (vLLM HEAD keys it on enable_prefix_caching).
        set_mamba_prefix_caching(self.runner.cache_config, False)
        from tpu_inference.runner.kv_cache_manager import KVCacheManager
        manager = KVCacheManager(self.runner)
        manager.use_mla = False
        manager._hybrid_uniform_page_size_bytes = 2**20

        self.runner.cache_config.gpu_memory_utilization = 1.0
        self.runner.cache_config.num_gpu_blocks_override = 999
        self.runner.model_config.max_model_len = 2048
        self.runner.scheduler_config = MagicMock(max_num_seqs=256)
        self.runner.max_num_reqs = 256

        with patch(
                "tpu_inference.runner.kv_cache_manager.utils.hbm_usage_bytes",
                return_value=[(0, 304 * (2**30) // 4)] * 4):
            self._run_compact_mamba_override(manager,
                                             attn_page=2**20,
                                             unpadded_mamba=4 * 2**20)

        assert self.runner.cache_config.num_gpu_blocks_override == 999
        assert manager._mamba_num_blocks == 257

    def test_compact_mamba_override_align_mode_default_multiplier(self):
        """In align mode a request gets `DEFAULT_MAMBA_CACHE_MULTIPLIER`
        mamba blocks — one to generate from, the rest to checkpoint prefixes
        into — and the attention pool takes the remaining HBM."""
        from tpu_inference.runner.kv_cache_manager import (
            DEFAULT_MAMBA_CACHE_MULTIPLIER, KVCacheManager)
        manager = KVCacheManager(self.runner)
        manager.use_mla = False

        total_hbm = 800 * (2**30)
        attn_page = 2**20
        unpadded_mamba = 2 * (2**20)
        max_num_reqs = 256

        self.runner.cache_config.gpu_memory_utilization = 1.0
        self.runner.cache_config.num_gpu_blocks_override = None
        set_mamba_prefix_caching(self.runner.cache_config, True)
        self.runner.model_config.max_model_len = 2048
        self.runner.scheduler_config = MagicMock(max_num_seqs=max_num_reqs)
        self.runner.max_num_reqs = max_num_reqs

        with patch(
                "tpu_inference.runner.kv_cache_manager.utils.hbm_usage_bytes",
                return_value=[(0, total_hbm // 4)] * 4):
            self._run_compact_mamba_override(manager,
                                             attn_page=attn_page,
                                             unpadded_mamba=unpadded_mamba)

        expected_mamba = max_num_reqs * DEFAULT_MAMBA_CACHE_MULTIPLIER + 1
        assert manager._mamba_num_blocks == expected_mamba
        assert self.runner.cache_config.mamba_num_blocks == expected_mamba

        avail_per_tensor = total_hbm // 15
        expected_attn = (avail_per_tensor -
                         3 * expected_mamba * unpadded_mamba) // attn_page
        assert (
            self.runner.cache_config.num_gpu_blocks_override == expected_attn)

    def test_compact_mamba_override_align_mode_custom_multiplier(self):
        """`custom_mamba_cache_multiplier` replaces the default blocks per
        request."""
        from tpu_inference.runner.kv_cache_manager import KVCacheManager
        manager = KVCacheManager(self.runner)
        manager.use_mla = False

        total_hbm = 800 * (2**30)
        attn_page = 2**20
        unpadded_mamba = 2 * (2**20)
        max_num_reqs = 256
        multiplier = 3

        self.runner.cache_config.gpu_memory_utilization = 1.0
        self.runner.cache_config.num_gpu_blocks_override = None
        set_mamba_prefix_caching(self.runner.cache_config, True)
        self.runner.model_config.max_model_len = 2048
        self.runner.vllm_config.additional_config[
            "custom_mamba_cache_multiplier"] = multiplier
        self.runner.scheduler_config = MagicMock(max_num_seqs=max_num_reqs)
        self.runner.max_num_reqs = max_num_reqs

        with patch(
                "tpu_inference.runner.kv_cache_manager.utils.hbm_usage_bytes",
                return_value=[(0, total_hbm // 4)] * 4):
            self._run_compact_mamba_override(manager,
                                             attn_page=attn_page,
                                             unpadded_mamba=unpadded_mamba)

        expected_mamba = max_num_reqs * multiplier + 1
        assert manager._mamba_num_blocks == expected_mamba
        assert self.runner.cache_config.mamba_num_blocks == expected_mamba

    def test_compact_mamba_override_align_mode_rebalances_over_budget(self):
        """When the two pools together burst HBM, the one that can serve more
        concurrent requests is scaled down. Here the mamba pool is sized for
        every request in the batch while the attention pool can only back a
        fraction of them, so mamba gives HBM back until both pools serve the
        same number of requests."""
        from tpu_inference.runner.kv_cache_manager import (
            DEFAULT_MAMBA_CACHE_MULTIPLIER, KVCacheManager)
        manager = KVCacheManager(self.runner)
        manager.use_mla = False

        total_hbm = 304 * (2**30)
        attn_page = 2**20
        unpadded_mamba = 2 * (2**20)
        max_num_reqs = 256
        max_model_len = 2048
        block_size = self.runner.cache_config.block_size  # 16

        self.runner.cache_config.gpu_memory_utilization = 1.0
        self.runner.cache_config.num_gpu_blocks_override = None
        set_mamba_prefix_caching(self.runner.cache_config, True)
        self.runner.model_config.max_model_len = max_model_len
        self.runner.scheduler_config = MagicMock(max_num_seqs=max_num_reqs)
        self.runner.max_num_reqs = max_num_reqs

        with patch(
                "tpu_inference.runner.kv_cache_manager.utils.hbm_usage_bytes",
                return_value=[(0, total_hbm // 4)] * 4):
            self._run_compact_mamba_override(manager,
                                             attn_page=attn_page,
                                             unpadded_mamba=unpadded_mamba)

        # Per-request cost: a full-length request needs
        # max_model_len / block_size attention blocks and
        # DEFAULT_MAMBA_CACHE_MULTIPLIER mamba blocks (× 3 mamba groups).
        avail_per_tensor = total_hbm // 15
        attn_blocks_per_req = max_model_len // block_size
        servable_reqs = avail_per_tensor // (
            attn_blocks_per_req * attn_page +
            DEFAULT_MAMBA_CACHE_MULTIPLIER * 3 * unpadded_mamba)
        expected_mamba = servable_reqs * DEFAULT_MAMBA_CACHE_MULTIPLIER + 1
        expected_attn = (avail_per_tensor -
                         3 * expected_mamba * unpadded_mamba) // attn_page

        assert servable_reqs < max_num_reqs  # the case under test
        assert manager._mamba_num_blocks == expected_mamba
        assert (
            self.runner.cache_config.num_gpu_blocks_override == expected_attn)
        # Both pools now back roughly the same number of concurrent requests.
        assert abs(expected_attn // attn_blocks_per_req -
                   expected_mamba // DEFAULT_MAMBA_CACHE_MULTIPLIER) <= 1

    def test_compact_mamba_override_align_spec_decode_deducts_fixed_scratch(
            self):
        """In align mode with speculative decoding, runner-owned scratch rows
        (`max_num_reqs_per_rank * (num_spec + 1) * dp_size`) are fixed overhead
        for the active batch, so tight-HBM re-splitting deducts scratch bytes
        first and balances attention against scheduler-usable mamba blocks."""
        from types import SimpleNamespace

        from tpu_inference.runner.kv_cache_manager import (
            DEFAULT_MAMBA_CACHE_MULTIPLIER, KVCacheManager)
        manager = KVCacheManager(self.runner)
        manager.use_mla = False

        total_hbm = 304 * (2**30)
        attn_page = 2**20
        unpadded_mamba = 2 * (2**20)
        max_num_reqs = 256
        max_model_len = 2048
        num_spec = 3
        scratch_per_req = num_spec + 1  # 4
        block_size = self.runner.cache_config.block_size  # 16

        self.runner.cache_config.gpu_memory_utilization = 1.0
        self.runner.cache_config.num_gpu_blocks_override = None
        set_mamba_prefix_caching(self.runner.cache_config, True)
        self.runner.model_config.max_model_len = max_model_len
        self.runner.scheduler_config = MagicMock(max_num_seqs=max_num_reqs)
        self.runner.max_num_reqs = max_num_reqs
        self.runner.vllm_config.speculative_config = SimpleNamespace(
            method="ngram",
            num_speculative_tokens=num_spec,
            prefill_skip_draft_verification=False)

        with patch(
                "tpu_inference.runner.kv_cache_manager.utils.hbm_usage_bytes",
                return_value=[(0, total_hbm // 4)] * 4):
            self._run_compact_mamba_override(manager,
                                             attn_page=attn_page,
                                             unpadded_mamba=unpadded_mamba)

        avail_per_tensor = total_hbm // 15
        attn_blocks_per_req = max_model_len // block_size
        scratch_num_blocks = max_num_reqs * scratch_per_req
        scratch_bytes_per_tensor = scratch_num_blocks * 3 * unpadded_mamba
        servable_reqs = (avail_per_tensor - scratch_bytes_per_tensor) // (
            attn_blocks_per_req * attn_page +
            DEFAULT_MAMBA_CACHE_MULTIPLIER * 3 * unpadded_mamba)
        expected_sched_mamba = (
            servable_reqs * DEFAULT_MAMBA_CACHE_MULTIPLIER + 1)
        expected_physical_mamba = expected_sched_mamba + scratch_num_blocks
        expected_attn = (avail_per_tensor - 3 * expected_physical_mamba *
                         unpadded_mamba) // attn_page

        assert servable_reqs < max_num_reqs
        assert manager._mamba_num_blocks == expected_physical_mamba
        assert self.runner.cache_config.mamba_num_blocks == expected_sched_mamba
        assert (
            self.runner.cache_config.num_gpu_blocks_override == expected_attn)
        assert abs(expected_attn // attn_blocks_per_req -
                   expected_sched_mamba // DEFAULT_MAMBA_CACHE_MULTIPLIER) <= 1

    def test_compact_mamba_override_raises_when_mamba_floor_eats_the_budget(
            self):
        """No usable fallback exists once mamba's floor takes everything.

        Returning without sizing leaves `_mamba_num_blocks` unset, and align
        mode then sizes the mamba arrays at the *attention* pool -- the
        over-allocation this pass exists to prevent. The engine would die in a
        JAX allocation with no hint of the cause, so raise here instead.
        """
        import pytest

        from tpu_inference.runner.kv_cache_manager import KVCacheManager
        manager = KVCacheManager(self.runner)
        manager.use_mla = False

        # 8 requests need 2 resident blocks each in align mode; at 3 mamba
        # groups' worth of layers that alone exceeds the tiny budget.
        total_hbm = 64 * (2**20)
        max_num_reqs = 8

        self.runner.cache_config.gpu_memory_utilization = 1.0
        self.runner.cache_config.num_gpu_blocks_override = None
        set_mamba_prefix_caching(self.runner.cache_config, True)
        self.runner.model_config.max_model_len = 2048
        self.runner.scheduler_config = MagicMock(max_num_seqs=max_num_reqs)
        self.runner.max_num_reqs = max_num_reqs

        with patch(
                "tpu_inference.runner.kv_cache_manager.utils.hbm_usage_bytes",
                return_value=[(0, total_hbm // 4)] * 4):
            with pytest.raises(ValueError, match="Cannot fit both KV pools"):
                self._run_compact_mamba_override(manager,
                                                 attn_page=2**20,
                                                 unpadded_mamba=2 * (2**20))

    def test_compact_mamba_override_align_mode_floors_at_resident_slots(self):
        """The re-split never takes mamba below what the active batch needs
        resident: `2 + num_spec` blocks per request in align mode, matching
        vLLM's own `MambaSpec.max_memory_usage_bytes` accounting."""
        from tpu_inference.runner.kv_cache_manager import KVCacheManager
        manager = KVCacheManager(self.runner)
        manager.use_mla = False

        # 2000 MiB per tensor: far too little to give every request 8 mamba
        # blocks (that alone would cost 513 × 3 × 2 MiB) plus an attention
        # pool, so the re-split runs and bottoms out at the floor.
        total_hbm = 2000 * (2**20) * 15
        attn_page = 2**20
        unpadded_mamba = 2 * (2**20)
        max_num_reqs = 64

        self.runner.cache_config.gpu_memory_utilization = 1.0
        self.runner.cache_config.num_gpu_blocks_override = None
        set_mamba_prefix_caching(self.runner.cache_config, True)
        self.runner.model_config.max_model_len = 2048
        self.runner.scheduler_config = MagicMock(max_num_seqs=max_num_reqs)
        self.runner.max_num_reqs = max_num_reqs

        with patch(
                "tpu_inference.runner.kv_cache_manager.utils.hbm_usage_bytes",
                return_value=[(0, total_hbm // 4)] * 4):
            self._run_compact_mamba_override(manager,
                                             attn_page=attn_page,
                                             unpadded_mamba=unpadded_mamba)

        # 2 resident blocks per request + the null block.
        assert manager._mamba_num_blocks == 2 * max_num_reqs + 1
        assert self.runner.cache_config.num_gpu_blocks_override > 0

    def test_compact_mamba_override_align_mode_pinned_attention_shrinks_mamba(
            self):
        """With attention pinned, mamba takes whatever HBM is left over —
        the user's pin is not overridden."""
        from tpu_inference.runner.kv_cache_manager import KVCacheManager
        manager = KVCacheManager(self.runner)
        manager.use_mla = False

        # avail_per_tensor = 2000 MiB, pinned attention costs 500 MiB, so
        # mamba gets 1500 MiB / (3 groups × 2 MiB) = 250 blocks — less than
        # the 8 × 64 + 1 = 513 it would ask for.
        total_hbm = 2000 * (2**20) * 15
        attn_page = 2**20
        unpadded_mamba = 2 * (2**20)
        max_num_reqs = 64
        pinned_attn = 500

        self.runner.cache_config.gpu_memory_utilization = 1.0
        self.runner.cache_config.num_gpu_blocks_override = pinned_attn
        set_mamba_prefix_caching(self.runner.cache_config, True)
        self.runner.model_config.max_model_len = 2048
        self.runner.scheduler_config = MagicMock(max_num_seqs=max_num_reqs)
        self.runner.max_num_reqs = max_num_reqs

        with patch(
                "tpu_inference.runner.kv_cache_manager.utils.hbm_usage_bytes",
                return_value=[(0, total_hbm // 4)] * 4):
            self._run_compact_mamba_override(manager,
                                             attn_page=attn_page,
                                             unpadded_mamba=unpadded_mamba)

        assert manager._mamba_num_blocks == 250
        assert self.runner.cache_config.mamba_num_blocks == 250
        assert self.runner.cache_config.num_gpu_blocks_override == pinned_attn

    def test_compact_mamba_override_pinned_attention_exceeding_hbm_raises(
            self):
        """A pinned attention pool that leaves no room for even the resident
        mamba slots is a configuration error, not something to silently
        shrink around."""
        import pytest

        from tpu_inference.runner.kv_cache_manager import KVCacheManager
        manager = KVCacheManager(self.runner)
        manager.use_mla = False

        avail_per_device = 10 * (2**30) // 4  # 10 GiB total HBM
        attn_page = 2**20
        unpadded_mamba = 2 * (2**20)
        max_num_reqs = 256

        self.runner.cache_config.gpu_memory_utilization = 1.0
        self.runner.cache_config.num_gpu_blocks_override = 100_000  # huge
        set_mamba_prefix_caching(self.runner.cache_config, True)
        self.runner.model_config.max_model_len = 2048
        self.runner.scheduler_config = MagicMock(max_num_seqs=max_num_reqs)
        self.runner.max_num_reqs = max_num_reqs

        with patch(
                "tpu_inference.runner.kv_cache_manager.utils.hbm_usage_bytes",
                return_value=[(0, avail_per_device)] * 4):
            with pytest.raises(ValueError, match="exceeds available HBM"):
                self._run_compact_mamba_override(manager,
                                                 attn_page=attn_page,
                                                 unpadded_mamba=unpadded_mamba)

    def test_update_mamba_page_size_padded_dcp_uses_kv_head_axis(self):
        """With DCP>1 (e.g. TP=8, model=4, dcp=2, num_kv_heads=4), KV heads
        are sharded only across KV_HEAD (4), not ATTN_HEAD (8). Using ATTN_HEAD
        double-counted DCP in get_padded_num_heads and halved available KV
        blocks on hybrid Mamba/GDN models."""
        dcp_mesh = MagicMock()
        dcp_mesh.shape = {
            'data': 1,
            'attn_dp': 1,
            'attn_dp_expert': 1,
            'expert': 1,
            'model': 4,
            'dcp': 2,
            'pcp': 1,
        }
        dcp_mesh.devices = np.empty((1, 1, 1, 1, 4, 2, 1), dtype=object)
        self.runner.mesh = dcp_mesh
        self.runner.cache_config.block_size = 128
        self.runner.cache_config.mamba_block_size = 128
        self.runner.kv_cache_dtype = torch.bfloat16
        self.runner.cache_config.mamba_page_size_padded = None

        class DummyMamba(MambaBase):

            def __init__(self):
                super().__init__()

            def get_state_shape(self):
                return ((3, 1280), (6, 128, 128))

            def get_state_dtype(self):
                return (torch.bfloat16, torch.float32)

            @property
            def mamba_type(self):
                return "dummy"

        layers: dict = {}
        for i in range(48):
            layers[f'linear_attn.{i}'] = DummyMamba()
        for i in range(16):
            mock_attn = MagicMock(spec=Attention)
            mock_attn.attn_type = AttentionType.DECODER
            mock_attn.num_kv_heads = 4
            mock_attn.head_size = 256
            mock_attn.sliding_window = None
            mock_attn.kv_sharing_target_layer_name = None
            layers[f'full_attn.{i}'] = mock_attn

        mamba_unpadded = 3 * 1280 * 2 + 6 * 128 * 128 * 4
        with patch.object(ShardingAxisName, '_cls', ShardingAxisNameBase):
            expected_attn_page = get_attention_page_size_bytes(
                dcp_mesh, 128, 4, 256, torch.bfloat16, False,
                self.runner.attention_backend)
            # Buggy ATTN_HEAD=8 would pad 4 KV heads up to 8 (2x page size).
            buggy_attn_page = get_attention_page_size_bytes(
                dcp_mesh, 128, 8, 256, torch.bfloat16, False,
                self.runner.attention_backend)
            assert buggy_attn_page == 2 * expected_attn_page

            with patch.object(
                    self.runner.kv_cache_manager,
                    '_maybe_set_compact_mamba_num_blocks_override',
            ) as mock_compact:
                self.runner.kv_cache_manager.update_mamba_page_size_padded(
                    layers)

        expected_uniform = expected_attn_page + 3 * mamba_unpadded
        assert (self.runner.cache_config.mamba_page_size_padded ==
                expected_uniform)
        mock_compact.assert_called_once_with(expected_attn_page,
                                             mamba_unpadded, 16, 48)

    def test_compact_mamba_override_accounts_for_kv_context_axis(self):
        """With KV_CONTEXT>1 (e.g. dcp=2), each physical attention page spans
        `block_size * context_cnt` tokens, so `attn_blocks_per_req` must divide
        `max_model_len` by `block_size * context_cnt` during over-budget
        align-mode rebalancing."""
        dcp_mesh = MagicMock()
        dcp_mesh.shape = {
            'data': 1,
            'attn_dp': 1,
            'attn_dp_expert': 1,
            'expert': 1,
            'model': 4,
            'dcp': 2,
            'pcp': 1,
        }
        dcp_mesh.devices = np.empty((1, 1, 1, 1, 4, 2, 1), dtype=object)
        self.runner.mesh = dcp_mesh
        manager = KVCacheManager(self.runner)
        manager.use_mla = False

        # Choose tight budget in align mode so the over-budget rebalance path
        # runs and `servable_reqs = avail // (attn_bytes_per_req + mamba_bytes_per_req)`
        # depends directly on `attn_blocks_per_req`.
        # With block_size=128, max_model_len=8192, dcp=2:
        #   attn_blocks_per_req = 8192 // (128 * 2) = 32 (vs 64 without dcp).
        # With DEFAULT_MAMBA_CACHE_MULTIPLIER=8 and total_hbm=1000 MiB:
        #   servable_reqs = 1000 // (32 + 8) = 25 -> mamba = 201 (> floor 129).
        block_size = 128
        max_model_len = 8192
        attn_page = 2**20  # 1 MiB / block / attn layer
        unpadded_mamba = 2**20  # 1 MiB / block / mamba layer
        num_attn_layers = 1
        num_mamba_layers = 1
        total_hbm = 1000 * (2**20)
        self.runner.cache_config.block_size = block_size
        self.runner.cache_config.gpu_memory_utilization = 1.0
        self.runner.cache_config.num_gpu_blocks_override = None
        set_mamba_prefix_caching(self.runner.cache_config, True)
        self.runner.model_config.max_model_len = max_model_len
        self.runner.scheduler_config = MagicMock(max_num_seqs=64)
        self.runner.max_num_reqs = 64

        with patch.object(ShardingAxisName, '_cls', ShardingAxisNameBase), \
             patch(
                 "tpu_inference.runner.kv_cache_manager.utils.hbm_usage_bytes",
                 return_value=[(0, total_hbm // 8)] * 8):
            self._run_compact_mamba_override(
                manager,
                attn_page=attn_page,
                unpadded_mamba=unpadded_mamba,
                num_attn_layers=num_attn_layers,
                num_mamba_layers=num_mamba_layers,
            )

        min_b, per_req_b = mamba_blocks_per_request(self.runner.vllm_config,
                                                    is_align_mode=True)
        assert per_req_b == DEFAULT_MAMBA_CACHE_MULTIPLIER
        expected_servable = total_hbm // ((32 + per_req_b) * (2**20))
        expected_mamba = mamba_pool_size(expected_servable, per_req_b, 1)
        assert expected_mamba > mamba_pool_size(64, min_b, 1)
        assert manager._mamba_num_blocks == expected_mamba
        assert (self.runner.cache_config.num_gpu_blocks_override ==
                (total_hbm - expected_mamba * (2**20)) // attn_page)

    def test_get_kv_cache_spec_pure_attention_no_cache_config_updates(self):
        mock_attn = MagicMock(spec=MambaBase)
        layers = {'layer.0': mock_attn}
        self.runner.vllm_config.compilation_config.static_forward_context = layers

        with patch('tpu_inference.runner.kv_cache_manager.get_layers_from_vllm_config', return_value=layers), \
             patch.object(self.runner.kv_cache_manager, 'update_mamba_page_size_padded') as mock_update:
            mock_update.assert_not_called()

    def test_hybrid_mamba_num_blocks(self):
        # Mamba prefix caching off (vLLM HEAD keys it on enable_prefix_caching).
        set_mamba_prefix_caching(self.runner.cache_config, False)
        num_blocks = 100
        # The duplicate-path num_blocks calc now uses the TPU-actual
        # attention per-block size (`get_attention_page_size_bytes`) on
        # both sides of the comparison — so the mock spec's `num_kv_heads`,
        # `head_size`, `block_size`, and `dtype` have to produce the
        # expected `attn_page_size` when fed through that function.
        attn_spec_block_size = self.runner.vllm_config.cache_config.block_size
        attn_spec_num_kv_heads = 8
        attn_spec_head_size = 128
        attn_spec_dtype = torch.bfloat16
        attn_page_size = get_attention_page_size_bytes(self.runner.mesh,
                                                       attn_spec_block_size,
                                                       attn_spec_num_kv_heads,
                                                       attn_spec_head_size,
                                                       attn_spec_dtype, False)

        mamba_shapes = ((4, 128), (8, 32, 32))
        mamba_dtypes = (torch.bfloat16, torch.float32)

        mamba_unpadded_page_size = sum(
            int(np.prod(shape)) * torch.tensor([], dtype=dtype).element_size()
            for shape, dtype in zip(mamba_shapes, mamba_dtypes))

        mamba_spec = MambaSpec(
            block_size=self.runner.vllm_config.cache_config.block_size,
            shapes=mamba_shapes,
            dtypes=mamba_dtypes,
            page_size_padded=attn_page_size)

        # Total tensor size derived from sum of the unpadded Mamba page size and the Attention page size
        tensor_size = num_blocks * (mamba_unpadded_page_size + attn_page_size)

        attn_spec = MagicMock(spec=AttentionSpec)
        attn_spec.block_size = attn_spec_block_size
        attn_spec.page_size_bytes = attn_page_size
        attn_spec.num_kv_heads = attn_spec_num_kv_heads
        attn_spec.head_size = attn_spec_head_size
        attn_spec.dtype = attn_spec_dtype

        layer_names = ['layer.0', 'layer.1']
        kv_cache_groups = [
            self._make_group(['layer.0'], mamba_spec),
            self._make_group(['layer.1'], attn_spec),
        ]
        kv_cache_tensors = [
            KVCacheTensor(
                size=tensor_size,
                layers=layer_names,
                layer_stride=tensor_size,
                block_stride=attn_page_size,
            )
        ]
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_groups,
        )

        self.runner.initialize_kv_cache(kv_cache_config)

        # Should duplicate the shared cache and allocate successfully with the appropriate num_blocks
        assert len(self.runner.kv_caches) == 2

        # Check that mamba num_blocks are capped at max_num_reqs + 1
        # (recurrent state: one slot per active request).
        mamba_states = self.runner.kv_caches[0]
        assert len(mamba_states) == 2
        expected_mamba_blocks = self.runner.max_num_reqs + 1
        assert mamba_states[0].shape[0] == expected_mamba_blocks
        assert mamba_states[1].shape[0] == expected_mamba_blocks

        attn_cache = self.runner.kv_caches[1]
        assert attn_cache.shape[0] == num_blocks

    def test_hybrid_num_blocks_matches_vllm_pool_for_qwen35_topology(self):
        """Regression test for the OOB block-id bug observed on Qwen3.5.

        vLLM's hybrid allocator groups Qwen3.5's 40 layers into 4 kv-cache
        groups (1 full-attn + 3 linear-attn/mamba), then builds
        `group_size=10` `KVCacheTensor`s, each `shared_by` one layer per
        group (so shared_by has 4 layer names). Block ids are drawn from a
        single shared pool of size `kv_cache_config.num_blocks`. Before the
        fix, per-layer num_blocks on TPU was `tensor.size /
        total_group_page_size` (~vllm_num_blocks / 3.5 for Qwen3.5), so the
        scheduler could hand out a block id beyond a layer's cache range.

        After the fix, every layer spec is padded so
        `tensor.size / uniform_page_size == kv_cache_config.num_blocks`, and
        each duplicated per-layer cache has exactly that many slots.
        """
        num_blocks = 7  # matches gpu-memory-utilization=0.36 in the repro

        # Attention per-block size comes from `get_attention_page_size_bytes`
        # (same as what `update_mamba_page_size_padded` uses) — on fp8
        # models this differs from `spec.real_page_size_bytes` because of
        # TPU packing, so stay consistent.
        attn_spec_block_size = self.runner.vllm_config.cache_config.block_size
        attn_spec_num_kv_heads = 8
        attn_spec_head_size = 128
        attn_spec_dtype = torch.bfloat16
        attn_page_size = get_attention_page_size_bytes(self.runner.mesh,
                                                       attn_spec_block_size,
                                                       attn_spec_num_kv_heads,
                                                       attn_spec_head_size,
                                                       attn_spec_dtype, False)

        mamba_shapes = ((3, 12288), (64, 128, 128))
        mamba_dtypes = (torch.bfloat16, torch.float32)
        mamba_unpadded = sum(
            int(np.prod(shape)) * torch.tensor([], dtype=dtype).element_size()
            for shape, dtype in zip(mamba_shapes, mamba_dtypes))

        # 1 full-attn + 3 linear-attn per shared_by, so the spec padding
        # applied by the fix is (1*attn + 3*mamba_unpadded).
        uniform_page_size = attn_page_size + 3 * mamba_unpadded

        # vLLM computes this for hybrid: tensor.size = uniform * num_blocks.
        tensor_size = uniform_page_size * num_blocks

        # Every layer spec reports `page_size_bytes == uniform_page_size`
        # after the fix (MambaSpec via page_size_padded, AttentionSpec via
        # page_size_padded as well).
        mamba_spec = MambaSpec(
            block_size=self.runner.vllm_config.cache_config.block_size,
            shapes=mamba_shapes,
            dtypes=mamba_dtypes,
            page_size_padded=uniform_page_size,
        )

        attn_spec = MagicMock(spec=AttentionSpec)
        attn_spec.block_size = attn_spec_block_size
        attn_spec.page_size_bytes = uniform_page_size
        attn_spec.num_kv_heads = attn_spec_num_kv_heads
        attn_spec.head_size = attn_spec_head_size
        attn_spec.dtype = attn_spec_dtype

        # 10 shared_by tensors, each holding 1 attn + 3 mamba layers
        # (Qwen3.5: 10 full-attn, 30 linear-attn).
        layer_names_per_tensor = [(f'attn.{i}', f'mamba_a.{i}', f'mamba_b.{i}',
                                   f'mamba_c.{i}') for i in range(10)]
        attn_layer_names = [t[0] for t in layer_names_per_tensor]
        mamba_a_names = [t[1] for t in layer_names_per_tensor]
        mamba_b_names = [t[2] for t in layer_names_per_tensor]
        mamba_c_names = [t[3] for t in layer_names_per_tensor]

        kv_cache_groups = [
            self._make_group(attn_layer_names, attn_spec),
            self._make_group(mamba_a_names, mamba_spec),
            self._make_group(mamba_b_names, mamba_spec),
            self._make_group(mamba_c_names, mamba_spec),
        ]
        kv_cache_tensors = [
            KVCacheTensor(
                size=tensor_size,
                layers=list(names),
                layer_stride=tensor_size,
                block_stride=uniform_page_size,
            ) for names in layer_names_per_tensor
        ]
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_groups,
        )

        set_mamba_prefix_caching(self.runner.vllm_config.cache_config, True)
        self.runner.initialize_kv_cache(kv_cache_config)

        # 10 tensors × 4 duplicated layers = 40 caches, one per layer.
        assert len(self.runner.kv_caches) == 40

        # When mamba_cache_mode == 'align', every layer's physical cache holds
        # exactly `kv_cache_config.num_blocks` slots so block ids from
        # vLLM's shared pool can never index out of range.
        for name in (attn_layer_names + mamba_a_names + mamba_b_names +
                     mamba_c_names):
            idx = self.runner.layer_name_to_kvcache_index[name]
            cache = self.runner.kv_caches[idx]
            if isinstance(cache, tuple):  # mamba: (conv_state, ssm_state)
                for state in cache:
                    assert state.shape[0] == num_blocks, (
                        f"layer {name} mamba state has "
                        f"{state.shape[0]} blocks but expected "
                        f"{num_blocks}")
            else:
                assert cache.shape[0] == num_blocks, (
                    f"layer {name} attn cache has {cache.shape[0]} blocks "
                    f"but vLLM pool has {num_blocks}")

    # --- DeepseekV4 packed KV cache (vLLM #48993 byte-offset overlay groups)

    def _ds_v4_groups(self, num_swa_layers=5):
        """DSv4-Flash-style cache groups: 2 CSA layers (0-1), each with a
        main latent, an indexer k_cache and two compressor state caches, one
        HCA layer (2) with its own latent and state cache, plus SWA-only
        layers (3+); every layer has a swa_cache. Specs mirror what the TPU
        DSv4 classes register (block_size 1024, byte-addressed uint8
        latents, f32 compressor state)."""
        main_spec = MLAAttentionSpec(block_size=1024,
                                     num_kv_heads=1,
                                     head_size=640,
                                     dtype=torch.uint8,
                                     tokens_per_state=4)
        idx_spec = MLAAttentionSpec(block_size=1024,
                                    num_kv_heads=1,
                                    head_size=256,
                                    dtype=torch.uint8,
                                    tokens_per_state=4)
        hca_spec = MLAAttentionSpec(block_size=1024,
                                    num_kv_heads=1,
                                    head_size=1024,
                                    dtype=torch.uint8,
                                    tokens_per_state=128)
        swa_spec = MLAAttentionSpec(block_size=128,
                                    num_kv_heads=1,
                                    head_size=1024,
                                    dtype=torch.uint8)
        main_state_spec = MLAAttentionSpec(block_size=16,
                                           num_kv_heads=1,
                                           head_size=2048,
                                           dtype=torch.float32)
        idx_state_spec = MLAAttentionSpec(block_size=16,
                                          num_kv_heads=1,
                                          head_size=512,
                                          dtype=torch.float32)
        # HCA states are hosted on a CSA NoPE array (131072B page), so they are
        # paged at 32 states/block -- a different (block_size, sliding_window)
        # family than the CSA/indexer states, hence their own cache group.
        hca_state_spec = MLAAttentionSpec(block_size=32,
                                          num_kv_heads=1,
                                          head_size=1024,
                                          dtype=torch.float32)

        mla_specs, state_specs, hca_state_specs = {}, {}, {}
        for i in range(2):
            mla_specs[f"model.layers.{i}.attn"] = main_spec
            mla_specs[f"model.layers.{i}.attn.indexer.k_cache"] = idx_spec
            state_specs[
                f"model.layers.{i}.attn.compressor.state_cache"] = main_state_spec
            state_specs[f"model.layers.{i}.attn.indexer.compressor."
                        "state_cache"] = idx_state_spec
        mla_specs["model.layers.2.attn"] = hca_spec
        hca_state_specs[
            "model.layers.2.attn.compressor.state_cache"] = hca_state_spec
        swa_names = [
            f"model.layers.{i}.attn.swa_cache" for i in range(num_swa_layers)
        ]
        # vLLM splits the swa layers into two cache groups (layers[i::2]),
        # like DSv4-Flash's 43 swa layers over 21 CSA layers.
        swa_specs_0 = {name: swa_spec for name in swa_names[0::2]}
        swa_specs_1 = {name: swa_spec for name in swa_names[1::2]}

        groups = []
        for block_size, manager_cfg, specs in (
            (1024, FullAttentionManager.config(), mla_specs),
            (16, SlidingWindowManager.config(sliding_window=8), state_specs),
            (32, SlidingWindowManager.config(sliding_window=128),
             hca_state_specs),
            (128, SlidingWindowManager.config(sliding_window=4096),
             swa_specs_0),
            (128, SlidingWindowManager.config(sliding_window=4096),
             swa_specs_1),
        ):
            groups.append(
                KVCacheGroup(kv_cache_specs=specs,
                             manager_config=manager_cfg,
                             block_size=block_size,
                             dcp_sharded=True))
        return groups

    @staticmethod
    def _ds_v4_page_bytes(groups):
        return {
            name: group.kv_cache_specs[name].page_size_bytes
            for group in groups
            for name in group.layer_names
        }

    def _ds_v4_packed_tensors(self, groups, num_blocks):
        """Mirror vLLM's `_get_packed_kv_cache_layout` (#48993): lay each
        cache group out densely in one shared block slab and emit one
        KVCacheTensor per distinct byte offset, shared by all layers (from
        different groups) at that offset."""
        page_bytes = self._ds_v4_page_bytes(groups)
        layers_by_offset = {}
        block_stride = 0
        for group in groups:
            offset = 0
            for name in group.layer_names:
                layers_by_offset.setdefault(offset, []).append(name)
                offset += page_bytes[name]
            block_stride = max(block_stride, offset)
        return [
            KVCacheTensor(size=block_stride * num_blocks,
                          layers=layers_by_offset[offset],
                          offset=offset,
                          block_stride=block_stride,
                          layer_stride=block_stride)
            for offset in sorted(layers_by_offset)
        ]

    def _init_ds_v4(self, kv_cache_config):
        self.runner.kv_cache_manager.use_mla = True
        # The DSv4 path writes MLA_KV_PACKING_SIZE and MLA_TRANSPOSE_KV_CACHE
        # into os.environ, where every later MLA test in the process would read
        # them; patch.dict puts the environment back.
        with patch.dict(os.environ), patch(
                'tpu_inference.runner.kv_cache_manager.is_ds_v4',
                return_value=True):
            self.runner.initialize_kv_cache(kv_cache_config)

    def _assert_ds_v4_overlays(self, num_blocks):
        idx_map = self.runner.layer_name_to_kvcache_index
        caches = self.runner.kv_caches

        # 5 MLA arrays + 2 CSA rope companions + 1 standalone for the 3rd
        # layer of the 3-layer swa group (there are only 2 CSA NoPE arrays).
        assert len(caches) == 8
        for cache in caches:
            assert cache.shape[0] == num_blocks
            assert cache.dtype == jnp.uint8

        # Every MLA layer owns its own array, shaped for the kernel that
        # reads it: CSA NoPE 512B/token (one 4x128 row) with a companion
        # rope array at 128B/token, the indexer 256B/token, HCA raw bf16 at
        # 1024B/token (two rows).
        assert idx_map['model.layers.0.attn'] == 0
        assert idx_map['model.layers.0.attn_rope'] == 1
        assert idx_map['model.layers.0.attn.indexer.k_cache'] == 2
        assert idx_map['model.layers.1.attn'] == 3
        assert idx_map['model.layers.1.attn_rope'] == 4
        assert idx_map['model.layers.1.attn.indexer.k_cache'] == 5
        assert idx_map['model.layers.2.attn'] == 6
        assert caches[0].shape == (num_blocks, 256, 4, 128)
        assert caches[1].shape == (num_blocks, 64, 4, 128)
        assert caches[2].shape == (num_blocks, 64, 4, 256)
        assert caches[6].shape == (num_blocks, 16, 4, 128)

        # CSA / indexer compressor state caches share their own compressed-KV
        # layer's array (the compressor kernel writes state + compressed KV
        # through one buffer there).
        for i in range(2):
            assert (idx_map[f'model.layers.{i}.attn.compressor.state_cache'] ==
                    idx_map[f'model.layers.{i}.attn'])
            assert (idx_map[f'model.layers.{i}.attn.indexer.compressor.'
                            'state_cache'] ==
                    idx_map[f'model.layers.{i}.attn.indexer.k_cache'])
        # The HCA state cache goes on a CSA NoPE array instead of its own HCA
        # array, whose page holds only 2 token states (vs 32) and would make
        # the state block table 16x longer than SMEM can hold. Its cache group
        # holds nothing else, so the first CSA NoPE array is free.
        assert (idx_map['model.layers.2.attn.compressor.state_cache'] ==
                idx_map['model.layers.0.attn'])
        assert (idx_map['model.layers.2.attn.compressor.state_cache']
                != idx_map['model.layers.2.attn'])

        # swa_caches overlay the CSA NoPE arrays (never the indexer or HCA
        # arrays), by position: distinct within one cache group (shared block
        # table), reused across groups (disjoint block IDs).
        csa_nope_indices = {
            idx_map['model.layers.0.attn'],
            idx_map['model.layers.1.attn'],
        }
        swa_groups = [[f'model.layers.{i}.attn.swa_cache' for i in (0, 2, 4)],
                      [f'model.layers.{i}.attn.swa_cache' for i in (1, 3)]]
        group_indices = []
        for group_layers in swa_groups:
            indices = [idx_map[name] for name in group_layers]
            assert len(set(indices)) == len(indices)
            for index in indices[:len(csa_nope_indices)]:
                assert index in csa_nope_indices
            group_indices.append(indices)
        # Same position in different groups -> same array.
        for position in range(min(len(indices) for indices in group_indices)):
            assert len({indices[position] for indices in group_indices}) == 1
        # The overflow swa layer got a standalone array with the CSA NoPE
        # geometry (a swa page and a CSA NoPE page hold the same bytes).
        assert idx_map['model.layers.4.attn.swa_cache'] == 7
        assert caches[7].shape == caches[idx_map['model.layers.0.attn']].shape

    def test_initialize_kv_cache_ds_v4_packed_overlay(self):
        # New (post-#48993) packed layout: shared_by groups layers from
        # different cache groups at the same byte offset.
        num_blocks = 32
        groups = self._ds_v4_groups()
        tensors = self._ds_v4_packed_tensors(groups, num_blocks)

        # The layout must produce the mixed offset group shape that crashed
        # the old slot-based logic: one byte offset shared by layers from
        # three or more different cache groups.
        group_of = {
            name: index
            for index, group in enumerate(groups)
            for name in group.layer_names
        }
        mixed = [
            tensor for tensor in tensors
            if len({group_of[name]
                    for name in tensor.layers}) >= 3
        ]
        assert mixed, "test setup should produce a mixed offset group"

        kv_cache_config = KVCacheConfig(num_blocks=num_blocks,
                                        kv_cache_tensors=tensors,
                                        kv_cache_groups=groups)
        self._init_ds_v4(kv_cache_config)
        self._assert_ds_v4_overlays(num_blocks)

    def test_initialize_kv_cache_ds_v4_legacy_slot_grouping(self):
        # Pre-#48993 slot-based grouping (one page-size slot per tensor,
        # main latents grouped with swa caches, indexer caches alone) must
        # produce the same overlay plan.
        num_blocks = 32
        groups = self._ds_v4_groups()
        page_bytes = self._ds_v4_page_bytes(groups)

        buckets = {}
        for group in groups:
            slot_count = {}
            for name in group.layer_names:
                page_size = page_bytes[name]
                slot = slot_count.get(page_size, 0)
                slot_count[page_size] = slot + 1
                bucket = buckets.setdefault(page_size, [])
                if slot == len(bucket):
                    bucket.append([])
                bucket[slot].append(name)
        block_stride = sum(page_size * len(slots)
                           for page_size, slots in buckets.items())
        tensors = [
            KVCacheTensor(size=block_stride * num_blocks,
                          layers=slot,
                          block_stride=block_stride,
                          layer_stride=block_stride)
            for slots in buckets.values() for slot in slots
        ]

        kv_cache_config = KVCacheConfig(num_blocks=num_blocks,
                                        kv_cache_tensors=tensors,
                                        kv_cache_groups=groups)
        self._init_ds_v4(kv_cache_config)
        self._assert_ds_v4_overlays(num_blocks)

    def test_initialize_kv_cache_ds_v4_swa_overflow_shared_across_groups(self):
        # Both swa cache groups overflow the 2 CSA NoPE arrays at position 2.
        # The overflow layers live in *different* cache groups, so they never
        # own the same block ID and must share one standalone array -- one
        # array per overflow position, not per overflowing layer.
        num_blocks = 32
        groups = self._ds_v4_groups(num_swa_layers=6)
        swa_groups = [
            group.layer_names for group in groups
            if any('swa_cache' in name for name in group.layer_names)
        ]
        assert [len(names) for names in swa_groups] == [3, 3]

        tensors = self._ds_v4_packed_tensors(groups, num_blocks)
        kv_cache_config = KVCacheConfig(num_blocks=num_blocks,
                                        kv_cache_tensors=tensors,
                                        kv_cache_groups=groups)
        self._init_ds_v4(kv_cache_config)

        idx_map = self.runner.layer_name_to_kvcache_index
        caches = self.runner.kv_caches
        # 5 MLA arrays + 2 CSA rope companions + 1 shared overflow array (not
        # 2: one per overflow position, shared by both groups).
        assert len(caches) == 8
        overflow = [idx_map[names[2]] for names in swa_groups]
        assert overflow[0] == overflow[1] == 7
        assert caches[7].shape == caches[idx_map['model.layers.0.attn']].shape
        # The overlaid positions stay shared too, and stay distinct in-group.
        for names in swa_groups:
            indices = [idx_map[name] for name in names]
            assert len(set(indices)) == len(indices)
        assert ([idx_map[name] for name in swa_groups[0]
                 ] == [idx_map[name] for name in swa_groups[1]])

    def _ds_v4_hca_state_group(self, groups):
        for group in groups:
            names = group.layer_names
            if any(
                    name.endswith('.compressor.state_cache')
                    and 'indexer' not in name and 'layers.2' in name
                    for name in names):
                return group
        raise AssertionError('no HCA state group')

    def test_initialize_kv_cache_ds_v4_hca_state_overflows_csa_arrays(self):
        # 3 HCA state caches but only 2 CSA NoPE arrays to host them: the
        # third falls through to the overflow pool, never to a CSA array a
        # sibling state cache already took.
        num_blocks = 32
        groups = self._ds_v4_groups()
        hca_group = self._ds_v4_hca_state_group(groups)
        base_spec = hca_group.kv_cache_specs[
            'model.layers.2.attn.compressor.state_cache']
        hca_specs = dict(hca_group.kv_cache_specs)
        mla_group = next(group for group in groups
                         if 'model.layers.2.attn' in group.layer_names)
        mla_specs = dict(mla_group.kv_cache_specs)
        hca_layer_spec = mla_specs['model.layers.2.attn']
        for i in (3, 4):
            mla_specs[f'model.layers.{i}.attn'] = hca_layer_spec
            hca_specs[
                f'model.layers.{i}.attn.compressor.state_cache'] = base_spec

        rebuilt = []
        for group in groups:
            specs = group.kv_cache_specs
            if group is hca_group:
                specs = hca_specs
            elif group is mla_group:
                specs = mla_specs
            rebuilt.append(
                KVCacheGroup(kv_cache_specs=specs,
                             manager_config=group.manager_config,
                             block_size=group.block_size,
                             dcp_sharded=group.dcp_sharded))

        tensors = self._ds_v4_packed_tensors(rebuilt, num_blocks)
        self._init_ds_v4(
            KVCacheConfig(num_blocks=num_blocks,
                          kv_cache_tensors=tensors,
                          kv_cache_groups=rebuilt))

        idx_map = self.runner.layer_name_to_kvcache_index
        caches = self.runner.kv_caches
        csa_nope = [
            idx_map['model.layers.0.attn'], idx_map['model.layers.1.attn']
        ]
        state_indices = [
            idx_map[f'model.layers.{i}.attn.compressor.state_cache']
            for i in (2, 3, 4)
        ]
        # Distinct within the group (they share a block table), first two on
        # the CSA NoPE arrays, the third on an array of the same shape from
        # the overflow pool.
        assert len(set(state_indices)) == 3
        assert state_indices[:2] == csa_nope
        assert state_indices[2] not in csa_nope
        assert caches[state_indices[2]].shape == caches[csa_nope[0]].shape

    def test_initialize_kv_cache_ds_v4_same_group_collision_raises(self):
        # Layers of one cache group share a block table, so two of them on one
        # array would write the same rows. The overlay maps the i-th HCA state
        # onto the i-th CSA NoPE array, which is only safe because the HCA
        # states are always their own cache group; if vLLM ever merges them
        # with the CSA states (already on those arrays), fail loudly at
        # startup rather than silently corrupt the cache.
        num_blocks = 32
        groups = self._ds_v4_groups()
        hca_group = self._ds_v4_hca_state_group(groups)
        state_group = next(group for group in groups
                           if 'model.layers.0.attn.compressor.state_cache' in
                           group.layer_names)
        merged_specs = dict(state_group.kv_cache_specs)
        merged_specs.update(hca_group.kv_cache_specs)

        rebuilt = []
        for group in groups:
            if group is hca_group:
                continue
            specs = (merged_specs
                     if group is state_group else group.kv_cache_specs)
            rebuilt.append(
                KVCacheGroup(kv_cache_specs=specs,
                             manager_config=group.manager_config,
                             block_size=group.block_size,
                             dcp_sharded=group.dcp_sharded))

        tensors = self._ds_v4_packed_tensors(rebuilt, num_blocks)
        kv_cache_config = KVCacheConfig(num_blocks=num_blocks,
                                        kv_cache_tensors=tensors,
                                        kv_cache_groups=rebuilt)

        with pytest.raises(ValueError, match=r"\[kv-cache\].*same array"):
            self._init_ds_v4(kv_cache_config)

    def test_initialize_kv_cache_ds_v4_missing_k_cache_raises(self):
        # A compressor state cache without its compressed-KV layer must fail
        # with a self-contained error, not a bare assert.
        num_blocks = 32
        groups = self._ds_v4_groups()
        kept_groups = []
        for group in groups:
            specs = {
                name: spec
                for name, spec in group.kv_cache_specs.items()
                if 'indexer.k_cache' not in name
            }
            if not specs:
                continue
            kept_groups.append(
                KVCacheGroup(kv_cache_specs=specs,
                             manager_config=group.manager_config,
                             block_size=group.block_size,
                             dcp_sharded=group.dcp_sharded))
        tensors = self._ds_v4_packed_tensors(kept_groups, num_blocks)
        kv_cache_config = KVCacheConfig(num_blocks=num_blocks,
                                        kv_cache_tensors=tensors,
                                        kv_cache_groups=kept_groups)

        with pytest.raises(ValueError, match=r"\[kv-cache\].*state_cache"):
            self._init_ds_v4(kv_cache_config)

    def test_maybe_reinitialize_input_batch_hybrid_mamba_dcp(self):
        # Under DCP > 1, FullAttention groups scale their logical block size by
        # KV_CONTEXT, whereas Mamba groups keep replicated per-rank state and
        # retain their raw block size.
        mamba_spec = MagicMock(spec=MambaSpec)
        mamba_spec.block_size = 256
        attn_spec = AttentionSpec(
            block_size=256,
            num_kv_heads=4,
            head_size=128,
            dtype=torch.bfloat16,
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=100,
            kv_cache_tensors=[],
            kv_cache_groups=[
                self._make_group(["layers.0.mamba"], mamba_spec),
                self._make_group(["layers.1.attn"], attn_spec),
            ],
        )

        with patch(
                "tpu_inference.runner.kv_cache_manager.utils.get_mesh_shape_product",
                return_value=4):
            self.runner.kv_cache_manager.maybe_reinitialize_input_batch(
                kv_cache_config)

        block_tables = self.runner.input_batch.block_table.block_tables
        assert len(block_tables) == 2
        assert block_tables[0].max_num_blocks_per_req == (
            self.runner.max_model_len // 256)
        assert block_tables[1].max_num_blocks_per_req == (
            self.runner.max_model_len // (256 * 4))
