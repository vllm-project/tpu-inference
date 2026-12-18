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

import io
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from vllm.config import (CacheConfig, ModelConfig, ParallelConfig,
                         SchedulerConfig, SpeculativeConfig, VllmConfig)
from vllm.config.multimodal import BaseDummyOptions
from vllm.distributed.aux_output_connector.connector import \
    AuxOutputConnectorMetadata

from tpu_inference.core.mamba_prefix_caching import set_mamba_prefix_caching
from tpu_inference.layers.common.attention_metadata import \
    MAMBA_READ_OFFSET_FROM_BLOCK_TABLE
from tpu_inference.models.common.interface import (ModelInterface,
                                                   MultiModalInterface)
from tpu_inference.runner import utils as runner_utils
from tpu_inference.runner.routed_experts import TPUAuxOutputWorker
from tpu_inference.runner.tpu_runner import TPUModelRunner


class TestTPUJaxRunner:

    def setup_method(self):
        # Mock JAX dependencies
        self.mock_devices = [MagicMock(coords=i) for i in range(1)]
        self.mock_rng_key = MagicMock()
        device_array = np.array(jax.devices()[:1]).reshape(1, 1, 1, -1)
        self.mock_mesh = jax.make_mesh(device_array.shape,
                                       ('data', 'attn_dp', 'expert', 'model'))
        with patch('jax.devices', return_value=self.mock_devices), \
             patch('jax.make_mesh', return_value=self.mock_mesh), \
             patch('jax.random.key', return_value=self.mock_rng_key), \
             patch('tpu_inference.runner.tpu_runner.get_model', return_value=MagicMock()), \
             patch('tpu_inference.runner.tpu_runner.make_optimized_mesh', return_value=self.mock_mesh):

            model_config = ModelConfig(tokenizer_mode="auto",
                                       trust_remote_code=False,
                                       seed=0,
                                       dtype='bfloat16')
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
            speculative_config = SpeculativeConfig(
                model='ngram',
                num_speculative_tokens=5,
                prompt_lookup_max=4,
            )
            vllm_config = VllmConfig(
                model_config=model_config,
                cache_config=cache_config,
                scheduler_config=scheduler_config,
                parallel_config=parallel_config,
                speculative_config=speculative_config,
                observability_config={},
                additional_config={},
            )

            self.runner = TPUModelRunner(vllm_config,
                                         devices=self.mock_devices)

    def test_get_supported_tasks_runner(self):
        """Test get_supported_tasks for generate runner type."""
        supported_tasks = self.runner.get_supported_tasks()
        assert supported_tasks == ("generate", )

    def test_get_input_ids_embeds(self):
        """Tests _get_input_ids_embeds for both multimodal and text-only models."""
        # 1. ===== Setup =====
        dummy_input_ids = jnp.array([1, 2, 3])
        dummy_mm_embeds = [jnp.ones((10, 128))]
        dummy_is_mm_embed = jnp.array([False, True, True], dtype=jnp.bool_)
        dummy_final_embeds = jnp.ones((3, 128))

        # Mock the embedding function
        self.mock_get_input_embed_fn = MagicMock()
        self.runner.embed_input_ids_fn = self.mock_get_input_embed_fn
        self.mock_get_input_embed_fn.return_value = dummy_final_embeds
        self.runner.state_leaves = MagicMock()

        # 2. ===== Act & Assert (Multimodal) =====
        self.runner.is_multimodal_model = True

        input_ids_res, inputs_embeds_res = self.runner._get_input_ids_embeds(
            dummy_input_ids, dummy_mm_embeds, dummy_is_mm_embed)

        assert input_ids_res is None
        np.testing.assert_array_equal(np.asarray(inputs_embeds_res),
                                      np.asarray(dummy_final_embeds))
        self.mock_get_input_embed_fn.assert_called_once_with(
            self.runner.state_leaves,
            dummy_input_ids,
            dummy_mm_embeds,
            is_multimodal=dummy_is_mm_embed)

        # 3. ===== Act & Assert (Multimodal w/o mm embeds) =====
        self.mock_get_input_embed_fn.reset_mock()
        self.runner.is_multimodal_model = True

        # Without mm_embeds in the current scheduled tokens
        input_ids_res, inputs_embeds_res = self.runner._get_input_ids_embeds(
            dummy_input_ids, None, None)

        assert inputs_embeds_res is None
        np.testing.assert_array_equal(np.asarray(input_ids_res),
                                      np.asarray(dummy_input_ids))
        self.mock_get_input_embed_fn.assert_not_called()

        # 4. ===== Act & Assert (Text-only) =====
        self.mock_get_input_embed_fn.reset_mock()
        self.runner.is_multimodal_model = False

        input_ids_res, inputs_embeds_res = self.runner._get_input_ids_embeds(
            dummy_input_ids, dummy_mm_embeds, dummy_is_mm_embed)

        assert inputs_embeds_res is None
        np.testing.assert_array_equal(np.asarray(input_ids_res),
                                      np.asarray(dummy_input_ids))
        self.mock_get_input_embed_fn.assert_not_called()

    @patch('tpu_inference.runner.tpu_runner.TPUSupportedSamplingMetadata')
    def test_prepare_inputs_hybrid_kvcache(self, mock_sampling_metadata):
        # create hybrid kv cache config
        # 20 layers, 10 full attn + 10 sw attn
        self._create_mock_hybrid_kv_cache_config()

        # Mock scheduler output.
        scheduler_output = MagicMock()
        scheduler_output.total_num_scheduled_tokens = 10
        scheduler_output.num_scheduled_tokens = {'req1': 10}
        scheduler_output.scheduled_spec_decode_tokens = {}
        scheduler_output.grammar_bitmask = None

        # Mock input_batch
        self.runner.input_batch = MagicMock()
        self.runner.input_batch.max_decode_tokens = 1
        self.runner.input_batch.num_reqs = 1
        self.runner.input_batch.req_ids = ['req1']
        self.runner.input_batch.req_id_to_index = {'req1': 0}
        self.runner.input_batch.num_computed_tokens_cpu = np.array([10])
        self.runner.input_batch.token_ids_cpu = np.random.randint(
            0, 1000, (8, 64), dtype=np.int32)
        # Concrete numpy array so `.copy()` returns a real ndarray
        # (otherwise the surrounding `device_array` introspection on
        # `MagicMock` recurses on every `dtype` access).
        self.runner.input_batch.mamba_state_indices_cpu = np.zeros(
            self.runner.max_num_reqs, dtype=np.int32)
        self.runner.input_batch._mamba_local_slots = 16

        # Mock block tables
        # there will be 2 block tables since there are 2 kv cache groups
        mock_block_table = MagicMock()
        mock_block_table.max_num_blocks_per_req = 8
        mock_block_table.get_cpu_tensor.return_value = np.zeros((1, 8),
                                                                dtype=np.int32)
        self.runner.input_batch.block_table = [
            mock_block_table, mock_block_table
        ]

        mock_sampling_instance = MagicMock()
        mock_sampling_metadata.from_input_batch.return_value = mock_sampling_instance

        output = self.runner._prepare_inputs(scheduler_output)
        assert len(output) == 12
        input_ids, positions, attention_metadata, sampling_metadata, logits_indices, spec_decode_metadata, logits_indices_selector, padded_num_reqs, req_ids_dp, padded_num_scheduled_tokens_per_dp_rank, tokens_indices_selector, shared_attention_metadata = output
        # assert it will create attention metadata for each layer.
        assert isinstance(attention_metadata, dict)
        assert len(attention_metadata) == 20

    def test_prepare_inputs_skips_sampling_metadata_for_pooling_fast_path(
            self):
        """When skip_sampling_metadata is True, _prepare_inputs must not build
        TPUSupportedSamplingMetadata from the input batch and must return an
        empty TPUSupportedSamplingMetadata."""
        from tpu_inference.layers.jax.sample.sampling_metadata import \
            TPUSupportedSamplingMetadata

        self._create_mock_hybrid_kv_cache_config()
        self.runner.skip_sampling_metadata = True

        scheduler_output = MagicMock()
        scheduler_output.total_num_scheduled_tokens = 10
        scheduler_output.num_scheduled_tokens = {'req1': 10}
        scheduler_output.scheduled_spec_decode_tokens = {}
        scheduler_output.grammar_bitmask = None

        self.runner.input_batch = MagicMock()
        self.runner.input_batch.max_decode_tokens = 1
        self.runner.input_batch.num_reqs = 1
        self.runner.input_batch.req_ids = ['req1']
        self.runner.input_batch.req_id_to_index = {'req1': 0}
        self.runner.input_batch.num_computed_tokens_cpu = np.array([10])
        self.runner.input_batch.token_ids_cpu = np.random.randint(
            0, 1000, (8, 64), dtype=np.int32)
        self.runner.input_batch.mamba_state_indices_cpu = np.zeros(
            self.runner.max_num_reqs, dtype=np.int32)
        self.runner.input_batch._mamba_local_slots = 16

        mock_block_table = MagicMock()
        mock_block_table.max_num_blocks_per_req = 8
        mock_block_table.get_cpu_tensor.return_value = np.zeros((1, 8),
                                                                dtype=np.int32)
        self.runner.input_batch.block_table = [
            mock_block_table, mock_block_table
        ]

        with patch.object(
                TPUSupportedSamplingMetadata,
                'from_input_batch',
                side_effect=AssertionError(
                    "from_input_batch must not be called"),
        ) as mock_from_batch:
            output = self.runner._prepare_inputs(scheduler_output)

        mock_from_batch.assert_not_called()
        sampling_metadata = output[3]
        assert isinstance(sampling_metadata, TPUSupportedSamplingMetadata)
        assert sampling_metadata.temperature is None
        assert sampling_metadata.do_sampling is False

    def _create_mock_hybrid_kv_cache_config(self):
        mock_kv_cache_config = MagicMock()
        mock_kv_cache_group1 = MagicMock()
        mock_kv_cache_group1.layer_names = [f'layer.{i}' for i in range(10)]
        mock_kv_cache_group2 = MagicMock()
        mock_kv_cache_group2.layer_names = [
            f'layer.{i}' for i in range(10, 20)
        ]
        mock_kv_cache_config.kv_cache_groups = [
            mock_kv_cache_group1, mock_kv_cache_group2
        ]
        mock_kv_cache_config.has_mamba_layers = False
        self.runner.kv_cache_config = mock_kv_cache_config
        self.runner.use_hybrid_kvcache = True

    @patch('tpu_inference.runner.tpu_runner.continue_decode')
    @patch('jax.device_get')
    def test_execute_continue_decode_with_routed_experts(
            self, mock_device_get, mock_continue_decode):
        """_execute_continue_decode() should retrieve and format MoE expert indices correctly."""
        runner = MagicMock()
        runner.scheduler_config.async_scheduling = False
        runner.max_num_reqs = 8
        runner.max_model_len = 512
        runner.dp_size = 1
        runner.vllm_config.parallel_config.data_parallel_size = 1
        runner.vllm_config.parallel_config.is_moe_model = False
        runner.input_batch.num_reqs = 2
        runner.input_batch.req_ids = ["req1", "req2"]
        runner.input_batch.req_id_to_index = {"req1": 0, "req2": 1}
        runner.input_batch.num_tokens_no_spec = [10, 20]
        runner.input_batch.token_ids_cpu = np.zeros((8, 512), dtype=np.int32)
        runner.requests = {"req1": MagicMock(), "req2": MagicMock()}
        runner._get_min_remaining_slots.return_value = 30
        runner.vllm_config.additional_config = {"max_decode_steps": 5}
        runner.static_max_decode_steps = 5
        runner.model_config.get_vocab_size.return_value = 1000
        runner.model_config.hf_config = MagicMock(eos_token_id=999,
                                                  pad_token_id=0)
        runner.eos_token_id = 999
        runner.pad_token_id = 0
        runner.layer_name_to_kvcache_index = {}
        runner.block_size = 16
        # Single KV-cache group, so routing slots key off group 0. Must be a
        # real int: MagicMock.__index__() returns 1, which would index past
        # the one-group block_ids below.
        runner.routed_experts_attn_gid = 0
        runner.requests["req1"].num_computed_tokens = 0
        runner.requests["req1"].block_ids = [[10]]
        runner.requests["req2"].num_computed_tokens = 0
        runner.requests["req2"].block_ids = [[20]]
        runner.aux_output_worker = TPUAuxOutputWorker(
            SimpleNamespace(model_config=SimpleNamespace(
                get_num_experts=lambda: 8)),
            SimpleNamespace(num_blocks=32),
            block_size=16,
            dp_size=1)
        runner.aux_output_worker.begin_step(
            AuxOutputConnectorMetadata(0, {
                "req1": 0,
                "req2": 0
            }, {}, ()))

        # Mock continue_decode output
        # Unpacks: generated_tokens, final_kv_caches, final_state, final_rng, all_expert_indices
        mock_generated_tokens = MagicMock()
        mock_all_expert_indices = MagicMock()
        mock_final_state = MagicMock()
        mock_continue_decode.return_value = (
            mock_generated_tokens,
            MagicMock(),  # kv_caches
            mock_final_state,  # final_state
            MagicMock(),  # final_rng
            mock_all_expert_indices,
            None)

        # continue_decode now returns fixed-size stacked buffers; the caller
        # trims them with final_state.step_counter via a single device_get of
        # (generated_tokens, all_expert_indices, step_counter).
        mock_tokens_cpu = np.zeros((5, 8), dtype=np.int32)
        mock_experts_cpu = np.arange(5 * 3 * 8 * 2,
                                     dtype=np.int32).reshape(5, 3, 8, 2)

        def device_get_side_effect(arg):
            if isinstance(arg, tuple) and len(arg) == 2:
                tokens_arg, _ = arg
                if tokens_arg is mock_generated_tokens:
                    return mock_tokens_cpu, np.int32(5)
            elif arg is mock_all_expert_indices:
                return mock_experts_cpu
            return arg

        mock_device_get.side_effect = device_get_side_effect

        # Setup scheduler output
        scheduler_output = MagicMock()
        scheduler_output.num_scheduled_tokens = {"req1": 1, "req2": 1}
        scheduler_output.assigned_dp_rank = {}

        runner._prepare_inputs.return_value = (
            np.zeros(8, dtype=np.int32),  # input_ids
            None,
            None,
            None,
            np.array([0, 1, -1, -1, -1, -1, -1, -1], dtype=np.int32),
            None,
            None,
            None,
            None,
            None,
            None,
            None)

        # Execute target method
        from tpu_inference.runner.tpu_runner import TPUModelRunner
        TPUModelRunner._execute_continue_decode(runner, scheduler_output)

        mock_continue_decode.assert_called_once()
        assert mock_continue_decode.call_args.kwargs["max_decode_steps"] == 5
        assert mock_continue_decode.call_args.kwargs[
            "static_max_decode_steps"] == 5

        # Each request gets its 5 burst rows (num_layers=3, top_k=2) from
        # position 0, read back through its own block (10 and 20).
        output_runner_output = runner._continue_decode_output
        assert output_runner_output is not None
        aux_output = output_runner_output.aux_output_connector_output
        assert set(aux_output) == {"req1", "req2"}
        for req_idx, req_id in enumerate(["req1", "req2"]):
            assert aux_output[req_id].token_start == 0
            np.testing.assert_array_equal(aux_output[req_id].rows,
                                          mock_experts_cpu[:, :, req_idx, :])

        # Verify scheduler_output.num_scheduled_tokens is not mutated by the runner
        assert scheduler_output.num_scheduled_tokens["req1"] == 1
        assert scheduler_output.num_scheduled_tokens["req2"] == 1

    @patch('tpu_inference.runner.tpu_runner.continue_decode')
    @patch('jax.device_get')
    def test_execute_continue_decode_standard(self, mock_device_get,
                                              mock_continue_decode):
        """_execute_continue_decode() should compute steps, slice/trim generated tokens, and update cpu state."""
        runner = MagicMock()
        runner.scheduler_config.async_scheduling = False
        runner.max_num_reqs = 8
        runner.max_model_len = 512
        runner.dp_size = 1
        runner.vllm_config.parallel_config.data_parallel_size = 1
        runner.vllm_config.parallel_config.is_moe_model = False
        runner.input_batch.num_reqs = 3
        runner.input_batch.req_ids = ["req1", "req2", "req3"]
        runner.input_batch.req_id_to_index = {"req1": 0, "req2": 1, "req3": 2}

        # Initialize token_ids_cpu buffer
        runner.input_batch.token_ids_cpu = np.zeros((8, 512), dtype=np.int32)

        req_mock1 = MagicMock(output_token_ids=[1, 2, 3])
        req_mock2 = MagicMock(output_token_ids=[4])
        req_mock3 = MagicMock(output_token_ids=[5, 6])
        runner.requests = {
            "req1": req_mock1,
            "req2": req_mock2,
            "req3": req_mock3
        }

        # Setup remaining slots to check capping logic
        # req1 has 15 slots left, req2 has 5 slots left, req3 has 20 slots left.
        # min_remaining = 5. max_decode_steps should be capped at min(10, 5) = 5.
        runner._get_min_remaining_slots.return_value = 5
        runner.vllm_config.additional_config = {"max_decode_steps": 10}
        runner.static_max_decode_steps = 10

        runner.model_config.get_vocab_size.return_value = 1000
        runner.model_config.hf_config = MagicMock(eos_token_id=999,
                                                  pad_token_id=0)
        runner.eos_token_id = 999
        runner.pad_token_id = 0
        runner.layer_name_to_kvcache_index = {}
        runner.continue_decode_eos_check_interval = 1

        # Mock continue_decode output
        mock_generated_tokens = MagicMock()
        mock_final_state = MagicMock()
        mock_continue_decode.return_value = (
            mock_generated_tokens,
            MagicMock(),  # kv_caches
            mock_final_state,  # final_state
            MagicMock(),  # final_rng
            None,  # all_expert_indices
            None,
        )

        # Mock jax.device_get output for generated tokens
        # Shape (max_decode_steps, batch_size) -> (5, 8)
        # We will simulate:
        # req1: generates [101, 102, 999, 0, 0] (hits EOS at step 2)
        # req2: generates [201, 202, 203, 204, 999] (hits EOS at step 4)
        # req3: generates [301, 302, 303, 304, 305] (no EOS)
        mock_tokens_cpu = np.zeros((5, 8), dtype=np.int32)
        mock_tokens_cpu[:, 0] = [101, 102, 999, 0, 0]
        mock_tokens_cpu[:, 1] = [201, 202, 203, 204, 999]
        mock_tokens_cpu[:, 2] = [301, 302, 303, 304, 305]

        # New contract: caller does a single device_get of
        # (generated_tokens, all_expert_indices, step_counter) and trims to
        # step_counter (= 5 here, so all rows are kept).
        def device_get_side_effect(arg):
            if isinstance(arg, tuple) and len(arg) == 2:
                tokens_arg, _ = arg
                if tokens_arg is mock_generated_tokens:
                    return mock_tokens_cpu, np.int32(5)
            return arg

        mock_device_get.side_effect = device_get_side_effect

        # Setup scheduler output
        scheduler_output = MagicMock()
        scheduler_output.num_scheduled_tokens = {
            "req1": 1,
            "req2": 1,
            "req3": 1
        }

        # Mock attn_metadata.seq_lens_cpu
        mock_seq_lens_cpu = np.array([10, 20, 30, 0, 0, 0, 0, 0])
        runner.input_batch.num_tokens = mock_seq_lens_cpu.copy()
        runner.input_batch.num_tokens_no_spec = mock_seq_lens_cpu.copy()

        attn_metadata = MagicMock()
        attn_metadata.seq_lens_cpu = mock_seq_lens_cpu
        runner._prepare_inputs.return_value = (
            np.zeros(8, dtype=np.int32),  # input_ids
            None,
            attn_metadata,
            None,
            np.array([0, 1, 2, -1, -1, -1, -1, -1], dtype=np.int32),
            None,
            None,
            None,
            None,
            None,
            None,
            None)

        # Execute target method
        from tpu_inference.runner.tpu_runner import TPUModelRunner
        TPUModelRunner._execute_continue_decode(runner, scheduler_output)

        # 1. Verify step capping logic: max_decode_steps = min(10, 5) = 5.
        mock_continue_decode.assert_called_once()
        assert mock_continue_decode.call_args.kwargs["max_decode_steps"] == 5
        assert mock_continue_decode.call_args.kwargs[
            "static_max_decode_steps"] == 10
        called_init_state = mock_continue_decode.call_args.kwargs["init_state"]
        expected_active_mask = np.array(
            [True, True, True, False, False, False, False, False])
        np.testing.assert_array_equal(called_init_state.active_mask,
                                      expected_active_mask)

        # 2. Verify generated tokens are trimmed at EOS and placed in output
        output = runner._continue_decode_output
        assert output is not None

        # req1: [101, 102, 999] (length 3)
        assert output.sampled_token_ids[0] == [101, 102, 999]
        # req2: [201, 202, 203, 204, 999] (length 5)
        assert output.sampled_token_ids[1] == [201, 202, 203, 204, 999]
        # req3: [301, 302, 303, 304, 305] (length 5)
        assert output.sampled_token_ids[2] == [301, 302, 303, 304, 305]

        # 3. Verify CPU token_ids_cpu buffer is updated correctly
        # req1 starts at 10. next 3 tokens written.
        np.testing.assert_array_equal(
            runner.input_batch.token_ids_cpu[0, 10:13], [101, 102, 999])
        # req2 starts at 20. next 5 tokens written.
        np.testing.assert_array_equal(
            runner.input_batch.token_ids_cpu[1, 20:25],
            [201, 202, 203, 204, 999])
        # req3 starts at 30. next 5 tokens written.
        np.testing.assert_array_equal(
            runner.input_batch.token_ids_cpu[2, 30:35],
            [301, 302, 303, 304, 305])

        # 4. Verify request output_token_ids are extended
        assert req_mock1.output_token_ids == [1, 2, 3, 101, 102, 999]
        assert req_mock2.output_token_ids == [4, 201, 202, 203, 204, 999]
        assert req_mock3.output_token_ids == [5, 6, 301, 302, 303, 304, 305]

        # 5. Verify attention metadata sequence lengths are advanced
        # req1: 10 -> 13
        assert attn_metadata.seq_lens_cpu[0] == 13
        # req2: 20 -> 25
        assert attn_metadata.seq_lens_cpu[1] == 25
        # req3: 30 -> 35
        assert attn_metadata.seq_lens_cpu[2] == 35

        # 6. Verify default continue_decode_eos_check_interval parameter passed to continue_decode
        assert mock_continue_decode.call_args.kwargs[
            "continue_decode_eos_check_interval"] == 1

    @patch('tpu_inference.runner.tpu_runner.continue_decode')
    @patch('jax.device_get')
    def test_execute_continue_decode_eos_check_interval_config(
            self, mock_device_get, mock_continue_decode):
        """_execute_continue_decode() should pass continue_decode_eos_check_interval (sourced from the CONTINUE_DECODE_EOS_CHECK_INTERVAL env var) through to continue_decode."""
        runner = MagicMock()
        runner.max_num_reqs = 8
        runner.max_model_len = 512
        runner.dp_size = 1
        runner.vllm_config.parallel_config.data_parallel_size = 1
        runner.vllm_config.parallel_config.is_moe_model = False
        runner.scheduler_config.async_scheduling = False
        runner.vllm_config.additional_config = {
            "enable_continue_decode": True,
            "max_decode_steps": 5,
        }
        runner.continue_decode_eos_check_interval = 5
        runner.static_max_decode_steps = 5
        runner.input_batch.num_reqs = 1
        runner.input_batch.req_ids = ["req1"]
        runner.input_batch.req_id_to_index = {"req1": 0}
        runner.input_batch.token_ids_cpu = np.zeros((8, 512), dtype=np.int32)
        runner.requests = {"req1": MagicMock(output_token_ids=[])}
        runner._get_min_remaining_slots.return_value = 5
        runner.model_config.get_vocab_size.return_value = 1000
        runner.eos_token_id = 999
        runner.pad_token_id = 0
        runner.layer_name_to_kvcache_index = {}

        mock_generated_tokens = MagicMock()
        mock_final_state = MagicMock()
        mock_continue_decode.return_value = (
            mock_generated_tokens,
            MagicMock(),
            mock_final_state,
            MagicMock(),
            None,
            None,
        )

        mock_tokens_cpu = np.zeros((5, 8), dtype=np.int32)
        mock_tokens_cpu[:, 0] = [101, 999, 0, 0, 0]

        def device_get_side_effect(arg):
            if isinstance(arg, tuple) and len(arg) == 2:
                return mock_tokens_cpu, np.int32(5)
            return arg

        mock_device_get.side_effect = device_get_side_effect

        mock_seq_lens_cpu = np.array([10, 0, 0, 0, 0, 0, 0, 0])
        runner.input_batch.num_tokens = mock_seq_lens_cpu.copy()
        runner.input_batch.num_tokens_no_spec = mock_seq_lens_cpu.copy()

        attn_metadata = MagicMock()
        attn_metadata.seq_lens_cpu = mock_seq_lens_cpu
        runner._prepare_inputs.return_value = (
            np.zeros(8, dtype=np.int32),
            None,
            attn_metadata,
            None,
            np.array([0, -1, -1, -1, -1, -1, -1, -1], dtype=np.int32),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

        from tpu_inference.runner.tpu_runner import TPUModelRunner
        TPUModelRunner._execute_continue_decode(
            runner, MagicMock(num_scheduled_tokens={"req1": 1}))

        mock_continue_decode.assert_called_once()
        assert mock_continue_decode.call_args.kwargs[
            "continue_decode_eos_check_interval"] == 5

    @patch('tpu_inference.runner.tpu_runner.continue_decode')
    @patch('jax.device_get')
    def test_execute_continue_decode_sharded(self, mock_device_get,
                                             mock_continue_decode):
        """_execute_continue_decode() should realign generated tokens correctly when dp_size > 1."""
        runner = MagicMock()
        runner.scheduler_config.async_scheduling = False
        runner.max_num_reqs = 8
        runner.max_model_len = 512
        runner.dp_size = 2
        runner.vllm_config.parallel_config.data_parallel_size = 2
        runner.vllm_config.parallel_config.is_moe_model = False
        runner.input_batch.num_reqs = 3
        runner.input_batch.req_ids = ["req1", "req2", "req3"]
        # req1 and req2 are in Rank 0 (slots 0, 1)
        # req3 is in Rank 1 (slot 0)
        runner.input_batch.req_id_to_index = {"req1": 0, "req2": 1, "req3": 2}

        # Initialize token_ids_cpu buffer
        runner.input_batch.token_ids_cpu = np.zeros((8, 512), dtype=np.int32)

        req_mock1 = MagicMock(output_token_ids=[1, 2, 3])
        req_mock2 = MagicMock(output_token_ids=[4])
        req_mock3 = MagicMock(output_token_ids=[5, 6])
        runner.requests = {
            "req1": req_mock1,
            "req2": req_mock2,
            "req3": req_mock3
        }

        runner._get_min_remaining_slots.return_value = 5
        runner.vllm_config.additional_config = {"max_decode_steps": 10}
        runner.static_max_decode_steps = 10

        runner.model_config.get_vocab_size.return_value = 1000
        runner.model_config.hf_config = MagicMock(eos_token_id=999,
                                                  pad_token_id=0)
        runner.eos_token_id = 999
        runner.pad_token_id = 0
        runner.layer_name_to_kvcache_index = {}

        # Mock continue_decode output
        mock_generated_tokens = MagicMock()
        mock_final_state = MagicMock()
        mock_continue_decode.return_value = (
            mock_generated_tokens,
            MagicMock(),  # kv_caches
            mock_final_state,  # final_state
            MagicMock(),  # final_rng
            None,  # all_expert_indices
            None,
        )

        # Mock jax.device_get output for generated tokens
        # Shape (max_decode_steps, padded_total_num_scheduled_tokens) -> (5, 8)
        mock_tokens_cpu = np.zeros((5, 8), dtype=np.int32)
        # Rank 0 (slots 0, 1, 2, 3)
        mock_tokens_cpu[:, 0] = [101, 102, 999, 0, 0]  # req1
        mock_tokens_cpu[:, 1] = [201, 202, 203, 204, 999]  # req2
        # Rank 1 (slots 0, 1, 2, 3)
        mock_tokens_cpu[:, 4] = [301, 302, 303, 304, 305]  # req3

        # New contract: caller does a single device_get of
        # (generated_tokens, all_expert_indices, step_counter) and trims to
        # step_counter (= 5 here, so all rows are kept).
        def device_get_side_effect(arg):
            if isinstance(arg, tuple) and len(arg) == 2:
                tokens_arg, _ = arg
                if tokens_arg is mock_generated_tokens:
                    return mock_tokens_cpu, np.int32(5)
            return arg

        mock_device_get.side_effect = device_get_side_effect

        # Setup scheduler output
        scheduler_output = MagicMock()
        scheduler_output.num_scheduled_tokens = {
            "req1": 1,
            "req2": 1,
            "req3": 1
        }

        # Mock attn_metadata.seq_lens_cpu
        mock_seq_lens_cpu = np.array([10, 20, 30, 0, 0, 0, 0, 0])
        runner.input_batch.num_tokens = mock_seq_lens_cpu.copy()
        runner.input_batch.num_tokens_no_spec = mock_seq_lens_cpu.copy()

        attn_metadata = MagicMock()
        attn_metadata.seq_lens_cpu = mock_seq_lens_cpu

        # logits_indices: Rank 0 has 2 active, Rank 1 has 1 active.
        # padded_num_reqs_per_dp_rank = 4
        # logits_indices = [0, 1, -1, -1,  0, -1, -1, -1]
        # logits_indices_selector = [0, 1, 4]
        runner._prepare_inputs.return_value = (
            np.zeros(8, dtype=np.int32),  # input_ids
            None,
            attn_metadata,
            None,
            np.array([0, 1, -1, -1, 0, -1, -1, -1],
                     dtype=np.int32),  # logits_indices
            None,
            [0, 1, 4],  # logits_indices_selector
            None,
            None,
            None,
            [0, 1, 4],
            None)

        # Execute target method
        from tpu_inference.runner.tpu_runner import TPUModelRunner
        TPUModelRunner._execute_continue_decode(runner, scheduler_output)

        # Verify generated tokens are trimmed at EOS and placed in output
        output = runner._continue_decode_output
        assert output is not None
        assert output.req_ids == ["req1", "req2", "req3"]

        # req1: [101, 102, 999] (length 3)
        assert output.sampled_token_ids[0] == [101, 102, 999]
        # req2: [201, 202, 203, 204, 999] (length 5)
        assert output.sampled_token_ids[1] == [201, 202, 203, 204, 999]
        # req3: [301, 302, 303, 304, 305] (length 5)
        assert output.sampled_token_ids[2] == [301, 302, 303, 304, 305]

        # Verify CPU token_ids_cpu buffer is updated correctly
        # req1 starts at 10. next 3 tokens written.
        np.testing.assert_array_equal(
            runner.input_batch.token_ids_cpu[0, 10:13], [101, 102, 999])
        # req2 starts at 20. next 5 tokens written.
        np.testing.assert_array_equal(
            runner.input_batch.token_ids_cpu[1, 20:25],
            [201, 202, 203, 204, 999])
        # req3 starts at 30. next 5 tokens written.
        np.testing.assert_array_equal(
            runner.input_batch.token_ids_cpu[2, 30:35],
            [301, 302, 303, 304, 305])

        # Verify request output_token_ids are extended
        assert req_mock1.output_token_ids == [1, 2, 3, 101, 102, 999]
        assert req_mock2.output_token_ids == [4, 201, 202, 203, 204, 999]
        assert req_mock3.output_token_ids == [5, 6, 301, 302, 303, 304, 305]

    @patch('tpu_inference.runner.tpu_runner.continue_decode')
    @patch('jax.device_get')
    def test_execute_continue_decode_async(self, mock_device_get,
                                           mock_continue_decode):
        """_execute_continue_decode() under async scheduling should handle pre_async_results, extract next_tokens_in_tpu, and return AsyncTPUModelRunnerOutput."""
        runner = MagicMock()
        runner.max_num_reqs = 8
        runner.max_model_len = 512
        runner.dp_size = 1
        runner.vllm_config.parallel_config.data_parallel_size = 1
        runner.vllm_config.parallel_config.is_moe_model = False
        runner.scheduler_config.async_scheduling = True
        runner.input_batch.num_reqs = 2
        runner.input_batch.req_ids = ["req1", "req2"]
        runner.input_batch.req_id_to_index = {"req1": 0, "req2": 1}

        runner.input_batch.token_ids_cpu = np.zeros((8, 512), dtype=np.int32)
        runner.input_batch.num_tokens = np.array([10, 20, 0, 0, 0, 0, 0, 0],
                                                 dtype=np.int32)
        runner.input_batch.num_tokens_no_spec = np.array(
            [10, 20, 0, 0, 0, 0, 0, 0], dtype=np.int32)
        runner.input_batch.num_computed_tokens_cpu = np.array(
            [10, 20, 0, 0, 0, 0, 0, 0], dtype=np.int32)

        req_mock1 = MagicMock(output_token_ids=[1, 2, 3],
                              num_computed_tokens=10)
        req_mock2 = MagicMock(output_token_ids=[4], num_computed_tokens=20)
        runner.requests = {
            "req1": req_mock1,
            "req2": req_mock2,
        }

        runner._get_min_remaining_slots.return_value = 5
        runner.vllm_config.additional_config = {"max_decode_steps": 5}
        runner.static_max_decode_steps = 5
        runner.continue_decode_eos_check_interval = 5
        runner.model_config.get_vocab_size.return_value = 1000
        runner.model_config.hf_config = MagicMock(eos_token_id=999,
                                                  pad_token_id=0)
        runner.eos_token_id = 999
        runner.pad_token_id = 0
        runner.layer_name_to_kvcache_index = {}

        mock_generated_tokens = MagicMock()
        mock_generated_tokens.shape = (5, 2)
        mock_final_state = MagicMock()
        mock_final_state.step_counter = jnp.array(5, dtype=jnp.int32)
        mock_continue_decode.return_value = (
            mock_generated_tokens,
            MagicMock(),  # kv_caches
            mock_final_state,
            MagicMock(),  # final_rng
            None,
            None,
        )

        mock_tokens_cpu = np.zeros((5, 2), dtype=np.int32)
        mock_tokens_cpu[:, 0] = [101, 102, 999, 0, 0]
        mock_tokens_cpu[:, 1] = [201, 202, 203, 204, 205]

        def device_get_side_effect(arg):
            if isinstance(arg, tuple) and len(arg) == 2:
                return mock_tokens_cpu, np.int32(3)
            return arg

        mock_device_get.side_effect = device_get_side_effect

        scheduler_output = MagicMock()
        scheduler_output.num_scheduled_tokens = {"req1": 1, "req2": 1}

        attn_metadata = MagicMock()
        attn_metadata.seq_lens_cpu = np.array([10, 20, 0, 0, 0, 0, 0, 0])
        runner._prepare_inputs.return_value = (
            np.zeros(8, dtype=np.int32), None, attn_metadata, None,
            np.array([0, 1, -1, -1, -1, -1, -1, -1],
                     dtype=np.int32), None, None, None, None, None, None, None)

        from tpu_inference.runner.tpu_runner import TPUModelRunner
        result = TPUModelRunner._execute_continue_decode(
            runner, scheduler_output)

        assert result is None
        assert runner._pre_async_results is not None
        assert runner._pre_async_results.is_continue_decode is True
        assert runner._continue_decode_output is not None

        assert mock_continue_decode.call_args.kwargs[
            "continue_decode_eos_check_interval"] == runner.continue_decode_eos_check_interval
        # Verify output resolution via get_output()
        async_out = runner._continue_decode_output
        model_runner_output = async_out.get_output()
        assert model_runner_output.sampled_token_ids[0] == [101, 102, 999]
        assert model_runner_output.sampled_token_ids[1] == [201, 202, 203]

    def test_mesh_devices_sorting(self):

        class MockDevice:

            def __init__(self, coords, core_on_chip):
                self.coords = coords
                self.core_on_chip = core_on_chip
                self.device_kind = "unknown"
                self.platform = "tpu"

            def __repr__(self):
                return (f"MockDevice(coords={self.coords}, "
                        f"core_on_chip={self.core_on_chip})")

        device_0 = MockDevice((1, 0, 0), 0)
        device_1 = MockDevice((0, 0, 1), 0)
        device_2 = MockDevice((0, 0, 0), 1)
        device_3 = MockDevice((0, 0, 0), 0)
        device_4 = MockDevice((1, 0, 0), 1)
        device_5 = MockDevice((0, 0, 1), 1)
        device_6 = MockDevice((1, 1, 0), 0)
        device_7 = MockDevice((1, 1, 0), 1)

        unordered_devices = [
            device_0, device_1, device_2, device_3, device_4, device_5,
            device_6, device_7
        ]
        expected_sorted_devices = [
            device_3, device_2, device_0, device_4, device_6, device_7,
            device_1, device_5
        ]

        model_config = ModelConfig(tokenizer_mode="auto",
                                   trust_remote_code=False,
                                   seed=0,
                                   dtype='bfloat16')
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
        speculative_config = SpeculativeConfig(
            model='ngram',
            num_speculative_tokens=5,
            prompt_lookup_max=4,
        )
        vllm_config = VllmConfig(
            model_config=model_config,
            cache_config=cache_config,
            scheduler_config=scheduler_config,
            parallel_config=parallel_config,
            speculative_config=speculative_config,
            observability_config={},
            additional_config={},
        )

        mock_sharding_config = MagicMock()
        mock_sharding_config.model_dp_size = 8
        mock_sharding_config.total_dp_size = 8
        mock_sharding_config.attn_dp_size = 1
        mock_sharding_config.attn_dp_expert_size = 1
        mock_sharding_config.expert_size = 1
        mock_sharding_config.tp_size = 1
        mock_sharding_config.decode_cp_size = 1
        mock_sharding_config.prefill_cp_size = 1
        vllm_config.sharding_config = mock_sharding_config
        mesh_shape = (8, 1, 1, 1, 1, 1, 1)

        # Case A: envs.NEW_MODEL_DESIGN = True and envs.TPU_MESH_SORT_BY_COORDS = True
        with patch('tpu_inference.runner.tpu_runner.envs.NEW_MODEL_DESIGN', True), \
             patch('tpu_inference.runner.tpu_runner.envs.TPU_MESH_SORT_BY_COORDS', True):
            runner_a = TPUModelRunner(vllm_config, devices=unordered_devices)
            assert runner_a.mesh.devices.shape == mesh_shape
            flat_results_a = runner_a.mesh.devices.flatten().tolist()
            assert flat_results_a == expected_sorted_devices

        # Case B: envs.NEW_MODEL_DESIGN = True and envs.TPU_MESH_SORT_BY_COORDS = False
        # Assume create_device_mesh returns a dummy array
        dummy_mesh_array = np.array(unordered_devices).reshape(mesh_shape)

        with patch('tpu_inference.runner.tpu_runner.envs.NEW_MODEL_DESIGN', True), \
             patch('tpu_inference.runner.tpu_runner.envs.TPU_MESH_SORT_BY_COORDS', False), \
             patch('tpu_inference.runner.tpu_runner.mesh_utils.create_device_mesh', return_value=dummy_mesh_array):
            runner_b = TPUModelRunner(vllm_config, devices=unordered_devices)
            assert runner_b.mesh.devices.shape == mesh_shape
            flat_results_b = runner_b.mesh.devices.flatten().tolist()
            assert flat_results_b == unordered_devices

    @patch('tpu_inference.runner.tpu_runner.TPUSupportedSamplingMetadata')
    def test_prepare_inputs_populates_mamba_read_offsets(
            self, mock_sampling_metadata):
        """_prepare_inputs populates mamba.read_offsets when has_mamba_layers and speculative_config are enabled."""
        self._create_mock_hybrid_kv_cache_config()
        self.runner.kv_cache_config.has_mamba_layers = True
        self.runner.speculative_config = SimpleNamespace(
            num_speculative_tokens=3)

        req_state = MagicMock()
        req_state.mamba_read_offset = 2
        self.runner.requests = {'req1': req_state}

        scheduler_output = MagicMock()
        scheduler_output.total_num_scheduled_tokens = 4
        scheduler_output.num_scheduled_tokens = {'req1': 4}
        scheduler_output.scheduled_spec_decode_tokens = {'req1': [10, 11, 12]}
        scheduler_output.grammar_bitmask = None

        self.runner.input_batch = MagicMock()
        self.runner.input_batch.max_decode_tokens = 4
        self.runner.input_batch.num_reqs = 1
        self.runner.input_batch.req_ids = ['req1']
        self.runner.input_batch.req_id_to_index = {'req1': 0}
        self.runner.input_batch.num_computed_tokens_cpu = np.array([10])
        self.runner.input_batch.token_ids_cpu = np.random.randint(
            0, 1000, (8, 64), dtype=np.int32)
        self.runner.input_batch.mamba_state_indices_cpu = np.zeros(
            self.runner.max_num_reqs, dtype=np.int32)
        self.runner.input_batch._mamba_local_slots = 16

        mock_block_table = MagicMock()
        mock_block_table.max_num_blocks_per_req = 8
        mock_block_table.get_cpu_tensor.return_value = np.zeros((1, 8),
                                                                dtype=np.int32)
        self.runner.input_batch.block_table = [
            mock_block_table, mock_block_table
        ]
        mock_sampling_metadata.from_input_batch.return_value = MagicMock()

        with patch('jax.device_put', side_effect=lambda x, *a, **kw: x):
            output = self.runner._prepare_inputs(scheduler_output)
        attention_metadata = output[2]

        for layer_md in attention_metadata.values():
            assert layer_md.mamba is not None
            assert layer_md.mamba.read_offsets is not None
            assert int(np.asarray(layer_md.mamba.read_offsets)[0]) == 2

    @patch("tpu_inference.runner.tpu_runner.extract_last_sampled_tokens")
    @patch(
        "tpu_inference.runner.tpu_runner.runner_utils.host_extract_sampled_tokens"
    )
    def test_sample_from_logits_sync_updates_tokens_and_mamba_offset_before_propose(
        self,
        mock_host_extract,
        mock_extract_last,
    ):
        """In sync mode, _sample_from_logits updates token_ids_cpu, num_tokens_no_spec, and mamba_read_offset BEFORE calling propose_draft_token_ids."""
        self.runner.scheduler_config.async_scheduling = False
        self.runner.speculative_config = SimpleNamespace(
            num_speculative_tokens=3)
        self.runner.kv_cache_config = SimpleNamespace(has_mamba_layers=True)
        self.runner.aux_output_worker = None
        self.runner.rng_params_for_sampling = self.mock_rng_key

        req_state = SimpleNamespace(
            req_id="req1",
            num_computed_tokens=4,
            num_tokens=4,
            output_token_ids=[],
            mamba_read_offset=0,
        )
        self.runner.requests = {"req1": req_state}
        self.runner.input_batch = MagicMock()
        self.runner.input_batch.max_decode_tokens = 4
        self.runner.input_batch.num_reqs = 1
        self.runner.input_batch.req_ids = ["req1"]
        self.runner.input_batch.req_id_to_index = {"req1": 0}
        self.runner.input_batch.vocab_size = 1000
        self.runner.input_batch.token_ids_cpu = np.zeros((16, 64),
                                                         dtype=np.int32)
        self.runner.input_batch.token_ids_cpu[0, :4] = [10, 20, 30, 40]
        self.runner.input_batch.num_tokens_no_spec = np.zeros(16,
                                                              dtype=np.int32)
        self.runner.input_batch.num_tokens_no_spec[0] = 4
        self.runner.input_batch.num_tokens = np.zeros(16, dtype=np.int32)
        self.runner.input_batch.num_tokens[0] = 4
        self.runner.input_batch.num_prompt_logprobs = {}

        # Simulate a verify step with 3 draft tokens (q_len=4), where 2 drafts + 1 bonus = 3 tokens are accepted (1 rejected -> mamba_read_offset = 4 - 1 - 1 = 2)
        mock_host_extract.return_value = [[50, 60, 70]]
        mock_extract_last.return_value = (
            jnp.array([70], dtype=jnp.int32),
            jnp.array([1], dtype=jnp.int32),
        )

        observed_in_propose = {}

        def fake_propose(*args, **kwargs):
            n = int(self.runner.input_batch.num_tokens_no_spec[0])
            observed_in_propose["num_tokens_no_spec"] = n
            observed_in_propose["tokens"] = (
                self.runner.input_batch.token_ids_cpu[0, :n].tolist())
            observed_in_propose["mamba_read_offset"] = (
                req_state.mamba_read_offset)

        self.runner.speculative_decoding_manager.propose_draft_token_ids = (
            MagicMock(side_effect=fake_propose))
        self.runner._select_from_array_fn = MagicMock(
            return_value=jnp.zeros((1, 16), dtype=jnp.bfloat16))
        self.runner._extract_draft_token_ids = MagicMock(
            return_value=jnp.zeros((3, ), dtype=jnp.int32))
        self.runner.rejection_sampler = MagicMock(
            return_value=jnp.array([[50, 60, 70, -1]], dtype=jnp.int32))

        tpu_sampling_metadata = SimpleNamespace(do_sampling=False,
                                                logprobs=False)
        spec_decode_metadata = SimpleNamespace(
            bonus_logits_indices=jnp.array([0], dtype=jnp.int32),
            target_logits_indices=jnp.array([0, 1, 2], dtype=jnp.int32),
            final_logits_indices=jnp.array([0, 1, 2, 3], dtype=jnp.int32),
            draft_lengths=jnp.array([3], dtype=jnp.int32),
        )
        scheduler_output = SimpleNamespace(
            num_scheduled_tokens={"req1": 4},
            scheduled_spec_decode_tokens={"req1": [50, 60, 99]},
            total_num_scheduled_tokens=4,
        )

        with patch(
                "tpu_inference.runner.tpu_runner.sample",
                return_value=(
                    jnp.array([70], dtype=jnp.int32),
                    jnp.zeros((1, 16), dtype=jnp.float32),
                ),
        ) as mock_sample:
            self.runner._sample_from_logits(
                scheduler_output=scheduler_output,
                attn_metadata=MagicMock(),
                tpu_sampling_metadata=tpu_sampling_metadata,
                input_ids=jnp.zeros((4, ), dtype=jnp.int32),
                hidden_states=jnp.zeros((4, 8), dtype=jnp.float32),
                logits=jnp.zeros((4, 16), dtype=jnp.bfloat16),
                aux_hidden_states=None,
                spec_decode_metadata=spec_decode_metadata,
                kv_connector_output=None,
                padded_num_reqs=1,
            )

        assert mock_sample.call_args[0][2].dtype == jnp.float32

        assert observed_in_propose["num_tokens_no_spec"] == 7
        assert observed_in_propose["tokens"] == [10, 20, 30, 40, 50, 60, 70]
        assert observed_in_propose["mamba_read_offset"] == 2

    @pytest.mark.parametrize(
        ("logprobs_mode", "do_sampling", "expect_processed"),
        [
            ("processed_logprobs", True, True),
            ("processed_logits", True, True),
            ("processed_logprobs", False, False),
            ("raw_logprobs", True, False),
        ],
    )
    @patch("tpu_inference.runner.tpu_runner._jax_logprobs_materialize")
    @patch("tpu_inference.runner.tpu_runner._jax_logprobs_copy_to_host_async",
           side_effect=lambda x: x)
    @patch("tpu_inference.runner.tpu_runner.compute_and_gather_logprobs")
    @patch("tpu_inference.runner.tpu_runner.extend_logits_simple")
    @patch("tpu_inference.runner.tpu_runner.process_and_extend_logits")
    @patch("tpu_inference.runner.tpu_runner.extract_last_sampled_tokens")
    @patch(
        "tpu_inference.runner.tpu_runner.runner_utils.host_extract_sampled_tokens"
    )
    def test_sample_from_logits_spec_decode_logprobs_target_logits_dtype(
        self,
        mock_host_extract,
        mock_extract_last,
        mock_process_and_extend,
        mock_extend_simple,
        mock_compute_logprobs,
        mock_logprobs_d2h,
        mock_logprobs_materialize,
        logprobs_mode,
        do_sampling,
        expect_processed,
    ):
        """Processed logprob modes with sampling dispatch to `process_and_extend_logits` with model-dtype `target_logits` and float32 `processed_bonus_logits`, while raw/greedy modes dispatch to `extend_logits_simple`."""
        self.runner.scheduler_config.async_scheduling = False
        self.runner.speculative_config = SimpleNamespace(
            num_speculative_tokens=3)
        self.runner.kv_cache_config = SimpleNamespace(has_mamba_layers=False)
        self.runner.aux_output_worker = None
        self.runner.model_config.logprobs_mode = logprobs_mode
        self.runner.model_config.max_logprobs = 5
        self.runner.rng_params_for_sampling = jax.random.key(0)
        self.runner.mesh = jax.sharding.Mesh(
            np.array([jax.devices("cpu")[0]]),
            axis_names=("data", ),
        )

        class _TrackingForbidCompile:

            def __init__(self):
                self.depth = 0

            def __enter__(self):
                self.depth += 1

            def __exit__(self, *exc):
                self.depth -= 1

        tracker = _TrackingForbidCompile()
        self.runner.maybe_forbid_compile = tracker

        req_state = SimpleNamespace(
            req_id="req1",
            num_computed_tokens=4,
            num_tokens=4,
            output_token_ids=[],
            mamba_read_offset=0,
        )
        self.runner.requests = {"req1": req_state}
        self.runner.input_batch = MagicMock()
        self.runner.input_batch.max_decode_tokens = 4
        self.runner.input_batch.num_reqs = 1
        self.runner.input_batch.req_ids = ["req1"]
        self.runner.input_batch.req_id_to_index = {"req1": 0}
        self.runner.input_batch.vocab_size = 16
        self.runner.input_batch.token_ids_cpu = np.zeros((16, 64),
                                                         dtype=np.int32)
        self.runner.input_batch.num_tokens_no_spec = np.zeros(16,
                                                              dtype=np.int32)
        self.runner.input_batch.num_tokens = np.zeros(16, dtype=np.int32)
        self.runner.input_batch.num_prompt_logprobs = {}

        mock_host_extract.return_value = [[50]]
        mock_extract_last.return_value = (
            jnp.array([50], dtype=jnp.int32),
            jnp.array([0], dtype=jnp.int32),
        )
        self.runner.speculative_decoding_manager.propose_draft_token_ids = (
            MagicMock())
        self.runner._select_from_array_fn = MagicMock(
            side_effect=lambda arr, idx, *_: jnp.zeros(
                (idx.shape[0], 16), dtype=jnp.bfloat16))
        self.runner._extract_draft_token_ids = MagicMock(
            return_value=jnp.zeros((3, ), dtype=jnp.int32))
        self.runner.rejection_sampler = MagicMock(
            return_value=jnp.array([[50, -1, -1, -1]], dtype=jnp.int32))
        mock_process_and_extend.side_effect = (lambda *args, **kwargs: (
            assert_in_forbid(),
            jnp.zeros((4, 16), dtype=jnp.float32),
        )[1])
        mock_extend_simple.side_effect = (lambda *args, **kwargs: (
            assert_in_forbid(),
            jnp.zeros((4, 16), dtype=jnp.float32),
        )[1])
        mock_compute_logprobs.return_value = MagicMock()
        mock_logprobs_materialize.return_value = MagicMock()

        def assert_in_forbid():
            assert tracker.depth > 0

        tpu_sampling_metadata = SimpleNamespace(do_sampling=do_sampling,
                                                logprobs=True)
        spec_decode_metadata = SimpleNamespace(
            bonus_logits_indices=jnp.array([0], dtype=jnp.int32),
            target_logits_indices=jnp.array([0, 1, 2], dtype=jnp.int32),
            final_logits_indices=jnp.array([0, 1, 2, 3], dtype=jnp.int32),
            draft_lengths=jnp.array([3], dtype=jnp.int32),
        )
        scheduler_output = SimpleNamespace(
            num_scheduled_tokens={"req1": 4},
            scheduled_spec_decode_tokens={"req1": [50, 60, 70]},
            total_num_scheduled_tokens=4,
        )

        with patch(
                "tpu_inference.runner.tpu_runner.sample",
                return_value=(
                    jnp.array([70], dtype=jnp.int32),
                    jnp.zeros((1, 16), dtype=jnp.float32),
                ),
        ):
            self.runner._sample_from_logits(
                scheduler_output=scheduler_output,
                attn_metadata=MagicMock(),
                tpu_sampling_metadata=tpu_sampling_metadata,
                input_ids=jnp.zeros((4, ), dtype=jnp.int32),
                hidden_states=jnp.zeros((4, 8), dtype=jnp.float32),
                logits=jnp.zeros((4, 16), dtype=jnp.bfloat16),
                aux_hidden_states=None,
                spec_decode_metadata=spec_decode_metadata,
                kv_connector_output=None,
                padded_num_reqs=1,
            )

        if expect_processed:
            mock_process_and_extend.assert_called_once()
            mock_extend_simple.assert_not_called()
            passed_target_logits = mock_process_and_extend.call_args[0][1]
            passed_bonus_logits = mock_process_and_extend.call_args[0][2]
            assert passed_target_logits.dtype == jnp.bfloat16
            assert passed_bonus_logits.dtype == jnp.float32
        else:
            mock_extend_simple.assert_called_once()
            mock_process_and_extend.assert_not_called()
            passed_target_logits = mock_extend_simple.call_args[0][0]
            passed_bonus_logits = mock_extend_simple.call_args[0][1]
            assert passed_target_logits.dtype == jnp.bfloat16
            assert passed_bonus_logits.dtype == jnp.bfloat16

    def test_jax_logprobs_materialize_spec_decode_zero_draft_tokens(self):
        from vllm.v1.outputs import LogprobsTensors

        from tpu_inference.runner.tpu_runner import _jax_logprobs_materialize

        # Simulate a prefill or 0-draft step with spec_decode enabled:
        # 4 padded draft slots (all -1 placeholders) + 2 bonus slots (tokens 42, 99).
        logprob_token_ids = jnp.array(
            [[-1, 5], [-1, 5], [-1, 5], [-1, 5], [42, 7], [99, 8]],
            dtype=jnp.int32,
        )
        logprobs = jnp.zeros((6, 2), dtype=jnp.float32)
        selected_token_ranks = jnp.ones((6, ), dtype=jnp.int32)
        tensors = LogprobsTensors(
            logprob_token_ids=logprob_token_ids,
            logprobs=logprobs,
            selected_token_ranks=selected_token_ranks,
        )
        spec_decode_metadata = SimpleNamespace(
            final_logits_indices=jnp.zeros((4, ), dtype=jnp.int32),
            draft_lengths_cpu=np.array([0, 0], dtype=np.int32),
            req_indices_dp={0: [0, 1]},
        )
        self.runner.input_batch.vocab_size = 1000
        self.runner.dp_size = 1

        res = _jax_logprobs_materialize(
            tensors,
            logits_indices_selector=[0, 1],
            runner=self.runner,
            spec_decode_metadata=spec_decode_metadata,
            num_reqs=2,
        )
        assert res.logprob_token_ids[:, 0].tolist() == [42, 99]
        assert res.cu_num_generated_tokens == [0, 1, 2]

    def test_init_speculative_decoding_ngram_resizes_buffers_for_dp(self):
        """With dp_size > 1, _init_speculative_decoding resizes NgramProposer buffers from max_num_seqs to max_num_reqs."""
        max_num_seqs = 16
        dp_size = 2
        max_num_reqs = max_num_seqs * dp_size
        k = 3

        spec_cfg = SimpleNamespace(
            method="ngram",
            prompt_lookup_min=2,
            prompt_lookup_max=4,
            num_speculative_tokens=k,
        )
        self.runner.vllm_config.speculative_config = spec_cfg
        self.runner.speculative_config = spec_cfg
        self.runner.vllm_config.scheduler_config.max_num_seqs = max_num_seqs
        self.runner.dp_size = dp_size
        self.runner.max_num_reqs = max_num_reqs

        self.runner._init_speculative_decoding()

        assert self.runner.drafter.valid_ngram_draft.shape == (max_num_reqs, k)
        assert self.runner.drafter.valid_ngram_num_drafts.shape == (
            max_num_reqs, )

        # Verify propose() succeeds across all max_num_reqs DP slots without IndexError.
        sampled_token_ids = [[1] for _ in range(max_num_reqs)]
        num_tokens_no_spec = np.full(max_num_reqs, 6, dtype=np.int32)
        token_ids_cpu = np.tile(
            np.array([10, 20, 30, 40, 10, 20], dtype=np.int32),
            (max_num_reqs, 1),
        )
        drafts = self.runner.drafter.propose(
            k,
            sampled_token_ids,
            num_tokens_no_spec,
            token_ids_cpu,
        )
        assert len(drafts) == max_num_reqs
        assert drafts[-1] == [30, 40, 10]

    @patch('tpu_inference.runner.tpu_runner.TPUSupportedSamplingMetadata')
    def test_prepare_inputs_align_spec_decode_scratch_metadata(
            self, mock_sampling_metadata):
        """Align mode + spec decode passes the scratch group bases as
        mamba.state_indices and marks requests that resume from the block
        table (previous step was not a verify window) with
        MAMBA_READ_OFFSET_FROM_BLOCK_TABLE (-1)."""
        self._create_mock_hybrid_kv_cache_config()
        self.runner.kv_cache_config.has_mamba_layers = True
        self.runner.speculative_config = SimpleNamespace(
            num_speculative_tokens=3)
        self.runner.vllm_config.speculative_config = (
            self.runner.speculative_config)
        set_mamba_prefix_caching(self.runner.cache_config, True)

        window_req = MagicMock()
        window_req.mamba_read_offset = 2
        prefill_req = MagicMock()
        prefill_req.mamba_read_offset = MAMBA_READ_OFFSET_FROM_BLOCK_TABLE
        self.runner.requests = {'req1': window_req, 'req2': prefill_req}

        scheduler_output = MagicMock()
        scheduler_output.total_num_scheduled_tokens = 8
        scheduler_output.num_scheduled_tokens = {'req1': 4, 'req2': 4}
        scheduler_output.scheduled_spec_decode_tokens = {
            'req1': [10, 11, 12],
            'req2': [13, 14, 15]
        }
        scheduler_output.grammar_bitmask = None

        self.runner.input_batch = MagicMock()
        self.runner.input_batch.max_decode_tokens = 4
        self.runner.input_batch.num_reqs = 2
        self.runner.input_batch.req_ids = ['req1', 'req2']
        self.runner.input_batch.req_id_to_index = {'req1': 0, 'req2': 1}
        self.runner.input_batch.num_computed_tokens_cpu = np.array([10, 20])
        self.runner.input_batch.token_ids_cpu = np.random.randint(
            0, 1000, (8, 64), dtype=np.int32)
        self.runner.input_batch.mamba_state_indices_cpu = np.zeros(
            self.runner.max_num_reqs, dtype=np.int32)
        # Use a global slot id in the second shard (64 + 13 = 77) for req2 so
        # the global-to-local `% _mamba_local_slots` conversion is exercised.
        self.runner.input_batch.mamba_state_indices_cpu[:2] = [9, 77]
        self.runner.input_batch._mamba_local_slots = 64

        mock_block_table = MagicMock()
        mock_block_table.max_num_blocks_per_req = 8
        mock_block_table.get_cpu_tensor.return_value = np.zeros((2, 8),
                                                                dtype=np.int32)
        self.runner.input_batch.block_table = [
            mock_block_table, mock_block_table
        ]
        mock_sampling_metadata.from_input_batch.return_value = MagicMock()

        with patch('jax.device_put', side_effect=lambda x, *a, **kw: x):
            output = self.runner._prepare_inputs(scheduler_output)
        attention_metadata = output[2]

        for layer_md in attention_metadata.values():
            assert layer_md.mamba is not None
            assert layer_md.mamba.state_indices is not None
            np.testing.assert_array_equal(
                np.asarray(layer_md.mamba.state_indices)[:2], [9, 13])
            np.testing.assert_array_equal(
                np.asarray(layer_md.mamba.read_offsets)[:2],
                [2, MAMBA_READ_OFFSET_FROM_BLOCK_TABLE])

    def test_update_mamba_read_state_sync_and_async(self):
        """Verify windows resume from the checkpoint of their last accepted
        token; under async scheduling (no host-side acceptance counts) the
        offset assumes all drafts were accepted. Prefill chunks reset it to
        MAMBA_READ_OFFSET_FROM_BLOCK_TABLE."""
        self.runner.speculative_config = SimpleNamespace(
            num_speculative_tokens=3)
        self.runner.kv_cache_config = SimpleNamespace(has_mamba_layers=True)
        self.runner.input_batch = MagicMock()
        self.runner.input_batch.max_decode_tokens = 4
        window = SimpleNamespace(
            mamba_read_offset=MAMBA_READ_OFFSET_FROM_BLOCK_TABLE)
        prefill = SimpleNamespace(mamba_read_offset=3)
        self.runner.requests = {'win': window, 'pre': prefill}
        scheduler_output = SimpleNamespace(
            num_scheduled_tokens={
                'win': 4,
                'pre': 100
            },
            scheduled_spec_decode_tokens={'win': [1, 2, 3]})

        # Sync: 1 draft + bonus sampled -> 2 drafts rejected.
        self.runner._update_mamba_read_state(['win', 'pre'], scheduler_output,
                                             [], [[7, 8], [9]])
        assert window.mamba_read_offset == 1
        assert prefill.mamba_read_offset == MAMBA_READ_OFFSET_FROM_BLOCK_TABLE

        # Async: acceptance unknown on the host, corrected on TPU later.
        self.runner._update_mamba_read_state(['win', 'pre'], scheduler_output,
                                             [], None)
        assert window.mamba_read_offset == 3

    @patch(
        "tpu_inference.runner.tpu_runner.runner_utils.host_extract_sampled_tokens"
    )
    def test_modify_prev_results_corrects_mamba_offset_for_unscheduled_request(
            self, mock_host_extract):
        """When an async verify-window request is paused (unscheduled in the
        next step), _modify_prev_results subtracts rejected drafts from its
        preserved mamba_read_offset, while leaving preempted requests
        (MAMBA_READ_OFFSET_FROM_BLOCK_TABLE) untouched."""
        self.runner.speculative_config = SimpleNamespace(
            num_speculative_tokens=3)
        paused = SimpleNamespace(mamba_read_offset=3,
                                 output_token_ids=[0, 0, 0, 0])
        preempted = SimpleNamespace(
            mamba_read_offset=MAMBA_READ_OFFSET_FROM_BLOCK_TABLE,
            output_token_ids=[0, 0, 0, 0])
        self.runner.requests = {'paused': paused, 'preempted': preempted}
        self.runner.input_batch = MagicMock()
        self.runner.input_batch.req_id_to_index = {}

        pre_scheduler_output = SimpleNamespace(scheduled_spec_decode_tokens={
            'paused': [10, 11, 12],
            'preempted': [20, 21, 22],
        })
        self.runner._pre_async_results = SimpleNamespace(
            req_ids=['paused', 'preempted'],
            next_tokens=MagicMock(),
            request_seq_lens=[(0, paused, 4), (1, preempted, 4)],
            discard_sampled_tokens_req_indices=[],
            logits_indices_selector=None,
            spec_decode_metadata=MagicMock(),
            scheduler_output=pre_scheduler_output,
            is_continue_decode=False,
        )
        # 'paused' had 1 draft + 1 bonus accepted (2 rejected out of 3 drafts):
        # mamba_read_offset should be corrected from 3 to 3 - (3 + 1 - 2) = 1.
        mock_host_extract.return_value = [[10, 99], [20]]

        self.runner._modify_prev_results()

        assert paused.mamba_read_offset == 1
        assert (
            preempted.mamba_read_offset == MAMBA_READ_OFFSET_FROM_BLOCK_TABLE)

    def test_subtract_mamba_read_offsets_fn(self):
        from tpu_inference.runner.tpu_runner import \
            _subtract_mamba_read_offsets_fn
        offsets = jnp.array([5, MAMBA_READ_OFFSET_FROM_BLOCK_TABLE, 2, 3],
                            dtype=jnp.int32)
        num_rejected = jnp.array([1, 4, 3, 0], dtype=jnp.int32)
        # Non-identity mapping: request 0 gathers rejection slot 2 (3), request
        # 1 resumes from the block table (-1 offset), request 2 did not run spec
        # decode last step (-1 index), and request 3 gathers rejection slot 0 (1).
        indices = jnp.array([2, 1, -1, 0], dtype=jnp.int32)
        out = _subtract_mamba_read_offsets_fn(offsets, num_rejected, indices)
        np.testing.assert_array_equal(
            np.asarray(out), [2, MAMBA_READ_OFFSET_FROM_BLOCK_TABLE, 2, 2])

    def test_wire_mamba_state_requires_batched_decode_with_spec(self):
        """GDN prefix caching (align mode) + spec decode reserves per-rank
        verify-window scratch slots when valid, fails loudly when
        USE_BATCHED_RPA_KERNEL is unset, ignores pure-attention models, and
        reserves 0 scratch slots when mamba prefix caching is off."""
        self.runner.dp_size = 2
        self.runner.max_num_reqs = 16
        self.runner.speculative_config = SimpleNamespace(
            method="ngram", num_speculative_tokens=3)
        self.runner.vllm_config.speculative_config = (
            self.runner.speculative_config)
        self.runner.input_batch = MagicMock()
        self.runner.input_batch.max_decode_tokens = 1
        self.runner.kv_cache_manager.actual_mamba_num_blocks = 128
        kv_cache_config = MagicMock(has_mamba_layers=True)

        set_mamba_prefix_caching(self.runner.cache_config, True)
        with pytest.raises(ValueError, match="USE_BATCHED_RPA_KERNEL"):
            self.runner._wire_input_batch_mamba_state(kv_cache_config)

        # Pure-attention models (has_mamba_layers=False) must not trigger the
        # GDN scratch guard even when prefix caching and spec decode are on.
        self.runner.kv_cache_manager.actual_mamba_num_blocks = None
        self.runner._wire_input_batch_mamba_state(
            MagicMock(has_mamba_layers=False))
        self.runner.input_batch.init_mamba_pools.assert_not_called()
        self.runner.kv_cache_manager.actual_mamba_num_blocks = 128

        # Happy path: align mode + spec decode (3 drafts) + max_decode_tokens=4
        # reserves ceil(16 / 2) * (3 + 1) = 32 scratch slots per DP rank.
        self.runner.input_batch.max_decode_tokens = 4
        self.runner._wire_input_batch_mamba_state(kv_cache_config)
        self.runner.input_batch.init_mamba_pools.assert_called_once_with(
            128, scratch_slots_per_rank=32)

        self.runner.input_batch.init_mamba_pools.reset_mock()
        self.runner.input_batch.max_decode_tokens = 1
        set_mamba_prefix_caching(self.runner.cache_config, False)
        self.runner._wire_input_batch_mamba_state(kv_cache_config)
        self.runner.input_batch.init_mamba_pools.assert_called_once_with(
            128, scratch_slots_per_rank=0)

    @patch('tpu_inference.runner.tpu_runner.TPUSupportedSamplingMetadata')
    def test_pad_spec_decode_preserves_negative_drafts_for_token_zero(
            self, mock_sampling_metadata):
        """`Scheduler` `pad_spec_decode` (`[-1] * K` on `(k * block_size + 1)`
        prefix-cache hits) preserves `-1` through `_prepare_inputs` and
        `_extract_draft_token_ids` so token ID `0` is neither falsely accepted
        as a phantom draft (greedy) nor zeroed out during recovery (random)."""
        from jax.sharding import NamedSharding, PartitionSpec

        from tpu_inference.layers.common.sharding import ShardingAxisName
        from tpu_inference.layers.jax.sample.rejection_sampler import \
            RejectionSampler
        from tpu_inference.layers.jax.sample.sampling_metadata import \
            TPUSupportedSamplingMetadata
        from tpu_inference.utils import device_array

        self._create_mock_hybrid_kv_cache_config()
        self.runner.speculative_config = SimpleNamespace(
            method="ngram", num_speculative_tokens=3)
        self.runner.vllm_config.speculative_config = (
            self.runner.speculative_config)

        # Simulate a 17-token prompt hitting 16 cached prefix tokens (`pad_spec_decode`):
        # position 16 holds real prompt token 9, positions 17..19 hold [-1, -1, -1].
        token_ids = np.zeros((8, 64), dtype=np.int32)
        token_ids[0, :17] = np.arange(1, 18, dtype=np.int32)
        token_ids[0, 17:20] = -1

        self.runner.input_batch = MagicMock()
        self.runner.input_batch.max_decode_tokens = 4
        self.runner.input_batch.num_reqs = 1
        self.runner.input_batch.req_ids = ['req1']
        self.runner.input_batch.req_id_to_index = {'req1': 0}
        self.runner.input_batch.num_computed_tokens_cpu = np.array(
            [16], dtype=np.int32)
        self.runner.input_batch.token_ids_cpu = token_ids
        mock_bt = MagicMock(max_num_blocks_per_req=8)
        mock_bt.get_cpu_tensor.return_value = np.zeros((1, 8), dtype=np.int32)
        self.runner.input_batch.block_table = [mock_bt, mock_bt]
        mock_sampling_metadata.from_input_batch.return_value = MagicMock()

        scheduler_output = MagicMock()
        scheduler_output.total_num_scheduled_tokens = 4
        scheduler_output.num_scheduled_tokens = {'req1': 4}
        scheduler_output.scheduled_spec_decode_tokens = {'req1': [-1, -1, -1]}
        scheduler_output.grammar_bitmask = None

        (input_ids, _, _, _, _, spec_meta,
         *_) = self.runner._prepare_inputs(scheduler_output)
        draft_token_ids = self.runner._extract_draft_token_ids(
            input_ids, spec_meta.final_logits_indices,
            spec_meta.target_logits_indices)
        np.testing.assert_array_equal(
            np.asarray(draft_token_ids)[:3], [-1, -1, -1])

        vocab_size = 16
        sampler = RejectionSampler(self.runner.mesh)
        sharding = NamedSharding(self.runner.mesh,
                                 PartitionSpec(ShardingAxisName.ATTN_DATA))
        # Target model predicts token ID `0` at position 0 and token `5` at position 1.
        n = int(draft_token_ids.shape[0])
        num_reqs_padded = int(spec_meta.draft_lengths.shape[0])
        target_logits = np.full((n, vocab_size), -50.0, dtype=np.float32)
        target_logits[0, 0] = 50.0
        target_logits[1, 5] = 50.0
        target_logits, bonus = device_array(
            self.runner.mesh,
            (target_logits, np.zeros((num_reqs_padded, ), dtype=np.int32)),
            sharding=sharding,
        )

        greedy_meta = TPUSupportedSamplingMetadata(do_sampling=False)
        out_greedy = sampler(
            draft_token_ids=draft_token_ids,
            num_draft_tokens=spec_meta.draft_lengths,
            draft_probs=None,
            target_logits=target_logits,
            bonus_token_ids=bonus,
            sampling_metadata=greedy_meta,
            key=None,
        )
        parsed_greedy = sampler.parse_output(
            np.asarray(out_greedy), vocab_size, spec_meta.draft_lengths_cpu, 1,
            spec_meta.final_logits_indices.shape[0], self.runner.dp_size,
            spec_meta.req_indices_dp)
        assert parsed_greedy == [[0]]

        # Under random sampling, token 0 is still sampled when target_logits puts
        # all probability mass on token 0 (not zeroed out by recovery mask).
        temp, top_k, top_p = device_array(
            self.runner.mesh,
            (
                np.ones((num_reqs_padded, ), dtype=np.float32),
                np.full((num_reqs_padded, ), -1, dtype=np.int32),
                np.ones((num_reqs_padded, ), dtype=np.float32),
            ),
            sharding=sharding,
        )
        rand_meta = TPUSupportedSamplingMetadata(
            do_sampling=True,
            temperature=temp,
            top_k=top_k,
            top_p=top_p,
        )
        out_rand = sampler(
            draft_token_ids=draft_token_ids,
            num_draft_tokens=spec_meta.draft_lengths,
            draft_probs=None,
            target_logits=target_logits,
            bonus_token_ids=bonus,
            sampling_metadata=rand_meta,
            key=jax.random.PRNGKey(0),
        )
        parsed_rand = sampler.parse_output(
            np.asarray(out_rand), vocab_size, spec_meta.draft_lengths_cpu, 1,
            spec_meta.final_logits_indices.shape[0], self.runner.dp_size,
            spec_meta.req_indices_dp)
        assert parsed_rand == [[0]]


class TestTPUJaxRunnerMultimodalModelLoadedForTextOnly:

    def setup_method(self):
        # Mock JAX dependencies
        self.mock_devices = [MagicMock(coords=i) for i in range(4)]
        self.mock_rng_key = MagicMock()
        device_array = np.array(jax.devices()[:1]).reshape(1, 1, 1, -1)
        self.mock_mesh = jax.make_mesh(device_array.shape,
                                       ('data', 'attn_dp', 'expert', 'model'))
        # Setup the runner with the model_config.is_multimodal_model set to True but get_model returning None for embed_multimodal_fn and embed_input_ids_fn.
        with patch('jax.devices', return_value=self.mock_devices), \
             patch('jax.make_mesh', return_value=self.mock_mesh), \
             patch('jax.random.key', return_value=self.mock_rng_key), \
             patch('tpu_inference.runner.tpu_runner.nnx.Rngs', return_value=self.mock_rng_key), \
             patch('tpu_inference.runner.tpu_runner.get_model', return_value=self._model_get_model()), \
             patch('tpu_inference.runner.tpu_runner.make_optimized_mesh', return_value=self.mock_mesh), \
             patch('jax.device_put', side_effect=lambda x, *args, **kwargs: x):

            model_config = ModelConfig(tokenizer_mode="auto",
                                       trust_remote_code=False,
                                       seed=0,
                                       dtype='bfloat16')
            # Set multimodal_config to not None, such that the is_multimodal_model property of model_config is True.
            model_config.multimodal_config = MagicMock()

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
                speculative_config=None,
                observability_config={},
                additional_config={},
            )

            self.runner = TPUModelRunner(vllm_config,
                                         devices=self.mock_devices)
            self.runner.load_model()

    def _model_get_model(self):
        mock_multimodal_fns = MultiModalInterface(
            precompile_vision_encoder_fn=None,
            embed_multimodal_fn=None,
            embed_input_ids_fn=None,
            get_mrope_input_positions_fn=None)
        return ModelInterface(
            model_fn=MagicMock(),
            compute_logits_fn=MagicMock(),
            pooler_fn=MagicMock(),
            combine_hidden_states_fn=MagicMock(),
            multimodal_fns=mock_multimodal_fns,
            state=MagicMock(),
            state_leaves=MagicMock(),
            lora_manager=None,
            model=None,
        )

    def test_is_multimodal_model(self):
        # Precondition: make sure the model_config claims the model supports MM.
        assert self.runner.model_config.is_multimodal_model

        # Precondition: load the model and returns embed_multimodal_fn as None.
        assert self.runner.embed_multimodal_fn is None

        assert not self.runner.is_multimodal_model

        self.runner.embed_input_ids_fn = MagicMock()
        dummy_input_ids = jnp.array([1, 2, 3])
        dummy_mm_embeds = [jnp.ones((10, 128))]
        dummy_is_mm_embed = jnp.array([False, True, True], dtype=jnp.bool_)
        _ = self.runner._get_input_ids_embeds(dummy_input_ids, dummy_mm_embeds,
                                              dummy_is_mm_embed)
        self.runner.embed_input_ids_fn.assert_not_called()


class TestTPUJaxRunnerDisableMM:

    def setup_method(self):
        # Mock JAX dependencies
        self.mock_devices = [MagicMock(coords=i) for i in range(4)]
        self.mock_rng_key = MagicMock()
        device_array = np.array(jax.devices()[:1]).reshape(1, 1, 1, -1)
        self.mock_mesh = jax.make_mesh(device_array.shape,
                                       ('data', 'attn_dp', 'expert', 'model'))

    def _model_get_model(self):
        mock_multimodal_fns = MultiModalInterface(
            precompile_vision_encoder_fn=None,
            embed_multimodal_fn=MagicMock(),
            embed_input_ids_fn=MagicMock(),
            get_mrope_input_positions_fn=None)
        return ModelInterface(
            model_fn=MagicMock(),
            compute_logits_fn=MagicMock(),
            pooler_fn=MagicMock(),
            combine_hidden_states_fn=MagicMock(),
            multimodal_fns=mock_multimodal_fns,
            state=MagicMock(),
            state_leaves=MagicMock(),
            lora_manager=None,
            model=None,
        )

    @pytest.mark.parametrize(
        "limit_per_prompt, still_mm_after_loading_model",
        [
            ({
                "image": BaseDummyOptions(count=0),
                "video": BaseDummyOptions(count=0)
            }, False),
            ({
                "video": BaseDummyOptions(count=0)
            }, False),
            ({
                "image": BaseDummyOptions(count=0),
                "video": BaseDummyOptions(count=1)
            }, True),
            (
                {
                    # Empty limit means no limit, which should not disable MM.
                },
                True)
        ])
    def test_multimodal_model_loading_with_limits(
            self, limit_per_prompt, still_mm_after_loading_model):
        """Test that "--limit-mm-per-prompt" config can disable multi-modality for a multi-modal model.

        If an user *explicitly* sets the limit for all modalities to 0, then we can safely disable multi-modality even if the model itself claims to be multimodal.
        """
        with patch('jax.devices', return_value=self.mock_devices), \
             patch('jax.make_mesh', return_value=self.mock_mesh), \
             patch('jax.random.key', return_value=self.mock_rng_key), \
             patch('tpu_inference.runner.tpu_runner.nnx.Rngs', return_value=self.mock_rng_key), \
             patch('tpu_inference.runner.tpu_runner.get_model', return_value=self._model_get_model()), \
             patch('tpu_inference.runner.tpu_runner.make_optimized_mesh', return_value=self.mock_mesh), \
             patch('jax.device_put', side_effect=lambda x, *args, **kwargs: x):

            model_config = ModelConfig(tokenizer_mode="auto",
                                       trust_remote_code=False,
                                       seed=0,
                                       dtype='bfloat16')
            model_config.multimodal_config = MagicMock()
            model_config.multimodal_config.limit_per_prompt = limit_per_prompt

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
                speculative_config=None,
                observability_config={},
                additional_config={},
            )

            runner = TPUModelRunner(vllm_config, devices=self.mock_devices)
            # Precondition: make sure the model_config claims the model supports MM.
            assert runner.model_config.is_multimodal_model
            runner.load_model()

            assert runner.is_multimodal_model == still_mm_after_loading_model

    @patch('tpu_inference.runner.tpu_runner.set_forward_context')
    def test_execute_model_continue_decode_structured_output_guard(
            self, mock_set_forward_context):
        """_execute_model() should bypass continue decode if structured output is requested."""
        runner = MagicMock()
        runner.enable_continue_decode = True
        runner.input_batch.num_reqs = 2
        runner.input_batch.request_distribution = [2, 0, 2]  # decode only
        runner._prepare_inputs.return_value = (MagicMock(), MagicMock(),
                                               MagicMock(), MagicMock(),
                                               MagicMock(), None, None, 2, {},
                                               2, None, MagicMock())
        runner._get_input_ids_embeds.return_value = (MagicMock(), None)
        runner.is_multimodal_model = False
        runner.compute_logits_fn = MagicMock()
        runner.state_leaves = MagicMock()
        runner.mesh = MagicMock()
        runner.lora_utils.extract_lora_metadata.return_value = None
        runner.input_batch.num_prompt_logprobs = 0
        runner.model_fn.return_value = (MagicMock(), MagicMock(), None, None)
        runner._select_from_array_fn = MagicMock()
        runner.is_pooling_model = False
        runner.is_last_rank = True
        runner.speculative_config = None
        runner.execute_model_state = None
        runner.input_batch.num_computed_tokens_cpu = np.array([10, 20],
                                                              dtype=np.int32)
        runner.input_batch.num_prompt_tokens = np.array([10, 20],
                                                        dtype=np.int32)

        # 1. Batch has structured output requests -> continue decode MUST be bypassed
        scheduler_output_structured = MagicMock()
        scheduler_output_structured.has_structured_output_requests = True
        scheduler_output_structured.finished_req_ids = []
        scheduler_output_structured.kv_cache_block_copies = None
        TPUModelRunner._execute_model(runner, scheduler_output_structured)
        runner._execute_continue_decode.assert_not_called()

        # 2. Batch does NOT have structured output requests -> continue decode called
        scheduler_output_normal = MagicMock()
        scheduler_output_normal.has_structured_output_requests = False
        scheduler_output_normal.finished_req_ids = []
        scheduler_output_normal.kv_cache_block_copies = None
        TPUModelRunner._execute_model(runner, scheduler_output_normal)
        runner._execute_continue_decode.assert_called_once_with(
            scheduler_output_normal)

    def test_can_use_continue_decode(self):
        """_can_use_continue_decode checks enable flag, distribution, structured outputs, and prompt chunking."""
        runner = MagicMock()
        runner.enable_continue_decode = True
        runner.input_batch.num_reqs = 2
        runner.input_batch.request_distribution = [2, 0, 2]  # decode only
        runner.input_batch.num_computed_tokens_cpu = np.array([10, 20],
                                                              dtype=np.int32)
        runner.input_batch.num_prompt_tokens = np.array([10, 20],
                                                        dtype=np.int32)

        sched_out = MagicMock()
        sched_out.has_structured_output_requests = False

        # 1. Nominal case: decode-only, tokens computed >= prompt tokens -> True
        assert TPUModelRunner._can_use_continue_decode(runner,
                                                       sched_out) is True

        # 2. Disabled flag -> False
        runner.enable_continue_decode = False
        assert TPUModelRunner._can_use_continue_decode(runner,
                                                       sched_out) is False
        runner.enable_continue_decode = True

        # 3. Empty batch -> False
        runner.input_batch.num_reqs = 0
        assert TPUModelRunner._can_use_continue_decode(runner,
                                                       sched_out) is False
        runner.input_batch.num_reqs = 2

        # 4. Mixed prefill batch (distribution != num_reqs) -> False
        runner.input_batch.request_distribution = [1, 1, 2]
        assert TPUModelRunner._can_use_continue_decode(runner,
                                                       sched_out) is False
        runner.input_batch.request_distribution = [2, 0, 2]

        # 5. Structured outputs -> False
        sched_out.has_structured_output_requests = True
        assert TPUModelRunner._can_use_continue_decode(runner,
                                                       sched_out) is False
        sched_out.has_structured_output_requests = False

        # 6. Prefill chunking (num_computed_tokens_cpu < num_prompt_tokens for a 1-token chunk) -> False
        runner.input_batch.num_computed_tokens_cpu = np.array([9, 20],
                                                              dtype=np.int32)
        assert TPUModelRunner._can_use_continue_decode(runner,
                                                       sched_out) is False

        # 7. Completed prefill chunk (>= num_prompt_tokens) -> True
        runner.input_batch.num_computed_tokens_cpu = np.array([10, 25],
                                                              dtype=np.int32)
        assert TPUModelRunner._can_use_continue_decode(runner,
                                                       sched_out) is True

    def test_execute_model_reconciles_continue_decode_before_update_states(
            self):
        """_execute_model reconciles async continue_decode results BEFORE update_states
        and syncs scheduled_cached_reqs with the updated request states."""
        runner = MagicMock()
        runner.scheduler_config.async_scheduling = True
        runner.speculative_config = None
        runner.execute_model_state = None
        runner.enable_continue_decode = True
        runner.input_batch.num_reqs = 1
        runner.input_batch.request_distribution = [1, 0, 1]
        runner.input_batch.num_computed_tokens_cpu = np.array([25],
                                                              dtype=np.int32)
        runner.input_batch.num_prompt_tokens = np.array([10], dtype=np.int32)
        runner._execute_continue_decode = MagicMock(return_value="done")

        req1_state = MagicMock()
        req1_state.num_computed_tokens = 25
        req1_state.output_token_ids = [10] * 5

        runner.requests = {"req1": req1_state}
        runner._pre_async_results = MagicMock()
        runner._pre_async_results.is_continue_decode = True
        runner._pre_async_results.req_ids = ["req1"]

        call_order = []

        def mock_modify_prev_results():
            call_order.append("modify_prev_results")

        runner._modify_prev_results = mock_modify_prev_results

        def mock_update_states(scheduler_output, *args, **kwargs):
            call_order.append("update_states")

        runner.persistent_batch_manager.update_states = mock_update_states

        cached_reqs = SimpleNamespace(
            req_ids=["req1"],
            num_computed_tokens=[10],  # Stale, should be updated to 25
            num_output_tokens=[0],  # Stale, should be updated to 5
        )
        scheduler_output = MagicMock()
        scheduler_output.total_num_scheduled_tokens = 1
        scheduler_output.scheduled_cached_reqs = cached_reqs
        scheduler_output.kv_cache_block_copies = None
        scheduler_output.has_structured_output_requests = False

        TPUModelRunner._execute_model(runner, scheduler_output)

        assert call_order == ["modify_prev_results", "update_states"]
        assert runner._pre_async_results is None
        assert cached_reqs.num_computed_tokens[0] == 25
        assert cached_reqs.num_output_tokens[0] == 5

    def test_process_continue_decode_outputs_routed_experts(self):
        """_process_continue_decode_outputs uses reconciled
        scheduled_cached_reqs.num_computed_tokens to compute token_start."""
        from tpu_inference.runner.tpu_runner import \
            _process_continue_decode_outputs

        generated_tokens = np.array([[101], [102]], dtype=np.int32)
        actual_steps = 2
        req_ids = ["req1"]
        eos_token_id = 999
        expert_indices = np.zeros(
            (2, 2, 1, 4), dtype=np.int32)  # [steps, layers, reqs, top_k]

        req_state = SimpleNamespace(
            num_computed_tokens=0,
            output_token_ids=[],
            block_ids=[[3, 4]],
        )
        scheduler_output = SimpleNamespace(
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["req1"],
                num_computed_tokens=[20],  # Reconciled chunk_start
            ))

        tokens, logprobs, routed_experts_entries, steps, eos_hits = _process_continue_decode_outputs(
            generated_tokens=generated_tokens,
            actual_steps=actual_steps,
            req_ids=req_ids,
            eos_token_id=eos_token_id,
            expert_indices=expert_indices,
            enable_return_routed_experts=True,
            requests={"req1": req_state},
            routed_experts_attn_gid=0,
            scheduler_output=scheduler_output,
        )

        assert len(routed_experts_entries) == 1
        entry = routed_experts_entries[0]
        assert entry.token_start == 20
        assert entry.num_accepted == 2
        assert entry.block_ids == [3, 4]
        np.testing.assert_array_equal(entry.rows, expert_indices[:2, :, 0, :])

    def test_process_continue_decode_outputs_routed_experts_async_snapshot(
            self):
        """_process_continue_decode_outputs builds routed_experts_entries from
        snapshotted block_ids_by_req even after req_state is popped from runner.requests."""
        from tpu_inference.runner.tpu_runner import \
            _process_continue_decode_outputs

        generated_tokens = np.array([[101], [102]], dtype=np.int32)
        actual_steps = 2
        req_ids = ["req1"]
        eos_token_id = 999
        expert_indices = np.ones((2, 2, 1, 4), dtype=np.int32)

        scheduler_output = SimpleNamespace(
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["req1"],
                num_computed_tokens=[20],
            ))

        _, _, routed_experts_entries, _, _ = _process_continue_decode_outputs(
            generated_tokens=generated_tokens,
            actual_steps=actual_steps,
            req_ids=req_ids,
            eos_token_id=eos_token_id,
            expert_indices=expert_indices,
            enable_return_routed_experts=True,
            requests={},  # req1 already popped by next step's update_states
            routed_experts_attn_gid=0,
            scheduler_output=scheduler_output,
            is_async=True,
            block_ids_by_req={"req1": [7, 8]},
        )

        assert len(routed_experts_entries) == 1
        entry = routed_experts_entries[0]
        assert entry.req_id == "req1"
        assert entry.token_start == 20
        assert entry.num_accepted == 2
        assert entry.block_ids == [7, 8]
        np.testing.assert_array_equal(entry.rows, expert_indices[:2, :, 0, :])

    def test_routed_experts_step_entries_marks_resumed_reqs(self):
        """_routed_experts_step_entries sets is_resumed=True for requests in
        scheduled_new_reqs (how preempted requests resume since vllm#63373) as
        well as legacy scheduled_cached_reqs.resumed_req_ids."""
        from tpu_inference.runner.tpu_runner import \
            _routed_experts_step_entries

        runner = SimpleNamespace(
            dp_size=1,
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(
                    enable_return_routed_experts=True),
                sharding_config=SimpleNamespace(total_dp_size=1),
            ),
            routed_experts_attn_gid=0,
            requests={},
        )
        scheduler_output = SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(req_id="req_resumed_as_new",
                                num_computed_tokens=4),
            ],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["req_resumed_cached", "req_normal"],
                num_computed_tokens=[10, 20],
                resumed_req_ids={"req_resumed_cached"},
            ),
            num_scheduled_tokens={
                "req_resumed_as_new": 4,
                "req_resumed_cached": 4,
                "req_normal": 4,
            },
            scheduled_spec_decode_tokens={},
        )
        expert_indices_cpu = np.zeros((2, 12, 3), dtype=np.int32)
        entries = _routed_experts_step_entries(
            runner=runner,
            scheduler_output=scheduler_output,
            expert_indices_cpu=expert_indices_cpu,
            req_ids=["req_resumed_as_new", "req_resumed_cached", "req_normal"],
            sampled_token_ids=[[1], [1, 2], [3]],
            req_ids_dp={
                0: ["req_resumed_as_new", "req_resumed_cached", "req_normal"]
            },
            padded_num_scheduled_tokens_per_dp_rank=12,
            block_ids_by_req={
                "req_resumed_as_new": [0],
                "req_resumed_cached": [1],
                "req_normal": [2],
            },
        )
        assert len(entries) == 3
        by_id = {e.req_id: e for e in entries}
        assert by_id["req_resumed_as_new"].is_resumed is True
        assert by_id["req_resumed_as_new"].token_start == 4
        assert by_id["req_resumed_cached"].is_resumed is True
        assert by_id["req_normal"].is_resumed is False

    def test_refresh_state_leaves_updates_shared_drafter(self):
        """refresh_state_leaves invokes drafter.refresh_shared_weights(state)
        so target-shared draft weights stay in sync after RL weight updates."""
        seen_states = []
        drafter = SimpleNamespace(refresh_shared_weights=seen_states.append)
        runner = SimpleNamespace(
            state=("leaf_a", "leaf_b"),
            state_leaves=None,
            drafter=drafter,
        )
        TPUModelRunner.refresh_state_leaves(runner)
        assert runner.state_leaves == ("leaf_a", "leaf_b")
        assert seen_states == [("leaf_a", "leaf_b")]

        # Drafters without refresh_shared_weights (e.g. NgramProposer) are ignored.
        runner.drafter = SimpleNamespace()
        runner.state = ("leaf_c", )
        TPUModelRunner.refresh_state_leaves(runner)
        assert runner.state_leaves == ("leaf_c", )
        assert seen_states == [("leaf_a", "leaf_b")]

    def test_get_min_remaining_slots_mamba_align_mode(self):
        """In mamba align mode, _get_min_remaining_slots caps steps at block boundaries."""
        runner = MagicMock()
        runner.max_model_len = 1024
        runner.block_size = 16
        runner.kv_cache_config.has_mamba_layers = True
        set_mamba_prefix_caching(runner.cache_config, True)
        runner.cache_config.mamba_block_size = 16
        runner.input_batch.num_reqs = 2

        # 1. Not at boundary (num_tokens = [13, 20]):
        #    16 - (13 % 16) = 3, 16 - (20 % 16) = 12 -> min = 3
        runner.input_batch.num_tokens = np.array([13, 20], dtype=np.int32)
        assert TPUModelRunner._get_min_remaining_slots(runner) == 3

        # 2. Exactly at boundary (num_tokens = [16, 20]):
        #    16 % 16 == 0 -> must run only 1 step to write the boundary checkpoint
        runner.input_batch.num_tokens = np.array([16, 20], dtype=np.int32)
        assert TPUModelRunner._get_min_remaining_slots(runner) == 1

        # 3. Non-align mode ("none"): only capped by max_model_len
        set_mamba_prefix_caching(runner.cache_config, False)
        runner.input_batch.num_tokens = np.array([16, 20], dtype=np.int32)
        assert TPUModelRunner._get_min_remaining_slots(runner) == 1004

    def test_precompile_continue_decode_variants(self):
        """_precompile_continue_decode warms all (num_reqs, attn_padded_num_reqs) and (do_sampling, logprobs) combinations."""
        from tpu_inference.runner.compilation_manager import CompilationManager

        runner = MagicMock()
        runner.mesh = self.mock_mesh
        runner.vllm_config.sharding_config.total_dp_size = 1
        runner.vllm_config.additional_config = {}
        runner.vllm_config.parallel_config.tensor_parallel_size = 1
        runner.num_reqs_paddings_per_dp = [8, 16]
        runner.attn_num_reqs_paddings_per_dp = [4, 16]
        runner.max_num_reqs = 16
        runner.uses_mrope = False
        runner.kv_cache_config.has_mamba_layers = False
        runner.kv_cache_config.kv_cache_groups = []
        runner.lora_utils.extract_lora_metadata.return_value = None
        runner.state_leaves = {}
        runner.kv_caches = []
        runner.eos_token_id = (0, )
        runner.pad_token_id = 0
        runner.layer_name_to_kvcache_index = {}
        runner.continue_decode_eos_check_interval = 1

        cm = CompilationManager(runner)
        recorded = []

        def fake_run_compilation(name, fn, *args, **kwargs):
            sampling_metadata = args[5]
            init_state = args[6]
            recorded.append({
                "num_reqs":
                init_state.current_tokens.shape[0],
                "attn_padded_num_reqs":
                init_state.attn_metadata.padded_num_reqs,
                "do_sampling":
                sampling_metadata.do_sampling,
                "logprobs":
                sampling_metadata.logprobs,
                "dummy_shape":
                sampling_metadata._cache_collision_dummy.shape,
                "temp_shape": (None if sampling_metadata.temperature is None
                               else sampling_metadata.temperature.shape),
            })

        with patch.object(
                cm,
                "_create_dummy_tensor",
                side_effect=lambda shape, dtype, sharding=None: np.zeros(
                    shape, dtype=dtype),
        ), patch(
                "tpu_inference.runner.compilation_manager.device_array",
                side_effect=lambda mesh, x, sharding=None: x,
        ), patch.object(cm,
                        "_run_compilation",
                        side_effect=fake_run_compilation):
            cm._precompile_continue_decode()

        expected_req_pairs = [(8, 4), (8, 16), (16, 16)]
        expected_sampling = [(False, False), (False, True), (True, False),
                             (True, True)]
        assert len(
            recorded) == len(expected_req_pairs) * len(expected_sampling)
        idx = 0
        for num_reqs, attn_padded in expected_req_pairs:
            for do_sampling, logprobs in expected_sampling:
                entry = recorded[idx]
                idx += 1
                assert entry["num_reqs"] == num_reqs
                assert entry["attn_padded_num_reqs"] == attn_padded
                assert entry["do_sampling"] == do_sampling
                assert entry["logprobs"] == logprobs
                assert entry["dummy_shape"] == (1 if logprobs else 2, )
                assert entry["temp_shape"] == ((num_reqs, )
                                               if do_sampling else None)


def _modify_prev_results_runner(req_state_in_prev_step, current_req_state):
    """A minimal runner for TPUModelRunner._modify_prev_results: request
    "req" was in the previous async step (with one placeholder token) and is
    in the current batch at index 0."""
    input_batch = SimpleNamespace(
        req_id_to_index={"req": 0},
        num_tokens_no_spec=np.array([4], dtype=np.int32),
        num_tokens=np.array([4], dtype=np.int32),
        token_ids_cpu=np.zeros((1, 8), dtype=np.int32),
    )
    pre = SimpleNamespace(
        req_ids=["req"],
        next_tokens=None,
        request_seq_lens=[(0, req_state_in_prev_step, 3)],
        discard_sampled_tokens_req_indices=[],
        logits_indices_selector=None,
        spec_decode_metadata=None,
        scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={}),
        is_continue_decode=False,
    )
    return SimpleNamespace(_pre_async_results=pre,
                           input_batch=input_batch,
                           requests={"req": current_req_state},
                           max_model_len=8)


def test_modify_prev_results_writes_sampled_token():
    req_state = SimpleNamespace(output_token_ids=[0])  # 0 = placeholder
    runner = _modify_prev_results_runner(req_state, req_state)
    with patch.object(runner_utils,
                      "host_extract_sampled_tokens",
                      return_value=[[42]]):
        TPUModelRunner._modify_prev_results(runner)
    assert req_state.output_token_ids == [42]
    assert runner.input_batch.token_ids_cpu[0, 3] == 42


def test_modify_prev_results_skips_request_resent_after_preemption():
    """Under async scheduling a request can be preempted and re-sent as a new
    request (vllm-project/vllm#63373) in the step right after it ran.
    update_states then gives it a new CachedRequestState that is re-prefilled
    from prefill_token_ids; the previous step's sampled token belongs to the
    dropped state and must not be written into the new one (this used to trip
    an identity assert and crash the worker)."""
    old_state = SimpleNamespace(output_token_ids=[0])
    new_state = SimpleNamespace(output_token_ids=[7, 8])
    runner = _modify_prev_results_runner(old_state, new_state)
    with patch.object(runner_utils,
                      "host_extract_sampled_tokens",
                      return_value=[[42]]):
        TPUModelRunner._modify_prev_results(runner)
    assert new_state.output_token_ids == [7, 8]
    assert runner.input_batch.token_ids_cpu[0].tolist() == [0] * 8
    assert runner.input_batch.num_tokens_no_spec[0] == 4


def test_modify_prev_results_fixes_running_request_removed_from_batch():
    """A running request that is not scheduled in the current step (e.g. a
    paused or 0-token step) is removed from the persistent batch by
    update_states before the previous step's results are written back. Its
    placeholder must still be replaced, or re-adding it to the batch later
    feeds placeholder token 0 to the model."""
    req_state = SimpleNamespace(output_token_ids=[7, 0])  # 0 = placeholder
    runner = _modify_prev_results_runner(req_state, req_state)
    runner.input_batch.req_id_to_index = {}
    with patch.object(runner_utils,
                      "host_extract_sampled_tokens",
                      return_value=[[42]]):
        TPUModelRunner._modify_prev_results(runner)
    assert req_state.output_token_ids == [7, 42]
    assert runner.input_batch.token_ids_cpu[0].tolist() == [0] * 8


def test_modify_prev_results_fixes_removed_request_with_spec_tokens():
    """With spec decoding the previous step appended 1 + num_draft
    placeholders; a removed request gets all of them replaced by the accepted
    tokens (here 2 of 3)."""
    req_state = SimpleNamespace(output_token_ids=[7, 0, 0, 0])
    runner = _modify_prev_results_runner(req_state, req_state)
    runner.input_batch.req_id_to_index = {}
    runner._pre_async_results.scheduler_output = SimpleNamespace(
        scheduled_spec_decode_tokens={"req": [11, 12]})
    with patch.object(runner_utils,
                      "host_extract_sampled_tokens",
                      return_value=[[42, 43]]):
        TPUModelRunner._modify_prev_results(runner)
    assert req_state.output_token_ids == [7, 42, 43]


def test_modify_prev_results_skips_finished_request():
    req_state = SimpleNamespace(output_token_ids=[7, 0])
    runner = _modify_prev_results_runner(req_state, req_state)
    runner.input_batch.req_id_to_index = {}
    runner.requests = {}
    with patch.object(runner_utils,
                      "host_extract_sampled_tokens",
                      return_value=[[42]]):
        TPUModelRunner._modify_prev_results(runner)
    assert req_state.output_token_ids == [7, 0]


def test_init_phased_profiling_uses_additional_config(monkeypatch, tmp_path):
    monkeypatch.setenv("PHASED_PROFILING_DIR", str(tmp_path / "env_profiles"))
    prof_dir = str(tmp_path / "profiles")
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            additional_config={
                "phased_profiler_options": {
                    "enable": True,
                    "dir": prof_dir,
                    "num_steps_to_profile_for": 5,
                    "num_decode_steps_to_skip": 2,
                    "decode_kv_len_threshold": 128,
                    "track_concurrency": True,
                }
            }),
        parallel_config=SimpleNamespace(data_parallel_index=0),
    )
    TPUModelRunner._init_phased_profiling(runner)
    assert runner.phased_profiling_dir == prof_dir
    assert runner.phase_based_profiler is not None
    assert runner.phase_based_profiler.num_steps_to_profile_for == 5
    assert runner.phase_based_profiler.num_decode_steps_to_skip == 2
    assert runner.phase_based_profiler.decode_kv_len_threshold == 128
    assert runner.phase_based_profiler.track_concurrency is True


def test_init_phased_profiling_disabled_in_additional_config(
        monkeypatch, tmp_path):
    monkeypatch.setenv("PHASED_PROFILING_DIR", str(tmp_path / "env_profiles"))
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            additional_config={
                "phased_profiler_options": {
                    "enable": False,
                    "dir": str(tmp_path / "profiles"),
                }
            }),
        parallel_config=SimpleNamespace(data_parallel_index=0),
    )
    TPUModelRunner._init_phased_profiling(runner)
    assert runner.phased_profiling_dir == ""
    assert runner.phase_based_profiler is None


def test_init_phased_profiling_none_options_falls_back_to_env(
        monkeypatch, tmp_path):
    env_dir = str(tmp_path / "env_profiles")
    monkeypatch.setenv("PHASED_PROFILING_DIR", env_dir)
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            additional_config={"phased_profiler_options": None}),
        parallel_config=SimpleNamespace(data_parallel_index=0),
    )
    TPUModelRunner._init_phased_profiling(runner)
    assert runner.phased_profiling_dir == env_dir
    assert runner.phase_based_profiler is not None


def test_init_phased_profiling_enabled_without_dir_warns(monkeypatch):
    monkeypatch.delenv("PHASED_PROFILING_DIR", raising=False)
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            additional_config={"phased_profiler_options": {
                "enable": True
            }}),
        parallel_config=SimpleNamespace(data_parallel_index=0),
    )
    tpu_runner_logger = logging.getLogger(
        "vllm.tpu_inference.runner.tpu_runner")
    original_level = tpu_runner_logger.level
    log_stream = io.StringIO()
    handler = logging.StreamHandler(log_stream)
    try:
        tpu_runner_logger.setLevel(logging.WARNING)
        tpu_runner_logger.addHandler(handler)
        TPUModelRunner._init_phased_profiling(runner)
    finally:
        tpu_runner_logger.removeHandler(handler)
        tpu_runner_logger.setLevel(original_level)
    assert runner.phased_profiling_dir == ""
    assert runner.phase_based_profiler is None
    assert "no profile directory was specified" in log_stream.getvalue()


@pytest.mark.parametrize("speculative, async_scheduling, expected", [
    (False, False, True),
    (True, False, False),
    (False, True, False),
])
def test_shard_sampled_tokens(speculative, async_scheduling, expected):
    """Sampled tokens stay sharded only when no consumer needs them
    replicated: the rejection sampler (speculative decoding) and the
    async-scheduling token substitution are warmed up with replicated tokens.
    """
    runner = SimpleNamespace(
        speculative_config=object() if speculative else None,
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling))
    assert TPUModelRunner.shard_sampled_tokens.fget(runner) is expected


def test_pool_forwards_aux_hidden_states_only_for_device_mean_pooler():
    """_pool must forward aux_hidden_states only when pooler_fn exposes a
    non-None device_mean_pooler, and omit the kwarg otherwise."""
    # Distinct seq_lens vs num_scheduled_tokens values detect cross-wiring.
    seq_lens_buf = np.array([12, 20, 0, 0], dtype=np.int32)
    buf = SimpleNamespace(get_view=lambda shape, key=None: seq_lens_buf)

    pooling_meta = object()
    hidden = jnp.ones((16, 8), dtype=jnp.float32)
    logits_indices = jnp.array([4, 13], dtype=jnp.int32)
    aux = [jnp.ones((4, 8), dtype=jnp.float32)]
    scheduler_output = SimpleNamespace(num_scheduled_tokens={
        "req_a": 5,
        "req_b": 9
    })

    forbid_entries = []

    class _TrackForbidCompile:

        def __enter__(self):
            forbid_entries.append("enter")
            return self

        def __exit__(self, exc_type, exc, tb):
            forbid_entries.append("exit")
            return False

    def _make_runner(pooler_fn):
        return SimpleNamespace(
            max_num_reqs=4,
            device_buffer=buf,
            pooler_fn=pooler_fn,
            maybe_forbid_compile=_TrackForbidCompile(),
            input_batch=SimpleNamespace(
                num_reqs=2,
                req_ids=["req_a", "req_b"],
                get_pooling_metadata=lambda: pooling_meta,
            ),
        )

    # 1. Standard pooler_fn without device_mean_pooler: rejects extra kwargs.
    plain_calls = []

    def plain_pooler(h, pm, sl, nst):
        plain_calls.append((h, pm, sl.copy(), nst.copy()))
        return ["out_a", "out_b"]

    out_plain = TPUModelRunner._pool(_make_runner(plain_pooler),
                                     hidden,
                                     logits_indices,
                                     None,
                                     scheduler_output,
                                     aux_hidden_states=aux)
    assert len(plain_calls) == 1
    assert plain_calls[0][1] is pooling_meta
    np.testing.assert_array_equal(plain_calls[0][2], np.array([12, 20]))
    np.testing.assert_array_equal(plain_calls[0][3], np.array([5, 9]))
    assert out_plain.pooler_output == ["out_a", "out_b"]
    assert out_plain.req_ids == ["req_a", "req_b"]
    assert forbid_entries == []

    # 2. pooler_fn with device_mean_pooler = None (e.g. device pooling off):
    # must also omit aux_hidden_states.
    plain_calls.clear()
    plain_pooler.device_mean_pooler = None
    out_none = TPUModelRunner._pool(_make_runner(plain_pooler),
                                    hidden,
                                    logits_indices,
                                    None,
                                    scheduler_output,
                                    aux_hidden_states=aux)
    assert len(plain_calls) == 1
    np.testing.assert_array_equal(plain_calls[0][2], np.array([12, 20]))
    np.testing.assert_array_equal(plain_calls[0][3], np.array([5, 9]))
    assert out_none.pooler_output == ["out_a", "out_b"]
    assert forbid_entries == []

    # 3. Device pooler_fn with non-None device_mean_pooler: forwards aux
    # inside maybe_forbid_compile.
    device_calls = []

    def device_pooler(h, pm, sl, nst, aux_hidden_states=None):
        device_calls.append((h, pm, sl.copy(), nst.copy(), aux_hidden_states))
        return ["dev_a", "dev_b"]

    device_pooler.device_mean_pooler = object()
    out_dev = TPUModelRunner._pool(_make_runner(device_pooler),
                                   hidden,
                                   logits_indices,
                                   None,
                                   scheduler_output,
                                   aux_hidden_states=aux)
    assert len(device_calls) == 1
    assert device_calls[0][1] is pooling_meta
    np.testing.assert_array_equal(device_calls[0][2], np.array([12, 20]))
    np.testing.assert_array_equal(device_calls[0][3], np.array([5, 9]))
    assert device_calls[0][4] is aux
    assert out_dev.pooler_output == ["dev_a", "dev_b"]
    assert forbid_entries == ["enter", "exit"]


@pytest.mark.parametrize("runner_type, fast_path, expected", [
    ("pooling", "1", True),
    ("pooling", "0", False),
    ("generate", "1", False),
])
def test_init_skip_sampling_metadata_flag(monkeypatch, runner_type, fast_path,
                                          expected):
    """TPUModelRunner.__init__ sets skip_sampling_metadata iff runner_type is
    pooling and TPU_POOLING_FAST_PATH is enabled."""
    monkeypatch.setenv("TPU_POOLING_FAST_PATH", fast_path)
    device_array = np.array(jax.devices()[:1]).reshape(1, 1, 1, -1)
    mesh = jax.make_mesh(device_array.shape,
                         ('data', 'attn_dp', 'expert', 'model'))
    mock_devices = [MagicMock(coords=0)]
    mock_rng = MagicMock()

    with patch('jax.devices', return_value=mock_devices), \
         patch('jax.make_mesh', return_value=mesh), \
         patch('jax.random.key', return_value=mock_rng), \
         patch('tpu_inference.runner.tpu_runner.make_optimized_mesh',
               return_value=mesh):
        model_config = ModelConfig(tokenizer_mode="auto",
                                   trust_remote_code=False,
                                   seed=0,
                                   dtype='bfloat16')
        model_config.runner_type = runner_type
        vllm_config = VllmConfig(
            model_config=model_config,
            cache_config=CacheConfig(block_size=16,
                                     gpu_memory_utilization=0.9,
                                     cache_dtype="auto"),
            scheduler_config=SchedulerConfig(max_num_seqs=8,
                                             max_model_len=256,
                                             is_encoder_decoder=False),
            parallel_config=ParallelConfig(pipeline_parallel_size=1,
                                           tensor_parallel_size=1),
            speculative_config=None,
            observability_config={},
            additional_config={},
        )
        runner = TPUModelRunner(vllm_config, devices=mock_devices)

    assert runner.skip_sampling_metadata is expected
