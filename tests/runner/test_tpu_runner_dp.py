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

from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import jax
import numpy as np
import pytest
from jax.sharding import Mesh

from tpu_inference.layers.common.sharding import ShardingAxisName
from tpu_inference.runner.tpu_runner import TPUModelRunner


class TestTPUJaxRunnerDPInputsLightweight:

    def setup_method(self):
        self.runner = MagicMock()
        self.runner.input_batch.max_decode_tokens = 1

        # Basic DP configuration
        self.runner.dp_size = 2
        # PCP / DCP off; a MagicMock auto-attribute would not be None.
        self.runner.vllm_config.sharding_config.prefill_cp_size = 1
        self.runner.vllm_config.sharding_config.decode_cp_size = 1
        self.runner.pcp_preprocessor = None
        self.runner.max_num_tokens = 64
        self.runner.max_num_reqs = 8
        self.runner.attn_max_num_seqs = 8
        self.runner.max_num_blocks_per_req = 8
        self.runner.num_tokens_paddings = [16, 32, 64]

        # Mock input batch - adjust num_reqs to match test data
        self.runner.input_batch = MagicMock()
        self.runner.input_batch.max_decode_tokens = 1
        self.runner.input_batch.max_decode_tokens = 1
        self.runner.input_batch.num_reqs = 2
        self.runner.input_batch.req_ids = ["req1", "req2", "req3", "req4"]
        self.runner.input_batch.req_id_to_index = {
            "req1": 0,
            "req2": 1,
            "req3": 2,
            "req4": 3
        }
        self.runner.input_batch.num_computed_tokens_cpu = np.array(
            [10, 20, 5, 15])
        self.runner.input_batch.num_prompt_tokens = np.array([10, 20, 5, 15])
        self.runner.input_batch.token_ids_cpu = np.random.randint(
            0, 1000, (8, 64), dtype=np.int32)

        # Mock block table
        mock_block_table = MagicMock()
        mock_block_table.max_num_blocks_per_req = 8
        mock_block_table.get_cpu_tensor.return_value = np.arange(32).reshape(
            4, 8)
        self.runner.input_batch.block_table = [mock_block_table]

        # Initialize CPU arrays that the method modifies
        self.runner.positions_cpu = np.zeros(64, dtype=np.int32)
        self.runner.mrope_positions_cpu = np.zeros((3, 64), dtype=np.int64)
        self.runner.arange_cpu = np.arange(64, dtype=np.int64)
        self.runner.uses_mrope = False

        from tpu_inference.utils import DeviceBuffer
        self.runner.device_buffer = DeviceBuffer(initial_capacity=1024 * 1024)

        # mock kv cache group
        mock_kv_cache_config = MagicMock()
        mock_kv_cache_group = MagicMock()
        mock_kv_cache_config.kv_cache_groups = [mock_kv_cache_group]
        mock_kv_cache_config.has_mamba_layers = False
        self.runner.kv_cache_config = mock_kv_cache_config
        self.runner.use_hybrid_kvcache = False

        # Mock scheduler config for async scheduling
        self.runner.scheduler_config = MagicMock()
        self.runner.scheduler_config.async_scheduling = False  # Default to False for most tests
        self.runner._pre_async_results = None  # Default to None for most tests
        self.runner.speculative_config = None  # Default to None (no spec decode)

        # Bind the actual methods to our mock
        self.runner._prepare_inputs = TPUModelRunner._prepare_inputs.__get__(
            self.runner)
        self.runner._prepare_input_metadata = TPUModelRunner._prepare_input_metadata.__get__(
            self.runner)
        self.runner._prepare_async_token_substitution_indices = TPUModelRunner._prepare_async_token_substitution_indices.__get__(
            self.runner)

    def _create_mock_scheduler_output(self,
                                      num_scheduled_tokens_dict,
                                      assigned_dp_ranks,
                                      scheduled_spec_decode_tokens=None,
                                      has_structured_output_requests=False):
        """Create a minimal mock scheduler output."""
        mock_output = MagicMock()
        mock_output.num_scheduled_tokens = num_scheduled_tokens_dict
        mock_output.assigned_dp_rank = assigned_dp_ranks
        mock_output.total_num_scheduled_tokens = sum(
            num_scheduled_tokens_dict.values())
        mock_output.scheduled_spec_decode_tokens = scheduled_spec_decode_tokens or {}
        mock_output.grammar_bitmask = None
        mock_output.has_structured_output_requests = has_structured_output_requests
        return mock_output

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

    @patch('jax.device_put')
    @patch('tpu_inference.runner.tpu_runner.NamedSharding')
    @patch('tpu_inference.runner.tpu_runner.runner_utils')
    @patch('tpu_inference.runner.tpu_runner.TPUSupportedSamplingMetadata')
    def test_prepare_inputs_dp_mrope(self, mock_sampling_metadata,
                                     mock_runner_utils, mock_named_sharding,
                                     mock_device_put):

        def _mock_named_sharding(mesh, spec):
            mock = MagicMock()
            mock.mesh = mesh
            mock.spec = spec
            return mock

        mock_named_sharding.side_effect = _mock_named_sharding

        def _mock_device_put(x, *args, **kwargs):
            sharding = args[0] if len(
                args) > 0 else kwargs.get('device') or kwargs.get('sharding')
            if sharding and hasattr(sharding, 'spec') and hasattr(
                    sharding, 'mesh'):
                spec = sharding.spec
                mesh_obj = sharding.mesh

                def check_array(arr):
                    if hasattr(arr, 'shape') and spec is not None:
                        for i, axes in enumerate(spec):
                            if axes is not None and i < len(arr.shape):
                                axes_tuple = (axes, ) if isinstance(
                                    axes, str) else axes
                                axis_size = 1
                                for a in axes_tuple:
                                    axis_size *= mesh_obj.shape.get(
                                        a, 1) if isinstance(
                                            mesh_obj.shape,
                                            dict) else mesh_obj.shape[a]
                                if arr.shape[i] % axis_size != 0:
                                    raise ValueError(
                                        f"Cannot shard array of shape {arr.shape} "
                                        f"along dimension {i} with mesh axes {axes} of size {axis_size}"
                                    )
                    return arr

                jax.tree_util.tree_map(check_array, x)
            return x

        mock_device_put.side_effect = _mock_device_put
        """Test that M-RoPE positions are prepared and sharded correctly."""
        num_scheduled_tokens = {"req1": 5, "req2": 3}
        assigned_dp_ranks = {"req1": 0, "req2": 1}
        scheduler_output = self._create_mock_scheduler_output(
            num_scheduled_tokens, assigned_dp_ranks)

        mock_runner_utils.get_padded_token_len.return_value = 16
        mock_sampling_metadata.from_input_batch.return_value = MagicMock()
        self.runner.uses_mrope = True

        mock_mesh = MagicMock(spec=Mesh)
        mock_mesh.shape = {ShardingAxisName.ATTN_DATA: 2}
        self.runner.mesh = mock_mesh
        self.runner.data_parallel_attn_sharding = MagicMock()

        result = self.runner._prepare_inputs(scheduler_output)

        assert len(result) == 12

    @patch('jax.device_put', side_effect=lambda x, y: x)
    @patch('tpu_inference.runner.tpu_runner.NamedSharding')
    @patch('tpu_inference.runner.tpu_runner.runner_utils')
    @patch('tpu_inference.runner.tpu_runner.device_array',
           side_effect=lambda mesh, tensors, **kwargs: tensors)
    @patch('tpu_inference.runner.tpu_runner.TPUSupportedSamplingMetadata')
    def test_prepare_inputs_dp_basic_functionality(
            self, mock_sampling_metadata, mock_device_array, mock_runner_utils,
            mock_named_sharding, mock_device_put):
        """Test basic functionality of _prepare_inputs_dp."""
        # Mock utility functions
        mock_runner_utils.get_padded_token_len.return_value = 16
        mock_sampling_metadata.from_input_batch.return_value = MagicMock()
        mock_named_sharding.return_value = MagicMock()

        # Create test data - only use req1 and req2 to match num_reqs=2
        num_scheduled_tokens = {"req1": 5, "req2": 3}
        assigned_dp_ranks = {"req1": 0, "req2": 1}
        scheduler_output = self._create_mock_scheduler_output(
            num_scheduled_tokens, assigned_dp_ranks)

        # Execute the method
        result = self.runner._prepare_inputs(scheduler_output)

        # Basic assertions
        assert len(result) == 12
        (input_ids, positions, attention_metadata, sampling_metadata,
         logits_indices, spec_decode_metadata, logits_indices_selector,
         padded_num_reqs, req_ids_dp, padded_num_scheduled_tokens_per_dp_rank,
         tokens_indices_selector, shared_attn_metadata) = result

        # Verify utility functions were called
        mock_runner_utils.get_padded_token_len.assert_called()

    def test_prepare_inputs_dp_error_conditions(self):
        """Test error handling in DP input preparation."""
        # Test with zero scheduled tokens - should fail assertion: total_num_scheduled_tokens > 0
        scheduler_output = self._create_mock_scheduler_output({}, {})
        scheduler_output.total_num_scheduled_tokens = 0

        with pytest.raises(AssertionError):
            self.runner._prepare_inputs(scheduler_output)

        # Test with zero requests - should fail assertion: num_reqs > 0
        self.runner.input_batch.num_reqs = 0
        scheduler_output = self._create_mock_scheduler_output({"req1": 5},
                                                              {"req1": 0})

        with pytest.raises(AssertionError):
            self.runner._prepare_inputs(scheduler_output)

    @patch('jax.device_put', side_effect=lambda x, y: x)
    @patch('tpu_inference.runner.tpu_runner.NamedSharding')
    @patch('tpu_inference.runner.tpu_runner.runner_utils')
    @patch('tpu_inference.runner.tpu_runner.device_array',
           side_effect=lambda mesh, tensors, **kwargs: tensors)
    @patch('tpu_inference.runner.tpu_runner.TPUSupportedSamplingMetadata')
    def test_prepare_inputs_dp_hybrid_kvcache(self, mock_sampling_metadata,
                                              mock_device_array,
                                              mock_runner_utils,
                                              mock_named_sharding,
                                              mock_device_put):
        """Test basic functionality of _prepare_inputs_dp."""
        # Mock utility functions
        mock_runner_utils.get_padded_token_len.return_value = 16
        mock_sampling_metadata.from_input_batch.return_value = MagicMock()
        mock_named_sharding.return_value = MagicMock()

        # Create test data - only use req1 and req2 to match num_reqs=2
        num_scheduled_tokens = {"req1": 5, "req2": 3}
        assigned_dp_ranks = {"req1": 0, "req2": 1}
        scheduler_output = self._create_mock_scheduler_output(
            num_scheduled_tokens, assigned_dp_ranks)

        # Create hybrid kv cache config with 10 full attn layers, 10 sw attn layers
        self._create_mock_hybrid_kv_cache_config()

        # update input_batch's block_table
        mock_block_table = MagicMock()
        mock_block_table.max_num_blocks_per_req = 8
        mock_block_table.get_cpu_tensor.return_value = np.arange(32).reshape(
            4, 8)
        self.runner.input_batch.block_table = [
            mock_block_table, mock_block_table
        ]

        # Execute the method
        result = self.runner._prepare_inputs(scheduler_output)

        # Basic assertions
        assert len(result) == 12
        (input_ids, positions, attention_metadata, sampling_metadata,
         logits_indices, spec_decode_metadata, logits_indices_selector,
         padded_num_reqs, req_ids_dp, padded_num_scheduled_tokens_per_dp_rank,
         tokens_indices_selector, shared_attn_metadata) = result

        # Verify utility functions were called
        mock_runner_utils.get_padded_token_len.assert_called()

        # Verify there's attention_metadata for each layer
        assert isinstance(attention_metadata, dict)
        assert len(attention_metadata) == 20

    def test_prepare_dp_input_metadata(self):
        num_scheduled_tokens = {"req1": 10, "req2": 5, "req3": 8, "req4": 3}
        assigned_dp_ranks = {"req1": 0, "req2": 0, "req3": 1, "req4": 1}

        self.runner.input_batch.num_reqs = 4
        self.runner.input_batch.req_ids = ["req1", "req2", "req3", "req4"]
        self.runner.max_num_reqs = 8

        scheduler_output = self._create_mock_scheduler_output(
            num_scheduled_tokens, assigned_dp_ranks)

        with patch('tpu_inference.runner.tpu_runner.runner_utils'
                   ) as mock_runner_utils:
            mock_runner_utils.get_padded_token_len.side_effect = lambda paddings_list, val: 16 if val <= 15 else 32  # Padded tokens per DP rank

            result = self.runner._prepare_input_metadata(scheduler_output)

            (req_ids_dp, req_indices_dp, num_scheduled_tokens_per_dp_rank,
             scheduled_tokens_per_dp_rank, num_req_per_dp_rank,
             padded_num_scheduled_tokens_per_dp_rank, padded_num_reqs,
             attn_padded_num_reqs, padded_total_num_scheduled_tokens,
             padded_num_reqs_per_dp_rank, logits_indices_selector,
             tokens_indices_selector, max_num_reqs_per_dp_rank) = result

            # 1. req_ids_dp: Dictionary mapping DP rank to request IDs
            assert isinstance(req_ids_dp, dict)
            assert req_ids_dp[0] == ["req1", "req2"]
            assert req_ids_dp[1] == ["req3", "req4"]

            # 2. req_indices_dp: Dictionary mapping DP rank to request indices
            assert isinstance(req_indices_dp, dict)
            assert req_indices_dp[0] == [0, 1]  # indices of req1, req2
            assert req_indices_dp[1] == [2, 3]  # indices of req3, req4

            # 3. num_scheduled_tokens_per_dp_rank: Total tokens per DP rank
            assert isinstance(num_scheduled_tokens_per_dp_rank, dict)
            assert num_scheduled_tokens_per_dp_rank[0] == 15  # 10 + 5
            assert num_scheduled_tokens_per_dp_rank[1] == 11  # 8 + 3

            # 4. scheduled_tokens_per_dp_rank: List of token counts per request per DP rank
            assert isinstance(scheduled_tokens_per_dp_rank, dict)
            assert scheduled_tokens_per_dp_rank[0] == [10,
                                                       5]  # req1=10, req2=5
            assert scheduled_tokens_per_dp_rank[1] == [8, 3]  # req3=8, req4=3

            # 5. num_req_per_dp_rank: Number of requests per DP rank
            assert isinstance(num_req_per_dp_rank, dict)
            assert num_req_per_dp_rank[0] == 2
            assert num_req_per_dp_rank[1] == 2

            # 6. padded_num_scheduled_tokens_per_dp_rank: Padded token count per rank
            assert padded_num_scheduled_tokens_per_dp_rank == 16

            # 7. padded_num_reqs: Total padded requests across all ranks
            assert padded_num_reqs == 32  # 2 DP ranks * 16 padded reqs per rank

            # By default attn_padded_num_reqs is the same as padded_num_reqs
            assert attn_padded_num_reqs == 32

            # 8. padded_total_num_scheduled_tokens: Total padded tokens across all ranks
            assert padded_total_num_scheduled_tokens == 32  # 2 DP ranks * 16 padded tokens per rank

            # 9. padded_num_reqs_per_dp_rank: Padded requests per DP rank
            assert padded_num_reqs_per_dp_rank == 16

            # 10. logits_indices_selector: Array to map back to original request order
            assert isinstance(logits_indices_selector, np.ndarray)
            assert len(logits_indices_selector) == 4  # One for each request
            # Should map distributed positions back to original order
            expected_selector = np.array([0, 1, 16, 17])
            np.testing.assert_array_equal(logits_indices_selector,
                                          expected_selector)

            # 11. max_num_reqs_per_dp_rank: Maximum requests per DP rank
            assert max_num_reqs_per_dp_rank == 4  # max_num_reqs (8) // dp_size (2)

    def test_prepare_dp_input_metadata_empty_rank(self):
        """Test metadata preparation with one empty DP rank"""
        # Create test data where all requests go to rank 0, leaving rank 1 empty
        num_scheduled_tokens = {"req1": 10, "req2": 5}
        assigned_dp_ranks = {"req1": 0, "req2": 0}

        self.runner.input_batch.num_reqs = 2
        self.runner.input_batch.req_ids = ["req1", "req2"]
        self.runner.max_num_reqs = 8

        scheduler_output = self._create_mock_scheduler_output(
            num_scheduled_tokens, assigned_dp_ranks)

        with patch('tpu_inference.runner.tpu_runner.runner_utils'
                   ) as mock_runner_utils:
            mock_runner_utils.get_padded_token_len.side_effect = lambda paddings_list, val: 16 if val <= 15 else 32

            result = self.runner._prepare_input_metadata(scheduler_output)

            (req_ids_dp, req_indices_dp, num_scheduled_tokens_per_dp_rank,
             scheduled_tokens_per_dp_rank, num_req_per_dp_rank,
             padded_num_scheduled_tokens_per_dp_rank, padded_num_reqs,
             attn_padded_num_reqs, padded_total_num_scheduled_tokens,
             padded_num_reqs_per_dp_rank, logits_indices_selector,
             tokens_indices_selector, max_num_reqs_per_dp_rank) = result

            # 1. req_ids_dp
            assert isinstance(req_ids_dp, dict)
            assert req_ids_dp[0] == ["req1", "req2"]
            assert req_ids_dp[1] == []  # Empty rank

            # 2. req_indices_dp
            assert isinstance(req_indices_dp, dict)
            assert req_indices_dp[0] == [0, 1]  # req1, req2 indices
            assert req_indices_dp[1] == []  # Empty rank

            # 3. num_scheduled_tokens_per_dp_rank
            assert isinstance(num_scheduled_tokens_per_dp_rank, dict)
            assert num_scheduled_tokens_per_dp_rank[0] == 15  # 10 + 5
            assert num_scheduled_tokens_per_dp_rank[1] == 0  # Empty rank

            # 4. scheduled_tokens_per_dp_rank
            assert isinstance(scheduled_tokens_per_dp_rank, dict)
            assert scheduled_tokens_per_dp_rank[0] == [10,
                                                       5]  # req1=10, req2=5
            assert scheduled_tokens_per_dp_rank[1] == []  # Empty rank

            # 5. num_req_per_dp_rank
            assert isinstance(num_req_per_dp_rank, dict)
            assert num_req_per_dp_rank[0] == 2  # Both requests on rank 0
            assert num_req_per_dp_rank[1] == 0  # No requests on rank 1

            # 6. padded_num_scheduled_tokens_per_dp_rank
            assert padded_num_scheduled_tokens_per_dp_rank == 16

            # 7. padded_num_reqs
            assert padded_num_reqs == 32  # 2 DP ranks * 16 padded reqs per rank

            # By default attn_padded_num_reqs is the same as padded_num_reqs
            assert attn_padded_num_reqs == 32

            # 8. padded_total_num_scheduled_tokens
            assert padded_total_num_scheduled_tokens == 32  # 2 DP ranks * 16 padded tokens per rank

            # 10. padded_num_reqs_per_dp_rank: Padded requests per DP rank
            assert padded_num_reqs_per_dp_rank == 16

            # 11. logits_indices_selector: Should preserve original order since no reordering needed
            assert isinstance(logits_indices_selector, np.ndarray)
            assert len(logits_indices_selector) == 2
            # Both requests on DP rank 0, positions 0 and 1
            expected_selector = np.array([0, 1])
            np.testing.assert_array_equal(logits_indices_selector,
                                          expected_selector)

            # 12. max_num_reqs_per_dp_rank: Maximum requests per DP rank
            assert max_num_reqs_per_dp_rank == 4  # max_num_reqs (8) // dp_size (2)

    def test_prepare_dp_input_metadata_logits_indices_selector_ordering(self):
        """Test logits_indices_selector with mixed DP rank assignment."""
        # Create requests with mixed assignment to test reordering
        num_scheduled_tokens = {"req1": 4, "req2": 6, "req3": 2}
        assigned_dp_ranks = {
            "req1": 1,
            "req2": 0,
            "req3": 1
        }  # req2 on rank 0, req1&req3 on rank 1

        self.runner.input_batch.num_reqs = 3
        self.runner.input_batch.req_ids = ["req1", "req2", "req3"]

        scheduler_output = self._create_mock_scheduler_output(
            num_scheduled_tokens, assigned_dp_ranks)

        with patch('tpu_inference.runner.tpu_runner.runner_utils'
                   ) as mock_runner_utils:
            mock_runner_utils.get_padded_token_len.side_effect = lambda paddings_list, val: 8 if val <= 6 else 16

            result = self.runner._prepare_input_metadata(scheduler_output)

            (req_ids_dp, req_indices_dp, _, _, _, _, _, _, _, _,
             logits_indices_selector, _, _) = result

            # Verify request distribution
            assert req_ids_dp[0] == ["req2"]  # rank 0: req2 (index 1)
            assert req_ids_dp[1] == [
                "req1", "req3"
            ]  # rank 1: req1 (index 0), req3 (index 2)

            assert req_indices_dp[0] == [1]  # req2 has original index 1
            assert req_indices_dp[1] == [
                0, 2
            ]  # req1 has index 0, req3 has index 2

            # The logits_indices_selector should map the DP-distributed positions back to original order

            assert isinstance(logits_indices_selector, np.ndarray)
            assert len(logits_indices_selector) == 3

            expected_positions = np.array([8, 0, 9])
            np.testing.assert_array_equal(logits_indices_selector,
                                          expected_positions)

    def test_prepare_dp_input_metadata_continue_decode_decode_only(self):
        """Test metadata preparation with continue decode enabled and decode only inputs."""
        num_scheduled_tokens = {"req1": 1, "req2": 1, "req3": 1, "req4": 1}
        assigned_dp_ranks = {"req1": 0, "req2": 0, "req3": 1, "req4": 1}

        self.runner.input_batch.num_reqs = 4
        self.runner.input_batch.req_ids = ["req1", "req2", "req3", "req4"]
        self.runner.max_num_reqs = 8
        self.runner.enable_continue_decode = True

        # is_decode_only requires request_distribution[0] == num_reqs
        self.runner.input_batch.request_distribution = [4]

        scheduler_output = self._create_mock_scheduler_output(
            num_scheduled_tokens, assigned_dp_ranks)

        with patch('tpu_inference.runner.tpu_runner.runner_utils'
                   ) as mock_runner_utils:
            self.runner.num_reqs_paddings_per_dp = [16]
            self.runner.num_tokens_paddings_per_dp = [32]

            def get_padded_token_len_side_effect(paddings, val):
                if paddings == self.runner.num_reqs_paddings_per_dp:
                    return 16
                if paddings == self.runner.num_tokens_paddings_per_dp:
                    return 32
                return 64

            mock_runner_utils.get_padded_token_len.side_effect = get_padded_token_len_side_effect

            result = self.runner._prepare_input_metadata(scheduler_output)

            (req_ids_dp, req_indices_dp, num_scheduled_tokens_per_dp_rank,
             scheduled_tokens_per_dp_rank, num_req_per_dp_rank,
             padded_num_scheduled_tokens_per_dp_rank, padded_num_reqs,
             attn_padded_num_reqs, padded_total_num_scheduled_tokens,
             padded_num_reqs_per_dp_rank, logits_indices_selector,
             tokens_indices_selector, max_num_reqs_per_dp_rank) = result

            # In continue decode + decode only mode:
            # padded_num_scheduled_tokens_per_dp_rank should be equal to padded_num_reqs_per_dp_rank (16)
            assert padded_num_scheduled_tokens_per_dp_rank == 16
            assert padded_num_reqs_per_dp_rank == 16
            assert isinstance(tokens_indices_selector, np.ndarray)
            np.testing.assert_array_equal(tokens_indices_selector,
                                          np.array([0, 1, 16, 17]))

    def test_prepare_dp_input_metadata_continue_decode_with_structured_output(
            self):
        """Test continue decode is bypassed when structured output requests are present."""
        num_scheduled_tokens = {"req1": 1, "req2": 1, "req3": 1, "req4": 1}
        assigned_dp_ranks = {"req1": 0, "req2": 0, "req3": 1, "req4": 1}

        self.runner.input_batch.num_reqs = 4
        self.runner.input_batch.req_ids = ["req1", "req2", "req3", "req4"]
        self.runner.max_num_reqs = 8
        self.runner.enable_continue_decode = True

        self.runner.input_batch.request_distribution = [4]

        scheduler_output = self._create_mock_scheduler_output(
            num_scheduled_tokens,
            assigned_dp_ranks,
            has_structured_output_requests=True)

        with patch('tpu_inference.runner.tpu_runner.runner_utils'
                   ) as mock_runner_utils:
            self.runner.num_reqs_paddings_per_dp = [16]
            self.runner.num_tokens_paddings_per_dp = [32]

            def get_padded_token_len_side_effect(paddings, val):
                if paddings == self.runner.num_reqs_paddings_per_dp:
                    return 16
                if paddings == self.runner.num_tokens_paddings_per_dp:
                    return 32
                return 64

            mock_runner_utils.get_padded_token_len.side_effect = get_padded_token_len_side_effect

            result = self.runner._prepare_input_metadata(scheduler_output)

            (req_ids_dp, req_indices_dp, num_scheduled_tokens_per_dp_rank,
             scheduled_tokens_per_dp_rank, num_req_per_dp_rank,
             padded_num_scheduled_tokens_per_dp_rank, padded_num_reqs,
             attn_padded_num_reqs, padded_total_num_scheduled_tokens,
             padded_num_reqs_per_dp_rank, logits_indices_selector,
             tokens_indices_selector, max_num_reqs_per_dp_rank) = result

            # Structured output bypasses continue decode; tokens padded by token paddings (32)
            assert padded_num_scheduled_tokens_per_dp_rank == 32
            assert padded_num_reqs_per_dp_rank == 16
            assert tokens_indices_selector is None

    @patch('jax.device_put', side_effect=lambda x, y: x)
    @patch('tpu_inference.runner.tpu_runner.NamedSharding')
    @patch('tpu_inference.runner.tpu_runner.runner_utils')
    @patch('tpu_inference.runner.tpu_runner.device_array',
           side_effect=lambda mesh, tensors, **kwargs: tensors)
    @patch('tpu_inference.runner.tpu_runner.TPUSupportedSamplingMetadata')
    def test_prepare_inputs_dp_verify_content_balanced(
            self, mock_sampling_metadata, mock_device_array, mock_runner_utils,
            mock_named_sharding, mock_device_put):
        """Test _prepare_inputs_dp with content verification for balanced distribution."""

        # Setup mocking with specific behavior for tokens vs requests
        def mock_get_padded_token_len(paddings_list, val):
            # For tokens: 8 if val <= 3 else 16
            # For requests: 4 if val <= 1 else 8
            if val <= 1:
                return 4  # For request padding
            elif val <= 3:
                return 8  # For token padding
            else:
                return 16

        mock_runner_utils.get_padded_token_len.side_effect = mock_get_padded_token_len
        mock_sampling_instance = MagicMock()
        mock_sampling_metadata.from_input_batch.return_value = mock_sampling_instance
        mock_named_sharding.return_value = MagicMock()

        # Setup deterministic test data
        num_scheduled_tokens = {"req1": 2, "req2": 3}
        assigned_dp_ranks = {"req1": 0, "req2": 1}

        self.runner.input_batch.num_reqs = 2
        self.runner.input_batch.req_ids = ["req1", "req2"]
        self.runner.input_batch.num_computed_tokens_cpu = np.array(
            [5, 6])  # Starting positions

        # Setup known token sequences for verification
        self.runner.input_batch.token_ids_cpu = np.zeros((8, 64),
                                                         dtype=np.int32)
        # req1: [1001, 1002, 1003, ...]
        # req2: [2001, 2002, 2003, ...]
        for i in range(2):
            start_val = (i + 1) * 1000 + 1
            for j in range(64):
                self.runner.input_batch.token_ids_cpu[i, j] = start_val + j

        scheduler_output = self._create_mock_scheduler_output(
            num_scheduled_tokens, assigned_dp_ranks)

        # Setup additional required attributes
        self.runner.uses_mrope = False
        self.runner.phase_based_profiler = None
        self.runner.lora_config = None
        self.runner.mesh = MagicMock()
        self.runner.data_parallel_sharding = MagicMock()
        self.runner.data_parallel_attn_sharding = MagicMock()
        self.runner.mm_manager = MagicMock()
        self.runner.speculative_decoding_manager = MagicMock()
        self.runner.lora_utils = MagicMock()
        # self.runner.mrope_positions_cpu = np.zeros((3, 64), dtype=np.int64)

        # Execute the method
        result = self.runner._prepare_inputs(scheduler_output)
        (input_ids, positions, attention_metadata, sampling_metadata,
         logits_indices, spec_decode_metadata, logits_indices_selector,
         padded_num_reqs, req_ids_dp, padded_num_scheduled_tokens_per_dp_rank,
         tokens_indices_selector, shared_attn_metadata) = result
        # 1. Verify input_ids content
        expected_input_ids = np.zeros(16, dtype=np.int32)
        expected_input_ids[:2] = [1006, 1007]
        expected_input_ids[8:11] = [2007, 2008, 2009]
        assert np.array_equal(input_ids, expected_input_ids)

        # 2. Verify attention_metadata positions content
        expected_positions = np.zeros(16, dtype=np.int32)
        expected_positions[:2] = [5, 6]  # req1 positions
        expected_positions[8:11] = [6, 7, 8]
        assert np.array_equal(attention_metadata.input_positions,
                              expected_positions)

        # 3. Verify request_distribution content
        expected_distribution = np.array([[0, 0, 1], [0, 0, 1]]).flatten()
        np.testing.assert_array_equal(attention_metadata.request_distribution,
                                      expected_distribution)

        # 4. Verify logits_indices content
        assert len(logits_indices) == 8  # padded_num_reqs
        expected_logits = np.full(8, -1, dtype=np.int32)
        expected_logits[0] = 1  # req1 last token position (2-1)
        expected_logits[
            4] = 2  # req2 last token position (3-1) at DP rank 1 offset (4*1)
        assert np.array_equal(logits_indices, expected_logits)

        # 5. Verify logits_indices_selector
        assert len(logits_indices_selector) == 2
        assert np.array_equal(logits_indices_selector, np.array([0, 4]))

    @patch('jax.device_put', side_effect=lambda x, y: x)
    @patch('tpu_inference.runner.tpu_runner.NamedSharding')
    @patch('tpu_inference.runner.tpu_runner.runner_utils')
    @patch('tpu_inference.runner.tpu_runner.device_array',
           side_effect=lambda mesh, tensors, **kwargs: tensors)
    @patch('tpu_inference.runner.tpu_runner.TPUSupportedSamplingMetadata')
    def test_prepare_inputs_dp_passes_global_token_total(
            self, mock_sampling_metadata, mock_device_array, mock_runner_utils,
            mock_named_sharding, mock_device_put):
        """LoRA padding and batch stats get the total over all DP ranks.

        The per-rank loop in _prepare_inputs must not overwrite the global
        token count; otherwise these consumers see only the last rank's count.
        """

        def mock_get_padded_token_len(paddings_list, val):
            if val <= 1:
                return 4
            elif val <= 3:
                return 8
            else:
                return 16

        mock_runner_utils.get_padded_token_len.side_effect = mock_get_padded_token_len

        # Rank 0 gets 2 tokens, rank 1 gets 3: the global total (5) differs
        # from the last rank's count (3).
        num_scheduled_tokens = {"req1": 2, "req2": 3}
        assigned_dp_ranks = {"req1": 0, "req2": 1}

        self.runner.input_batch.num_reqs = 2
        self.runner.input_batch.req_ids = ["req1", "req2"]
        self.runner.input_batch.num_computed_tokens_cpu = np.array([5, 6])
        self.runner.input_batch.token_ids_cpu = np.zeros((8, 64),
                                                         dtype=np.int32)

        scheduler_output = self._create_mock_scheduler_output(
            num_scheduled_tokens, assigned_dp_ranks)

        self.runner.uses_mrope = False
        self.runner.phase_based_profiler = MagicMock()
        self.runner.lora_config = MagicMock()
        self.runner.mesh = MagicMock()
        self.runner.mm_manager = MagicMock()
        self.runner.speculative_decoding_manager = MagicMock()
        self.runner.lora_utils = MagicMock()

        result = self.runner._prepare_inputs(scheduler_output)
        input_ids = result[0]
        padded_total = len(input_ids)
        assert padded_total == 16

        self.runner.lora_utils.set_active_loras.assert_called_once()
        lora_args = self.runner.lora_utils.set_active_loras.call_args.args
        num_tokens_per_req, total_tokens, padded_total_tokens = lora_args
        np.testing.assert_array_equal(num_tokens_per_req, [2, 3])
        assert total_tokens == 5
        assert padded_total_tokens == padded_total

        stats_args = mock_runner_utils.get_batch_composition_stats.call_args.args
        assert stats_args[2] == 5  # total_num_scheduled_tokens
        assert stats_args[4] == padded_total

    @patch('jax.device_put', side_effect=lambda x, y: x)
    @patch('tpu_inference.runner.tpu_runner.NamedSharding')
    @patch('tpu_inference.runner.tpu_runner.runner_utils')
    @patch('tpu_inference.runner.tpu_runner.device_array',
           side_effect=lambda mesh, tensors, **kwargs: tensors)
    @patch('tpu_inference.runner.tpu_runner.TPUSupportedSamplingMetadata')
    def test_prepare_inputs_dp_verify_content_empty_rank(
            self, mock_sampling_metadata, mock_device_array, mock_runner_utils,
            mock_named_sharding, mock_device_put):
        """Test _prepare_inputs_dp with detailed content verification for empty rank case."""

        # Setup mocking
        def mock_get_padded_token_len(paddings_list, val):
            if val <= 2:
                return 4  # For request padding (max 2 requests)
            elif val <= 5:
                return 8  # For token padding
            else:
                return 16

        mock_runner_utils.get_padded_token_len.side_effect = mock_get_padded_token_len
        mock_sampling_instance = MagicMock()
        mock_sampling_metadata.from_input_batch.return_value = mock_sampling_instance
        mock_named_sharding.return_value = MagicMock()

        # Setup test data with all requests on rank 0 (empty rank 1)
        num_scheduled_tokens = {"req1": 3, "req2": 2}
        assigned_dp_ranks = {
            "req1": 0,
            "req2": 0
        }  # Both on rank 0, rank 1 empty

        self.runner.input_batch.num_reqs = 2
        self.runner.input_batch.req_ids = ["req1", "req2"]
        self.runner.input_batch.num_computed_tokens_cpu = np.array(
            [4, 6])  # Starting positions

        # Setup deterministic token sequences for verification
        self.runner.input_batch.token_ids_cpu = np.zeros((8, 64),
                                                         dtype=np.int32)
        # req1: [5001, 5002, 5003, ...] starting at position 4
        # req2: [6001, 6002, 6003, ...] starting at position 6
        for i in range(2):
            start_val = (i + 5) * 1000 + 1  # 5001, 6001
            for j in range(64):
                self.runner.input_batch.token_ids_cpu[i, j] = start_val + j

        scheduler_output = self._create_mock_scheduler_output(
            num_scheduled_tokens, assigned_dp_ranks)

        # Setup required attributes
        self.runner.uses_mrope = False
        self.runner.phase_based_profiler = None
        self.runner.lora_config = None
        self.runner.mesh = MagicMock()
        self.runner.data_parallel_sharding = MagicMock()
        self.runner.data_parallel_attn_sharding = MagicMock()
        self.runner.mm_manager = MagicMock()
        self.runner.speculative_decoding_manager = MagicMock()
        self.runner.lora_utils = MagicMock()

        # Execute the method
        result = self.runner._prepare_inputs(scheduler_output)
        (input_ids, positions, attention_metadata, sampling_metadata,
         logits_indices, spec_decode_metadata, logits_indices_selector,
         padded_num_reqs, req_ids_dp, padded_num_scheduled_tokens_per_dp_rank,
         tokens_indices_selector, shared_attn_metadata) = result

        # 1. Verify input_ids
        expected_input_ids = np.zeros(16, dtype=np.int32)
        # Rank 0
        expected_input_ids[:5] = [5005, 5006, 5007, 6007, 6008]
        # Rank 1 (positions 8-15) should remain zeros
        assert np.array_equal(input_ids, expected_input_ids)

        # 2. Verify attention_metadata
        expected_positions = np.zeros(16, dtype=np.int32)
        expected_positions[:3] = [4, 5, 6]  # req1 positions: 4 + [0, 1, 2]
        expected_positions[3:5] = [6, 7]  # req2 positions: 6 + [0, 1]
        # Rank 1 positions (8-15) remain zeros
        assert np.array_equal(attention_metadata.input_positions,
                              expected_positions)

        # 3. Verify request_distribution
        expected_distribution = np.array([[0, 0, 2], [0, 0, 0]]).flatten()
        np.testing.assert_array_equal(attention_metadata.request_distribution,
                                      expected_distribution)

        # 4. Verify logits_indices
        assert len(
            logits_indices) == 8  # padded_num_reqs (8 in this case, not 16)
        # Rank 0: req1 ends at pos 2, req2 ends at pos 4
        # Rank 1: empty, so -1 padding
        expected_logits = np.full(8, -1, dtype=np.int32)
        expected_logits[0] = 2  # req1 ends at position 2 (3-1)
        expected_logits[1] = 4  # req2 ends at position 4 (5-1)
        assert np.array_equal(logits_indices, expected_logits)

        # 5. Verify logits_indices_selector
        assert len(logits_indices_selector) == 2
        expected_selector = np.array([0, 1])
        np.testing.assert_array_equal(logits_indices_selector,
                                      expected_selector)

    @patch('jax.device_put', side_effect=lambda x, y: x)
    @patch('tpu_inference.runner.tpu_runner.NamedSharding')
    @patch('tpu_inference.runner.tpu_runner.runner_utils')
    @patch('tpu_inference.runner.tpu_runner.device_array',
           side_effect=lambda mesh, tensors, **kwargs: tensors)
    @patch('tpu_inference.runner.tpu_runner.TPUSupportedSamplingMetadata')
    def test_prepare_inputs_dp_with_decode_requests(
            self, mock_sampling_metadata, mock_device_array, mock_runner_utils,
            mock_named_sharding, mock_device_put):
        """Test _prepare_inputs_dp with decode requests (1 token each) to verify request_distribution."""

        # Setup mocking
        def mock_get_padded_token_len(paddings_list, val):
            if val <= 2:
                return 4  # For request padding
            elif val <= 4:
                return 8  # For token padding
            else:
                return 16

        mock_runner_utils.get_padded_token_len.side_effect = mock_get_padded_token_len
        mock_sampling_instance = MagicMock()
        mock_sampling_metadata.from_input_batch.return_value = mock_sampling_instance
        mock_named_sharding.return_value = MagicMock()

        # Setup test data with decode requests (1 token) and prefill requests (>1 token)
        # req1: decode (1 token), req2: decode (1 token), req3: prefill (3 tokens), req4: decode (1 token)
        num_scheduled_tokens = {"req1": 1, "req2": 1, "req3": 3, "req4": 1}
        assigned_dp_ranks = {"req1": 0, "req2": 0, "req3": 1, "req4": 1}

        self.runner.input_batch.num_reqs = 4
        self.runner.input_batch.req_ids = ["req1", "req2", "req3", "req4"]
        self.runner.input_batch.num_computed_tokens_cpu = np.array(
            [5, 6, 7, 8])
        self.runner.input_batch.token_ids_cpu = np.zeros((8, 64),
                                                         dtype=np.int32)

        scheduler_output = self._create_mock_scheduler_output(
            num_scheduled_tokens, assigned_dp_ranks)

        # Setup required attributes
        self.runner.uses_mrope = False
        self.runner.phase_based_profiler = None
        self.runner.lora_config = None
        self.runner.mesh = MagicMock()
        self.runner.data_parallel_sharding = MagicMock()
        self.runner.data_parallel_attn_sharding = MagicMock()
        self.runner.mm_manager = MagicMock()
        self.runner.speculative_decoding_manager = MagicMock()
        self.runner.lora_utils = MagicMock()

        # Execute the method
        result = self.runner._prepare_inputs(scheduler_output)
        (input_ids, positions, attention_metadata, sampling_metadata,
         logits_indices, spec_decode_metadata, logits_indices_selector,
         padded_num_reqs, req_ids_dp, padded_num_scheduled_tokens_per_dp_rank,
         tokens_indices_selector, shared_attn_metadata) = result

        # Verify request_distribution
        # DP rank 0: req1 (decode), req2 (decode) -> [2, 2, 2]
        # DP rank 1: req3 (prefill), req4 (decode) -> [1, 1, 2]
        expected_distribution = np.array([[2, 2, 2], [1, 1, 2]]).flatten()
        np.testing.assert_array_equal(attention_metadata.request_distribution,
                                      expected_distribution)

    @patch('jax.device_put', side_effect=lambda x, y: x)
    @patch('tpu_inference.runner.tpu_runner.NamedSharding')
    @patch('tpu_inference.runner.tpu_runner.runner_utils')
    @patch('tpu_inference.runner.tpu_runner.device_array',
           side_effect=lambda mesh, tensors, **kwargs: tensors)
    @patch('tpu_inference.runner.tpu_runner.TPUSupportedSamplingMetadata')
    def test_prepare_inputs_dp_all_decode_requests(
            self, mock_sampling_metadata, mock_device_array, mock_runner_utils,
            mock_named_sharding, mock_device_put):
        """Test _prepare_inputs_dp with all decode requests."""

        # Setup mocking
        def mock_get_padded_token_len(paddings_list, val):
            if val <= 2:
                return 4
            elif val <= 4:
                return 8
            else:
                return 16

        mock_runner_utils.get_padded_token_len.side_effect = mock_get_padded_token_len
        mock_sampling_instance = MagicMock()
        mock_sampling_metadata.from_input_batch.return_value = mock_sampling_instance
        mock_named_sharding.return_value = MagicMock()

        # All requests are decode (1 token each)
        num_scheduled_tokens = {"req1": 1, "req2": 1}
        assigned_dp_ranks = {"req1": 0, "req2": 1}

        self.runner.input_batch.num_reqs = 2
        self.runner.input_batch.req_ids = ["req1", "req2"]
        self.runner.input_batch.num_computed_tokens_cpu = np.array([5, 6])
        self.runner.input_batch.token_ids_cpu = np.zeros((8, 64),
                                                         dtype=np.int32)

        scheduler_output = self._create_mock_scheduler_output(
            num_scheduled_tokens, assigned_dp_ranks)

        # Setup required attributes
        self.runner.uses_mrope = False
        self.runner.phase_based_profiler = None
        self.runner.lora_config = None
        self.runner.mesh = MagicMock()
        self.runner.data_parallel_sharding = MagicMock()
        self.runner.data_parallel_attn_sharding = MagicMock()
        self.runner.mm_manager = MagicMock()
        self.runner.speculative_decoding_manager = MagicMock()
        self.runner.lora_utils = MagicMock()

        # Execute the method
        result = self.runner._prepare_inputs(scheduler_output)
        (input_ids, positions, attention_metadata, sampling_metadata,
         logits_indices, spec_decode_metadata, logits_indices_selector,
         padded_num_reqs, req_ids_dp, padded_num_scheduled_tokens_per_dp_rank,
         tokens_indices_selector, shared_attn_metadata) = result

        # Verify request_distribution
        # Both ranks have only decode requests
        # DP rank 0: req1 (decode) -> [1, 1, 1]
        # DP rank 1: req2 (decode) -> [1, 1, 1]
        expected_distribution = np.array([[1, 1, 1], [1, 1, 1]]).flatten()
        np.testing.assert_array_equal(attention_metadata.request_distribution,
                                      expected_distribution)

    @patch('jax.device_put', side_effect=lambda x, y: x)
    @patch('tpu_inference.runner.tpu_runner.NamedSharding')
    @patch('tpu_inference.runner.tpu_runner.runner_utils')
    @patch('tpu_inference.runner.tpu_runner.device_array',
           side_effect=lambda mesh, tensors, **kwargs: tensors)
    @patch('tpu_inference.runner.tpu_runner.TPUSupportedSamplingMetadata')
    def test_prepare_async_token_substitution_indices_dp(
            self, mock_sampling_metadata, mock_device_array, mock_runner_utils,
            mock_named_sharding, mock_device_put):

        # Setup test data
        req_ids_dp = {0: ["req1", "req2"], 1: ["req3"]}
        scheduled_tokens_per_dp_rank = {0: [1, 2], 1: [1]}
        padded_num_scheduled_tokens_per_dp_rank = 8
        dp_size = 2

        # Setup _pre_async_results with placeholder mapping
        self.runner._pre_async_results = MagicMock()
        self.runner._pre_async_results.placeholder_req_id_to_index = {
            "req1": 0,
            "req3": 2
        }  # req2 is not a placeholder

        # Call the method
        result = self.runner._prepare_async_token_substitution_indices(
            req_ids_dp, scheduled_tokens_per_dp_rank,
            padded_num_scheduled_tokens_per_dp_rank, dp_size)

        (token_in_tpu_cur_input_indices_dp,
         token_in_tpu_pre_next_tokens_indices_dp) = result

        # Verify DP rank 0
        # req1: token_offset=0, acc_cur_len starts at 0, after 1 tokens: 1, so last token at 0
        # req2: not a placeholder, should be skipped
        assert token_in_tpu_cur_input_indices_dp[0] == [0]
        assert token_in_tpu_pre_next_tokens_indices_dp[0] == [0]

        # Verify DP rank 1
        # req3: token_offset=8, acc_cur_len starts at 8, after 1 tokens: 9, so last token at 8
        assert token_in_tpu_cur_input_indices_dp[1] == [8]
        assert token_in_tpu_pre_next_tokens_indices_dp[1] == [2]

    @patch('jax.device_put', side_effect=lambda x, y: x)
    @patch('tpu_inference.runner.tpu_runner.NamedSharding')
    @patch('tpu_inference.runner.tpu_runner.runner_utils')
    @patch('tpu_inference.runner.tpu_runner.device_array',
           side_effect=lambda mesh, tensors, **kwargs: tensors)
    @patch('tpu_inference.runner.tpu_runner.TPUSupportedSamplingMetadata')
    def test_prepare_async_token_substitution_indices_dp_no_placeholders(
            self, mock_sampling_metadata, mock_device_array, mock_runner_utils,
            mock_named_sharding, mock_device_put):
        """Test when no requests are placeholders."""

        req_ids_dp = {0: ["req1", "req2"], 1: ["req3"]}
        scheduled_tokens_per_dp_rank = {0: [1, 2], 1: [1]}
        padded_num_scheduled_tokens_per_dp_rank = 8
        dp_size = 2

        # No placeholders
        self.runner._pre_async_results = MagicMock()
        self.runner._pre_async_results.placeholder_req_id_to_index = {}

        result = self.runner._prepare_async_token_substitution_indices(
            req_ids_dp, scheduled_tokens_per_dp_rank,
            padded_num_scheduled_tokens_per_dp_rank, dp_size)

        (token_in_tpu_cur_input_indices_dp,
         token_in_tpu_pre_next_tokens_indices_dp) = result

        # All lists should be empty since no placeholders
        assert token_in_tpu_cur_input_indices_dp[0] == []
        assert token_in_tpu_pre_next_tokens_indices_dp[0] == []
        assert token_in_tpu_cur_input_indices_dp[1] == []
        assert token_in_tpu_pre_next_tokens_indices_dp[1] == []

    def test_apply_async_token_substitution_empty_indices(self):
        """Test _apply_async_token_substitution with empty indices (line 1025)."""

        # Bind the actual method
        self.runner._apply_async_token_substitution = TPUModelRunner._apply_async_token_substitution.__get__(
            self.runner)

        input_ids = np.array([1, 2, 3, 4, 5])
        next_tokens_in_tpu = np.array([10, 20, 30])
        token_in_tpu_cur_input_indices = np.array([])
        token_in_tpu_pre_next_tokens_indices = np.array([])

        # Setup _pre_async_results
        self.runner._pre_async_results = MagicMock()
        self.runner._pre_async_results.next_tokens = next_tokens_in_tpu
        self.runner.mesh = MagicMock()

        result = self.runner._apply_async_token_substitution(
            input_ids, next_tokens_in_tpu, token_in_tpu_cur_input_indices,
            token_in_tpu_pre_next_tokens_indices)

        # Should return input_ids unchanged
        np.testing.assert_array_equal(result, input_ids)

    @patch('jax.lax.with_sharding_constraint',
           side_effect=lambda x, *args, **kwargs: x)
    @patch('tpu_inference.runner.tpu_runner.device_array',
           side_effect=lambda mesh, tensors, **kwargs: tensors)
    def test_apply_async_token_substitution_with_padding(
            self, mock_device_array, mock_with_sharding_constraint):
        """Test _apply_async_token_substitution with padding."""

        # Bind the actual method
        self.runner._apply_async_token_substitution = TPUModelRunner._apply_async_token_substitution.__get__(
            self.runner)

        input_ids = np.array([1, 2, 3, 4, 5, 6, 7, 8])
        next_tokens_in_tpu = np.array([100, 200, 300])
        # Substitute positions 2 and 5
        token_in_tpu_cur_input_indices = np.array([2, 5])
        token_in_tpu_pre_next_tokens_indices = np.array([0, 1])

        # Setup _pre_async_results
        self.runner._pre_async_results = MagicMock()
        self.runner._pre_async_results.next_tokens = next_tokens_in_tpu
        self.runner.mesh = MagicMock()
        self.runner.maybe_forbid_compile = nullcontext()

        # Mock the substitute function to verify it's called correctly
        mock_substitute_fn = MagicMock(
            return_value=np.array([1, 2, 100, 4, 5, 200, 7, 8]))
        self.runner._substitute_placeholder_token_fn = mock_substitute_fn

        _ = self.runner._apply_async_token_substitution(
            input_ids, next_tokens_in_tpu, token_in_tpu_cur_input_indices,
            token_in_tpu_pre_next_tokens_indices)

        # Verify the substitute function was called
        mock_substitute_fn.assert_called_once()
        call_args = mock_substitute_fn.call_args[0]

        # Verify input_ids
        np.testing.assert_array_equal(call_args[0], input_ids)

        # Verify padded indices length matches input_ids length
        assert len(call_args[1]) == len(input_ids)
        assert len(call_args[2]) == len(input_ids)

        # Verify placeholder_num
        assert call_args[4] == 2  # Number of actual substitutions

    @patch('tpu_inference.runner.tpu_runner.NamedSharding')
    @patch('jax.lax.with_sharding_constraint',
           side_effect=lambda x, *args, **kwargs: x)
    @patch('tpu_inference.runner.tpu_runner.device_array')
    def test_apply_async_token_substitution_sharding(
            self, mock_device_array, mock_with_sharding_constraint,
            mock_named_sharding):
        """Test that _apply_async_token_substitution uses correct sharding for device_array."""

        # Bind the actual method
        self.runner._apply_async_token_substitution = TPUModelRunner._apply_async_token_substitution.__get__(
            self.runner)

        input_ids = np.array([1, 2, 3, 4, 5, 6, 7, 8])
        next_tokens_in_tpu = np.array([100, 200, 300])
        token_in_tpu_cur_input_indices = np.array([2, 5])
        token_in_tpu_pre_next_tokens_indices = np.array([0, 1])

        # Mock the device_array calls to return their inputs
        def device_array_side_effect(mesh, tensor, sharding=None):
            return tensor

        mock_device_array.side_effect = device_array_side_effect

        # Setup _pre_async_results
        self.runner._pre_async_results = MagicMock()
        self.runner._pre_async_results.next_tokens = next_tokens_in_tpu

        # Use a non-mock class name for mesh so NamedSharding is instantiated
        class RealMeshStub:
            pass

        fake_mesh = RealMeshStub()
        self.runner.mesh = fake_mesh
        self.runner.maybe_forbid_compile = nullcontext()

        # Mock the substitute function
        mock_substitute_fn = MagicMock(
            return_value=np.array([1, 2, 100, 4, 5, 200, 7, 8]))
        self.runner._substitute_placeholder_token_fn = mock_substitute_fn

        # 1. Test Non-Speculative path (self.speculative_config is None)
        self.runner.speculative_config = None
        mock_named_sharding.return_value = "non_spec_sharding"

        _ = self.runner._apply_async_token_substitution(
            input_ids, next_tokens_in_tpu, token_in_tpu_cur_input_indices,
            token_in_tpu_pre_next_tokens_indices)

        # Verify device_array was called on next_tokens_in_tpu with correct non-speculative sharding
        found_call = False
        for args, kwargs in mock_device_array.call_args_list:
            if len(args) >= 2 and np.array_equal(
                    args[1], next_tokens_in_tpu) and kwargs.get(
                        'sharding') == "non_spec_sharding":
                found_call = True
                break
        assert found_call, "Could not find expected device_array call in non-speculative path"

        # 2. Test Speculative path (self.speculative_config is not None)
        self.runner.speculative_config = MagicMock()
        mock_device_array.reset_mock()
        mock_named_sharding.return_value = "spec_sharding"

        _ = self.runner._apply_async_token_substitution(
            input_ids, next_tokens_in_tpu, token_in_tpu_cur_input_indices,
            token_in_tpu_pre_next_tokens_indices)

        # Verify device_array was called on next_tokens_in_tpu with correct speculative sharding
        found_call = False
        for args, kwargs in mock_device_array.call_args_list:
            if len(args) >= 2 and np.array_equal(
                    args[1], next_tokens_in_tpu) and kwargs.get(
                        'sharding') == "spec_sharding":
                found_call = True
                break
        assert found_call, "Could not find expected device_array call in speculative path"

    @patch('jax.device_put', side_effect=lambda x, y: x)
    @patch('tpu_inference.runner.tpu_runner.NamedSharding')
    @patch('tpu_inference.runner.tpu_runner.runner_utils')
    @patch('tpu_inference.runner.tpu_runner.device_array',
           side_effect=lambda mesh, tensors, **kwargs: tensors)
    @patch('tpu_inference.runner.tpu_runner.TPUSupportedSamplingMetadata')
    def test_prepare_inputs_dp_with_async_scheduling(
            self, mock_sampling_metadata, mock_device_array, mock_runner_utils,
            mock_named_sharding, mock_device_put):

        # Setup mocking
        def mock_get_padded_token_len(paddings_list, val):
            if val <= 2:
                return 4
            elif val <= 5:
                return 8
            else:
                return 16

        mock_runner_utils.get_padded_token_len.side_effect = mock_get_padded_token_len
        mock_sampling_instance = MagicMock()
        mock_sampling_metadata.from_input_batch.return_value = mock_sampling_instance
        mock_named_sharding.return_value = MagicMock()

        # Setup test data
        num_scheduled_tokens = {"req1": 3, "req2": 2}
        assigned_dp_ranks = {"req1": 0, "req2": 1}

        self.runner.input_batch.num_reqs = 2
        self.runner.input_batch.req_ids = ["req1", "req2"]
        self.runner.input_batch.num_computed_tokens_cpu = np.array([4, 6])
        self.runner.input_batch.token_ids_cpu = np.zeros((8, 64),
                                                         dtype=np.int32)

        scheduler_output = self._create_mock_scheduler_output(
            num_scheduled_tokens, assigned_dp_ranks)

        # Enable async scheduling
        self.runner.scheduler_config.async_scheduling = True
        self.runner._pre_async_results = MagicMock()
        self.runner._pre_async_results.placeholder_req_id_to_index = {
            "req1": 0
        }
        self.runner._pre_async_results.next_tokens = np.array([100])

        # Setup required attributes
        self.runner.uses_mrope = False
        self.runner.phase_based_profiler = None
        self.runner.lora_config = None
        self.runner.mesh = MagicMock()
        self.runner.data_parallel_sharding = MagicMock()
        self.runner.data_parallel_attn_sharding = MagicMock()
        self.runner.mm_manager = MagicMock()
        self.runner.speculative_decoding_manager = MagicMock()
        self.runner.lora_utils = MagicMock()

        # Mock the token substitution preparation
        mock_prepare_async = MagicMock(return_value=({
            0: [2],
            1: []
        }, {
            0: [0],
            1: []
        }))
        self.runner._prepare_async_token_substitution_indices = mock_prepare_async

        # Execute the method
        _ = self.runner._prepare_inputs(scheduler_output)

        # Verify async token substitution was called
        mock_prepare_async.assert_called_once()

    @patch('jax.device_put', side_effect=lambda x, y: x)
    @patch('tpu_inference.runner.tpu_runner.NamedSharding')
    @patch('tpu_inference.runner.tpu_runner.runner_utils')
    @patch('tpu_inference.runner.tpu_runner.device_array',
           side_effect=lambda mesh, tensors, **kwargs: tensors)
    @patch('tpu_inference.runner.tpu_runner.TPUSupportedSamplingMetadata')
    def test_prepare_inputs_dp_async_token_substitution_application(
            self, mock_sampling_metadata, mock_device_array, mock_runner_utils,
            mock_named_sharding, mock_device_put):
        """Test async token substitution application in DP mode."""

        # Setup mocking
        def mock_get_padded_token_len(paddings_list, val):
            if val <= 2:
                return 4
            elif val <= 5:
                return 8
            else:
                return 16

        mock_runner_utils.get_padded_token_len.side_effect = mock_get_padded_token_len
        mock_sampling_instance = MagicMock()
        mock_sampling_metadata.from_input_batch.return_value = mock_sampling_instance
        mock_named_sharding.return_value = MagicMock()

        # Setup test data
        num_scheduled_tokens = {"req1": 1, "req2": 1}
        assigned_dp_ranks = {"req1": 0, "req2": 1}

        self.runner.input_batch.num_reqs = 2
        self.runner.input_batch.req_ids = ["req1", "req2"]
        self.runner.input_batch.num_computed_tokens_cpu = np.array([4, 6])
        self.runner.input_batch.num_prompt_tokens = np.array(
            [4, 6])  # Make them decode (not prefill)
        self.runner.input_batch.token_ids_cpu = np.zeros((8, 64),
                                                         dtype=np.int32)

        scheduler_output = self._create_mock_scheduler_output(
            num_scheduled_tokens, assigned_dp_ranks)

        # Enable async scheduling with placeholders
        self.runner.scheduler_config.async_scheduling = True
        self.runner._pre_async_results = MagicMock()
        self.runner._pre_async_results.placeholder_req_id_to_index = {
            "req1": 0,
            "req2": 1
        }
        self.runner._pre_async_results.next_tokens = np.array([100, 200])

        # Setup required attributes
        self.runner.uses_mrope = False
        self.runner.phase_based_profiler = None
        self.runner.lora_config = None
        self.runner.mesh = MagicMock()
        self.runner.data_parallel_sharding = MagicMock()
        self.runner.data_parallel_attn_sharding = MagicMock()
        self.runner.mm_manager = MagicMock()
        self.runner.speculative_decoding_manager = MagicMock()
        self.runner.lora_utils = MagicMock()

        # Mock the async token substitution application
        mock_apply_async = MagicMock(
            return_value=np.array([1, 2, 100, 4, 5, 200, 7, 8]))
        self.runner._apply_async_token_substitution = mock_apply_async

        # Execute the method
        _ = self.runner._prepare_inputs(scheduler_output)

        # Verify _apply_async_token_substitution was called
        mock_apply_async.assert_called_once()
        call_args = mock_apply_async.call_args[0]

        # Verify indices were concatenated from both DP ranks.
        token_in_tpu_cur_input_indices = call_args[2]
        token_in_tpu_pre_next_tokens_indices = call_args[3]

        # Should have indices from both ranks
        assert len(token_in_tpu_cur_input_indices) == 2
        assert len(token_in_tpu_pre_next_tokens_indices) == 2


class TestTPUJaxRunnerPadding:

    def setup_method(self):
        self.runner = MagicMock()
        self.runner.input_batch.max_decode_tokens = 1
        self.runner.dp_size = 2
        self.runner.num_tokens_paddings = [16, 32, 64]
        self.runner.num_tokens_paddings_per_dp = [8, 16, 32]
        self.runner.dtype = "bfloat16"
        self.runner.mesh = MagicMock()
        self.runner.model_config = MagicMock()
        self.runner.model_config.get_hidden_size.return_value = 128

        # Bind the actual methods to our mock
        from tpu_inference.runner.tpu_runner import TPUModelRunner
        self.runner._get_padded_total_tokens = TPUModelRunner._get_padded_total_tokens.__get__(
            self.runner)
        self.runner.get_intermediate_tensor_spec = TPUModelRunner.get_intermediate_tensor_spec.__get__(
            self.runner)

    def test_get_padded_total_tokens_even_dp(self):
        """Test padding calculation with even distribution."""
        mock_output = MagicMock()
        mock_output.total_num_scheduled_tokens = 12  # 6 per rank
        mock_output.max_num_scheduled_tokens_per_dp_rank = 6

        # max 6 -> next bucket in [8, 16, 32] is 8.
        # global = 8 * 2 = 16.
        padded = self.runner._get_padded_total_tokens(mock_output)
        assert padded == 16

    def test_get_padded_total_tokens_skewed_dp(self):
        """Test padding calculation with skewed distribution."""
        mock_output = MagicMock()
        mock_output.total_num_scheduled_tokens = 12  # e.g., 12 on rank 0, 0 on rank 1
        mock_output.max_num_scheduled_tokens_per_dp_rank = 12

        # max 12 -> next bucket in [8, 16, 32] is 16.
        # global = 16 * 2 = 32.
        padded = self.runner._get_padded_total_tokens(mock_output)
        assert padded == 32

    def test_get_padded_total_tokens_no_dp(self):
        """Test padding calculation with dp_size=1."""
        self.runner.dp_size = 1
        self.runner.num_tokens_paddings_per_dp = [16, 32, 64]

        # Use a spec to ensure getattr fallback works correctly
        from vllm.v1.core.sched.output import SchedulerOutput
        mock_output = MagicMock(spec=SchedulerOutput)
        mock_output.total_num_scheduled_tokens = 20

        # max 20 -> next bucket in [16, 32, 64] is 32.
        # global = 32 * 1 = 32.
        padded = self.runner._get_padded_total_tokens(mock_output)
        assert padded == 32

    def test_get_intermediate_tensor_spec(self):
        """Test that get_intermediate_tensor_spec returns correct shape."""
        mock_output = MagicMock()
        mock_output.total_num_scheduled_tokens = 12
        mock_output.max_num_scheduled_tokens_per_dp_rank = 6

        # Create a mock for ShapeDtypeStruct to avoid JAX validation
        mock_spec_instance = MagicMock()
        mock_spec_instance.shape = (16, 128)
        mock_spec_instance.dtype = 'float32'
        mock_spec_instance.sharding = 'mock_sharding'

        with patch('tpu_inference.runner.tpu_runner.to_jax_dtype',
                   return_value='float32'), \
             patch('tpu_inference.runner.tpu_runner.NamedSharding', return_value='mock_sharding'), \
             patch('tpu_inference.runner.tpu_runner.PartitionSpec', return_value='mock_spec'), \
             patch('jax.ShapeDtypeStruct', return_value=mock_spec_instance):

            spec_dict = self.runner.get_intermediate_tensor_spec(mock_output)

            assert "hidden_states" in spec_dict
            spec = spec_dict["hidden_states"]
            assert spec.shape == (16, 128)
            assert spec.dtype == 'float32'
            assert spec.sharding == 'mock_sharding'


class TestSamplingMetadataPassthrough:

    @patch('jax.set_mesh')
    def test_sample_tokens_passes_sampling_metadata_from_state(
            self, mock_set_mesh):
        """sample_tokens() should pass execute_model_state.sampling_metadata to _sample_from_logits."""
        mock_set_mesh.return_value.__enter__ = MagicMock(return_value=None)
        mock_set_mesh.return_value.__exit__ = MagicMock(return_value=False)
        runner = MagicMock()
        runner.input_batch.max_decode_tokens = 1
        mock_sampling_metadata = MagicMock()
        # Set the specific field we want to trace; other fields are auto-mocked.
        runner.execute_model_state.sampling_metadata = mock_sampling_metadata
        runner._sample_from_logits = MagicMock(return_value=MagicMock())
        runner._continue_decode_output = None

        TPUModelRunner.sample_tokens(runner, grammar_output=None)

        runner._sample_from_logits.assert_called_once()
        # Signature: _sample_from_logits(scheduler_output, attn_metadata,
        #                                 sampling_metadata, input_ids, ...)
        assert runner._sample_from_logits.call_args.args[
            2] is mock_sampling_metadata

    @patch('jax.device_put', side_effect=lambda x, y: x)
    @patch('tpu_inference.runner.tpu_runner.NamedSharding')
    @patch('tpu_inference.runner.tpu_runner.runner_utils')
    @patch('tpu_inference.runner.tpu_runner.device_array',
           side_effect=lambda mesh, tensors, **kwargs: tensors)
    @patch('tpu_inference.runner.tpu_runner.TPUSupportedSamplingMetadata')
    def test_prepare_inputs_dp_uses_attn_data_sharding_for_sampling_metadata(
            self, mock_sampling_metadata, mock_device_array, mock_runner_utils,
            mock_named_sharding, mock_device_put):
        """_prepare_inputs_dp() should use ATTN_DATA sharding for TPUSupportedSamplingMetadata."""
        from jax.sharding import PartitionSpec

        from tpu_inference.layers.common.sharding import ShardingAxisName

        runner = MagicMock()
        runner.input_batch.max_decode_tokens = 1
        runner.dp_size = 2
        runner.vllm_config.sharding_config.prefill_cp_size = 1
        runner.pcp_preprocessor = None
        runner.max_num_reqs = 8
        runner.attn_max_num_seqs = 8
        runner.max_num_blocks_per_req = 8
        runner.speculative_config = None
        runner.input_batch.num_reqs = 2
        runner.input_batch.req_ids = ["req1", "req2"]
        runner.input_batch.req_id_to_index = {"req1": 0, "req2": 1}
        runner.input_batch.num_computed_tokens_cpu = np.array([5, 6])
        runner.input_batch.token_ids_cpu = np.zeros((8, 64), dtype=np.int32)
        mock_block_table = MagicMock()
        mock_block_table.max_num_blocks_per_req = 8
        mock_block_table.get_cpu_tensor.return_value = np.arange(32).reshape(
            4, 8)
        runner.positions_cpu = np.zeros(64, dtype=np.int32)
        runner.input_batch.block_table = [mock_block_table]
        runner.arange_cpu = np.arange(64, dtype=np.int64)

        from tpu_inference.utils import DeviceBuffer
        runner.device_buffer = DeviceBuffer(initial_capacity=1024 * 1024)
        runner.num_tokens_paddings_per_dp = [8, 16, 32]
        runner.num_reqs_paddings_per_dp = [4, 8]
        runner.uses_mrope = False
        runner.phase_based_profiler = None
        runner.lora_config = None
        runner.scheduler_config.async_scheduling = False
        runner._pre_async_results = None
        mock_kv_cache_config = MagicMock()
        mock_kv_cache_config.kv_cache_groups = [MagicMock()]
        mock_kv_cache_config.has_mamba_layers = False
        runner.kv_cache_config = mock_kv_cache_config
        runner._prepare_input_metadata = TPUModelRunner._prepare_input_metadata.__get__(
            runner)
        runner._prepare_async_token_substitution_indices = TPUModelRunner._prepare_async_token_substitution_indices.__get__(
            runner)

        mock_runner_utils.get_padded_token_len.side_effect = lambda paddings, val: 8
        mock_sampling_metadata.from_input_batch.return_value = MagicMock()
        mock_named_sharding.return_value = MagicMock()

        scheduler_output = MagicMock()
        scheduler_output.num_scheduled_tokens = {"req1": 3, "req2": 2}
        scheduler_output.assigned_dp_rank = {"req1": 0, "req2": 1}
        scheduler_output.total_num_scheduled_tokens = 5
        scheduler_output.scheduled_spec_decode_tokens = {}

        TPUModelRunner._prepare_inputs(runner, scheduler_output)

        # Verify from_input_batch was called exactly once with the ATTN_DATA sharding
        mock_sampling_metadata.from_input_batch.assert_called_once()
        sharding_arg = mock_sampling_metadata.from_input_batch.call_args.kwargs.get(
            'sharding')
        assert sharding_arg is mock_named_sharding.return_value, (
            "from_input_batch should receive the data_parallel_attn_sharding instance"
        )

        # Verify NamedSharding was called with ATTN_DATA PartitionSpec.
        call_partition_specs = [
            call.args[1] for call in mock_named_sharding.call_args_list
            if len(call.args) > 1
        ]
        assert PartitionSpec(
            ShardingAxisName.ATTN_DATA) in call_partition_specs, (
                "NamedSharding must be called with ATTN_DATA PartitionSpec")

    @patch('tpu_inference.runner.tpu_runner.TPUSupportedSamplingMetadata')
    @patch('tpu_inference.runner.tpu_runner.sample')
    @patch('tpu_inference.runner.tpu_runner.runner_utils')
    @patch('jax.device_get', return_value=np.zeros(8, dtype=np.int32))
    def test_sample_from_logits_does_not_call_from_input_batch(
            self, mock_jax_device_get, mock_runner_utils, mock_sample,
            mock_sampling_metadata):
        """_sample_from_logits() should use its tpu_sampling_metadata argument, not create one internally."""
        runner = MagicMock()
        runner.input_batch.max_decode_tokens = 1
        runner.input_batch.num_reqs = 0  # empty batch keeps the loop trivial
        runner.speculative_config = None
        runner.scheduler_config.async_scheduling = False

        mock_tpu_sampling_metadata = MagicMock()
        mock_tpu_sampling_metadata.do_sampling = False
        mock_tpu_sampling_metadata.logprobs = False

        mock_runner_utils.get_padded_num_reqs_with_upper_limit.return_value = 8
        mock_sample.return_value = np.zeros(8, dtype=np.int32)

        try:
            TPUModelRunner._sample_from_logits(
                runner,
                MagicMock(),  # scheduler_output
                MagicMock(),  # attn_metadata
                mock_tpu_sampling_metadata,
                None,  # input_ids
                MagicMock(),  # hidden_states
                MagicMock(),  # logits
                None,  # aux_hidden_states
                None,  # spec_decode_metadata
                None,  # kv_connector_output
                padded_num_reqs=8,
            )
        except Exception:
            pass  # only care that from_input_batch was never called

        mock_sampling_metadata.from_input_batch.assert_not_called()

    @pytest.mark.parametrize("shard_sampled_tokens", [True, False])
    @patch('tpu_inference.runner.tpu_runner.sample')
    @patch('tpu_inference.runner.tpu_runner.runner_utils')
    @patch('jax.device_get', return_value=np.zeros(8, dtype=np.int32))
    def test_sample_from_logits_passes_shard_sampled_tokens(
            self, mock_jax_device_get, mock_runner_utils, mock_sample,
            shard_sampled_tokens):
        """Serving passes sample() the token layout warmup compiled."""
        runner = MagicMock()
        runner.input_batch.max_decode_tokens = 1
        runner.input_batch.num_reqs = 0
        runner.shard_sampled_tokens = shard_sampled_tokens
        mock_runner_utils.get_padded_num_reqs_with_upper_limit.return_value = 8
        mock_sample.return_value = (np.zeros(8, dtype=np.int32), None)
        tpu_sampling_metadata = MagicMock(do_sampling=False, logprobs=False)

        try:
            TPUModelRunner._sample_from_logits(
                runner,
                MagicMock(),  # scheduler_output
                MagicMock(),  # attn_metadata
                tpu_sampling_metadata,
                None,  # input_ids
                MagicMock(),  # hidden_states
                MagicMock(),  # logits
                None,  # aux_hidden_states
                None,  # spec_decode_metadata
                None,  # kv_connector_output
                padded_num_reqs=8,
            )
        except Exception:
            pass  # only the sample() call matters here

        mock_sample.assert_called_once()
        assert (mock_sample.call_args.kwargs["shard_tokens"]
                is shard_sampled_tokens)

    @patch('tpu_inference.runner.tpu_runner.sample')
    @patch('tpu_inference.runner.tpu_runner.runner_utils')
    def test_sample_from_logits_spec_decode_bonus_passes_shard_sampled_tokens(
            self, mock_runner_utils, mock_sample):
        """The spec-decode bonus sample() passes the layout explicitly too, so
        it reuses the executable warmup compiled with the same kwargs."""
        runner = MagicMock()
        runner.shard_sampled_tokens = False
        mock_sample.return_value = (MagicMock(), None)
        tpu_sampling_metadata = MagicMock(do_sampling=False, logprobs=False)

        try:
            TPUModelRunner._sample_from_logits(
                runner,
                MagicMock(),  # scheduler_output
                MagicMock(),  # attn_metadata
                tpu_sampling_metadata,
                MagicMock(),  # input_ids
                MagicMock(),  # hidden_states
                MagicMock(),  # logits
                None,  # aux_hidden_states
                MagicMock(),  # spec_decode_metadata
                None,  # kv_connector_output
                padded_num_reqs=8,
            )
        except Exception:
            pass  # only the bonus sample() call matters here

        assert mock_sample.call_args_list, "bonus sample() was not called"
        assert mock_sample.call_args_list[0].kwargs["shard_tokens"] is False


if __name__ == "__main__":
    pytest.main([__file__])
