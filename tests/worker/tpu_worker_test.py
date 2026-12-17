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
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from vllm.config import ModelConfig
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import DraftTokenIds

# The class we are testing
from tpu_inference.worker.tpu_worker import PPConfig, TPUWorker


@pytest.fixture
def mock_vllm_config():
    """
    Provides a mock VllmConfig object for tests.
    This version builds the mock explicitly to avoid spec-related AttributeErrors.
    """
    # Create mocks for the nested config objects first
    mock_cache_conf = MagicMock()
    mock_cache_conf.gpu_memory_utilization = 0.9
    mock_cache_conf.resolved_gpu_memory_utilization = 0.9
    mock_cache_conf.num_gpu_blocks = 0
    mock_cache_conf.num_cpu_blocks = 0

    mock_parallel_conf = MagicMock()
    # init_device() initializes vLLM's world group under this config, which
    # reads the distributed timeouts; MagicMock values are not timedeltas.
    mock_parallel_conf.distributed_timeout_seconds = None
    mock_parallel_conf.effective_cpu_distributed_timeout = None
    mock_parallel_conf.tensor_parallel_size = 2
    mock_parallel_conf.data_parallel_size = 1
    mock_parallel_conf.pipeline_parallel_size = 1
    mock_parallel_conf.nnodes = 1
    mock_parallel_conf.nnodes_within_dp = 1
    mock_parallel_conf.enable_elastic_ep = False

    mock_additional_config = {}

    # Create the main config mock and attach the others without a top-level spec
    config = MagicMock()
    config.model_config = ModelConfig(model="Qwen/Qwen3-0.6B")
    config.cache_config = mock_cache_conf
    config.parallel_config = mock_parallel_conf
    config.additional_config = mock_additional_config

    config.sharding_config = MagicMock()
    config.sharding_config.total_devices = 2

    return config


@pytest.fixture
def mock_get_pp_group():
    with patch("tpu_inference.distributed.jax_parallel_state.get_pp_group",
               return_value=MagicMock(is_first_rank=True,
                                      is_last_rank=True,
                                      rank_in_group=0,
                                      world_size=1)):
        yield


@pytest.fixture
def mock_vllm_parallel_init():
    """Keeps init_device() from touching vLLM's process-wide parallel state.

    init_device() calls vLLM's init_distributed_environment and
    ensure_model_parallel_initialized. When an earlier test in the same process
    already initialized that state, the second one calls vLLM's get_pp_group,
    which VllmModelWrapper rebinds to the JAX one for the whole process, and
    that fails unless a JAX PP group already exists. The result then depends
    on which tests ran before this file.
    """
    target = 'tpu_inference.worker.tpu_worker'
    with patch(f'{target}.init_distributed_environment') as mock_init_dist, \
         patch(f'{target}.ensure_model_parallel_initialized') as mock_ensure_mp:
        yield mock_init_dist, mock_ensure_mp


class TestPPConfig:
    """Test suite for the PPConfig class."""

    def test_pp_config_no_pp(self, mock_vllm_config):
        """Tests PPConfig initialization when pipeline parallelism is disabled."""
        pp_config = PPConfig(vllm_config=mock_vllm_config,
                             rank=0,
                             ip="127.0.0.1",
                             prev_worker_ip="127.0.0.1",
                             pp_world_size=1)
        assert pp_config.default_tpu_process_bounds == "1,1,1"
        assert pp_config.default_tpu_chips_per_process_bounds == "1,1,1"
        assert pp_config.default_tpu_visible_chips == "0"

    @patch('tpu_inference.tpu_info.get_ordered_chip_ids', return_value=[])
    @patch('tpu_inference.tpu_info.get_num_cores_per_chip')
    def test_pp_config_with_pp(self, mock_get_cores, mock_ordered_chips,
                               mock_vllm_config):
        """Tests PPConfig initialization when pipeline parallelism is enabled."""
        mock_get_cores.return_value = 2
        mock_vllm_config.sharding_config.total_devices = 4

        # Rank 0 in a PP=2 setup, each stage needs 4 cores / 2 cores per chip = 2 chips
        pp_config = PPConfig(vllm_config=mock_vllm_config,
                             rank=0,
                             ip="127.0.0.1",
                             prev_worker_ip="127.0.0.1",
                             pp_world_size=2)

        assert pp_config.default_tpu_process_bounds == "1,1,1"
        assert pp_config.default_tpu_chips_per_process_bounds == "1,2,1"
        assert pp_config.default_tpu_visible_chips == "0,1"

        # Rank 1 in the same setup
        pp_config_rank1 = PPConfig(vllm_config=mock_vllm_config,
                                   rank=1,
                                   ip="127.0.0.2",
                                   prev_worker_ip="127.0.0.1",
                                   pp_world_size=2)
        assert pp_config_rank1.default_tpu_chips_per_process_bounds == "1,2,1"
        assert pp_config_rank1.default_tpu_visible_chips == "2,3"

    @patch('tpu_inference.tpu_info.get_ordered_chip_ids', return_value=[])
    @patch('tpu_inference.tpu_info.get_num_cores_per_chip')
    def test_pp_config_single_core_per_chip(self, mock_get_cores,
                                            mock_ordered_chips,
                                            mock_vllm_config):
        """Tests PPConfig with 1 core per chip (e.g., v5litepod, v6e)."""
        mock_get_cores.return_value = 1
        mock_vllm_config.sharding_config.total_devices = 1

        pp_config = PPConfig(vllm_config=mock_vllm_config,
                             rank=2,
                             ip="127.0.0.3",
                             prev_worker_ip="127.0.0.2",
                             pp_world_size=4)

        # Rank 2, 1 core per stage, 1 core per chip -> 1 chip per stage.
        # Stage 0: chip 0, Stage 1: chip 1, Stage 2: chip 2
        assert pp_config.default_tpu_chips_per_process_bounds == "1,1,1"
        assert pp_config.default_tpu_visible_chips == "2"

    @patch('tpu_inference.tpu_info.get_ordered_chip_ids',
           return_value=[1, 2, 6, 3, 4, 0, 7, 5])
    @patch('tpu_inference.tpu_info.get_num_cores_per_chip', return_value=1)
    def test_pp_config_four_chips_per_stage_tray_ordered(
            self, mock_get_cores, mock_ordered_chips, mock_vllm_config):
        """Tests PPConfig selects tray-ordered chips and 2,2,1 bounds for 4 chips."""
        mock_vllm_config.sharding_config.total_devices = 4

        stage0 = PPConfig(vllm_config=mock_vllm_config,
                          rank=0,
                          ip="127.0.0.1",
                          prev_worker_ip="127.0.0.1",
                          pp_world_size=2)
        stage1 = PPConfig(vllm_config=mock_vllm_config,
                          rank=1,
                          ip="127.0.0.1",
                          prev_worker_ip="127.0.0.1",
                          pp_world_size=2)

        assert stage0.default_tpu_chips_per_process_bounds == "2,2,1"
        assert stage0.default_tpu_visible_chips == "1,2,6,3"
        assert stage1.default_tpu_chips_per_process_bounds == "2,2,1"
        assert stage1.default_tpu_visible_chips == "4,0,7,5"

    @patch('tpu_inference.tpu_info.get_ordered_chip_ids', return_value=[])
    @patch('tpu_inference.tpu_info.get_num_cores_per_chip')
    @patch.dict('os.environ', {"TPU_MULTIHOST_BACKEND": "ray"})
    def test_pp_config_with_ray(self, mock_get_cores, mock_ordered_chips,
                                mock_vllm_config):
        """Tests PPConfig when using Ray multi-host backend."""
        mock_get_cores.return_value = 2
        mock_vllm_config.sharding_config.total_devices = 4

        # Rank 1 in a PP=2 setup. Normally chips would be 2,3.
        # With Ray, each host starts from 0.
        pp_config = PPConfig(vllm_config=mock_vllm_config,
                             rank=1,
                             ip="127.0.0.1",
                             prev_worker_ip="127.0.0.1",
                             pp_world_size=2)

        assert pp_config.default_tpu_visible_chips == "0,1"


class TestTPUWorker:
    """Test suite for the TPUWorker class."""

    @patch('tpu_inference.tpu_info.get_ordered_chip_ids',
           return_value=[1, 2, 6, 3, 4, 0, 7, 5])
    @patch('tpu_inference.tpu_info.get_num_chips', return_value=8)
    @patch('tpu_inference.tpu_info.get_num_cores_per_chip', return_value=1)
    def test_setup_dp_chip_isolation_tray_ordered(self, mock_get_cores,
                                                  mock_get_chips,
                                                  mock_ordered_chips,
                                                  mock_vllm_config):
        """Tests multi-process DP chip isolation uses tray-ordered chips."""
        mock_vllm_config.sharding_config.total_devices = 4
        mock_vllm_config.parallel_config.data_parallel_index = 1
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test_method",
                           devices=['tpu:0'])

        with patch.dict('os.environ', {}, clear=False):
            os.environ.pop("ALLOW_MULTIPLE_LIBTPU_LOAD", None)
            worker._setup_dp_chip_isolation()
            assert os.environ["TPU_VISIBLE_CHIPS"] == "4,0,7,5"
            assert os.environ["TPU_CHIPS_PER_PROCESS_BOUNDS"] == "2,2,1"
            assert os.environ["ALLOW_MULTIPLE_LIBTPU_LOAD"] == "true"

    @patch('tpu_inference.worker.tpu_worker.jax_parallel_state')
    @patch('tpu_inference.worker.tpu_worker.ensure_model_parallel_initialized')
    @patch('tpu_inference.worker.tpu_worker.init_distributed_environment')
    @patch('tpu_inference.worker.tpu_worker.TPUModelRunner')
    @patch('tpu_inference.worker.tpu_worker.utils')
    @patch('tpu_inference.worker.tpu_worker.jax')
    @patch('tpu_inference.tpu_info.get_ordered_chip_ids',
           return_value=[1, 2, 6, 3, 4, 0, 7, 5])
    @patch('tpu_inference.tpu_info.get_num_cores_per_chip', return_value=1)
    def test_init_device_pp_sets_allow_multiple_libtpu_load(
            self, mock_get_cores, mock_ordered_chips, mock_jax, mock_utils,
            mock_runner_cls, mock_init_dist, mock_ensure_mp,
            mock_jax_parallel_state, mock_vllm_config):
        """Tests PP init_device sets ALLOW_MULTIPLE_LIBTPU_LOAD for 2,2,1 trays."""
        mock_jax_parallel_state.BASE_TPU_PROCESS_PORT = 8476
        mock_vllm_config.parallel_config.pipeline_parallel_size = 2
        mock_vllm_config.sharding_config.total_devices = 4
        mock_devices = ['tpu:0', 'tpu:1', 'tpu:2', 'tpu:3']

        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=1,
                           rank=1,
                           distributed_init_method="test_method",
                           devices=mock_devices)

        with patch.dict('os.environ', {}, clear=False):
            os.environ.pop("TPU_VISIBLE_CHIPS", None)
            os.environ.pop("ALLOW_MULTIPLE_LIBTPU_LOAD", None)
            worker.init_device()
            assert os.environ["TPU_VISIBLE_CHIPS"] == "4,0,7,5"
            assert os.environ["TPU_CHIPS_PER_PROCESS_BOUNDS"] == "2,2,1"
            assert os.environ["ALLOW_MULTIPLE_LIBTPU_LOAD"] == "true"

        with patch.dict('os.environ', {"TPU_MULTIHOST_BACKEND": "ray"},
                        clear=False):
            os.environ.pop("ALLOW_MULTIPLE_LIBTPU_LOAD", None)
            worker.init_device()
            assert "ALLOW_MULTIPLE_LIBTPU_LOAD" not in os.environ

    #
    # --- Initialization Tests ---
    #

    def test_init_success(self, mock_vllm_config):
        """Tests successful initialization of TPUWorker."""
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test_method",
                           is_driver_worker=True,
                           devices=['tpu:0'])
        assert worker.vllm_config == mock_vllm_config
        assert worker.rank == 0
        assert worker.local_rank == 0
        assert worker.is_driver_worker
        assert worker.profile_dir is None
        assert worker.devices == ['tpu:0']

    def test_init_with_profiler_on_rank_zero(self, mock_vllm_config):
        """Tests that the profiler directory is set correctly on rank 0."""
        mock_vllm_config.profiler_config.profiler = "torch"
        mock_vllm_config.profiler_config.torch_profiler_dir = "/tmp/profiles"
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test_method")
        assert worker.profile_dir == "/tmp/profiles"

    def test_init_with_profiler_on_other_ranks(self, mock_vllm_config):
        """Tests that the profiler directory is NOT set on non-rank 0 workers."""
        mock_vllm_config.profiler_config.profiler = "torch"
        mock_vllm_config.profiler_config.torch_profiler_dir = "/tmp/profiles"
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=1,
                           rank=1,
                           distributed_init_method="test_method")
        assert worker.profile_dir is None

    def test_init_with_gcs_profiler_on_rank_zero(self, mock_vllm_config):
        """Tests that a GCS profile dir is set directly without os.makedirs."""
        mock_vllm_config.profiler_config.profiler = "torch"
        mock_vllm_config.profiler_config.torch_profiler_dir = (
            "gs://my-bucket/profiles")
        with patch(
                "tpu_inference.worker.tpu_worker.os.makedirs") as mock_mkdirs:
            worker = TPUWorker(
                vllm_config=mock_vllm_config,
                local_rank=0,
                rank=0,
                distributed_init_method="test_method",
            )
            assert worker.profile_dir == "gs://my-bucket/profiles"
            mock_mkdirs.assert_not_called()

    @patch("tpu_inference.worker.tpu_worker.os.makedirs")
    @patch("tpu_inference.tpu_info.get_num_cores_per_chip", return_value=2)
    def test_init_pp_with_gcs_path_skips_makedirs(self, mock_get_cores,
                                                  mock_mkdirs,
                                                  mock_vllm_config):
        """Tests that os.makedirs is NOT called for GCS paths in PP mode."""
        mock_vllm_config.profiler_config.profiler = "torch"
        mock_vllm_config.profiler_config.torch_profiler_dir = (
            "gs://my-bucket/profiles")
        mock_vllm_config.parallel_config.pipeline_parallel_size = 2
        worker = TPUWorker(
            vllm_config=mock_vllm_config,
            local_rank=0,
            rank=0,
            distributed_init_method="test_method",
        )
        assert worker.profile_dir == (
            "gs://my-bucket/profiles/pprank_0_ppworldsize_2")
        mock_mkdirs.assert_not_called()

    @patch("tpu_inference.worker.tpu_worker.os.makedirs")
    @patch("tpu_inference.tpu_info.get_num_cores_per_chip", return_value=2)
    def test_init_pp_with_local_path_calls_makedirs(self, mock_get_cores,
                                                    mock_mkdirs,
                                                    mock_vllm_config):
        """Tests that os.makedirs IS called for local paths in PP mode."""
        mock_vllm_config.profiler_config.profiler = "torch"
        mock_vllm_config.profiler_config.torch_profiler_dir = "/tmp/profiles"
        mock_vllm_config.parallel_config.pipeline_parallel_size = 2
        worker = TPUWorker(
            vllm_config=mock_vllm_config,
            local_rank=0,
            rank=0,
            distributed_init_method="test_method",
        )
        assert worker.profile_dir == "/tmp/profiles/pprank_0_ppworldsize_2"
        mock_mkdirs.assert_called_once_with(
            "/tmp/profiles/pprank_0_ppworldsize_2", exist_ok=True)

    @patch("tpu_inference.worker.tpu_worker.jax")
    @patch.dict("os.environ", {"PYTHON_TRACER_LEVEL": "1"}, clear=True)
    def test_profile_start_with_gcs_path(self, mock_jax, mock_vllm_config):
        """Tests that a GCS path is passed directly to jax.profiler.start_trace."""
        worker = TPUWorker(
            vllm_config=mock_vllm_config,
            local_rank=0,
            rank=0,
            distributed_init_method="test",
        )
        worker.profile_dir = "gs://my-bucket/profiles"

        worker.profile(is_start=True)

        mock_jax.profiler.start_trace.assert_called_once()
        args, _ = mock_jax.profiler.start_trace.call_args
        assert args[0] == "gs://my-bucket/profiles"

    #
    # --- Device and Cache Initialization Tests ---
    #

    def test_initialize_cache(self, mock_vllm_config):
        """Tests setting the number of GPU and CPU cache blocks."""
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test_method")
        worker.initialize_cache(num_gpu_blocks=2048, num_cpu_blocks=1024)
        assert worker.cache_config.num_gpu_blocks == 2048
        assert worker.cache_config.num_cpu_blocks == 1024

    @patch('tpu_inference.worker.tpu_worker.TPUModelRunner')
    @patch('tpu_inference.worker.tpu_worker.utils')
    @patch('tpu_inference.worker.tpu_worker.jax')
    @patch('tpu_inference.worker.tpu_worker.ensure_kv_transfer_initialized')
    def test_init_device_with_provided_devices(
            self, mock_ensure_kv_transfer_initialized, mock_jax, mock_utils,
            mock_runner_cls, mock_vllm_config, mock_get_pp_group,
            mock_vllm_parallel_init):
        """Tests init_device when devices are provided during construction."""
        mock_devices = ['tpu:0', 'tpu:1']
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test_method",
                           devices=mock_devices)

        worker.init_device()

        expected_rank = 0
        expected_is_first_rank = True
        expected_is_last_rank = True
        mock_runner_cls.assert_called_once_with(mock_vllm_config, mock_devices,
                                                expected_rank,
                                                expected_is_first_rank,
                                                expected_is_last_rank)
        assert isinstance(worker.model_runner, MagicMock)

    @patch('tpu_inference.worker.tpu_worker.TPUModelRunner')
    @patch('tpu_inference.worker.tpu_worker.utils')
    @patch('tpu_inference.worker.tpu_worker.jax')
    @patch('tpu_inference.worker.tpu_worker.ensure_kv_transfer_initialized')
    def test_init_device_autodetects_devices(
            self, mock_ensure_kv_transfer_initialized, mock_jax, mock_utils,
            mock_runner_cls, mock_vllm_config, mock_vllm_parallel_init):
        """Tests init_device when devices are auto-detected via JAX."""
        worker = TPUWorker(
            vllm_config=mock_vllm_config,
            local_rank=0,
            rank=0,
            distributed_init_method="test_method",
            devices=[]  # No devices provided, should trigger auto-detection
        )
        mock_jax.device_count.return_value = 4
        mock_jax.devices.return_value = ['tpu:0', 'tpu:1', 'tpu:2', 'tpu:3']

        worker.init_device()

        expected_devices = ['tpu:0', 'tpu:1']  # Sliced by tensor_parallel_size
        assert worker.devices == expected_devices
        expected_rank = 0
        expected_is_first_rank = True
        expected_is_last_rank = True
        mock_runner_cls.assert_called_once_with(mock_vllm_config,
                                                expected_devices,
                                                expected_rank,
                                                expected_is_first_rank,
                                                expected_is_last_rank)

    @patch('tpu_inference.worker.tpu_worker.utils')
    def test_determine_available_memory(self, mock_utils, mock_vllm_config):
        """Tests the available HBM memory calculation."""
        # Setup mock return for hbm_usage_bytes: [(used_bytes, limit_bytes), ...]
        mock_utils.hbm_usage_bytes.return_value = [
            (100 * 1024**3, 1000 * 1024**3), (200 * 1024**3, 1000 * 1024**3)
        ]
        mock_devices = ['tpu:0', 'tpu:1']
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test_method",
                           devices=mock_devices)

        available_mem = worker.determine_available_memory()

        mock_utils.hbm_usage_bytes.assert_called_once_with(mock_devices)
        # Total limit: 1000 + 1000 = 2000 GiB
        # Total cap: 2000 * 0.9 = 1800 GiB
        # Total used: 100 + 200 = 300 GiB
        # Total free = 1800 - 300 = 1500 GiB
        expected_mem = 1500 * 1024**3
        assert available_mem == expected_mem

    @patch('tpu_inference.worker.tpu_worker.utils')
    def test_determine_available_memory_none_utilization(
            self, mock_utils, mock_vllm_config):
        """Tests available HBM memory calculation when gpu_memory_utilization is None (vLLM >= 0.33.0)."""
        mock_utils.hbm_usage_bytes.return_value = [
            (100 * 1024**3, 1000 * 1024**3), (200 * 1024**3, 1000 * 1024**3)
        ]
        mock_devices = ['tpu:0', 'tpu:1']
        mock_vllm_config.cache_config.gpu_memory_utilization = None
        mock_vllm_config.cache_config.resolved_gpu_memory_utilization = 0.92
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test_method",
                           devices=mock_devices)

        available_mem = worker.determine_available_memory()
        # Total limit: 2000 GiB
        # Total cap: 2000 * 0.92 = 1840 GiB
        # Total used: 300 GiB
        # Total free = 1840 - 300 = 1540 GiB
        expected_mem = int(2000 * 1024**3 * 0.92 - 300 * 1024**3)
        assert available_mem == expected_mem

    @pytest.mark.parametrize("smaller_first", [False, True])
    @patch('tpu_inference.worker.tpu_worker.logger')
    @patch('tpu_inference.worker.tpu_worker.utils')
    def test_determine_available_memory_multihost_min_sync(
            self, mock_utils, mock_logger, smaller_first, mock_vllm_config):
        """Multi-host: every host adopts the smallest per-host budget, wherever
        it sits in the gather, and logs the cross-host delta."""
        mock_utils.hbm_usage_bytes.return_value = [
            (100 * 1024**3, 1000 * 1024**3), (200 * 1024**3, 1000 * 1024**3)
        ]
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test_method",
                           devices=['tpu:0', 'tpu:1'])
        local_mib = 1500 * 1024  # 1500 GiB free on this host
        gathered = []

        budgets = [local_mib, local_mib - 10]
        if smaller_first:
            budgets.reverse()

        def fake_allgather(x):
            gathered.append(x)
            return np.array(budgets, dtype=np.int32)

        with patch("jax.process_count", return_value=2), patch(
                "jax.experimental.multihost_utils.process_allgather",
                side_effect=fake_allgather):
            available_mem = worker.determine_available_memory()

        # Gathered once, in MiB as int32 (raw bytes would overflow int32).
        assert len(gathered) == 1
        assert gathered[0].dtype == np.int32
        assert int(gathered[0]) == local_mib
        # The smallest host budget, scaled back to bytes.
        assert available_mem == (local_mib - 10) * 1024**2
        assert any("min-sync" in str(c.args[0])
                   for c in mock_logger.info.call_args_list)

    @patch('tpu_inference.worker.tpu_worker.utils')
    def test_determine_available_memory_multihost_sync_failure(
            self, mock_utils, mock_vllm_config):
        """If the cross-host gather fails, the error propagates (no silent
        per-host fallback that would let KV shapes diverge)."""
        mock_utils.hbm_usage_bytes.return_value = [
            (100 * 1024**3, 1000 * 1024**3), (200 * 1024**3, 1000 * 1024**3)
        ]
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test_method",
                           devices=['tpu:0', 'tpu:1'])

        with patch("jax.process_count", return_value=2), patch(
                "jax.experimental.multihost_utils.process_allgather",
                side_effect=RuntimeError("collective failed")):
            with pytest.raises(RuntimeError, match="collective failed"):
                worker.determine_available_memory()

    @patch('tpu_inference.worker.tpu_worker.utils')
    def test_determine_available_memory_single_host_skips_gather(
            self, mock_utils, mock_vllm_config):
        """Single host: no cross-host gather."""
        mock_utils.hbm_usage_bytes.return_value = [
            (100 * 1024**3, 1000 * 1024**3), (200 * 1024**3, 1000 * 1024**3)
        ]
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test_method",
                           devices=['tpu:0', 'tpu:1'])

        with patch("jax.process_count", return_value=1), patch(
                "jax.experimental.multihost_utils.process_allgather"
        ) as mock_allgather:
            available_mem = worker.determine_available_memory()

        mock_allgather.assert_not_called()
        assert available_mem == 1500 * 1024**3

    @patch('tpu_inference.worker.tpu_worker.utils')
    def test_determine_available_memory_pipeline_parallel_skips_gather(
            self, mock_utils, mock_vllm_config):
        """PP: EngineCore reconciles the block count across stages, so there
        is no byte-level min across hosts."""
        mock_utils.hbm_usage_bytes.return_value = [
            (100 * 1024**3, 1000 * 1024**3), (200 * 1024**3, 1000 * 1024**3)
        ]
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test_method",
                           devices=['tpu:0', 'tpu:1'])
        worker.parallel_config.pipeline_parallel_size = 2

        with patch("jax.process_count", return_value=2), patch(
                "jax.experimental.multihost_utils.process_allgather"
        ) as mock_allgather:
            available_mem = worker.determine_available_memory()

        mock_allgather.assert_not_called()
        assert available_mem == 1500 * 1024**3

    @patch('tpu_inference.worker.tpu_worker.logger')
    @patch('tpu_inference.worker.tpu_worker.utils')
    def test_determine_available_memory_multihost_equal_budgets_not_logged(
            self, mock_utils, mock_logger, mock_vllm_config):
        """Hosts that agree on a budget that is not MiB-aligned log no
        cross-host delta; the budget is floored to whole MiB."""
        mock_utils.hbm_usage_bytes.return_value = [
            (100 * 1024**3 + 123, 1000 * 1024**3),
            (200 * 1024**3, 1000 * 1024**3)
        ]
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test_method",
                           devices=['tpu:0', 'tpu:1'])
        local_mib = (1500 * 1024**3 - 123) // 1024**2

        with patch("jax.process_count", return_value=2), patch(
                "jax.experimental.multihost_utils.process_allgather",
                return_value=np.array([local_mib, local_mib], dtype=np.int32)):
            available_mem = worker.determine_available_memory()

        assert available_mem == local_mib * 1024**2
        assert not any("min-sync" in str(c.args[0])
                       for c in mock_logger.info.call_args_list)

    @patch('tpu_inference.worker.tpu_worker.utils')
    def test_determine_available_memory_multihost_local_sub_mib(
            self, mock_utils, mock_vllm_config):
        """A host with less than 1 MiB left reports its own shortage, not
        'Another host has no HBM left', after joining the gather."""
        # 1800 GiB cap and 512 KiB left on this host.
        mock_utils.hbm_usage_bytes.return_value = [
            (900 * 1024**3, 1000 * 1024**3),
            (900 * 1024**3 - 512 * 1024, 1000 * 1024**3)
        ]
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test_method",
                           devices=['tpu:0', 'tpu:1'])
        gathered = []

        def fake_allgather(x):
            gathered.append(x)
            return np.array([0, 1500 * 1024], dtype=np.int32)

        with patch("jax.process_count", return_value=2), patch(
                "jax.experimental.multihost_utils.process_allgather",
                side_effect=fake_allgather):
            with pytest.raises(ValueError,
                               match="for the KV cache on this host"):
                worker.determine_available_memory()

        assert len(gathered) == 1
        assert int(gathered[0]) == 0

    @patch('tpu_inference.worker.tpu_worker.utils')
    def test_determine_available_memory_multihost_other_host_exhausted(
            self, mock_utils, mock_vllm_config):
        """Multi-host: every host raises when another host has no budget."""
        mock_utils.hbm_usage_bytes.return_value = [
            (100 * 1024**3, 1000 * 1024**3), (200 * 1024**3, 1000 * 1024**3)
        ]
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test_method",
                           devices=['tpu:0', 'tpu:1'])
        local_mib = 1500 * 1024

        with patch("jax.process_count", return_value=2), patch(
                "jax.experimental.multihost_utils.process_allgather",
                return_value=np.array([local_mib, -5], dtype=np.int32)):
            with pytest.raises(ValueError, match="Another host has no HBM"):
                worker.determine_available_memory()

    @patch('tpu_inference.worker.tpu_worker.utils')
    def test_determine_available_memory_multihost_local_exhausted_gathers(
            self, mock_utils, mock_vllm_config):
        """Multi-host: a host with no budget still joins the gather."""
        # Used 1900 GiB against a 1800 GiB cap: -100 GiB free on this host.
        mock_utils.hbm_usage_bytes.return_value = [
            (950 * 1024**3, 1000 * 1024**3), (950 * 1024**3, 1000 * 1024**3)
        ]
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test_method",
                           devices=['tpu:0', 'tpu:1'])
        local_mib = -100 * 1024
        gathered = []

        def fake_allgather(x):
            gathered.append(x)
            return np.array([local_mib, 1500 * 1024], dtype=np.int32)

        with patch("jax.process_count", return_value=2), patch(
                "jax.experimental.multihost_utils.process_allgather",
                side_effect=fake_allgather):
            with pytest.raises(ValueError,
                               match="for the KV cache on this host"):
                worker.determine_available_memory()

        # Joined the collective before raising, so the other hosts are not
        # left blocked in process_allgather.
        assert len(gathered) == 1
        assert int(gathered[0]) == local_mib

    #
    # --- Core Logic Tests ---
    #

    @patch('tpu_inference.worker.tpu_worker.TPUModelRunner')
    def test_execute_model(self, mock_runner_cls, mock_vllm_config):
        """Tests that the driver worker executes the model and returns the concrete vLLM output."""
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test",
                           is_driver_worker=True)
        worker.model_runner = mock_runner_cls.return_value  # Assign mocked runner instance
        mock_scheduler_input = MagicMock()

        # The model runner returns a concrete vllm output
        mock_model_output = "concrete_model_output"
        worker.model_runner.execute_model.return_value = mock_model_output

        result = worker.execute_model(mock_scheduler_input)

        # Assert the runner was called with the scheduler output directly
        worker.model_runner.execute_model.assert_called_once_with(
            mock_scheduler_input, None)
        # Assert the final result is the concrete model output
        assert result == mock_model_output

    @patch('tpu_inference.worker.tpu_worker.TPUModelRunner')
    def test_execute_model_non_driver_returns_none(self, mock_runner_cls,
                                                   mock_vllm_config):
        """Tests that a non-driver worker executes the model but returns None."""
        worker = TPUWorker(
            vllm_config=mock_vllm_config,
            local_rank=0,
            rank=0,
            distributed_init_method="test",
            is_driver_worker=False  # Not a driver
        )
        worker.model_runner = mock_runner_cls.return_value
        mock_scheduler_input = MagicMock()

        result = worker.execute_model(mock_scheduler_input)

        assert result is None

    def test_take_draft_token_ids(self, mock_vllm_config):
        """Tests that take_draft_token_ids correctly passes through from the runner."""
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test")
        worker.model_runner = MagicMock()

        # Case 1: Runner returns a DraftTokenIds object
        mock_draft_tokens = DraftTokenIds(req_ids=["req1"],
                                          draft_token_ids=[[1, 2]])
        worker.model_runner.take_draft_token_ids.return_value = mock_draft_tokens

        result = worker.take_draft_token_ids()
        worker.model_runner.take_draft_token_ids.assert_called_once()
        assert result == mock_draft_tokens

    #
    # --- Profiling and Health Check Tests ---
    #

    def _create_worker(self,
                       mock_vllm_config,
                       profile_dir="/tmp/profile_dir") -> TPUWorker:
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test")
        worker.profile_dir = profile_dir
        return worker

    @patch('tpu_inference.worker.tpu_worker.jax')
    @patch.dict('os.environ', {"PYTHON_TRACER_LEVEL": "1"}, clear=True)
    def test_profile_start(self, mock_jax, mock_vllm_config):
        """Tests starting the JAX profiler."""
        worker = self._create_worker(mock_vllm_config)
        worker.profile(is_start=True)

        mock_jax.profiler.ProfileOptions.assert_called_once()
        mock_jax.profiler.start_trace.assert_called_once()
        args, kwargs = mock_jax.profiler.start_trace.call_args
        assert args[0] == "/tmp/profile_dir"
        # Verify options from env var were used
        assert kwargs['profiler_options'].python_tracer_level == 1

    @patch('tpu_inference.worker.tpu_worker.jax')
    def test_profile_with_prefix_options(self, mock_jax, mock_vllm_config):
        """Tests that profile_prefix options are correctly parsed and applied."""
        worker = self._create_worker(mock_vllm_config)

        mock_options = MagicMock()
        mock_options.advanced_configuration = {}
        mock_jax.profiler.ProfileOptions.return_value = mock_options

        prefix = ("host_tracer_level:3;tpu_power_trace_level:2;"
                  "tpu_perf_counters:true;enable_hlo_proto:false")
        worker.profile(is_start=True, profile_prefix=prefix)

        assert mock_options.host_tracer_level == 3
        assert mock_options.advanced_configuration == {
            "check_experimental_options": True,
            "tpu_power_trace_level": 2,
            "tpu_perf_counters": True,
            "enable_hlo_proto": False,
        }

    @patch('tpu_inference.worker.tpu_worker.jax')
    def test_profile_with_prefix_complex_options(self, mock_jax,
                                                 mock_vllm_config):
        """Tests that advanced options with commas (sub-lists) and colons are correctly parsed."""
        worker = self._create_worker(mock_vllm_config)

        mock_options = MagicMock()
        mock_options.advanced_configuration = {}
        mock_jax.profiler.ProfileOptions.return_value = mock_options

        prefix = ("host_tracer_level:2;"
                  "tpu_cpu_perf_counter_profile_events:event1,event2;"
                  "tpu_cpu_perf_counter_configs:101:3:cpu_event")
        worker.profile(is_start=True, profile_prefix=prefix)

        assert mock_options.host_tracer_level == 2
        assert mock_options.advanced_configuration == {
            "check_experimental_options": True,
            "tpu_cpu_perf_counter_profile_events": "event1,event2",
            "tpu_cpu_perf_counter_configs": "101:3:cpu_event",
        }

    @patch('tpu_inference.worker.tpu_worker.jax')
    def test_profile_with_prefix_options_invalid(self, mock_jax,
                                                 mock_vllm_config):
        """Tests that invalid options (e.g. containing special characters) throw ValueError."""
        worker = self._create_worker(mock_vllm_config)

        prefix = "invalid_opt:\"bad_val\""
        with pytest.raises(ValueError,
                           match="Invalid characters in option value"):
            worker.profile(is_start=True, profile_prefix=prefix)

    @patch('tpu_inference.worker.tpu_worker.jax')
    def test_profile_with_prefix_options_malformed(self, mock_jax,
                                                   mock_vllm_config):
        """Tests that malformed options (without colons) throw ValueError."""
        worker = self._create_worker(mock_vllm_config)

        prefix = "host_tracer_level=5;another_option"
        with pytest.raises(ValueError, match="Expected 'key:value' format"):
            worker.profile(is_start=True, profile_prefix=prefix)

    @patch('tpu_inference.worker.tpu_worker.jax')
    def test_profile_with_prefix_options_non_ascii(self, mock_jax,
                                                   mock_vllm_config):
        """Tests that profile_prefix containing non-ascii characters throws ValueError."""
        worker = self._create_worker(mock_vllm_config)

        prefix = "host_tracer_level:3;test_option:🌟"
        with pytest.raises(
                ValueError,
                match="profile_prefix contains non-ASCII characters"):
            worker.profile(is_start=True, profile_prefix=prefix)

    @patch('tpu_inference.worker.tpu_worker.jax')
    def test_profile_with_prefix_options_empty_parts(self, mock_jax,
                                                     mock_vllm_config):
        """Tests that empty parts and extra semicolons are ignored gracefully."""
        worker = self._create_worker(mock_vllm_config)

        mock_options = MagicMock()
        mock_options.advanced_configuration = {}
        mock_jax.profiler.ProfileOptions.return_value = mock_options

        prefix = "host_tracer_level:3;;tpu_power_trace_level:2;"
        worker.profile(is_start=True, profile_prefix=prefix)

        assert mock_options.host_tracer_level == 3
        assert mock_options.advanced_configuration == {
            "check_experimental_options": True,
            "tpu_power_trace_level": 2,
        }

    @patch('tpu_inference.worker.tpu_worker.jax')
    def test_profile_stop(self, mock_jax, mock_vllm_config):
        """Tests stopping the JAX profiler."""
        worker = self._create_worker(mock_vllm_config)
        worker.profile(is_start=False)
        mock_jax.profiler.stop_trace.assert_called_once()

    def test_check_health(self, mock_vllm_config):
        """Tests that check_health runs without error."""
        worker = self._create_worker(mock_vllm_config)
        try:
            worker.check_health()
        except Exception as e:
            pytest.fail(
                f"TPUWorker.check_health() raised an unexpected exception: {e}"
            )

    #
    # --- Pass-through Method Tests ---
    #

    @pytest.mark.parametrize(
        "worker_method_name, runner_method_name, method_args", [
            ("load_model", "load_model", []),
            ("get_model", "get_model", []),
            ("get_kv_cache_layer_configs", "get_kv_cache_layer_configs", []),
        ])
    def test_runner_passthrough_methods(self, worker_method_name,
                                        runner_method_name, method_args,
                                        mock_vllm_config):
        """Tests methods that are simple pass-throughs to the TPUModelRunner."""
        worker = self._create_worker(mock_vllm_config)
        worker.model_runner = MagicMock()

        # Call the worker method and assert the underlying runner method was called
        getattr(worker, worker_method_name)(*method_args)
        mock_runner_method = getattr(worker.model_runner, runner_method_name)
        mock_runner_method.assert_called_once_with(*method_args)

    @patch('tpu_inference.worker.tpu_worker.ensure_kv_transfer_initialized')
    def test_initialize_from_config(self, mock_ensure_kv_transfer_initialized,
                                    mock_vllm_config):
        """Tests the special case pass-through for initialize_from_config."""
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test")
        worker.model_runner = MagicMock()
        worker.topology_order_id = 0
        mock_input_config = MagicMock()

        worker.initialize_from_config(mock_input_config)

        worker.model_runner.initialize_kv_cache.assert_called_once_with(
            mock_input_config, 0)

    @patch('tpu_inference.worker.tpu_worker.ensure_kv_transfer_initialized')
    def test_initialize_from_config_kv_cache_config(
            self, mock_ensure_kv_transfer_initialized, mock_vllm_config):
        """Tests the special case pass-through for initialize_from_config."""
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test")
        worker.model_runner = MagicMock()
        worker.topology_order_id = 0
        mock_input_config = MagicMock(spec=KVCacheConfig)

        worker.initialize_from_config(mock_input_config)

        worker.model_runner.initialize_kv_cache.assert_called_once_with(
            mock_input_config, 0)

    def test_compile_or_warm_up_model(self, mock_vllm_config):
        """Tests the special case pass-through for model compilation/warmup."""
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test")
        worker.model_runner = MagicMock()

        worker.compile_or_warm_up_model()

        # This method calls two different runner methods
        worker.model_runner.capture_model.assert_called_once()
        worker.model_runner._init_random.assert_called_once()

    def test_get_supported_tasks(self, mock_vllm_config):
        """Test get_supported_tasks passthrough to model runner."""
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test")
        worker.model_runner = MagicMock()
        worker.model_runner.get_supported_tasks.return_value = ("generate", )

        _ = worker.get_supported_tasks()

        worker.model_runner.get_supported_tasks.assert_called_once()

    @patch('tpu_inference.worker.tpu_worker.TPUModelRunner')
    @patch('tpu_inference.worker.tpu_worker.utils')
    @patch('tpu_inference.worker.tpu_worker.jax')
    @patch('tpu_inference.worker.tpu_worker.ensure_kv_transfer_initialized')
    @patch.dict('os.environ', {
        "TPU_MULTIHOST_BACKEND": "ray",
        "TPU_PROCESS_PORT": "9999"
    })
    @patch('tpu_inference.worker.tpu_worker.jax_parallel_state')
    def test_init_device_with_ray(self, mock_ensure_kv_transfer_initialized,
                                  mock_jax_parallel_state, mock_jax,
                                  mock_utils, mock_runner_cls,
                                  mock_vllm_config, mock_get_pp_group,
                                  mock_vllm_parallel_init):
        """Tests init_device behavior with Ray multi-host backend."""
        mock_vllm_config.parallel_config.pipeline_parallel_size = 2
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=1,
                           distributed_init_method="test_method",
                           devices=['tpu:0'])

        with patch.dict('os.environ', {}, clear=False):
            worker.init_device()

            import os
            assert os.environ["TPU_PROCESS_ADDRESSES"] == "localhost:9999"
            assert os.environ["TPU_PROCESS_PORT"] == "9999"
            assert os.environ["CLOUD_TPU_TASK_ID"] == "0"

    #
    # --- Weight Update Tests ---
    #

    def _weight_update_worker(self, mock_vllm_config):
        """A worker with a stub model runner."""
        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test_method",
                           devices=['tpu:0'])
        worker.model_runner = MagicMock()
        return worker

    def test_full_update_cycle(self, mock_vllm_config):
        """Tests that a weight update cycles the KV cache and closes cleanly."""
        worker = self._weight_update_worker(mock_vllm_config)
        runner = worker.model_runner

        worker.start_weight_update()
        worker.update_weights({})
        worker.finish_weight_update()

        runner.delete_kv_cache.assert_called_once()
        runner.reinitialize_kv_cache.assert_called_once()
        assert worker._weight_update_active is False

    def test_kv_cache_untouched_when_not_freed(self, mock_vllm_config):
        """Tests that free_kv_cache=False leaves the KV cache alone."""
        worker = self._weight_update_worker(mock_vllm_config)
        runner = worker.model_runner

        # Also exercised after a session that did free it.
        worker.start_weight_update()
        worker.finish_weight_update()
        runner.reset_mock()

        worker.start_weight_update(free_kv_cache=False)
        worker.finish_weight_update()

        runner.delete_kv_cache.assert_not_called()
        runner.reinitialize_kv_cache.assert_not_called()

    def test_bind_raiden_sync_and_deferred_h2d(self, mock_vllm_config):
        """Tests RaidenWorkerSync auto_h2d=False binding, metadata, and deferred h2d."""
        from types import SimpleNamespace

        from tpu_inference.rl import raiden_worker_sync

        worker = self._weight_update_worker(mock_vllm_config)
        fake_mesh = SimpleNamespace(
            axis_names=("data", ),
            shape={"data": 1},
            local_mesh=SimpleNamespace(devices=SimpleNamespace(shape=(1, ))),
        )

        class FakeDevice:
            platform = "tpu"

        fake_device = FakeDevice()
        fake_sharding = SimpleNamespace(
            mesh=fake_mesh,
            spec=("data", ),
            shard_shape=lambda shape: shape,
            devices_indices_map=lambda shape:
            {fake_device: (slice(0, 2), slice(0, 2))},
        )
        fake_arr = SimpleNamespace(
            shape=(2, 2),
            ndim=2,
            size=4,
            nbytes=16,
            dtype=raiden_worker_sync.jnp.dtype(raiden_worker_sync.jnp.float32),
            devices=lambda: [fake_device],
            sharding=fake_sharding,
            addressable_shards=[
                SimpleNamespace(
                    device=fake_device,
                    data=SimpleNamespace(nbytes=16),
                )
            ],
        )
        worker.model_runner.state = {"w": fake_arr}
        worker.model_runner.model = SimpleNamespace()

        calls = []

        class FakeNativeSync:

            def __init__(self, arrays, **kwargs):
                self.arrays = arrays
                self.kwargs = kwargs
                self.local_port = 5555
                self.listener_port = 6666
                self.num_shards = 1

            def wait_for_transfer_completion(self, uuid):
                calls.append(("wait", uuid))

            def h2d(self):
                calls.append(("h2d", None))

        with patch.object(
                raiden_worker_sync,
                "_ws_lib",
                SimpleNamespace(WeightSynchronizer=FakeNativeSync),
        ), patch.object(
                raiden_worker_sync.jax, "block_until_ready"), patch.object(
                    raiden_worker_sync.envs, "RAIDEN_H2D_SETTLE",
                    False), patch(
                        "tpu_inference.worker.tpu_worker.envs.VERIFY_WEIGHTS",
                        False):
            md = worker.bind_raiden_sync(
                worker_index=2,
                parallelism=4,
                job_name="rollout_w2",
                auto_h2d=False,
            )
            assert md["auto_h2d"] is False
            assert worker._raiden_rl_weight_sync._sync.kwargs[
                "auto_h2d"] is False

            # Valid uuid triggers wait_for_transfer_completion(uuid) followed by h2d()
            worker.raiden_h2d(uuid=9)
            assert calls == [("wait", 9), ("h2d", None)]

            # Missing or non-positive uuid raises ValueError when auto_h2d=False
            for invalid_uuid in (None, 0, -1):
                with pytest.raises(ValueError):
                    worker.raiden_h2d(uuid=invalid_uuid)

    def test_bind_raiden_sync_falls_back_to_rank(self, mock_vllm_config):
        """Tests that bind_raiden_sync falls back to worker rank when worker_index is 0."""
        worker = self._weight_update_worker(mock_vllm_config)
        worker.rank = 3
        with patch("tpu_inference.rl.raiden_worker_sync.RaidenWorkerSync"
                   ) as mock_sync_cls:
            mock_sync = MagicMock()
            mock_sync_cls.return_value = mock_sync
            worker.get_weights_state = MagicMock(return_value={})
            worker.bind_raiden_sync(worker_index=0)
            mock_sync_cls.assert_called_once()
            assert mock_sync_cls.call_args.kwargs["worker_index"] == 3
            assert "delta_layers" not in mock_sync_cls.call_args.kwargs

    def test_init_weight_transfer_engine_omits_delta_layers_by_default(
            self, mock_vllm_config):
        worker = self._weight_update_worker(mock_vllm_config)
        worker.bind_raiden_sync = MagicMock()
        worker.init_weight_transfer_engine({
            "worker_index": 2,
            "parallelism": 4,
            "job_name": "rollout",
        })
        worker.bind_raiden_sync.assert_called_once_with(
            worker_index=2,
            parallelism=4,
            job_name="rollout",
        )
        worker.bind_raiden_sync.reset_mock()
        worker.init_weight_transfer_engine({"delta_layers": None})
        assert "delta_layers" not in worker.bind_raiden_sync.call_args.kwargs

    def test_bind_raiden_sync_forwards_delta_layers_and_checks_rebind(
            self, mock_vllm_config):
        from types import SimpleNamespace

        from tpu_inference.rl import raiden_worker_sync

        worker = self._weight_update_worker(mock_vllm_config)

        class _FakeDevice:
            platform = "tpu"

        fake_dev = _FakeDevice()
        fake_mesh = SimpleNamespace(axis_names=("x", ), shape={"x": 1})
        fake_sharding = SimpleNamespace(
            mesh=fake_mesh,
            spec=("x", ),
            shard_shape=lambda shape: shape,
            devices_indices_map=lambda shape: {
                fake_dev: (slice(0, 4), slice(0, 8)),
            },
        )
        fake_arr = SimpleNamespace(
            shape=(4, 8),
            ndim=2,
            size=32,
            nbytes=64,
            dtype=raiden_worker_sync.jnp.dtype(
                raiden_worker_sync.jnp.bfloat16),
            devices=lambda: [fake_dev],
            sharding=fake_sharding,
            addressable_shards=[
                SimpleNamespace(device=fake_dev,
                                data=SimpleNamespace(nbytes=64))
            ],
        )
        state = {"base": {"decoder": {"layers_0": {"wi": fake_arr}}}}
        worker.get_weights_state = MagicMock(return_value=state)

        raw_key = "['base']['decoder']['layers_0']['wi']"
        canonical_key = "decoder.layers.0.wi"
        delta_layers = {
            raw_key: {
                "capacity": 64,
                "trainer_shards": [2, 4],
            }
        }

        class FakeNativeSync:

            def __init__(self, arrays, **kwargs):
                self.arrays = arrays
                self.kwargs = kwargs
                self.local_port = 5555
                self.listener_port = 6666
                self.num_shards = 1
                self.rebound = 0

            def bind_weights(self, arrays):
                self.arrays = arrays
                self.rebound += 1

            def delta_patch_layers(self):
                return [{
                    "patch_layer_idx": 1,
                    "weight_layer_idx": 0,
                    "patch_capacity": 64,
                    "segment_words": 81,
                    "segments_per_shard": [8],
                }]

        with patch.object(
                raiden_worker_sync,
                "_ws_lib",
                SimpleNamespace(WeightSynchronizer=FakeNativeSync),
        ):
            # Failed initial bind does not cache a broken RaidenWorkerSync.
            with pytest.raises(RuntimeError, match="not bound"):
                worker.bind_raiden_sync(
                    worker_index=1,
                    parallelism=8,
                    job_name="replica_0",
                    delta_layers={
                        "nonexistent": {
                            "capacity": 64,
                            "trainer_shards": [2, 4],
                        }
                    },
                )
            assert worker._raiden_rl_weight_sync is None

            worker.init_weight_transfer_engine({
                "worker_index": 1,
                "parallelism": 8,
                "job_name": "replica_0",
                "delta_layers": delta_layers,
            })
            sync = worker._raiden_rl_weight_sync
            assert sync is not None
            assert sync._sync.kwargs["delta_layers"] == {
                0: {
                    "patch_capacity": 64,
                    "sender_shards": [2, 4],
                }
            }

            # Rebind with equivalent canonical key and tuple trainer_shards succeeds.
            worker.bind_raiden_sync(
                worker_index=1,
                parallelism=8,
                job_name="replica_1",
                delta_layers={
                    canonical_key: {
                        "capacity": 64,
                        "trainer_shards": (2, 4),
                    }
                },
            )
            assert sync.job_name == "replica_1"
            assert sync._sync.rebound == 1

            # Rebind omitting delta_layers preserves existing config.
            worker.bind_raiden_sync(worker_index=1,
                                    parallelism=8,
                                    job_name="replica_2")
            assert sync.job_name == "replica_2"
            assert sync._sync.rebound == 2

            # Rebind with different delta_layers fails loudly without mutating state.
            with pytest.raises(RuntimeError, match="delta_layers"):
                worker.bind_raiden_sync(worker_index=9,
                                        parallelism=8,
                                        job_name="bad_replica",
                                        delta_layers={})
            assert sync.job_name == "replica_2"
            assert sync.worker_index == 1
            assert sync._sync.rebound == 2

    def test_get_weight_mesh_shapes_is_readonly_and_canonical(
            self, mock_vllm_config):
        worker = self._weight_update_worker(mock_vllm_config)

        class _FakeDevice:
            platform = "tpu"

        class _FakeSharding:

            def __init__(self, mesh_shape):
                self._mesh_shape = mesh_shape

            def shard_shape(self, global_shape):
                return tuple(g // m
                             for g, m in zip(global_shape, self._mesh_shape))

        created_arrays = []

        class _FakeArray:

            def __init__(self, shape, dtype, sharding):
                self.shape = shape
                self.dtype = np.dtype(dtype)
                self.ndim = len(shape)
                self.sharding = sharding
                self.block_calls = 0
                created_arrays.append(self)

            def devices(self):
                return {_FakeDevice()}

            def block_until_ready(self):
                self.block_calls += 1
                return self

        state = {
            "base": {
                "decoder": {
                    "layers_0": {
                        "moe": {
                            "routed_experts": {
                                "wo_scale":
                                _FakeArray((512, 1, 4096), np.float32,
                                           _FakeSharding((8, 1, 1))),
                            },
                            "shared_expert": {
                                "wi_0": {
                                    "kernel":
                                    _FakeArray((4096, 1024), np.float32,
                                               _FakeSharding((1, 8))),
                                },
                            },
                        },
                        "cache": {
                            "k":
                            _FakeArray((4, 8), np.float32, _FakeSharding(
                                (1, 1))),
                        },
                    },
                },
                "token_embedder": {
                    "embedding":
                    _FakeArray((248320, 4096), np.float32, _FakeSharding(
                        (8, 1))),
                },
            }
        }
        worker.get_weights_state = MagicMock(return_value=state)

        with patch("tpu_inference.rl.raiden_worker_sync.RaidenWorkerSync"
                   ) as mock_sync_cls:
            mesh_shapes = worker.get_weight_mesh_shapes()
            mock_sync_cls.assert_not_called()

        assert worker._raiden_rl_weight_sync is None
        assert all(a.block_calls == 0 for a in created_arrays)
        assert mesh_shapes == {
            "decoder.layers.0.moe.routed_experts.wo_scale": [8, 1, 1],
            "decoder.layers.0.moe.shared_expert.wi.0.kernel": [1, 8],
            "token_embedder.embedding": [8, 1],
        }

        # Conflicting canonical keys fail loudly instead of silently overwriting.
        conflict_state = {
            "base": {
                "w": _FakeArray((8, 8), np.float32, _FakeSharding((2, 4)))
            },
            "model": {
                "w": _FakeArray((8, 8), np.float32, _FakeSharding((4, 2)))
            },
        }
        worker.get_weights_state = MagicMock(return_value=conflict_state)
        with pytest.raises(RuntimeError, match="ambiguous"):
            worker.get_weight_mesh_shapes()

    def test_raiden_h2d_attaches_round_metrics_without_extra_rpc(
            self, mock_vllm_config):
        worker = self._weight_update_worker(mock_vllm_config)
        fake_sync = MagicMock()
        fake_sync.round_metrics.return_value = {
            "h2h_recv_span_ms": 150.0,
            "h2d_active_ms": 25.0,
            "h2d_span_ms": 140.0,
            "h2d_work_ms": 30.0,
            "h2d_tail_ms": 3.0,
            "delta_validate_ms": 0.0,
            "delta_apply_ms": 0.0,
            "delta_h2d_ms": 0.0,
        }
        raw_checksums = {"__grand_total__": 42.0}
        fake_sync.checksums.return_value = raw_checksums
        worker._raiden_rl_weight_sync = fake_sync

        with patch("tpu_inference.worker.tpu_worker.envs.VERIFY_WEIGHTS",
                   False):
            res = worker.raiden_h2d(uuid=7)
        fake_sync.h2d.assert_called_once_with(uuid=7)
        assert res == {
            "__raiden_metrics__": fake_sync.round_metrics.return_value
        }

        with patch("tpu_inference.worker.tpu_worker.envs.VERIFY_WEIGHTS",
                   True):
            res_verify = worker.raiden_h2d(uuid=8)
        assert res_verify["__grand_total__"] == 42.0
        assert res_verify[
            "__raiden_metrics__"] == fake_sync.round_metrics.return_value
        # checksums() dict is copied rather than mutated in-place.
        assert "__raiden_metrics__" not in raw_checksums

        # Empty metrics omits "__raiden_metrics__".
        fake_sync.round_metrics.return_value = {}
        with patch("tpu_inference.worker.tpu_worker.envs.VERIFY_WEIGHTS",
                   False):
            assert worker.raiden_h2d(uuid=9) == {}

    def test_get_mamba_num_blocks_excludes_spec_scratch_in_align_mode(
            self, mock_vllm_config):
        """TPUWorker.get_mamba_num_blocks returns scheduler-usable blocks
        (excluding runner-owned speculative verify-window scratch slots)."""
        from types import SimpleNamespace

        from tpu_inference.core.mamba_prefix_caching import \
            set_mamba_prefix_caching
        from tpu_inference.runner.kv_cache_manager import KVCacheManager

        worker = TPUWorker(vllm_config=mock_vllm_config,
                           local_rank=0,
                           rank=0,
                           distributed_init_method="test")
        runner = MagicMock()
        runner.vllm_config = mock_vllm_config
        runner.max_num_reqs = 16
        runner.dp_size = 2
        set_mamba_prefix_caching(mock_vllm_config.cache_config, True)
        mock_vllm_config.speculative_config = SimpleNamespace(
            method="ngram", num_speculative_tokens=3)
        runner.kv_cache_manager = KVCacheManager(runner)
        worker.model_runner = runner

        assert worker.get_mamba_num_blocks() is None

        runner.kv_cache_manager.actual_mamba_num_blocks = 200
        # 8 reqs/rank * (3 + 1) = 32 scratch slots/rank -> 64 across 2 DP ranks.
        assert worker.get_mamba_num_blocks() == 136

        set_mamba_prefix_caching(mock_vllm_config.cache_config, False)
        assert worker.get_mamba_num_blocks() == 200
