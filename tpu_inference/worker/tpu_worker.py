# SPDX-License-Identifier: Apache-2.0

import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import jax
import jaxlib
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.kv_transfer import (ensure_kv_transfer_initialized,
                                          has_kv_transfer_group)
from vllm.distributed.parallel_state import (ensure_model_parallel_initialized,
                                             init_distributed_environment)
from vllm.tasks import SupportedTask
from vllm.v1 import utils as vllm_utils
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

from tpu_inference import env_override, envs, utils
from tpu_inference.distributed import jax_parallel_state
from tpu_inference.distributed.jax_parallel_state import get_pp_group
from tpu_inference.distributed.utils import (get_device_topology_order_id,
                                             get_host_ip, get_kv_transfer_port)
from tpu_inference.layers.common.sharding import ShardingConfigManager
from tpu_inference.logger import init_logger
from tpu_inference.models.jax.jax_intermediate_tensor import \
    JaxIntermediateTensors
from tpu_inference.offload.metrics import TPUKVCacheStatsLogger
from tpu_inference.runner.tpu_runner import TPUModelRunner

logger = init_logger(__name__)

# Fallback transformer dimensions when model/scheduler config fields are omitted.
_DEFAULT_MAX_BATCHED_TOKENS = 2048
_DEFAULT_HIDDEN_SIZE = 4096
_DEFAULT_NUM_Q_HEADS = 32
_DEFAULT_HEAD_DIM = 128

# Post-KV-cache XLA compilation headroom constants (per TPU device):
# 1. PJRT keeps the static activation buffer of every compiled power-of-2
#    token bucket (16, 32, ..., max_tokens) resident in HBM simultaneously.
#    The geometric sum_{k=0..K} (max_tokens / 2^k) = (2 - 16/max_tokens) *
#    max_tokens is ~1.95x the largest single-bucket activation buffer.
_MULTI_BUCKET_TEMP_MULTIPLIER = 1.95
# 2. Non-backbone executables compiled after KV cache sizing (lm_head logits,
#    sampling, gather_logprobs over vocab_size, multimodal embed merger, and
#    PJRT HLO program tables) consume ~0.65 GiB per device.
_EXEC_AND_LOGITS_HEADROOM_BYTES = int(0.65 * utils.GBYTES)
# 3. Empirical minimum post-KV-cache compilation footprint on TPU across text +
#    multimodal backbone precompilation and warmup (~2.25 GiB per device).
_MIN_POST_KV_HEADROOM_BYTES = int(2.25 * utils.GBYTES)


def _chips_per_process_bounds(num_chips: int) -> str:
    # A 4-chip TPU tray / sub-slice has a 2x2x1 2D ICI topology rather than 1x4x1.
    if num_chips == 4:
        return "2,2,1"
    return f"1,{num_chips},1"


def _enable_multiple_libtpu_load() -> None:
    # XLA's TryAcquireTpuLock() treats TPU_CHIPS_PER_PROCESS_BOUNDS="2,2,1"
    # as full-host usage and contends on /tmp/libtpu_lockfile when multiple
    # 4-chip worker processes share an 8-chip host unless
    # ALLOW_MULTIPLE_LIBTPU_LOAD is enabled.
    if not os.environ.get("ALLOW_MULTIPLE_LIBTPU_LOAD"):
        os.environ["ALLOW_MULTIPLE_LIBTPU_LOAD"] = "true"


@dataclass
class PPConfig:
    vllm_config: VllmConfig
    rank: int
    ip: str
    prev_worker_ip: str
    pp_world_size: int

    # default env vars for
    # TPU_PROCESS_BOUNDS, TPU_CHIPS_PER_PROCESS_BOUNDS, TPU_VISIBLE_CHIPS
    # if PP is used in single host.
    default_tpu_process_bounds: str = field(init=False)
    default_tpu_chips_per_process_bounds: str = field(init=False)
    default_tpu_visible_chips: str = field(init=False)

    def __post_init__(self):
        # In the isolated stage architecture, each pipeline stage operates
        # as an independent JAX cluster.
        # For single-host PP or multi-host with one host per stage,
        # the cluster size for each stage is 1.

        # Defines the 3D topology of the JAX processes (nodes) in the cluster. Syntax: "a,b,c"
        self.default_tpu_process_bounds = "1,1,1"
        # Defines how many physical TPU chips are allocated to each JAX process. Syntax: "a,b,c"
        self.default_tpu_chips_per_process_bounds = "1,1,1"
        # Specifies the physical IDs of the TPU chips that this specific process is allowed to see and use. Syntax: comma separated ints like "a", "a,b"
        self.default_tpu_visible_chips = f"{self.rank}"

        if self.pp_world_size > 1:
            # We need to know if we are on a 2-core-per-chip (v7) or 1-core-per-chip (v6) system
            from tpu_inference import tpu_info
            cores_per_chip = tpu_info.get_num_cores_per_chip()

            # This tells us how many logical JAX devices (cores) this specific pipeline stage needs. If you are doing Tensor Parallelism (TP) within a stage, total_devices would be the TP size.
            sharding_config: ShardingConfigManager = self.vllm_config.sharding_config
            total_cores_per_stage = sharding_config.total_devices

            # Number of physical chips needed for this stage.
            chips_per_stage = math.ceil(total_cores_per_stage / cores_per_chip)

            if chips_per_stage > 0:
                multihost_backend = envs.TPU_MULTIHOST_BACKEND
                # For multi-host PP, each host is an independent JAX cluster,
                # so chips always start from index 0 on each host.
                start_chip = (0 if multihost_backend == "ray" else self.rank *
                              chips_per_stage)
                end_chip = start_chip + chips_per_stage
                ordered_chips = tpu_info.get_ordered_chip_ids()
                stage_chips = (ordered_chips[start_chip:end_chip]
                               if len(ordered_chips) >= end_chip else range(
                                   start_chip, end_chip))
                self.default_tpu_visible_chips = ",".join(
                    str(i) for i in stage_chips)

                # Set bounds to match the visible chips topology.
                self.default_tpu_chips_per_process_bounds = (
                    _chips_per_process_bounds(chips_per_stage))


_STANDARD_KEYS = frozenset({
    "host_tracer_level",
    "device_tracer_level",
    "python_tracer_level",
})

_ALLOWED_VALUE_CHARS = re.compile(r'^[a-zA-Z0-9_./,:-]*$')
_OPTION_PATTERN = re.compile(r'^([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*(.+)$')


def _parse_option_value(key: str, val: str) -> Any:
    """Parses and infers the type of an option value string.

    Tries to parse the value as a boolean (true/false) or integer. If those fail,
    verifies that the string contains only safe whitelisted characters and returns
    it as-is.
    """
    val_lower = val.lower()
    if val_lower == "true":
        return True
    if val_lower == "false":
        return False
    try:
        return int(val)
    except ValueError:
        if not _ALLOWED_VALUE_CHARS.match(val):
            raise ValueError(f"Invalid characters in option value '{val}' "
                             f"for key '{key}'")
        return val


def _parse_profile_options(
        profile_prefix: Optional[str]
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Parses profile options from a semicolon-separated profile_prefix string.

    This function extracts profiling parameters from the provided profile_prefix
    string and splits them into standard options (which map directly to native
    jax.profiler.ProfileOptions attributes) and advanced/custom options
    (which map to JAX's advanced_configuration dictionary).

    Args:
        profile_prefix: A semicolon-separated string of key-value pairs.
          E.g., "host_tracer_level:3;tpu_num_chips_to_profile_per_task:2;my_custom_option:true"

    Returns:
        A tuple containing two dictionaries:
          1. standard_opts: Dictionaries of parsed option keys and their typed
             values (e.g. bool, int, or str) that match standard JAX options
             (host_tracer_level, device_tracer_level, python_tracer_level).
          2. advanced_opts: Dictionaries of parsed custom option keys and their
             typed values to be passed to JAX's advanced_configuration dictionary.
          E.g., ({"host_tracer_level": 3}, {"tpu_num_chips_to_profile_per_task": 2, "my_custom_option": True})
    """
    if not profile_prefix or not profile_prefix.strip():
        return {}, {}

    if not profile_prefix.isascii():
        raise ValueError("profile_prefix contains non-ASCII characters")

    standard_opts = {}
    advanced_opts = {}

    parts = profile_prefix.split(';')

    for part in parts:
        part = part.strip()
        if not part:
            continue
        match = _OPTION_PATTERN.match(part)
        if not match:
            raise ValueError(f"Invalid profile option format in '{part}'. "
                             "Expected 'key:value' format.")
        key = match.group(1)
        val = match.group(2)

        parsed_val = _parse_option_value(key, val)

        if key in _STANDARD_KEYS:
            standard_opts[key] = parsed_val
        else:
            advanced_opts[key] = parsed_val

    return standard_opts, advanced_opts


class TPUWorker(WorkerBase):

    _weight_update_active: bool = False
    _kv_cache_freed: bool = False
    _raiden_rl_weight_sync: Any = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
        devices=None,
        ip: str = "localhost",
        prev_worker_ip: str = "localhost",
    ):
        super().__init__(
            vllm_config,
            local_rank,
            rank,
            distributed_init_method,
            is_driver_worker=is_driver_worker,
        )

        self.devices = devices if devices is not None else []
        self.device_ranks = set(device.id for device in self.devices
                                if isinstance(device, jaxlib._jax.Device))
        self.pp_config = PPConfig(vllm_config, rank, ip, prev_worker_ip,
                                  self.parallel_config.pipeline_parallel_size)

        # If model_weights is set, and we are in a distributed environment on Ray,
        # the driver might have overwritten `model` to its local cache path.
        # We need to restore it to the original GCS URI (stored in `model_weights`)
        # so this remote worker can pull it.
        if (hasattr(self.model_config, "model_weights")
                and self.model_config.model_weights
                and isinstance(self.model_config.model, str)
                and not os.path.exists(self.model_config.model)):
            logger.info("Restoring model path to GCS URI: %s",
                        self.model_config.model_weights)
            self.model_config.model = self.model_config.model_weights
            self.model_config.model_weights = None

        # Explicitly trigger RunAI download on the worker if needed.
        # This handles downloading config.json and other non-weight files to the
        # worker's local cache before VllmModelWrapper initialization.
        if hasattr(self.model_config, "maybe_pull_model_tokenizer_for_runai"):
            self.model_config.maybe_pull_model_tokenizer_for_runai(
                self.model_config.model, self.model_config.tokenizer)

        # Delay profiler initialization to the start of the profiling.
        # This is because in vLLM V1, MP runtime is initialized before the
        # TPU Worker is initialized. The profiler server needs to start after
        # MP runtime is initialized.
        self.profile_dir = None
        self.vllm_config.profiler_config
        profiler_config = self.vllm_config.profiler_config
        if profiler_config.profiler == "torch" and self.rank < 1 and self.pp_config.pp_world_size == 1:
            if not self.devices or 0 in self.device_ranks:
                # For TPU, we can only have 1 active profiler session for 1 profiler
                # server. So we only profile on rank0.
                self.profile_dir = profiler_config.torch_profiler_dir
                logger.info("Profiling enabled. Traces will be saved to: %s",
                            self.profile_dir)

        # For PP, we use MPMD so we want to profile every worker.
        if self.pp_config.pp_world_size > 1 and profiler_config.profiler == "torch":
            self.profile_dir = os.path.join(
                profiler_config.torch_profiler_dir,
                f"pprank_{self.rank}_ppworldsize_{self.pp_config.pp_world_size}"
            )
            if not self.profile_dir.startswith("gs://"):
                os.makedirs(self.profile_dir, exist_ok=True)

        use_jax_profiler_server = envs.USE_JAX_PROFILER_SERVER
        # Only one instance of profiler is allowed
        if use_jax_profiler_server and self.rank < 1:
            if not self.devices or 0 in self.device_ranks:
                jax_profiler_server_port = envs.JAX_PROFILER_SERVER_PORT
                logger.info(
                    f"Starting JAX profiler server on port {jax_profiler_server_port}"
                )
                jax.profiler.start_server(jax_profiler_server_port)

        # step_counter is used to calculate uuid to transfer intermediate tensors.
        self.step_counter = 0

    def initialize_cache(self, num_gpu_blocks: int,
                         num_cpu_blocks: int) -> None:
        self.cache_config.num_gpu_blocks = num_gpu_blocks
        self.cache_config.num_cpu_blocks = num_cpu_blocks

    def _setup_dp_chip_isolation(self) -> None:
        """Sets libtpu env vars so the process initializes JAX on a subset of
        physical chips. Must run before JAX initializes its TPU backend.
        """
        from tpu_inference import tpu_info

        parallel_config = self.vllm_config.parallel_config
        dp_rank = getattr(parallel_config, "data_parallel_index", 0) or 0

        sharding_config = self.vllm_config.sharding_config
        num_devices = sharding_config.total_devices

        cores_per_chip = tpu_info.get_num_cores_per_chip()
        chips_per_rank = math.ceil(num_devices / cores_per_chip)
        total_chips = tpu_info.get_num_chips()

        start_chip = dp_rank * chips_per_rank
        end_chip = start_chip + chips_per_rank
        if total_chips and end_chip > total_chips:
            raise ValueError(
                f"Multi-process DP rank {dp_rank} needs TPU chips "
                f"[{start_chip}, {end_chip}) but the host only has "
                f"{total_chips} chips. Reduce --data-parallel-size or "
                f"--tensor-parallel-size.")

        ordered_chips = tpu_info.get_ordered_chip_ids()
        rank_chips = (ordered_chips[start_chip:end_chip] if len(ordered_chips)
                      >= end_chip else range(start_chip, end_chip))
        visible_chips = ",".join(str(c) for c in rank_chips)
        chips_bounds = _chips_per_process_bounds(chips_per_rank)
        # Unique libtpu port per rank so the runtimes can coexist on a host.
        tpu_port = jax_parallel_state.BASE_TPU_PROCESS_PORT + dp_rank

        os.environ["TPU_VISIBLE_CHIPS"] = visible_chips
        os.environ["TPU_CHIPS_PER_PROCESS_BOUNDS"] = chips_bounds
        os.environ["TPU_PROCESS_BOUNDS"] = "1,1,1"
        os.environ["TPU_PROCESS_PORT"] = str(tpu_port)
        os.environ["TPU_PROCESS_ADDRESSES"] = f"localhost:{tpu_port}"
        os.environ["CLOUD_TPU_TASK_ID"] = "0"
        _enable_multiple_libtpu_load()
        logger.info(
            "Multi-process DP | rank=%d | TPU_VISIBLE_CHIPS=%s | "
            "TPU_CHIPS_PER_PROCESS_BOUNDS=%s | TPU_PROCESS_PORT=%d", dp_rank,
            visible_chips, chips_bounds, tpu_port)

    def init_device(self,
                    tpu_process_bounds="",
                    tpu_chips_per_process_bounds="",
                    tpu_visible_chips=""):
        # Re-apply LIBTPU_INIT_ARGS after Ray propagates driver env vars and
        # before JAX initializes libtpu.
        env_override.apply_libtpu_env_overrides()

        if (envs.TPU_MULTIPROCESS_DP
                and self.parallel_config.pipeline_parallel_size == 1):
            self._setup_dp_chip_isolation()

        # set tpu visible devices for Jax runtime in PP.
        multihost_backend = envs.TPU_MULTIHOST_BACKEND
        if self.parallel_config.pipeline_parallel_size > 1:
            # Log environment variables for debugging
            tpu_env_vars = [
                "TPU_PROCESS_ADDRESSES",
                "TPU_PROCESS_PORT",
                "CLOUD_TPU_TASK_ID",
                "TPU_PROCESS_BOUNDS",
                "TPU_CHIPS_PER_PROCESS_BOUNDS",
                "TPU_VISIBLE_CHIPS",
                "ALLOW_MULTIPLE_LIBTPU_LOAD",
            ]
            env_dump = {v: os.environ.get(v) for v in tpu_env_vars}
            logger.debug(
                f"TPUWorker | Worker {self.rank} JAX/TPU environment before init_device: {env_dump}"
            )
            if multihost_backend == "ray":
                # For multi-host PP on Ray, isolate each host as its own JAX cluster.
                # This ensures TP collectives work correctly on the local chips
                # despite non-contiguous global ID layouts.
                port = os.environ.get("TPU_PROCESS_PORT", "8476")
                os.environ["TPU_PROCESS_ADDRESSES"] = f"localhost:{port}"
                os.environ["TPU_PROCESS_PORT"] = port
                os.environ["CLOUD_TPU_TASK_ID"] = "0"
            else:
                # Single host PP logic
                tpu_ports = [
                    jax_parallel_state.BASE_TPU_PROCESS_PORT + i
                    for i in range(self.pp_config.pp_world_size)
                ]
                os.environ["TPU_PROCESS_ADDRESSES"] = ",".join(
                    [f"localhost:{port}" for port in tpu_ports])
                os.environ["TPU_PROCESS_PORT"] = f"{tpu_ports[self.rank]}"
                os.environ["CLOUD_TPU_TASK_ID"] = f"{self.rank}"
                _enable_multiple_libtpu_load()

            os.environ[
                "TPU_PROCESS_BOUNDS"] = tpu_process_bounds \
                    if tpu_process_bounds \
                        else self.pp_config.default_tpu_process_bounds
            os.environ[
                "TPU_CHIPS_PER_PROCESS_BOUNDS"] = tpu_chips_per_process_bounds \
                    if tpu_chips_per_process_bounds \
                        else self.pp_config.default_tpu_chips_per_process_bounds

            # If TPU_VISIBLE_CHIPS is already set (e.g. by Ray), keep it.
            # Otherwise use the default from pp_config.
            if not tpu_visible_chips:
                tpu_visible_chips = os.environ.get("TPU_VISIBLE_CHIPS")
            os.environ[
                "TPU_VISIBLE_CHIPS"] = tpu_visible_chips \
                    if tpu_visible_chips \
                        else self.pp_config.default_tpu_visible_chips

            env_dump = {v: os.environ.get(v) for v in tpu_env_vars}
            logger.debug(
                f"TPUWorker | Worker {self.rank} JAX/TPU environment after init_device: {env_dump}"
            )

        if not self.devices:
            sharding_config: ShardingConfigManager = self.vllm_config.sharding_config
            device_indexes = sharding_config.device_indexes
            if device_indexes is not None and len(device_indexes) > 0:
                # Enforcing the devices sequence to be consistent with the specified device indexes
                all_local_devices = jax.local_devices()
                device_dict = {
                    device.id: device
                    for device in all_local_devices
                }
                self.devices = []
                for device_index in device_indexes:
                    device = device_dict[device_index]
                    if device is None:
                        raise KeyError(
                            f"Device index {device_index} not found in "
                            f"jax.local_devices() with IDs {list(device_dict.keys())}!"
                        )
                    self.devices.append(device)
                assert len(self.devices) >= sharding_config.total_devices
                self.devices = self.devices[:sharding_config.total_devices]
            else:
                if self.pp_config.pp_world_size > 1:
                    # We only support a mixed tp + pp scenario that tp size is
                    #  smaller or equals the total TPUs in one node
                    # say: we have 4 nodes with 4 TPUs each, we can only do pp:4, tp:4, but not pp:2, tp:8
                    assert jax.local_device_count(
                    ) >= sharding_config.total_devices
                    self.devices = jax.local_devices()[:sharding_config.
                                                       total_devices]
                else:
                    # In a multi-host distributed env, say: Ray, local_device count may smaller
                    # than the total devices, we just choose the smaller set here.
                    self.devices = jax.devices()[:sharding_config.
                                                 total_devices]

        # Initialize the vLLM distribution layer as a single chip environment,
        # we'll swap the model's parallel modules with TPU SPMD equivalents.
        #
        # For MoE under MPMD, vllm keeps parallel_config.data_parallel_size = N
        # inside each spawned engine (so DPEngineCoreProc can coordinate across
        # DP ranks). Without this guard, init_distributed_environment would see
        # data_parallel_size > 1 and override our file:// init into a cross-DP
        # gloo PG of size DP*TP, but only DP processes exist — TP=N is internal
        # JAX sharding — so the gloo TCPStore blocks forever waiting for the
        # missing TP-partner ranks. Force a singleton view for this init only.
        saved_dp_size = self.parallel_config.data_parallel_size
        self.parallel_config.data_parallel_size = 1
        try:
            with set_current_vllm_config(self.vllm_config):
                # Close the file descriptor returned by mkstemp to prevent a resource leak.
                # In multihost environments, leaving this fd open on Host 0 (which runs both
                # Ray GCS and the engine core) can conflict with Gloo's file locking and socket
                # binding, resulting in a startup hang.
                fd, temp_file = tempfile.mkstemp()
                os.close(fd)
                init_distributed_environment(
                    world_size=1,
                    rank=0,
                    local_rank=0,
                    distributed_init_method=f"file://{temp_file}",
                    backend="gloo",
                )
                ensure_model_parallel_initialized(
                    tensor_model_parallel_size=1,
                    pipeline_model_parallel_size=1,
                )
        finally:
            self.parallel_config.data_parallel_size = saved_dp_size

        pp_rank = 0 if self.parallel_config.pipeline_parallel_size == 1 else self.rank
        jax_parallel_state.init_pp_distributed_environment(
            self.pp_config.ip,
            pp_rank,
            self.parallel_config.pipeline_parallel_size,
            self.devices[0],
            need_pp=self.parallel_config.pipeline_parallel_size > 1)

        is_first_rank = True
        is_last_rank = True
        self.topology_order_id = self.rank
        if self.parallel_config.pipeline_parallel_size > 1:
            is_first_rank = self.rank == 0
            is_last_rank = self.rank == self.pp_config.pp_world_size - 1
        else:
            # topology_order_id is used to determine the KV cache
            # mapping between P/D workers
            if multihost_backend == "ray":
                self.topology_order_id = get_device_topology_order_id(
                    jax.local_devices(), jax.devices())

        self.model_runner = TPUModelRunner(self.vllm_config, self.devices,
                                           self.rank, is_first_rank,
                                           is_last_rank)
        logger.info(f"Init worker | "
                    f"rank={self.rank} | "
                    f"is_first_rank={is_first_rank} | "
                    f"is_last_rank={is_last_rank} | "
                    f"topology_order_id={self.topology_order_id} | "
                    f"is_driver_worker={self.is_driver_worker} | "
                    f"hbm={utils.hbm_usage_gb(self.devices)}GiB |"
                    f"self.devices={self.devices} | "
                    f"total devices={jax.devices()} | "
                    f"local_devices={jax.local_devices()}")
        vllm_utils.report_usage_stats(self.vllm_config)

        # Initialize the background metrics logger ONLY if KV offloading is enabled
        self.stats_logger = None
        if self.vllm_config.kv_transfer_config is not None:
            kv_transfer_config = self.vllm_config.kv_transfer_config
            is_offload_connector = (
                (kv_transfer_config.kv_connector == "TPUOffloadConnector"
                 and kv_transfer_config.kv_connector_module_path
                 == "tpu_inference.offload.tpu_offload_connector")
                or (kv_transfer_config.kv_connector == "RaidenOffloadConnector"
                    and kv_transfer_config.kv_connector_module_path
                    == "tpu_inference.offload.raiden_offload_connector"))
            if is_offload_connector:

                # Start the background thread (logging every TPU_OFFLOAD_METRICS_LOG_INTERVAL seconds)
                self.stats_logger = TPUKVCacheStatsLogger(
                    log_interval=envs.TPU_OFFLOAD_METRICS_LOG_INTERVAL,
                    model_name=self.model_config.model,
                    device_type=self.device_config.device_type)
                logger.info(
                    f"TPUKVCacheStatsLogger initialized on worker rank {self.rank}."
                )

    def initialize_pp_transfer_connect(self):
        if self.rank == 0:
            return
        jax_parallel_state.connect(self.pp_config.prev_worker_ip,
                                   self.rank - 1)

    def _estimate_post_kv_cache_headroom_bytes(self) -> int:
        """Estimate minimum per-device HBM headroom required after KV cache
        allocation for backbone XLA executables and peak prefill activations.

        Honors `envs.TPU_POST_KV_HEADROOM_GB` when set (`0` disables headroom
        reservation; a positive value overrides the per-device GiB budget).
        """
        override_gb = envs.TPU_POST_KV_HEADROOM_GB
        if override_gb is not None:
            if not math.isfinite(override_gb) or override_gb < 0:
                raise ValueError(
                    "TPU_POST_KV_HEADROOM_GB must be a finite non-negative "
                    f"number, got {override_gb!r}.")
            return int(override_gb * utils.GBYTES)

        def _safe_int(val: Any, default: int) -> int:
            return int(val) if type(val) in (int,
                                             float) and val > 0 else default

        hf_cfg = getattr(self.model_config, "hf_config", None)
        hf_text_cfg = (getattr(self.model_config, "hf_text_config", None)
                       or getattr(hf_cfg, "text_config", None) or hf_cfg)
        if type(getattr(hf_text_cfg, "hidden_size", None)) not in (int, float):
            return 0

        max_tokens = _safe_int(
            getattr(self.scheduler_config, "max_num_batched_tokens",
                    _DEFAULT_MAX_BATCHED_TOKENS),
            _DEFAULT_MAX_BATCHED_TOKENS,
        )
        tp_size = _safe_int(
            getattr(self.parallel_config, "tensor_parallel_size", 1), 1)
        hidden_size = _safe_int(getattr(hf_text_cfg, "hidden_size", None),
                                _DEFAULT_HIDDEN_SIZE)
        layer_cfgs = ((getattr(hf_text_cfg, "per_layer_config", None) or
                       (hf_text_cfg, )) if getattr(
                           hf_text_cfg, "is_heterogeneous", False) is True else
                      (hf_text_cfg, ))
        dtype_bytes = 2  # bfloat16 activations
        dense_inter_size = max(
            _safe_int(getattr(lc, "intermediate_size", None), 0)
            for lc in layer_cfgs)
        moe_act_bytes = 0
        for lc in layer_cfgs:
            moe_inter = _safe_int(getattr(lc, "moe_intermediate_size", None),
                                  0)
            top_k = _safe_int(
                getattr(lc, "top_k_experts", None)
                or getattr(lc, "num_experts_per_tok", None), 0)
            num_experts = _safe_int(
                getattr(lc, "num_experts", None)
                or getattr(lc, "num_local_experts", None), 0)
            if moe_inter > 0 and top_k > 0 and num_experts > 1:
                # Permuted routed hidden input + output (2 * top_k * hidden)
                # plus TP-sharded Gate+Up+Down intermediates (3 * top_k * moe_inter).
                moe_act_bytes = max(
                    moe_act_bytes,
                    max_tokens * top_k *
                    (hidden_size * 2 + max(1, (3 * moe_inter) // tp_size)) *
                    dtype_bytes,
                )
        if dense_inter_size == 0 and moe_act_bytes == 0:
            dense_inter_size = max(
                _safe_int(getattr(lc, "moe_intermediate_size", None),
                          hidden_size * 4) for lc in layer_cfgs)
        num_q_heads = max(
            _safe_int(getattr(lc, "num_attention_heads", None),
                      _DEFAULT_NUM_Q_HEADS) for lc in layer_cfgs)
        head_dim = max(
            _safe_int(
                getattr(lc, "global_head_dim", None)
                or getattr(lc, "head_dim", None),
                hidden_size // max(1, num_q_heads) or _DEFAULT_HEAD_DIM,
            ) for lc in layer_cfgs)
        # Gate+Up output (2 * inter_size) + Gelu*Up input to Down (1 * inter_size)
        mlp_act_bytes = (max_tokens * max(1,
                                          (3 * dense_inter_size) // tp_size) *
                         dtype_bytes if dense_inter_size > 0 else 0)
        attn_act_bytes = (max_tokens * max(1, num_q_heads // tp_size) *
                          head_dim * dtype_bytes * 2)
        residual_bytes = max_tokens * hidden_size * dtype_bytes * 2
        single_bucket_temp_bytes = (mlp_act_bytes + moe_act_bytes +
                                    attn_act_bytes + residual_bytes)
        all_buckets_temp_bytes = int(_MULTI_BUCKET_TEMP_MULTIPLIER *
                                     single_bucket_temp_bytes)
        return max(_MIN_POST_KV_HEADROOM_BYTES,
                   all_buckets_temp_bytes + _EXEC_AND_LOGITS_HEADROOM_BYTES)

    def determine_available_memory(self) -> int:
        gpu_memory_utilization = self.cache_config.resolved_gpu_memory_utilization
        hbm_usage = utils.hbm_usage_bytes(self.devices)
        total_hbm_limit = total_hbm_used = 0
        for used, limit in hbm_usage:
            total_hbm_used += used
            total_hbm_limit += limit

        total_hbm_limit_cap = total_hbm_limit * gpu_memory_utilization
        # On GPU, vLLM runs profile_run() inside determine_available_memory()
        # and subtracts peak activation + compilation memory from
        # requested_memory (total_hbm_limit * gpu_memory_utilization).
        # On TPU, XLA compilation of backbone buckets and sampling/logprobs
        # runs *after* determine_available_memory() (in initialize_from_config
        # and compile_or_warm_up_model), so total_hbm_used here reflects only
        # model weights. When the unreserved HBM above total_hbm_limit_cap is
        # smaller than the required post-KV-cache compilation headroom, deduct
        # the shortfall so XLA compilation does not OOM.
        post_kv_headroom_bytes = (
            self._estimate_post_kv_cache_headroom_bytes() * len(hbm_usage))
        unreserved_hbm_bytes = max(0.0, total_hbm_limit - total_hbm_limit_cap)
        headroom_shortfall_bytes = max(
            0.0, post_kv_headroom_bytes - unreserved_hbm_bytes)
        if headroom_shortfall_bytes > 0:
            logger.info(
                "Post-KV-cache XLA compilation headroom (%.2f GiB) exceeds "
                "unreserved HBM (%.2f GiB) at gpu_memory_utilization=%.2f; "
                "reserving %.2f GiB from available KV cache memory.",
                post_kv_headroom_bytes / utils.GBYTES,
                unreserved_hbm_bytes / utils.GBYTES,
                gpu_memory_utilization,
                headroom_shortfall_bytes / utils.GBYTES,
            )
        total_hbm_avail = int(total_hbm_limit_cap - total_hbm_used -
                              headroom_shortfall_bytes)

        total_hbm_limit_gb = round(total_hbm_limit / utils.GBYTES, 2)
        total_hbm_limit_cap_gb = round(total_hbm_limit_cap / utils.GBYTES, 2)
        total_hbm_used_gb = round(total_hbm_used / utils.GBYTES, 2)
        stage_buffer_size_bytes = 0

        if self.vllm_config.kv_transfer_config is not None:
            kv_transfer_config = self.vllm_config.kv_transfer_config
            is_offload_connector = (
                (kv_transfer_config.kv_connector == "TPUOffloadConnector"
                 and kv_transfer_config.kv_connector_module_path
                 == "tpu_inference.offload.tpu_offload_connector")
                or (kv_transfer_config.kv_connector == "RaidenOffloadConnector"
                    and kv_transfer_config.kv_connector_module_path
                    == "tpu_inference.offload.raiden_offload_connector"))
            if is_offload_connector:
                # If kv offloading is enabled, we need to account for the memory used by the KV transfer buffer.
                staging_buffer_pages = envs.TPU_OFFLOAD_NUM_STAGING_BLOCKS

                # TODO: verify page_size_bytes
                layer_configs = self.get_kv_cache_layer_configs()
                num_layers = len(layer_configs)
                assert len(layer_configs) >= 1
                # TODO: hybrid-kv is not supported yet.
                _layer_name, _layer_cfg = next(iter(layer_configs.items()))
                vllm_page_size_bytes = _layer_cfg.spec.page_size_bytes
                # rpa_page_size_bytes = get_rpa_page_size_bytes(self.model_runner.mesh,
                #                                             kv_cache_specs)
                stage_buffer_size_bytes = staging_buffer_pages * num_layers * vllm_page_size_bytes

                total_hbm_avail = total_hbm_avail - stage_buffer_size_bytes
                logger.info(
                    f"  ALERT: KV offloading enabled. Deducting {stage_buffer_size_bytes} Bytes ({staging_buffer_pages} pages) from available HBM for staging buffer."
                )

        total_hbm_avail_gb = round(total_hbm_avail / utils.GBYTES, 2)

        logger.info(f"Memory statistics | "
                    f"{total_hbm_limit_gb=}GiB | "
                    f"{total_hbm_limit_cap_gb=}GiB | "
                    f"{total_hbm_used_gb=}GiB | "
                    f"{total_hbm_avail_gb=}GiB")

        if total_hbm_avail <= 0:
            if (headroom_shortfall_bytes > 0 and total_hbm_limit_cap -
                    total_hbm_used - stage_buffer_size_bytes > 0):
                post_kv_headroom_gb = round(
                    post_kv_headroom_bytes / utils.GBYTES, 2)
                shortfall_excess_gb = round(
                    (total_hbm_used + stage_buffer_size_bytes +
                     post_kv_headroom_bytes - total_hbm_limit) / utils.GBYTES,
                    2)
                stage_msg = (
                    f" plus KV offload staging buffer "
                    f"({round(stage_buffer_size_bytes / utils.GBYTES, 2)}GiB)"
                    if stage_buffer_size_bytes > 0 else "")
                raise ValueError(
                    f"{total_hbm_used_gb=}GiB{stage_msg} plus post-KV-cache "
                    f"XLA compilation headroom ({post_kv_headroom_gb}GiB) "
                    f"exceeds {total_hbm_limit_gb=}GiB by "
                    f"{shortfall_excess_gb}GiB. Raising "
                    f"--gpu-memory-utilization cannot reclaim this headroom; "
                    f"consider lowering --max-num-batched-tokens, increasing "
                    f"tensor parallelism, or setting "
                    f"TPU_POST_KV_HEADROOM_GB=0 to opt out.")
            raise ValueError(f"{total_hbm_used_gb=}GiB exceeds "
                             f"{total_hbm_limit_cap_gb=}GiB by "
                             f"{-total_hbm_avail_gb}GiB. Please consider "
                             f"increasing --gpu-memory-utilization from "
                             f"{gpu_memory_utilization} to a larger value.")
        return total_hbm_avail

    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
    ) -> Optional[ModelRunnerOutput]:
        # NOTE: This method intentionally returns a concrete vLLM type, which
        # violates the pure abstract contract of the base class. This is a
        # deliberate, temporary compromise for the same reasons outlined in
        # the `get_kv_cache_layer_configs` method.
        if self.parallel_config.pipeline_parallel_size == 1 or self.rank == 0:
            intermediate_tensors = None
        else:
            # receive intermediate tensors
            uuid = self.model_runner.get_uuid_for_jax_transfer(
                scheduler_output, self.rank - 1, self.step_counter)
            # TODO: this method might only works for vllm model, not sure about jax models.
            tensor_spec = self.model_runner.get_intermediate_tensor_spec(
                scheduler_output)
            intermediate_tensors_dict = get_pp_group().recv_tensor_dict(
                uuid, tensor_spec)
            intermediate_tensors = JaxIntermediateTensors(
                intermediate_tensors_dict)

        output = self.model_runner.execute_model(scheduler_output,
                                                 intermediate_tensors)

        if isinstance(output, JaxIntermediateTensors):
            assert self.parallel_config.pipeline_parallel_size > 1
            assert not get_pp_group().is_last_rank
            # send intermediate tensors
            uuid = self.model_runner.get_uuid_for_jax_transfer(
                scheduler_output, self.rank, self.step_counter)
            get_pp_group().send_tensor_dict(uuid, output.tensors)
            self.step_counter += 1
            return None
        else:
            self.step_counter += 1
            # With a connector, the scheduler expects output from all workers
            # TODO: Figure out if this is ok after https://github.com/vllm-project/vllm/pull/26866
            if has_kv_transfer_group():
                return output
            return output if self.is_driver_worker else None

    def sample_tokens(self,
                      grammar_output: GrammarOutput) -> ModelRunnerOutput:
        return self.model_runner.sample_tokens(grammar_output)

    def take_draft_token_ids(self) -> Optional[DraftTokenIds]:
        return self.model_runner.take_draft_token_ids()

    def execute_dummy_batch(self) -> None:
        # DPEngineCoreProc (used for MoE) invokes this when this rank is idle
        # while other DP ranks have work, to keep ranks in lockstep across any
        # cross-DP collective inside the model step. In MPMD on TPU, JAX has
        # data_parallelism=1 inside each process, so the model step contains
        # no cross-DP collective and no sync work is required here.
        return

    def profile(self,
                is_start: bool = True,
                profile_prefix: str | None = None):
        if is_start:
            standard_opts, advanced_opts = _parse_profile_options(
                profile_prefix)
            options = jax.profiler.ProfileOptions()
            # default: https://docs.jax.dev/en/latest/profiling.html#general-options
            options.python_tracer_level = envs.PYTHON_TRACER_LEVEL

            # Enable strict validation of experimental options by default. If an
            # unrecognized configuration is passed, JAX/libtpu will raise a
            # runtime initialization error instead of silently ignoring it.
            # Users can opt-out by passing 'check_experimental_options:false'.
            advanced_config = {
                "check_experimental_options": True,
            }
            if envs.PROFILE_SINGLE_DEVICE:
                advanced_config.update({
                    "tpu_num_chips_to_profile_per_task": 1,
                    "tpu_num_sparse_cores_to_trace": 1,
                    "tpu_num_sparse_core_tiles_to_trace": 1,
                })

            # Override with parsed options
            for key, val in standard_opts.items():
                if hasattr(options, key):
                    setattr(options, key, val)

            advanced_config.update(advanced_opts)
            if advanced_config:
                options.advanced_configuration = advanced_config

            jax.profiler.start_trace(self.profile_dir,
                                     profiler_options=options)
        else:
            jax.profiler.stop_trace()

    def load_model(self) -> None:
        self.model_runner.load_model()

    def compile_or_warm_up_model(self) -> CompilationTimes:
        self.model_runner.capture_model()
        # Reset the seed to ensure that the random state is not affected by
        # the model initialization and profiling.
        self.model_runner._init_random()
        return CompilationTimes(
            language_model=self.compilation_config.compilation_time,
            encoder=0.0,
        )

    def get_model(self):
        return self.model_runner.get_model()

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        return self.model_runner.get_supported_tasks()

    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        # NOTE: This method intentionally returns a concrete vLLM type, which
        # violates the pure abstract contract of the base class. This is a
        # deliberate, temporary compromise.
        #
        # The vLLM executor that calls this method expects the concrete
        # `vllm.KVCacheLayerConfig` object to perform its own internal logic.
        return self.model_runner.get_kv_cache_layer_configs()

    def get_mamba_num_blocks(self) -> int | None:
        """Return scheduler-usable mamba blocks allocated by this worker.

        Excludes runner-owned spec-decode scratch rows in align mode; None if
        the model has no mamba layers. Read over `collective_rpc`.
        """
        kv_cache_manager = self.model_runner.kv_cache_manager
        if kv_cache_manager.actual_mamba_num_blocks is None:
            return None
        return kv_cache_manager.scheduler_mamba_num_blocks(
            kv_cache_manager.actual_mamba_num_blocks)

    def get_num_gpu_blocks_override(self) -> int | None:
        return self.model_runner.cache_config.num_gpu_blocks_override

    def get_kv_connector_handshake_metadata(self) -> dict | None:
        """Get KV connector metadata from this worker if available."""
        # NOTE: we are not using it right now.
        return

    def initialize_from_config(
        self,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        """Allocate GPU KV cache with the specified kv_cache_config."""
        # Precompile functions with large vocab_size tensors before allocating KV cache to avoid OOM
        if not (envs.SKIP_JAX_PRECOMPILE or
                (hasattr(self.model_runner.model_config, "enforce_eager")
                 and self.model_runner.model_config.enforce_eager)):
            self.model_runner.compilation_manager._precompile_sampling()
            self.model_runner.compilation_manager._precompile_gather_logprobs()
            self.model_runner.compilation_manager._flush_compilations()

        # Init kv cache connector here, because it requires `kv_cache_config`.
        ensure_kv_transfer_initialized(self.vllm_config, kv_cache_config)

        self.model_runner.initialize_kv_cache(kv_cache_config,
                                              self.topology_order_id)

    def get_node_kv_ip_port(self) -> tuple[int, str, int]:
        ip = get_host_ip()
        port = get_kv_transfer_port()
        return (int(self.topology_order_id), ip, int(port))

    def init_weight_transfer_engine(self, init_info: Dict[str, Any]) -> None:
        """Prepare the transport.

        Binds this worker's live weights to Raiden's `WeightSynchronizer`
        so subsequent `raiden_h2d`/`get_raiden_metadata` calls have
        something to operate on.
        """
        logger.info("init_weight_transfer_engine: %s", sorted(init_info or {}))
        bind_kwargs: Dict[str, Any] = {}
        if init_info and init_info.get("delta_layers") is not None:
            bind_kwargs["delta_layers"] = init_info["delta_layers"]
        self.bind_raiden_sync(
            worker_index=init_info.get("worker_index", 0),
            parallelism=init_info.get("parallelism", 4),
            job_name=init_info.get("job_name", "rollout"),
            **bind_kwargs,
        )

    def start_weight_update(self, free_kv_cache: bool = True) -> None:
        """Open a weight update session.

        Freeing the KV cache is on by default: an incoming set of weights
        roughly doubles peak HBM, and decoding from KV computed under the old
        weights is incorrect. `finish_weight_update` reallocates it.

        The prefix cache is scheduler-side and cannot be dropped here, so
        callers must `reset_prefix_cache()` first -- otherwise the scheduler
        serves hits from blocks this frees.
        """
        if self._weight_update_active:
            raise RuntimeError(
                "start_weight_update called while an update is already "
                "active. Call finish_weight_update first.")
        if free_kv_cache:
            self.model_runner.delete_kv_cache()
        self._kv_cache_freed = free_kv_cache
        self._weight_update_active = True

    def update_weights(self, update_info: Dict[str, Any]) -> None:
        """No-op. Tunix writes into the exposed vLLM model weights directly, and
        Raiden's receiver auto-H2Ds on receipt. The phase is kept because
        vLLM's contract has it.
        """
        logger.info(
            "update_weights is a no-op on TPU; weights are applied "
            "out-of-band (%s).", sorted(update_info or {}))

    def finish_weight_update(self) -> None:
        """Close the session and restore serving state."""
        self._weight_update_active = False
        if self._kv_cache_freed:
            self.model_runner.reinitialize_kv_cache()
            self._kv_cache_freed = False

    def delete_kv_cache(self) -> None:
        self.model_runner.delete_kv_cache()

    def reinitialize_kv_cache(self) -> None:
        self.model_runner.reinitialize_kv_cache()

    def get_weights_state(self) -> Any:
        """Builds the weight PyTree (possibly `nnx.State`) from the runner.

        Same-process callers only -- the result can hold live TPU arrays,
        unserializable over collective_rpc. Used directly by same-process
        callers, and by `bind_raiden_sync` to bind Raiden in-process.
        Cross the collective_rpc boundary via `bind_raiden_sync` /
        `get_raiden_metadata` instead.
        """
        from tpu_inference.rl import \
            raiden_worker_sync  # pylint: disable=g-import-not-at-top

        return raiden_worker_sync.extract_weight_state(
            getattr(self.model_runner, "state", None),
            getattr(self.model_runner, "model", None),
        )

    def get_weight_mesh_shapes(self) -> Dict[str, List[int]]:
        """Returns bindable weights' logical mesh shapes by canonical name.

        Read-only and side-effect-free: inspects live weight shardings directly
        without constructing or binding `RaidenWorkerSync`, so the orchestrator
        can align trainer sharding before the first Raiden round.
        """
        from tpu_inference.rl import \
            raiden_worker_sync  # pylint: disable=g-import-not-at-top

        return raiden_worker_sync.weight_mesh_shapes(self.get_weights_state())

    def _require_raiden_sync(self, op: str) -> Any:
        sync = self._raiden_rl_weight_sync
        if sync is None:
            raise RuntimeError(f"bind_raiden_sync must run before {op}.")
        return sync

    def bind_raiden_sync(
            self,
            worker_index: int = 0,
            parallelism: int = 4,
            job_name: str = "rollout",
            auto_h2d: Optional[bool] = None,
            delta_layers: Optional[Mapping[str, Any]] = None) -> dict:
        """Binds this worker's live weights to Raiden and returns wire-safe
        registration metadata (never the arrays).

        `delta_layers` is fixed after the first bind: passing `None` on rebind
        keeps the existing configuration, while passing a mapping (including
        `{}` to assert delta sync is off) must resolve to the same bound
        layers and options or `RuntimeError` is raised.
        """
        from tpu_inference.rl import \
            raiden_worker_sync  # pylint: disable=g-import-not-at-top

        state = self.get_weights_state()
        worker_idx = worker_index if worker_index != 0 else getattr(
            self, "rank", 0)
        if self._raiden_rl_weight_sync is None:
            sync_kwargs: Dict[str, Any] = {}
            if delta_layers is not None:
                sync_kwargs["delta_layers"] = delta_layers
            sync = raiden_worker_sync.RaidenWorkerSync(
                job_name=job_name,
                worker_index=worker_idx,
                parallelism=parallelism,
                auto_h2d=auto_h2d,
                **sync_kwargs,
            )
            sync.bind(state, auto_h2d=auto_h2d)
            self._raiden_rl_weight_sync = sync
        else:
            if delta_layers is not None:
                self._raiden_rl_weight_sync.validate_rebind_delta_layers(
                    delta_layers)
            # Re-bind: the transport is reused, but the caller may have moved
            # this worker to a different Raiden job (per-replica job names), and
            # metadata_dict() would otherwise re-register under the stale one.
            self._raiden_rl_weight_sync.job_name = job_name
            self._raiden_rl_weight_sync.worker_index = worker_idx
            self._raiden_rl_weight_sync.bind(state, auto_h2d=auto_h2d)
        return self._raiden_rl_weight_sync.metadata_dict()

    def refresh_model_state_leaves(self) -> None:
        """Re-points the runner's dispatch view at the freshly synced weights.

        `model_fn` takes `state_leaves` as its first argument; it is derived
        from `state` at load time and goes stale once the weights behind
        `state` are replaced.
        """
        self.model_runner.refresh_state_leaves()

    def get_raiden_metadata(self) -> dict:
        """Re-fetches the current binding's wire-safe metadata without rebinding."""
        return self._require_raiden_sync("get_raiden_metadata").metadata_dict()

    def raiden_h2d(self, uuid: Optional[int] = None) -> dict:
        """Blocks until the transfer that just landed is visible on-device.

        Returns tensor checksums when `VERIFY_WEIGHTS=true`, plus optional
        receiver-side transfer metrics under `"__raiden_metrics__"`.
        """
        sync = self._require_raiden_sync("raiden_h2d")
        sync.h2d(uuid=uuid)
        out: dict = dict(sync.checksums()) if envs.VERIFY_WEIGHTS else {}
        getter = getattr(sync, "round_metrics", None)
        if callable(getter):
            metrics = getter()
            if isinstance(metrics, dict) and metrics:
                out["__raiden_metrics__"] = metrics
        return out

    def raiden_metrics(self) -> dict:
        return self._require_raiden_sync("raiden_metrics").metrics()

    def reset_encoder_cache(self) -> None:
        self.model_runner.reset_encoder_cache()

    def synchronize_device(self) -> None:
        """Block until in-flight device work completes."""
        jax.effects_barrier()

    def sleep(self, level: int = 1) -> None:
        raise NotImplementedError(
            "Sleep mode is not supported on TPU: there is no analogue of "
            "CUDA's virtual-memory allocator for offloading weights. Use "
            "`pause_generation()` to stop scheduling (equivalent to sleep "
            "level 0), and the weight-update session "
            "(`start_weight_update`/`finish_weight_update`) to release and "
            "restore KV cache memory.")

    def wake_up(self, tags: list[str] | None = None) -> None:
        raise NotImplementedError(
            "Sleep mode is not supported on TPU; see TPUWorker.sleep.")

    def add_lora(self, lora_request: Any) -> bool:
        return self.model_runner.add_lora(lora_request)

    def remove_lora(self, lora_id: int) -> bool:
        return self.model_runner.remove_lora(lora_id)

    def list_loras(self) -> set[int]:
        return self.model_runner.list_loras()

    def pin_lora(self, lora_id: int) -> bool:
        return self.model_runner.pin_lora(lora_id)
