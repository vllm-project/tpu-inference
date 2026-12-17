# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project

import functools
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    JAX_PLATFORMS: str = ""
    TPU_ACCELERATOR_TYPE: str | None = None
    TPU_NAME: str | None = None
    TPU_WORKER_ID: str | None = None
    TPU_MULTIHOST_BACKEND: str = ""
    TPU_MULTIPROCESS_DP: bool | None = None
    PREFILL_SLICES: str = ""
    DECODE_SLICES: str = ""
    SKIP_JAX_PRECOMPILE: bool = False
    VLLM_XLA_CHECK_RECOMPILATION: bool = False
    MODEL_IMPL_TYPE: str = "auto"
    DRAFT_MODEL_IMPL_TYPE: str = "auto"
    NEW_MODEL_DESIGN: bool = False
    PHASED_PROFILING_DIR: str = ""
    AGGREGATED_STATS_DIR: str = ""
    PYTHON_TRACER_LEVEL: int = 1
    USE_MOE_EP_KERNEL: bool = False
    RAGGED_GATHER_REDUCE_VERSION: str = "v3"
    USE_UNFUSED_MEGABLOCKS: bool = False
    USE_DENSE_MOE: bool = False
    NUM_SLICES: int = 1
    RAY_USAGE_STATS_ENABLED: bool = False
    ENABLE_QUANTIZED_MATMUL_KERNEL: bool = False
    REQUANTIZE_BLOCK_SIZE: int | None = None
    REQUANTIZE_WEIGHT_DTYPE: str = "float8_e4m3fn"
    BF16_LINEAR_REQUANTIZE_PATTERNS: list[str] = []
    BF16_LINEAR_REQUANTIZE_WEIGHT_DTYPE: str = "float8_e4m3fn"
    BF16_LINEAR_REQUANTIZE_BLOCK_SIZE: int | None = None
    MOE_REQUANTIZE_BLOCK_SIZE: int | None = None
    MOE_REQUANTIZE_WEIGHT_DTYPE: str = ""
    MOE_REQUANTIZE_CLIP_PERCENTILE: float | None = None
    MOE_STAGE_WEIGHTS_ON_HOST: bool = False
    ATTN_BUCKETIZED_NUM_REQS: bool = False
    ATTN_CUSTOM_NUM_REQS_BUCKETS: list[int] = []
    LAYOUT_Q_PROJ_AS_NDH: bool = False
    USE_JAX_PROFILER_SERVER: bool = False
    JAX_PROFILER_SERVER_PORT: int = 9999
    CONTINUE_DECODE_EOS_CHECK_INTERVAL: int = 1
    USE_BATCHED_RPA_KERNEL: bool = False
    USE_BATCHED_RPA_SEQ_ON_LANE: bool = False
    DCP_PROJ_REPLICATE: bool = True
    # Optional operator override for the RPA v3 kernel block sizes, one per
    # case. Each is a comma-separated 4-tuple (bq_sz, bkv_sz, bq_csz, bkv_csz).
    # Empty (default) = use the built-in tuned/heuristic sizes.
    RPA_V3_DECODE_BLOCK_SIZES: list[int] = []
    RPA_V3_PREFILL_BLOCK_SIZES: list[int] = []
    RPA_V3_MIXED_BLOCK_SIZES: list[int] = []
    FORCE_MOE_RANDOM_ROUTING: bool = False
    JITTED_MM_MODULE_KEYS: list[str] = []
    REGISTER_MM_MODULE_CUSTOM_PYTREE_CLASSES: list[str] = []
    MOE_ALL_GATHER_ACTIVATION_DTYPE: str = ""
    TPU_OFFLOAD_SKIP_JAX_PRECOMPILE: bool = False
    TPU_OFFLOAD_DECODE_SAVE: bool = False
    TPU_OFFLOAD_NUM_CPU_CHUNKS: int = 1024
    TPU_OFFLOAD_NUM_STAGING_BLOCKS: int = 128
    TPU_OFFLOAD_SAVE_THREADS: int = 1
    TPU_OFFLOAD_BATCHED_SAVE: bool = False
    TPU_OFFLOAD_METRICS_LOG_INTERVAL: int = 5
    TPU_OFFLOAD_USE_UNPINNED_HOST: bool = False
    TPU_OFFLOAD_BLOCK_SIZE_BUCKETS: list[int] = []
    MOE_APPROX_TOPK: bool = False
    MOE_APPROX_TOPK_RECALL_TARGET: float | None = None
    VLLM_TPU_PATCH_MM_EMBEDDINGS: bool = False
    ENABLE_RS_KERNEL: bool = False
    USE_GMM_FUSED_RS_KERNEL: bool = False
    NUM_PRECOMPILE_WORKERS: int = 1
    DP_SCHED_BATCH_PREFILL: bool = False
    DP_SCHED_BATCH_PREFILL_FLUSH_TIMEOUT_MS: int = 10000
    DP_SCHED_ROUTING: str = "least_loaded"
    VLLM_MOE_CHUNK_SIZE: int = 0
    ONEHOT_MOE_PERMUTE_THRESHOLD: int = 0
    PROFILE_SINGLE_DEVICE: bool = False
    LORA_MODULE_PATH: str = ""
    SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES: str = "auto"
    SLICE_ROPE_CACHE: bool = False
    ROPE_CACHE_ROW_MAJOR: bool = False
    HASH_TABLE_ROW_MAJOR: bool = False
    MIN_TOKEN_BUCKET: int = 16
    MOE_ROUTE_PADDING_TO_EXPERT0: bool = False
    MOE_HIERARCHICAL_DISPATCH: bool = False
    MOE_HIERARCHICAL_COLLECT: bool = False
    MOE_FOLD_ROUTING_INTO_DISPATCH: bool = False
    RAGGED_GATHER_MAX_ROW_SUBCHUNKS: int = 4
    RAGGED_GATHER_TRIM_ROWS: bool = True
    MOE_TC_PERMUTE: bool = False
    MOE_TC_PERMUTE_CAPACITY_FACTOR: float = 2.0
    MOE_RAGGED_A2A: bool = False
    MOE_RAGGED_A2A_CAPACITY_FACTOR: float = 2.0
    USE_FUSED_EP_MOE_V2: bool = False
    FUSED_EP_MOE_V2_CAPACITY: int = 128
    FUSED_EP_MOE_V2_SHARDED_PLAN: bool = True
    USE_ROUTING_MOE: bool = False
    ROUTING_MOE_REMOTE_SCATTER: bool = True
    VLLM_TPU_BUCKET_PADDING_GAP: int = 0
    VLLM_INCREMENTAL_FP8_LOADING: bool = False
    TPU_MESH_SORT_BY_COORDS: bool = False
    TPU_MESH_ATTN_DP_RING: bool = False
    VERIFY_WEIGHTS: bool = False
    SAMPLING_MICROBATCH_SIZE: int = 0
    DISTRIBUTED_SAMPLING_MAX_TOP_K: int = 64
    ENABLE_TOPK_PREFILTER: bool = False
    RAIDEN_H2D_SETTLE: bool = True
    SKIP_MAMBA_SCHEDULER_BLOCKS: bool = False
    USE_FULL_KVCACHE_FOR_SLIDING_WINDOW: bool = True
    TPU_MOE_SINGLE_SORT: bool = False
    TPU_MOE_ROUTER_TOPK: str = "sort"
    TPU_MOE_LOWTOK: bool = False
    TPU_MOE_LOWTOK_MAX_TOKENS: int = 128
    TPU_MOE_TOPK_WEIGHTS_FLOAT32: bool = False
    USE_JINA_BERT_MEGAKERNEL: bool = True
    JINA_BERT_MEGAKERNEL_PRECISION: str = "default"
    JINA_BERT_MEGAKERNEL_VERSION: str = "v2"
    JINA_BERT_MEGAKERNEL_CHUNKING: bool = True
    JINA_BERT_DEVICE_POOLING: bool = True
    JINA_BERT_FUSED_POOLING: bool = True
    TPU_POOLING_FAST_PATH: bool = True


def env_with_choices(
    env_name: str,
    default: str | None,
    choices: list[str] | Callable[[], list[str]],
    case_sensitive: bool = True,
    allow_csv: bool = False,
) -> Callable[[], str | None]:
    """
    Create a lambda that validates environment variable against allowed choices

    Args:
        env_name: Name of the environment variable
        default: Default value if not set (can be None)
        choices: List of valid string options or callable that returns list
        case_sensitive: Whether validation should be case sensitive
        allow_csv: Whether to allow comma-separated values, validating each
            part individually against the choices

    Returns:
        Lambda function for environment_variables dict
    """

    def _get_validated_env() -> str | None:
        value = os.getenv(env_name)
        if value is None:
            return default

        # Resolve choices if it's a callable (for lazy loading)
        actual_choices = choices() if callable(choices) else choices

        if not case_sensitive:
            check_choices = [choice.lower() for choice in actual_choices]
        else:
            check_choices = actual_choices

        parts = value.split(",") if allow_csv else [value]
        for part in parts:
            check_part = part.lower() if not case_sensitive else part
            if check_part not in check_choices:
                raise ValueError(f"Invalid value '{part}' for {env_name}. "
                                 f"Valid options: {actual_choices}.")

        return value

    return _get_validated_env


def env_bool(env_name: str,
             default: bool | None = False,
             requires: list[str] | None = None) -> Callable[[], bool | None]:
    """
    Accepts both numeric strings ("0", "1") and boolean strings
    ("true", "false", "True", "False").

    Args:
        env_name: Name of the environment variable
        default: Default value if not set. Pass None for a tri-state flag
            (unset -> None) that callers resolve themselves.
        requires: List of environment variables that must be set if this is True.
    """

    def _get_bool_env() -> bool | None:
        value = os.getenv(env_name)
        if value is None or value == "":
            parsed_value = default
        else:
            value_lower = value.lower()
            if value_lower in ("true", "1"):
                parsed_value = True
            elif value_lower in ("false", "0"):
                parsed_value = False
            else:
                raise ValueError(
                    f"Invalid boolean value '{value}' for {env_name}. "
                    f"Valid options: '0', '1', 'true', 'false', 'True', 'False'."
                )

        if parsed_value and requires:
            for req in requires:
                if not os.getenv(req):
                    raise ValueError(
                        f"{env_name} can only be set if {req} is set.")

        return parsed_value

    return _get_bool_env


def env_str_list(env_name: str) -> Callable[[], list[str]]:
    """
    Accepts a comma-separated string and returns a list of strings.

    Args:
        env_name: Name of the environment variable
        default: Default list of strings if not set
    """

    def _get_str_list_env() -> list[str]:
        value = os.getenv(env_name)
        if value is None or value == "":
            return []

        return [v.strip() for v in value.split(",")]

    return _get_str_list_env


def env_int_list(env_name: str) -> Callable[[], list[int]]:
    """
    Accepts a comma-separated string and returns a list of strings.

    Args:
        env_name: Name of the environment variable
        default: Default list of strings if not set
    """

    def _get_int_list_env() -> list[int]:
        value = os.getenv(env_name)
        if value is None or value == "":
            return []

        return [int(v.strip()) for v in value.split(",")]

    return _get_int_list_env


environment_variables: dict[str, Callable[[], Any]] = {
    # JAX platform selection (e.g., "tpu", "cpu", "proxy", "proxy,cpu")
    "JAX_PLATFORMS":
    env_with_choices("JAX_PLATFORMS",
                     "", ["", "tpu", "cpu", "proxy"],
                     allow_csv=True),
    # TPU accelerator type (e.g., "v5litepod-16", "v4-8")
    "TPU_ACCELERATOR_TYPE":
    lambda: os.getenv("TPU_ACCELERATOR_TYPE", None),
    # Name of the TPU resource
    "TPU_NAME":
    lambda: os.getenv("TPU_NAME", None),
    # Worker ID for multi-host TPU setups
    "TPU_WORKER_ID":
    lambda: os.getenv("TPU_WORKER_ID", None),
    # Backend for multi-host communication on TPU
    "TPU_MULTIHOST_BACKEND":
    env_with_choices("TPU_MULTIHOST_BACKEND", "", ["ray"]),
    # Use vLLM-native multi-process data parallelism (one engine process per
    # DP rank, single load-balanced API endpoint) instead of tpu-inference's
    # single-process SPMD data parallelism. Each DP rank is pinned to a
    # disjoint set of TPU chips. Unset (None) means "auto", and
    # TpuPlatform.check_and_update_config resolves it to a concrete value
    # (on for online `vllm serve` with DP > 1; off for offline, attention DP,
    # and Pathways).
    "TPU_MULTIPROCESS_DP":
    env_bool("TPU_MULTIPROCESS_DP", default=None),
    # Slice configuration for disaggregated prefill workers
    "PREFILL_SLICES":
    lambda: os.getenv("PREFILL_SLICES", ""),
    # Slice configuration for disaggregated decode workers
    "DECODE_SLICES":
    lambda: os.getenv("DECODE_SLICES", ""),
    # Skip JAX precompilation step during initialization
    "SKIP_JAX_PRECOMPILE":
    env_bool("SKIP_JAX_PRECOMPILE", default=False),
    # Check for XLA recompilation during execution
    "VLLM_XLA_CHECK_RECOMPILATION":
    env_bool("VLLM_XLA_CHECK_RECOMPILATION", default=False),
    # Model implementation type (e.g., "flax_nnx")
    "MODEL_IMPL_TYPE":
    env_with_choices("MODEL_IMPL_TYPE", "auto",
                     ["auto", "vllm", "flax_nnx", "jetpack"]),
    "DRAFT_MODEL_IMPL_TYPE":
    env_with_choices("DRAFT_MODEL_IMPL_TYPE", "auto",
                     ["auto", "vllm", "flax_nnx"]),
    # Enable 2D tensor parallelism, shard attention heads across multiple axes
    "USE_2D_TP":
    env_bool("USE_2D_TP", default=False),
    # Enable new experimental model design
    "NEW_MODEL_DESIGN":
    env_bool("NEW_MODEL_DESIGN", default=False),
    # Directory to store phased profiling output
    "PHASED_PROFILING_DIR":
    lambda: os.getenv("PHASED_PROFILING_DIR", ""),
    # Python tracer level for profiling
    "PYTHON_TRACER_LEVEL":
    lambda: int(os.getenv("PYTHON_TRACER_LEVEL") or "1"),
    # Use custom expert-parallel kernel for MoE (Mixture of Experts)
    "USE_MOE_EP_KERNEL":
    env_bool("USE_MOE_EP_KERNEL", default=False),
    # Version of ragged gather reduce kernel to use for SparseCore combine ("v2", "v3")
    "RAGGED_GATHER_REDUCE_VERSION":
    env_with_choices("RAGGED_GATHER_REDUCE_VERSION", "v3", ["v2", "v3"]),
    # Enable megablocks for JAX sparse matmul for MoE (Mixture of Experts)
    # using Unfused weights
    "USE_UNFUSED_MEGABLOCKS":
    env_bool("USE_UNFUSED_MEGABLOCKS", default=False),
    # Enable the dense backend for Jax MoE (Mixture of Experts)
    # NOTE: this is a naive implementation and should not be used in production
    "USE_DENSE_MOE":
    env_bool("USE_DENSE_MOE", default=False),
    # Number of TPU slices for multi-slice mesh
    "NUM_SLICES":
    lambda: int(os.getenv("NUM_SLICES") or "1"),
    # Enable/disable Ray usage statistics collection
    "RAY_USAGE_STATS_ENABLED":
    env_bool("RAY_USAGE_STATS_ENABLED"),
    "ENABLE_QUANTIZED_MATMUL_KERNEL":
    env_bool("ENABLE_QUANTIZED_MATMUL_KERNEL"),
    # Specify block quantization size
    "REQUANTIZE_BLOCK_SIZE":
    lambda: int(block_size) if
    (block_size := os.getenv("REQUANTIZE_BLOCK_SIZE")) is not None else None,
    # Specify requantization block size for compressed tensor NVFP4 weights
    "REQUANTIZE_COMPRESSED_TENSOR_NVFP4_BLOCK_SIZE":
    lambda: int(block_size)
    if (block_size := os.getenv("REQUANTIZE_COMPRESSED_TENSOR_NVFP4_BLOCK_SIZE"
                                )) is not None else None,
    # Specify dtype for quantized linear weights
    "REQUANTIZE_WEIGHT_DTYPE":
    lambda: os.getenv("REQUANTIZE_WEIGHT_DTYPE", "float8_e4m3fn"),
    # Comma-separated module patterns selecting linear layers the checkpoint
    # left unquantized, to quantize at load time. A pattern is an exact layer
    # name, or a "re:"-prefixed regex anchored at the start of one. Layers vLLM
    # fuses may be named as the checkpoint names them (q_proj for qkv_proj),
    # but every shard of a fused layer must be selected or none of it is.
    # Empty (default) leaves every unquantized linear in its checkpoint dtype.
    "BF16_LINEAR_REQUANTIZE_PATTERNS":
    env_str_list("BF16_LINEAR_REQUANTIZE_PATTERNS"),
    # Weight dtype for the layers BF16_LINEAR_REQUANTIZE_PATTERNS selects.
    "BF16_LINEAR_REQUANTIZE_WEIGHT_DTYPE":
    lambda: os.getenv("BF16_LINEAR_REQUANTIZE_WEIGHT_DTYPE", "float8_e4m3fn"),
    # Scale those layers once per block of this many input features, instead of
    # once per output channel when unset (the default). Smaller blocks track
    # outliers better for a little more scale memory. Must divide the layer's
    # input size and leave a block count the layer's input axis can shard.
    "BF16_LINEAR_REQUANTIZE_BLOCK_SIZE":
    lambda: int(block_size) if
    (block_size := os.getenv("BF16_LINEAR_REQUANTIZE_BLOCK_SIZE")) else None,
    # Specify dtype for quantized MoE weights
    "MOE_REQUANTIZE_WEIGHT_DTYPE":
    lambda: os.getenv("MOE_REQUANTIZE_WEIGHT_DTYPE", ""),
    # Specify requantization block size for MoE weights
    "MOE_REQUANTIZE_BLOCK_SIZE":
    lambda: int(block_size)
    if (block_size := os.getenv("MOE_REQUANTIZE_BLOCK_SIZE")) else None,
    # Clip outlier weights before requantization at the given percentile
    # (e.g. 99.9). Reduces quantization error for large block sizes by
    # preventing extreme outliers from inflating the per-block scale.
    "MOE_REQUANTIZE_CLIP_PERCENTILE":
    lambda: float(pct)
    if (pct := os.getenv("MOE_REQUANTIZE_CLIP_PERCENTILE")) else None,
    # Build each FP8 MoE expert weight directly at its expert sharding from
    # host memory, instead of staging the whole tensor on one device and
    # slicing it back apart. Much faster the wider the mesh gets, but opt-in
    # for now: set to 1 to take it. Only VllmFp8MoEMethod (and the
    # deepseek_v4_fp8 method built on it) honors this today; the other
    # quantized MoE methods (nvfp4, compressed-tensors, mxfp4, awq) still
    # stage the full tensor on device regardless.
    "MOE_STAGE_WEIGHTS_ON_HOST":
    env_bool("MOE_STAGE_WEIGHTS_ON_HOST", default=False),
    # By default, it only use max_reqs for attentions. But if set true, it
    # will precompile max_reqs to power-of-twos between min and max reqs,
    # and attention will have the num_reqs closer to actual num_reqs. This
    # makes attention more efficient for num_reqs less than max_reqs but at
    # the cost of longer model precompilation time.
    "ATTN_BUCKETIZED_NUM_REQS":
    env_bool("ATTN_BUCKETIZED_NUM_REQS"),
    # ATTN_BUCKETIZED_NUM_REQS set to true but the compilation time is too
    # long, user can set a list of custom buckets (num_reqs to precompile)
    # separated by comma. The max_reqs will alwasy be added to the buckets
    "ATTN_CUSTOM_NUM_REQS_BUCKETS":
    env_int_list("ATTN_CUSTOM_NUM_REQS_BUCKETS"),
    # dictates whether to layout q-proj as NDH (q-heads, model dim, head dim)
    # or DNH (model dim, q-heads, head dim), which is the default (False)
    "LAYOUT_Q_PROJ_AS_NDH":
    env_bool("LAYOUT_Q_PROJ_AS_NDH"),
    "USE_JAX_PROFILER_SERVER":
    env_bool("USE_JAX_PROFILER_SERVER"),
    "JAX_PROFILER_SERVER_PORT":
    lambda: int(os.getenv("JAX_PROFILER_SERVER_PORT") or "9999"),
    # continue_decode: check the any-sequence-hit-EOS early exit every N steps
    # instead of every step, amortizing the per-step dispatch. Sequences still
    # stop at their own EOS (the <=N-1 extra tokens are masked like a normal
    # stop), so the sampled distribution is unchanged. Default 1 = stock.
    "CONTINUE_DECODE_EOS_CHECK_INTERVAL":
    lambda: int(os.getenv("CONTINUE_DECODE_EOS_CHECK_INTERVAL") or "1"),
    "USE_BATCHED_RPA_KERNEL":
    env_bool("USE_BATCHED_RPA_KERNEL"),
    "USE_BATCHED_RPA_SEQ_ON_LANE":
    env_bool("USE_BATCHED_RPA_SEQ_ON_LANE"),
    "DCP_PROJ_REPLICATE":
    lambda: (env_bool("DCP_PROJ_REPLICATE", default=True)()
             if "DCP_PROJ_REPLICATE" in os.environ else env_bool(
                 "VLLM_DCP_PROJ_REPLICATE", default=True)()),
    # Optional operator override for RPA v3 kernel block sizes, per case.
    # Comma-separated 4-tuple: bq_sz,bkv_sz,bq_csz,bkv_csz. Empty = use the
    # built-in tuned/heuristic sizes. Lets operators retune the decode
    # KV-fetch/compute split (e.g. deeper double-buffering) without a rebuild.
    "RPA_V3_DECODE_BLOCK_SIZES":
    env_int_list("RPA_V3_DECODE_BLOCK_SIZES"),
    "RPA_V3_PREFILL_BLOCK_SIZES":
    env_int_list("RPA_V3_PREFILL_BLOCK_SIZES"),
    "RPA_V3_MIXED_BLOCK_SIZES":
    env_int_list("RPA_V3_MIXED_BLOCK_SIZES"),
    # Force random expert routing in MoE layers (for testing purposes only)
    "FORCE_MOE_RANDOM_ROUTING":
    env_bool("FORCE_MOE_RANDOM_ROUTING", default=False),
    "JITTED_MM_MODULE_KEYS":
    env_str_list("JITTED_MM_MODULE_KEYS"),
    "REGISTER_MM_MODULE_CUSTOM_PYTREE_CLASSES":
    env_str_list("REGISTER_MM_MODULE_CUSTOM_PYTREE_CLASSES"),
    "MOE_ALL_GATHER_ACTIVATION_DTYPE":
    lambda: os.getenv("MOE_ALL_GATHER_ACTIVATION_DTYPE", ""),
    # kv offload to dram: skip pre-compiling swap-related jax functions
    "TPU_OFFLOAD_SKIP_JAX_PRECOMPILE":
    lambda: bool(int(os.getenv("TPU_OFFLOAD_SKIP_JAX_PRECOMPILE", "0"))),
    # kv offload to dram: save kv in the decode phase
    "TPU_OFFLOAD_DECODE_SAVE":
    lambda: bool(int(os.getenv("TPU_OFFLOAD_DECODE_SAVE", "0"))),
    # kv offload to dram: dram space size in # of chunks / blocks
    "TPU_OFFLOAD_NUM_CPU_CHUNKS":
    lambda: int(os.getenv("TPU_OFFLOAD_NUM_CPU_CHUNKS", "1024")),
    # kv offload to dram: size of staging buffer (hbm) for swap
    "TPU_OFFLOAD_NUM_STAGING_BLOCKS":
    lambda: int(os.getenv("TPU_OFFLOAD_NUM_STAGING_BLOCKS", "128")),
    # kv offload to dram: number of threads for asynchronous TPU -> CPU data transfer
    "TPU_OFFLOAD_SAVE_THREADS":
    lambda: int(os.getenv("TPU_OFFLOAD_SAVE_THREADS", "1")),
    # kv offload to dram: batch multiple requests' save operations into a single swap call
    "TPU_OFFLOAD_BATCHED_SAVE":
    lambda: bool(int(os.getenv("TPU_OFFLOAD_BATCHED_SAVE", "0"))),
    # kv offload to dram: prometheus metrics log interval in seconds
    "TPU_OFFLOAD_METRICS_LOG_INTERVAL":
    lambda: int(os.getenv("TPU_OFFLOAD_METRICS_LOG_INTERVAL", "10")),
    # kv offload to dram: Whether to use unpinned_host for KV cache tensors on host dram.
    "TPU_OFFLOAD_USE_UNPINNED_HOST":
    lambda: bool(int(os.getenv("TPU_OFFLOAD_USE_UNPINNED_HOST", "0"))),
    "AGGREGATED_STATS_DIR":
    lambda: os.getenv("AGGREGATED_STATS_DIR", ""),
    # kv offload to dram: buckets of sizes for pre-compilation
    "TPU_OFFLOAD_BLOCK_SIZE_BUCKETS":
    lambda: env_int_list("TPU_OFFLOAD_BLOCK_SIZE_BUCKETS")
    () or [1, 2, 4, 8, 16, 32, 64],
    # MoE: whether to use approximate top-k for expert selection.
    # Enabling this may speedup the expert selection at the risk of accuracy loss.
    "MOE_APPROX_TOPK":
    env_bool("MOE_APPROX_TOPK", default=False),
    # MoE: the target recall rate for approximate top-k expert selection.
    # A higher rate increases accuracy at the cost of slower speed.
    # A lower rate can speedup expert selection at the risk of higher accuracy loss.
    "MOE_APPROX_TOPK_RECALL_TARGET":
    lambda: float(os.getenv("MOE_APPROX_TOPK_RECALL_TARGET", "0.9")),
    "DISABLE_WEIGHT_REQUANTIZATION":
    env_bool("DISABLE_WEIGHT_REQUANTIZATION", default=False),
    "VLLM_TPU_PATCH_MM_EMBEDDINGS":
    env_bool("VLLM_TPU_PATCH_MM_EMBEDDINGS", default=False),
    "DISABLE_MLA_Q_ACTIVATION_QUANTIZATION":
    env_bool("DISABLE_MLA_Q_ACTIVATION_QUANTIZATION", default=False),
    # Enable hierarchical reduce-scatter kernel for MoE
    "ENABLE_RS_KERNEL":
    env_bool("ENABLE_RS_KERNEL", default=False),
    # Enable fused GMM reduce-scatter kernel for MoE
    "USE_GMM_FUSED_RS_KERNEL":
    env_bool("USE_GMM_FUSED_RS_KERNEL", default=False),
    # Number of worker threads for parallel XLA precompilation.
    "NUM_PRECOMPILE_WORKERS":
    lambda: int(os.getenv("NUM_PRECOMPILE_WORKERS") or "1"),
    # DP scheudler: hold and batch incoming requests (prefills) to
    # cluster and dispatch prefills together.
    "DP_SCHED_BATCH_PREFILL":
    env_bool("DP_SCHED_BATCH_PREFILL", default=True),
    # DP scheduler: timeout (ms) to force flush pending requests.
    "DP_SCHED_BATCH_PREFILL_FLUSH_TIMEOUT_MS":
    lambda: int(os.getenv("DP_SCHED_BATCH_PREFILL_FLUSH_TIMEOUT_MS", "30000")),
    # DP scheduler: how new requests are assigned to DP ranks.
    # "least_loaded" (default) routes each request to the rank with the
    # best prefix-cache overlap and lowest projected load, querying every
    # rank.
    # "round_robin" cycles ranks with no per-request query: always cheaper,
    # but it equalizes request COUNT, not load, and ignores prefix-cache
    # locality. Count matches load only for uniform requests submitted as
    # one batch to idle ranks -- use it for bulk homogeneous workloads
    # (e.g. RL rollouts, where the per-request all-rank query dominates).
    # Keep least_loaded for heterogeneous or streaming traffic, or
    # shared-prefix (system-prompt / few-shot / multi-turn) workloads.
    "DP_SCHED_ROUTING":
    env_with_choices("DP_SCHED_ROUTING",
                     "least_loaded", ["least_loaded", "round_robin"],
                     case_sensitive=False),
    "MLA_XPOSE_N_TILE_SIZE":
    lambda: int(os.getenv("MLA_XPOSE_N_TILE_SIZE", "160")),
    "VLLM_MOE_CHUNK_SIZE":
    lambda: int(os.getenv("VLLM_MOE_CHUNK_SIZE", "0")),
    # Use Onehot+Matmul for permute and unpermute before and after moe
    # when the batch size <= this threshold. When set to 0, this feature
    # is effectively disabled.
    "ONEHOT_MOE_PERMUTE_THRESHOLD":
    lambda: int(os.getenv("ONEHOT_MOE_PERMUTE_THRESHOLD", "0")),
    # Profile a single device instead of all devices.
    "PROFILE_SINGLE_DEVICE":
    env_bool("PROFILE_SINGLE_DEVICE", default=False),
    "LORA_MODULE_PATH":
    lambda: os.getenv("LORA_MODULE_PATH", ""),
    "MLA_KV_PACKING_SIZE":
    lambda: int(os.getenv("MLA_KV_PACKING_SIZE", "32")),
    # When set to a value, override XLA SparseCore offload minimum size (in Bytes) for all-reduce
    # and all-gather. When set to 0, use default XLA offload threshold. When set to auto,
    # use VMEM size as the threshold.
    "SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES":
    lambda: os.getenv("SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES", "auto"),
    # Slice the rotary cos_sin_cache to max_model_len at load (saves HBM and a
    # per-step layout copy of the full max_position_embeddings table). Applies
    # to text / 1-D RoPE only; ignored for MRoPE models, whose (video)
    # positions can exceed max_model_len.
    "SLICE_ROPE_CACHE":
    env_bool("SLICE_ROPE_CACHE", default=False),
    # Set the rotary cos_sin_cache in the row-major TPU layout at
    # load time. XLA picks the transposed layout {0,1} for narrow tables (the
    # 64-wide DeepSeek rope cache) to avoid lane padding, and then has to copy
    # the whole table back to {1,0} inside the step function on every forward
    # pass. Trades 2x HBM for that buffer for the per-step copy.
    "ROPE_CACHE_ROW_MAJOR":
    env_bool("ROPE_CACHE_ROW_MAJOR", default=False),
    # similar to ROPE_CACHE_ROW_MAJOR, but for the hash-MoE routing table
    # (`*.routed_experts.tpu_hash_indices_table`, [vocab_size, num_experts_per_tok]).
    "HASH_TABLE_ROW_MAJOR":
    env_bool("HASH_TABLE_ROW_MAJOR", default=False),
    "MLA_TRANSPOSE_KV_CACHE":
    env_bool("MLA_TRANSPOSE_KV_CACHE", default=False),
    # Minimum max num of batched tokens.
    "MIN_TOKEN_BUCKET":
    lambda: int(os.getenv("MIN_TOKEN_BUCKET") or "16"),
    # Route padding tokens to expert 0 instead of picking other experts, to
    # avoid activating unneeded experts and speed up the GMM kernel by not
    # loading unnecessary weights. Only applies when DP attention size is 1
    # (pure TP attention, e.g. TP8_EP), since under DP attention the padding
    # is interleaved per rank and a single valid-token count cannot describe it.
    "MOE_ROUTE_PADDING_TO_EXPERT0":
    env_bool("MOE_ROUTE_PADDING_TO_EXPERT0", default=False),
    # Replace the MoE dispatch all-gather over the attention-data axes with a
    # hierarchical gather: each chip's two cores each gather half the hidden
    # columns over the attention-data axes, then swap halves on-chip. Halves
    # the cross-chip traffic. Applies only when the model axis pairs a chip's
    # two cores at adjacent indices and the hidden size is a multiple of 256;
    # otherwise the one-step gather is kept. With the fp8 all-gather
    # (MOE_ALL_GATHER_ACTIVATION_DTYPE=fp8) both steps move fp8. Only the
    # expert-parallel GMM path uses it: not GMM_TP or FUSED_MOE, and not with
    # USE_GMM_FUSED_RS_KERNEL. See fused_moe_gmm.py.
    "MOE_HIERARCHICAL_DISPATCH":
    env_bool("MOE_HIERARCHICAL_DISPATCH", default=False),
    # The reverse for the EP collect: each chip's two cores add column halves
    # on-chip, then reduce-scatter half the columns over the attention-data
    # axes. Same mesh and hidden-size conditions as MOE_HIERARCHICAL_DISPATCH.
    # Not bitwise identical: the sum is added in a different order. Not with
    # USE_GMM_FUSED_RS_KERNEL. See fused_moe_gmm.py.
    "MOE_HIERARCHICAL_COLLECT":
    env_bool("MOE_HIERARCHICAL_COLLECT", default=False),
    # When attention-data axes beyond MLP-data are sharded, carry the MoE
    # top-k ids and weights as extra columns of the dispatch all-gather of the
    # tokens (one-step or hierarchical, bf16 or fp8) instead of all-gathering
    # them separately. Bitwise identical for non-NaN weights. See
    # fused_moe_gmm.py.
    "MOE_FOLD_ROUTING_INTO_DISPATCH":
    env_bool("MOE_FOLD_ROUTING_INTO_DISPATCH", default=False),
    # EP dispatch permute gather: the ragged_gather_v2 kernel
    # (kernels/sparse_core/ragged_gather_v2.py), called from fused_moe_gmm.py.
    # max_row_subchunks: caps the SparseCore gather's block size; 1 gives the
    # smallest blocks, which move fewer rows when one shard's rows are a small
    # part of the input.
    "RAGGED_GATHER_MAX_ROW_SUBCHUNKS":
    lambda: int(os.getenv("RAGGED_GATHER_MAX_ROW_SUBCHUNKS") or "4"),
    # trim_rows: copy the gather's output down to num_tokens * topk rows. When
    # off, the block-padded output goes straight to gmm_v2, skipping the copy.
    "RAGGED_GATHER_TRIM_ROWS":
    env_bool("RAGGED_GATHER_TRIM_ROWS", default=True),
    # EP dispatch permute and combine on the TensorCore instead of the
    # SparseCore kernels: each EP shard gathers only its own rows into a
    # compact buffer, runs the GMMs on it and combines with a one-hot matmul
    # over those rows. Useful on chips where the SparseCore is the bottleneck.
    # See fused_moe_gmm.py.
    "MOE_TC_PERMUTE":
    env_bool("MOE_TC_PERMUTE", default=False),
    # Size of that compact buffer: this many times a shard's average row count,
    # rounded up to a multiple of 128 and at least 512. A shard with more rows
    # loops over them a buffer-full at a time while the other shards wait.
    # Raise it if routing is uneven and many shards loop; lower it to save
    # memory.
    "MOE_TC_PERMUTE_CAPACITY_FACTOR":
    lambda: float(os.getenv("MOE_TC_PERMUTE_CAPACITY_FACTOR") or "2.0"),
    # Route EP MoE tokens with jax.lax.ragged_all_to_all instead of replicating
    # every token across expert shards. See layers/common/fused_moe_ragged_a2a.py.
    "MOE_RAGGED_A2A":
    env_bool("MOE_RAGGED_A2A", default=False),
    # Receive buffer rows per device as a multiple of balanced load
    # (tokens_per_device * topk). Only used when MOE_RAGGED_A2A=1; defaults to
    # 2.0 (drops overflow rows). Set to 0 for dropless worst case sizing.
    "MOE_RAGGED_A2A_CAPACITY_FACTOR":
    lambda: float(os.getenv("MOE_RAGGED_A2A_CAPACITY_FACTOR") or "2.0"),
    # Run EP MoE layers with tokamax's fused expert-parallel kernel
    # (MoEBackend.FUSED_EP_MOE_V2) instead of the GMM path. Supports fp8 weights
    # with per-channel scales and bf16 weights; any other layer raises an error.
    # Only vLLM-path models read this flag. See layers/common/fused_ep_moe_v2.py.
    "USE_FUSED_EP_MOE_V2":
    env_bool("USE_FUSED_EP_MOE_V2", default=False),
    # Rows per tile in that kernel. Only 128, the default, has been tested and
    # verified. The kernel keeps an expert's full weights in VMEM, so larger
    # tiles may not fit next to them (on v7x, 128 is the most that fits at
    # hidden 8192 x intermediate 2048).
    "FUSED_EP_MOE_V2_CAPACITY":
    lambda: int(os.getenv("FUSED_EP_MOE_V2_CAPACITY") or "128"),
    # Each device builds only its own slices of the kernel's routing tables,
    # instead of all of them, avoiding redundant per-device work.
    "FUSED_EP_MOE_V2_SHARDED_PLAN":
    env_bool("FUSED_EP_MOE_V2_SHARDED_PLAN", default=True),
    # Run EP MoE layers with tokamax's routing_moe kernel
    # (MoEBackend.ROUTING_MOE) instead of the GMM path. Supports fp8 weights
    # with per-channel scales and bf16 weights; any other layer raises an error.
    # Only vLLM-path models read this flag; USE_MOE_EP_KERNEL and
    # USE_FUSED_EP_MOE_V2 take priority. Only the EP path is wired up and
    # tested for now; TP support is a TODO. See layers/common/routing_moe.py.
    "USE_ROUTING_MOE":
    env_bool("USE_ROUTING_MOE", default=False),
    # How routing_moe returns the expert outputs (remote or local).
    "ROUTING_MOE_REMOTE_SCATTER":
    env_bool("ROUTING_MOE_REMOTE_SCATTER", default=True),
    # Gap between token-bucket padding sizes for TPU precompilation. When 0,
    # buckets grow as powers of two; otherwise buckets increase by this gap
    # once past the power-of-two ramp. Previously provided by vllm.envs, which
    # removed it upstream as an orphaned var, so it now lives here.
    "VLLM_TPU_BUCKET_PADDING_GAP":
    lambda: int(os.getenv("VLLM_TPU_BUCKET_PADDING_GAP", "0")),
    # Sort devices by coords and core_on_chip when constructing a tpu mesh.
    # Currently, it only supports a single host set up.
    "TPU_MESH_SORT_BY_COORDS":
    env_bool("TPU_MESH_SORT_BY_COORDS", default=False),
    # Lay out an attn_dp x `model=4` mesh on a 2x2xZ v7x slice so that each
    # attn_dp group is a physical ring of linked chips and each model group is
    # the two cores of two linked chips. The default layout puts consecutive
    # attn_dp ranks on unlinked chips, which doubles the load on the busiest
    # link for attn_dp all-gathers and reduce-scatters. Single slice only;
    # other meshes fall back to the regular layout. Takes precedence over
    # TPU_MESH_SORT_BY_COORDS. On more than one host, each host's devices are
    # no longer a contiguous block of the mesh, so jax's Mesh.local_mesh
    # fails. See attn_dp_ring_device_mesh in utils.py.
    "TPU_MESH_ATTN_DP_RING":
    env_bool("TPU_MESH_ATTN_DP_RING", default=False),
    # Controls whether FP8 linear and MoE layers perform incremental weight
    # loading, sharding, and immediate host RAM cleanup. When enabled, weights
    # are sharded and transferred to TPU device memory layer-by-layer (or per
    # MoE expert shard), freeing PyTorch CPU storage and trimming glibc malloc
    # arenas after each layer. This prevents host CPU memory exhaustion (OOM)
    # when initializing large FP8 models on hosts with tighter CPU RAM budgets.
    "VLLM_INCREMENTAL_FP8_LOADING":
    env_bool("VLLM_INCREMENTAL_FP8_LOADING", default=False),
    # RL weight sync: verify tensor checksums after each Raiden H2D transfer.
    "VERIFY_WEIGHTS":
    env_bool("VERIFY_WEIGHTS", default=False),
    # Microbatch size for sampling block. Set to 0 to disable microbatching (disabled by default).
    "SAMPLING_MICROBATCH_SIZE":
    lambda: int(os.getenv("SAMPLING_MICROBATCH_SIZE", "0")),
    # Largest runtime top-k handled by distributed candidate sampling. This is
    # read at trace time so candidate tensor shapes remain static.
    "DISTRIBUTED_SAMPLING_MAX_TOP_K":
    lambda: int(os.getenv("DISTRIBUTED_SAMPLING_MAX_TOP_K", "64")),
    # Distributed candidate sampling: pick each vocab shard's candidates with
    # the chunked top-k prefilter, and apply top-p to the merged candidates with
    # one sort. Off by default. Read at trace time.
    # Rule of thumb (default DISTRIBUTED_SAMPLING_MAX_TOP_K): enable it when
    # each device holds more than ~8K logits per row (vocab / TP); below that,
    # plain lax.top_k is usually as fast or faster.
    "ENABLE_TOPK_PREFILTER":
    env_bool("ENABLE_TOPK_PREFILTER", default=False),
    # RL weight sync: wait for the async Raiden H2D DMA to settle before
    # letting the rollout resume. See RaidenWorkerSync._wait_until_settled.
    "RAIDEN_H2D_SETTLE":
    env_bool("RAIDEN_H2D_SETTLE", default=True),
    # With prefix caching off, stop the scheduler from charging GDN layers one
    # block per group per request from the attention pool. The TPU runner keeps
    # GDN state in its own arrays and never reads those blocks. Applies to GDN
    # layers only; other mamba layers keep their blocks. Ignored with prefix
    # caching, speculative decoding or a KV connector. Read by the model runner;
    # TpuPlatform.additional_env_vars carries it to Ray workers on other hosts.
    # See core/runner_slot_mamba.py.
    "SKIP_MAMBA_SCHEDULER_BLOCKS":
    env_bool("SKIP_MAMBA_SCHEDULER_BLOCKS", default=False),
    # Applies to models whose sliding-window and full-attention layers have
    # different padded head dims (e.g. Gemma 4); models with a single KV cache
    # shape always keep their sliding window. On (default): sliding-window
    # layers use a full KV cache, i.e. all layers are treated as full
    # attention. Off (0): keep sliding-window KV cache specs, so those layers
    # only keep their window of KV. Every attention page is then padded to the
    # sum of the distinct per-shape page sizes so vLLM's block budget covers
    # what the TPU allocates. Each block reserves a page of every shape while
    # only one is used, so turning this off pays off only when requests are
    # well beyond the sliding window: for Gemma 4 31B (window 1024) the
    # break-even is about 2K-2.4K tokens per request. Long-context workloads
    # gain (+18% req/s at 4K-16K input tokens); short ones lose (-26% req/s at
    # 1K input tokens). Read by the model runner;
    # TpuPlatform.additional_env_vars carries it to Ray workers on other hosts.
    "USE_FULL_KVCACHE_FOR_SLIDING_WINDOW":
    env_bool("USE_FULL_KVCACHE_FOR_SLIDING_WINDOW", default=True),
    # Build the MoE permutation, its inverse, and the sorted token ids from
    # one packed sort instead of three.
    "TPU_MOE_SINGLE_SORT":
    env_bool("TPU_MOE_SINGLE_SORT", default=False),
    # MoE router top-k implementation: "rowmax" is the sort-free k-pass
    # selection, "sort" is jax.lax.top_k.
    "TPU_MOE_ROUTER_TOPK":
    env_with_choices("TPU_MOE_ROUTER_TOPK", "sort", ["sort", "rowmax"]),
    # Experimental small-batch MoE (kernels/experimental/moe_lowtok) for EP
    # calls of at most TPU_MOE_LOWTOK_MAX_TOKENS rows.
    "TPU_MOE_LOWTOK":
    env_bool("TPU_MOE_LOWTOK", default=False),
    "TPU_MOE_LOWTOK_MAX_TOKENS":
    lambda: int(os.getenv("TPU_MOE_LOWTOK_MAX_TOKENS", "128")),
    # Keep FusedMoE top-k routing weights in float32 precision instead of casting
    # to the activation dtype (e.g. bfloat16) in fused_moe_gmm. Improves numerical
    # parity with training frameworks (e.g. MaxText) in RL and distillation workloads.
    # The MOE_TOPK_WEIGHTS_FLOAT32 alias is supported for backward compatibility
    # with the atwigg/mlperf branch and deployment configs.
    "TPU_MOE_TOPK_WEIGHTS_FLOAT32":
    lambda: (env_bool("TPU_MOE_TOPK_WEIGHTS_FLOAT32", default=False)
             () or env_bool("MOE_TOPK_WEIGHTS_FLOAT32", default=False)()),
    # JinaBert (jina-embeddings-v2) encoder: run all encoder layers as one
    # Pallas TPU megakernel (tpu_inference/kernels/jina_bert_megakernel).
    # Set to 0 to use the per-layer XLA + flash-attention path instead.
    "USE_JINA_BERT_MEGAKERNEL":
    env_bool("USE_JINA_BERT_MEGAKERNEL", default=True),
    # Matmul precision of the JinaBert megakernel. "default": bf16 MXU
    # operands, one pass, fp32 accumulation (what lax.Precision.DEFAULT does
    # to float32 matmuls on TPU, i.e. the XLA path's precision). "highest":
    # full-fp32 matmuls (lax.Precision.HIGHEST). Everything else (params,
    # activations, softmax, LayerNorm, GELU, accumulation) is float32 in both.
    "JINA_BERT_MEGAKERNEL_PRECISION":
    env_with_choices("JINA_BERT_MEGAKERNEL_PRECISION", "default",
                     ["default", "highest"]),
    # JinaBert megakernel implementation. "v2" (default): the ALiBi bias
    # tables built once per step instead of in every (layer, tile pair)
    # step, no mask work on tile pairs inside a single request, the two heads
    # of a 128-lane pair stacked so they share each K/V MXU weight load, the
    # softmax in the exp2 domain and a cheaper GELU. "v1": the first
    # megakernel, unchanged. v2 falls back to v1 where it does not fit.
    "JINA_BERT_MEGAKERNEL_VERSION":
    env_with_choices("JINA_BERT_MEGAKERNEL_VERSION", "v2", ["v1", "v2"]),
    # Chunked JinaBert megakernel execution for steps > MAX_TOKENS (2048)
    # when every request in the step is at most MAX_TOKENS tokens. Set to 0 to
    # run steps > 2048 on the per-layer XLA path instead.
    "JINA_BERT_MEGAKERNEL_CHUNKING":
    env_bool("JINA_BERT_MEGAKERNEL_CHUNKING", default=True),
    # JinaBert on-device pooling and sequence classification: runs per-request
    # mean pooling (+ L2 normalization for embeddings, or linear head +
    # activation for DeviceSeqClassifier) on the TPU so only [num_reqs, hidden]
    # or [num_reqs, num_labels] is copied to the host. Set to 0 to run pooling
    # entirely in vLLM's CPU pooler.
    "JINA_BERT_DEVICE_POOLING":
    env_bool("JINA_BERT_DEVICE_POOLING", default=True),
    # Fuse JinaBert on-device mean pooling / L2 normalization and
    # DeviceSeqClassifier into the primary model forward JIT (`run_model`) so
    # the step executes in a single TPU dispatch with no separate pooling
    # kernel launch or bounds H2D transfer. Set to 0 to run device pooling as
    # a separate JIT call.
    "JINA_BERT_FUSED_POOLING":
    env_bool("JINA_BERT_FUSED_POOLING", default=True),
    # Pooling runner host fast path: skip the sampling metadata (unused by
    # pooling models) and run vLLM's CPU pooler with plain torch instead of
    # under torchax's dispatch modes (same ops, bitwise-identical output).
    # Set to 0 for the previous behaviour.
    "TPU_POOLING_FAST_PATH":
    env_bool("TPU_POOLING_FAST_PATH", default=True),
}


def __getattr__(name: str) -> Any:
    """
    Gets environment variables lazily.

    NOTE: After enable_envs_cache() invocation (which triggered after service
    initialization), all environment variables will be cached.
    """
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def enable_envs_cache() -> None:
    """
    Enables caching of environment variables by wrapping the module's __getattr__
    function with functools.cache(). This improves performance by avoiding
    repeated re-evaluation of environment variables.

    NOTE: This should be called after service initialization. Once enabled,
    environment variable values are cached and will not reflect changes to
    os.environ until the process is restarted.
    """
    # Tag __getattr__ with functools.cache
    global __getattr__
    __getattr__ = functools.cache(__getattr__)

    # Cache all environment variables
    for key in environment_variables:
        __getattr__(key)


def __dir__() -> list[str]:
    return list(environment_variables.keys())
