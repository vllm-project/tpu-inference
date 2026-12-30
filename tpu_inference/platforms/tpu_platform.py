# SPDX-License-Identifier: Apache-2.0

import contextlib
import functools
import importlib
import os
import random
from typing import TYPE_CHECKING, Any, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy
import torch
import vllm.envs as vllm_envs

# Monkeypatch torch.accelerator.empty_cache to ignore device_allocator error on TPU.
if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "empty_cache"):
    _orig_empty_cache = torch.accelerator.empty_cache

    def _patched_empty_cache(*args, **kwargs):
        try:
            _orig_empty_cache(*args, **kwargs)
        except RuntimeError as e:
            if "Allocator for jax is not a DeviceAllocator" in str(e):
                pass
            else:
                raise e

    torch.accelerator.empty_cache = _patched_empty_cache

# Monkeypatch torch.accelerator.get_memory_info to answer from the JAX devices.
# torchax registers "jax" as a PrivateUse1 device, and torch.accelerator's memory
# APIs resolve the device via torch._C._accelerator_getDeviceIndex(), which
# raises "PyTorch is not linked with support for jax devices". vLLM model code
# on the torchax path calls get_memory_info() to size work by free HBM (e.g.
# Gemma4ForConditionalGeneration._process_image_input chunks the vision
# encoder by it), and an unhandled raise there kills the EngineCore mid-request.
# Delegate to TpuPlatform.mem_get_info() so the numbers stay SPMD-aggregated
# across local devices, matching the global tensor dimensions the budget math
# is expressed in.
if hasattr(torch, "accelerator") and hasattr(torch.accelerator,
                                             "get_memory_info"):
    _orig_get_memory_info = torch.accelerator.get_memory_info

    def _patched_get_memory_info(*args, **kwargs) -> Tuple[int, int]:
        try:
            return _orig_get_memory_info(*args, **kwargs)
        except RuntimeError as e:
            if "jax" not in str(e):
                raise
            try:
                return TpuPlatform.mem_get_info()
            except AttributeError:
                # Backend exposes no memory stats; callers that derive a budget
                # from this take their minimum-work path instead of crashing.
                # `logger` is resolved from module globals at call time, so it
                # is defined by the time any caller reaches this branch.
                logger.warning(
                    "JAX backend exposes no memory stats; reporting 0 bytes "
                    "free/total from torch.accelerator.get_memory_info(). "
                    "Callers that size work by free HBM will fall back to "
                    "their minimum-work path, which may hurt performance.")
                return 0, 0

    torch.accelerator.get_memory_info = _patched_get_memory_info

# Monkeypatch torch.accelerator.synchronize to wait for JAX work to complete.
# Similar to get_memory_info, torch.accelerator.synchronize() calls
# torch._C._accelerator_getDeviceIndex() which raises "PyTorch is not linked with
# support for jax devices".
if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "synchronize"):
    _orig_synchronize = torch.accelerator.synchronize

    def _patched_synchronize(*args, **kwargs):
        try:
            _orig_synchronize(*args, **kwargs)
        except RuntimeError as e:
            if "jax" not in str(e):
                raise
            jax.effects_barrier()

    torch.accelerator.synchronize = _patched_synchronize
from vllm.platforms.interface import Platform, PlatformEnum

from tpu_inference import envs
from tpu_inference.core.mamba_prefix_caching import (
    mamba_prefix_caching_enabled, set_mamba_prefix_caching)
from tpu_inference.layers.common.attention_backend import (
    check_attention_backend_config, is_registered_attention_backend)
from tpu_inference.layers.common.sharding import ShardingConfigManager
from tpu_inference.logger import init_logger

# TODO: These dummy ops bypass vLLM's eager CUDA-specific imports during
# Sequence Parallelism initialization. Our TPU SP implementation (see
# vllmQuantLinearConfig) is independent of upstream compilation logic.
# Revisit to see if these imports can be guarded or disabled for TPU.

try:
    import vllm._C  # noqa: F401
except ImportError:
    # Ensure the _C namespace exists
    if not hasattr(torch.ops, "_C"):
        torch.library.define("_C::dummy", "() -> ()")

    def _register_dummy(name: str, schema: str):
        if not hasattr(torch.ops._C, name):
            torch.library.define(f"_C::{name}", schema)
            torch.library.impl(f"_C::{name}", "default",
                               lambda *args, **kwargs: None)

    # Register the ops vLLM expects
    _register_dummy("rms_norm",
                    "(Tensor input, Tensor weight, float epsilon) -> Tensor")
    _register_dummy(
        "fused_add_rms_norm",
        "(Tensor input, Tensor residual, Tensor weight, float epsilon) -> (Tensor, Tensor)"
    )
    _register_dummy(
        "rotary_embedding",
        "(Tensor positions, Tensor query, Tensor key, int head_size, Tensor cos_sin_cache, bool is_neox) -> ()"
    )
    _register_dummy("static_scaled_fp8_quant",
                    "(Tensor input, Tensor scale) -> Tensor")
    _register_dummy("dynamic_scaled_fp8_quant",
                    "(Tensor input, Tensor scale) -> Tensor")
    _register_dummy("dynamic_per_token_scaled_fp8_quant",
                    "(Tensor input, Tensor scale) -> Tensor")
    _register_dummy("silu_and_mul", "(Tensor input) -> Tensor")
    _register_dummy(
        "rms_norm_static_fp8_quant",
        "(Tensor input, Tensor weight, Tensor scale, float epsilon) -> Tensor")
    _register_dummy(
        "fused_add_rms_norm_static_fp8_quant",
        "(Tensor input, Tensor residual, Tensor weight, Tensor scale, float epsilon) -> (Tensor, Tensor)"
    )
    _register_dummy(
        "rms_norm_dynamic_per_token_quant",
        "(Tensor input, Tensor weight, Tensor scale, float epsilon) -> Tensor")

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig
    from vllm.config.cache import BlockSize
    from vllm.inputs import ProcessorInputs, PromptType
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams, SamplingType
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig
else:
    BlockSize = None
    ModelConfig = None
    VllmConfig = None
    PoolingParams = None
    AttentionBackendEnum = None
    SamplingParams = None
    SamplingType = None
    PromptType = None
    ProcessorInputs = None

logger = init_logger(__name__)


@contextlib.contextmanager
def _no_uniproc_startup_threads(*args, **kwargs):
    yield


def _disable_uniproc_startup_thread_cap() -> None:
    """Undo vllm-project/vllm#58946 for the TPU UniProcExecutor path.

    vllm#58946 wraps EngineCore process start in `torch.set_num_threads(n)`
    plus `OMP_NUM_THREADS=n` when the executor is a UniProcExecutor. On TPU
    the processes forked after that (EngineCore, then the DPScheduler workers)
    hang inside libgomp, so e.g. Mistral-Small-4 with DP attention never
    finishes its first step. Keep the pre-#58946 behavior on TPU.
    """
    try:
        engine_utils = importlib.import_module("vllm.v1.engine.utils")
    except ImportError:
        return
    if getattr(engine_utils, "_configure_uniproc_startup_threads",
               None) in (None, _no_uniproc_startup_threads):
        return
    engine_utils._configure_uniproc_startup_threads = (
        _no_uniproc_startup_threads)
    logger.info("Disabled vLLM UniProc EngineCore startup thread cap "
                "(vllm#58946) on TPU.")


class _PaddedNumHeads(int):
    """int subclass tagging a padded num_attention_heads value.

    Stores ``unpadded_num_heads`` so callers can detect active GQA head padding
    via ``isinstance(num_heads, _PaddedNumHeads)`` instead of a string-keyed
    attribute on ``hf_text_config``. Paired with ``_PaddedHiddenSize`` so that
    only ``hidden_size // num_heads`` (e.g. ``Qwen2Attention.__init__``, which
    ignores ``config.head_dim``) resolves to the unpadded ``head_dim`` without
    affecting unrelated floor divisions by the same integer (such as
    ``hidden_size // tp_size``).
    """

    def __new__(cls, value: int, unpadded_num_heads: int) -> "_PaddedNumHeads":
        obj = super().__new__(cls, value)
        obj.unpadded_num_heads = int(unpadded_num_heads)
        return obj

    def __reduce__(self) -> tuple[type, tuple[int, int]]:
        return (_PaddedNumHeads, (int(self), self.unpadded_num_heads))


class _PaddedHiddenSize(int):
    """int subclass that returns head_dim when floor-divided by _PaddedNumHeads.

    Required for vLLM model constructors such as ``Qwen2Attention`` that derive
    ``self.head_dim = hidden_size // self.total_num_heads`` directly from
    ``config.hidden_size`` and ``config.num_attention_heads`` instead of
    reading ``config.head_dim``. Plain integer divisors (e.g.,
    ``hidden_size // 16``) use standard integer division so unrelated
    arithmetic is unaffected.
    """

    def __new__(
        cls,
        value: int,
        padded_num_heads: int,
        head_dim: int,
    ) -> "_PaddedHiddenSize":
        obj = super().__new__(cls, value)
        obj._padded_num_heads = padded_num_heads
        obj._head_dim = head_dim
        return obj

    def __floordiv__(self, other: object) -> Any:
        if (isinstance(other, _PaddedNumHeads)
                and other == self._padded_num_heads):
            return self._head_dim
        return int.__floordiv__(self, other)

    def __reduce__(self) -> tuple[type, tuple[int, int, int]]:
        return (
            _PaddedHiddenSize,
            (int(self), self._padded_num_heads, self._head_dim),
        )


class TpuPlatform(Platform):
    _enum = PlatformEnum.TPU
    device_name: str = "tpu"
    device_type: str = "tpu"
    dispatch_key: str = "XLA"
    ray_device_key: str = "TPU"
    device_control_env_var: str = "TPU_VISIBLE_CHIPS"
    # Bypass torch.compile; torchax defers all compilation to JAX
    simple_compile_backend: str = "eager"

    supported_quantization: list[str] = [
        "compressed-tensors", "auto_awq", "fp8", "gpt_oss_mxfp4",
        "modelopt_fp4", "deepseek_v4_fp8"
    ]

    def set_device(self, device: torch.device) -> None:
        # No-op on TPU since JAX/libtpu handles device management internally.
        pass

    additional_env_vars: list[str] = [
        "PHASED_PROFILING_DIR",
        "MOE_HIERARCHICAL_DISPATCH",
        "MOE_HIERARCHICAL_COLLECT",
        "MOE_FOLD_ROUTING_INTO_DISPATCH",
        "RAGGED_GATHER_MAX_ROW_SUBCHUNKS",
        "RAGGED_GATHER_TRIM_ROWS",
        "MOE_TC_PERMUTE",
        "MOE_TC_PERMUTE_CAPACITY_FACTOR",
        "MOE_RAGGED_A2A",
        "MOE_RAGGED_A2A_CAPACITY_FACTOR",
        "USE_FUSED_EP_MOE_V2",
        "FUSED_EP_MOE_V2_CAPACITY",
        "FUSED_EP_MOE_V2_SHARDED_PLAN",
        "USE_ROUTING_MOE",
        "ROUTING_MOE_REMOTE_SCATTER",
        "TPU_CHIPS_PER_HOST_BOUNDS",
        "TPU_HOST_BOUNDS",
        "TPU_MULTIHOST_BACKEND",
        "VLLM_MLA_DISABLE",
        "TPU_BACKEND_TYPE",
        "NEW_MODEL_DESIGN",
        "MODEL_IMPL_TYPE",
        "VLLM_DISABLE_SHARED_EXPERTS_STREAM",
        "MOE_REQUANTIZE_BLOCK_SIZE",
        "MOE_REQUANTIZE_WEIGHT_DTYPE",
        "MOE_STAGE_WEIGHTS_ON_HOST",
        "USE_JAX_PROFILER_SERVER",
        "JAX_PROFILER_SERVER_PORT",
        "ENABLE_RS_KERNEL",
        "USE_GMM_FUSED_RS_KERNEL",
        "MOE_ALL_GATHER_ACTIVATION_DTYPE",
        "SKIP_MAMBA_SCHEDULER_BLOCKS",
        "USE_FULL_KVCACHE_FOR_SLIDING_WINDOW",
        "TPU_MESH_ATTN_DP_RING",
        "TPU_PAD_GQA_HEADS",
    ]

    @classmethod
    def get_attn_backend_cls(cls, selected_backend: "AttentionBackendEnum",
                             attn_selector_config: "AttentionSelectorConfig",
                             **kwargs) -> str:
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        use_mla = attn_selector_config.use_mla
        if use_mla:
            # MLA layers do not run a registered backend.
            if is_registered_attention_backend(selected_backend):
                raise ValueError(
                    f"--attention-backend {selected_backend.name.lower()} "
                    "does not support MLA models.")
            selected_backend = AttentionBackendEnum.FLASH_ATTN_MLA
        elif is_registered_attention_backend(selected_backend):
            # A registered TPU backend; its name resolves to its own vLLM
            # attention backend class.
            pass
        elif selected_backend != AttentionBackendEnum.FLASH_ATTN:
            logger.info("Cannot use %s backend on TPU. Setting to FLASH_ATTN.",
                        selected_backend)
            selected_backend = AttentionBackendEnum.FLASH_ATTN
        logger.info("Using %s backend.", selected_backend.name)
        return selected_backend.get_path()

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        try:
            if vllm_envs.VLLM_TPU_USING_PATHWAYS:
                # Causes mutliprocess accessing IFRT when calling jax.devices()
                return "TPU v6 lite"
            else:
                # The tpu_info package, upon being imported, executes
                # _initialize_libtpu_safely(), which attempts to start a new
                # process (process.start()). Python's multiprocessing module
                # forbids starting new processes, resulting in error.
                # So import tpu_info here instead.
                from tpu_info import device
                chip_type, _ = device.get_local_chips()
                return f"TPU {chip_type.name}"
        except Exception as e:
            logger.warning(f"Error getting device name: {e}")
            return 'TPU'

    @classmethod
    def fp8_dtype(cls) -> torch.dtype:
        if cls.get_device_name().lower() == "tpu v6e":
            logger.info(
                "Automatically using fp8_e5m2 for FP8 KV cache on TPU v6e.")
            return torch.float8_e5m2
        return torch.float8_e4m3fn

    @classmethod
    def mem_get_info(cls) -> Tuple[int, int]:
        """
        Returns (free_memory, total_memory) in bytes for the specified TPU device.
        """
        # Fetch TPU memory statistics via JAX
        # On TPU SPMD, we need to aggregate both the limit and usage across all
        # local devices because global tensor dimensions are used for budget calculations.
        total_memory = 0
        bytes_in_use = 0
        for d in jax.local_devices():
            stats = d.memory_stats()
            total_memory += stats.get('bytes_limit', 0)
            bytes_in_use += stats.get('bytes_in_use', 0)

        free_memory = total_memory - bytes_in_use
        return free_memory, total_memory

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        raise NotImplementedError

    @classmethod
    def is_async_output_supported(cls, enforce_eager: Optional[bool]) -> bool:
        return False

    @classmethod
    def get_punica_wrapper(cls) -> str:
        return "tpu_inference.lora.torch_punica_tpu.PunicaWrapperTPU"

    @classmethod
    def get_infinity_values(cls, dtype: jnp.dtype) -> Tuple[float, float]:
        return jnp.finfo(dtype).min, jnp.finfo(dtype).max

    @classmethod
    def can_update_inplace(cls):
        return False

    @classmethod
    def get_lora_vocab_padding_size(cls) -> int:
        return 1

    @classmethod
    def inference_mode(cls):
        return True

    @classmethod
    def _initialize_sharding_config(cls, vllm_config: VllmConfig) -> None:

        sharding_config = ShardingConfigManager.from_vllm_config(vllm_config)
        vllm_config.sharding_config = sharding_config
        logger.info(f"Initialized sharding configuration: {sharding_config}")

    @classmethod
    def _resolve_multiprocess_dp(cls, vllm_config: VllmConfig) -> None:
        """vLLM-native multi-process DP only works for online `vllm serve` (which
        sets _api_process_rank to -1) with DP > 1, and not with attention DP or
        on Pathways.
        """
        pc = vllm_config.parallel_config
        if pc.data_parallel_size <= 1:
            return
        enable_dp_attention = vllm_config.additional_config.get(
            "sharding", {}).get("sharding_strategy",
                                {}).get("enable_dp_attention", False)
        incompatible = enable_dp_attention or vllm_envs.VLLM_TPU_USING_PATHWAYS

        requested = envs.TPU_MULTIPROCESS_DP
        if requested is not None:
            if requested and incompatible:
                raise ValueError(
                    "TPU_MULTIPROCESS_DP=1 is not supported with attention DP "
                    "(enable_dp_attention) or on Pathways. Set "
                    "TPU_MULTIPROCESS_DP=0 to use single-process SPMD DP.")
            return

        # Unset: only the `vllm serve` launcher (which sets _api_process_rank to
        # -1) auto-enables it; offline LLM() (rank 0) falls back to SPMD.
        online_serving = getattr(pc, "_api_process_rank", 0) == -1
        os.environ["TPU_MULTIPROCESS_DP"] = ("1" if online_serving
                                             and not incompatible else "0")
        logger.info("Resolved TPU_MULTIPROCESS_DP=%s",
                    os.environ["TPU_MULTIPROCESS_DP"])

    @classmethod
    def _validate_gqa_padding_model_impl(
        cls,
        model_config: Any,
        vllm_config: Optional[VllmConfig] = None,
        is_draft_model: Optional[bool] = None,
    ) -> None:
        """Fails fast when GQA head padding would run on a non-vLLM backend."""
        if is_draft_model is None:
            # Called from ModelConfig.verify_with_parallel_config before
            # VllmConfig exists; if either target or draft explicitly opts into
            # vLLM, defer exact role validation to check_and_update_config.
            if (envs.MODEL_IMPL_TYPE == "vllm"
                    or envs.DRAFT_MODEL_IMPL_TYPE == "vllm"):
                return
            impl_env_name = "MODEL_IMPL_TYPE"
            impl_env = envs.MODEL_IMPL_TYPE
        elif is_draft_model:
            impl_env_name = "DRAFT_MODEL_IMPL_TYPE"
            impl_env = envs.DRAFT_MODEL_IMPL_TYPE
        else:
            impl_env_name = "MODEL_IMPL_TYPE"
            impl_env = envs.MODEL_IMPL_TYPE

        if impl_env == "vllm":
            return
        if impl_env != "auto":
            raise ValueError(
                f"TPU_PAD_GQA_HEADS=1 is only supported with the vLLM model "
                f"implementation ({impl_env_name}=vllm), got "
                f"{impl_env_name}={impl_env!r}. Set {impl_env_name}=vllm to "
                f"use GQA head padding.")

        hf_config = (getattr(model_config, "hf_config", None)
                     or getattr(model_config, "hf_text_config", None))
        architectures = getattr(hf_config, "architectures", None) or []
        if not architectures:
            return

        from tpu_inference.models.common import model_loader

        if vllm_config is not None and len(architectures) == 1:
            resolved_impl = model_loader.resolve_model_impl_type(
                vllm_config, is_draft_model=bool(is_draft_model))
            if resolved_impl == "vllm":
                return
        elif architectures[0] in model_loader._VLLM_PREFERRED_ARCHITECTURES:
            return

        # Unregistered architectures fall back to vLLM in model_loader.get_model;
        # only reject architectures that actually load through flax_nnx.
        try:
            model_loader._get_model_architecture(hf_config)
        except model_loader.UnsupportedArchitectureError:
            return

        raise ValueError(
            f"TPU_PAD_GQA_HEADS=1 is only supported with the vLLM model "
            f"implementation ({impl_env_name}=vllm), but architecture "
            f"{architectures[0]!r} resolves to 'flax_nnx' under "
            f"{impl_env_name}='auto'. Set {impl_env_name}=vllm to use GQA "
            f"head padding.")

    @classmethod
    def _maybe_pad_gqa_attention_heads_for_model(
        cls,
        model_config: Optional[ModelConfig],
        parallel_config: Optional[object],
        *,
        vllm_config: Optional[VllmConfig] = None,
        lora_config: Optional[object] = None,
        is_draft_model: Optional[bool] = None,
    ) -> None:
        """Pads GQA query heads when num_attention_heads % tp_size != 0."""
        if not envs.TPU_PAD_GQA_HEADS:
            return
        if model_config is None or parallel_config is None:
            return
        tp_size = getattr(parallel_config, "tensor_parallel_size", 1)
        if not isinstance(tp_size, int) or tp_size <= 1:
            return
        hf_text_config = getattr(model_config, "hf_text_config", None)
        if hf_text_config is None:
            return
        if getattr(hf_text_config, "is_heterogeneous", False) is True:
            logger.warning(
                "Skipping GQA head padding: heterogeneous per-layer attention "
                "config is not supported.")
            return
        try:
            raw_num_heads = getattr(hf_text_config, "num_attention_heads",
                                    None)
            orig_num_heads = (raw_num_heads.unpadded_num_heads
                              if isinstance(raw_num_heads, _PaddedNumHeads)
                              else raw_num_heads)
            num_kv_heads = getattr(hf_text_config, "num_key_value_heads", None)
            raw_hidden_size = getattr(hf_text_config, "hidden_size", None)
            explicit_head_dim = getattr(hf_text_config, "head_dim", None)
        except RuntimeError as e:
            logger.warning(
                "Skipping GQA head padding: heterogeneous per-layer attention "
                "config is not supported (%s).",
                e,
            )
            return

        if (not isinstance(orig_num_heads, int)
                or not isinstance(raw_hidden_size, int)
                or orig_num_heads <= 0):
            return
        if orig_num_heads % tp_size == 0:
            return

        if (not isinstance(num_kv_heads, int) or num_kv_heads <= 0
                or num_kv_heads == orig_num_heads):
            logger.warning(
                "Skipping GQA head padding: num_attention_heads=%d is not "
                "divisible by tensor_parallel_size=%d, but model is not GQA "
                "(num_key_value_heads=%r).",
                orig_num_heads,
                tp_size,
                num_kv_heads,
            )
            return
        if orig_num_heads % num_kv_heads != 0 or tp_size % num_kv_heads != 0:
            logger.warning(
                "Skipping GQA head padding: ineligible head geometry "
                "(num_attention_heads=%d, num_key_value_heads=%d, "
                "tensor_parallel_size=%d).",
                orig_num_heads,
                num_kv_heads,
                tp_size,
            )
            return

        # Fail fast on unsupported configurations whenever padding activates.
        if getattr(model_config, "use_mla", False) is True:
            raise ValueError(
                "TPU_PAD_GQA_HEADS=1 is not supported with MLA models "
                "(use_mla=True).")
        quantization = getattr(model_config, "quantization", None)
        if quantization is not None:
            raise ValueError(
                f"TPU_PAD_GQA_HEADS=1 is not supported with quantized "
                f"checkpoints (quantization={quantization!r}). Disable "
                f"TPU_PAD_GQA_HEADS or use an unquantized checkpoint.")
        if lora_config is not None:
            raise ValueError(
                "TPU_PAD_GQA_HEADS=1 is not supported with LoRA "
                "(lora_config is set).")
        cls._validate_gqa_padding_model_impl(
            model_config,
            vllm_config=vllm_config,
            is_draft_model=is_draft_model,
        )

        hidden_size = int(raw_hidden_size)
        head_dim = (int(explicit_head_dim)
                    if isinstance(explicit_head_dim, int)
                    and explicit_head_dim > 0 else
                    hidden_size // orig_num_heads)
        # Since tp_size % num_kv_heads == 0, lcm(num_kv_heads, tp_size) == tp_size.
        padded_num_heads = ((orig_num_heads + tp_size - 1) // tp_size) * tp_size
        if (getattr(hf_text_config, "num_attention_heads", None)
                == padded_num_heads and isinstance(
                    getattr(hf_text_config, "hidden_size", None),
                    _PaddedHiddenSize)
                and isinstance(
                    getattr(hf_text_config, "num_attention_heads", None),
                    _PaddedNumHeads)):
            return

        # Mutate only hf_text_config; when hf_config is hf_text_config (dense
        # text models), both references observe the update without touching a
        # composite VLM hf_config.
        hf_text_config.head_dim = head_dim
        hf_text_config.hidden_size = _PaddedHiddenSize(hidden_size,
                                                       padded_num_heads,
                                                       head_dim)
        hf_text_config.num_attention_heads = _PaddedNumHeads(
            padded_num_heads, orig_num_heads)

        if hasattr(model_config, "get_model_arch_config"):
            model_config.model_arch_config = (
                model_config.get_model_arch_config())
        logger.info(
            "Padded GQA num_attention_heads %d -> %d (num_kv_heads=%d,"
            " head_dim=%d) for tensor_parallel_size=%d.",
            orig_num_heads,
            padded_num_heads,
            num_kv_heads,
            head_dim,
            tp_size,
        )

    @classmethod
    def _maybe_pad_gqa_attention_heads(cls, vllm_config: VllmConfig) -> None:
        lora_config = getattr(vllm_config, "lora_config", None)
        cls._maybe_pad_gqa_attention_heads_for_model(
            vllm_config.model_config,
            vllm_config.parallel_config,
            vllm_config=vllm_config,
            lora_config=lora_config,
            is_draft_model=False,
        )
        speculative_config = getattr(vllm_config, "speculative_config", None)
        draft_model_config = getattr(speculative_config, "draft_model_config",
                                     None)
        if draft_model_config is not None:
            draft_parallel_config = (getattr(speculative_config,
                                             "draft_parallel_config", None)
                                     or vllm_config.parallel_config)
            cls._maybe_pad_gqa_attention_heads_for_model(
                draft_model_config,
                draft_parallel_config,
                vllm_config=vllm_config,
                lora_config=lora_config,
                is_draft_model=True,
            )

    @classmethod
    def _install_gqa_head_padding_config_hook(cls) -> None:
        """Hooks ModelConfig.verify_with_parallel_config to pad GQA heads before validation."""
        if not envs.TPU_PAD_GQA_HEADS:
            return
        try:
            from vllm.config.model import ModelConfig as _VllmModelConfig
        except ImportError:
            return
        if getattr(
                _VllmModelConfig.verify_with_parallel_config,
                "_tpu_gqa_padding_patched",
                False,
        ):
            return
        orig_verify = _VllmModelConfig.verify_with_parallel_config

        @functools.wraps(orig_verify)
        def _verify_with_parallel_config(self: Any,
                                         parallel_config: Any) -> Any:
            cls._maybe_pad_gqa_attention_heads_for_model(self, parallel_config)
            return orig_verify(self, parallel_config)

        _verify_with_parallel_config._tpu_gqa_padding_patched = True  # type: ignore[attr-defined]
        _VllmModelConfig.verify_with_parallel_config = (
            _verify_with_parallel_config)

    @classmethod
    def pre_register_and_update(cls, parser: Optional[Any] = None) -> None:
        cls._install_gqa_head_padding_config_hook()

    @classmethod
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        cls._maybe_pad_gqa_attention_heads(vllm_config)
        cls._resolve_multiprocess_dp(vllm_config)

        if vllm_envs.VLLM_TPU_USING_PATHWAYS:
            assert not vllm_envs.VLLM_ENABLE_V1_MULTIPROCESSING, (
                "VLLM_ENABLE_V1_MULTIPROCESSING must be 0 when using Pathways(JAX_PLATFORMS=proxy)"
            )

        if vllm_config.model_config and vllm_config.model_config.use_mla:
            if not envs.NEW_MODEL_DESIGN or not vllm_config.additional_config.get(
                    "sharding", {}).get("sharding_strategy", {}).get(
                        "enable_dp_attention", False):
                raise ValueError(
                    "MLA models require both the NEW_MODEL_DESIGN=1 environment "
                    "variable to be set and DP attention set via: --additional_config \'{\"sharding\": {\"sharding_strategy\": {\"enable_dp_attention\": true}}}\'"
                )
        cls._initialize_sharding_config(vllm_config)

        cache_config = vllm_config.cache_config
        if (cache_config and getattr(cache_config, "mamba_cache_mode", "none")
                == "all"):
            raise NotImplementedError(
                "mamba_cache_mode 'all' is not supported on TPU; the mamba "
                "pool is sized for resident state only. Use 'align' (the "
                "default when prefix caching is enabled) or 'none'.")

        # Hybrid models only support prefix caching + spec decode with n-gram
        # or MTP, batched RPA (verify windows in decode segment), and PP=1
        # (non-last PP stages don't sample tokens to update `mamba_read_offset`).
        if mamba_prefix_caching_enabled(cache_config,
                                        vllm_config.model_config):
            speculative_config = vllm_config.speculative_config
            spec_method = getattr(speculative_config, "method", None)
            pp_size = vllm_config.parallel_config.pipeline_parallel_size
            if speculative_config is not None and (
                    spec_method not in ("ngram", "mtp")
                    or not envs.USE_BATCHED_RPA_KERNEL or pp_size > 1):
                logger.warning(
                    "[tpu_platform] Disabling prefix caching: hybrid "
                    "(mamba/linear-attention) models only support cached "
                    "prefixes with n-gram or MTP speculative decoding, "
                    "USE_BATCHED_RPA_KERNEL=1, and pipeline_parallel_size=1 "
                    "on TPU (got method=%r, USE_BATCHED_RPA_KERNEL=%s, "
                    "pipeline_parallel_size=%d).", spec_method,
                    envs.USE_BATCHED_RPA_KERNEL, pp_size)
                set_mamba_prefix_caching(cache_config, False)
                # Override even an explicit --mamba-block-size: vLLM requires
                # mamba_block_size == max_model_len when prefix caching is off.
                if getattr(cache_config, "mamba_block_size", None) is not None:
                    cache_config.mamba_block_size = (
                        vllm_config.model_config.max_model_len)
            elif (cache_config.prefix_match_unit is not None and
                  cache_config.prefix_match_unit < cache_config.block_size):
                # Mamba prefix caching asks the worker to copy state between
                # blocks when a request partially hits a cached block, which
                # only arises when block hashes are finer than the block size
                # (DCP, or an explicit --prefix-match-unit). Nothing on the TPU
                # side performs those copies, and skipping them would resume a
                # request from an unwritten block.
                raise NotImplementedError(
                    "Prefix match unit smaller than the block size is not "
                    "supported on TPU with mamba prefix caching because the "
                    "TPU runner does not implement KV cache block copies; "
                    "leave --prefix-match-unit unset.")
            elif cache_config.enable_prefix_caching:
                from tpu_inference.core.hybrid_coordinator import \
                    install_hybrid_coordinator_hooks
                install_hybrid_coordinator_hooks(vllm_config)

        # vLLM's mm_device_do_normalize skips do_rescale/do_normalize in the
        # CPU processor and instead normalizes inside the vLLM model's vision
        # tower (FusedInputNorm). JAX-native multimodal models consume the
        # processor's pixel_values directly and have no device-side norm, so
        # they would silently run the ViT on unnormalized pixels. Keep the
        # normalization in the CPU processor for the JAX-native path.
        mm_cfg = getattr(vllm_config.model_config, "multimodal_config", None) \
            if vllm_config.model_config else None
        if mm_cfg is not None and getattr(mm_cfg, "mm_device_do_normalize",
                                          False):
            from tpu_inference.models.common.model_loader import \
                resolve_model_impl_type
            impl = resolve_model_impl_type(vllm_config)
            if impl != "vllm":
                logger.warning(
                    "[tpu_platform] Disabling mm_device_do_normalize: the "
                    "JAX-native multimodal path normalizes images in the CPU "
                    "processor; device-side FusedInputNorm only exists in the "
                    "vLLM model implementation.")
                mm_cfg.mm_device_do_normalize = False

        # For v0, the default block size is 16.
        if cache_config and not cache_config.user_specified_block_size:
            if vllm_config.model_config:
                if vllm_config.model_config.use_mla:
                    from tpu_inference.layers.vllm.backends.flash_attn_mla import \
                        PallasMLAttentionBackend
                    cache_config.block_size = PallasMLAttentionBackend.get_page_size(
                        vllm_config)  # type: ignore[assignment]
                else:
                    from tpu_inference.layers.vllm.backends.flash_attn import \
                        PallasAttentionBackend
                    cache_config.block_size = PallasAttentionBackend.get_page_size(
                        vllm_config)  # type: ignore[assignment]
                    min_page_size = PallasAttentionBackend.get_min_page_size(
                        vllm_config)
                    if min_page_size > cache_config.block_size:
                        logger.warning(
                            "Increase the page size from %s to %s to avoid SMEM OOM",
                            cache_config.block_size,
                            min_page_size,
                        )
                        cache_config.block_size = min_page_size  # type: ignore[assignment]

        check_attention_backend_config(vllm_config)

        parallel_config = vllm_config.parallel_config
        scheduler_config = vllm_config.scheduler_config
        parallel_config.worker_cls = \
                        "tpu_inference.worker.tpu_worker.TPUWorker"

        multihost_backend = envs.TPU_MULTIHOST_BACKEND
        if not multihost_backend:  # Single host
            if parallel_config.pipeline_parallel_size == 1:
                logger.info("Force using UniProcExecutor for JAX on "
                            "single host without pipeline parallelism.")
                parallel_config.distributed_executor_backend = "uni"
                _disable_uniproc_startup_thread_cap()
            else:
                logger.info("Force using MultiprocExecutor for JAX on "
                            "single host with pipeline parallelism.")
                from tpu_inference.executors.multiproc_executor import \
                    MultiprocExecutor
                parallel_config.distributed_executor_backend = MultiprocExecutor
        elif multihost_backend == "ray":
            # RayDistributedExecutorV2 is the only Ray executor; upstream vLLM
            # removed the legacy compiled-graph RayDistributedExecutor.
            from tpu_inference.executors.ray_distributed_executor_v2 import \
                RayDistributedExecutorV2
            parallel_config.distributed_executor_backend = RayDistributedExecutorV2
            logger.info(
                "Force using RayDistributedExecutorV2 for JAX on multihost.")
        else:
            logger.warning(
                f"Unknown TPU multihost backend: {multihost_backend}. "
                "Using uniproc_executor.")
            parallel_config.distributed_executor_backend = "uni"

        if scheduler_config.is_multimodal_model and not \
            scheduler_config.disable_chunked_mm_input:
            logger.warning(
                "TPU does not support running Multimodal models"
                " without setting `--disable_chunked_mm_input`. "
                "If you are serving a multimodal model, please explicitly add the "
                "`--disable-chunked-mm-input` flag to your server command to avoid execution failures."
            )

        kv_transfer_config = vllm_config.kv_transfer_config
        if kv_transfer_config is not None:
            allowed = ("TPUConnector", "TPUConnectorHMA",
                       "TPUOffloadConnector", "RaidenOffloadConnector")
            if kv_transfer_config.kv_connector not in allowed:
                raise ValueError(
                    f"Unsupported kv_connector "
                    f"'{kv_transfer_config.kv_connector}' for the TPU "
                    f"platform. Expected one of {allowed}.")

        enable_continue_decode = vllm_config.additional_config.get(
            "enable_continue_decode", False)
        is_pooling_model = vllm_config.model_config.runner_type == "pooling"

        # N-gram proposals run on host CPU and require synchronous scheduling.
        # Pin False even when None so later defaults cannot re-enable it, and
        # run before update_vllm_config_for_dp_scheduler wraps Scheduler.
        if (scheduler_config.async_scheduling is not False
                and vllm_config.speculative_config is not None
                and vllm_config.speculative_config.method == "ngram"):
            if scheduler_config.async_scheduling:
                logger.warning(
                    "[tpu_platform] Disabling async_scheduling: n-gram "
                    "speculative decoding runs on host CPU and requires "
                    "synchronous scheduling on TPU.")
            scheduler_config.async_scheduling = False

        # Late initialization to avoid circular import.
        from tpu_inference.core.sched.dp_scheduler import \
            update_vllm_config_for_dp_scheduler
        update_vllm_config_for_dp_scheduler(vllm_config)

        if enable_continue_decode:
            if parallel_config.pipeline_parallel_size > 1:
                raise ValueError(
                    "continue_decode is not supported with pipeline parallelism"
                )
            if is_pooling_model:
                raise ValueError(
                    "continue_decode is not supported for pooling models")
            if vllm_config.speculative_config is not None:
                raise ValueError(
                    "continue_decode is not supported with speculative decoding"
                )

            from tpu_inference.core.sched.utils import \
                patch_vllm_scheduler_for_continue_decode
            patch_vllm_scheduler_for_continue_decode()

    @classmethod
    def update_block_size_for_backend(cls, vllm_config: VllmConfig) -> None:
        # TODO: TPU still sets block_size in check_and_update_config.
        # Move that logic here so block_size is chosen by the backend.
        cache_config = vllm_config.cache_config
        logger.info(f"Using cache_config.block_size: "
                    f"{cache_config.block_size} "
                    f"instead of overriding with _align_hybrid_block_size() "
                    f"since we set mamba_page_size_padded in "
                    f"kv_cache_manager.py")

        # `_align_hybrid_block_size` is where upstream ties the mamba block
        # size to the (now final) attention block size in align mode. Skipping
        # that function leaves `mamba_block_size` at whatever it was when
        # `MambaModelConfig` ran, which is the pre-TPU default rather than the
        # block size we settled on. The two must agree: a mamba group whose
        # block size divides the attention one drives `hash_block_size` below
        # the block size, which turns on partial prefix-cache hits and their
        # copy-on-write state copies (unimplemented on TPU).
        if mamba_prefix_caching_enabled(cache_config,
                                        vllm_config.model_config):
            if cache_config.mamba_block_size != cache_config.block_size:
                logger.info(
                    "Setting mamba_block_size to %d to match the attention "
                    "block size (was %s) for mamba prefix caching.",
                    cache_config.block_size, cache_config.mamba_block_size)
                cache_config.mamba_block_size = cache_config.block_size
            if (cache_config.prefix_match_unit is not None and
                    cache_config.prefix_match_unit < cache_config.block_size):
                raise NotImplementedError(
                    "Prefix match unit smaller than the block size is not "
                    "supported on TPU with mamba prefix caching because the "
                    "TPU runner does not implement KV cache block copies; "
                    "leave --prefix-match-unit unset.")
            spec_cfg = vllm_config.speculative_config
            if (spec_cfg is not None
                    and cache_config.mamba_block_size is not None
                    and spec_cfg.num_speculative_tokens
                    >= cache_config.block_size):
                raise ValueError(
                    f"Mamba prefix caching (align mode) with speculative "
                    f"decoding requires num_speculative_tokens "
                    f"({spec_cfg.num_speculative_tokens}) < mamba_block_size "
                    f"({cache_config.block_size}).")
            from tpu_inference.core.hybrid_coordinator import \
                maybe_install_hybrid_coordinator_hooks
            maybe_install_hybrid_coordinator_hooks(vllm_config)

    @classmethod
    def is_pin_memory_available(cls):
        logger.warning("Pin memory is not supported on TPU.")
        return False

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "vllm.distributed.device_communicators.tpu_communicator.TpuCommunicator"  # noqa

    @classmethod
    def use_all_gather(cls) -> bool:
        return True

    @classmethod
    def supports_v1(cls, model_config: ModelConfig) -> bool:
        # V1 support on TPU is experimental
        return True

    @classmethod
    def validate_request(
        cls,
        processed_inputs: ProcessorInputs,
        params: Union["SamplingParams", PoolingParams],
    ) -> None:
        """Raises if this request is unsupported on this platform"""
        from vllm.sampling_params import SamplingParams, SamplingType

        if isinstance(params, SamplingParams):
            if params.sampling_type == SamplingType.RANDOM_SEED:
                raise ValueError("JAX does not support per-request seed.")

    @classmethod
    def is_kv_cache_dtype_supported(cls, kv_cache_dtype: str,
                                    model_config: ModelConfig) -> bool:
        return True

    @classmethod
    def use_sync_weight_loader(cls) -> bool:
        """
        Returns if the current platform needs to sync weight loader.
        """
        return True

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        return True

    @classmethod
    def current_device(cls) -> torch.device:
        """
        Get the current device for the current platform.

        This is mostly a placeholder since this method isn't
        currently called from TPU Inference but instead
        from upstream vLLM.  This won't be an issue,
        however, because we'll manually place tensors
        on the TPU device(s).
        """
        return torch.device("cpu")

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        random.seed(seed)
        numpy.random.seed(seed)


TpuPlatform._install_gqa_head_padding_config_hook()
