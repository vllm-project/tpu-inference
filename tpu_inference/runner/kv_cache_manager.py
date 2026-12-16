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
import dataclasses
import functools
import os
import sys
import typing
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Callable, List, Optional

import jax
import jax.numpy as jnp
import vllm.envs as envs
from jax.sharding import NamedSharding, PartitionSpec
from torchax.ops.mappings import t2j_dtype
from vllm.config import get_layers_from_vllm_config, set_current_vllm_config
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.abstract import (
    MambaBase, get_mamba_num_speculative_blocks)
from vllm.model_executor.layers.mla import MLAAttention
from vllm.models.deepseek_v4.attention import (DeepseekV4Attention,
                                               DeepseekV4IndexerCache)
from vllm.models.deepseek_v4.compressor import CompressorStateCache
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekV4SWACache
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import (FullAttentionManager,
                                                       MambaManager,
                                                       SlidingWindowManager)
from vllm.v1.kv_cache_interface import (AttentionSpec, KVCacheConfig,
                                        KVCacheLayerConfig, KVCacheSpec,
                                        MambaSpec, MLAAttentionSpec)

from tpu_inference import envs as tpu_envs
from tpu_inference import utils
from tpu_inference import utils as common_utils
from tpu_inference.core.hybrid_coordinator import (  # noqa: F401
    DEFAULT_MAMBA_CACHE_MULTIPLIER, gdn_spec_scratch_num_blocks,
    is_mamba_group, mamba_blocks_per_request, mamba_pool_size,
    maybe_install_hybrid_coordinator_hooks, set_mamba_num_blocks,
    uses_gdn_spec_scratch)
from tpu_inference.core.mamba_prefix_caching import (
    mamba_manager_params, mamba_prefix_caching_enabled)
from tpu_inference.core.runner_slot_mamba import \
    maybe_runner_slot_mamba_layer_config
from tpu_inference.layers.common.sharding import ShardingAxisName
from tpu_inference.logger import init_logger
from tpu_inference.models.common.kv_share import compute_kv_share_map
from tpu_inference.offload.utils import get_kv_connector_cache_layout
from tpu_inference.runner import utils as runner_utils
from tpu_inference.runner.input_batch import CachedRequestState, InputBatch
from tpu_inference.runner.kv_cache import (KVCacheMetadata,
                                           create_kv_cache_of_shape,
                                           create_kv_caches,
                                           create_mamba_cache,
                                           get_attention_page_size_bytes)
from tpu_inference.spec_decode.methods import uses_gemma4_mtp

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.request import Request

    from tpu_inference.runner.tpu_runner import TPUModelRunner

logger = init_logger(__name__)

# default layout (order) used by kv cache manager
# N=num_blocks, H=num_heads and D=head_size
DEFAULT_KV_CACHE_LAYOUT = "NHD"


def is_cache_for_ds_v4(attn_module: AttentionLayerBase) -> bool:
    return isinstance(attn_module, DeepseekV4IndexerCache) or isinstance(
        attn_module, DeepseekV4SWACache) or isinstance(
            attn_module, DeepseekV4Attention) or isinstance(
                attn_module, CompressorStateCache)


def is_ds_v4(vllm_config):
    return "DeepseekV4ForCausalLM" in (vllm_config.model_config.architectures)


_MODEL_LOADER_MODULE = "tpu_inference.models.common.model_loader"
_ATTENTION_LAYER_KIND = "attention"
_MAMBA_LAYER_KIND = "mamba"
_FALLBACK_HF_RECURRENT_LAYER_TYPES = frozenset({"linear_attention", "mamba"})


@functools.lru_cache(maxsize=1)
def _hf_recurrent_layer_types() -> frozenset[str]:
    """HF `layer_types` spellings that denote recurrent (mamba) layers.

    These are the non-attention kinds of vLLM's `LayerBlockType`. Recurrent
    types are matched inclusively, and every other spelling is treated as
    attention: attention spellings keep growing (`sliding_attention`,
    `indexed_attention`, `deepseek_sparse_attention`,
    `qwen_sparse_attention`, ...), and an unknown one must not turn an
    attention layer into a mamba layer.
    """
    try:
        from vllm.config.model import LayerBlockType
        recurrent = frozenset(typing.get_args(LayerBlockType)) - {"attention"}
    except (ImportError, AttributeError):
        recurrent = frozenset()
    return recurrent or _FALLBACK_HF_RECURRENT_LAYER_TYPES


def _get_jax_model_class(vllm_config: "VllmConfig") -> Optional[Any]:
    """Returns the registered JAX model class for `vllm_config`, or None.

    Only looks up `model_loader._MODEL_REGISTRY` without importing
    `model_loader`: if `model_loader` was never imported, `register_model` was
    never called, so no external class can have opted in.
    """
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return None
    architecture = getattr(model_config, "architecture", None)
    if not architecture:
        return None
    model_loader = sys.modules.get(_MODEL_LOADER_MODULE)
    if model_loader is None:
        return None
    return model_loader._MODEL_REGISTRY.get(architecture)


def _get_jax_hybrid_layer_kinds(vllm_config: "VllmConfig",
                                num_layers: int) -> Optional[list[str]]:
    """Returns "attention" or "mamba" per layer for opted-in JAX hybrid models.

    Returns None unless the registered JAX model class defines
    `is_hybrid_config(hf_text_config)` and it returns True.
    """
    model_cls = _get_jax_model_class(vllm_config)
    is_hybrid_config = getattr(model_cls, "is_hybrid_config", None)
    if model_cls is None or not callable(is_hybrid_config):
        return None
    hf_text_config = getattr(vllm_config.model_config, "hf_text_config", None)
    if hf_text_config is None or not is_hybrid_config(hf_text_config):
        return None

    get_layer_types = getattr(model_cls, "get_hybrid_layer_types", None)
    if callable(get_layer_types):
        kinds = list(get_layer_types(vllm_config))
        invalid = sorted(
            set(kinds) - {_ATTENTION_LAYER_KIND, _MAMBA_LAYER_KIND})
        if invalid:
            raise ValueError(
                f"{model_cls.__name__}.get_hybrid_layer_types returned "
                f"invalid layer kinds {invalid}; expected "
                f"'{_ATTENTION_LAYER_KIND}' or '{_MAMBA_LAYER_KIND}'.")
    else:
        layer_types = getattr(hf_text_config, "layer_types", None)
        if layer_types is None:
            raise ValueError(
                f"{model_cls.__name__} declares a hybrid config but defines "
                "neither `get_hybrid_layer_types` nor "
                "`hf_text_config.layer_types`.")
        recurrent_types = _hf_recurrent_layer_types()
        kinds = [
            _MAMBA_LAYER_KIND
            if layer_type in recurrent_types else _ATTENTION_LAYER_KIND
            for layer_type in layer_types
        ]

    if len(kinds) < num_layers:
        raise ValueError(
            f"Hybrid layer kinds cover {len(kinds)} layers but the model has "
            f"{num_layers} decoder layers.")
    if len(kinds) > num_layers:
        parallel_config = getattr(vllm_config, "parallel_config", None)
        get_start_end = getattr(vllm_config.model_config,
                                "get_layers_start_end_indices", None)
        if parallel_config is not None and callable(get_start_end):
            indices = get_start_end(parallel_config)
            if (isinstance(indices, tuple) and len(indices) == 2
                    and isinstance(indices[0], int)
                    and isinstance(indices[1], int)):
                start, end = indices
                if 0 <= start and end <= len(
                        kinds) and end - start == num_layers:
                    return kinds[start:end]
    return kinds[:num_layers]


def _get_jax_mamba_type(
        model_cls: Any,
        vllm_config: "VllmConfig") -> MambaAttentionBackendEnum:
    """Returns the recurrent backend type for an opted-in JAX hybrid model."""
    get_mamba_type = getattr(model_cls, "get_mamba_type_from_config", None)
    if callable(get_mamba_type):
        mamba_type = get_mamba_type(vllm_config)
        if isinstance(mamba_type, MambaAttentionBackendEnum):
            return mamba_type
        if (isinstance(mamba_type, str) and mamba_type.upper()
                in MambaAttentionBackendEnum.__members__):
            return MambaAttentionBackendEnum[mamba_type.upper()]
        raise ValueError(
            f"{model_cls.__name__}.get_mamba_type_from_config returned "
            f"invalid mamba_type {mamba_type!r}; expected "
            "MambaAttentionBackendEnum.")

    model_config = getattr(vllm_config, "model_config", None)
    hf_text_config = getattr(model_config, "hf_text_config", None)
    if getattr(hf_text_config, "linear_conv_kernel_dim", None) is not None:
        return MambaAttentionBackendEnum.GDN_ATTN
    return MambaAttentionBackendEnum.MAMBA2


class KVCacheManager:

    def __init__(self, runner: "TPUModelRunner"):
        self.runner = runner
        # Layer pairings for cross-layer KV sharing.
        # If an Attention layer `layer_name` is in the keys of this dict, it
        # means this layer will perform attention using the keys and values
        # from the KV cache of `shared_kv_cache_layers[layer_name]`.
        self.shared_kv_cache_layers: dict[str, str] = {}
        self.use_mla = self.runner.model_config.use_mla
        # Set by `update_mamba_page_size_padded` for hybrid attention+mamba
        # models. When set, every attention layer spec reports this as its
        # `page_size_padded` so vLLM sees a uniform page size across groups
        # and computes `num_blocks` that matches what each layer actually gets
        # on the TPU side (where we duplicate the shared tensor per layer
        # because mamba and attention caches have different shapes).
        self._hybrid_uniform_page_size_bytes: int | None = None
        # Set by `_maybe_pad_pages_for_mixed_head_dims`: the TPU page size of
        # each distinct (num_kv_heads, head_dim) attention shape, whose sum is
        # `_hybrid_uniform_page_size_bytes`. When set, `initialize_kv_cache`
        # checks that no layer slot allocates more than vLLM reserved for it.
        self._mixed_head_dim_page_sizes: dict[tuple[int, int],
                                              int] | None = None
        # Per-mamba-layer leading-dim cap for hybrid models. Mamba state is
        # recurrent (one slot per *active* request), so the `num_blocks`
        # slots vLLM hands out are mostly idle. Set by
        # `_maybe_set_compact_mamba_num_blocks_override`; when set,
        # `initialize_kv_cache` allocates this many slots per mamba layer
        # while attention layers keep the full `num_blocks` from the
        # (correspondingly enlarged) attention pool. The GDN op indexes
        # mamba state with `attn_metadata.mamba.state_indices` (in
        # `[0, max_num_reqs]`) so it stays in-bounds for the smaller arrays.
        self._mamba_num_blocks: int | None = None
        self.actual_mamba_num_blocks: int | None = None

    def scheduler_mamba_num_blocks(self, physical_num_blocks: int) -> int:
        """Return scheduler-usable mamba blocks (excluding spec scratch rows)."""
        return physical_num_blocks - gdn_spec_scratch_num_blocks(
            self.runner.vllm_config, self.runner.max_num_reqs,
            self.runner.dp_size)

    def _create_attention_layer_config(
        self,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        sliding_window: int | None = None,
        *,
        is_draft: bool = False,
    ) -> KVCacheLayerConfig:
        if self.use_mla:
            page_size_bytes = get_attention_page_size_bytes(
                self.runner.mesh, block_size, num_kv_heads, head_size,
                self.runner.kv_cache_dtype, True,
                self.runner.attention_backend)
            page_size_padded = (self._hybrid_uniform_page_size_bytes
                                if self._hybrid_uniform_page_size_bytes
                                is not None else int(page_size_bytes))
            spec: KVCacheSpec = MLAAttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=head_size,
                dtype=self.runner.kv_cache_dtype,
                cache_dtype_str=self.runner.vllm_config.cache_config.
                cache_dtype,
                page_size_padded=page_size_padded)
        else:
            page_size_bytes = get_attention_page_size_bytes(
                self.runner.mesh, block_size, num_kv_heads, head_size,
                self.runner.kv_cache_dtype, False,
                self.runner.attention_backend)
            page_size_padded = (self._hybrid_uniform_page_size_bytes
                                if self._hybrid_uniform_page_size_bytes
                                is not None else int(page_size_bytes))
            spec = AttentionSpec(block_size=block_size,
                                 num_kv_heads=num_kv_heads,
                                 head_size=head_size,
                                 dtype=self.runner.kv_cache_dtype,
                                 page_size_padded=page_size_padded)
        if sliding_window is not None:
            layer_cfg = SlidingWindowManager.layer_config(
                spec, sliding_window=sliding_window)
        else:
            layer_cfg = FullAttentionManager.layer_config(spec)
        if is_draft:
            layer_cfg = dataclasses.replace(layer_cfg, is_draft=True)
        return layer_cfg

    def update_mamba_page_size_padded(
            self, layers: dict[str, AttentionLayerBase]) -> None:
        """Pad attention and mamba page sizes so vLLM's num_blocks matches
        what the TPU allocates per layer.

        For hybrid attention+mamba models, vLLM groups a tensor's memory so
        that one `KVCacheTensor` is `layers` one layer from each kv-cache
        group (e.g., Qwen3.5: 1 full-attn + 3 linear-attn per layers).
        vLLM's scheduler assumes these layers share a single physical
        tensor at the byte level — each layer's block_table indexes into
        disjoint slots of the same backing allocation, and device kernels
        reinterpret the bytes as attention KV or mamba state depending on
        which layer is accessing the slot.

        TPU `jax.Array`s are strongly typed, so we cannot overlay an
        attention tensor and a mamba tensor on the same bytes.
        `initialize_kv_cache` therefore allocates one physical array per
        layer in the `layers` group, carving the group's byte budget
        into separate per-layer tensors. Without the compensation done
        here, vLLM's block pool would hold `num_shared_layers`× more
        block IDs than each per-layer array has slots — the scheduler
        would hand out block IDs beyond a layer's leading dimension,
        JAX's indexed writes would silently clip them, and multiple
        requests' mamba recurrent states would collapse onto the same
        slot (corrupted state → gibberish generation).

        The fix: set every layer's reported `page_size_padded` equal to the
        full per-`layers` footprint — `num_attn_groups × attn_page +
        num_mamba_groups × mamba_unpadded`, where `attn_page` is the
        TPU-actual per-block bytes (from `get_attention_page_size_bytes`,
        which accounts for dtype packing like fp8) and `mamba_unpadded` is
        the natural `prod(shape) × dtype_size`. vLLM then computes a
        smaller `num_blocks` that exactly matches what we allocate per layer
        on the TPU side. HBM usage is unchanged; only the block-ID
        accounting lines up.

        Args:
            layers: A dictionary mapping layer names to their corresponding
                attention module instances (e.g., `MambaBase`, `Attention`).
        """
        attn_modules = [
            module for module in layers.values()
            if isinstance(module, Attention)
        ]
        if not attn_modules:
            return

        first_attn_module = attn_modules[0]
        for module in attn_modules:
            assert module.num_kv_heads == first_attn_module.num_kv_heads
            assert module.head_size == first_attn_module.head_size

        num_kv_heads = common_utils.get_padded_num_heads(
            first_attn_module.num_kv_heads,
            common_utils.get_mesh_shape_product(self.runner.mesh,
                                                ShardingAxisName.ATTN_HEAD))
        head_size = common_utils.get_padded_head_dim(
            first_attn_module.head_size)
        attn_page_size_bytes = get_attention_page_size_bytes(
            self.runner.mesh, self.runner.cache_config.block_size,
            num_kv_heads, head_size, self.runner.kv_cache_dtype, False,
            self.runner.attention_backend)

        mamba_modules = [
            module for module in layers.values()
            if isinstance(module, MambaBase)
        ]
        if not mamba_modules:
            # Not hybrid; set `mamba_page_size_padded` to the attention
            # page size as a no-op default (vLLM's platform interface sets
            # this too when it detects hybrid). No layer duplication will
            # happen without mamba layers, so no block-ID mismatch to fix.
            logger.debug(
                "Setting padded mamba page size in cache config to %d",
                attn_page_size_bytes)
            self.runner.cache_config.mamba_page_size_padded = (
                attn_page_size_bytes)
            return

        # Compute the unpadded mamba page size from an actual mamba module's
        # spec (shapes × dtype-size), ignoring any existing padding.
        first_mamba_cfg = mamba_modules[0].get_kv_cache_config(
            self.runner.vllm_config)
        assert first_mamba_cfg is not None and isinstance(
            first_mamba_cfg.spec, MambaSpec)
        unpadded_mamba_page_size = dataclasses.replace(
            first_mamba_cfg.spec, page_size_padded=None).page_size_bytes

        self._set_hybrid_uniform_page_size(attn_page_size_bytes,
                                           unpadded_mamba_page_size,
                                           len(attn_modules),
                                           len(mamba_modules))

    def _set_hybrid_uniform_page_size(self, attn_page_size_bytes: int,
                                      unpadded_mamba_page_size_bytes: int,
                                      num_attn: int, num_mamba: int) -> None:
        """Sets the uniform padded page size for a hybrid attention+mamba model.

        Shared by the torchax path (`update_mamba_page_size_padded`) and the
        JAX path (`_jax_hybrid_mamba_layer_configs`). See
        `update_mamba_page_size_padded` for why the padding is needed.

        Args:
            attn_page_size_bytes: TPU-actual bytes per block per attention
                layer (from `get_attention_page_size_bytes`).
            unpadded_mamba_page_size_bytes: bytes per slot per mamba layer
                (`prod(shape) x dtype_size` summed over the state tensors).
            num_attn: number of attention layers that get a KV cache spec.
            num_mamba: number of mamba layers that get a KV cache spec.
        """
        # Derive vLLM's kv-cache group layout. vLLM splits each type into
        # equal-sized groups of `group_size` layers, then allocates
        # `group_size` `KVCacheTensor`s, each `layers` one layer from
        # every group — so each tensor covers `num_attn_groups +
        # num_mamba_groups` layers.
        #
        # Choosing `group_size` trades off padding vs. number of groups:
        #   * group_size = max_count → fewer groups (often 1 per type),
        #     but the smaller side pads its group up to max_count layers
        #     (wastes space if max ≫ min).
        #   * group_size = min_count → no padding, but the larger side
        #     splits into `ceil(max/min)` groups.
        # vLLM's rule: pick max_count only when counts are close enough
        # that the padding is minor (max < 1.5 × min), else min_count.
        #   e.g. 12 sliding-window + 13 full-attn → max (1 group each)
        #   e.g. 10 full-attn      + 30 mamba     → min (1 attn + 3 mamba)
        #
        # This duplicates the heuristic from
        # `vllm/v1/core/kv_cache_utils.py::_get_kv_cache_groups_uniform_page_size`.
        # We can't call it directly because vLLM's grouping needs a fully
        # populated spec dict, while we need the group layout *before* we
        # can finish creating the specs (padding depends on grouping,
        # spec creation depends on padding). Keep in sync if that
        # heuristic ever changes — it has been stable since the hybrid
        # allocator landed.
        min_count = min(num_attn, num_mamba)
        max_count = max(num_attn, num_mamba)
        # Match vLLM exactly: float comparison, no int() truncation (matters
        # at e.g. min=3, max=4, where 4 < 4.5 but 4 < int(4.5)==4 differs).
        if max_count < min_count * 1.5:
            group_size = max_count
        else:
            group_size = min_count
        num_attn_groups = (num_attn + group_size - 1) // group_size
        num_mamba_groups = (num_mamba + group_size - 1) // group_size

        uniform_page_size_bytes = (
            num_attn_groups * attn_page_size_bytes +
            num_mamba_groups * unpadded_mamba_page_size_bytes)

        logger.info(
            "Hybrid KV cache: padding every layer spec to %d bytes "
            "(num_attn_groups=%d × attn_page=%d + "
            "num_mamba_groups=%d × mamba_unpadded=%d). This makes vLLM's "
            "num_blocks match per-layer TPU allocation when mamba layers "
            "cannot be truly shared.", uniform_page_size_bytes,
            num_attn_groups, attn_page_size_bytes, num_mamba_groups,
            unpadded_mamba_page_size_bytes)

        self._hybrid_uniform_page_size_bytes = int(uniform_page_size_bytes)
        self.runner.cache_config.mamba_page_size_padded = int(
            uniform_page_size_bytes)

        # Size the mamba and attention pools out of the profiled HBM budget.
        # See `_maybe_set_compact_mamba_num_blocks_override`.
        self._maybe_set_compact_mamba_num_blocks_override(
            attn_page_size_bytes, int(unpadded_mamba_page_size_bytes),
            num_attn, num_mamba)

        # Make sure the engine-core process uses the dual-pool
        # TPUHybridKVCacheCoordinator. The platform config hook installs it
        # only in the process that built the config, and only the TPU
        # Multiproc/Ray executors and the DP scheduler re-install it in the
        # engine core. With vLLM's UniProcExecutor (single host, no DP
        # attention) the worker runs inside the engine core, and this runs
        # before the engine core builds its Scheduler. Without the hooks,
        # vLLM's single-pool coordinator hands out mamba block ids beyond
        # `_mamba_num_blocks`, which clip onto the last mamba state slot.
        # No-op unless mamba prefix caching is enabled; installing again is
        # harmless.
        maybe_install_hybrid_coordinator_hooks(self.runner.vllm_config)

    def _maybe_set_compact_mamba_num_blocks_override(
            self, attn_page_size_bytes: int,
            unpadded_mamba_page_size_bytes: int, num_attn_layers: int,
            num_mamba_layers: int) -> None:
        """Give mamba a fixed per-request slot budget and attention the rest.

            mamba_num_blocks = blocks_per_request * max_num_reqs + 1
            attn_num_blocks  = (HBM left over) / attn_page

        with the `+1` covering the block pool's null block.

        Both pools have to fit in `gpu_memory_utilization x HBM` together.
        When they don't, the pool that can serve the most concurrent requests
        is the over-provisioned one, so it is the one scaled down: dividing
        each pool by its per-request block cost puts both on the same
        "requests served" scale, and the budget is re-split so neither side
        reserves capacity the other cannot back.


        Args:
            attn_page_size_bytes: TPU-actual bytes per block per attention
                layer (accounts for dtype packing like fp8).
            unpadded_mamba_page_size_bytes: bytes per slot per mamba layer
                (`prod(shape) x dtype_size`, no padding).
            num_attn_layers: total attention layers.
            num_mamba_layers: total mamba layers.

        Returns:
            None. On success: sets `_mamba_num_blocks` (and publishes it to
            the scheduler-side coordinator) plus, unless the user pinned it,
            `cache_config.num_gpu_blocks_override`.

        Raises:
            ValueError: the user pinned a `num_gpu_blocks_override` that
                leaves too little HBM for even the minimum mamba pool.
        """
        cache_config = self.runner.cache_config
        is_align_mode = mamba_prefix_caching_enabled(cache_config)
        pinned_attn_blocks = cache_config.num_gpu_blocks_override

        devices = self.runner.mesh.devices.flatten()
        try:
            hbm_usage = utils.hbm_usage_bytes(devices)
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "Compact-mamba sizing skipped: hbm_usage_bytes failed (%s). "
                "vLLM will size the block pool from the uniform spec; "
                "page-size padding keeps per-layer block IDs in range.", exc)
            return

        total_limit = sum(limit for _, limit in hbm_usage)
        total_used = sum(used for used, _ in hbm_usage)
        gpu_mem_util = cache_config.resolved_gpu_memory_utilization
        avail = int(total_limit * gpu_mem_util - total_used)
        if avail <= 0:
            return

        # Sharding divisor: per-layer num_blocks must be a multiple of the
        # per-axis device count so JAX shardings don't round up. MLA shards
        # over MLP_TENSOR (unless DP attention is on); other layouts shard
        # over ATTN_DATA. Match `initialize_kv_cache` exactly so what we
        # compute here is what gets allocated.
        if self.use_mla and not self.runner.vllm_config.additional_config.get(
                "sharding", {}).get("sharding_strategy", {}).get(
                    "enable_dp_attention", False):
            divisor = common_utils.get_mesh_shape_product(
                self.runner.mesh, ShardingAxisName.MLP_TENSOR)
        else:
            divisor = common_utils.get_mesh_shape_product(
                self.runner.mesh, ShardingAxisName.ATTN_DATA)
        # `get_mesh_shape_product` returns 1 for an absent axis, but be
        # defensive against an empty mesh shape that produces 0.
        divisor = max(divisor, 1)

        def round_down(blocks: int) -> int:
            return (blocks // divisor) * divisor

        # max_num_reqs already includes the DP multiplier
        max_num_reqs = self.runner.max_num_reqs
        min_blocks_per_req, mamba_blocks_per_req = mamba_blocks_per_request(
            self.runner.vllm_config, is_align_mode)
        scratch_num_blocks = gdn_spec_scratch_num_blocks(
            self.runner.vllm_config, max_num_reqs, self.runner.dp_size)
        attn_blocks_per_req = max(
            1,
            cdiv(self.runner.model_config.max_model_len,
                 cache_config.block_size))

        mamba_bytes_per_block = (num_mamba_layers *
                                 unpadded_mamba_page_size_bytes)
        attn_bytes_per_block = num_attn_layers * attn_page_size_bytes
        sched_mamba_bytes_per_req = (mamba_blocks_per_req *
                                     mamba_bytes_per_block)
        scratch_bytes = scratch_num_blocks * mamba_bytes_per_block
        attn_bytes_per_req = attn_blocks_per_req * attn_bytes_per_block

        # Minimum mamba pool: resident slots + spec scratch rows + null block.
        min_mamba_blocks = (
            mamba_pool_size(max_num_reqs, min_blocks_per_req, divisor) +
            scratch_num_blocks)
        mamba_num_blocks = (
            mamba_pool_size(max_num_reqs, mamba_blocks_per_req, divisor) +
            scratch_num_blocks)

        if pinned_attn_blocks is not None:
            # The attention pool size is the user's explicit choice
            spare = avail - pinned_attn_blocks * attn_bytes_per_block
            if spare < mamba_num_blocks * mamba_bytes_per_block:
                mamba_num_blocks = round_down(
                    max(spare, 0) // mamba_bytes_per_block)
            if mamba_num_blocks < min_mamba_blocks:
                attn_gib = (pinned_attn_blocks * attn_bytes_per_block) / (2**
                                                                          30)
                mamba_gib = (min_mamba_blocks * mamba_bytes_per_block) / (2**
                                                                          30)
                raise ValueError(
                    f"User-specified KV cache configuration exceeds available "
                    f"HBM under gpu_memory_utilization={gpu_mem_util:.2f}: "
                    f"attention ({pinned_attn_blocks} blocks) requires "
                    f"{attn_gib:.2f} GiB and the minimum mamba pool "
                    f"({min_mamba_blocks} blocks: {min_blocks_per_req} per "
                    f"request + {scratch_num_blocks} scratch) "
                    f"requires {mamba_gib:.2f} GiB, together more than the "
                    f"{avail / (2**30):.2f} GiB available. Decrease "
                    f"`num_gpu_blocks_override` or `max_num_seqs`, or raise "
                    f"`gpu_memory_utilization` if there is HBM to spare.")
            attn_num_blocks = pinned_attn_blocks
        else:
            attn_num_blocks = round_down(
                max(avail - mamba_num_blocks * mamba_bytes_per_block, 0) //
                attn_bytes_per_block)
            # Re-split remaining HBM (after fixed scratch rows) by servable reqs.
            if (mamba_num_blocks > min_mamba_blocks
                    and attn_num_blocks // attn_blocks_per_req
                    < (mamba_num_blocks - scratch_num_blocks) //
                    mamba_blocks_per_req):
                servable_reqs = min(
                    max_num_reqs,
                    max(avail - scratch_bytes, 0) //
                    (attn_bytes_per_req + sched_mamba_bytes_per_req))
                mamba_num_blocks = max(
                    min_mamba_blocks,
                    mamba_pool_size(servable_reqs, mamba_blocks_per_req,
                                    divisor) + scratch_num_blocks)
                attn_num_blocks = round_down(
                    max(avail - mamba_num_blocks * mamba_bytes_per_block, 0) //
                    attn_bytes_per_block)
                logger.info(
                    "Mamba and attention pools together exceed the HBM "
                    "budget; re-split at %d concurrent requests "
                    "(mamba=%d blocks, attn=%d blocks).", servable_reqs,
                    mamba_num_blocks, attn_num_blocks)

            if attn_num_blocks <= 0:
                # Mamba alone exceeds the HBM budget
                raise ValueError(
                    f"Cannot fit both KV pools under "
                    f"gpu_memory_utilization={gpu_mem_util:.2f}: the mamba "
                    f"pool needs {mamba_num_blocks} blocks "
                    f"({min_blocks_per_req} per request x "
                    f"{max_num_reqs} requests + {scratch_num_blocks} scratch) "
                    f"across {num_mamba_layers} "
                    f"layers at {unpadded_mamba_page_size_bytes} B/block, "
                    f"which leaves nothing of the {avail / (2**30):.2f} GiB "
                    f"available for attention. That is already the minimum "
                    f"mamba needs resident, so lower `max_num_seqs`, raise "
                    f"`gpu_memory_utilization`, or free HBM by shrinking the "
                    f"model's footprint.")
            cache_config.num_gpu_blocks_override = int(attn_num_blocks)

        self._mamba_num_blocks = int(mamba_num_blocks)
        # Expose only non-scratch rows to the scheduler.
        sched_mamba_num_blocks = int(mamba_num_blocks) - scratch_num_blocks
        cache_config.mamba_num_blocks = sched_mamba_num_blocks
        set_mamba_num_blocks(sched_mamba_num_blocks)

        attn_bytes = num_attn_layers * attn_num_blocks * attn_page_size_bytes
        mamba_bytes = (num_mamba_layers * mamba_num_blocks *
                       unpadded_mamba_page_size_bytes)
        attn_reqs = attn_num_blocks // attn_blocks_per_req
        mamba_reqs = sched_mamba_num_blocks // mamba_blocks_per_req
        logger.info(
            "Compact-mamba KV cache%s: num_gpu_blocks_override=%d (attn%s), "
            "_mamba_num_blocks=%d (%d blocks/request + %d scratch). "
            "HBM split: attn=%d layers x %d blocks x %d B = %.2f GiB; "
            "mamba=%d layers x %d slots x %d B = %.2f GiB; "
            "total=%.2f GiB / avail=%.2f GiB. At max_model_len=%d that backs "
            "%d concurrent requests on the attention side (%d blocks each) "
            "and %d on the mamba side, out of max_num_reqs=%d.",
            " (align mode)" if is_align_mode else "", attn_num_blocks,
            ", user-pinned" if pinned_attn_blocks is not None else "",
            mamba_num_blocks, mamba_blocks_per_req, scratch_num_blocks,
            num_attn_layers, attn_num_blocks, attn_page_size_bytes,
            attn_bytes / (2**30), num_mamba_layers, mamba_num_blocks,
            unpadded_mamba_page_size_bytes, mamba_bytes / (2**30),
            (attn_bytes + mamba_bytes) / (2**30), avail / (2**30),
            self.runner.model_config.max_model_len, attn_reqs,
            attn_blocks_per_req, mamba_reqs, max_num_reqs)

    def _maybe_pad_pages_for_mixed_head_dims(
            self, layers: dict[str, AttentionLayerBase]) -> bool:
        """Pad attention page sizes so sliding window works with mixed dims.

        Models such as Gemma 4 mix sliding-window layers and full-attention
        layers with different (padded) KV head counts and head dims. vLLM
        puts each attention type into its own KV cache groups and lets slot j
        of every group share the same bytes, sized by one uniform page size.
        TPU KV caches are typed arrays, so `initialize_kv_cache` dedupes each
        slot by `(offset, num_kv_heads, head_size, dtype)`: groups with the
        same shape share one array, and every other shape gets its own array
        with the same number of blocks.

        To keep what is allocated within vLLM's budget, every attention spec
        reports the sum of the TPU page sizes of all distinct KV cache shapes
        as its `page_size_padded`. The HBM held per block is unchanged
        compared to placing all layers into one full-attention group, but
        sliding-window groups now only hold their window of tokens, so far
        more blocks are left for full-attention layers.

        Invariant (checked by `_check_mixed_head_dim_slot_budgets` at
        allocation time): for every layer slot, i.e. every byte region that
        vLLM aliases across KV cache groups,

            sum(num_blocks * page_size(shape) for each distinct shape among
                the layers placed in the slot)
              <= num_blocks * page_size_padded,

        because each shape appears at most once per slot and
        `page_size_padded` is the sum over all shapes. It holds with equality
        when every slot holds every shape (e.g. Gemma 4: 5 sliding groups and
        1 full group of 10 layers each). When vLLM pads a shorter group, the
        padded slots hold fewer shapes and leave part of their budget unused.

        Args:
            layers: A dictionary mapping layer names to their corresponding
                attention module instances.

        Returns:
            True if sliding-window specs can be kept, in which case
            `_hybrid_uniform_page_size_bytes` and
            `_mixed_head_dim_page_sizes` have been set. False if the caller
            should disable sliding window instead.
        """
        if tpu_envs.USE_FULL_KVCACHE_FOR_SLIDING_WINDOW:
            return False
        # MLA and mamba hybrids have their own page size handling, and with
        # the hybrid KV cache manager disabled vLLM converts sliding-window
        # specs to full attention anyway, which would only waste the padding.
        if (self.use_mla or self.runner.vllm_config.scheduler_config.
                disable_hybrid_kv_cache_manager):
            return False
        if any(isinstance(module, MambaBase) for module in layers.values()):
            return False

        # Only decoder layers that own their KV cache get a spec.
        attn_modules = [
            module for module in layers.values()
            if isinstance(module, Attention) and not is_cache_for_ds_v4(module)
            and module.attn_type == AttentionType.DECODER
            and module.kv_sharing_target_layer_name is None
        ]
        if not any(module.sliding_window is not None
                   for module in attn_modules):
            return False

        tp_size = self.runner.mesh.shape["model"]
        shapes = sorted({
            (common_utils.get_padded_num_heads(module.num_kv_heads, tp_size),
             common_utils.get_padded_head_dim(module.head_size))
            for module in attn_modules
        })
        self._apply_mixed_head_dim_page_padding(shapes)
        return True

    def _apply_mixed_head_dim_page_padding(
            self, shapes: list[tuple[int, int]]) -> None:
        """Set uniform padded attention page size to the sum over all distinct
        `(num_kv_heads, head_dim)` shapes so each shape gets its own native
        TPU array within vLLM's block budget (zero reshape / zero HBM copy)."""
        block_size = self.runner.cache_config.block_size
        page_sizes = {}
        for num_kv_heads, head_size in shapes:
            page_sizes[(num_kv_heads, head_size)] = int(
                get_attention_page_size_bytes(self.runner.mesh, block_size,
                                              num_kv_heads, head_size,
                                              self.runner.kv_cache_dtype,
                                              False,
                                              self.runner.attention_backend))
        self._hybrid_uniform_page_size_bytes = sum(page_sizes.values())
        self._mixed_head_dim_page_sizes = page_sizes
        logger.info_once(
            "Keeping sliding-window KV cache specs for attention layers with "
            "mixed head dims: padding every attention page to %d bytes, the "
            "sum of the page sizes of each (num_kv_heads, head_dim) shape: %s. "
            "Unset USE_FULL_KVCACHE_FOR_SLIDING_WINDOW to disable.",
            self._hybrid_uniform_page_size_bytes,
            ", ".join(f"{heads}x{dim}: {size}"
                      for (heads, dim), size in page_sizes.items()))

    def _jax_hybrid_mamba_layer_configs(
        self,
        num_layers: int,
        kv_share_map: dict[int, int],
        layer_kv_shape: Callable[[int], tuple[int, int]],
    ) -> dict[int, KVCacheLayerConfig]:
        """Returns Mamba layer configs (by layer index) for opted-in JAX models.

        JAX model classes that serve multiple architectures from one wrapper can
        opt in to hybrid KV cache handling by defining classmethods:

        * `is_hybrid_config(hf_text_config) -> bool` (required)
        * `get_mamba_state_shape_from_config(vllm_config)
          -> tuple[tuple[int, ...], ...]` (required)
        * `get_mamba_state_dtype_from_config(vllm_config)
          -> tuple[torch.dtype, ...]` (required)
        * `get_hybrid_layer_types(vllm_config) -> list[str]` (optional; defaults
          to `hf_text_config.layer_types`)
        * `get_mamba_type_from_config(vllm_config)
          -> MambaAttentionBackendEnum | str` (optional; defaults to `GDN_ATTN`
          when `hf_text_config` defines `linear_conv_kernel_dim`, else `MAMBA2`)

        Returns `{}` for models that do not opt in.
        """
        vllm_config = self.runner.vllm_config
        kinds = _get_jax_hybrid_layer_kinds(vllm_config, num_layers)
        if kinds is None:
            return {}
        assert not self.use_mla, "Hybrid JAX models with MLA are not supported."
        layers = [i for i in range(num_layers) if i not in kv_share_map]
        mamba = [i for i in layers if kinds[i] == _MAMBA_LAYER_KIND]
        attn = [i for i in layers if kinds[i] != _MAMBA_LAYER_KIND]
        attn_shapes = {layer_kv_shape(i) for i in attn}
        if not mamba or len(attn_shapes) != 1:
            raise ValueError(
                "Hybrid JAX model needs >=1 mamba layer and exactly one "
                f"attention shape; got {len(mamba)} mamba layers, shapes "
                f"{sorted(attn_shapes)}.")
        cache_config = self.runner.cache_config
        if cache_config.mamba_block_size is None:
            raise ValueError(
                "mamba_block_size is unset: the hybrid cache config was not "
                "applied for this model.")
        model_cls = _get_jax_model_class(vllm_config)
        spec = MambaSpec(
            block_size=cache_config.mamba_block_size,
            shapes=tuple(
                tuple(int(dim) for dim in shape) for shape in
                model_cls.get_mamba_state_shape_from_config(vllm_config)),
            dtypes=tuple(
                model_cls.get_mamba_state_dtype_from_config(vllm_config)),
            mamba_type=_get_jax_mamba_type(model_cls, vllm_config))
        num_kv_heads, head_size = attn_shapes.pop()
        attn_page_bytes = get_attention_page_size_bytes(
            self.runner.mesh, cache_config.block_size, num_kv_heads, head_size,
            self.runner.kv_cache_dtype, False, self.runner.attention_backend)
        self._set_hybrid_uniform_page_size(attn_page_bytes,
                                           spec.page_size_bytes, len(attn),
                                           len(mamba))
        spec = dataclasses.replace(
            spec, page_size_padded=self._hybrid_uniform_page_size_bytes)
        num_speculative_blocks = (
            0 if uses_gdn_spec_scratch(vllm_config) else
            get_mamba_num_speculative_blocks(vllm_config))
        layer_config = maybe_runner_slot_mamba_layer_config(
            MambaManager.layer_config(
                spec,
                **mamba_manager_params(
                    MambaManager, mamba_prefix_caching_enabled(cache_config)),
                num_speculative_blocks=num_speculative_blocks), vllm_config)
        return dict.fromkeys(mamba, layer_config)

    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        # TODO: this hack tricks engine core to init successfully

        # NOTE(weiyu0824): Pass raw block_size (size before any parallelization).
        # vLLM applies dcp_size and pcp_size scaling internally; pre-multiplying block size causes a dcp_size * pcp_size miscalculation.
        block_size = self.runner.cache_config.block_size
        layer_configs: dict[str, KVCacheLayerConfig] = {}

        tp_axis_name = ShardingAxisName.ATTN_HEAD
        model_cnt = common_utils.get_mesh_shape_product(
            self.runner.mesh, tp_axis_name)
        # If use pure jax (MODEL_IMPL_TYPE=flax_nnx), we don't register
        # attention into compilation config.
        # Use FullAttentionManager + AttentionSpec for each layer
        # TODO: Is it possible to merge the logic for vllm and non-vllm models?
        model_config = self.runner.model_config
        text_config = getattr(model_config, "hf_text_config",
                              getattr(model_config, "hf_config", None))
        if self.use_mla:
            # Individually pad the RopE and latents
            qk_rope_head_dim = getattr(text_config, "qk_rope_head_dim", 0)
            padded_kv_lora_rank = common_utils.align_to(
                getattr(text_config, "kv_lora_rank", 0), 128)
            if tpu_envs.MLA_TRANSPOSE_KV_CACHE:
                mla_qk_rope_head_dim = qk_rope_head_dim
            else:
                mla_qk_rope_head_dim = common_utils.align_to(
                    qk_rope_head_dim, 128)
            mla_head_size = padded_kv_lora_rank + mla_qk_rope_head_dim

        if len(self.runner.vllm_config.compilation_config.
               static_forward_context) == 0:
            parallel_config = self.runner.parallel_config
            base_num_kv_heads = model_config.get_total_num_kv_heads()
            base_head_size = model_config.get_head_size()

            # KV-share (JAX path): vllm-side models declare KV-share via
            # per-Attention `kv_sharing_target_layer_name`; the JAX-side
            # models have no equivalent runtime declaration. Derive the
            # same mapping from the HF text_config attributes. Returns {}
            # for models that don't use KV-share, so this is a no-op for
            # the common case.
            kv_share_map = compute_kv_share_map(text_config)

            def jax_layer_type(i: int) -> str:
                if hasattr(text_config, "layer_types") and i < len(
                        text_config.layer_types):
                    return text_config.layer_types[i]
                return "full_attention"

            def jax_layer_kv_shape(i: int) -> tuple[int, int]:
                """Padded (num_kv_heads, head_size) of attention layer i."""
                layer_type = jax_layer_type(i)

                # transformers >= 5.15 stores head_dim / num_kv_heads per
                # layer; older versions use flat attributes split by
                # layer_types (see utils.get_layer_kv_params). `or`
                # instead of plain defaults so we also handle values that
                # are present but None (e.g. Gemma-4 E2B has
                # num_global_key_value_heads=None). `or` also coerces 0 →
                # fallback, which is fine because 0 num_kv_heads /
                # head_dim is never a valid config and would crash
                # get_padded_num_heads downstream anyway.
                layer_head_size, layer_num_kv_heads = (
                    common_utils.get_layer_kv_params(text_config, layer_type))
                num_kv_heads = layer_num_kv_heads or base_num_kv_heads
                head_size = layer_head_size or base_head_size
                # Pad num_kv_heads to multiple of TP size.
                num_kv_heads = common_utils.get_padded_num_heads(
                    num_kv_heads, model_cnt)
                head_size = common_utils.get_padded_head_dim(head_size)
                return num_kv_heads, head_size

            num_layers = model_config.get_num_layers(parallel_config)
            hybrid_mamba_configs = self._jax_hybrid_mamba_layer_configs(
                num_layers, kv_share_map, jax_layer_kv_shape)

            # Unify JAX sliding-window handling with the vLLM/torchax path:
            # only emit per-layer sliding_window for models whose forward pass
            # supports GroupedAttentionMetadata dicts (Gemma 4 without MTP),
            # and for mixed KV geometries reuse `_apply_mixed_head_dim_page_padding`
            # gated by `USE_FULL_KVCACHE_FOR_SLIDING_WINDOW` so each shape gets
            # its own native TPU array with zero XLA layout-copy overhead.
            jax_model_types = {
                getattr(text_config, "model_type", None),
                getattr(model_config.hf_config, "model_type", None),
            }
            attn_indices = [
                i for i in range(num_layers)
                if i not in kv_share_map and i not in hybrid_mamba_configs
            ]
            has_sliding = (getattr(text_config, "sliding_window", None)
                           is not None and any(
                               jax_layer_type(i) == "sliding_attention"
                               for i in attn_indices))
            enable_jax_sliding_window = (
                not self.use_mla and not hybrid_mamba_configs and has_sliding
                and not self.runner.vllm_config.scheduler_config.
                disable_hybrid_kv_cache_manager
                and not (self.runner.speculative_config and
                         (uses_gemma4_mtp(self.runner.speculative_config)
                          or self.runner.speculative_config.draft_model_config
                          is not None))
                and bool(jax_model_types & {"gemma4", "gemma4_text"}))
            if enable_jax_sliding_window:
                jax_shapes = sorted(
                    {jax_layer_kv_shape(i)
                     for i in attn_indices})
                if len(jax_shapes) > 1:
                    if tpu_envs.USE_FULL_KVCACHE_FOR_SLIDING_WINDOW:
                        enable_jax_sliding_window = False
                    else:
                        self._apply_mixed_head_dim_page_padding(jax_shapes)

            for i in range(num_layers):
                # If this layer is KV-shared, register the redirect and skip
                # spec creation (so no slot is allocated). The forward-time
                # remap at line ~835 picks the source layer's slot.
                if i in kv_share_map:
                    self.shared_kv_cache_layers[
                        f"layer.{i}"] = f"layer.{kv_share_map[i]}"
                    continue

                if i in hybrid_mamba_configs:
                    layer_configs[f"layer.{i}"] = hybrid_mamba_configs[i]
                    continue

                if self.use_mla:
                    layer_configs[
                        f"layer.{i}"] = self._create_attention_layer_config(
                            block_size, 1, mla_head_size)
                else:
                    # TODO: unify the hybrid kv cache of jax path and tochax path.
                    num_kv_heads, head_size = jax_layer_kv_shape(i)
                    sliding_window = (
                        getattr(text_config, "sliding_window", None) if
                        (enable_jax_sliding_window
                         and jax_layer_type(i) == "sliding_attention") else
                        None)
                    layer_configs[
                        f"layer.{i}"] = self._create_attention_layer_config(
                            block_size,
                            num_kv_heads,
                            head_size,
                            sliding_window=sliding_window)

            speculative_config = self.runner.speculative_config
            if (speculative_config
                    and speculative_config.draft_model_config is not None):
                method = speculative_config.method
                draft_model_config = speculative_config.draft_model_config
                draft_hf_config = draft_model_config.hf_config

                if uses_gemma4_mtp(speculative_config):
                    from tpu_inference.models.common.kv_share import \
                        compute_mtp_kv_share_map

                    # Gemma4-MTP draft layers share target verifier model caches entirely.
                    # Compute cross-model redirects and register them directly in shared_kv_cache_layers.
                    redirects = compute_mtp_kv_share_map(
                        draft_hf_config, text_config)
                    for draft_layer, target_layer in redirects.items():
                        self.shared_kv_cache_layers[draft_layer] = target_layer
                elif method in ("eagle3", "dflash", "mtp"):
                    draft_text_config = getattr(draft_model_config,
                                                "hf_text_config",
                                                draft_hf_config)
                    if method == "eagle3":
                        draft_num_layers = 1
                    elif method == "mtp":
                        draft_num_layers = getattr(draft_hf_config,
                                                   "n_predict", None) or 1
                    else:
                        draft_num_layers = getattr(draft_text_config,
                                                   "num_hidden_layers", 1)

                    draft_head_size, draft_num_kv_heads = (
                        common_utils.get_layer_kv_params(
                            draft_text_config, "full_attention"))
                    if draft_head_size is None:
                        hidden_size = getattr(draft_text_config, "hidden_size",
                                              None)
                        num_attn_heads = getattr(draft_text_config,
                                                 "num_attention_heads", None)
                        draft_head_size = (hidden_size // num_attn_heads if
                                           (hidden_size and num_attn_heads)
                                           else base_head_size)

                    num_kv_heads = common_utils.get_padded_num_heads(
                        draft_num_kv_heads or base_num_kv_heads, model_cnt)
                    head_size = common_utils.get_padded_head_dim(
                        draft_head_size)
                    for i in range(draft_num_layers):
                        if self.use_mla:
                            layer_configs[
                                f"draft_layer.{i}"] = self._create_attention_layer_config(
                                    block_size,
                                    1,
                                    mla_head_size,
                                    is_draft=True)
                        else:
                            layer_configs[
                                f"draft_layer.{i}"] = self._create_attention_layer_config(
                                    block_size,
                                    num_kv_heads,
                                    head_size,
                                    is_draft=True)
        else:
            # Else propagate attention modules from compilation config.
            layers = get_layers_from_vllm_config(
                self.runner.vllm_config,
                (Attention, MLAAttention, MambaBase, AttentionLayerBase))

            has_attention = any(
                isinstance(attn_module, (Attention))
                for attn_module in layers.values())
            has_mamba = any(
                isinstance(attn_module, MambaBase)
                for attn_module in layers.values())

            # Cache config update for hybrid attention models with mamba and
            # full attention layers.
            is_hybrid_mamba_attention = has_attention and has_mamba
            if is_hybrid_mamba_attention:
                # Unify the page sizes of mamba and full attention layers to
                # enable use of shared kv cache, vLLM also expects page sizes to
                # be unified.
                self.update_mamba_page_size_padded(layers)

            # With sliding window, vLLM puts sliding-window and full-attention
            # layers in separate KV cache groups and lets slot j of every group
            # share one tensor. TPU KV caches are typed arrays and the
            # attention kernel rejects a cache whose dims differ from the
            # layer's, so layers with different padded head dims cannot share
            # one array. Either pad every attention page so that each slot can
            # hold one array per distinct shape (see
            # `_maybe_pad_pages_for_mixed_head_dims`), or disable sliding
            # window so that all layers fall into a single group.
            head_size_set = {
                common_utils.get_padded_head_dim(
                    getattr(attn_module, "head_size", 0))
                for attn_module in layers.values()
                if not isinstance(attn_module, MambaBase)
            }
            disable_sliding_window = len(head_size_set) > 1
            if disable_sliding_window:
                disable_sliding_window = (
                    not self._maybe_pad_pages_for_mixed_head_dims(layers))

            logger.warning(f"Compilation num_layers = {len(layers)}")

            for layer_name, attn_module in layers.items():
                is_draft = (getattr(attn_module, "is_draft_layer", False)
                            is True)
                if isinstance(attn_module, MambaBase):
                    layer_cfg = attn_module.get_kv_cache_config(
                        self.runner.vllm_config)
                    if layer_cfg is not None:
                        params = layer_cfg.manager_config.params
                        if (isinstance(params, MambaManager.Params) and
                                uses_gdn_spec_scratch(self.runner.vllm_config)
                                and params.num_speculative_blocks > 0):
                            # Verify windows use runner scratch slots, so the
                            # scheduler does not reserve spec mamba blocks.
                            layer_cfg = dataclasses.replace(
                                layer_cfg,
                                manager_config=layer_cfg.manager_config.
                                replace_params(num_speculative_blocks=0),
                            )
                        if is_draft:
                            layer_cfg = dataclasses.replace(layer_cfg,
                                                            is_draft=True)
                        layer_configs[
                            layer_name] = maybe_runner_slot_mamba_layer_config(
                                layer_cfg, self.runner.vllm_config)
                    continue

                if is_cache_for_ds_v4(attn_module):
                    layer_cfg = attn_module.get_kv_cache_config(
                        self.runner.vllm_config)
                    if layer_cfg is not None:
                        if is_draft:
                            layer_cfg = dataclasses.replace(layer_cfg,
                                                            is_draft=True)
                        layer_configs[layer_name] = layer_cfg
                    continue

                if disable_sliding_window:
                    attn_module.sliding_window = None

                if (kv_tgt_layer :=
                        attn_module.kv_sharing_target_layer_name) is not None:
                    # The layer doesn't need its own KV cache and will use that of
                    # the target layer. We skip creating a KVCacheLayerConfig for it, so
                    # that KV cache management logic will act as this layer does
                    # not exist, and doesn't allocate KV cache for the layer. This
                    # enables the memory saving of cross-layer kv sharing, allowing
                    # a given amount of memory to accommodate longer context lengths
                    # or enable more requests to be processed simultaneously.
                    self.shared_kv_cache_layers[layer_name] = kv_tgt_layer
                    continue
                if attn_module.attn_type == AttentionType.DECODER:
                    num_kv_heads = common_utils.get_padded_num_heads(
                        attn_module.num_kv_heads,
                        self.runner.mesh.shape["model"])
                    head_size = common_utils.get_padded_head_dim(
                        attn_module.head_size)

                    if attn_module.sliding_window is not None:
                        layer_configs[
                            layer_name] = self._create_attention_layer_config(
                                block_size,
                                num_kv_heads,
                                head_size,
                                sliding_window=attn_module.sliding_window,
                                is_draft=is_draft)
                    elif self.use_mla:
                        layer_configs[
                            layer_name] = self._create_attention_layer_config(
                                block_size,
                                1,
                                mla_head_size,
                                is_draft=is_draft)
                    else:
                        layer_configs[
                            layer_name] = self._create_attention_layer_config(
                                block_size,
                                num_kv_heads,
                                head_size,
                                is_draft=is_draft)
                elif attn_module.attn_type in (AttentionType.ENCODER,
                                               AttentionType.ENCODER_ONLY):
                    # encoder-only attention does not need KV cache.
                    continue
                elif attn_module.attn_type == AttentionType.ENCODER_DECODER:
                    raise NotImplementedError
                else:
                    raise ValueError(
                        f"Unknown attention type: {attn_module.attn_type}")

        return layer_configs

    def get_kv_cache_layout(self):
        return DEFAULT_KV_CACHE_LAYOUT

    def maybe_reinitialize_input_batch(self,
                                       kv_cache_config: KVCacheConfig) -> None:
        # kv_cache_spec.block_size is the raw block size.
        # The block table must use the physical size: one page covers block_size * dcp_size
        # tokens globally.
        # Read dcp_size and pcp_size from the mesh (KV_CONTEXT axis) to stay consistent with get_kv_cache_shape_with_mesh.
        context_cnt = utils.get_mesh_shape_product(self.runner.mesh,
                                                   ShardingAxisName.KV_CONTEXT)
        block_sizes = [
            kv_cache_group.block_size *
            (1 if is_mamba_group(kv_cache_group) else context_cnt)
            for kv_cache_group in kv_cache_config.kv_cache_groups
        ]
        if block_sizes != [self.runner.cache_config.block_size]:
            assert self.runner.vllm_config.offload_config.uva.cpu_offload_gb == 0, (
                "Cannot re-initialize the input batch when CPU weight "
                "offloading is enabled. See https://github.com/vllm-project/vllm/pull/18298 "  # noqa: E501
                "for more details.")
            num_speculative_tokens = 0
            if self.runner.vllm_config.speculative_config:
                num_speculative_tokens = self.runner.vllm_config.speculative_config.num_speculative_tokens
            new_input_batch = InputBatch(
                max_num_reqs=self.runner.max_num_reqs,
                max_model_len=self.runner.max_model_len,
                max_num_batched_tokens=self.runner.max_num_tokens,
                pin_memory=False,
                vocab_size=self.runner.model_config.get_vocab_size(),
                block_sizes=block_sizes,
                is_spec_decode=bool(
                    self.runner.vllm_config.speculative_config),
                num_speculative_tokens=num_speculative_tokens,
                dp_size=self.runner.dp_size,
            )
            self.runner.input_batch = new_input_batch
            self.runner.persistent_batch_manager.input_batch = new_input_batch

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        self.maybe_reinitialize_input_batch(kv_cache_config)

        # There will be no KV cache for pooling models.
        if not kv_cache_config.kv_cache_groups:
            return

        layer_name_to_spec: dict[str, KVCacheSpec] = {}
        for group in kv_cache_config.kv_cache_groups:
            layer_name_to_spec.update(group.kv_cache_specs)

        # set the kv cache layout which is needed by kv connectors
        # NOTE(jcgu): please update the default value when the order changes
        # verify kv cache layout is matched between the cache manager and
        # the kv connector (if configured)
        _required_kv_layout = get_kv_connector_cache_layout()
        if (_required_kv_layout
                and _required_kv_layout != DEFAULT_KV_CACHE_LAYOUT):
            raise ValueError(
                f"KV cache layout ({DEFAULT_KV_CACHE_LAYOUT}) does not match with the "
                f"kv_connector's required layout ({_required_kv_layout})")

        kv_caches = self.runner.kv_caches
        num_blocks_list = []
        # Mapping between KV cache type and the associated metadata, needed for logging
        # about KV cache
        metadata = {
            "mamba": KVCacheMetadata(),
            "regular_attn": KVCacheMetadata()
        }

        if is_ds_v4(self.runner.vllm_config):
            # DSv4's packed KV cache layout needs its own array/index plan;
            # see `_initialize_ds_v4_kv_cache` for the invariants.
            self._initialize_ds_v4_kv_cache(kv_cache_config,
                                            layer_name_to_spec, kv_caches,
                                            num_blocks_list, metadata)
            self._log_kv_cache_init(kv_cache_config,
                                    kv_caches,
                                    num_blocks_list,
                                    metadata,
                                    duplicate_shared_layers=False)
            return

        # If this is true, then we'll initialize a new KV cache for each layer in "layers"
        # instead of the default behavior of initializing a single KV cache for each of the
        # shared layers
        duplicate_shared_layers = False
        if not duplicate_shared_layers:
            for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
                if any(
                        isinstance(layer_name_to_spec[layer_name], MambaSpec)
                        for layer_name in kv_cache_tensor.layers):
                    # TODO: we should not be replicating the kv cache for each layer and instead
                    # should follow the native GPU/Torch approach where every group of layers (layers)
                    # shares the same underlying raw tensor.
                    logger.warning_once(
                        "MambaSpec does not support shared layers for now, defaulting to single KV cache per layer..."
                    )
                    duplicate_shared_layers = True
                    non_mtp_tensors = [
                        t for t in kv_cache_config.kv_cache_tensors
                        if not any("mtp" in name or "draft_layer" in name
                                   for name in t.layers)
                    ]
                    if non_mtp_tensors:
                        # assert that each kv_cache_tensor in kv_cache_config.kv_cache_tensors has the same number of shared layers
                        # This is needed for models like Qwen3.5 where every 4 layers share the same KV cache (3 linear attn and 1 full attn)
                        num_shared_layers = len(non_mtp_tensors[0].layers)
                        for kv_cache_tensor in non_mtp_tensors:
                            assert len(
                                kv_cache_tensor.layers
                            ) == num_shared_layers, f"Expected all non-MTP kv_cache_tensors to have the same number of shared layers {num_shared_layers}, but found {len(kv_cache_tensor.layers)}"
                    break

        # Default KV cache is sharded over (BATCH=(dp, attn_dp))
        divisor = common_utils.get_mesh_shape_product(self.runner.mesh,
                                                      ShardingAxisName.BATCH)

        # Pass 1: Group layers by their physical byte slot
        slots: dict[tuple, list[str]] = {}
        slot_num_blocks: dict[tuple, int] = {}
        # Attention slot -> (byte region key, bytes vLLM reserved for it).
        slot_regions: dict[tuple, tuple[tuple, int]] = {}

        for i, kv_cache_tensor in enumerate(kv_cache_config.kv_cache_tensors):
            num_layers = len(kv_cache_tensor.layers)
            first_spec = layer_name_to_spec[kv_cache_tensor.layers[0]]
            page_size_bytes = first_spec.page_size_bytes

            if duplicate_shared_layers:
                if kv_cache_config.num_blocks > 0:
                    tensor_num_blocks = kv_cache_config.num_blocks
                else:
                    total_group_page_size = 0
                    for name in kv_cache_tensor.layers:
                        spec = layer_name_to_spec[name]
                        if isinstance(spec, MambaSpec):
                            total_group_page_size += dataclasses.replace(
                                spec, page_size_padded=None).page_size_bytes
                        else:
                            total_group_page_size += get_attention_page_size_bytes(
                                self.runner.mesh, spec.block_size,
                                spec.num_kv_heads, spec.head_size, spec.dtype,
                                self.use_mla, self.runner.attention_backend)
                    tensor_num_blocks = kv_cache_tensor.size // total_group_page_size
                alloc_per_layer = True
            else:
                # With mixed-head-dim padding, a group that vLLM shortened to
                # a single layer must still alias slot 0 of the other groups
                # rather than get a tensor of its own (vLLM treats the missing
                # layers as padding). `layer_stride` is only set by the
                # aliased-group layout.
                aliased_single_layer = (
                    num_layers == 1
                    and self._mixed_head_dim_page_sizes is not None
                    and getattr(kv_cache_tensor, 'layer_stride', 0) > 0)
                if ((num_layers > 1 or aliased_single_layer)
                        and kv_cache_config.num_blocks > 0
                        and kv_cache_tensor.size >= num_layers *
                        page_size_bytes * kv_cache_config.num_blocks):
                    tensor_num_blocks = kv_cache_config.num_blocks
                    alloc_per_layer = True
                else:
                    if kv_cache_config.num_blocks > 0:
                        tensor_num_blocks = kv_cache_config.num_blocks
                    else:
                        assert kv_cache_tensor.size % page_size_bytes == 0
                        tensor_num_blocks = kv_cache_tensor.size // page_size_bytes
                    alloc_per_layer = False

            if self.runner.cache_config.num_gpu_blocks_override is not None:
                tensor_num_blocks = min(
                    tensor_num_blocks,
                    self.runner.cache_config.num_gpu_blocks_override)
            # num_blocks must be a multiple of the sharding divisor
            tensor_num_blocks = (tensor_num_blocks // divisor) * divisor

            if self._mamba_num_blocks is not None:
                mamba_num_blocks = self._mamba_num_blocks
            elif mamba_prefix_caching_enabled(self.runner.cache_config):
                mamba_num_blocks = tensor_num_blocks
            else:
                # Mamba state is recurrent: one slot per *active* request,
                # regardless of context length.  Falling back to
                # tensor_num_blocks (the attention pool size) would allocate
                # thousands of unused mamba slots and OOM on HBM.  Cap at
                # max_num_reqs (+1 for the null block), matching the logic
                # in _maybe_set_compact_mamba_num_blocks_override.
                _, mamba_slot_stride = mamba_blocks_per_request(
                    self.runner.vllm_config, is_align_mode=False)
                mamba_num_blocks = mamba_pool_size(self.runner.max_num_reqs,
                                                   mamba_slot_stride, divisor)
                logger.info(
                    "Compact-mamba sizing was not set; defaulting "
                    "mamba_num_blocks to %d (max_num_reqs=%d, "
                    "spec_stride=%d, divisor=%d).", mamba_num_blocks,
                    self.runner.max_num_reqs, mamba_slot_stride, divisor)
            if kv_cache_config.has_mamba_layers or duplicate_shared_layers:
                if self.actual_mamba_num_blocks is None:
                    self.actual_mamba_num_blocks = mamba_num_blocks
                sched_mamba_num_blocks = self.scheduler_mamba_num_blocks(
                    int(mamba_num_blocks))
                kv_cache_config.mamba_num_blocks = sched_mamba_num_blocks
                self.runner.cache_config.mamba_num_blocks = (
                    sched_mamba_num_blocks)
                set_mamba_num_blocks(sched_mamba_num_blocks)

            offset = getattr(kv_cache_tensor, 'offset', 0)
            layer_stride = getattr(kv_cache_tensor, 'layer_stride', 0)
            block_stride = getattr(kv_cache_tensor, 'block_stride', 0)

            if duplicate_shared_layers:
                # When duplicate_shared_layers is True (hybrid Mamba models),
                # each layer in every tensor gets its own dedicated physical cache.
                for j, layer_name in enumerate(kv_cache_tensor.layers):
                    spec = layer_name_to_spec[layer_name]
                    slot_key = (i, j, layer_name)
                    slot_num_blocks[slot_key] = (mamba_num_blocks if
                                                 isinstance(spec, MambaSpec)
                                                 else tensor_num_blocks)
                    slots[slot_key] = [layer_name]
            else:
                for j, layer_name in enumerate(kv_cache_tensor.layers):
                    spec = layer_name_to_spec[layer_name]
                    if isinstance(spec, MambaSpec):
                        slot_key = ("mamba", layer_name)
                        slot_num_blocks[slot_key] = mamba_num_blocks
                    elif not alloc_per_layer:
                        # Legacy single-cache aliasing for this tensor
                        slot_key = (f"tensor_{i}", 0,
                                    getattr(spec, 'num_kv_heads', None),
                                    getattr(spec, 'head_size', None),
                                    getattr(spec, 'dtype', None))
                        slot_num_blocks[slot_key] = tensor_num_blocks
                    else:
                        stride_val = layer_stride if layer_stride > 0 else tensor_num_blocks * page_size_bytes
                        layer_offset = offset + j * stride_val
                        slot_key = (
                            layer_offset,
                            block_stride,
                            getattr(spec, 'num_kv_heads', None),
                            getattr(spec, 'head_size', None),
                            getattr(spec, 'dtype', None),
                        )
                        slot_num_blocks[slot_key] = tensor_num_blocks

                    if not isinstance(spec, MambaSpec):
                        # The byte region this layer occupies in vLLM's plan
                        # (shared by all KV cache groups) and its budget.
                        slot_regions[slot_key] = (slot_key[:2],
                                                  tensor_num_blocks *
                                                  spec.page_size_bytes)
                    slots.setdefault(slot_key, []).append(layer_name)

        if self._mixed_head_dim_page_sizes is not None:
            self._check_mixed_head_dim_slot_budgets(slots, slot_num_blocks,
                                                    slot_regions,
                                                    layer_name_to_spec,
                                                    kv_cache_config)

        # Pass 2: Allocate one physical cache per unique slot and map layers
        for slot_key, layer_names in slots.items():
            first_layer_name = layer_names[0]
            layer_spec = layer_name_to_spec[first_layer_name]
            num_blocks = slot_num_blocks[slot_key]

            if isinstance(layer_spec, MambaSpec):
                mamba_states = []
                for state_index, (shape, dtype) in enumerate(
                        zip(layer_spec.shapes, layer_spec.dtypes)):
                    jax_dtype = t2j_dtype(dtype)
                    cache_shape = (num_blocks, *shape)
                    if state_index == 0:
                        # conv_state: [num_blocks, conv_kernel_size, intermediate_size]
                        spec = PartitionSpec(ShardingAxisName.ATTN_DATA, None,
                                             ShardingAxisName.ATTN_HEAD)
                    elif state_index == 1:
                        # ssm_state: [num_blocks, num_heads, head_dim, state_size]
                        spec = PartitionSpec(ShardingAxisName.ATTN_DATA,
                                             ShardingAxisName.ATTN_HEAD, None,
                                             None)
                    else:
                        spec = PartitionSpec(
                            None, *([None] * (len(cache_shape) - 1)))

                    sharding = NamedSharding(self.runner.mesh, spec)
                    mamba_states.append(
                        create_mamba_cache(cache_shape, jax_dtype, sharding))

                metadata["mamba"].count += 1
                if metadata["mamba"].shape is None:
                    metadata["mamba"].shape = tuple(s.shape
                                                    for s in mamba_states)
                    metadata["mamba"].dtype = tuple(s.dtype
                                                    for s in mamba_states)
                    metadata["mamba"].sharding = tuple(s.sharding
                                                       for s in mamba_states)

                kv_caches.append(tuple(mamba_states))
                num_blocks_list.append(num_blocks)
                cache_idx = len(kv_caches) - 1
            else:
                block_size = layer_spec.num_states
                kv_cache = create_kv_caches(
                    num_blocks=num_blocks,
                    block_size=block_size,
                    num_kv_heads=layer_spec.num_kv_heads,
                    head_size=layer_spec.head_size,
                    mesh=self.runner.mesh,
                    layer_names=[first_layer_name],
                    cache_dtype=t2j_dtype(layer_spec.dtype),
                    use_mla=self.use_mla,
                    attention_backend=self.runner.attention_backend,
                )[0]
                kv_caches.append(kv_cache)

                metadata["regular_attn"].count += 1
                if metadata["regular_attn"].shape is None:
                    metadata["regular_attn"].shape = kv_cache.shape
                    metadata["regular_attn"].dtype = kv_cache.dtype
                    metadata["regular_attn"].sharding = kv_cache.sharding

                num_blocks_list.append(num_blocks)
                cache_idx = len(kv_caches) - 1

            for layer_name in layer_names:
                self.runner.layer_name_to_kvcache_index[layer_name] = cache_idx

        if self.shared_kv_cache_layers:
            for layer_name, target_layer_name in self.shared_kv_cache_layers.items(
            ):
                self.runner.layer_name_to_kvcache_index[
                    layer_name] = self.runner.layer_name_to_kvcache_index[
                        target_layer_name]

        self._log_kv_cache_init(kv_cache_config, kv_caches, num_blocks_list,
                                metadata, duplicate_shared_layers)

    def _check_mixed_head_dim_slot_budgets(
        self,
        slots: dict[tuple, list[str]],
        slot_num_blocks: dict[tuple, int],
        slot_regions: dict[tuple, tuple[tuple, int]],
        layer_name_to_spec: dict[str, KVCacheSpec],
        kv_cache_config: KVCacheConfig,
    ) -> None:
        """Checks the invariant of `_maybe_pad_pages_for_mixed_head_dims`.

        Each attention slot becomes one KV cache array of
        `num_blocks * page_size(shape)` bytes, using the same page size
        function that sizes the arrays in `create_kv_caches`. This must stay
        within what vLLM reserved, both per layer slot (the slots that alias
        one byte region must fit in its `num_blocks * page_size_padded`
        bytes) and in total (KV cache groups alias the same tensors, so the
        total is the largest tensor size). Otherwise the TPU would use more
        HBM than vLLM budgeted.

        Raises:
            RuntimeError: If the allocation would exceed either budget.
        """
        used: dict[tuple, int] = defaultdict(int)
        budgets: dict[tuple, int] = {}
        for slot_key, (region, budget) in slot_regions.items():
            spec = layer_name_to_spec[slots[slot_key][0]]
            used[region] += slot_num_blocks[slot_key] * int(
                get_attention_page_size_bytes(
                    self.runner.mesh, spec.num_states, spec.num_kv_heads,
                    spec.head_size, spec.dtype, self.use_mla,
                    self.runner.attention_backend))
            budgets[region] = max(budgets.get(region, 0), budget)
        over = {
            region: (used[region], budgets[region])
            for region in used if used[region] > budgets[region]
        }
        total_used = sum(used.values())
        total_reserved = max(
            (t.size for t in kv_cache_config.kv_cache_tensors), default=0)
        if over or total_used > total_reserved:
            raise RuntimeError(
                "KV cache allocation for attention layers with mixed head "
                "dims exceeds the bytes vLLM reserved: "
                f"{total_used} allocated vs {total_reserved} reserved in "
                f"total; over-budget layer slots (region: (allocated, "
                f"reserved)): {over}. Per-shape page sizes: "
                f"{self._mixed_head_dim_page_sizes}. Unset "
                "USE_FULL_KVCACHE_FOR_SLIDING_WINDOW to disable this path.")

    def _log_kv_cache_init(self, kv_cache_config: KVCacheConfig,
                           kv_caches: List[jax.Array],
                           num_blocks_list: List[int],
                           metadata: dict[str, KVCacheMetadata],
                           duplicate_shared_layers: bool) -> None:
        logger.info(
            "Hybrid KV cache layout: num_kv_cache_groups=%d, "
            "num_kv_cache_tensors=%d, kv_cache_config.num_blocks=%d, "
            "duplicate_shared_layers=%s", len(kv_cache_config.kv_cache_groups),
            len(kv_cache_config.kv_cache_tensors), kv_cache_config.num_blocks,
            duplicate_shared_layers)

        log_parts = [
            "Init kv-cache", f"num_total_layers={len(kv_caches)}",
            f"num_blocks={num_blocks_list}"
        ]

        if metadata["regular_attn"].count > 0:
            log_parts.append(
                f"regular_attn_layers={metadata['regular_attn'].count} | "
                f"regular_attn_shape=(num_blocks, {metadata['regular_attn'].shape[1:]}) | "
                f"regular_attn_sharding={metadata['regular_attn'].sharding} | "
                f"regular_attn_dtype={metadata['regular_attn'].dtype}")

        if metadata["mamba"].count > 0:
            log_parts.append(f"mamba_layers={metadata['mamba'].count} | "
                             f"mamba_shape={metadata['mamba'].shape} | "
                             f"mamba_sharding={metadata['mamba'].sharding} | "
                             f"mamba_dtype={metadata['mamba'].dtype}")

        log_parts.append(
            f"hbm={utils.hbm_usage_gb(self.runner.mesh.devices.flatten())}Gb")

        logger.info(" | ".join(log_parts))

    _DS_V4_STATE_CACHE_SUFFIX = ".compressor.state_cache"
    _DS_V4_INDEXER_CACHE_SUFFIX = ".indexer.k_cache"
    _DS_V4_ROPE_CACHE_SUFFIX = "_rope"
    # Rows of every DSv4 array are `(4, lanes)` uint8 slots
    _DS_V4_KV_PACKING = 4
    _DS_V4_CSA_COMPRESS_RATIO = 4

    @staticmethod
    def _ds_v4_compressed_kv_layer_name(state_cache_name: str) -> str:
        """The layer whose compressed-KV buffer a DSv4 state cache overlays.

        Mirrors how vLLM wires ``DeepseekCompressor.k_cache_prefix`` (the
        attention layer itself for the main compressor, the indexer's
        ``k_cache`` for the indexer compressor):

          ``<...>.attn.compressor.state_cache``          -> ``<...>.attn``
          ``<...>.attn.indexer.compressor.state_cache``  ->
              ``<...>.attn.indexer.k_cache``
        """
        base = state_cache_name[:-len(KVCacheManager._DS_V4_STATE_CACHE_SUFFIX
                                      )]
        if base.endswith(".indexer"):
            return base + ".k_cache"
        return base

    def _initialize_ds_v4_kv_cache(
            self, kv_cache_config: KVCacheConfig,
            layer_name_to_spec: dict[str, KVCacheSpec],
            kv_caches: List[jax.Array], num_blocks_list: List[int],
            metadata: dict[str, KVCacheMetadata]) -> None:
        """Create the JAX KV cache arrays for DeepseekV4.

        Since vLLM #48993 (``_get_packed_kv_cache_layout``), DSv4's cache
        groups are laid out densely in one shared block slab: every
        ``KVCacheTensor`` spans the whole slab (``size == block_stride *
        num_blocks``) and its ``layers`` lists the layers -- from
        *different* cache groups -- that start at the same byte ``offset``.
        A block ID is owned by one cache group at a time, so same-offset
        layers may alias memory, and mixed groups (e.g. an indexer k_cache
        with swa_caches and compressor state_caches) are normal. The
        pre-#48993 layout instead grouped one page-size slot per tensor
        (a main latent with its own overlay caches; indexer caches only with
        indexer caches).

        JAX arrays cannot be byte views into one slab, so the TPU port
        ignores vLLM's byte offsets and rebuilds the overlay plan from the
        specs, which also makes it independent of either vLLM grouping:

        - Every ``MLAAttentionSpec`` layer gets its own uint8
          ``(num_blocks, rows, 4, lanes)`` array, shaped for the kernel that
          reads it rather than by the generic ``head_size`` formula (with
          ``T = spec.num_states`` tokens per page):

            CSA ``*.attn``        NoPE ``(N, T, 4, 128)``  512B/token
                                  RoPE ``(N, T/4, 4, 128)`` 128B/token, in a
                                  companion ``{layer}_rope`` array
            indexer ``k_cache``   ``(N, T/4, 4, 256)``      256B/token
            HCA ``*.attn``        ``(N, T*2, 4, 128)``     1024B/token (raw
                                                            bf16)

        - Every CSA / indexer compressor state cache maps to the array of its
          own compressed-KV layer; the compressor kernel writes the f32 state
          rows and the compressed KV through one buffer there. State and
          full-attention groups never own the same block ID, so the rows never
          collide.
        - The i-th *HCA* compressor state cache maps to the i-th CSA NoPE array.
        - Every ``swa_cache`` maps to a CSA NoPE array by its position in its
          cache group.
        """
        os.environ["MLA_TRANSPOSE_KV_CACHE"] = "False"
        # DSV4 FP8 format is packed as uint8
        os.environ["MLA_KV_PACKING_SIZE"] = "4"

        # All packed tensors describe the same slab, so they must agree on
        # the block count.
        num_blocks_candidates = set()
        for tensor in kv_cache_config.kv_cache_tensors:
            if tensor.block_stride:
                if tensor.size % tensor.block_stride:
                    raise ValueError(
                        "[kv-cache] DSv4 KVCacheTensor size is not a multiple "
                        f"of block_stride: size={tensor.size}, "
                        f"block_stride={tensor.block_stride}, "
                        f"offset={tensor.offset}, "
                        f"layers={tensor.layers}")
                num_blocks_candidates.add(tensor.size // tensor.block_stride)
            else:
                # Legacy layout without a packed slab: the tensor is sized
                # for its own layers' page size.
                page_size = layer_name_to_spec[
                    tensor.layers[0]].page_size_bytes
                num_blocks_candidates.add(tensor.size // page_size)
        if len(num_blocks_candidates) != 1:
            raise ValueError(
                "[kv-cache] DSv4 KVCacheTensors disagree on num_blocks: "
                f"{sorted(num_blocks_candidates)}; expected one shared block "
                "count across the packed slab. tensors="
                f"{kv_cache_config.kv_cache_tensors}")
        num_blocks = num_blocks_candidates.pop()

        # Default KV cache is sharded over (BATCH=(dp, attn_dp)); num_blocks
        # must be a multiple of the sharding divisor.
        divisor = common_utils.get_mesh_shape_product(self.runner.mesh,
                                                      ShardingAxisName.BATCH)
        num_blocks = (num_blocks // divisor) * divisor
        if self.runner.cache_config.num_gpu_blocks_override is not None:
            num_blocks = min(num_blocks,
                             self.runner.cache_config.num_gpu_blocks_override)

        def _create_cache(shape: tuple, tag: str) -> jax.Array:
            """Allocate one uint8 DSv4 array and register it as a new index."""
            cache = create_kv_cache_of_shape(shape,
                                             mesh=self.runner.mesh,
                                             cache_dtype=jnp.uint8)
            logger.debug("[kv-cache] DSv4 array %d for %s: shape=%s",
                         len(kv_caches), tag, cache.shape)
            kv_caches.append(cache)
            num_blocks_list.append(num_blocks)
            metadata["regular_attn"].count += 1
            if metadata["regular_attn"].shape is None:
                metadata["regular_attn"].shape = cache.shape
                metadata["regular_attn"].dtype = cache.dtype
                metadata["regular_attn"].sharding = cache.sharding
            return cache

        # Classify every layer by the consumer that reads it. Iteration is in
        # group order so array creation and overlay assignment are
        # deterministic.
        mla_layer_names: list[str] = []
        swa_layer_groups: list[list[str]] = []
        state_layer_names: list[str] = []
        for group in kv_cache_config.kv_cache_groups:
            swa_layers_in_group: list[str] = []
            for layer_name in group.layer_names:
                spec = layer_name_to_spec[layer_name]
                if layer_name.endswith(self._DS_V4_STATE_CACHE_SUFFIX):
                    state_layer_names.append(layer_name)
                elif "swa_cache" in layer_name:
                    swa_layers_in_group.append(layer_name)
                elif isinstance(spec, MLAAttentionSpec):
                    mla_layer_names.append(layer_name)
                else:
                    raise ValueError(
                        "[kv-cache] DSv4 layer has no known role (expected an "
                        "MLAAttentionSpec cache, a `*.compressor.state_cache` "
                        f"or a `*swa_cache*` layer): layer={layer_name}, "
                        f"spec={spec}")
            if swa_layers_in_group:
                swa_layer_groups.append(swa_layers_in_group)
        if not mla_layer_names:
            raise ValueError(
                "[kv-cache] DSv4 model has no MLAAttentionSpec layers to "
                "anchor the KV cache overlays. groups="
                f"{[group.layer_names for group in kv_cache_config.kv_cache_groups]}"
            )

        layer_to_index: dict[str, int] = {}
        # CSA NoPE arrays, in layer order; the SWA caches and the HCA
        # compressor states overlay these.
        csa_nope_indices: list[int] = []
        # HCA compressed-KV layers, whose own page (two token states) is far
        # too small to host their state cache.
        hca_layer_names: set[str] = set()
        for layer_name in mla_layer_names:
            spec = layer_name_to_spec[layer_name]
            page_size = spec.num_states * common_utils.get_mesh_shape_product(
                self.runner.mesh, ShardingAxisName.KV_CONTEXT)
            if layer_name.endswith(self._DS_V4_INDEXER_CACHE_SUFFIX):
                # Lightning indexer: 128 fp8 values + 1 e8m0 scale per token,
                # padded to a 256B record; 4 tokens per row.
                shape = (num_blocks, page_size // self._DS_V4_KV_PACKING,
                         self._DS_V4_KV_PACKING, 256)
                _create_cache(shape, layer_name)
                layer_to_index[layer_name] = len(kv_caches) - 1
            elif getattr(spec, "tokens_per_state",
                         getattr(spec, "compress_ratio",
                                 1)) == self._DS_V4_CSA_COMPRESS_RATIO:
                # CSA is split across two arrays, for nope and rope respectively.
                shape = (num_blocks, page_size, self._DS_V4_KV_PACKING, 128)
                _create_cache(shape, layer_name)
                layer_to_index[layer_name] = len(kv_caches) - 1
                csa_nope_indices.append(len(kv_caches) - 1)

                rope_name = f"{layer_name}{self._DS_V4_ROPE_CACHE_SUFFIX}"
                _create_cache((num_blocks, page_size // self._DS_V4_KV_PACKING,
                               self._DS_V4_KV_PACKING, 128), rope_name)
                layer_to_index[rope_name] = len(kv_caches) - 1
            else:
                # HCA (`mla`) keeps raw bf16 latents: 512 values = 1024B per
                # token, i.e. two rows per token.
                shape = (num_blocks, page_size * 2, self._DS_V4_KV_PACKING,
                         128)
                _create_cache(shape, layer_name)
                layer_to_index[layer_name] = len(kv_caches) - 1
                hca_layer_names.add(layer_name)

        # Overlay swa_caches onto the CSA NoPE arrays.
        if not csa_nope_indices:
            raise ValueError(
                "[kv-cache] DSv4 model has no CSA layer to host the swa_caches"
                f" (compress_ratio={self._DS_V4_CSA_COMPRESS_RATIO}). MLA "
                f"layers={mla_layer_names}")
        swa_host_indices = list(csa_nope_indices)
        for group_swa_layers in swa_layer_groups:
            for position, layer_name in enumerate(group_swa_layers):
                if position >= len(swa_host_indices):
                    # Overflow: this cache group has more layers than there
                    # are CSA arrays, so add a standalone array of the same
                    # shape.
                    _create_cache(kv_caches[csa_nope_indices[0]].shape,
                                  f"swa_overflow.{position}")
                    swa_host_indices.append(len(kv_caches) - 1)
                layer_to_index[layer_name] = swa_host_indices[position]

        # CSA and indexer compressor state caches overlay onto the compressed kv
        # array of their own (sub)layer;
        # HCA compressor state caches overlay onto CSA NoPE arrays.
        hca_state_layers: list[str] = []
        for layer_name in state_layer_names:
            kv_layer_name = self._ds_v4_compressed_kv_layer_name(layer_name)
            if kv_layer_name not in layer_to_index:
                raise ValueError(
                    "[kv-cache] DSv4 compressor state cache has no "
                    "compressed-KV layer (its compressed records are written "
                    f"there): state_cache={layer_name}, expected KV layer "
                    f"{kv_layer_name}, known MLA layers={mla_layer_names}")
            if kv_layer_name in hca_layer_names:
                hca_state_layers.append(layer_name)
            else:
                layer_to_index[layer_name] = layer_to_index[kv_layer_name]

        # `swa_host_indices` is CSA's NOPE + potential overflow
        hca_state_host = swa_host_indices
        for position, layer_name in enumerate(hca_state_layers):
            if position < len(hca_state_host):
                host_index = hca_state_host[position]
            else:
                # Overflow: more HCA layers than CSA layers, so add a
                # standalone array of the same shape (mirrors the swa path).
                _create_cache(kv_caches[csa_nope_indices[0]].shape,
                              f"hca_state_overflow.{len(kv_caches)}")
                host_index = len(kv_caches) - 1
            layer_to_index[layer_name] = host_index

        # Sanity check.
        for group in kv_cache_config.kv_cache_groups:
            hosts: dict[int, str] = {}
            for layer_name in group.layer_names:
                index = layer_to_index[layer_name]
                if index in hosts:
                    raise ValueError(
                        "[kv-cache] DSv4 KV cache overlay put two layers of "
                        "one cache group on the same array; they share a "
                        "block table, so they would corrupt each other: "
                        f"{layer_name} and {hosts[index]} both map to array "
                        f"{index} (shape {kv_caches[index].shape}). Group "
                        f"layers={group.layer_names}")
                hosts[index] = layer_name

        for layer_name, index in layer_to_index.items():
            self.runner.layer_name_to_kvcache_index[layer_name] = index

        logger.info(
            "[kv-cache] DSv4 KV cache: %d arrays for %d layers (mla=%d of "
            "which csa=%d with a companion rope array, swa=%d, state=%d), "
            "num_blocks=%d", len(kv_caches),
            len(mla_layer_names) +
            sum(len(g) for g in swa_layer_groups) + len(state_layer_names),
            len(mla_layer_names), len(csa_nope_indices),
            sum(len(g) for g in swa_layer_groups), len(state_layer_names),
            num_blocks)

    def delete_kv_cache(self) -> None:
        """Delete KV cache JAX arrays to free HBM.
        This explicitly deletes all KV cache JAX arrays, clearing the HBM
        they occupy.

        1. Avoid serving stale KV cache values from a previous model version
           (since prefix cache keys remain constant but values become invalid
           after weight updates).
        2. Free HBM to reduce memory fragmentation during the HBM-heavy
           resharding operation, allowing higher --gpu-memory-utilization
           settings.
        After calling this method, ``reinitialize_kv_cache`` must be called
        to reallocate the KV cache before the next inference step.
        """
        kv_caches = self.runner.kv_caches
        if not kv_caches:
            logger.info("delete_kv_cache: No KV cache to delete.")
            return

        num_layers = len(kv_caches)
        logger.info(
            f"Deleting kv-cache | "
            f"num_layers={num_layers} | "
            f"hbm_before="
            f"{utils.hbm_usage_gb(self.runner.mesh.devices.flatten())}Gb")

        # Explicitly delete each JAX array to release HBM.
        for kv_cache in kv_caches:
            jax.tree.map(lambda x: x.delete(), kv_cache)
        self.runner.kv_caches.clear()
        self.runner.layer_name_to_kvcache_index.clear()

        logger.info(
            f"KV cache delete complete | "
            f"hbm_after="
            f"{utils.hbm_usage_gb(self.runner.mesh.devices.flatten())}Gb")

    def reinitialize_kv_cache(self) -> None:
        """Reinitialize KV cache from the stored configuration.
        This reallocates fresh (empty) KV cache arrays using the
        ``KVCacheConfig`` that was saved during the initial
        ``initialize_kv_cache`` call.  It is intended to be called after
        ``delete_kv_cache`` (and typically after a weight-sync / resharding
        step) so that inference can resume with a clean cache.
        Raises:
            RuntimeError: If ``initialize_kv_cache`` was never called (i.e.
                there is no stored ``kv_cache_config``).
        """
        kv_cache_config = getattr(self.runner, 'kv_cache_config', None)
        if kv_cache_config is None:
            raise RuntimeError(
                "Cannot reinitialize KV cache: no kv_cache_config found. "
                "initialize_kv_cache must be called first.")

        logger.info(
            f"Reinitializing kv-cache | "
            f"hbm_before="
            f"{utils.hbm_usage_gb(self.runner.mesh.devices.flatten())}Gb")

        with set_current_vllm_config(self.runner.vllm_config):
            self.initialize_kv_cache(kv_cache_config)

    @staticmethod
    @jax.jit
    def _jitted_gather_kv_cache(kv_caches: List[jax.Array],
                                block_ids: jax.Array) -> List[jax.Array]:
        """
        JIT-compiled function to gather KV cache slices for all layers at once.
        This uses jax.tree.map to apply the operation across all layers.
        """

        def gather_and_reshape(layer_kv_cache):
            return layer_kv_cache.at[block_ids].get().reshape(
                -1, *layer_kv_cache.shape[2:])

        return jax.tree.map(gather_and_reshape, kv_caches)

    @staticmethod
    @jax.jit(static_argnames=("len_block"))
    def _jitted_gather_continuous_kv_cache(kv_caches: List[jax.Array],
                                           start_block,
                                           len_block) -> List[jax.Array]:
        """
        JIT-compiled function to gather KV cache slices for all layers at once.
        This uses jax.tree.map to apply the operation across all layers.
        """

        def gather_and_reshape(layer_kv_cache):
            shape = layer_kv_cache.shape
            return jax.lax.dynamic_slice_in_dim(layer_kv_cache,
                                                start_block,
                                                len_block,
                                                axis=0).reshape(
                                                    -1, *shape[2:])

        return jax.tree.map(gather_and_reshape, kv_caches)

    def _jitted_insert_kv_cache(
        block_size,
        kv_caches: List[jax.Array],
        kv_cache_slices: List[jax.Array],
        block_numbers: List[int],
    ) -> List[jax.Array]:
        """
        Iteratively call continuous KV cache insertion for each contiguous block sub-array.
        """
        if not block_numbers:
            return kv_caches

        start_idx = 0
        for i in range(1, len(block_numbers) + 1):
            if i == len(block_numbers
                        ) or block_numbers[i] != block_numbers[i - 1] + 1:
                start_block = block_numbers[start_idx]

                chunk_size = i - start_idx
                token_start = start_idx * block_size
                with runner_utils.LatencyTracker(
                        f"insert_continuous_kv_cache_from_slice {start_block} {chunk_size}"
                ):
                    kv_caches = KVCacheManager._jitted_insert_continuous_kv_cache_from_slice(
                        block_size,
                        chunk_size,
                        kv_caches,
                        kv_cache_slices,
                        token_start,
                        start_block,
                    )
                start_idx = i

        return kv_caches

    @staticmethod
    @jax.jit(
        static_argnames=("block_size", "chunk_size"),
        donate_argnames=("kv_caches", ),
    )
    def _jitted_insert_continuous_kv_cache_from_slice(
        block_size: int,
        chunk_size: int,
        kv_caches: List[jax.Array],
        kv_cache_slices: List[jax.Array],
        token_start: int,
        start_block: int,
    ) -> List[jax.Array]:
        """
        JIT-compiled function that dynamically slices the required tokens from KV cache
        slices and inserts them into continuous physical blocks.
        """

        def _update_layer(cache, slices):
            """The function to apply to each layer's cache and slices."""

            # Dynamically slice exactly chunk_size * block_size tokens starting at token_start
            extracted_slices = jax.lax.dynamic_slice_in_dim(slices,
                                                            token_start,
                                                            chunk_size *
                                                            block_size,
                                                            axis=0)
            reshaped_slices = extracted_slices.reshape(-1, block_size,
                                                       *slices.shape[1:])

            return jax.lax.dynamic_update_slice_in_dim(cache,
                                                       reshaped_slices,
                                                       start_block,
                                                       axis=0)

        return jax.tree.map(_update_layer, kv_caches, kv_cache_slices)

    def get_kv_cache_for_block_ids(
        self,
        block_ids: List[int],
    ) -> List[jax.Array]:
        """
        Extracts the KV cache slices for a given list of block IDs.
        This assumes all provided blocks are full.

        Args:
            block_ids: A list of block IDs to extract KV cache for.

        Returns:
            A list of JAX arrays, with each array representing the KV cache
            slices for a layer, concatenated for all blocks.
        """
        if block_ids == list(range(block_ids[0],
                                   block_ids[0] + len(block_ids))):
            batched_kv_cache_per_layer = self._jitted_gather_continuous_kv_cache(
                self.runner.kv_caches, block_ids[0], len(block_ids))

        else:
            batched_kv_cache_per_layer = self._jitted_gather_kv_cache(
                self.runner.kv_caches, jnp.array(block_ids))
        return batched_kv_cache_per_layer

    def transfer_kv_cache(self,
                          kv_cache_slices: List[jax.Array]) -> List[jax.Array]:
        """
        Transfers KV cache slices to the runner's mesh.

        This is used when a KV cache generated on one runner (e.g., a prefill
        runner) needs to be used on another runner (e.g., a decode runner)
        with a different device mesh. The transfer is asynchronous.

        Args:
            kv_cache_slices: A list of JAX arrays, where each array contains
                the KV cache slices for a specific layer. The shape of each
                slice is expected to be (num_tokens, num_kv_heads * 2, head_size).

        Returns:
            A new list of JAX arrays representing the KV cache slices, sharded
            across the runner's device mesh.
        """
        # The KV cache slices have a shape of (num_tokens, num_kv_heads * 2, head_size).
        # We shard along the num_kv_heads dimension (axis=1), which corresponds
        # to the "model" axis of the mesh for tensor parallelism.
        logger.debug(
            f"Transferring kv cache shape {len(kv_cache_slices)} * {kv_cache_slices[0].shape} sharding {kv_cache_slices[0].sharding} size {kv_cache_slices[0].nbytes * len(kv_cache_slices)/1024/1024} Mbytes"
        )
        sharding = NamedSharding(
            self.runner.mesh, PartitionSpec(None, ShardingAxisName.ATTN_HEAD))
        if envs.VLLM_TPU_USING_PATHWAYS:
            from pathwaysutils.experimental import \
                reshard as experimental_reshard

            def get_sharding(x):
                return sharding

            sharding_spec_pytree = jax.tree.map(get_sharding, kv_cache_slices)
            transferred_kv_cache = experimental_reshard.reshard(
                kv_cache_slices,
                sharding_spec_pytree,
                donate=False,
            )
        else:
            transferred_kv_cache = jax.device_put(kv_cache_slices, sharding)

        jax.block_until_ready(transferred_kv_cache)
        return transferred_kv_cache

    def insert_request_with_kv_cache(
        self,
        request: "Request",
        kv_cache_slices: List[jax.Array],
        block_ids: List[List[int]],
    ):
        """
        Inserts a request and its KV cache into the runner. This is used to
        transfer a request from a prefill runner to a decode runner.

        The provided KV cache slices are copied into the physical blocks
        allocated for the request. The runner's internal state is then updated
        to include the request.

        Args:
            request: The vLLM request object, containing the state after prefill.
            kv_cache_slices: The KV cache for the request, already transferred
                to this runner's mesh. This is a list of JAX arrays, one per layer.
            block_ids: The physical block numbers allocated for this request on
                this runner. This is a list of lists, for each KV cache group.
        """
        # Assume one KV cache group for now, which is consistent with current setup.
        if len(block_ids) > 1:
            raise NotImplementedError(
                "Inserting KV cache for models with multiple KV cache groups "
                "is not supported yet.")
        block_numbers = block_ids[0]
        if block_numbers == list(
                range(block_numbers[0],
                      block_numbers[0] + len(block_numbers))):
            # For continuous blocks we use slice instead of scatter.
            start_block = block_numbers[0]
            with runner_utils.LatencyTracker(
                    f"JittedInsertContinuousKVCache-b{len(block_numbers)}"):
                logger.debug(f"inserting to continuous blocks {block_numbers}")
                self.runner.kv_caches = KVCacheManager._jitted_insert_continuous_kv_cache_from_slice(
                    self.runner.block_size,
                    len(block_numbers),
                    self.runner.kv_caches,
                    kv_cache_slices,
                    0,
                    start_block,
                )
                jax.block_until_ready(self.runner.kv_caches)
        else:
            with runner_utils.LatencyTracker(
                    f"JittedInsertKVCache-b{len(block_numbers)}"):
                logger.debug(
                    f"inserting to non continuous blocks {block_numbers}")
                self.runner.kv_caches = KVCacheManager._jitted_insert_kv_cache(
                    self.runner.block_size,
                    self.runner.kv_caches,
                    kv_cache_slices,
                    block_numbers,
                )
                jax.block_until_ready(self.runner.kv_caches)

        logger.debug(
            f"Updated kv cache entries cnt={len(self.runner.kv_caches)}")

        # Update runner's internal state to track the new request.
        req_id = request.request_id
        if req_id in self.runner.requests:
            logger.warning(
                f"Request {req_id} already exists in the runner. Overwriting.")

        # Create a CachedRequestState object to add to the input batch.
        req_state = CachedRequestState(
            req_id=request.request_id,
            prompt_token_ids=request.prompt_token_ids,
            output_token_ids=[request.all_token_ids[-1]],
            sampling_params=request.sampling_params,
            block_ids=tuple(block_ids),
            num_computed_tokens=request.num_computed_tokens,
            prefill_token_ids=request.prefill_token_ids,
            lora_request=request.lora_request,
            mm_features=getattr(request, "mm_features", []),
            pooling_params=getattr(request, "pooling_params", None),
            generator=None,
        )

        self.runner.requests[req_id] = req_state
        self.runner.input_batch.add_request(req_state)
