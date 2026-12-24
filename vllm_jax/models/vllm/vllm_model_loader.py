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

import regex as re
import torch
from vllm.config import ModelConfig, VllmConfig
from vllm.config.load import LoadConfig
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.runai_streamer_loader import \
    RunaiModelStreamerLoader
from vllm.model_executor.model_loader.utils import (
    initialize_model, process_weights_after_loading)
from vllm.model_executor.models.utils import WeightsMapper
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_jax.layers.vllm.quantization.base import VllmQuantizationMethod
from vllm_jax.models.common.layer_filter import (filter_safetensors_by_layer,
                                                 num_hidden_layers_override,
                                                 should_skip_layer_weight)


def _has_submodule(model: torch.nn.Module, path: str) -> bool:
    """Returns whether `model` has a submodule at the dotted `path`."""
    if not path:
        return False
    try:
        model.get_submodule(path)
    except AttributeError:
        return False
    return True


def _patch_tied_embedding_mapper(model: torch.nn.Module) -> None:
    """Skip checkpoint `lm_head.*` weights that have no module to load into.

    Models that tie word embeddings may define no `lm_head` module, so
    checkpoint `lm_head.*` weights must be skipped. A model with a top-level
    `lm_head` is left unchanged. Otherwise `lm_head.*` is kept only if
    `hf_to_vllm_mapper` sends it to a module that exists, as multimodal
    wrappers (e.g. `Qwen3_5MoeForConditionalGeneration`) do for the `lm_head`
    of their inner language model.
    """
    if not hasattr(model, "hf_to_vllm_mapper") or hasattr(model, "lm_head"):
        return
    mapped = model.hf_to_vllm_mapper.apply_list(["lm_head.weight"])
    if mapped and _has_submodule(model, mapped[0].rpartition(".")[0]):
        return
    model.hf_to_vllm_mapper = model.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_prefix={"lm_head.": None})


def attach_incremental_weight_loader(model: torch.nn.Module) -> None:
    """
    Traverses the model and overrides the weight_loader of each parameter to support incremental loading.
    This allows processing and sharding of weights after all weights for a module have been loaded.
    """

    def create_weight_loader(layer, original_loader, layer_name, param_name):

        def weight_loader_wrapper(param: torch.nn.Parameter,
                                  loaded_weight: torch.Tensor, *args,
                                  **kwargs):
            # Loading the weight
            res = original_loader(param, loaded_weight, *args, **kwargs)

            # Processing and sharding
            # Incremental processing and sharding for supported layers.
            # Currently only unquantized and fp8 linear and moe layers supported.
            quant_method = getattr(layer, "quant_method", None)
            if isinstance(quant_method, VllmQuantizationMethod):
                quant_method.maybe_process_weights(layer, param_name, args,
                                                   kwargs)

            return res

        return weight_loader_wrapper

    for name, module in model.named_modules():
        # Weight loader will be invoked multiple times for module. In order to determine when all the weights are loaded,
        # we need to keep track of the loaded weights for each module.
        module._loaded_weights = set()
        for param_name, param in module.named_parameters(recurse=False):
            # Omit parameters that do not have a weight_loader
            original_loader = getattr(param, "weight_loader", None)
            if original_loader is None:
                continue
            setattr(
                param, "weight_loader",
                create_weight_loader(module, original_loader, name,
                                     param_name))


@register_model_loader("tpu_streaming_loader")
class IncrementalModelLoader(DefaultModelLoader):
    """
    Model loader that supports incremental weight loading and sharding.

    This loader is needed to inject the `attach_incremental_weight_loader` logic
    before the actual weight loading begins. This allows us to wrap the
    parameter weight loaders so that weights are sharded to TPU and freed from
    CPU memory as soon as a layer is fully loaded, rather than waiting for the
    entire model to be loaded into CPU memory first.
    """

    def __init__(self, load_config: LoadConfig):
        load_config.load_format = "auto"
        super().__init__(load_config)
        # Set in get_all_weights when hf_overrides truncates
        # num_hidden_layers; None means no layer filtering.
        self._num_hidden_layers: int | None = None

    def _prepare_weights(
        self,
        model_name_or_path: str,
        subfolder: str | None,
        revision: str | None,
        fall_back_to_pt: bool,
        allow_patterns_overrides: list[str] | None,
    ) -> tuple:
        hf_folder, hf_weights_files, use_safetensors, *rest = (
            super()._prepare_weights(model_name_or_path, subfolder, revision,
                                     fall_back_to_pt,
                                     allow_patterns_overrides))
        # Keep only shards holding at least one needed tensor; shards made
        # up entirely of layers >= the cap are never opened.
        if self._num_hidden_layers is not None and use_safetensors:
            hf_weights_files = filter_safetensors_by_layer(
                hf_folder, hf_weights_files, self._num_hidden_layers)
        return hf_folder, hf_weights_files, use_safetensors, *rest

    def get_all_weights(
        self,
        model_config: ModelConfig,
        model: torch.nn.Module,
    ):
        # Shards can mix kept and pruned layers, so also filter per tensor;
        # otherwise AutoWeightsLoader fails on `layers.N` with N >= the cap.
        self._num_hidden_layers = num_hidden_layers_override(model_config)
        for name, param in super().get_all_weights(model_config, model):
            if should_skip_layer_weight(name, self._num_hidden_layers):
                continue
            yield name, param

    def load_model(self,
                   vllm_config: VllmConfig,
                   model_config: ModelConfig,
                   prefix: str = "") -> torch.nn.Module:
        """Load a model with the given configurations."""
        device_config = vllm_config.device_config
        load_config = vllm_config.load_config
        load_device = (device_config.device
                       if load_config.device is None else load_config.device)
        target_device = torch.device(load_device)
        with set_default_torch_dtype(model_config.dtype):
            with target_device:
                model = initialize_model(vllm_config=vllm_config,
                                         model_config=model_config)
            # Override weight loader logic of each parameter to support incremental loading.
            attach_incremental_weight_loader(model)
            _patch_tied_embedding_mapper(model)
            # Quantization does not happen in `load_weights` but after it
            self.load_weights(model, model_config)
            process_weights_after_loading(model, model_config, target_device)

        return model.eval()


@register_model_loader("runai_streamer")
class RunaiIncrementalModelLoader(RunaiModelStreamerLoader):
    """Model loader that supports both RunAI streaming and incremental weight sharding."""

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)

    def _prepare_weights(self, model_name_or_path: str,
                         revision: str | None) -> list[str]:
        hf_weights_files = super()._prepare_weights(model_name_or_path,
                                                    revision)
        hf_weights_files.sort(key=lambda f: [
            int(s) if s.isdigit() else s
            for s in re.split(r"(\d+)", os.path.basename(f))
        ])
        return hf_weights_files

    def load_model(self,
                   vllm_config: VllmConfig,
                   model_config: ModelConfig,
                   prefix: str = "") -> torch.nn.Module:
        """Load a model with the given configurations."""
        device_config = vllm_config.device_config
        load_config = vllm_config.load_config
        load_device = (device_config.device
                       if load_config.device is None else load_config.device)
        target_device = torch.device(load_device)
        with set_default_torch_dtype(model_config.dtype):
            with target_device:
                model = initialize_model(vllm_config=vllm_config,
                                         model_config=model_config)
            # Override weight loader logic of each parameter to support incremental loading.
            attach_incremental_weight_loader(model)
            _patch_tied_embedding_mapper(model)
            # Quantization does not happen in `load_weights` but after it
            self.load_weights(model, model_config)
            process_weights_after_loading(model, model_config, target_device)

        return model.eval()
