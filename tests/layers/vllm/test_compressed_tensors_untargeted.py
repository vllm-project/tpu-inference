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
"""A compressed-tensors checkpoint that quantizes only some layers (here: the
MoE experts) and leaves `ignore` empty must keep the other linear layers
unquantized instead of failing in get_scheme."""

import copy
from unittest import mock

import torch

from tpu_inference.layers.vllm.quantization.compressed_tensors import \
    compressed_tensors as ct
from tpu_inference.layers.vllm.quantization.compressed_tensors.compressed_tensors import \
    VllmCompressedTensorsConfig

EXPERTS_ONLY_W4A16 = {
    "quant_method": "compressed-tensors",
    "format": "pack-quantized",
    "quantization_status": "compressed",
    "config_groups": {
        "group_0": {
            "targets": [
                r"re:^(?!.*mtp).*mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$"
            ],
            "weights": {
                "num_bits": 4,
                "type": "int",
                "symmetric": True,
                "strategy": "group",
                "group_size": 128,
                "dynamic": False,
                "actorder": None,
            },
            "input_activations":
            None,
            "output_activations":
            None,
            "format":
            "pack-quantized",
        }
    },
    "ignore": [],
    "kv_cache_scheme": None,
    "sparsity_config": {},
}

# Fused layers and their checkpoint components, as in Qwen3.5 / Qwen3-Next.
PACKED_MODULES_MAPPING = {
    "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    "gate_up_proj": ["gate_proj", "up_proj"],
}


def test_untargeted_linear_has_no_scheme():
    config = VllmCompressedTensorsConfig.from_config(EXPERTS_ONLY_W4A16)
    config.packed_modules_mapping = PACKED_MODULES_MAPPING
    layer = torch.nn.Linear(16, 16)
    for name in ("model.layers.0.self_attn.o_proj",
                 "model.layers.0.linear_attn.in_proj_qkvz",
                 "model.layers.0.mlp.shared_expert.down_proj",
                 "model.layers.0.mlp.shared_expert.gate_up_proj"):
        assert config.get_scheme(layer=layer, layer_name=name) is None


def test_targeted_linear_keeps_its_scheme():
    """A layer that a config group does target still gets that scheme,
    including a fused layer whose components are all targeted."""
    quant_config = copy.deepcopy(EXPERTS_ONLY_W4A16)
    quant_config["config_groups"]["group_1"] = {
        "targets": [
            r"re:.*self_attn\.o_proj$",
            r"re:.*linear_attn\.in_proj_(qkv|z)$",
        ],
        "weights": {
            "num_bits": 8,
            "type": "float",
            "symmetric": True,
            "strategy": "channel",
            "dynamic": False,
        },
        "input_activations": {
            "num_bits": 8,
            "type": "float",
            "symmetric": True,
            "strategy": "token",
            "dynamic": True,
        },
        "format":
        "float-quantized",
    }
    config = VllmCompressedTensorsConfig.from_config(quant_config)
    config.packed_modules_mapping = PACKED_MODULES_MAPPING
    layer = torch.nn.Linear(16, 16)
    with mock.patch.object(VllmCompressedTensorsConfig, "get_linear_config"), \
            mock.patch.object(ct, "VllmCompressedTensorsW8A8Fp8") as fp8:
        for name in ("model.layers.0.self_attn.o_proj",
                     "model.layers.0.linear_attn.in_proj_qkvz"):
            assert config.get_scheme(layer=layer,
                                     layer_name=name) is fp8.return_value
        assert config.get_scheme(
            layer=layer,
            layer_name="model.layers.0.mlp.shared_expert.gate_up_proj") is None
    assert fp8.call_count == 2
    assert fp8.call_args.kwargs["weight_quant"].num_bits == 8
