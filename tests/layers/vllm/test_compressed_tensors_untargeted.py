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

import torch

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
            "input_activations": None,
            "output_activations": None,
            "format": "pack-quantized",
        }
    },
    "ignore": [],
    "kv_cache_scheme": None,
    "sparsity_config": {},
}


def test_untargeted_linear_has_no_scheme():
    config = VllmCompressedTensorsConfig.from_config(EXPERTS_ONLY_W4A16)
    layer = torch.nn.Linear(16, 16)
    for name in ("model.layers.0.self_attn.o_proj",
                 "model.layers.0.linear_attn.in_proj_qkvz",
                 "model.layers.0.mlp.shared_expert.down_proj"):
        assert config.get_scheme(layer=layer, layer_name=name) is None
