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
"""Group-quantized int4 MoE checkpoints keep their group scales by default."""
import pytest
from compressed_tensors.quantization import QuantizationStrategy

from tpu_inference.layers.vllm.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a8 import \
    keep_checkpoint_int4_groups


@pytest.mark.parametrize(
    "strategy, environ, expected",
    [
        (QuantizationStrategy.GROUP, {}, True),
        ("group", {}, True),
        (QuantizationStrategy.CHANNEL, {}, False),
        (QuantizationStrategy.GROUP, {"DISABLE_WEIGHT_REQUANTIZATION": "0"}, False),
        (QuantizationStrategy.CHANNEL, {"DISABLE_WEIGHT_REQUANTIZATION": "1"}, True),
        (QuantizationStrategy.GROUP, {"DISABLE_WEIGHT_REQUANTIZATION": "true"}, True),
        (QuantizationStrategy.GROUP, {"MOE_REQUANTIZE_BLOCK_SIZE": "128"}, False),
        (QuantizationStrategy.GROUP, {"MOE_REQUANTIZE_WEIGHT_DTYPE": "float8_e4m3fn"}, False),
        (QuantizationStrategy.GROUP, {"MOE_REQUANTIZE_BLOCK_SIZE": ""}, True),
    ],
)
def test_keep_checkpoint_int4_groups(strategy, environ, expected):
    assert keep_checkpoint_int4_groups(strategy, environ) is expected
