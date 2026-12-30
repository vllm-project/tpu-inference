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

from tpu_inference.layers.common.moe import MoEBackend
from tpu_inference.layers.vllm.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a8 import \
    keep_checkpoint_int4_groups

GROUP = QuantizationStrategy.GROUP
GMM_TP = MoEBackend.GMM_TP
_ENV_VARS = ("DISABLE_WEIGHT_REQUANTIZATION", "MOE_REQUANTIZE_WEIGHT_DTYPE",
             "MOE_REQUANTIZE_BLOCK_SIZE", "MOE_REQUANTIZE_CLIP_PERCENTILE")


# Defaults: group 128, GMM_TP (one chip, no expert parallelism), 16 w2 groups
# (intermediate 2048), TP=1.
@pytest.mark.parametrize(
    "strategy, group_size, backend, num_w2_groups, tp_size, environ, expected",
    [
        # Env settings.
        (GROUP, 128, GMM_TP, 16, 1, {}, True),
        ("group", 128, GMM_TP, 16, 1, {}, True),
        (QuantizationStrategy.CHANNEL, 128, GMM_TP, 16, 1, {}, False),
        (GROUP, 128, GMM_TP, 16, 1, {
            "DISABLE_WEIGHT_REQUANTIZATION": "0"
        }, False),
        (QuantizationStrategy.CHANNEL, 128, GMM_TP, 16, 1, {
            "DISABLE_WEIGHT_REQUANTIZATION": "1"
        }, True),
        (GROUP, 128, GMM_TP, 16, 1, {
            "DISABLE_WEIGHT_REQUANTIZATION": "true"
        }, True),
        (GROUP, 128, GMM_TP, 16, 1, {
            "DISABLE_WEIGHT_REQUANTIZATION": ""
        }, True),
        (GROUP, 128, GMM_TP, 16, 1, {
            "MOE_REQUANTIZE_BLOCK_SIZE": "128"
        }, False),
        (GROUP, 128, GMM_TP, 16, 1, {
            "MOE_REQUANTIZE_WEIGHT_DTYPE": "float8_e4m3fn"
        }, False),
        (GROUP, 128, GMM_TP, 16, 1, {
            "MOE_REQUANTIZE_CLIP_PERCENTILE": "99.9"
        }, False),
        (GROUP, 128, GMM_TP, 16, 1, {
            "MOE_REQUANTIZE_BLOCK_SIZE": ""
        }, True),
        # An explicit setting wins over the backend checks.
        (GROUP, 128, MoEBackend.FUSED_MOE, 16, 1, {
            "DISABLE_WEIGHT_REQUANTIZATION": "1"
        }, True),
        # GMM_TP shards w2's scale along its group axis.
        (GROUP, 128, GMM_TP, 16, 8, {}, True),
        (GROUP, 128, GMM_TP, 6, 4, {}, False),
        (GROUP, 128, GMM_TP, 6, 2, {}, True),
        (GROUP, 128, GMM_TP, 11, 2, {}, False),
        (GROUP, 128, GMM_TP, 1, 4, {}, True),
        (GROUP, 64, GMM_TP, 32, 4, {}, True),
        # GMM_EP shards over experts only.
        (GROUP, 128, MoEBackend.GMM_EP, 6, 4, {}, True),
        # The fused EP kernel needs sub-channel sizes that are multiples of 256.
        (GROUP, 128, MoEBackend.FUSED_MOE, 16, 1, {}, False),
        (GROUP, 256, MoEBackend.FUSED_MOE, 8, 1, {}, True),
        # Backends not checked with group scales keep requantizing.
        (GROUP, 128, MoEBackend.FUSED_EP_MOE_V2, 16, 1, {}, False),
        (GROUP, 128, MoEBackend.ROUTING_MOE, 16, 1, {}, False),
    ],
)
def test_keep_checkpoint_int4_groups(monkeypatch, strategy, group_size,
                                     backend, num_w2_groups, tp_size, environ,
                                     expected):
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    assert keep_checkpoint_int4_groups(strategy, group_size, backend,
                                       num_w2_groups, tp_size) is expected


def test_keep_checkpoint_int4_groups_rejects_bad_bool(monkeypatch):
    monkeypatch.setenv("DISABLE_WEIGHT_REQUANTIZATION", "yes")
    with pytest.raises(ValueError):
        keep_checkpoint_int4_groups(GROUP, 128, GMM_TP, 16, 1)
