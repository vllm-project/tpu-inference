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

from tpu_inference.layers.common.quant_methods import (COMPRESSED_TENSORS, FP8,
                                                        MXFP4, UNQUANTIZED)
from tpu_inference.layers.jax.quantization.compressed_tensors import \
    CompressedTensorsConfig
from tpu_inference.layers.jax.quantization.fp8 import Fp8Config
from tpu_inference.layers.jax.quantization.mxfp4 import Mxfp4Config
from tpu_inference.layers.jax.quantization.unquantized import UnquantizedConfig


class TestJaxQuantizationConfigNames:

    def test_quant_config_get_name(self):
        assert UnquantizedConfig.get_name() == UNQUANTIZED
        assert UnquantizedConfig({}).get_name() == UNQUANTIZED
        assert Fp8Config.get_name() == FP8
        assert Mxfp4Config.get_name() == MXFP4
        assert CompressedTensorsConfig.get_name() == COMPRESSED_TENSORS
