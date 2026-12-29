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
"""SparseCore-orchestrated fused MoE v1 package.

Derived from tpu_inference/kernels/fused_moe/v1.
"""

from .kernel import fused_ep_moe, get_dtype_packing, sco_is_supported
from .tuned_block_sizes import get_sco_block_sizes, sco_fits_vmem

__all__ = [
    "fused_ep_moe",
    "get_dtype_packing",
    "get_sco_block_sizes",
    "sco_fits_vmem",
    "sco_is_supported",
]
