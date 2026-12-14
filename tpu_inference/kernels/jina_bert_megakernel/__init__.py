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
"""JinaBert v2 encoder megakernel (see README.md)."""

from tpu_inference.kernels.jina_bert_megakernel.chunked import (
    clip_seq_lens, jina_bert_encoder_megakernel_chunked, max_next_fit_chunks,
    plan_next_fit_chunks)
from tpu_inference.kernels.jina_bert_megakernel.kernel import (
    DEFAULT_KERNEL_VERSION, KERNEL_VERSIONS, MAX_TOKENS, MAX_TOKENS_PER_CALL,
    PRECISIONS, JinaBertPackedWeights, estimate_vmem_bytes,
    jina_bert_encoder_megakernel, mxu_dtype_for, pack_jina_bert_weights,
    resolve_kernel_version, unsupported_geometry_reason,
    unsupported_vmem_reason)

__all__ = [
    "DEFAULT_KERNEL_VERSION",
    "KERNEL_VERSIONS",
    "MAX_TOKENS",
    "MAX_TOKENS_PER_CALL",
    "PRECISIONS",
    "JinaBertPackedWeights",
    "clip_seq_lens",
    "estimate_vmem_bytes",
    "jina_bert_encoder_megakernel",
    "jina_bert_encoder_megakernel_chunked",
    "max_next_fit_chunks",
    "mxu_dtype_for",
    "pack_jina_bert_weights",
    "plan_next_fit_chunks",
    "resolve_kernel_version",
    "unsupported_geometry_reason",
    "unsupported_vmem_reason",
]
