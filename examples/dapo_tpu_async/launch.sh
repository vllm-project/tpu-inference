#!/usr/bin/env bash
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

# Collocated GRPO async-overlap reproduction launcher (TPU v7x, 64 chips).
# The portable part is the env/flag block below; adapt the model path + your
# own job launcher (GKE JobSet, xpk, etc.) around it.
set -euo pipefail

# (1) Skip the redundant prompt-logprobs precompile — see #3455 / PR #3457.
export SKIP_PROMPT_LOGPROBS_PRECOMPILE=1

# (2) Async collectives off the synchronous critical path + SparseCore offload.
#     The first two also clear a 0x176 ICI decode stall on collocated SPMD.
export LIBTPU_INIT_ARGS="\
--xla_tpu_prefer_async_allgather_to_allreduce=true \
--xla_enable_async_all_gather=true \
--xla_tpu_enable_sparse_core_collective_offload_all_gather=true \
--xla_tpu_enable_sparse_core_collective_offload_all_reduce=true \
--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true"

# (3) Generous engine timeouts so the (longer) async compile is not killed by a
#     watchdog on a cold jax-cache. Not needed once the cache is warm.
export VLLM_ENGINE_ITERATION_TIMEOUT_S=1200
export VLLM_RPC_TIMEOUT=1200000

# (4) async_scheduling: true lives in the config (config_template.yaml).
#     On a current vLLM LKG this is honored on the uni path (issue #3456).

echo "Async-overlap reproduction env set. Launch your DAPO/GRPO job with"
echo "config_template.yaml (async_scheduling: true) on a 64-chip v7x slice."
