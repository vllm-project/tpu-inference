# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project

import os

# Disable CUDA-specific shared experts stream for TPU
# This prevents errors when trying to create CUDA streams on TPU hardware
# The issue was introduced by vllm-project/vllm#26440
os.environ["VLLM_DISABLE_SHARED_EXPERTS_STREAM"] = "1"
# AOT compile is currently a Torch-only feature and thus we should not enable it
# for TPU
os.environ["VLLM_USE_AOT_COMPILE"] = "0"

# Handle XLA CPU compilation warning.
os.environ["XLA_FLAGS"] = "--xla_cpu_max_isa=AVX2 " + os.environ.get(
    "XLA_FLAGS", "")


def apply_libtpu_env_overrides() -> None:
    """Apply LIBTPU_INIT_ARGS defaults idempotently before libtpu loads.

    Called at import time and again in `TPUWorker.init_device` so remote Ray
    workers pick up env-gated flags after driver env vars are propagated.
    """
    args = os.environ.get("LIBTPU_INIT_ARGS", "")
    # TODO: Remove this when SMEM capacity optimization for batched rpa lands.
    if "--xla_tpu_use_dynamic_smem_negotiation" not in args:
        args = "--xla_tpu_use_dynamic_smem_negotiation=true " + args
    # Disable 8 KiB RDMA packetization in ragged_all_to_all when MOE_RAGGED_A2A
    # is active; per-expert sub-slices otherwise spin in small-packet loops.
    if (os.getenv("MOE_RAGGED_A2A", "").lower() in ("1", "true")
            and "--xla_tpu_ragged_all_to_all_max_rdma_size_kib" not in args):
        args = "--xla_tpu_ragged_all_to_all_max_rdma_size_kib=-1 " + args
    os.environ["LIBTPU_INIT_ARGS"] = args


apply_libtpu_env_overrides()
