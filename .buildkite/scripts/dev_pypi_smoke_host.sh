#!/bin/bash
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

# DEV ONLY. Host side of the PyPI wheel smoke test: run the in-container script
# in a clean python:3.12 image. Only that one script is mounted, so nothing
# from this checkout can be imported; the test sees the PyPI wheel alone.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${PYPI_VERSION:?set PYPI_VERSION}"
NAME="vllm-tpu"   # the name run_in_docker.sh clears before each job

# Same HF model cache as run_in_docker.sh.
HF_CACHE="/mnt/disks/persist/models"
mkdir -p "${HF_CACHE}"

docker rm -f "${NAME}" 2>/dev/null || true
trap 'docker kill "${NAME}" 2>/dev/null || true' EXIT INT TERM

docker run \
  --name "${NAME}" \
  --privileged \
  --net host \
  --shm-size=16G \
  --rm \
  -v "${HF_CACHE}":/tmp/hf_home \
  -v "${SCRIPT_DIR}/dev_pypi_smoke_in_container.sh":/smoke.sh:ro \
  -e HF_HOME=/tmp/hf_home \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  -e PYPI_VERSION="${PYPI_VERSION}" \
  -e SMOKE_TP="${SMOKE_TP:-1}" \
  -e SMOKE_MODEL="${SMOKE_MODEL:-Qwen/Qwen3-0.6B}" \
  python:3.12-slim-bookworm \
  bash /smoke.sh
