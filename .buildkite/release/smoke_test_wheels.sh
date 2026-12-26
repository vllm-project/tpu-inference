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

# Smoke test the two wheels this build made, as a user of
# `pip install vllm-tpu==<version>` runs them: install them into a new venv
# (docs/getting_started/quickstart.md), then serve a small model from that venv
# and send it requests (../scripts/run_benchmark_demo.sh). Run in a TPU pod by
# the wheel steps, after check_wheels (.buildkite/pipeline_build_wheels.yml).
#
# The CI image has vllm and tpu_inference installed from source, and the pod
# starts in the tpu_inference checkout. So the script clears PYTHONPATH, works
# outside the checkout, and stops unless both packages are the venv's. The
# checks written in Python are in wheel_smoke.py.
#
# The server starts in the build's MODEL_IMPL_TYPE, which kubernetes/run.sh
# passes into the pod.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/lib.sh"

# The server compiles the model before it is healthy.
STARTUP_TIMEOUT_S=1800
VERSION="$(release_version)"
# Only this build has wheels of its test version, so the two that get
# installed below cannot come from PyPI.
is_test_wheel_version "${VERSION}" \
  || die "'${VERSION}' is not a test wheel version (set_test_wheel_version.sh)."
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

# The pod uploads what is under ARTIFACTS_DIR (kubernetes/run.sh), which is
# relative to the directory the step starts in.
RESULTS="${WORK}/results"
if [[ -n "${ARTIFACTS_DIR:-}" ]]; then
  RESULTS="${ARTIFACTS_DIR}/wheel_smoke"
  [[ "${RESULTS}" == /* ]] || RESULTS="${PWD}/${RESULTS}"
fi
mkdir -p "${RESULTS}"

unset PYTHONPATH
cd "${WORK}"

echo "--- :inbox_tray: Wheels built in this build"
buildkite-agent artifact download "dist/*" .
ls -l dist

echo "--- :package: Installing vllm-tpu==${VERSION} into a new venv"
UV="$(install_uv "${WORK}/uv")"
VENV="${WORK}/venv"
"${UV}" venv --python 3.12 "${VENV}"
"${UV}" pip install --no-config --index-url https://pypi.org/simple \
  --python "${VENV}/bin/python" --find-links "${WORK}/dist" \
  "vllm-tpu==${VERSION}"
export PATH="${VENV}/bin:${PATH}"

echo "--- :mag: Checking that the packages that run are the venv's"
[[ "$(command -v vllm)" == "${VENV}/bin/vllm" ]] \
  || die "vllm on PATH is '$(command -v vllm)', not the venv's."
"${VENV}/bin/python" "${SCRIPT_DIR}/wheel_smoke.py" check_venv \
  "${VENV}" "${VERSION}"
echo "vllm serve runs from the venv's wheels: $(command -v vllm)"

echo "+++ :rocket: Serving from the venv (MODEL_IMPL_TYPE=${MODEL_IMPL_TYPE:-auto})"
RESULT_DIR="${RESULTS}" SERVER_LOG="${RESULTS}/vllm_serve.log" \
  STARTUP_TIMEOUT_S="${STARTUP_TIMEOUT_S}" \
  bash "${SCRIPT_DIR}/../scripts/run_benchmark_demo.sh"

# vllm bench serve exits 0 when requests fail, so read its result.
echo "--- :white_check_mark: Checking that every request completed"
"${VENV}/bin/python" "${SCRIPT_DIR}/wheel_smoke.py" check_results "${RESULTS}"
