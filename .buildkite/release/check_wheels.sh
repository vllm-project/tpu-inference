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

# Check that the two wheels this build made install together from PyPI alone,
# as a user's `pip install vllm-tpu==<version>` would after the publish:
# resolve the combined wheel against the local tpu-inference wheel plus
# pypi.org, for the platform the wheels support (CPython 3.12 on x86_64 Linux
# with the glibc of WHEEL_MAX_MANYLINUX in lib.sh). Run by the release, and by
# the wheel steps (.buildkite/pipeline_build_wheels.yml).
#
# Usage:
#   check_wheels.sh [--annotation-context <name>]
#
#   --annotation-context <name>  Context of the build annotation (default:
#                                release-wheels); the wheel steps have their
#                                own.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/lib.sh"

CONTEXT="release-wheels"
while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --annotation-context)
      [[ -n "${2:-}" ]] || die "--annotation-context needs a name."
      CONTEXT="$2"
      shift 2
      ;;
    *) die "unknown argument '$1' (usage: check_wheels.sh [--annotation-context <name>])." ;;
  esac
done

VERSION="$(release_version)"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

echo "--- :inbox_tray: Wheels built in this build"
(cd "${WORK}" && buildkite-agent artifact download "dist/*" .)
ls -l "${WORK}/dist"

echo "--- Installing uv"
UV="$(install_uv "${WORK}/uv")"

echo "--- :mag: Resolving vllm-tpu==${VERSION} from these wheels and pypi.org"
resolve_vllm_tpu "${UV}" "${VERSION}" "${WORK}/resolved.txt" --find-links "${WORK}/dist"

grep -E "^(vllm-tpu|tpu-inference|torch|torchvision|torchax|jax|jaxlib|libtpu|flax|transformers)==" \
  "${WORK}/resolved.txt" | tee "${WORK}/pins.txt"
grep -qx "tpu-inference==${VERSION}" "${WORK}/pins.txt" \
  || die "the combined wheel does not resolve tpu-inference==${VERSION}."

NAMES=""
for f in "${WORK}"/dist/*; do NAMES+="\`$(basename "${f}")\` "; done
buildkite-agent annotate --style info --context "${CONTEXT}" <<EOF
Wheels: ${NAMES}\`vllm-tpu==${VERSION}\` resolves from them plus pypi.org ($(grep -c '==' "${WORK}/resolved.txt") packages):

\`\`\`
$(cat "${WORK}/pins.txt")
\`\`\`
EOF
