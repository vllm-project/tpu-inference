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

# The wheel steps (.buildkite/pipeline_build_wheels.yml): which builds run
# their smoke test, and the upload. Sourced by bootstrap.sh, which calls
# upload_wheel_steps once it has chosen the build's fleet (CI_FLEET).

# Provides RELEASE_BRANCH_REGEX.
# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/../release/lib.sh"

# Whether the build runs the smoke test of the wheels on a TPU. The step holds
# a v7x chip of the kube fleet, so no bare-metal build runs it. It checks the
# wheels ahead of a release, so on kube it runs where a release is checked: on
# a NIGHTLY=1 build, whatever its branch, and on a build of main or of a
# release branch that is not a pull request build. A kube build of the
# tpu-vllm-integration pipeline runs it too, on the wheels built at vLLM HEAD.
runs_wheel_smoke_test() {
  [[ "${CI_FLEET:-bare}" == "kube" ]] || return 1
  if [[ "${BUILDKITE_PIPELINE_SLUG:-}" == "tpu-vllm-integration" ]]; then
    return 0
  fi
  if [[ "${NIGHTLY:-0}" == "1" ]]; then
    return 0
  fi
  [[ "${BUILDKITE_PULL_REQUEST:-false}" == "false" ]] || return 1
  [[ "${BUILDKITE_BRANCH:-}" == "main" ]] \
    || [[ "${BUILDKITE_BRANCH:-}" =~ ${RELEASE_BRANCH_REGEX} ]]
}

# The three CPU steps run on every build this is called for.
upload_wheel_steps() {
  # Read by the `if` of the smoke test step.
  if runs_wheel_smoke_test; then
    export RUN_WHEEL_SMOKE_TEST=1
  else
    export RUN_WHEEL_SMOKE_TEST=0
  fi
  upload_with_priority .buildkite/pipeline_build_wheels.yml "${JOB_PRIORITY:-}"
}
