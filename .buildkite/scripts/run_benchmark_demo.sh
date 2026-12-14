#!/bin/bash
# Copyright 2025 Google LLC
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

# Demo script: start vllm serve, wait for health, run vllm bench serve.
# Uses --dataset-name random so no dataset file is needed.
# Customize MODEL, PORT, tensor-parallel-size, and bench params as needed.
#
# Also the server and the load of the wheel smoke test
# (.buildkite/release/smoke_test_wheels.sh), which sets:
#   RESULT_DIR         Keep the result JSON of vllm bench serve in this directory.
#   SERVER_LOG         The server's log file (default: /tmp/vllm_serve.log).
#   STARTUP_TIMEOUT_S  How long to wait for the server (default: 600).

set -e

MODEL=${MODEL:-Qwen/Qwen3-0.6B}
PORT=${PORT:-8000}
TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-2}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-1024}
RANDOM_INPUT_LEN=${RANDOM_INPUT_LEN:-256}
RANDOM_OUTPUT_LEN=${RANDOM_OUTPUT_LEN:-128}
NUM_PROMPTS=${NUM_PROMPTS:-20}
NUM_WARMUPS=${NUM_WARMUPS:-2}
RESULT_DIR=${RESULT_DIR:-}
SERVER_LOG=${SERVER_LOG:-/tmp/vllm_serve.log}
STARTUP_TIMEOUT_S=${STARTUP_TIMEOUT_S:-600}

echo "--- Starting vllm serve in background ---"
vllm serve "${MODEL}" \
  --port "${PORT}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  > "${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

# Stops the server, however this script ends, and waits until it is gone.
stop_server() {
  echo "--- Stopping server ---"
  kill "${SERVER_PID}" 2>/dev/null || return 0
  local deadline=$((SECONDS + 60))
  while kill -0 "${SERVER_PID}" 2>/dev/null && [ "${SECONDS}" -lt "${deadline}" ]; do
    sleep 1
  done
  kill -9 "${SERVER_PID}" 2>/dev/null || true
}
trap stop_server EXIT

echo "--- Waiting for server to be healthy ---"
deadline=$((SECONDS + STARTUP_TIMEOUT_S))
until curl -sf --max-time 5 "http://localhost:${PORT}/health" > /dev/null 2>&1; do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "Server process died. Logs:"
    cat "${SERVER_LOG}"
    exit 1
  fi
  if [ "${SECONDS}" -ge "${deadline}" ]; then
    echo "Server is not healthy after ${STARTUP_TIMEOUT_S}s. Logs:"
    cat "${SERVER_LOG}"
    exit 1
  fi
  sleep 10
done
echo "Server is healthy after ${SECONDS}s"

echo "--- Running vllm bench serve ---"
save_result_args=()
if [ -n "${RESULT_DIR}" ]; then
  save_result_args=(--save-result --result-dir "${RESULT_DIR}")
fi
vllm bench serve \
  --model "${MODEL}" \
  --host localhost \
  --port "${PORT}" \
  --dataset-name random \
  --random-input-len "${RANDOM_INPUT_LEN}" \
  --random-output-len "${RANDOM_OUTPUT_LEN}" \
  --num-prompts "${NUM_PROMPTS}" \
  --num-warmups "${NUM_WARMUPS}" \
  --ignore-eos \
  "${save_result_args[@]}"
