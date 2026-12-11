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

# DEV ONLY. Runs inside a clean python:3.12 container on a TPU host.
# 1. pip install vllm-tpu==<version> from pypi.org
# 2. the quickstart "Verify Installation" check, with assertions
# 3. vllm serve <small model>, one completion request, non-empty answer
set -euo pipefail
# Files written to the shared HF cache must stay writable by other jobs.
umask 000

V="${PYPI_VERSION:?}"
MODEL="${SMOKE_MODEL:-Qwen/Qwen3-0.6B}"
TP="${SMOKE_TP:-1}"
PORT=8000

echo "--- python and pip"
python --version
pip --version
pip config list || true

echo "--- pip install vllm-tpu==${V} (pypi.org only)"
pip install --no-cache-dir --index-url https://pypi.org/simple "vllm-tpu==${V}"

echo "--- installed versions"
pip list 2>/dev/null | grep -i -E "^(vllm|tpu|jax|jaxlib|libtpu|torch|torchvision|torchax|flax|numpy|transformers|ray|tokamax) " || true
pip check || echo "WARNING: pip check reported problems (not fatal for this test)"

echo "--- verify installation (docs/getting_started/quickstart.md)"
cd /tmp
python - <<EOF
import importlib.metadata as md
import jax
import vllm
from vllm.platforms import current_platform

want = "${V}"
tpu_version = md.version("tpu_inference")
vllm_tpu_version = md.version("vllm-tpu")
print(f"vllm version: {vllm.__version__}")
print(f"vllm-tpu version: {vllm_tpu_version}")
print(f"tpu_inference version: {tpu_version}")
print(f"vllm platform: {current_platform.get_device_name()}")
devices = jax.devices()
print(f"jax backends: {devices}")
import tpu_inference, os
print("tpu_inference from:", os.path.dirname(tpu_inference.__file__))
assert tpu_version == want, f"tpu_inference is {tpu_version}, want {want}"
assert vllm_tpu_version == want, f"vllm-tpu is {vllm_tpu_version}, want {want}"
assert "site-packages" in tpu_inference.__file__, "tpu_inference is not the installed wheel"
assert "tpu" in current_platform.get_device_name().lower(), "vllm platform is not TPU"
assert devices and "tpu" in str(devices[0]).lower(), "jax sees no TPU device"
print("VERIFY_OK")
EOF

echo "--- vllm serve ${MODEL} (tp=${TP})"
vllm serve "${MODEL}" \
  --port "${PORT}" \
  --tensor-parallel-size "${TP}" \
  --max-model-len 1024 > /tmp/serve.log 2>&1 &
SERVER_PID=$!
trap 'kill ${SERVER_PID} 2>/dev/null || true' EXIT

READY=0
for i in $(seq 1 180); do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "ERROR: vllm serve exited before it was ready"; break
  fi
  if python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:${PORT}/health', timeout=5).status == 200 else 1)" 2>/dev/null; then
    READY=1; echo "server ready after about $((i * 10)) s"; break
  fi
  sleep 10
done
if [[ "${READY}" != "1" ]]; then
  echo "+++ server log (tail)"; tail -n 150 /tmp/serve.log; exit 1
fi

echo "--- one completion request"
python - <<EOF
import json, urllib.request
req = urllib.request.Request(
    "http://localhost:${PORT}/v1/completions",
    data=json.dumps({"model": "${MODEL}", "prompt": "The capital of France is",
                     "max_tokens": 16, "temperature": 0}).encode(),
    headers={"Content-Type": "application/json"})
out = json.load(urllib.request.urlopen(req, timeout=300))
text = out["choices"][0]["text"]
print("completion:", repr(text))
print("usage:", out.get("usage"))
assert text.strip(), "empty completion"
assert out["usage"]["completion_tokens"] > 0
print("SERVE_OK")
EOF

# Same command as .buildkite/scripts/run_benchmark_demo.sh.
NUM_PROMPTS="${SMOKE_NUM_PROMPTS:-20}"
echo "--- vllm bench serve (${NUM_PROMPTS} random prompts, 256 in / 128 out)"
set +e
vllm bench serve \
  --model "${MODEL}" \
  --host localhost \
  --port "${PORT}" \
  --dataset-name random \
  --random-input-len 256 \
  --random-output-len 128 \
  --num-prompts "${NUM_PROMPTS}" \
  --num-warmups 2 \
  --ignore-eos 2>&1 | tee /tmp/bench.log
BENCH_RC=${PIPESTATUS[0]}
set -e
echo "vllm bench serve exit code: ${BENCH_RC}"
[[ "${BENCH_RC}" == "0" ]] || { echo "ERROR: vllm bench serve failed"; tail -n 60 /tmp/serve.log; exit 1; }
OK_REQ="$(grep -E "^Successful requests:" /tmp/bench.log | awk '{print $NF}')"
FAILED_REQ="$(grep -E "^Failed requests:" /tmp/bench.log | awk '{print $NF}')"
echo "bench successful=${OK_REQ:-?} failed=${FAILED_REQ:-?} (want ${NUM_PROMPTS} / 0)"
[[ "${OK_REQ:-}" == "${NUM_PROMPTS}" ]] || { echo "ERROR: bench successful requests is '${OK_REQ:-}', want ${NUM_PROMPTS}"; exit 1; }
[[ "${FAILED_REQ:-0}" == "0" ]] || { echo "ERROR: bench had ${FAILED_REQ} failed requests"; exit 1; }
echo "BENCH_OK"

echo "--- server log (tail)"
tail -n 40 /tmp/serve.log
echo "PYPI_SMOKE_OK vllm-tpu==${V} model=${MODEL} tp=${TP}"
