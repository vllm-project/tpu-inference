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
"""Tests for tools/check_legacy_package_name.py."""

from __future__ import annotations

import importlib.util
import pathlib
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import types

_SCRIPT = (pathlib.Path(__file__).resolve().parents[2] / "tools" /
           "check_legacy_package_name.py")


@pytest.fixture(scope="module")
def checker() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("check_legacy_package_name",
                                                  _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("line", [
    "import tpu_inference",
    "import tpu_inference.envs as envs",
    "from tpu_inference import envs",
    "    from tpu_inference.runner.tpu_runner import TPUModelRunner",
    'patch("tpu_inference.runner.tpu_runner.jax")',
    "return 'tpu_inference.worker.tpu_worker.TPUWorker'",
])
def test_a_use_as_a_module_is_found(checker, line):
    assert checker.module_uses(f"x = 1\n{line}\n") == [2]


@pytest.mark.parametrize("line", [
    "from vllm_jax import envs",
    'path = "/workspace/tpu_inference/tests/data.json"',
    "# https://github.com/vllm-project/tpu-inference/blob/bb1a88/tpu_inference/layers/common/moe.py",
    'Counter("tpu_inference:prefix_cache_hits_total")',
    'os.getenv("RAIDEN_JOB_NAME", "tpu_inference")',
    "row['tpu_inference_hash']",
    "from other.tpu_inference.x import y",
])
def test_the_name_as_a_path_or_a_key_is_not(checker, line):
    assert checker.module_uses(line) == []


def test_only_the_forwarder_is_in_the_former_folder(checker, tmp_path):
    folder = tmp_path / "tpu_inference"
    (folder / "runner").mkdir(parents=True)
    (folder / "__init__.py").touch()
    assert checker.extra_files(tmp_path) == []
    (folder / "runner" / "new_module.py").touch()
    assert checker.extra_files(tmp_path) == [
        "tpu_inference/runner/new_module.py"
    ]


def test_main_fails_on_a_use_and_passes_on_this_repository(
        checker, tmp_path, capsys):
    late = tmp_path / "late_change.py"
    late.write_text("from tpu_inference import envs\n", encoding="utf-8")
    assert checker.main([str(late)]) == 1
    assert f"{late}:1: use vllm_jax" in capsys.readouterr().err
    # The forwarder itself may name what it forwards, and the folder of the
    # former name holds nothing else.
    assert checker.main(
        [str(_SCRIPT.parents[1] / "tpu_inference" / "__init__.py")]) == 0
