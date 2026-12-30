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
"""The checks of the wheel smoke test (smoke_test_wheels.sh).

    wheel_smoke.py check_venv <venv> <version>
    wheel_smoke.py check_results <results-dir>

Standard library only: check_venv runs under the new venv's Python, which has
only what the wheels install.
"""

import importlib.metadata
import importlib.util
import json
import sys
from pathlib import Path

_MODULES = ("vllm", "tpu_inference")
_DISTRIBUTIONS = ("vllm-tpu", "tpu-inference")
_USAGE = ("Usage: wheel_smoke.py check_venv <venv> <version>\n"
          "       wheel_smoke.py check_results <results-dir>")


def check_venv(venv: str, version: str) -> None:
    """Exit unless the running Python loads the wheels' packages from `venv`.

    Each of _MODULES is found inside `venv`, and each of _DISTRIBUTIONS is
    installed at `version`.
    """
    root = Path(venv).resolve()
    for module in _MODULES:
        # find_spec locates the package without importing it.
        spec = importlib.util.find_spec(module)
        origin = Path(spec.origin).resolve() if spec and spec.origin else None
        print(f"{module}: {origin}")
        if origin is None or root not in origin.parents:
            sys.exit(
                f"ERROR: {module} is not installed in the venv ({origin}).")
    for dist in _DISTRIBUTIONS:
        try:
            found = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            found = None
        print(f"{dist}=={found}")
        if found != version:
            sys.exit(f"ERROR: {dist} is {found}, not {version}.")


def check_results(results_dir: str) -> None:
    """Exit unless every result of vllm bench serve completed every request.

    A result is a JSON file in `results_dir` (--save-result).
    """
    results = sorted(Path(results_dir).glob("*.json"))
    if not results:
        sys.exit(f"ERROR: no result file in {results_dir}.")
    for path in results:
        result = json.loads(path.read_text(encoding="utf-8"))
        completed = result.get("completed")
        prompts = result.get("num_prompts")
        print(f"{path.name}: {completed} of {prompts} requests completed")
        if not prompts or completed != prompts:
            sys.exit(f"ERROR: {path.name}: not every request completed.")


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == ["check_venv"] and len(args) == 3:
        check_venv(args[1], args[2])
    elif args[:1] == ["check_results"] and len(args) == 2:
        check_results(args[1])
    else:
        sys.exit(_USAGE)


if __name__ == "__main__":
    main()
