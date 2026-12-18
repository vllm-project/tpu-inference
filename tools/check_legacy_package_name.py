#!/usr/bin/env python3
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
"""Fail when the package's former name, tpu_inference, comes back.

The source is in vllm_jax. tpu_inference/ holds one file, which forwards the
former name (vllm_jax/_legacy_alias.py). A change written before the move can
still add a file under tpu_inference/ or import from it. An import keeps
working through the forwarder, so no test points it out; this check does.

Usage:

    tools/check_legacy_package_name.py [<python file> ...]

Checks the given files for uses of tpu_inference as a module, and always checks
that tpu_inference/ holds nothing but __init__.py.
"""

from __future__ import annotations

import pathlib
import re
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_LEGACY = "tpu_inference"
# The forwarder, its tests, and this check with its tests.
_ALLOWED = frozenset({
    "tpu_inference/__init__.py",
    "vllm_jax/_legacy_alias.py",
    "tests/test_vllm_jax_compat_alias.py",
    "tools/check_legacy_package_name.py",
    "tests/tools/test_check_legacy_package_name.py",
})
# An import statement, or a dotted module name such as tpu_inference.envs. A
# path (/workspace/tpu_inference/..., a link to a commit) is neither.
_MODULE_USE = re.compile(
    rf"\b(?:from|import)\s+{_LEGACY}\b|(?<![\w/.-]){_LEGACY}\.[A-Za-z_]")


def extra_files(repo_root: pathlib.Path) -> list[str]:
    """Files under tpu_inference/ other than its __init__.py."""
    folder = repo_root / _LEGACY
    return sorted(
        path.relative_to(repo_root).as_posix() for path in folder.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
        and path != folder / "__init__.py")


def module_uses(text: str) -> list[int]:
    """Numbers of the lines that use tpu_inference as a module."""
    return [
        number for number, line in enumerate(text.splitlines(), 1)
        if _MODULE_USE.search(line)
    ]


def main(argv: Sequence[str]) -> int:
    problems = [
        f"{rel}: move it to vllm_jax/; tpu_inference/ only forwards the "
        "former name" for rel in extra_files(_REPO_ROOT)
    ]
    for name in argv:
        path = pathlib.Path(name)
        resolved = path.resolve()
        rel = (resolved.relative_to(_REPO_ROOT).as_posix()
               if resolved.is_relative_to(_REPO_ROOT) else name)
        if rel in _ALLOWED:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        problems += [
            f"{name}:{number}: use vllm_jax, the package's name now"
            for number in module_uses(text)
        ]
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
