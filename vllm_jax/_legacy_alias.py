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
"""The package's former name, ``tpu_inference``.

vLLM from before the rename, user configs and other code still import
``tpu_inference`` and ``tpu_inference.*``. ``install`` makes each of those
names resolve to the same module object as its ``vllm_jax`` counterpart, so
module-level state, plugin registration and compiled kernels exist once,
whichever name is imported first.

Standard library only: ``vllm_jax/__init__.py`` calls ``install`` before JAX
is set up.
"""

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import warnings
from types import ModuleType

_CANONICAL = "vllm_jax"
_LEGACY = "tpu_inference"


class _SingletonAliasLoader(importlib.abc.Loader):
    """Loader that binds an alias module name to its canonical singleton."""

    def __init__(self, alias_name: str, target_name: str) -> None:
        self._alias_name = alias_name
        self._target_name = target_name
        self._saved_attrs: tuple[object, ...] | None = None

    def create_module(self,
                      spec: importlib.machinery.ModuleSpec) -> ModuleType:
        mod = importlib.import_module(self._target_name)
        self._saved_attrs = (
            getattr(mod, "__name__", None),
            getattr(mod, "__package__", None),
            getattr(mod, "__spec__", None),
            getattr(mod, "__loader__", None),
            getattr(mod, "__path__", None),
        )
        sys.modules[self._alias_name] = mod
        return mod

    def exec_module(self, module: ModuleType) -> None:
        # CPython's module_from_spec overwrites __name__, __package__,
        # __loader__, __path__, and __spec__ on the returned object with the
        # alias spec's attributes before calling exec_module(). Restore the
        # canonical attributes so relative imports and coverage attribution
        # inside vllm_jax continue to see their canonical identity.
        if self._saved_attrs is not None:
            name, pkg, spec, loader, path = self._saved_attrs
            if name is not None:
                module.__name__ = name  # type: ignore[assignment]
            if pkg is not None:
                module.__package__ = pkg  # type: ignore[assignment]
            if spec is not None:
                module.__spec__ = spec  # type: ignore[assignment]
            if loader is not None:
                module.__loader__ = loader  # type: ignore[assignment]
            if path is not None:
                module.__path__ = path  # type: ignore[assignment]
        sys.modules[self._alias_name] = module
        sys.modules[self._target_name] = module


class _LegacyNameFinder(importlib.abc.MetaPathFinder):
    """MetaPathFinder redirecting ``tpu_inference.*`` imports to ``vllm_jax.*``."""

    def find_spec(
        self,
        fullname: str,
        path: object = None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != _LEGACY and not fullname.startswith(f"{_LEGACY}."):
            return None
        target_name = f"{_CANONICAL}{fullname[len(_LEGACY):]}"
        target_spec = importlib.util.find_spec(target_name)
        if target_spec is None:
            return None
        is_pkg = target_spec.submodule_search_locations is not None
        spec = importlib.machinery.ModuleSpec(
            name=fullname,
            loader=_SingletonAliasLoader(fullname, target_name),
            origin=target_spec.origin,
            is_package=is_pkg,
        )
        if is_pkg and target_spec.submodule_search_locations is not None:
            spec.submodule_search_locations = list(
                target_spec.submodule_search_locations)
        return spec


def install() -> None:
    """Make ``tpu_inference`` and its submodules resolve to ``vllm_jax``'s."""
    if not any(type(f).__name__ == "_LegacyNameFinder" for f in sys.meta_path):
        sys.meta_path.insert(0, _LegacyNameFinder())
    sys.modules[_LEGACY] = sys.modules[_CANONICAL]


def canonical_module_path(path: str | None) -> str | None:
    """``path`` with a leading ``tpu_inference`` replaced by ``vllm_jax``.

    For a module path a user typed, such as ``kv_connector_module_path``,
    which may still use the former name.
    """
    if path is not None and (path == _LEGACY
                             or path.startswith(f"{_LEGACY}.")):
        return _CANONICAL + path[len(_LEGACY):]
    return path


def warn_if_former_name(path: str | None, setting: str) -> None:
    """Warn when ``path``, the value of ``setting``, uses the former name.

    Only for a path a user typed. An import of ``tpu_inference`` stays
    silent, because vLLM from before the rename does that itself.
    """
    if not isinstance(path, str):
        return
    canonical = canonical_module_path(path)
    if canonical != path:
        warnings.warn(
            f"{setting}={path!r} uses the package's former name, which a "
            f"later release removes. Use {canonical!r}.",
            FutureWarning,
            stacklevel=2)
