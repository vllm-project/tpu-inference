# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project
"""Stub provider for internal PyTorch modules missing from TPU torch builds.

Installed as a site-packages .pth import so it runs before any user code,
ensuring vLLM can import torch._opaque_base even when the TPU torch
distribution omits that internal module.
"""
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import types

_STUB_ATTRS = {
    "torch._opaque_base": {"OpaqueBase": object},
    "torch._custom_class_base": {"CustomClassBase": object},
}


class _StubLoader(importlib.abc.Loader):

    def __init__(self, attrs):
        self._attrs = attrs

    def create_module(self, spec):
        mod = types.ModuleType(spec.name)
        for k, v in self._attrs.items():
            setattr(mod, k, v)
        return mod

    def exec_module(self, module):
        pass


class _TorchInternalStubFinder(importlib.abc.MetaPathFinder):

    def find_spec(self, fullname, path, target=None):
        if fullname not in _STUB_ATTRS:
            return None
        sys.meta_path.remove(self)
        try:
            real = importlib.util.find_spec(fullname)
            if real is not None:
                return None
        except (ImportError, ModuleNotFoundError, ValueError):
            pass
        finally:
            if self not in sys.meta_path:
                sys.meta_path.insert(0, self)
        return importlib.machinery.ModuleSpec(
            fullname,
            _StubLoader(_STUB_ATTRS[fullname]),
            origin="tpu_torch_compat_stub",
        )


class _OpaqueObjectPatcher(importlib.abc.MetaPathFinder):
    """Ensure register_opaque_type/register_custom_class exist after load."""

    _target = "torch._library.opaque_object"
    _patched = False

    def find_spec(self, fullname, path, target=None):
        if fullname != self._target or self._patched:
            return None
        self._patched = True
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        except (ImportError, ModuleNotFoundError, ValueError):
            spec = None
        if spec is None or spec.loader is None:
            stub = _StubLoader({
                "register_opaque_type": lambda *a, **k: None,
                "register_custom_class": lambda *a, **k: None,
            })
            return importlib.machinery.ModuleSpec(
                fullname, stub, origin="tpu_torch_compat_stub")
        orig_exec = spec.loader.exec_module

        def _exec_then_patch(module):
            orig_exec(module)
            if not hasattr(module, "register_opaque_type"):
                module.register_opaque_type = lambda *a, **k: None
            if not hasattr(module, "register_custom_class"):
                module.register_custom_class = lambda *a, **k: None

        spec.loader.exec_module = _exec_then_patch
        return spec


if not any(isinstance(f, _TorchInternalStubFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _TorchInternalStubFinder())
if not any(isinstance(f, _OpaqueObjectPatcher) for f in sys.meta_path):
    sys.meta_path.insert(0, _OpaqueObjectPatcher())
