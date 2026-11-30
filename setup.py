#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
import os
import re
from typing import List

from setuptools import find_packages, setup

# Install a .pth file into site-packages so the torch compatibility shim
# (_tpu_torch_compat) runs before any user code.  This is needed because
# vLLM imports torch._opaque_base at module scope and the TPU torch build
# omits that internal module.
try:
    import site as _site
    for _sp in _site.getsitepackages():
        try:
            _pth_dst = os.path.join(_sp, "_tpu_torch_compat.pth")
            with open(_pth_dst, "w") as _f:
                _f.write("import _tpu_torch_compat\n")
            break
        except OSError:
            continue
except Exception:
    pass

ROOT_DIR = os.path.dirname(__file__)


def get_path(*filepath) -> str:
    return os.path.join(ROOT_DIR, *filepath)


def get_requirements() -> List[str]:
    """Get Python package dependencies from requirements.txt."""

    # Use a dictionary to store requirements, using the package name as the key.
    # This automatically handles duplicates and allows for easy overriding.
    req_map = {}

    def _get_pkg_key(line: str) -> str:
        """
        Extracts the normalized package name to use as a dictionary key.
        Example: 'jax[tpu]==0.8.0' -> 'jax'
        """
        # Strip version specifiers and comparison operators: 'jax[tpu]==0.8.0' -> 'jax[tpu]'
        # The regex splits by <, =, >, !, or space
        name_part = re.split(r'[<=>! ]', line.strip())[0]

        # Remove extras (square brackets): 'jax[tpu]' -> 'jax'
        # Normalize: lowercase and replace '-' with '_' to ensure consistency (PEP 503)
        return name_part.split('[')[0].lower().replace('-', '_')

    def _read_requirements(filename: str):
        with open(get_path(filename)) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                if line.startswith("-r "):
                    # Recursive call for included requirement files
                    _read_requirements(line.split()[1])
                elif line.startswith(("-", "--")):
                    # Skip pip flags like --index-url or --pre
                    continue
                else:
                    # The override happens here: later entries with the same key
                    # will replace earlier ones in the dictionary.
                    req_map[_get_pkg_key(line)] = line

    try:
        _read_requirements("requirements.txt")
    except (FileNotFoundError, IOError):
        print("Failed to read requirements.txt in vllm_tpu.")

    # Convert the dictionary values back into a list for install_requires
    requirements = list(req_map.values())

    # for debugging
    print(f"consolidated requirements: {requirements}")

    return requirements


def get_version():
    return os.getenv("VLLM_VERSION_OVERRIDE", "0.0.0").strip()


setup(
    name="tpu_inference",
    version=get_version(),
    description="",
    long_description=open("README.md").read() if hasattr(
        open("README.md"), "read") else "",
    long_description_content_type="text/markdown",
    author="tpu_inference Contributors",
    packages=find_packages(),
    py_modules=["_tpu_torch_compat"],
    python_requires=">=3.10",
    install_requires=get_requirements(),
    include_package_data=True,
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Education",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    entry_points={
        "vllm.general_plugins": [
            "register_layers = tpu_inference.layers.vllm:register_layers",
        ],
    },
)
