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

from unittest import mock

from tpu_inference import envs
from tpu_inference.models.common import compiler_options as co

_SC_AR_MIN_BYTES = ("xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes")
_SC_AG_MIN_BYTES = ("xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes")
_BASELINE_STEP_OPTS = {
    "xla_tpu_all_gather_collective_matmul_mode": "post_spmd_conservative",
    "xla_tpu_reduce_scatter_collective_matmul_mode": "post_spmd_conservative",
    "xla_tpu_use_minor_sharding_for_major_trivial_input": "true",
}


def test_step_fn_compiler_options_auto_uses_positive_vmem():
    with (
            mock.patch.object(envs, "SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES",
                              "auto"),
            mock.patch(
                "tpu_inference.tpu_info.get_tpu_vmem_size_bytes",
                return_value=67108864,
            ),
    ):
        opts = co.get_step_fn_compiler_options()
    assert opts == {
        **_BASELINE_STEP_OPTS,
        _SC_AR_MIN_BYTES: "67108864",
        _SC_AG_MIN_BYTES: "67108864",
    }


def test_step_fn_compiler_options_auto_zero_vmem_omits_flags():
    with (
            mock.patch.object(envs, "SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES",
                              "auto"),
            mock.patch(
                "tpu_inference.tpu_info.get_tpu_vmem_size_bytes",
                return_value=0,
            ),
    ):
        opts = co.get_step_fn_compiler_options()
    assert opts == _BASELINE_STEP_OPTS
    assert _SC_AR_MIN_BYTES not in opts
    assert _SC_AG_MIN_BYTES not in opts


def test_step_fn_compiler_options_explicit_zero_negative_and_invalid():
    with (
            mock.patch.object(envs, "SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES",
                              "131072"),
            mock.patch("tpu_inference.tpu_info.get_tpu_vmem_size_bytes") as
            mock_vmem,
    ):
        opts = co.get_step_fn_compiler_options()
    mock_vmem.assert_not_called()
    assert opts == {
        **_BASELINE_STEP_OPTS,
        _SC_AR_MIN_BYTES: "131072",
        _SC_AG_MIN_BYTES: "131072",
    }

    for disabled_val in ("0", "-1"):
        with (
                mock.patch.object(
                    envs,
                    "SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES",
                    disabled_val,
                ),
                mock.patch("tpu_inference.tpu_info.get_tpu_vmem_size_bytes") as
                mock_vmem,
        ):
            opts_off = co.get_step_fn_compiler_options()
        mock_vmem.assert_not_called()
        assert opts_off == _BASELINE_STEP_OPTS
        assert _SC_AR_MIN_BYTES not in opts_off
        assert _SC_AG_MIN_BYTES not in opts_off

    for invalid_val in ("invalid", ""):
        with (
                mock.patch.object(
                    envs,
                    "SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES",
                    invalid_val,
                ),
                mock.patch.object(co.logger, "warning") as mock_warn,
        ):
            opts_invalid = co.get_step_fn_compiler_options()
        mock_warn.assert_called_once()
        assert opts_invalid == _BASELINE_STEP_OPTS
        assert _SC_AR_MIN_BYTES not in opts_invalid
        assert _SC_AG_MIN_BYTES not in opts_invalid


def test_sampling_compiler_options_disables_sparsecore_all_gather():
    assert co.get_sampling_compiler_options() == {
        "xla_tpu_enable_sparse_core_collective_offload_all_gather": "false",
        "xla_tpu_enable_sparse_core_collective_offload_2d_all_gather": "false",
        "xla_tpu_enable_sparse_core_collective_offload_3d_all_gather": "false",
    }
