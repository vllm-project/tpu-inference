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
"""Unit and adversarial regression tests for `hlo_fp8_verifier`."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.layers.jax.quantization.hlo_fp8_verifier import \
    verify_compiled_hlo_fp8


def test_fake_dequant_to_bf16_fusion_rejected():
    """Negative control: fusion takes f8e4m3fn operands, converts to bf16, and runs bf16 dot."""
    hlo = """
    HloModule fake_fp8

    %fused_fake_dot (p0: f8e4m3fn[128,128], p1: f8e4m3fn[128,128]) -> bf16[128,128] {
      %p0 = f8e4m3fn[128,128] parameter(0)
      %p1 = f8e4m3fn[128,128] parameter(1)
      %a_bf16 = bf16[128,128] convert(%p0)
      %w_bf16 = bf16[128,128] convert(%p1)
      ROOT %dot = bf16[128,128] dot(%a_bf16, %w_bf16), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }

    ENTRY %main (x: f8e4m3fn[128,128], w: f8e4m3fn[128,128]) -> bf16[128,128] {
      %x = f8e4m3fn[128,128] parameter(0)
      %w = f8e4m3fn[128,128] parameter(1)
      ROOT %f = bf16[128,128] fusion(%x, %w), kind=kOutput, calls=%fused_fake_dot
    }
    """
    rep = verify_compiled_hlo_fp8(hlo)
    assert rep.verified_fp8_compute_ops == 0
    assert rep.dequant_to_bf16_fusions_excluded == 1
    assert rep.raw_fp8_mentions > 0
    with pytest.raises(AssertionError):
        rep.assert_native_fp8()


def test_native_fp8_w8a8_and_w8a16_fusions_accepted():
    """Positive control: true native f8e4m3fn / f8e5m2 dots inside fusions."""
    hlo = """
    HloModule native_fp8

    %fused_w8a8 (p0: f8e4m3fn[128,128], p1: f8e4m3fn[128,128]) -> f32[128,128] {
      %p0 = f8e4m3fn[128,128] parameter(0)
      %p1 = f8e4m3fn[128,128] parameter(1)
      ROOT %d = f32[128,128] dot(%p0, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }

    %fused_w8a16 (p0: bf16[128,128], p1: f8e5m2[128,128]) -> f32[128,128] {
      %p0 = bf16[128,128] parameter(0)
      %p1 = f8e5m2[128,128] parameter(1)
      ROOT %d = f32[128,128] dot(%p0, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }

    ENTRY %main (a: f8e4m3fn[128,128], b: bf16[128,128], w1: f8e4m3fn[128,128], w2: f8e5m2[128,128]) -> (f32[128,128], f32[128,128]) {
      %a = f8e4m3fn[128,128] parameter(0)
      %b = bf16[128,128] parameter(1)
      %w1 = f8e4m3fn[128,128] parameter(2)
      %w2 = f8e5m2[128,128] parameter(3)
      %f1 = f32[128,128] fusion(%a, %w1), kind=kCustom, calls=%fused_w8a8
      %f2 = f32[128,128] fusion(%b, %w2), kind=kCustom, calls=%fused_w8a16
      ROOT %t = (f32[128,128], f32[128,128]) tuple(%f1, %f2)
    }
    """
    rep = verify_compiled_hlo_fp8(hlo)
    rep.assert_native_fp8(min_fp8_ops=2)
    assert rep.fp8_fusions == 2
    assert rep.w8a8_ops == 1
    assert rep.w8a16_ops == 1


def test_multi_output_tuple_fusion_and_tuple_params():
    """Multi-output fusions (`ROOT %t = (T1, T2) tuple(...)`) and tuple params
    must trace operands past the return-type parens cleanly."""
    hlo_native = """
    HloModule multi_out_native
    %fused_multi (p0: f8e4m3fn[64,64], p1: f8e4m3fn[64,64]) -> (f32[64,64], f8e4m3fn[64,64]) {
      %p0 = f8e4m3fn[64,64] parameter(0)
      %p1 = f8e4m3fn[64,64] parameter(1)
      %d = f32[64,64] dot(%p0, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      ROOT %out = (f32[64,64], f8e4m3fn[64,64]) tuple(%d, %p0)
    }
    ENTRY %main (args: (f8e4m3fn[64,64], f8e4m3fn[64,64])) -> (f32[64,64], f8e4m3fn[64,64]) {
      %args = (f8e4m3fn[64,64], f8e4m3fn[64,64]) parameter(0)
      %x = f8e4m3fn[64,64] get-tuple-element(%args), index=0
      %w = f8e4m3fn[64,64] get-tuple-element(%args), index=1
      ROOT %f = (f32[64,64], f8e4m3fn[64,64]) fusion(%x, %w), kind=kOutput, calls=%fused_multi
    }
    """
    rep = verify_compiled_hlo_fp8(hlo_native)
    rep.assert_native_fp8(min_fp8_ops=1)
    assert rep.fp8_fusions == 1 and rep.w8a8_ops == 1

    hlo_fake = hlo_native.replace(
        "%d = f32[64,64] dot(%p0, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}",
        "%a = bf16[64,64] convert(%p0)\n      %b = bf16[64,64] convert(%p1)\n      %d = f32[64,64] dot(%a, %b), lhs_contracting_dims={1}, rhs_contracting_dims={0}",
    )
    rep_fake = verify_compiled_hlo_fp8(hlo_fake)
    assert rep_fake.verified_fp8_compute_ops == 0
    assert rep_fake.dequant_to_bf16_fusions_excluded == 1
    with pytest.raises(AssertionError):
        rep_fake.assert_native_fp8()


def test_ragged_dot_and_unrecognized_custom_call_fail_closed():
    """`ragged-dot` with FP8 operands counts as native FP8 compute; unrecognized
    FP8 `custom-call` targets fail closed as opaque (never credited)."""
    hlo_ragged = """
    HloModule ragged_fp8
    ENTRY %main (x: f8e4m3fn[128,64], w: f8e4m3fn[4,64,64], g: s32[4]) -> f32[128,64] {
      %x = f8e4m3fn[128,64] parameter(0)
      %w = f8e4m3fn[4,64,64] parameter(1)
      %g = s32[4] parameter(2)
      ROOT %rd = f32[128,64] ragged-dot(%x, %w, %g), lhs_contracting_dims={1}, rhs_contracting_dims={1}
    }
    """
    rep_r = verify_compiled_hlo_fp8(hlo_ragged)
    rep_r.assert_native_fp8(min_fp8_ops=1)
    assert rep_r.fp8_dots == 1 and rep_r.w8a8_ops == 1

    hlo_unknown_cc = """
    HloModule unknown_cc
    ENTRY %main (x: f8e4m3fn[64,64]) -> f8e4m3fn[64,64] {
      %x = f8e4m3fn[64,64] parameter(0)
      ROOT %c = f8e4m3fn[64,64] custom-call(%x),
        custom_call_target="tpu_custom_call_unknown_copy"
    }
    """
    rep_cc = verify_compiled_hlo_fp8(hlo_unknown_cc)
    assert rep_cc.verified_fp8_compute_ops == 0
    assert rep_cc.opaque_fp8_fusions_excluded == 1
    with pytest.raises(AssertionError):
        rep_cc.assert_native_fp8()


def test_fail_closed_opaque_cyclic_and_mixed_fusions():
    """Missing callee, missing calls=, cyclic refs, and mixed opaque+fp8 fusions all fail closed."""
    hlo = """
    HloModule opaque_mod
    %cyc_a (p0: f8e4m3fn[8,8]) -> f8e4m3fn[8,8] {
      %p0 = f8e4m3fn[8,8] parameter(0)
      ROOT %r = f8e4m3fn[8,8] fusion(%p0), kind=kLoop, calls=%cyc_b
    }
    %cyc_b (p0: f8e4m3fn[8,8]) -> f8e4m3fn[8,8] {
      %p0 = f8e4m3fn[8,8] parameter(0)
      ROOT %r = f8e4m3fn[8,8] fusion(%p0), kind=kLoop, calls=%cyc_a
    }
    %mixed_opaque (p0: f8e4m3fn[8,8], p1: f8e4m3fn[8,8]) -> (f32[8,8], f8e4m3fn[8,8]) {
      %p0 = f8e4m3fn[8,8] parameter(0)
      %p1 = f8e4m3fn[8,8] parameter(1)
      %d = f32[8,8] dot(%p0, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %u = f8e4m3fn[8,8] fusion(%p0), kind=kLoop, calls=%missing_inner
      ROOT %t = (f32[8,8], f8e4m3fn[8,8]) tuple(%d, %u)
    }
    ENTRY %main (x: f8e4m3fn[8,8]) -> (f8e4m3fn[8,8], f8e4m3fn[8,8], f8e4m3fn[8,8], (f32[8,8], f8e4m3fn[8,8])) {
      %x = f8e4m3fn[8,8] parameter(0)
      %f1 = f8e4m3fn[8,8] fusion(%x), kind=kLoop, calls=%missing_callee
      %f2 = f8e4m3fn[8,8] fusion(%x), kind=kLoop
      %f3 = f8e4m3fn[8,8] fusion(%x), kind=kLoop, calls=%cyc_a
      %f4 = (f32[8,8], f8e4m3fn[8,8]) fusion(%x, %x), kind=kOutput, calls=%mixed_opaque
      ROOT %t = (f8e4m3fn[8,8], f8e4m3fn[8,8], f8e4m3fn[8,8], (f32[8,8], f8e4m3fn[8,8])) tuple(%f1, %f2, %f3, %f4)
    }
    """
    rep = verify_compiled_hlo_fp8(hlo)
    assert rep.verified_fp8_compute_ops == 0
    assert rep.opaque_fp8_fusions_excluded == 4


def test_dead_code_fp8_dot_in_fusion_ignored():
    """Dead FP8 dots (inside a noncompute fusion or ENTRY) must NOT count,
    while a dead bf16 dot next to a live FP8 dot must NOT poison native credit."""
    # Case 1: dead FP8 dot next to a non-compute convert ROOT. Without
    # ROOT-reachability filtering, this fusion would be falsely credited as FP8.
    hlo_dead_fp8 = """
    HloModule dead_fp8_only
    %sneaky (p0: f8e4m3fn[8,8], p1: f8e4m3fn[8,8]) -> bf16[8,8] {
      %p0 = f8e4m3fn[8,8] parameter(0)
      %p1 = f8e4m3fn[8,8] parameter(1)
      %unused = f32[8,8] dot(%p0, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      ROOT %real = bf16[8,8] convert(%p0)
    }
    ENTRY %main (x: f8e4m3fn[8,8], w: f8e4m3fn[8,8]) -> bf16[8,8] {
      %x = f8e4m3fn[8,8] parameter(0)
      %w = f8e4m3fn[8,8] parameter(1)
      %dead_entry = f32[8,8] dot(%x, %w), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      ROOT %f = bf16[8,8] fusion(%x, %w), kind=kOutput, calls=%sneaky
    }
    """
    rep = verify_compiled_hlo_fp8(hlo_dead_fp8)
    assert rep.verified_fp8_compute_ops == 0
    assert rep.noncompute_fp8_fusions_excluded == 1
    assert rep.dequant_to_bf16_fusions_excluded == 0
    with pytest.raises(AssertionError):
        rep.assert_native_fp8(min_fp8_ops=1)

    # Case 2 (reverse): dead bf16 dot next to a live native FP8 dot must pass.
    hlo_dead_bf16 = """
    HloModule dead_bf16_live_fp8
    %live_fp8 (p0: f8e4m3fn[8,8], p1: f8e4m3fn[8,8]) -> f32[8,8] {
      %p0 = f8e4m3fn[8,8] parameter(0)
      %p1 = f8e4m3fn[8,8] parameter(1)
      %a = bf16[8,8] convert(%p0)
      %b = bf16[8,8] convert(%p1)
      %unused_bf16 = bf16[8,8] dot(%a, %b), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      ROOT %real = f32[8,8] dot(%p0, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY %main (x: f8e4m3fn[8,8], w: f8e4m3fn[8,8]) -> f32[8,8] {
      %x = f8e4m3fn[8,8] parameter(0)
      %w = f8e4m3fn[8,8] parameter(1)
      ROOT %f = f32[8,8] fusion(%x, %w), kind=kOutput, calls=%live_fp8
    }
    """
    rep_live = verify_compiled_hlo_fp8(hlo_dead_bf16)
    assert rep_live.verified_fp8_compute_ops == 1
    assert rep_live.dequant_to_bf16_fusions_excluded == 0
    rep_live.assert_native_fp8(min_fp8_ops=1)


def test_noncompute_fp8_fusion_excluded_and_native_passes():
    """A kLoop elementwise fusion with FP8 operands (convert/multiply only) must
    be counted in `noncompute_fp8_fusions_excluded` and NOT fail `assert_native_fp8`."""
    hlo = """
    HloModule noncompute_kloop_and_native_dot
    %quant_scale_kloop (p0: f8e4m3fn[8,8], s: f32[8,8]) -> f8e4m3fn[8,8] {
      %p0 = f8e4m3fn[8,8] parameter(0)
      %s = f32[8,8] parameter(1)
      %up = f32[8,8] convert(%p0)
      %scaled = f32[8,8] multiply(%up, %s)
      ROOT %out = f8e4m3fn[8,8] convert(%scaled)
    }
    %native_dot (p0: f8e4m3fn[8,8], p1: f8e4m3fn[8,8]) -> f32[8,8] {
      %p0 = f8e4m3fn[8,8] parameter(0)
      %p1 = f8e4m3fn[8,8] parameter(1)
      ROOT %d = f32[8,8] dot(%p0, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY %main (x: f8e4m3fn[8,8], w: f8e4m3fn[8,8], s: f32[8,8]) -> f32[8,8] {
      %x = f8e4m3fn[8,8] parameter(0)
      %w = f8e4m3fn[8,8] parameter(1)
      %s = f32[8,8] parameter(2)
      %xs = f8e4m3fn[8,8] fusion(%x, %s), kind=kLoop, calls=%quant_scale_kloop
      ROOT %y = f32[8,8] fusion(%xs, %w), kind=kCustom, calls=%native_dot
    }
    """
    rep = verify_compiled_hlo_fp8(hlo)
    assert rep.verified_fp8_compute_ops == 1
    assert rep.noncompute_fp8_fusions_excluded == 1
    assert rep.dequant_to_bf16_fusions_excluded == 0
    assert rep.opaque_fp8_fusions_excluded == 0
    rep.assert_native_fp8(min_fp8_ops=1)


def test_tpu_tiled_layouts_in_fusion_and_entry():
    """Compiled TPU HLO with tiled layouts like `{1,0:T(8,128)(2,1)}` must not
    break operand-paren or dependency-edge parsing."""
    hlo = """
    HloModule tpu_tiled_layouts
    %tiled_fp8_fusion (p0: f8e4m3fn[64,64], p1: f8e4m3fn[64,64]) -> (bf16[64,64], f32[64,64]) {
      %p0 = f8e4m3fn[64,64]{1,0:T(8,128)(2,1)S(1)} parameter(0)
      %p1 = f8e4m3fn[64,64]{1,0:T(8,128)(2,1)} parameter(1)
      %dead_a = bf16[64,64]{1,0:T(8,128)} convert(%p0)
      %dead_dot = bf16[64,64]{1,0:T(8,128)} dot(%dead_a, %dead_a), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %d = f32[64,64]{1,0:T(8,128)} dot(%p0, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %out_bf16 = bf16[64,64]{1,0:T(8,128)} convert(%d)
      ROOT %ret = (bf16[64,64]{1,0:T(8,128)}, f32[64,64]{1,0:T(8,128)}) tuple(%out_bf16, %d)
    }
    ENTRY %main (x: f8e4m3fn[64,64], w: f8e4m3fn[64,64]) -> (bf16[64,64], f32[64,64]) {
      %x = f8e4m3fn[64,64]{1,0:T(8,128)(2,1)} parameter(0)
      %w = f8e4m3fn[64,64]{1,0:T(8,128)(2,1)} parameter(1)
      ROOT %f = (bf16[64,64]{1,0:T(8,128)}, f32[64,64]{1,0:T(8,128)}) fusion(%x, %w), kind=kCustom, calls=%tiled_fp8_fusion
    }
    """
    rep = verify_compiled_hlo_fp8(hlo)
    assert rep.verified_fp8_compute_ops == 1
    assert rep.w8a8_ops == 1
    assert rep.dequant_to_bf16_fusions_excluded == 0
    assert rep.opaque_fp8_fusions_excluded == 0
    rep.assert_native_fp8(min_fp8_ops=1)


def test_assert_native_fp8_flags_extra_targets_and_fnuz_dtypes():
    """Cover allow_dequant_fusions, allow_opaque_fusions, extra_compute_custom_calls,
    and fnuz FP8 dtypes."""
    hlo = """
    HloModule flags_and_fnuz
    %deq (p0: f8e4m3fnuz[8,8], p1: f8e5m2fnuz[8,8]) -> bf16[8,8] {
      %p0 = f8e4m3fnuz[8,8] parameter(0)
      %p1 = f8e5m2fnuz[8,8] parameter(1)
      %a = bf16[8,8] convert(%p0)
      %b = bf16[8,8] convert(%p1)
      ROOT %d = bf16[8,8] dot(%a, %b), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY %main (x: f8e4m3fnuz[8,8], w: f8e5m2fnuz[8,8]) -> (f32[8,8], bf16[8,8], f32[8,8]) {
      %x = f8e4m3fnuz[8,8] parameter(0)
      %w = f8e5m2fnuz[8,8] parameter(1)
      %ok = f32[8,8] dot(%x, %w), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      %bad = bf16[8,8] fusion(%x, %w), kind=kOutput, calls=%deq
      %cc = f32[8,8] custom-call(%x, %w), custom_call_target="tpu_custom_call"
      ROOT %t = (f32[8,8], bf16[8,8], f32[8,8]) tuple(%ok, %bad, %cc)
    }
    """
    rep = verify_compiled_hlo_fp8(hlo)
    assert rep.fp8_dots == 1
    assert rep.dequant_to_bf16_fusions_excluded == 1
    assert rep.opaque_fp8_fusions_excluded == 1
    with pytest.raises(AssertionError):
        rep.assert_native_fp8()
    with pytest.raises(AssertionError):
        rep.assert_native_fp8(allow_opaque_fusions=True)
    with pytest.raises(AssertionError):
        rep.assert_native_fp8(allow_dequant_fusions=True)
    rep.assert_native_fp8(min_fp8_ops=1,
                          allow_dequant_fusions=True,
                          allow_opaque_fusions=True)

    rep_allow_cc = verify_compiled_hlo_fp8(
        hlo, extra_compute_custom_calls=("tpu_custom_call", ))
    assert rep_allow_cc.fp8_custom_calls == 1
    assert rep_allow_cc.opaque_fp8_fusions_excluded == 0
    rep_allow_cc.assert_native_fp8(min_fp8_ops=2, allow_dequant_fusions=True)


def test_realistic_quant_regression_passes_numerical_tests_but_caught_by_verifier(
):
    """A realistic W8A8 FP8 linear bug (accidental bf16 upcast before matmul)
    passes numerical `assert_allclose` yet is immediately caught by HLO verification."""
    rng = np.random.default_rng(123)
    x_bf16 = jnp.array(rng.standard_normal((32, 64)), dtype=jnp.bfloat16)
    w_bf16 = jnp.array(rng.standard_normal((64, 64)), dtype=jnp.bfloat16)
    fp8_max = jnp.finfo(jnp.float8_e4m3fn).max.astype(jnp.float32)

    def _quantize_fp8(t):
        scale = jnp.max(jnp.abs(t.astype(jnp.float32))) / fp8_max
        q = jnp.clip(t.astype(jnp.float32) / scale, -fp8_max,
                     fp8_max).astype(jnp.float8_e4m3fn)
        return q, scale

    w_q, w_scale = _quantize_fp8(w_bf16)

    @jax.jit
    def w8a8_linear_native(x, w_fp8, ws):
        xq, xs = _quantize_fp8(x)
        acc = jax.lax.dot_general(xq,
                                  w_fp8, (((1, ), (0, )), ((), ())),
                                  preferred_element_type=jnp.float32)
        return (acc * xs * ws).astype(jnp.bfloat16)

    @jax.jit
    def w8a8_linear_silent_bf16_regression(x, w_fp8, ws):
        xq, xs = _quantize_fp8(x)
        acc = jax.lax.dot_general(xq.astype(jnp.bfloat16),
                                  w_fp8.astype(jnp.bfloat16),
                                  (((1, ), (0, )), ((), ())),
                                  preferred_element_type=jnp.float32)
        return (acc * xs * ws).astype(jnp.bfloat16)

    y_native = np.asarray(w8a8_linear_native(x_bf16, w_q, w_scale),
                          dtype=np.float32)
    y_regressed = np.asarray(w8a8_linear_silent_bf16_regression(
        x_bf16, w_q, w_scale),
                             dtype=np.float32)
    np.testing.assert_allclose(y_regressed, y_native, rtol=1e-2, atol=1e-2)

    lowered_native = w8a8_linear_native.lower(x_bf16, w_q, w_scale)
    lowered_regressed = w8a8_linear_silent_bf16_regression.lower(
        x_bf16, w_q, w_scale)
    hlo_native = lowered_native.compiler_ir("hlo").as_hlo_text()
    hlo_regressed = lowered_regressed.compiler_ir("hlo").as_hlo_text()

    rep_native = verify_compiled_hlo_fp8(hlo_native)
    rep_regressed = verify_compiled_hlo_fp8(hlo_regressed)
    rep_native.assert_native_fp8(min_fp8_ops=1)
    assert rep_regressed.verified_fp8_compute_ops == 0
    assert rep_regressed.raw_fp8_mentions > 0
    with pytest.raises(AssertionError):
        rep_regressed.assert_native_fp8(min_fp8_ops=1)

    # Also verify compiled HLO (`.compile().as_text()`), which contains real
    # XLA fusions (e.g., kLoop convert/scale fusions on CPU/TPU).
    compiled_native_rep = verify_compiled_hlo_fp8(
        lowered_native.compile().as_text())
    compiled_regressed_rep = verify_compiled_hlo_fp8(
        lowered_regressed.compile().as_text())
    assert compiled_native_rep.opaque_fp8_fusions_excluded == 0
    assert compiled_regressed_rep.verified_fp8_compute_ops == 0
    if jax.default_backend() == "cpu":
        # XLA:CPU emulates FP8 matmul via kLoop convert-to-f32 fusions; verify
        # they are classified cleanly as noncompute_only rather than opaque.
        assert compiled_native_rep.noncompute_fp8_fusions_excluded >= 1


def test_compiler_version_name_invariance():
    """Parser relies on structural SSA types & graph reachability, not naming conventions."""
    for callee_name, kind, op_name in [
        ("%xla_tpu_v99_weird.name$1", "kCustom", "%mxu_op.42"),
        ("%fused_computation", "kOutput", "%dot.0"),
        ("%anon_fusion_callee_abc", "kLoop", "%d_1"),
    ]:
        hlo = f"""
        HloModule version_agnostic
        {callee_name} (arg_x: f8e4m3fn[64,64], arg_w: f8e4m3fn[64,64]) -> f32[64,64] {{
          %a = f8e4m3fn[64,64] parameter(0)
          %b = f8e4m3fn[64,64] parameter(1)
          ROOT {op_name} = f32[64,64] dot(%a, %b), lhs_contracting_dims={{1}}, rhs_contracting_dims={{0}}
        }}
        ENTRY %entry (p0: f8e4m3fn[64,64], p1: f8e4m3fn[64,64]) -> f32[64,64] {{
          %p0 = f8e4m3fn[64,64] parameter(0)
          %p1 = f8e4m3fn[64,64] parameter(1)
          ROOT %out = f32[64,64] fusion(%p0, %p1), kind={kind}, calls={callee_name}
        }}
        """
        rep = verify_compiled_hlo_fp8(hlo)
        rep.assert_native_fp8(min_fp8_ops=1)
        assert rep.w8a8_ops == 1


def test_multiline_fusion_and_sharding_custom_call():
    """Multi-line wrapped fusion/custom-call instructions with trailing commas
    must be joined before parsing `calls=` and `custom_call_target=`."""
    hlo = """
    HloModule multiline_hlo
    %fused_w8a8 (p0: f8e4m3fn[64,64], p1: f8e4m3fn[64,64]) -> f32[64,64] {
      %p0 = f8e4m3fn[64,64] parameter(0)
      %p1 = f8e4m3fn[64,64] parameter(1)
      ROOT %d = f32[64,64] dot(%p0, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY %main (x: f8e4m3fn[64,64], w: f8e4m3fn[64,64]) -> f32[64,64] {
      %x = f8e4m3fn[64,64] parameter(0)
      %w = f8e4m3fn[64,64] parameter(1)
      %xs = f8e4m3fn[64,64] custom-call(%x),
        custom_call_target="Sharding"
      ROOT %f = f32[64,64] fusion(%xs, %w), kind=kCustom,
        calls=%fused_w8a8
    }
    """
    rep = verify_compiled_hlo_fp8(hlo)
    rep.assert_native_fp8(min_fp8_ops=1)
    assert rep.fp8_fusions == 1 and rep.opaque_fp8_fusions_excluded == 0
