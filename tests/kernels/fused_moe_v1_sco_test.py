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

from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax._src import test_util as jtu
from jax.sharding import Mesh

from tpu_inference.kernels.fused_moe.v1.kernel import \
    fused_ep_moe as v1_fused_ep_moe
from tpu_inference.kernels.fused_moe.v1.kernel import ref_moe
from tpu_inference.kernels.fused_moe.v1_sco import (fused_ep_moe,
                                                    get_sco_block_sizes,
                                                    sco_fits_vmem,
                                                    sco_is_supported)
from tpu_inference.kernels.fused_moe.v1_sco.tuned_block_sizes import (
    DEFAULT_SC_SMEM_WORDS, DEFAULT_SHARED_VMEM_BUDGET_BYTES,
    DEFAULT_TC_SCOPED_SAFETY_MARGIN_BYTES, DEFAULT_TC_SCOPED_VMEM_BYTES,
    TUNED_SCO_BLOCK_SIZES, _effective_bt, estimate_sco_sc_smem_words,
    estimate_sco_shared_vmem_bytes, estimate_sco_tc_scratch_bytes)

jax.config.parse_flags_with_absl()


def _gen_moe_inputs(
    dtype,
    top_k,
    num_experts,
    hidden_size,
    intermediate_size,
    num_tokens,
    *,
    seed=1234,
    has_bias=False,
):
    key = jax.random.key(seed)
    k0, k1, k2, k3, k4, k5, k6 = jax.random.split(key, 7)

    a = (jax.random.normal(k0, (num_tokens, hidden_size),
                           dtype=jnp.bfloat16).astype(dtype) / 10)
    w1 = (jax.random.normal(
        k1,
        (num_experts, 2, hidden_size, intermediate_size),
        dtype=jnp.bfloat16,
    ) / 10).astype(dtype)
    w2 = (jax.random.normal(k2, (num_experts, intermediate_size, hidden_size),
                            dtype=jnp.bfloat16) / 10).astype(dtype)

    if has_bias:
        b1 = (jax.random.normal(k3, (num_experts, 2, 1, intermediate_size),
                                dtype=jnp.bfloat16) / 10).astype(dtype)
        b2 = (jax.random.normal(k4, (num_experts, 1, hidden_size),
                                dtype=jnp.bfloat16) / 10).astype(dtype)
    else:
        b1 = b2 = None

    gating_output = (
        jax.random.normal(k5, (num_tokens, num_experts), dtype=jnp.bfloat16) +
        jnp.arange(num_tokens * num_experts, dtype=jnp.bfloat16).reshape(
            num_tokens, num_experts) / 100)
    top_k_indices = jax.random.randint(k6, (num_tokens, top_k),
                                       minval=0,
                                       maxval=num_experts - 1,
                                       dtype=jnp.int32)
    one_hot = (jnp.sum(
        jax.nn.one_hot(top_k_indices, num_experts, dtype=jnp.bfloat16),
        axis=1,
    ) * 30)
    gating_output = (gating_output + one_hot).astype(dtype)
    return a, w1, w2, b1, b2, gating_output


def _sub_channel_quantize(x, quant_dtype, wsz=256):
    dtype_max = float(jnp.finfo(quant_dtype).max)
    w_lst, scale_lst = [], []
    assert x.shape[-2] % wsz == 0
    for i in range(0, x.shape[-2], wsz):
        y = x[..., i:i + wsz, :]
        abs_max = jnp.abs(y).max(axis=-2, keepdims=True)
        scale = (abs_max / dtype_max).astype(jnp.float32)
        w = (y / scale).astype(quant_dtype)
        w_lst.append(w)
        scale_lst.append(jnp.expand_dims(scale, axis=-2))
    return jnp.concat(w_lst, axis=-2), jnp.concat(scale_lst, axis=-3)


class ScoSupportAndDispatchTest(jtu.JaxTestCase):

    @parameterized.parameters(
        (3072, 3072, 128, 4, 2, 2, 512, 4),
        (3072, 3072, 128, 4, 2, 2, 512, 8),
        (6144, 2560, 160, 8, 2, 4, 256, 4),
        (6144, 2560, 160, 8, 2, 4, 512, 4),
        (6144, 2560, 160, 8, 2, 4, 2048, 4),
        (6144, 2560, 160, 8, 2, 4, 2048, 8),
    )
    def test_tuned_block_sizes_fit_vmem(
        self,
        hidden_size,
        intermediate_size,
        num_experts,
        top_k,
        t_packing,
        w_packing,
        num_tokens,
        ep_size,
    ):
        tiles = get_sco_block_sizes(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            top_k=top_k,
            t_packing=t_packing,
            w_packing=w_packing,
            num_tokens=num_tokens,
            ep_size=ep_size,
        )
        self.assertLen(tiles, 8)
        self.assertTrue(
            sco_fits_vmem(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_experts=num_experts,
                top_k=top_k,
                t_packing=t_packing,
                w_packing=w_packing,
                num_tokens=num_tokens,
                ep_size=ep_size,
            ))

    def test_vmem_shrinking_and_budget_limit(self):
        # Untuned shape with tight VMEM budget should shrink tiles.
        full_tiles = get_sco_block_sizes(
            hidden_size=4096,
            intermediate_size=2048,
            num_experts=64,
            top_k=8,
            t_packing=2,
            w_packing=4,
            num_tokens=512,
            ep_size=4,
            vmem_capacity_bytes=64 * 1024 * 1024,
        )
        tight_tiles = get_sco_block_sizes(
            hidden_size=4096,
            intermediate_size=2048,
            num_experts=64,
            top_k=8,
            t_packing=2,
            w_packing=4,
            num_tokens=512,
            ep_size=4,
            vmem_capacity_bytes=16 * 1024 * 1024,
        )
        self.assertLessEqual(tight_tiles[0], full_tiles[0])
        self.assertFalse(
            sco_fits_vmem(
                hidden_size=4096,
                intermediate_size=2048,
                num_experts=64,
                top_k=8,
                t_packing=2,
                w_packing=4,
                num_tokens=512,
                ep_size=4,
                vmem_capacity_bytes=1 * 1024 * 1024,
                safety_margin_bytes=0,
            ))

    def test_sc_smem_budget_shrinks_bt(self):
        # Single-buffered SCV scalar SMEM preserves bt=128 on Qwen3-30B-A3B
        # EP8 (9744 words <= DEFAULT_SC_SMEM_WORDS), while larger EP16 crowds
        # smem_scs at bt=128 and shrinks bt -> 64.
        qwen3_tiles = get_sco_block_sizes(2048, 768, 128, 8, 2, 2, 4096, 8)
        self.assertEqual(qwen3_tiles[0], 128)
        self.assertLessEqual(
            estimate_sco_sc_smem_words(num_experts=128,
                                       top_k=8,
                                       ep_size=8,
                                       bt=128),
            DEFAULT_SC_SMEM_WORDS,
        )
        self.assertTrue(sco_fits_vmem(2048, 768, 128, 8, 2, 2, 4096, 8))

        ep16_tiles = get_sco_block_sizes(2048, 768, 128, 8, 2, 2, 8192, 16)
        bt, _, _, _, btc, *_ = ep16_tiles
        self.assertEqual(bt, 64)
        self.assertEqual(btc, 64)
        self.assertLessEqual(
            estimate_sco_sc_smem_words(num_experts=128,
                                       top_k=8,
                                       ep_size=16,
                                       bt=bt),
            DEFAULT_SC_SMEM_WORDS,
        )
        self.assertTrue(sco_fits_vmem(2048, 768, 128, 8, 2, 2, 8192, 16))

    def test_all_tuned_sco_entries_fit_scoped_and_shared_budgets(self):
        tc_limit = (DEFAULT_TC_SCOPED_VMEM_BYTES -
                    DEFAULT_TC_SCOPED_SAFETY_MARGIN_BYTES)
        for key, tiles in TUNED_SCO_BLOCK_SIZES.items():
            (
                hidden_size,
                intermediate_size,
                num_experts,
                top_k,
                t_packing,
                w_packing,
                num_tokens,
                ep_size,
            ) = key
            has_bias = hidden_size == 3072 and intermediate_size == 3072
            has_scales = w_packing > t_packing
            subc_w1 = (hidden_size if
                       (hidden_size == 6144 and has_scales) else None)
            self.assertTrue(
                sco_fits_vmem(
                    hidden_size,
                    intermediate_size,
                    num_experts,
                    top_k,
                    t_packing,
                    w_packing,
                    num_tokens,
                    ep_size,
                    subc_quant_w1_sz=subc_w1,
                    has_scales=has_scales,
                    has_bias=has_bias,
                ),
                msg=f"Tuned SCO entry failed sco_fits_vmem: {key}",
            )
            eff_bt = _effective_bt(num_tokens // ep_size, t_packing, tiles[0])
            tc_scratch = estimate_sco_tc_scratch_bytes(
                hidden_size=hidden_size,
                top_k=top_k,
                t_packing=t_packing,
                w_packing=w_packing,
                ep_size=ep_size,
                bt=eff_bt,
                bf=tiles[1],
                bd1=tiles[2],
                bd2=tiles[3],
                subc_quant_w1_sz=subc_w1,
                has_scales=has_scales,
                has_bias=has_bias,
            )
            shared_bytes = estimate_sco_shared_vmem_bytes(
                hidden_size=hidden_size,
                top_k=top_k,
                t_packing=t_packing,
                ep_size=ep_size,
                bt=eff_bt,
            )
            sc_words = estimate_sco_sc_smem_words(
                num_experts=num_experts,
                top_k=top_k,
                ep_size=ep_size,
                bt=eff_bt,
            )
            self.assertLessEqual(tc_scratch, tc_limit, msg=f"key={key}")
            self.assertLessEqual(shared_bytes,
                                 DEFAULT_SHARED_VMEM_BUDGET_BYTES,
                                 msg=f"key={key}")
            self.assertLessEqual(sc_words,
                                 DEFAULT_SC_SMEM_WORDS,
                                 msg=f"key={key}")

    def test_sco_is_supported_requires_dual_sc(self):
        kwargs = dict(
            hidden_size=1024,
            intermediate_size=1024,
            num_experts=32,
            top_k=4,
            t_packing=2,
            w_packing=2,
            ep_size=4,
            local_num_tokens=16,
            vmem_capacity_bytes=64 * 1024 * 1024,
        )
        with mock.patch(
                "tpu_inference.kernels.fused_moe.v1_sco.kernel.plsc."
                "get_sparse_core_info",
                return_value=SimpleNamespace(num_cores=1),
        ):
            self.assertFalse(sco_is_supported(**kwargs))

        with mock.patch(
                "tpu_inference.kernels.fused_moe.v1_sco.kernel.plsc."
                "get_sparse_core_info",
                side_effect=RuntimeError("no SC"),
        ):
            self.assertFalse(sco_is_supported(**kwargs))

        with mock.patch(
                "tpu_inference.kernels.fused_moe.v1_sco.kernel.plsc."
                "get_sparse_core_info",
                return_value=SimpleNamespace(num_cores=2,
                                             num_subcores=16,
                                             num_lanes=16),
        ):
            self.assertTrue(sco_is_supported(**kwargs))

        # Vectorized SCV routing is used when ep_size * bt * top_k > 512 and
        # requires >= 16 subcores and bt aligned to num_lanes.
        scv_kwargs = {
            **kwargs,
            "ep_size": 8,
            "local_num_tokens": 32,
            "top_k": 8,
            "tiles": (32, 512, 512, 512, 32, 256, 256, 256),
        }
        with (
                mock.patch(
                    "tpu_inference.kernels.fused_moe.v1_sco.kernel."
                    "plsc.get_sparse_core_info",
                    return_value=SimpleNamespace(num_cores=2,
                                                 num_subcores=16,
                                                 num_lanes=16),
                ),
                mock.patch(
                    "tpu_inference.kernels.fused_moe.v1_sco.kernel."
                    "pltpu.get_tpu_info",
                    return_value=SimpleNamespace(vmem_capacity_bytes=64 *
                                                 1024 * 1024),
                ),
        ):
            self.assertTrue(
                sco_is_supported(
                    **{
                        k: v
                        for k, v in scv_kwargs.items()
                        if k != "vmem_capacity_bytes"
                    }))

        with mock.patch(
                "tpu_inference.kernels.fused_moe.v1_sco.kernel.plsc."
                "get_sparse_core_info",
                return_value=SimpleNamespace(num_cores=2,
                                             num_subcores=8,
                                             num_lanes=16),
        ):
            self.assertFalse(sco_is_supported(**scv_kwargs))

        with mock.patch(
                "tpu_inference.kernels.fused_moe.v1_sco.kernel.plsc."
                "get_sparse_core_info",
                return_value=SimpleNamespace(num_cores=2,
                                             num_subcores=16,
                                             num_lanes=64),
        ):
            self.assertFalse(sco_is_supported(**scv_kwargs))

    def test_select_moe_backend_sco_env(self):
        try:
            from tpu_inference.layers.common.moe import MoEBackend
            from tpu_inference.layers.jax.moe import utils as jax_moe_utils
        except ImportError as exc:
            self.skipTest(
                f"Requires full vllm/tpu_inference layer dependencies: {exc}")
        with (
                mock.patch("tpu_inference.envs.USE_MOE_EP_KERNEL", False),
                mock.patch("tpu_inference.envs.USE_MOE_EP_SCO_KERNEL", True),
        ):
            self.assertEqual(jax_moe_utils.select_moe_backend(use_ep=True),
                             MoEBackend.FUSED_MOE)
            self.assertEqual(jax_moe_utils.select_moe_backend(use_ep=False),
                             MoEBackend.GMM_TP)

    @parameterized.parameters(True, False)
    def test_moe_apply_dispatch_and_fallback(self, supported):
        try:
            from tpu_inference.layers.common import moe as common_moe
            from tpu_inference.layers.common.moe import MoEBackend, moe_apply
        except ImportError as exc:
            self.skipTest(
                f"Requires full vllm/tpu_inference layer dependencies: {exc}")
        mesh = SimpleNamespace(shape={
            "data": 1,
            "model": 4
        },
                               axis_names=("data", "model"))
        layer = SimpleNamespace(
            _get_name=lambda: "moe",
            activation="silu",
            top_k=4,
            renormalize=False,
            scoring_func="softmax",
        )
        weights = SimpleNamespace(
            w13_weight=jnp.zeros((16, 2, 1024, 1024), dtype=jnp.bfloat16),
            w2_weight=jnp.zeros((16, 1024, 1024), dtype=jnp.bfloat16),
            w13_weight_scale=None,
            w2_weight_scale=None,
            w13_bias=None,
            w2_bias=None,
        )
        x = jnp.zeros((16, 1024), dtype=jnp.bfloat16)
        gating_output = jnp.zeros((16, 16), dtype=jnp.bfloat16)

        with (
                mock.patch("tpu_inference.envs.USE_MOE_EP_SCO_KERNEL", True),
                mock.patch.object(common_moe,
                                  "sco_is_supported",
                                  return_value=supported),
                mock.patch.object(common_moe,
                                  "fused_ep_moe_sco",
                                  return_value=x) as mock_sco,
                mock.patch.object(common_moe, "fused_ep_moe", return_value=x)
                as mock_v1,
        ):
            out = moe_apply(
                layer=layer,
                x=x,
                gating_output=gating_output,
                weights=weights,
                moe_backend=MoEBackend.FUSED_MOE,
                mesh=mesh,
                extra_backend_kwargs={"ep_axis_name": "model"},
            )
        self.assertEqual(out.shape, x.shape)
        if supported:
            mock_sco.assert_called_once()
            mock_v1.assert_not_called()
        else:
            mock_v1.assert_called_once()
            mock_sco.assert_not_called()


@jtu.with_config(jax_numpy_dtype_promotion="standard")
class MoEKernelScoTest(jtu.JaxTestCase):

    def setUp(self):
        super().setUp()
        if not jtu.is_device_tpu_at_least(version=7):
            self.skipTest("Expect TPUv7+")
        self.mesh_devices = sorted(
            jax.devices(),
            key=lambda x: (
                x.coords[0],
                (-1 if x.coords[0] % 2 else 1) * x.coords[1],
            ),
        )
        self.mesh = Mesh(np.array(self.mesh_devices).reshape(1, -1),
                         axis_names=("data", "model"))

    def _run_and_check(
        self,
        *,
        scoring_fn="softmax",
        renormalize_topk_logits=True,
        act_fn="silu",
        has_bias=False,
        w_dtype=None,
        compare_v1=True,
    ):
        ep_size = len(self.mesh_devices)
        num_tokens = ep_size * 32
        top_k = 8
        num_experts = 128
        hidden_size = 1024
        intermediate_size = 1024
        a, w1, w2, b1, b2, gating_output = _gen_moe_inputs(
            jnp.bfloat16,
            top_k,
            num_experts,
            hidden_size,
            intermediate_size,
            num_tokens,
            has_bias=has_bias,
        )
        w1_scale = w2_scale = None
        subc = None
        if w_dtype is not None:
            subc = 256
            w1, w1_scale = _sub_channel_quantize(w1, w_dtype, subc)
            w2, w2_scale = _sub_channel_quantize(w2, w_dtype, subc)

        tile_kwargs = dict(bt=32,
                           bf=512,
                           bd1=512,
                           bd2=512,
                           btc=32,
                           bfc=256,
                           bd1c=256,
                           bd2c=256)
        actual = fused_ep_moe(
            mesh=self.mesh,
            tokens=a,
            w1=w1,
            w2=w2,
            gating_output=gating_output,
            top_k=top_k,
            renormalize_topk_logits=renormalize_topk_logits,
            act_fn=act_fn,
            scoring_fn=scoring_fn,
            subc_quant_w1_sz=subc,
            subc_quant_w2_sz=subc,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            b1=b1,
            b2=b2,
            **tile_kwargs,
        )
        expected_ref = ref_moe(
            a,
            w1,
            w2,
            gating_output,
            top_k,
            b1=b1,
            b2=b2,
            renormalize_topk_logits=renormalize_topk_logits,
            act_fn=act_fn,
            scoring_fn=scoring_fn,
            subc_quant_w1_sz=subc,
            subc_quant_w2_sz=subc,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
        )
        self.assertAllClose(actual, expected_ref, atol=4e-1, rtol=4e-1)
        if compare_v1:
            expected_v1 = v1_fused_ep_moe(
                mesh=self.mesh,
                tokens=a,
                w1=w1,
                w2=w2,
                gating_output=gating_output,
                top_k=top_k,
                renormalize_topk_logits=renormalize_topk_logits,
                act_fn=act_fn,
                scoring_fn=scoring_fn,
                subc_quant_w1_sz=subc,
                subc_quant_w2_sz=subc,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                b1=b1,
                b2=b2,
                **tile_kwargs,
            )
            self.assertAllClose(actual, expected_v1, atol=1e-2, rtol=1e-2)

    @parameterized.parameters(
        ("softmax", True, "silu", False),
        ("softmax", False, "silu", True),
        ("softmax", True, "swigluoai", False),
        ("sigmoid", True, "silu", False),
    )
    def test_bf16_matches_ref_and_v1(
        self,
        scoring_fn,
        renormalize_topk_logits,
        act_fn,
        has_bias,
    ):
        self._run_and_check(
            scoring_fn=scoring_fn,
            renormalize_topk_logits=renormalize_topk_logits,
            act_fn=act_fn,
            has_bias=has_bias,
        )

    @parameterized.parameters(jnp.float8_e4m3fn, jnp.float8_e5m2)
    def test_sub_channel_quantization_fp8(self, w_dtype):
        self._run_and_check(
            renormalize_topk_logits=False,
            w_dtype=w_dtype,
        )


if __name__ == "__main__":
    absltest.main(testLoader=jtu.JaxTestLoader())
