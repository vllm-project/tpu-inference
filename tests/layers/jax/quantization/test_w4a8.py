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
"""Tests for JAX-native compressed-tensors W4A8 linear and fused-MoE methods."""

from unittest.mock import MagicMock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from flax import nnx
from jax.sharding import Mesh

from tpu_inference.layers.common.moe import MoEBackend
from tpu_inference.layers.common.sharding import MESH_AXIS_NAMES
from tpu_inference.layers.jax.linear import (JaxLinear,
                                             JaxMergedColumnParallelLinear)
from tpu_inference.layers.jax.moe.moe import JaxMoE, JaxRoutedExperts
from tpu_inference.layers.jax.quantization.compressed_tensors import \
    CompressedTensorsConfig
from tpu_inference.layers.jax.quantization.unquantized import (
    UnquantizedFusedMoEMethod, UnquantizedLinearMethod)
from tpu_inference.layers.jax.quantization.w4a8 import (W4A8FusedMoEMethod,
                                                        W4A8LinearMethod,
                                                        W4A8MergedLinearMethod)

GROUP_SIZE = 128


def _w4a8_config(group_size=GROUP_SIZE,
                 strategy="group",
                 act_type="float",
                 act_dynamic=True,
                 ignore=None):
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {
            "group_0": {
                "format": "pack-quantized",
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": True,
                    "strategy": strategy,
                    "group_size": group_size,
                    "dynamic": False,
                    "actorder": None,
                },
                "input_activations": {
                    "num_bits": 8,
                    "type": act_type,
                    "symmetric": True,
                    "strategy": "token",
                    "dynamic": act_dynamic,
                },
                "output_activations": None,
            }
        },
        "ignore": ignore or [],
    }


def _pack(q: np.ndarray) -> np.ndarray:
    """Pack int4 values [out, in] as compressed-tensors does (+8 bias)."""
    out, n_in = q.shape
    biased = (q.astype(np.int64) + 8).reshape(out, n_in // 8, 8)
    words = np.zeros((out, n_in // 8), np.int64)
    for k in range(8):
        words |= biased[:, :, k] << (4 * k)
    return words.astype(np.uint32).view(np.int32)


def _random_w4(rng, out, n_in, group_size=GROUP_SIZE):
    q = rng.integers(-8, 8, size=(out, n_in), dtype=np.int8)
    scale = rng.uniform(0.001, 0.02,
                        size=(out, n_in // group_size)).astype(np.float32)
    scale = torch.tensor(scale).to(torch.bfloat16)
    dequant = q.astype(np.float32) * np.repeat(
        scale.float().numpy(), group_size, axis=1)
    tensors = {
        "weight_packed": torch.from_numpy(_pack(q)),
        "weight_scale": scale,
        "weight_shape": torch.tensor([out, n_in], dtype=torch.int64),
    }
    return tensors, dequant


def _load(layer, tensors, shard_id=None):
    for name, tensor in tensors.items():
        param = getattr(layer, name)
        if shard_id is None:
            param.weight_loader(param, tensor)
        else:
            param.weight_loader(param, tensor, shard_id)


def _rel_err(a, b):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _ref_moe_silu(x,
                  router_logits,
                  w_gate,
                  w_up,
                  w_down,
                  top_k,
                  renormalize=True):
    """Exact float32 reference for routed MoE with softmax + SiLU."""
    x = np.asarray(x, np.float32)
    logits = np.asarray(router_logits, np.float32)
    logits = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)
    out = np.zeros_like(x)
    for t in range(x.shape[0]):
        idx = np.argsort(-probs[t])[:top_k]
        w = probs[t, idx]
        if renormalize:
            w = w / w.sum()
        acc = np.zeros(x.shape[1], dtype=np.float32)
        for e, wt in zip(idx, w):
            g = x[t] @ w_gate[e].T
            u = x[t] @ w_up[e].T
            h = (g / (1.0 + np.exp(-g))) * u
            acc += wt * (h @ w_down[e].T)
        out[t] = acc
    return out


@pytest.fixture(scope="module")
def mesh():
    if not jax.devices():
        pytest.skip("No JAX devices available for mesh creation.")
    devices = np.array(jax.local_devices()[:1])
    device_mesh = devices.reshape((1, ) * len(MESH_AXIS_NAMES))
    with Mesh(device_mesh, axis_names=MESH_AXIS_NAMES) as m:
        yield m


@pytest.fixture
def rngs():
    return nnx.Rngs(42)


class TestW4A8Dispatch:

    @pytest.mark.parametrize("act_type", ["float", "int"])
    def test_linear_routes_to_w4a8(self, rngs, mesh, act_type):
        config = CompressedTensorsConfig(_w4a8_config(act_type=act_type))
        with jax.set_mesh(mesh):
            layer = JaxLinear(256,
                              128,
                              rngs,
                              use_bias=False,
                              quant_config=config,
                              prefix="mlp.down_proj")
        assert isinstance(layer.quant_method, W4A8LinearMethod)
        assert layer.quant_method.maybe_quantize_x is True
        assert not hasattr(layer, "weight")
        assert layer.weight_packed.shape == (128, 256 // 8)
        assert layer.weight_scale.shape == (128, 256 // GROUP_SIZE)

    def test_merged_routes_to_merged_w4a8(self, rngs, mesh):
        config = CompressedTensorsConfig(_w4a8_config())
        with jax.set_mesh(mesh):
            layer = JaxMergedColumnParallelLinear(256, [128, 128],
                                                  rngs,
                                                  use_bias=False,
                                                  quant_config=config,
                                                  prefix="mlp.gate_proj")
        assert isinstance(layer.quant_method, W4A8MergedLinearMethod)
        assert layer.quant_method.maybe_quantize_x is True

    @pytest.mark.parametrize("layer_cls", [JaxRoutedExperts, JaxMoE])
    def test_moe_routes_to_w4a8_fused_moe(self, layer_cls):
        config = CompressedTensorsConfig(_w4a8_config())
        method = config.get_quant_method(MagicMock(spec=layer_cls),
                                         prefix="model.layers.0.mlp.experts")
        assert isinstance(method, W4A8FusedMoEMethod)
        assert method.group_size == GROUP_SIZE

    def test_ignored_moe_is_unquantized(self):
        config = CompressedTensorsConfig(_w4a8_config(ignore=["re:.*experts"]))
        layer = MagicMock(spec=JaxRoutedExperts)
        layer.moe_backend = MoEBackend.GMM_TP
        method = config.get_quant_method(layer,
                                         prefix="model.layers.0.mlp.experts")
        assert isinstance(method, UnquantizedFusedMoEMethod)

    def test_ignored_linear_is_unquantized(self, rngs, mesh):
        config = CompressedTensorsConfig(
            _w4a8_config(ignore=["re:.*down_proj"]))
        with jax.set_mesh(mesh):
            layer = JaxLinear(256,
                              128,
                              rngs,
                              use_bias=False,
                              quant_config=config,
                              prefix="mlp.down_proj")
        assert isinstance(layer.quant_method, UnquantizedLinearMethod)

    def test_static_activation_is_rejected(self, rngs, mesh):
        cfg = _w4a8_config(act_dynamic=False)
        cfg["config_groups"]["group_0"]["input_activations"][
            "strategy"] = "tensor"
        config = CompressedTensorsConfig(cfg)
        with jax.set_mesh(mesh), pytest.raises(NotImplementedError):
            JaxLinear(256,
                      128,
                      rngs,
                      use_bias=False,
                      quant_config=config,
                      prefix="mlp.down_proj")

    def test_unsupported_format_is_rejected(self, rngs, mesh):
        cfg = _w4a8_config()
        cfg["format"] = "marlin-24"
        cfg["config_groups"]["group_0"]["format"] = "marlin-24"
        config = CompressedTensorsConfig(cfg)
        with jax.set_mesh(mesh), pytest.raises(NotImplementedError):
            JaxLinear(256,
                      128,
                      rngs,
                      use_bias=False,
                      quant_config=config,
                      prefix="mlp.down_proj")


class TestW4A8LinearForward:

    @pytest.mark.parametrize("strategy,group_size", [
        ("group", 32),
        ("group", 128),
        ("group", 256),
        ("channel", None),
    ])
    def test_linear_forward_matches_dequant(self, rngs, mesh, strategy,
                                            group_size):
        n_in, out = 512, 256
        config = CompressedTensorsConfig(
            _w4a8_config(group_size=group_size, strategy=strategy))
        rng = np.random.default_rng(10)
        tensors, dequant = _random_w4(rng, out, n_in, group_size or n_in)
        with jax.set_mesh(mesh):
            layer = JaxLinear(n_in,
                              out,
                              rngs,
                              use_bias=False,
                              quant_config=config,
                              prefix="mlp.down_proj")
            _load(layer, tensors)
            assert layer.quant_method.process_weights_after_loading(layer)
            assert layer.weight.dtype == jnp.int4
            assert layer.weight.shape == (n_in, out)
            n_groups = n_in // (group_size or n_in)
            assert layer.weight_scale.shape == (n_groups, 1, out)
            x = jnp.asarray(rng.standard_normal((16, n_in)),
                            dtype=jnp.bfloat16)
            y = layer(x)
        expected = np.asarray(x, np.float32) @ dequant.T
        assert y.shape == (16, out)
        assert not bool(jnp.isnan(y).any())
        # Dynamic 8-bit activation quantization introduces ~1.5% relative L2
        # error vs unquantized bf16 activations.
        assert _rel_err(y, expected) < 0.04

    def test_merged_linear_forward_matches_dequant(self, rngs, mesh):
        n_in, sizes = 512, [128, 256]
        config = CompressedTensorsConfig(_w4a8_config(group_size=128))
        rng = np.random.default_rng(11)
        shards = [_random_w4(rng, size, n_in, 128) for size in sizes]
        with jax.set_mesh(mesh):
            layer = JaxMergedColumnParallelLinear(n_in,
                                                  sizes,
                                                  rngs,
                                                  use_bias=False,
                                                  quant_config=config,
                                                  prefix="mlp.gate_proj")
            for shard_id in (1, 0):
                _load(layer, shards[shard_id][0], shard_id=shard_id)
            assert layer.quant_method.process_weights_after_loading(layer)
            x = jnp.asarray(rng.standard_normal((8, n_in)), dtype=jnp.bfloat16)
            y = layer(x)
        dequant = np.concatenate([d for _, d in shards], axis=0)
        expected = np.asarray(x, np.float32) @ dequant.T
        assert y.shape == (8, sum(sizes))
        assert not bool(jnp.isnan(y).any())
        assert _rel_err(y, expected) < 0.04


class _StubRoutedExperts(JaxRoutedExperts):

    def __init__(self, **kwargs):
        nnx.Module.__init__(self)
        for k, v in kwargs.items():
            setattr(self, k, v)


class TestW4A8FusedMoE:

    @staticmethod
    def _make_routed_experts(mesh,
                             *,
                             num_experts=4,
                             hidden_size=256,
                             intermediate_size=256,
                             top_k=2,
                             moe_backend=MoEBackend.GMM_TP):
        return _StubRoutedExperts(
            dtype=jnp.bfloat16,
            num_local_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_moe=intermediate_size,
            hidden_act="silu",
            activation="silu",
            mesh=mesh,
            top_k=top_k,
            num_experts_per_tok=top_k,
            scoring_func="softmax",
            renormalize=True,
            use_ep=moe_backend == MoEBackend.GMM_EP,
            moe_backend=moe_backend,
            activation_ffw_td=("data", None),
            prefix="model.layers.0.mlp.experts",
            enable_return_routed_experts=False,
            kernel_gating_EDF=nnx.Param(
                jnp.zeros((num_experts, hidden_size, intermediate_size),
                          dtype=jnp.bfloat16)),
            kernel_up_proj_EDF=nnx.Param(
                jnp.zeros((num_experts, hidden_size, intermediate_size),
                          dtype=jnp.bfloat16)),
            kernel_down_proj_EFD=nnx.Param(
                jnp.zeros((num_experts, intermediate_size, hidden_size),
                          dtype=jnp.bfloat16)),
        )

    @pytest.mark.parametrize("moe_backend",
                             [MoEBackend.GMM_TP, MoEBackend.GMM_EP])
    @pytest.mark.parametrize("group_size", [128, None])
    def test_moe_load_process_and_forward(self, rngs, mesh, moe_backend,
                                          group_size):
        E, D, F, top_k, T = 4, 256, 256, 2, 8
        rng = np.random.default_rng(20)
        layer = self._make_routed_experts(mesh,
                                          num_experts=E,
                                          hidden_size=D,
                                          intermediate_size=F,
                                          top_k=top_k,
                                          moe_backend=moe_backend)
        method = W4A8FusedMoEMethod(group_size)
        layer.quant_method = method
        method.create_weights_jax(layer, rngs=rngs)

        gs_13 = group_size or D
        gs_2 = group_size or F
        w_gate_ref, w_up_ref, w_down_ref = [], [], []
        checkpoint_items = []
        for e in range(E):
            g_t, g_d = _random_w4(rng, F, D, gs_13)
            u_t, u_d = _random_w4(rng, F, D, gs_13)
            d_t, d_d = _random_w4(rng, D, F, gs_2)
            w_gate_ref.append(g_d)
            w_up_ref.append(u_d)
            w_down_ref.append(d_d)
            for proj, tensors in (("gate_proj", g_t), ("up_proj", u_t),
                                  ("down_proj", d_t)):
                for suffix, tensor in tensors.items():
                    checkpoint_items.append((
                        f"{layer.prefix}.{e}.{proj}.{suffix}",
                        tensor,
                    ))

        # Partial load must wait for all experts.
        method.load_weights(layer=layer,
                            original_load_weights_fn=None,
                            weights=checkpoint_items[:3])
        assert not method.process_weights_after_loading(layer)

        # Load remaining tensors and process.
        loaded = method.load_weights(layer=layer,
                                     original_load_weights_fn=None,
                                     weights=checkpoint_items[3:])
        assert len(loaded) == 9
        assert method.process_weights_after_loading(layer)
        assert layer.kernel_gating_upproj_EDF[...].dtype == jnp.int4
        assert layer.kernel_down_proj_EFD[...].dtype == jnp.int4

        with jax.set_mesh(mesh):
            x = jnp.asarray(rng.standard_normal((T, D)), dtype=jnp.bfloat16)
            router_logits = jnp.asarray(rng.standard_normal((T, E)),
                                        dtype=jnp.bfloat16)
            y = method.apply_jax(layer, x, router_logits=router_logits)

        expected = _ref_moe_silu(x, router_logits, np.stack(w_gate_ref),
                                 np.stack(w_up_ref), np.stack(w_down_ref),
                                 top_k)
        assert y.shape == (T, D)
        assert not bool(jnp.isnan(y).any())
        assert _rel_err(y, expected) < 0.05

    def test_moe_rejects_float_packed_weights(self, rngs, mesh):
        layer = self._make_routed_experts(mesh)
        method = W4A8FusedMoEMethod(128)
        method.create_weights_jax(layer, rngs=rngs)
        with pytest.raises(TypeError, match="integer dtype"):
            method.load_weights(
                layer=layer,
                original_load_weights_fn=None,
                weights=[(f"{layer.prefix}.0.gate_proj.weight_packed",
                          torch.zeros((256, 32), dtype=torch.float32))])

    def test_moe_rejects_weight_shape_mismatch(self, rngs, mesh):
        layer = self._make_routed_experts(mesh)
        method = W4A8FusedMoEMethod(128)
        method.create_weights_jax(layer, rngs=rngs)
        with pytest.raises(ValueError, match="expected"):
            method.load_weights(
                layer=layer,
                original_load_weights_fn=None,
                weights=[(f"{layer.prefix}.0.gate_proj.weight_shape",
                          torch.tensor([128, 256], dtype=torch.int64))])
