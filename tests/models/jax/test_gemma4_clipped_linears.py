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
"""In-tree tests for Gemma-4 vision clipped-linears (PR #3355).

These replace the previously private R4 validation suite. They exercise the
serving-side clip-bound contract WITHOUT requiring a gated HF checkpoint:

  1. flag OFF is an exact no-op (clipped einsum == plain einsum)
  2. one HF-parity projection: clamp-in -> linear -> clamp-out matches a numpy oracle
  3. a finite, ordered bound set validates OK
  4. a missing (NaN-sentinel) bound -> validate hard-fails
  5. an Inf bound -> hard-fails
  6. a non-scalar bound -> hard-fails
  7. min > max (empty interval) -> hard-fails
  8. q and k carry DISTINCT bounds (not accidentally shared)
  9. the walker discovers EXACTLY num_blocks*7 modules; ZERO/partial -> hard-fail
 10. 448-bound accounting for a 16-block tower; audio (480 keys) is out of scope
 11. the real vision tower (attention + MLP layers) loads checkpoint-named bound
     tensors through Gemma4ForConditionalGeneration.load_weights, including as
     one pipeline-parallel rank that builds only its own encoder blocks
 12. a bound the checkpoint does not provide, left abstract by nnx.eval_shape
     (as in serving), fails with a ValueError naming it

Synthetic tiny modules — fast, no network, CPU-only.
"""
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from flax import nnx
from jax.sharding import Mesh

from tpu_inference.distributed.jax_parallel_state import GroupCoordinator
from tpu_inference.layers.jax import JaxModule
from tpu_inference.models.jax.gemma4_mm import (Gemma4ClippableEinsum,
                                                Gemma4ForConditionalGeneration,
                                                Gemma4VisionModel)


def _rngs():
    return nnx.Rngs(params=0)


def _set_bounds(m, imin, imax, omin, omax):
    m.input_min = nnx.Param(jnp.asarray(imin, dtype=jnp.float32))
    m.input_max = nnx.Param(jnp.asarray(imax, dtype=jnp.float32))
    m.output_min = nnx.Param(jnp.asarray(omin, dtype=jnp.float32))
    m.output_max = nnx.Param(jnp.asarray(omax, dtype=jnp.float32))


def _make_einsum(use_clipped):
    # y[t,o] = x[t,d] * W[d,o]
    return Gemma4ClippableEinsum("td,do->to", (4, 3),
                                 use_clipped_linears=use_clipped,
                                 rngs=_rngs())


@pytest.fixture(autouse=True)
def _pin_to_cpu():
    """Pin this module to CPU, as the module docstring already states.

    These are synthetic numeric unit tests, but CI runs the suite inside
    the TPU image, so without this JAX binds them to a real TPU. On the
    MXU a float32 einsum at nnx.Einsum's default ``precision=None`` runs
    at reduced (bfloat16-based) precision, which breaks the tight
    tolerances below against their exact numpy/jnp references.
    """
    with jax.default_device(jax.devices("cpu")[0]):
        yield


# ---------------------------------------------------------------------------
# 1. flag OFF exact no-op
# ---------------------------------------------------------------------------
def test_flag_off_is_exact_noop():
    m = _make_einsum(use_clipped=False)
    x = jnp.asarray(np.random.RandomState(0).randn(2, 4), dtype=jnp.float32)
    # OFF: no bound state is created and forward == plain einsum.
    assert not m.use_clipped_linears
    assert not hasattr(m, "input_min")
    y = m(x)
    W = m.weight.value
    expected = jnp.einsum("td,do->to", x, W)
    np.testing.assert_allclose(np.asarray(y),
                               np.asarray(expected),
                               rtol=1e-6,
                               atol=1e-6)
    # validate_clip_bounds is a no-op when off.
    m.validate_clip_bounds()


# ---------------------------------------------------------------------------
# 2. one HF-parity projection: clamp-in -> linear -> clamp-out
# ---------------------------------------------------------------------------
def test_clip_forward_matches_oracle():
    m = _make_einsum(use_clipped=True)
    _set_bounds(m, -0.5, 0.5, -1.0, 1.0)
    x = jnp.asarray(np.random.RandomState(1).randn(3, 4) * 3.0,
                    dtype=jnp.float32)
    y = m(x)
    W = np.asarray(m.weight.value)
    xin = np.clip(np.asarray(x), -0.5, 0.5)
    yout = np.clip(np.einsum("td,do->to", xin, W), -1.0, 1.0)
    np.testing.assert_allclose(np.asarray(y), yout, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. finite ordered bounds validate OK
# ---------------------------------------------------------------------------
def test_valid_bounds_pass():
    m = _make_einsum(use_clipped=True)
    _set_bounds(m, -2.0, 3.0, -1.0, 1.0)
    m.validate_clip_bounds()  # must not raise


# ---------------------------------------------------------------------------
# 4. missing (NaN-sentinel) bound -> fail
# ---------------------------------------------------------------------------
def test_nan_sentinel_bound_fails():
    m = _make_einsum(use_clipped=True)
    # Leave bounds at the NaN sentinel from __init__.
    with pytest.raises(ValueError, match="non-finite"):
        m.validate_clip_bounds()


# ---------------------------------------------------------------------------
# 5. Inf bound -> fail
# ---------------------------------------------------------------------------
def test_inf_bound_fails():
    m = _make_einsum(use_clipped=True)
    _set_bounds(m, -np.inf, 0.5, -1.0, 1.0)
    with pytest.raises(ValueError, match="non-finite"):
        m.validate_clip_bounds()


# ---------------------------------------------------------------------------
# 6. non-scalar bound -> fail
# ---------------------------------------------------------------------------
def test_non_scalar_bound_fails():
    m = _make_einsum(use_clipped=True)
    _set_bounds(m, -0.5, 0.5, -1.0, 1.0)
    m.input_min = nnx.Param(jnp.asarray([-0.5, -0.6], dtype=jnp.float32))
    with pytest.raises(ValueError, match="non-scalar"):
        m.validate_clip_bounds()


# ---------------------------------------------------------------------------
# 7. min > max (empty interval) -> fail
# ---------------------------------------------------------------------------
def test_input_min_gt_max_fails():
    m = _make_einsum(use_clipped=True)
    _set_bounds(m, 0.5, -0.5, -1.0, 1.0)
    with pytest.raises(ValueError, match="input_min.*>.*input_max"):
        m.validate_clip_bounds()


def test_output_min_gt_max_fails():
    m = _make_einsum(use_clipped=True)
    _set_bounds(m, -0.5, 0.5, 1.0, -1.0)
    with pytest.raises(ValueError, match="output_min.*>.*output_max"):
        m.validate_clip_bounds()


# ---------------------------------------------------------------------------
# 8. q and k carry DISTINCT bounds (not accidentally shared)
# ---------------------------------------------------------------------------
def test_q_k_bounds_are_distinct():
    q = _make_einsum(use_clipped=True)
    k = _make_einsum(use_clipped=True)
    _set_bounds(q, -0.5, 0.5, -1.0, 1.0)
    _set_bounds(k, -0.7, 0.9, -1.5, 1.5)
    # Distinct Param objects and distinct values.
    assert q.input_min is not k.input_min
    assert float(q.input_min.value) != float(k.input_min.value)
    assert float(q.output_max.value) != float(k.output_max.value)
    q.validate_clip_bounds()
    k.validate_clip_bounds()


# ---------------------------------------------------------------------------
# 9 + 10. Walker: discovers EXACTLY num_blocks*7; zero/partial -> fail; audio out of scope.
# We build a synthetic tower whose structure mirrors the real one enough for the
# nnx.iter_graph walk, then invoke the SAME validation logic used post-load.
# ---------------------------------------------------------------------------
class _FakeVisionConfig:

    def __init__(self, num_hidden_layers, use_clipped_linears=True):
        self.num_hidden_layers = num_hidden_layers
        self.use_clipped_linears = use_clipped_linears


class _FakeBlock(nnx.Module):
    """7 clipped projections: q,k,v,o + gate,up,down."""

    def __init__(self, finite=True):
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                   "up_proj", "down_proj"):
            e = _make_einsum(use_clipped=True)
            if finite:
                _set_bounds(e, -1.0, 1.0, -2.0, 2.0)
            setattr(self, nm, e)


class _FakeVisionTower(nnx.Module):

    def __init__(self, num_blocks, finite=True, use_clipped=True):
        # config carried as a non-data attribute (mirrors the real tower's vt.config).
        self.config = _FakeVisionConfig(num_blocks, use_clipped)
        # The real tower's make_layers() range; a single PP rank owns every block.
        self.start_layer, self.end_layer = 0, num_blocks
        # Store blocks as individual attributes (layers_0 .. layers_{n-1}) so the nnx pytree
        # accepts them as data submodules (a plain Python list of modules is rejected as a
        # static attribute by this flax nnx variant). nnx.iter_graph still traverses them.
        for i in range(num_blocks):
            setattr(self, f"layers_{i}", _FakeBlock(finite=finite))


class _FakeModel(nnx.Module):

    def __init__(self, vt):
        self.vision_tower = vt


class _Harness(nnx.Module):
    """Exposes the real _validate_vision_clip_bounds via composition."""

    def __init__(self,
                 num_blocks,
                 finite=True,
                 use_clipped=True,
                 vt_none=False):
        if vt_none:
            self.model = _FakeModel(None)
        else:
            self.model = _FakeModel(
                _FakeVisionTower(num_blocks, finite, use_clipped))

    # Bind the real method under test.
    from tpu_inference.models.jax.gemma4_mm import \
        Gemma4ForConditionalGeneration as _G
    _validate_vision_clip_bounds = _G._validate_vision_clip_bounds


def test_walker_counts_exactly_16x7_448():
    h = _Harness(num_blocks=16, finite=True)
    n = h._validate_vision_clip_bounds()
    assert n == 16 * 7  # 112 modules
    assert n * 4 == 448  # 448 scalar bounds


def test_walker_zero_modules_fails():
    # A tower with zero blocks -> expected_modules == 0 -> hard-fail (not a silent pass).
    h = _Harness(num_blocks=0, finite=True)
    with pytest.raises(ValueError,
                       match="positive expected clip-module count"):
        h._validate_vision_clip_bounds()


def test_walker_partial_bounds_fails():
    # 16 blocks but one bound left at the NaN sentinel -> validate_clip_bounds raises.
    h = _Harness(num_blocks=2, finite=True)
    # Corrupt one projection's bound back to NaN.
    h.model.vision_tower.layers_0.q_proj.input_min = nnx.Param(
        jnp.asarray(jnp.nan, dtype=jnp.float32))
    with pytest.raises(ValueError, match="non-finite"):
        h._validate_vision_clip_bounds()


def test_walker_vision_tower_none_fails():
    h = _Harness(num_blocks=1, vt_none=True)
    with pytest.raises(ValueError, match="vision_tower is None"):
        h._validate_vision_clip_bounds()


def test_walker_clipping_off_is_noop():
    # use_clipped_linears False on the config -> validation is a no-op (returns None).
    h = _Harness(num_blocks=16, finite=True, use_clipped=False)
    assert h._validate_vision_clip_bounds() is None


# ---------------------------------------------------------------------------
# 11. Real loading path: the real vision tower (Gemma4VisionFlashAttention +
# Gemma4VisionMLP) built with use_clipped_linears=True on a tiny config, fed
# checkpoint-named bound tensors through Gemma4ForConditionalGeneration's own
# load_weights (same WeightsMapper, skip list and JaxAutoWeightsLoader).
# ---------------------------------------------------------------------------
_CLIP_PROJS = (("self_attn", "q_proj"), ("self_attn", "k_proj"),
               ("self_attn", "v_proj"), ("self_attn", "o_proj"),
               ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj"))


def _bound(layer, proj_idx):
    # Distinct per (layer, projection), so a bound loaded into the wrong
    # module is caught.
    return float(10 * layer + proj_idx + 1)


def _checkpoint_clip_bounds(num_layers):
    for i in range(num_layers):
        for j, (block, proj) in enumerate(_CLIP_PROJS):
            key = f"model.vision_tower.encoder.layers.{i}.{block}.{proj}"
            v = _bound(i, j)
            yield f"{key}.input_min", torch.tensor(-v)
            yield f"{key}.input_max", torch.tensor(v)
            yield f"{key}.output_min", torch.tensor(-2 * v)
            yield f"{key}.output_max", torch.tensor(2 * v)


class _MmModelStub(JaxModule):

    def __init__(self, vision_tower):
        self.vision_tower = vision_tower


class _LoadHarness(JaxModule):
    """The real load_weights + validator over a real Gemma4VisionModel."""
    packed_modules_mapping = Gemma4ForConditionalGeneration.packed_modules_mapping
    load_weights = Gemma4ForConditionalGeneration.load_weights
    _validate_vision_clip_bounds = (
        Gemma4ForConditionalGeneration._validate_vision_clip_bounds)

    def __init__(self, vision_tower):
        self.model = _MmModelStub(vision_tower)


def _tiny_vision_config(num_layers):
    return SimpleNamespace(hidden_size=8,
                           num_attention_heads=2,
                           num_key_value_heads=2,
                           head_dim=4,
                           intermediate_size=16,
                           patch_size=2,
                           num_hidden_layers=num_layers,
                           use_clipped_linears=True)


def _cpu_mesh():
    return Mesh(
        np.array(jax.devices("cpu")[:1]).reshape((1, 1, 1, 1)),
        ("data", "attn_dp", "expert", "model"))


def _build_vision_tower(num_layers, pp_rank, pp_world_size, mesh):
    with patch("tpu_inference.layers.jax.pp_utils.get_pp_group",
               return_value=GroupCoordinator(pp_rank, pp_world_size)):
        return Gemma4VisionModel(_tiny_vision_config(num_layers), jnp.float32,
                                 nnx.Rngs(0), mesh)


@pytest.mark.parametrize("pp_rank,pp_world_size", [(0, 1), (0, 2), (1, 2)])
def test_load_weights_loads_vision_clip_bounds(pp_rank, pp_world_size):
    num_layers = 4
    mesh = _cpu_mesh()
    with jax.set_mesh(mesh):
        vt = _build_vision_tower(num_layers, pp_rank, pp_world_size, mesh)
        h = _LoadHarness(vt)
        # load_weights runs _validate_vision_clip_bounds itself after loading.
        h.load_weights(_checkpoint_clip_bounds(num_layers))
    owned = range(vt.start_layer, vt.end_layer)
    # Under PP each rank builds only its share of the blocks (the rest are
    # PPMissingLayer) and validates exactly those.
    assert len(owned) == num_layers // pp_world_size
    assert h._validate_vision_clip_bounds() == len(owned) * 7
    for i in owned:
        for j, (block, proj) in enumerate(_CLIP_PROJS):
            m = getattr(getattr(vt.layers[i], block), proj)
            v = _bound(i, j)
            assert float(m.input_min.get_value()) == -v
            assert float(m.input_max.get_value()) == v
            assert float(m.output_min.get_value()) == -2 * v
            assert float(m.output_max.get_value()) == 2 * v


# ---------------------------------------------------------------------------
# 12. Serving builds the model under nnx.eval_shape, so a bound the checkpoint
# does not provide is still an abstract jax.ShapeDtypeStruct (not the NaN
# sentinel) when it is validated.
# ---------------------------------------------------------------------------
def test_unloaded_abstract_bound_fails():
    m = nnx.eval_shape(lambda: _make_einsum(use_clipped=True))
    assert isinstance(m.input_min.get_value(), jax.ShapeDtypeStruct)
    with pytest.raises(ValueError, match="'input_min' was not loaded"):
        m.validate_clip_bounds()


def test_load_weights_missing_bound_under_eval_shape_fails():
    num_layers = 2
    missing = "model.vision_tower.encoder.layers.1.mlp.up_proj.output_max"
    mesh = _cpu_mesh()
    with jax.set_mesh(mesh):
        vt = nnx.eval_shape(
            lambda: _build_vision_tower(num_layers, 0, 1, mesh))
        h = _LoadHarness(vt)
        with pytest.raises(
                ValueError,
                match=r"layers\.1\.mlp\.up_proj.*'output_max' was not loaded"):
            h.load_weights((k, w)
                           for k, w in _checkpoint_clip_bounds(num_layers)
                           if k != missing)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
