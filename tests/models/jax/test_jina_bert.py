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
"""Tests for the JAX-native JinaBert embedding model.

Numerical parity is checked against the official ONNX export shipped in the
model repo (same weights, float32, no remote code) — cosine similarity of
per-token hidden states and mean-pooled embeddings must exceed 0.999.

NOTE: the HF `transformers` remote-code reference (jina-bert-implementation)
targets transformers 4.x and no longer loads under v5 (removed
transformers.onnx / pytorch_utils APIs, meta-device init), which is why the
ONNX export is used as the reference instead.
"""

import sys
import types
from unittest.mock import MagicMock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from flax import nnx
from flax.typing import PRNGKey
from jax.sharding import Mesh
from vllm.config import ModelConfig, set_current_vllm_config
from vllm.model_executor.model_loader import LoadConfig, get_model_loader

from tpu_inference.layers.common.attention_metadata import AttentionMetadata
from tpu_inference.models.common.pooling import (ClassifierHeadConfig,
                                                 classifier_logits_and_probs)
from tpu_inference.models.jax.jina_bert import (
    JinaBertForMaskedLM, JinaBertForSequenceClassification, get_alibi_slopes)

MODEL_ID = "jinaai/jina-embeddings-v2-small-en"


def _shim_transformers_onnx_module():
    """The jina remote-code *config* (configuration_bert.py) does
    `from transformers.onnx import OnnxConfig`; that module was removed in
    newer transformers. Provide an in-process stub (only referenced for ONNX
    export, never executed)."""
    import transformers
    try:
        import transformers.onnx  # noqa: F401
    except Exception:
        onnx_mod = types.ModuleType("transformers.onnx")

        class OnnxConfig:
            pass

        onnx_mod.OnnxConfig = OnnxConfig
        sys.modules["transformers.onnx"] = onnx_mod
        transformers.onnx = onnx_mod


class MockVllmConfig:
    """A mock VllmConfig sufficient for testing the JinaBert model."""

    def __init__(self, model: str):
        self.model_config = ModelConfig(model,
                                        runner="pooling",
                                        trust_remote_code=True)
        self.model_config.dtype = jnp.float32
        self.load_config = MagicMock()
        self.load_config.download_dir = None
        self.cache_config = MagicMock(cache_dtype="auto")
        self.quant_config = None
        self.parallel_config = None


@pytest.fixture(scope="module")
def mesh():
    if not jax.devices():
        pytest.skip("No JAX devices available for mesh creation.")
    devices = np.array(jax.local_devices()[:1])
    device_mesh = devices.reshape((1, 1, 1, 1))
    m = Mesh(device_mesh, axis_names=('data', 'attn_dp', 'expert', 'model'))
    with jax.set_mesh(m):
        yield m


@pytest.fixture
def rng() -> PRNGKey:
    return jax.random.PRNGKey(42)


@pytest.fixture(scope="module")
def mock_vllm_config():
    _shim_transformers_onnx_module()
    # Register the arch with vLLM's registry first (normally done by the
    # vllm.general_plugins entrypoint).
    from tpu_inference.models.vllm.experimental import register_models
    register_models()
    try:
        return MockVllmConfig(MODEL_ID)
    except Exception as e:  # e.g. no network to fetch the HF config
        pytest.skip(f"Could not build ModelConfig for {MODEL_ID}: {e}")


def _make_attention_metadata(seq_lens_list):
    total = int(sum(seq_lens_list))
    positions = jnp.concatenate(
        [jnp.arange(n, dtype=jnp.int32) for n in seq_lens_list])
    seq_lens = jnp.array(seq_lens_list, dtype=jnp.int32)
    query_start_loc = jnp.array(np.cumsum([0] + list(seq_lens_list)),
                                dtype=jnp.int32)
    return AttentionMetadata(
        input_positions=positions,
        block_tables=jnp.zeros((len(seq_lens_list), ), dtype=jnp.int32),
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        request_distribution=jnp.array([0, 0, len(seq_lens_list)],
                                       dtype=jnp.int32),
    ), total


def test_alibi_slopes_reference():
    """Slopes must match the reference 2^(-8i/n) geometric sequence."""
    slopes = get_alibi_slopes(8)
    expected = [2**(-i) for i in range(1, 9)]
    np.testing.assert_allclose(slopes, expected, rtol=1e-12)
    # Non-power-of-2 head counts follow the interleaving rule.
    assert len(get_alibi_slopes(12)) == 12


def test_sequence_classification_load_weights_and_classifier_params(rng, mesh):
    """JinaBertForSequenceClassification keeps classifier weights in float32
    even when the encoder dtype is bfloat16, and exposes (hidden, num_labels)
    and (num_labels,) arrays from classifier_params()."""
    hidden_size = 32
    num_labels = 3
    hf_config = types.SimpleNamespace(
        vocab_size=64,
        hidden_size=hidden_size,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        type_vocab_size=2,
        layer_norm_eps=1e-12,
        num_labels=num_labels,
    )
    cfg = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_config=hf_config,
            dtype=jnp.bfloat16,
            max_model_len=128,
        ),
        scheduler_config=types.SimpleNamespace(max_num_batched_tokens=128),
        quant_config=None,
    )

    with jax.set_mesh(mesh):
        model = JinaBertForSequenceClassification(cfg, rng, mesh)

    assert model.num_labels == num_labels
    assert model.supports_device_classifier is True

    # Distinct non-symmetric values so transpose or label-swap bugs surface.
    weight_hf = torch.arange(num_labels * hidden_size, dtype=torch.float32
                             ).reshape(num_labels, hidden_size) * 0.01 - 0.5
    bias_hf = torch.tensor([0.15, -0.42, 0.87], dtype=torch.float32)

    loaded = model.load_weights([
        ("classifier.weight", weight_hf.to(torch.float16)),
        ("classifier.bias", bias_hf.to(torch.float16)),
        # Ignored MLM / pooler tensors must be skipped cleanly.
        ("cls.predictions.bias", torch.zeros(64)),
        ("pooler.dense.bias", torch.zeros(hidden_size)),
    ])
    assert "classifier.weight" in loaded
    assert "classifier.bias" in loaded

    kernel, bias = model.classifier_params()
    assert kernel.dtype == jnp.float32
    assert bias.dtype == jnp.float32
    assert kernel.shape == (hidden_size, num_labels)
    assert bias.shape == (num_labels, )
    # Verify classifier.* bypassed the encoder's bfloat16 cast (float16->float32
    # preserves exact fp16 precision rather than rounding to bf16's 7-bit mantissa).
    np.testing.assert_allclose(np.asarray(kernel),
                               weight_hf.to(torch.float16).float().numpy().T,
                               rtol=0,
                               atol=1e-6)
    np.testing.assert_allclose(np.asarray(bias),
                               bias_hf.to(torch.float16).float().numpy(),
                               rtol=0,
                               atol=1e-6)


def _make_tiny_seq_cls_cfg(dtype=jnp.bfloat16, **hf_overrides):
    hf_fields = dict(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        type_vocab_size=2,
        layer_norm_eps=1e-12,
        num_labels=3,
    )
    hf_fields.update(hf_overrides)
    return types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(**hf_fields),
            dtype=dtype,
            max_model_len=128,
        ),
        scheduler_config=types.SimpleNamespace(max_num_batched_tokens=128),
        quant_config=None,
    )


def _distinct_hf_weight(out_features: int,
                        in_features: int,
                        offset: float = 0.0) -> torch.Tensor:
    """Strictly non-symmetric [out, in] matrix so square transpose bugs fail."""
    rows = torch.arange(out_features, dtype=torch.float32)[:, None]
    cols = torch.arange(in_features, dtype=torch.float32)[None, :]
    return rows * 0.031 - cols * 0.017 + offset


def test_sequence_classification_mlp_load_weights_and_float32_retention(
        rng, mesh):
    """MLP head with cls_hidden_dims=[32, 16] transposes both square (32x32)
    and rectangular weights from HF [out, in] to JAX [in, out] and retains
    float32 precision for all classifier_* weights under a bfloat16 encoder."""
    cfg = _make_tiny_seq_cls_cfg(dtype=jnp.bfloat16, cls_hidden_dims=[32, 16])
    with jax.set_mesh(mesh):
        model = JinaBertForSequenceClassification(cfg, rng, mesh)

    w0_hf = _distinct_hf_weight(32, 32, offset=0.11).to(torch.float16)
    b0_hf = (torch.arange(32, dtype=torch.float32) * 0.013 - 0.2).to(
        torch.float16)
    nw0_hf = (1.0 + torch.arange(32, dtype=torch.float32) * 0.007).to(
        torch.float16)
    nb0_hf = (torch.arange(32, dtype=torch.float32) * -0.009 + 0.05).to(
        torch.float16)

    w1_hf = _distinct_hf_weight(16, 32, offset=-0.19).to(torch.float16)
    b1_hf = (torch.arange(16, dtype=torch.float32) * 0.021 - 0.1).to(
        torch.float16)
    nw1_hf = (1.0 - torch.arange(16, dtype=torch.float32) * 0.011).to(
        torch.float16)
    nb1_hf = (torch.arange(16, dtype=torch.float32) * 0.015 - 0.07).to(
        torch.float16)

    clf_w_hf = _distinct_hf_weight(3, 16, offset=0.27).to(torch.float16)
    clf_b_hf = torch.tensor([0.13, -0.37, 0.71],
                            dtype=torch.float32).to(torch.float16)
    enc_ln_b = torch.linspace(-0.5, 0.5, 32, dtype=torch.float32)

    loaded = model.load_weights([
        ("embeddings.LayerNorm.bias", enc_ln_b),
        ("classifier_hidden.0.linear.weight", w0_hf),
        ("classifier_hidden.0.linear.bias", b0_hf),
        ("classifier_hidden.0.layer_norm.weight", nw0_hf),
        ("classifier_hidden.0.layer_norm.bias", nb0_hf),
        ("classifier_hidden.1.linear.weight", w1_hf),
        ("classifier_hidden.1.linear.bias", b1_hf),
        ("classifier_hidden.1.layer_norm.weight", nw1_hf),
        ("classifier_hidden.1.layer_norm.bias", nb1_hf),
        ("classifier.weight", clf_w_hf),
        ("classifier.bias", clf_b_hf),
    ])
    for key in (
            "classifier_hidden.0.linear.weight",
            "classifier_hidden.0.linear.bias",
            "classifier_hidden.0.layer_norm.weight",
            "classifier_hidden.0.layer_norm.bias",
            "classifier_hidden.1.linear.weight",
            "classifier_hidden.1.linear.bias",
            "classifier_hidden.1.layer_norm.weight",
            "classifier_hidden.1.layer_norm.bias",
            "classifier.weight",
            "classifier.bias",
    ):
        assert key in loaded

    # Encoder parameter follows bfloat16 dtype; classifier head stays float32.
    assert model.model.embeddings.LayerNorm.bias[...].dtype == jnp.bfloat16

    head_params = model.classifier_head_params()
    head_config = model.classifier_head_config()
    assert head_config.activation == "relu"
    assert head_config.layer_norm_eps == 1e-5
    assert head_config.use_residual is False
    assert head_params.residual_proj is None
    assert len(head_params.hidden_stages) == 2

    s0, s1 = head_params.hidden_stages
    assert s0.weight.shape == (32, 32) and s0.weight.dtype == jnp.float32
    assert s0.bias.dtype == jnp.float32
    assert s0.norm_weight is not None and s0.norm_weight.dtype == jnp.float32
    assert s0.norm_bias is not None and s0.norm_bias.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(s0.weight),
                               w0_hf.float().numpy().T,
                               rtol=0,
                               atol=1e-6)
    # Square matrix must actually be transposed (not left in HF [out, in]).
    assert not np.allclose(np.asarray(s0.weight), w0_hf.float().numpy())
    np.testing.assert_allclose(np.asarray(s0.bias),
                               b0_hf.float().numpy(),
                               rtol=0,
                               atol=1e-6)
    np.testing.assert_allclose(np.asarray(s0.norm_weight),
                               nw0_hf.float().numpy(),
                               rtol=0,
                               atol=1e-6)
    np.testing.assert_allclose(np.asarray(s0.norm_bias),
                               nb0_hf.float().numpy(),
                               rtol=0,
                               atol=1e-6)

    assert s1.weight.shape == (32, 16) and s1.weight.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(s1.weight),
                               w1_hf.float().numpy().T,
                               rtol=0,
                               atol=1e-6)
    np.testing.assert_allclose(np.asarray(s1.bias),
                               b1_hf.float().numpy(),
                               rtol=0,
                               atol=1e-6)
    np.testing.assert_allclose(np.asarray(s1.norm_weight),
                               nw1_hf.float().numpy(),
                               rtol=0,
                               atol=1e-6)
    np.testing.assert_allclose(np.asarray(s1.norm_bias),
                               nb1_hf.float().numpy(),
                               rtol=0,
                               atol=1e-6)

    assert head_params.kernel.shape == (16, 3)
    assert head_params.kernel.dtype == jnp.float32
    assert head_params.bias.shape == (3, )
    assert head_params.bias.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(head_params.kernel),
                               clf_w_hf.float().numpy().T,
                               rtol=0,
                               atol=1e-6)
    np.testing.assert_allclose(np.asarray(head_params.bias),
                               clf_b_hf.float().numpy(),
                               rtol=0,
                               atol=1e-6)


def test_sequence_classification_mlp_no_layer_norm_tanh(rng, mesh):
    """classifier_use_layer_norm=False omits LayerNorm and sets tanh config."""
    cfg = _make_tiny_seq_cls_cfg(
        cls_hidden_dims=[24],
        classifier_use_layer_norm=False,
        classifier_activation="tanh",
        num_labels=2,
    )
    with jax.set_mesh(mesh):
        model = JinaBertForSequenceClassification(cfg, rng, mesh)

    assert len(model.classifier_hidden) == 1
    assert model.classifier_hidden[0].layer_norm is None

    w0_hf = _distinct_hf_weight(24, 32, offset=0.05)
    b0_hf = torch.linspace(-0.2, 0.2, 24, dtype=torch.float32)
    clf_w_hf = _distinct_hf_weight(2, 24, offset=-0.1)
    clf_b_hf = torch.tensor([0.3, -0.4], dtype=torch.float32)

    loaded = model.load_weights([
        ("classifier_hidden.0.linear.weight", w0_hf),
        ("classifier_hidden.0.linear.bias", b0_hf),
        ("classifier.weight", clf_w_hf),
        ("classifier.bias", clf_b_hf),
    ])
    assert "classifier_hidden.0.linear.weight" in loaded
    assert "classifier.weight" in loaded

    head_params = model.classifier_head_params()
    head_config = model.classifier_head_config()
    assert head_config.activation == "tanh"
    assert head_config.use_residual is False
    assert len(head_params.hidden_stages) == 1
    stage = head_params.hidden_stages[0]
    assert stage.norm_weight is None and stage.norm_bias is None
    np.testing.assert_allclose(np.asarray(stage.weight),
                               w0_hf.numpy().T,
                               rtol=0,
                               atol=1e-6)


def test_sequence_classification_mlp_residual_projected_and_identity(
        rng, mesh):
    """use_residual=True creates classifier_residual_proj iff final hidden dim
    differs from hidden_size, keeps it in float32, and ignores residual when
    cls_hidden_dims is empty."""
    # Projected residual: 32 -> [32, 16].
    cfg_proj = _make_tiny_seq_cls_cfg(
        dtype=jnp.bfloat16,
        cls_hidden_dims=[32, 16],
        classifier_use_residual=True,
    )
    with jax.set_mesh(mesh):
        model_proj = JinaBertForSequenceClassification(cfg_proj, rng, mesh)

    assert model_proj.classifier_residual_proj is not None
    res_w_hf = _distinct_hf_weight(16, 32, offset=0.23).to(torch.float16)
    res_b_hf = (torch.arange(16, dtype=torch.float32) * 0.019 - 0.15).to(
        torch.float16)
    loaded = model_proj.load_weights([
        ("classifier_residual_proj.weight", res_w_hf),
        ("classifier_residual_proj.bias", res_b_hf),
    ])
    assert "classifier_residual_proj.weight" in loaded
    assert "classifier_residual_proj.bias" in loaded

    params_proj = model_proj.classifier_head_params()
    cfg_out_proj = model_proj.classifier_head_config()
    assert cfg_out_proj.use_residual is True
    assert params_proj.residual_proj is not None
    assert params_proj.residual_proj.weight.shape == (32, 16)
    assert params_proj.residual_proj.weight.dtype == jnp.float32
    assert params_proj.residual_proj.bias.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(params_proj.residual_proj.weight),
                               res_w_hf.float().numpy().T,
                               rtol=0,
                               atol=1e-6)
    np.testing.assert_allclose(np.asarray(params_proj.residual_proj.bias),
                               res_b_hf.float().numpy(),
                               rtol=0,
                               atol=1e-6)

    # Identity residual: 32 -> [16, 32] (input dim == last hidden dim).
    cfg_ident = _make_tiny_seq_cls_cfg(
        cls_hidden_dims=[16, 32],
        classifier_use_residual=True,
    )
    with jax.set_mesh(mesh):
        model_ident = JinaBertForSequenceClassification(cfg_ident, rng, mesh)
    assert model_ident.classifier_residual_proj is None
    assert model_ident.classifier_head_params().residual_proj is None
    assert model_ident.classifier_head_config().use_residual is True

    # Empty cls_hidden_dims ignores classifier_use_residual=True.
    cfg_empty = _make_tiny_seq_cls_cfg(
        cls_hidden_dims=[],
        classifier_use_residual=True,
    )
    with jax.set_mesh(mesh):
        model_empty = JinaBertForSequenceClassification(cfg_empty, rng, mesh)
    assert model_empty.classifier_residual_proj is None
    assert model_empty.classifier_head_config().use_residual is False


@pytest.mark.parametrize("hf_overrides", [
    {
        "cls_hidden_dims": [True]
    },
    {
        "cls_hidden_dims": [False]
    },
    {
        "cls_hidden_dims": [0]
    },
    {
        "cls_hidden_dims": [-16]
    },
    {
        "cls_hidden_dims": [16.5]
    },
    {
        "cls_hidden_dims": "32"
    },
    {
        "cls_hidden_dims": bytearray(b"32")
    },
    {
        "cls_hidden_dims": 32
    },
    {
        "cls_hidden_dims": [16],
        "classifier_layer_norm_eps": 0.0
    },
    {
        "cls_hidden_dims": [16],
        "classifier_layer_norm_eps": -1e-5
    },
    {
        "cls_hidden_dims": [16],
        "classifier_layer_norm_eps": float("nan")
    },
    {
        "cls_hidden_dims": [16],
        "classifier_layer_norm_eps": True
    },
    {
        "cls_hidden_dims": [16],
        "classifier_activation": "invalid_act"
    },
    {
        "cls_hidden_dims": [16],
        "classifier_use_layer_norm": "yes"
    },
    {
        "cls_hidden_dims": [16],
        "classifier_use_residual": 1
    },
])
def test_sequence_classification_mlp_config_validation_errors(
        rng, mesh, hf_overrides):
    """Invalid MLP classifier config attributes raise ValueError at init."""
    cfg = _make_tiny_seq_cls_cfg(**hf_overrides)
    with jax.set_mesh(mesh), pytest.raises(ValueError):
        JinaBertForSequenceClassification(cfg, rng, mesh)


@pytest.mark.parametrize(
    "hf_overrides",
    [
        # Multi-layer MLP with non-default layer_norm_eps=1e-1.
        {
            "cls_hidden_dims": [32, 16],
            "classifier_layer_norm_eps": 1e-1
        },
        # No-LayerNorm + tanh.
        {
            "cls_hidden_dims": [24],
            "classifier_use_layer_norm": False,
            "classifier_activation": "tanh"
        },
        # Residual MLP with linear projection (32 -> 16).
        {
            "cls_hidden_dims": [32, 16],
            "classifier_use_residual": True
        },
        # Residual MLP with identity skip (32 -> 32).
        {
            "cls_hidden_dims": [16, 32],
            "classifier_use_residual": True
        },
        # Default single-linear head (empty JaxModuleList).
        {},
    ],
)
def test_sequence_classification_nnx_eval_shape_split_merge_jit(
        rng, mesh, hf_overrides):
    """Verify full NNX lifecycle (`nnx.eval_shape` -> `load_weights` ->
    `nnx.split` -> `nnx.merge` inside `@jax.jit`) for MLP, no-LN, residual,
    and single-linear classification heads."""
    hidden_size = 32
    num_labels = 3
    cfg = _make_tiny_seq_cls_cfg(dtype=jnp.bfloat16, **hf_overrides)
    dims = list(hf_overrides.get("cls_hidden_dims", ()))
    use_ln = hf_overrides.get("classifier_use_layer_norm", True)
    use_residual = hf_overrides.get("classifier_use_residual", False)

    head_weights = []
    prev_dim = hidden_size
    for idx, dim in enumerate(dims):
        head_weights.append(
            (f"classifier_hidden.{idx}.linear.weight",
             _distinct_hf_weight(dim, prev_dim,
                                 offset=0.07 * (idx + 1)).to(torch.float16)))
        head_weights.append(
            (f"classifier_hidden.{idx}.linear.bias",
             (torch.arange(dim, dtype=torch.float32) * 0.013 - 0.15).to(
                 torch.float16)))
        if use_ln:
            head_weights.append(
                (f"classifier_hidden.{idx}.layer_norm.weight",
                 (1.0 + torch.arange(dim, dtype=torch.float32) * 0.011).to(
                     torch.float16)))
            head_weights.append(
                (f"classifier_hidden.{idx}.layer_norm.bias",
                 (torch.arange(dim, dtype=torch.float32) * -0.009 + 0.04).to(
                     torch.float16)))
        prev_dim = dim

    if use_residual and dims and prev_dim != hidden_size:
        head_weights.append(
            ("classifier_residual_proj.weight",
             _distinct_hf_weight(prev_dim, hidden_size,
                                 offset=0.19).to(torch.float16)))
        head_weights.append(
            ("classifier_residual_proj.bias",
             (torch.arange(prev_dim, dtype=torch.float32) * 0.017 - 0.12).to(
                 torch.float16)))

    head_weights.append(
        ("classifier.weight",
         _distinct_hf_weight(num_labels, prev_dim,
                             offset=-0.13).to(torch.float16)))
    head_weights.append(
        ("classifier.bias",
         torch.tensor([0.14, -0.31, 0.52],
                      dtype=torch.float32).to(torch.float16)))

    with jax.set_mesh(mesh):
        model = nnx.eval_shape(
            lambda: JinaBertForSequenceClassification(cfg, rng, mesh),
            graph_updates=False,
        )
        loaded = model.load_weights(head_weights)

    for key, _ in head_weights:
        assert key in loaded

    eager_params = model.classifier_head_params()
    eager_cfg = model.classifier_head_config()
    # All classifier head leaves must be materialized concrete arrays.
    for leaf in jax.tree_util.tree_leaves(eager_params):
        assert not isinstance(leaf, jax.ShapeDtypeStruct)
        assert leaf.dtype == jnp.float32

    if "classifier_layer_norm_eps" in hf_overrides:
        assert eager_cfg.layer_norm_eps == hf_overrides[
            "classifier_layer_norm_eps"]
        assert model.classifier_hidden[0].layer_norm.epsilon == hf_overrides[
            "classifier_layer_norm_eps"]

    graphdef, state = nnx.split(model)
    # Materialize remaining unloaded encoder ShapeDtypeStruct leaves before JIT.
    state = jax.tree_util.tree_map(
        lambda x: jnp.zeros(x.shape, dtype=x.dtype)
        if isinstance(x, jax.ShapeDtypeStruct) else x,
        state,
    )
    state_leaves, state_treedef = jax.tree_util.tree_flatten(state)

    @jax.jit
    def _run_jitted_head(leaves, means_in):
        st = jax.tree_util.tree_unflatten(state_treedef, leaves)
        merged = nnx.merge(graphdef, st)
        params = merged.classifier_head_params()
        cfg_out = merged.classifier_head_config()
        return classifier_logits_and_probs(
            means_in,
            params.kernel,
            params.bias,
            hidden_stages=params.hidden_stages,
            head_config=cfg_out,
            residual_proj=params.residual_proj,
        )

    means_np = np.random.default_rng(73).standard_normal(
        (3, hidden_size)).astype(np.float32) * 0.25
    means = jnp.asarray(means_np)
    logits_jit, probs_jit = _run_jitted_head(tuple(state_leaves), means)
    logits_eager, probs_eager = classifier_logits_and_probs(
        means,
        eager_params.kernel,
        eager_params.bias,
        hidden_stages=eager_params.hidden_stages,
        head_config=eager_cfg,
        residual_proj=eager_params.residual_proj,
    )
    np.testing.assert_allclose(np.asarray(logits_jit),
                               np.asarray(logits_eager),
                               rtol=1e-6,
                               atol=1e-6)
    np.testing.assert_allclose(np.asarray(probs_jit),
                               np.asarray(probs_eager),
                               rtol=1e-6,
                               atol=1e-6)

    if hf_overrides.get("classifier_layer_norm_eps") == 1e-1:
        default_eps_cfg = ClassifierHeadConfig(
            activation=eager_cfg.activation,
            layer_norm_eps=1e-5,
            use_residual=eager_cfg.use_residual,
        )
        logits_default_eps, _ = classifier_logits_and_probs(
            means,
            eager_params.kernel,
            eager_params.bias,
            hidden_stages=eager_params.hidden_stages,
            head_config=default_eps_cfg,
            residual_proj=eager_params.residual_proj,
        )
        assert not np.allclose(np.asarray(logits_jit),
                               np.asarray(logits_default_eps),
                               rtol=1e-3,
                               atol=1e-3)


class TestJinaBert:

    def test_model_init(self, mock_vllm_config, rng, mesh):
        with jax.set_mesh(mesh):
            model = JinaBertForMaskedLM(mock_vllm_config, rng, mesh)

        hf_config = mock_vllm_config.model_config.hf_config
        layers = model.model.encoder.layer
        assert len(layers) == hf_config.num_hidden_layers

        attn = getattr(layers[0].attention, "self")
        assert attn.num_heads == hf_config.num_attention_heads
        assert attn.head_dim == hf_config.hidden_size // \
            hf_config.num_attention_heads
        assert attn.query.weight.shape == (hf_config.hidden_size,
                                           attn.num_heads, attn.head_dim)
        assert attn.query.bias.shape == (attn.num_heads, attn.head_dim)

        mlp = layers[0].mlp
        assert mlp.gated_layers.weight.shape == (hf_config.hidden_size, 2 *
                                                 hf_config.intermediate_size)
        assert mlp.wo.weight.shape == (hf_config.intermediate_size,
                                       hf_config.hidden_size)
        emb = model.model.embeddings
        assert emb.word_embeddings.weight.shape == (hf_config.vocab_size,
                                                    hf_config.hidden_size)

    def test_forward_and_onnx_parity(self, mock_vllm_config, rng, mesh):
        ort = pytest.importorskip("onnxruntime")
        transformers = pytest.importorskip("transformers")

        # --- Reference: official ONNX export from the model repo (fp32) ---
        try:
            from huggingface_hub import hf_hub_download
            tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_ID)
            onnx_path = hf_hub_download(MODEL_ID, "model.onnx")
        except Exception as e:
            pytest.skip(f"Could not download tokenizer/ONNX reference: {e}")

        sess = ort.InferenceSession(onnx_path,
                                    providers=["CPUExecutionProvider"])
        input_names = {i.name for i in sess.get_inputs()}

        sentences = [
            "How is the weather today?",
            "Jina embeddings run on TPU v6e with vLLM.",
        ]
        encoded = [tokenizer(s, return_tensors="np") for s in sentences]
        ref_hidden = []
        for e in encoded:
            feed = {
                name: e[name].astype(np.int64)
                for name in input_names if name in e
            }
            assert "input_ids" in feed, f"unexpected ONNX inputs {input_names}"
            # last_hidden_state: [1, T, hidden]
            ref_hidden.append(sess.run(None, feed)[0][0].astype(np.float32))

        # --- JAX model, same tokens as one concatenated ragged batch ---
        with jax.set_mesh(mesh):
            model = JinaBertForMaskedLM(mock_vllm_config, rng, mesh)
        with jax.set_mesh(mesh), set_current_vllm_config(mock_vllm_config):
            loader = get_model_loader(LoadConfig(load_format="hf"))
            loader.load_weights(model, mock_vllm_config.model_config)

        seq_lens = [int(e["input_ids"].shape[1]) for e in encoded]
        input_ids = jnp.array(np.concatenate(
            [e["input_ids"][0] for e in encoded]),
                              dtype=jnp.int32)
        metadata, total = _make_attention_metadata(seq_lens)

        kv_caches, hidden, aux, _ = model(kv_caches=[],
                                          input_ids=input_ids,
                                          attention_metadata=metadata)
        assert hidden.shape == (
            total, mock_vllm_config.model_config.hf_config.hidden_size)
        assert kv_caches == []
        assert aux == []

        hidden = np.asarray(hidden, dtype=np.float32)
        offset = 0
        for ref, n in zip(ref_hidden, seq_lens):
            got = hidden[offset:offset + n]
            offset += n
            # Per-token cosine similarity.
            cos = np.sum(ref * got, axis=-1) / (np.linalg.norm(ref, axis=-1) *
                                                np.linalg.norm(got, axis=-1))
            assert cos.min() > 0.999, f"per-token cosine too low: {cos.min()}"
            # Mean-pooled embedding cosine similarity.
            ref_emb = ref.mean(axis=0)
            got_emb = got.mean(axis=0)
            emb_cos = np.dot(ref_emb, got_emb) / (np.linalg.norm(ref_emb) *
                                                  np.linalg.norm(got_emb))
            assert emb_cos > 0.999, f"pooled cosine too low: {emb_cos}"
