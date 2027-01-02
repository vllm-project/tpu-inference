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
"""Device sequence classification (mean pool + linear head + activation) vs
vLLM's CPU classify pooler. Runs anywhere (CPU is fine)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from vllm.model_executor.layers.pooler.activations import PoolerClassify
from vllm.model_executor.layers.pooler.seqwise.heads import \
    ClassifierPoolerHead
from vllm.model_executor.layers.pooler.seqwise.methods import MeanPool
from vllm.model_executor.layers.pooler.seqwise.poolers import SequencePooler
from vllm.model_executor.layers.pooler.special import DispatchPooler
from vllm.pooling_params import PoolingParams
from vllm.v1.pool.metadata import PoolingMetadata, PoolingStates

from tpu_inference.models.common.pooling import (
    FUSED_CLASSIFY_MAX_REQS, ClassifierHeadConfig, ClassifierHeadParams,
    ClassifierHiddenStage, ClassifierResidualProj, DeviceSeqClassifier,
    classifier_logits_and_probs, classify_from_seq_lens, pool_on_host)

HIDDEN = 64
LABELS = 2


def _head(seed=1, num_labels=LABELS):
    rng = np.random.default_rng(seed)
    kernel = rng.standard_normal((HIDDEN, num_labels)).astype(np.float32) * 0.3
    bias = rng.standard_normal((num_labels, )).astype(np.float32)
    lin = torch.nn.Linear(HIDDEN, num_labels)
    with torch.no_grad():
        lin.weight.copy_(torch.from_numpy(kernel.T.copy()))
        lin.bias.copy_(torch.from_numpy(bias))
    return jnp.asarray(kernel), jnp.asarray(bias), lin


def _cpu_pooler(lin):
    head = ClassifierPoolerHead(classifier=lin,
                                head_dtype=torch.float32,
                                activation=PoolerClassify())
    return DispatchPooler({"classify": SequencePooler(MeanPool(), head)})


def _metadata(prompt_lens, use_activation=None, tasks=None):
    if not isinstance(use_activation, list):
        use_activation = [use_activation] * len(prompt_lens)
    tasks = tasks or ["classify"] * len(prompt_lens)
    params = [
        PoolingParams(task=t, use_activation=a)
        for t, a in zip(tasks, use_activation)
    ]
    return PoolingMetadata(
        prompt_lens=torch.from_numpy(np.array(prompt_lens, np.int32)),
        prompt_token_ids=None,
        prompt_token_ids_cpu=None,
        pooling_params=params,
        pooling_states=[PoolingStates() for _ in prompt_lens])


def _step(lens, num_tokens, seed=0):
    rng = np.random.default_rng(seed)
    hidden = rng.standard_normal((num_tokens, HIDDEN)).astype(np.float32)
    hidden[sum(lens):] = np.nan  # Padding rows: unspecified contents.
    return jnp.asarray(hidden), np.array(lens, np.int32)


@pytest.fixture(scope="module")
def mesh():
    return Mesh(np.array(jax.devices()[:1]), ("x", ))


CASES = [([5], 16), ([1024], 1024), ([1000, 1000], 2048), ([7, 1, 30, 2], 64)]


@pytest.mark.parametrize("lens,num_tokens", CASES)
@pytest.mark.parametrize("use_activation", [None, True, False, "mixed"])
def test_device_classifier_matches_cpu_pooler(mesh, lens, num_tokens,
                                              use_activation):
    kernel, bias, lin = _head()
    act = ([i % 2 == 0 for i in range(len(lens))]
           if use_activation == "mixed" else use_activation)
    hidden, nst = _step(lens, num_tokens)
    want = pool_on_host(_cpu_pooler(lin), hidden, _metadata(lens, act), nst,
                        nst)
    clf = DeviceSeqClassifier.maybe_create(kernel, bias, mesh, 256)
    got = clf(hidden, _metadata(lens, act), nst)
    assert got is not None and len(got) == len(want)
    for g, w in zip(got, want):
        assert g.shape == (LABELS, ) and g.dtype == torch.float32
        torch.testing.assert_close(g, w.float(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("lens,num_tokens", CASES)
def test_fused_outputs_match_standalone(mesh, lens, num_tokens):
    kernel, bias, lin = _head()
    hidden, nst = _step(lens, num_tokens)
    seq_lens = jnp.asarray(np.pad(nst, (0, 32 - len(nst))))
    aux = classify_from_seq_lens(hidden, seq_lens, kernel, bias, 32)
    assert aux[0].shape == (32, LABELS) and aux[1].shape == (32, LABELS)
    clf = DeviceSeqClassifier.maybe_create(kernel,
                                           bias,
                                           mesh,
                                           256,
                                           fused_max_reqs=32)
    want = clf(hidden, _metadata(lens, True), nst)
    got = clf(hidden, _metadata(lens, True), nst, aux_hidden_states=list(aux))
    for g, w in zip(got, want):
        torch.testing.assert_close(g, w, rtol=1e-6, atol=1e-6)

    # Sentinel aux tensors verify the fused path reads aux_hidden_states rather
    # than recomputing from `hidden`.
    sentinel_logits = jnp.full((32, LABELS), 11.25, dtype=jnp.float32)
    sentinel_probs = jnp.full((32, LABELS), 0.375, dtype=jnp.float32)
    got_probs = clf(hidden,
                    _metadata(lens, True),
                    nst,
                    aux_hidden_states=[sentinel_logits, sentinel_probs])
    got_logits = clf(hidden,
                     _metadata(lens, False),
                     nst,
                     aux_hidden_states=[sentinel_logits, sentinel_probs])
    for gp, gl in zip(got_probs, got_logits):
        torch.testing.assert_close(gp,
                                   torch.full((LABELS, ), 0.375),
                                   rtol=0,
                                   atol=0)
        torch.testing.assert_close(gl,
                                   torch.full((LABELS, ), 11.25),
                                   rtol=0,
                                   atol=0)


def test_declines_other_tasks_and_partial_prefill(mesh):
    kernel, bias, _ = _head()
    clf = DeviceSeqClassifier.maybe_create(kernel, bias, mesh, 256)
    hidden, nst = _step([5, 3], 16)
    assert clf(hidden, _metadata([5, 3], tasks=["embed", "classify"]),
               nst) is None
    # Partial prefill: scheduled tokens != prompt length.
    assert clf(hidden, _metadata([9, 3]), nst) is None


def test_calibrated_pooler_config_falls_back(mesh):
    kernel, bias, _ = _head()
    assert DeviceSeqClassifier.maybe_create(kernel,
                                            bias,
                                            mesh,
                                            256,
                                            calibrated=True) is None


def test_non_pooler_classify_activation_falls_back(mesh):
    """Multi-label or regression classify heads (non-PoolerClassify activation)
    must fall back to vLLM's CPU pooler."""
    from vllm.model_executor.layers.pooler.activations import PoolerIdentity

    kernel, bias, lin = _head()
    # Standard PoolerClassify is accepted.
    assert DeviceSeqClassifier.maybe_create(
        kernel, bias, mesh, 256, pooler=_cpu_pooler(lin)) is not None

    # Regression / identity activation must fall back to CPU pooler.
    head = ClassifierPoolerHead(classifier=lin,
                                head_dtype=torch.float32,
                                activation=PoolerIdentity())
    reg_pooler = DispatchPooler({"classify": SequencePooler(MeanPool(), head)})
    assert DeviceSeqClassifier.maybe_create(kernel,
                                            bias,
                                            mesh,
                                            256,
                                            pooler=reg_pooler) is None


@pytest.mark.parametrize("use_activation", [None, True, False, "mixed"])
def test_single_label_classifier_uses_sigmoid_matching_cpu_pooler(
        mesh, use_activation):
    """num_labels == 1 (cross-encoder/reranker) must apply sigmoid, not softmax."""
    kernel, bias, lin = _head(seed=7, num_labels=1)
    lens = [5, 11, 3]
    num_tokens = 32
    act = ([i % 2 == 0 for i in range(len(lens))]
           if use_activation == "mixed" else use_activation)
    hidden, nst = _step(lens, num_tokens, seed=9)
    meta = _metadata(lens, act)
    want = pool_on_host(_cpu_pooler(lin), hidden, meta, nst, nst)

    # Standalone device path.
    clf = DeviceSeqClassifier.maybe_create(kernel,
                                           bias,
                                           mesh,
                                           256,
                                           fused_max_reqs=16)
    got = clf(hidden, meta, nst)
    assert got is not None and len(got) == len(want)
    for idx, (g, w) in enumerate(zip(got, want)):
        assert g.shape == (1, ) and g.dtype == torch.float32
        torch.testing.assert_close(g, w.float(), rtol=1e-5, atol=1e-5)
        is_act = (act[idx] if isinstance(act, list) else act)
        if is_act is True:
            # Softmax on a single logit would trivially return 1.0.
            assert 0.0 < float(g.item()) < 1.0

    # Fused path must match standalone and CPU reference.
    seq_lens = jnp.asarray(np.pad(nst, (0, 16 - len(nst))))
    aux = list(classify_from_seq_lens(hidden, seq_lens, kernel, bias, 16))
    got_fused = clf(hidden, meta, nst, aux_hidden_states=aux)
    assert got_fused is not None and len(got_fused) == len(want)
    for g, w in zip(got_fused, want):
        torch.testing.assert_close(g, w.float(), rtol=1e-5, atol=1e-5)


class _RefTorchMLPHead(torch.nn.Module):
    """Independent pure-PyTorch MLP classification head for parity tests."""

    def __init__(self, stages, activation, use_residual, residual_proj,
                 final_linear):
        super().__init__()
        self.stages = torch.nn.ModuleList(stages)
        self.activation = activation
        self.use_residual = use_residual
        self.residual_proj = residual_proj
        self.final_linear = final_linear

    def forward(self, x):
        x = x.float()
        x_in = x
        for stage in self.stages:
            x = stage["linear"](x)
            if "norm" in stage:
                x = stage["norm"](x)
            x = self.activation(x)
        if self.use_residual and len(self.stages) > 0:
            if self.residual_proj is not None:
                x = x + self.residual_proj(x_in)
            else:
                x = x + x_in
        return self.final_linear(x)


def _nonsymmetric_matrix(rng, in_dim, out_dim):
    base = rng.standard_normal((in_dim, out_dim)).astype(np.float32) * 0.25
    row_ramp = np.linspace(-0.2, 0.2, in_dim, dtype=np.float32)[:, None]
    col_ramp = np.linspace(0.05, 0.35, out_dim, dtype=np.float32)[None, :]
    return (base + row_ramp + col_ramp).astype(np.float32)


def _torch_activation_module(name):
    return {
        "relu": torch.nn.ReLU(),
        "gelu": torch.nn.GELU(),
        "tanh": torch.nn.Tanh(),
        "silu": torch.nn.SiLU(),
        "none": torch.nn.Identity(),
    }[name]


def _mlp_head(
    dims,
    num_labels=LABELS,
    *,
    use_layer_norm=True,
    activation="relu",
    layer_norm_eps=1e-5,
    use_residual=False,
    seed=11,
):
    rng = np.random.default_rng(seed)
    prev_dim = HIDDEN
    jax_stages = []
    torch_stages = []
    for dim in dims:
        w = _nonsymmetric_matrix(rng, prev_dim, dim)
        b = (rng.standard_normal((dim, )) * 0.3).astype(np.float32)
        lin = torch.nn.Linear(prev_dim, dim)
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(w.T.copy()))
            lin.bias.copy_(torch.from_numpy(b))
        stage_dict = {"linear": lin}
        if use_layer_norm:
            nw = (1.0 + rng.standard_normal((dim, )) * 0.25).astype(np.float32)
            nb = (rng.standard_normal((dim, )) * 0.25).astype(np.float32)
            norm = torch.nn.LayerNorm(dim, eps=layer_norm_eps)
            with torch.no_grad():
                norm.weight.copy_(torch.from_numpy(nw))
                norm.bias.copy_(torch.from_numpy(nb))
            stage_dict["norm"] = norm
            jax_stages.append(
                ClassifierHiddenStage(
                    weight=jnp.asarray(w),
                    bias=jnp.asarray(b),
                    norm_weight=jnp.asarray(nw),
                    norm_bias=jnp.asarray(nb),
                ))
        else:
            jax_stages.append(
                ClassifierHiddenStage(weight=jnp.asarray(w),
                                      bias=jnp.asarray(b)))
        torch_stages.append(torch.nn.ModuleDict(stage_dict))
        prev_dim = dim

    jax_res_proj = None
    torch_res_proj = None
    if use_residual and dims and prev_dim != HIDDEN:
        rw = _nonsymmetric_matrix(rng, HIDDEN, prev_dim)
        rb = (rng.standard_normal((prev_dim, )) * 0.3).astype(np.float32)
        torch_res_proj = torch.nn.Linear(HIDDEN, prev_dim)
        with torch.no_grad():
            torch_res_proj.weight.copy_(torch.from_numpy(rw.T.copy()))
            torch_res_proj.bias.copy_(torch.from_numpy(rb))
        jax_res_proj = ClassifierResidualProj(weight=jnp.asarray(rw),
                                              bias=jnp.asarray(rb))

    kernel = _nonsymmetric_matrix(rng, prev_dim, num_labels)
    bias = (rng.standard_normal((num_labels, )) * 0.3).astype(np.float32)
    final_lin = torch.nn.Linear(prev_dim, num_labels)
    with torch.no_grad():
        final_lin.weight.copy_(torch.from_numpy(kernel.T.copy()))
        final_lin.bias.copy_(torch.from_numpy(bias))

    head_params = ClassifierHeadParams(
        kernel=jnp.asarray(kernel),
        bias=jnp.asarray(bias),
        hidden_stages=tuple(jax_stages),
        residual_proj=jax_res_proj,
    )
    head_config = ClassifierHeadConfig(
        activation=activation,
        layer_norm_eps=layer_norm_eps,
        use_residual=use_residual,
    )
    ref_head = _RefTorchMLPHead(
        torch_stages,
        _torch_activation_module(activation),
        use_residual,
        torch_res_proj,
        final_lin,
    )
    ref_head.eval()
    return head_params, head_config, ref_head


@pytest.mark.parametrize("use_activation", [True, False, "mixed"])
def test_mlp_classifier_matches_cpu_pooler_standalone_and_fused(
        mesh, use_activation):
    """3-layer Linear->LN->ReLU MLP (incl. square 64x64 stage) matches CPU
    reference in both standalone and fused paths across use_activation modes."""
    assert FUSED_CLASSIFY_MAX_REQS == 64
    head_params, head_config, ref_head = _mlp_head(
        [64, 32],
        num_labels=LABELS,
        use_layer_norm=True,
        activation="relu",
        layer_norm_eps=1e-5,
        use_residual=False,
        seed=21,
    )
    lens = [7, 1, 30, 2]
    num_tokens = 64
    act = ([i % 2 == 0 for i in range(len(lens))]
           if use_activation == "mixed" else use_activation)
    hidden, nst = _step(lens, num_tokens, seed=22)
    meta = _metadata(lens, act)
    want = pool_on_host(_cpu_pooler(ref_head), hidden, meta, nst, nst)

    clf = DeviceSeqClassifier.maybe_create(
        head_params.kernel,
        head_params.bias,
        mesh,
        256,
        fused_max_reqs=FUSED_CLASSIFY_MAX_REQS,
        hidden_stages=head_params.hidden_stages,
        head_config=head_config,
        residual_proj=head_params.residual_proj,
    )
    assert clf is not None
    assert clf.fused_max_reqs == FUSED_CLASSIFY_MAX_REQS

    got_standalone = clf(hidden, meta, nst)
    assert got_standalone is not None and len(got_standalone) == len(want)
    for g, w in zip(got_standalone, want):
        assert g.shape == (LABELS, ) and g.dtype == torch.float32
        torch.testing.assert_close(g, w.float(), rtol=1e-5, atol=1e-5)

    seq_lens = jnp.asarray(
        np.pad(nst, (0, FUSED_CLASSIFY_MAX_REQS - len(nst))))
    aux = list(
        classify_from_seq_lens(
            hidden,
            seq_lens,
            head_params.kernel,
            head_params.bias,
            FUSED_CLASSIFY_MAX_REQS,
            hidden_stages=head_params.hidden_stages,
            head_config=head_config,
            residual_proj=head_params.residual_proj,
        ))
    assert aux[0].shape == (FUSED_CLASSIFY_MAX_REQS, LABELS)
    assert aux[1].shape == (FUSED_CLASSIFY_MAX_REQS, LABELS)
    # Every slot — including unused padding slots — must stay finite.
    assert np.isfinite(np.asarray(aux[0])).all()
    assert np.isfinite(np.asarray(aux[1])).all()
    got_fused = clf(hidden, meta, nst, aux_hidden_states=aux)
    assert got_fused is not None and len(got_fused) == len(want)
    for g, w in zip(got_fused, want):
        torch.testing.assert_close(g, w.float(), rtol=1e-5, atol=1e-5)

    # Zero-bias hidden stages send all-zero inputs (var == 0) through LayerNorm
    # on unused padding slots; outputs must still remain finite everywhere.
    zero_bias_stages = tuple(
        stage._replace(bias=jnp.zeros_like(stage.bias))
        for stage in head_params.hidden_stages)
    aux_zero_bias = classify_from_seq_lens(
        hidden,
        seq_lens,
        head_params.kernel,
        head_params.bias,
        FUSED_CLASSIFY_MAX_REQS,
        hidden_stages=zero_bias_stages,
        head_config=head_config,
        residual_proj=head_params.residual_proj,
    )
    assert np.isfinite(np.asarray(aux_zero_bias[0])).all()
    assert np.isfinite(np.asarray(aux_zero_bias[1])).all()


@pytest.mark.parametrize("activation", ["tanh", "gelu", "silu", "none"])
def test_mlp_classifier_no_layer_norm_roberta_style(mesh, activation):
    """No-LayerNorm Linear->Activation->Linear head (e.g. RoBERTa tanh)."""
    num_labels = 3
    head_params, head_config, ref_head = _mlp_head(
        [48],
        num_labels=num_labels,
        use_layer_norm=False,
        activation=activation,
        use_residual=False,
        seed=31,
    )
    lens = [5, 13, 4]
    num_tokens = 32
    hidden, nst = _step(lens, num_tokens, seed=32)
    meta = _metadata(lens, True)
    want = pool_on_host(_cpu_pooler(ref_head), hidden, meta, nst, nst)

    clf = DeviceSeqClassifier.maybe_create(
        head_params.kernel,
        head_params.bias,
        mesh,
        64,
        fused_max_reqs=16,
        hidden_stages=head_params.hidden_stages,
        head_config=head_config,
    )
    assert clf is not None
    got_standalone = clf(hidden, meta, nst)
    seq_lens = jnp.asarray(np.pad(nst, (0, 16 - len(nst))))
    aux = list(
        classify_from_seq_lens(
            hidden,
            seq_lens,
            head_params.kernel,
            head_params.bias,
            16,
            hidden_stages=head_params.hidden_stages,
            head_config=head_config,
        ))
    got_fused = clf(hidden, meta, nst, aux_hidden_states=aux)
    for gs, gf, w in zip(got_standalone, got_fused, want):
        torch.testing.assert_close(gs, w.float(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(gf, w.float(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dims", [[64, 64], [48, 32]])
@pytest.mark.parametrize("use_activation", [True, False])
def test_mlp_classifier_residual_identity_and_projected(mesh, dims,
                                                      use_activation):
    """Residual skip matches PyTorch for both identity (dim unchanged) and
    linearly projected (dim changed) hidden heads."""
    head_params, head_config, ref_head = _mlp_head(
        dims,
        num_labels=3,
        use_layer_norm=True,
        activation="relu",
        layer_norm_eps=1e-5,
        use_residual=True,
        seed=41,
    )
    if dims[-1] == HIDDEN:
        assert head_params.residual_proj is None
    else:
        assert head_params.residual_proj is not None

    lens = [6, 9, 3]
    num_tokens = 32
    hidden, nst = _step(lens, num_tokens, seed=42)
    meta = _metadata(lens, use_activation)
    want = pool_on_host(_cpu_pooler(ref_head), hidden, meta, nst, nst)

    clf = DeviceSeqClassifier.maybe_create(
        head_params.kernel,
        head_params.bias,
        mesh,
        64,
        fused_max_reqs=16,
        hidden_stages=head_params.hidden_stages,
        head_config=head_config,
        residual_proj=head_params.residual_proj,
    )
    assert clf is not None
    got_standalone = clf(hidden, meta, nst)
    seq_lens = jnp.asarray(np.pad(nst, (0, 16 - len(nst))))
    aux = list(
        classify_from_seq_lens(
            hidden,
            seq_lens,
            head_params.kernel,
            head_params.bias,
            16,
            hidden_stages=head_params.hidden_stages,
            head_config=head_config,
            residual_proj=head_params.residual_proj,
        ))
    got_fused = clf(hidden, meta, nst, aux_hidden_states=aux)
    for gs, gf, w in zip(got_standalone, got_fused, want):
        torch.testing.assert_close(gs, w.float(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(gf, w.float(), rtol=1e-5, atol=1e-5)


def test_mlp_classifier_runtime_validation_errors():
    """Mismatched norm pair or missing residual projection raises ValueError."""
    head_params, head_config, _ = _mlp_head([48, 32],
                                            use_layer_norm=True,
                                            use_residual=True,
                                            seed=47)
    means = jnp.ones((2, HIDDEN), dtype=jnp.float32)

    # Dimension-changing residual without residual_proj must fail.
    with pytest.raises(ValueError, match="residual_proj"):
        classifier_logits_and_probs(
            means,
            head_params.kernel,
            head_params.bias,
            hidden_stages=head_params.hidden_stages,
            head_config=head_config,
            residual_proj=None,
        )

    # Half-specified LayerNorm (weight without bias, or bias without weight).
    s0 = head_params.hidden_stages[0]
    bad_stage_no_bias = ClassifierHiddenStage(weight=s0.weight,
                                              bias=s0.bias,
                                              norm_weight=s0.norm_weight,
                                              norm_bias=None)
    with pytest.raises(ValueError, match="norm_weight and norm_bias"):
        classifier_logits_and_probs(
            means,
            head_params.kernel,
            head_params.bias,
            hidden_stages=(bad_stage_no_bias, head_params.hidden_stages[1]),
            head_config=head_config,
            residual_proj=head_params.residual_proj,
        )

    bad_stage_no_weight = ClassifierHiddenStage(weight=s0.weight,
                                                bias=s0.bias,
                                                norm_weight=None,
                                                norm_bias=s0.norm_bias)
    with pytest.raises(ValueError, match="norm_weight and norm_bias"):
        classifier_logits_and_probs(
            means,
            head_params.kernel,
            head_params.bias,
            hidden_stages=(bad_stage_no_weight, head_params.hidden_stages[1]),
            head_config=head_config,
            residual_proj=head_params.residual_proj,
        )


def test_mlp_classifier_custom_layer_norm_eps_diverges_from_default(mesh):
    """Non-default layer_norm_eps=1e-1 matches PyTorch at eps=1e-1 and visibly
    diverges from the default eps=1e-5."""
    head_params, head_config, ref_head = _mlp_head(
        [64, 32],
        num_labels=LABELS,
        use_layer_norm=True,
        activation="relu",
        layer_norm_eps=1e-1,
        use_residual=False,
        seed=49,
    )
    lens = [6, 10, 4]
    num_tokens = 32
    hidden, nst = _step(lens, num_tokens, seed=50)
    # Scale active rows so pre-norm variance is O(0.1..0.5), making eps=1e-1 vs
    # 1e-5 unmistakably distinct while keeping NaN padding rows untouched.
    hidden_np = np.asarray(hidden).copy()
    hidden_np[:sum(lens)] *= 0.25
    hidden = jnp.asarray(hidden_np)

    meta = _metadata(lens, False)
    want = pool_on_host(_cpu_pooler(ref_head), hidden, meta, nst, nst)

    clf = DeviceSeqClassifier.maybe_create(
        head_params.kernel,
        head_params.bias,
        mesh,
        64,
        fused_max_reqs=16,
        hidden_stages=head_params.hidden_stages,
        head_config=head_config,
    )
    assert clf is not None
    got_standalone = clf(hidden, meta, nst)
    seq_lens = jnp.asarray(np.pad(nst, (0, 16 - len(nst))))
    aux_1e1 = list(
        classify_from_seq_lens(
            hidden,
            seq_lens,
            head_params.kernel,
            head_params.bias,
            16,
            hidden_stages=head_params.hidden_stages,
            head_config=head_config,
        ))
    got_fused = clf(hidden, meta, nst, aux_hidden_states=aux_1e1)
    for gs, gf, w in zip(got_standalone, got_fused, want):
        torch.testing.assert_close(gs, w.float(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(gf, w.float(), rtol=1e-5, atol=1e-5)

    default_eps_cfg = ClassifierHeadConfig(activation="relu",
                                           layer_norm_eps=1e-5,
                                           use_residual=False)
    logits_1e5, _ = classify_from_seq_lens(
        hidden,
        seq_lens,
        head_params.kernel,
        head_params.bias,
        16,
        hidden_stages=head_params.hidden_stages,
        head_config=default_eps_cfg,
    )
    assert not np.allclose(
        np.asarray(aux_1e1[0])[:len(lens)],
        np.asarray(logits_1e5)[:len(lens)],
        rtol=1e-3,
        atol=1e-3,
    )


def test_mlp_classifier_precompile_with_residual(mesh):
    """DeviceSeqClassifier.precompile compiles exact standalone MLP+residual
    buckets and compiles zero buckets when fused_max_reqs covers max_num_reqs."""
    head_params, head_config, ref_head = _mlp_head(
        [64, 32],
        num_labels=LABELS,
        use_layer_norm=True,
        activation="gelu",
        use_residual=True,
        seed=51,
    )
    clf = DeviceSeqClassifier.maybe_create(
        head_params.kernel,
        head_params.bias,
        mesh,
        max_num_reqs=32,
        fused_max_reqs=8,
        hidden_stages=head_params.hidden_stages,
        head_config=head_config,
        residual_proj=head_params.residual_proj,
    )
    assert clf is not None
    sharding = NamedSharding(mesh, PartitionSpec())

    compiled_pairs = []
    orig_classify = clf._classify

    def _spy_classify(hidden_arg, bounds_arg, *args, **kwargs):
        compiled_pairs.append((hidden_arg.shape[0], bounds_arg.shape[1]))
        return orig_classify(hidden_arg, bounds_arg, *args, **kwargs)

    clf._classify = _spy_classify
    try:
        # Compiles standalone buckets (reqs=16 and reqs=32) for MLP + residual.
        clf.precompile([16, 32], HIDDEN, jnp.float32, sharding)
    finally:
        clf._classify = orig_classify
    assert compiled_pairs == [(16, 16), (32, 16), (32, 32)]
    assert sorted({reqs for _, reqs in compiled_pairs}) == [16, 32]

    # Verify standalone execution on a 12-request batch (bucket 16 > fused 8).
    lens = [2] * 12
    hidden, nst = _step(lens, 32, seed=52)
    meta = _metadata(lens, True)
    want = pool_on_host(_cpu_pooler(ref_head), hidden, meta, nst, nst)
    got = clf(hidden, meta, nst)
    assert got is not None and len(got) == len(want) == 12
    for g, w in zip(got, want):
        torch.testing.assert_close(g, w.float(), rtol=1e-5, atol=1e-5)

    # Under max_num_seqs=64 and fused_max_reqs=64, no standalone buckets exist.
    clf_64 = DeviceSeqClassifier.maybe_create(
        head_params.kernel,
        head_params.bias,
        mesh,
        max_num_reqs=64,
        fused_max_reqs=FUSED_CLASSIFY_MAX_REQS,
        hidden_stages=head_params.hidden_stages,
        head_config=head_config,
        residual_proj=head_params.residual_proj,
    )
    assert clf_64 is not None and clf_64.fused_max_reqs == 64

    compiled_64 = []
    orig_classify_64 = clf_64._classify

    def _spy_classify_64(hidden_arg, bounds_arg, *args, **kwargs):
        compiled_64.append((hidden_arg.shape[0], bounds_arg.shape[1]))
        return orig_classify_64(hidden_arg, bounds_arg, *args, **kwargs)

    clf_64._classify = _spy_classify_64
    try:
        clf_64.precompile([64], HIDDEN, jnp.float32, sharding)
    finally:
        clf_64._classify = orig_classify_64
    assert compiled_64 == []


def test_classifier_head_config_validation():
    """ClassifierHeadConfig validates activation, layer_norm_eps, use_residual."""
    for act in ("relu", "gelu", "tanh", "silu", "none"):
        cfg = ClassifierHeadConfig(activation=act,
                                   layer_norm_eps=1e-5,
                                   use_residual=True)
        assert cfg.activation == act
        assert cfg.layer_norm_eps == 1e-5
        assert cfg.use_residual is True

    for bad_act in ("swish", "leaky_relu", "", None, 123):
        with pytest.raises(ValueError, match="activation"):
            ClassifierHeadConfig(activation=bad_act)

    for bad_eps in (0.0, -1e-5, float("nan"), float("inf"), float("-inf"),
                    True, False, "1e-5", None):
        with pytest.raises(ValueError, match="layer_norm_eps"):
            ClassifierHeadConfig(layer_norm_eps=bad_eps)

    for bad_res in (1, 0, "true", None):
        with pytest.raises(ValueError, match="use_residual"):
            ClassifierHeadConfig(use_residual=bad_res)
