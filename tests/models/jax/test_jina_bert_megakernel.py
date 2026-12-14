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
"""JinaBert encoder megakernel vs the per-layer XLA path.

Loads jinaai/jina-embeddings-v2-small-en once per megakernel precision and
kernel version (v2, the default, and v1) and runs each step through
`JinaBertForMaskedLM` twice, with the same weights and
inputs: once with the encoder megakernel and once with the per-layer XLA path
(what `USE_JINA_BERT_MEGAKERNEL=0` selects). Reports the max abs error and
the minimum per-token and mean-pooled cosine similarity over the real
(non-padding) tokens; run with `-s` to see the table.

TPU only: the megakernel is a Mosaic kernel, and so is the XLA path's
encoder flash attention.
"""

import contextlib
import copy
import types
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from vllm.config import set_current_vllm_config
from vllm.model_executor.model_loader import LoadConfig, get_model_loader

from tests.models.jax.test_jina_bert import (MODEL_ID, MockVllmConfig,
                                             _shim_transformers_onnx_module)
from tpu_inference.kernels.jina_bert_megakernel import (MAX_TOKENS,
                                                        mxu_dtype_for)
from tpu_inference.layers.common.attention_metadata import AttentionMetadata
from tpu_inference.models.jax.jina_bert import (JinaBertForMaskedLM,
                                                _megakernel_unsupported_reason)

CLS_ID, SEP_ID = 101, 102
MAX_NUM_SEQS = 16
# Both paths feed bf16 operands to the MXU (the XLA path's matmuls run at
# lax.Precision.DEFAULT) at slightly different points, so they agree to bf16
# rounding rather than bit for bit.
MIN_TOKEN_COS = 0.999
MIN_POOLED_COS = 0.9995

# (name, seq_lens, num_tokens); num_tokens=None pads the step to the model
# runner's token bucket (the next power of two >= 16).
CASES = [
    *[(f"len{n}", [n], None)
      for n in (1, 127, 128, 129, 511, 512, 513, 1009, 1024, 2016, 2048)],
    ("len1009x2", [1009, 1009], None),
    ("len1009_len1000", [1009, 1000], None),
    ("short_seqs", [7, 33, 128, 1, 250, 64, 3, 19], None),
    ("trailing_padding", [300, 5, 150], 2048),
]

_REPORT = []


def _bucket(num_tokens: int) -> int:
    return max(16, 1 << (num_tokens - 1).bit_length())


def _make_step(seq_lens, num_tokens, vocab_size, seed=0):
    """Token ids + metadata for one step, laid out like the model runner:
    requests back to back from token 0, then padding up to `num_tokens`;
    `seq_lens` zero-padded to MAX_NUM_SEQS slots."""
    num_tokens = num_tokens or _bucket(sum(seq_lens))
    rng = np.random.default_rng(seed)
    ids = np.zeros(num_tokens, np.int32)
    positions = np.zeros(num_tokens, np.int32)
    off = 0
    for n in seq_lens:
        tokens = rng.integers(1000, vocab_size, size=n, dtype=np.int32)
        tokens[0] = CLS_ID
        if n > 1:
            tokens[-1] = SEP_ID
        ids[off:off + n] = tokens
        positions[off:off + n] = np.arange(n)
        off += n
    lens = np.zeros(max(MAX_NUM_SEQS, len(seq_lens)), np.int32)
    lens[:len(seq_lens)] = seq_lens
    metadata = AttentionMetadata(
        input_positions=jnp.asarray(positions),
        block_tables=jnp.zeros(lens.shape, jnp.int32),
        seq_lens=jnp.asarray(lens),
        query_start_loc=jnp.asarray(np.concatenate([[0], np.cumsum(lens)]),
                                    dtype=jnp.int32),
        request_distribution=jnp.array([0, 0, len(seq_lens)], jnp.int32),
    )
    return jnp.asarray(ids), metadata


def _compare(got, want, seq_lens):
    """(max abs error, min per-token cosine, min mean-pooled cosine)."""
    total = sum(seq_lens)
    g = np.asarray(got, np.float64)[:total]
    w = np.asarray(want, np.float64)[:total]
    token_cos = np.sum(
        g * w, -1) / (np.linalg.norm(g, axis=-1) * np.linalg.norm(w, axis=-1))
    pooled_cos, off = [], 0
    for n in seq_lens:
        a, b = g[off:off + n].mean(0), w[off:off + n].mean(0)
        pooled_cos.append(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        off += n
    return (float(np.abs(g - w).max()), float(token_cos.min()),
            float(min(pooled_cos)))


def _hidden(model, input_ids, metadata):
    _, hidden, _, _ = model(kv_caches=[],
                            input_ids=input_ids,
                            attention_metadata=metadata)
    return np.asarray(hidden)


@contextlib.contextmanager
def _xla_path(model):
    """Runs the encoder layer by layer (the USE_JINA_BERT_MEGAKERNEL=0
    path) on the same model instance, i.e. the same weights."""
    encoder = model.model.encoder
    encoder.use_megakernel = False
    try:
        yield
    finally:
        encoder.use_megakernel = True


def _build_model(vllm_config,
                 mesh,
                 *,
                 use_megakernel,
                 precision="default",
                 version="v2"):
    with pytest.MonkeyPatch.context() as mp, jax.set_mesh(mesh):
        mp.setenv("USE_JINA_BERT_MEGAKERNEL", "1" if use_megakernel else "0")
        mp.setenv("JINA_BERT_MEGAKERNEL_PRECISION", precision)
        mp.setenv("JINA_BERT_MEGAKERNEL_VERSION", version)
        return JinaBertForMaskedLM(vllm_config, jax.random.PRNGKey(0), mesh)


@pytest.fixture(scope="module")
def jina_mesh():
    if jax.devices()[0].platform != "tpu":
        pytest.skip("Needs a TPU: both paths run Mosaic kernels.")
    devices = np.array(jax.local_devices()[:1]).reshape((1, 1, 1, 1))
    mesh = Mesh(devices, axis_names=("data", "attn_dp", "expert", "model"))
    with jax.set_mesh(mesh):
        yield mesh


@pytest.fixture(scope="module")
def jina_vllm_config():
    _shim_transformers_onnx_module()
    # Register the arch with vLLM's registry first (normally done by the
    # vllm.general_plugins entrypoint).
    from tpu_inference.models.vllm.experimental import register_models
    register_models()
    try:
        return MockVllmConfig(MODEL_ID)
    except Exception as e:  # e.g. no network to fetch the HF config
        pytest.skip(f"Could not build ModelConfig for {MODEL_ID}: {e}")


# (megakernel precision, kernel version); v2 is the default kernel, v1 the
# previous one (JINA_BERT_MEGAKERNEL_VERSION=v1).
MODEL_PARAMS = [("default", "v2"), ("highest", "v2"), ("default", "v1"),
                ("highest", "v1")]


@pytest.fixture(scope="module",
                params=MODEL_PARAMS,
                ids=[f"{p}-{v}" for p, v in MODEL_PARAMS])
def loaded_model(request, jina_vllm_config, jina_mesh):
    precision, version = request.param
    model = _build_model(jina_vllm_config,
                         jina_mesh,
                         use_megakernel=True,
                         precision=precision,
                         version=version)
    encoder = model.model.encoder
    assert encoder.use_megakernel
    assert encoder.megakernel_precision == precision
    assert encoder.megakernel_version == version
    with jax.set_mesh(jina_mesh), set_current_vllm_config(jina_vllm_config):
        loader = get_model_loader(LoadConfig(load_format="hf"))
        loader.load_weights(model, jina_vllm_config.model_config)
    # load_weights also built the megakernel's packed layout.
    assert encoder.megakernel_wqkv.value.dtype == mxu_dtype_for(precision)
    return model


@pytest.fixture(scope="module", autouse=True)
def _print_report():
    yield
    if not _REPORT:
        return
    print("\nJinaBert encoder megakernel vs XLA path (real tokens only):")
    print(f"{'precision':<9} {'kernel':<6} {'case':<17} {'T':>5} "
          f"{'max abs err':>11} {'min token cos':>13} {'min pooled cos':>14}")
    for precision, version, name, num_tokens, max_abs, token_cos, \
            pooled_cos in _REPORT:
        print(f"{precision:<9} {version:<6} {name:<17} {num_tokens:>5} "
              f"{max_abs:>11.3e} {token_cos:>13.7f} {pooled_cos:>14.8f}")


@pytest.mark.parametrize("name,seq_lens,num_tokens",
                         CASES,
                         ids=[case[0] for case in CASES])
def test_megakernel_matches_xla_path(loaded_model, name, seq_lens, num_tokens,
                                     record_property):
    hf_config = loaded_model.vllm_config.model_config.hf_config
    input_ids, metadata = _make_step(seq_lens, num_tokens,
                                     hf_config.vocab_size)
    got = _hidden(loaded_model, input_ids, metadata)
    with _xla_path(loaded_model):
        want = _hidden(loaded_model, input_ids, metadata)

    assert got.shape == want.shape == (input_ids.shape[0],
                                       hf_config.hidden_size)
    assert np.isfinite(got[:sum(seq_lens)]).all()
    max_abs, token_cos, pooled_cos = _compare(got, want, seq_lens)
    precision = loaded_model.model.encoder.megakernel_precision
    version = loaded_model.model.encoder.megakernel_version
    _REPORT.append((precision, version, name, int(input_ids.shape[0]), max_abs,
                    token_cos, pooled_cos))
    record_property("max_abs_err", max_abs)
    record_property("min_token_cos", token_cos)
    record_property("min_pooled_cos", pooled_cos)
    print(f"[{precision}, {version}] {name} (T={input_ids.shape[0]}): max "
          f"abs err {max_abs:.3e}, min token cos {token_cos:.7f}, min pooled "
          f"cos {pooled_cos:.8f}")
    assert token_cos > MIN_TOKEN_COS
    assert pooled_cos > MIN_POOLED_COS


def test_steps_over_max_tokens_use_xla_path(loaded_model):
    # Steps containing a single request longer than MAX_TOKENS (e.g. with an
    # 8192-token context) run the per-layer XLA path instead of raising. The
    # single-chunk kernel itself still rejects them.
    hf_config = loaded_model.vllm_config.model_config.hf_config
    seq_lens = [MAX_TOKENS + 1, 600]
    input_ids, metadata = _make_step(seq_lens, None, hf_config.vocab_size)
    assert input_ids.shape[0] > MAX_TOKENS
    got = _hidden(loaded_model, input_ids, metadata)
    with _xla_path(loaded_model):
        want = _hidden(loaded_model, input_ids, metadata)
    assert np.isfinite(got[:sum(seq_lens)]).all()
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize(
    "seq_lens,num_tokens",
    [
        ([MAX_TOKENS, MAX_TOKENS], 2 * MAX_TOKENS),
        ([1025] * 5, 8192),
        ([MAX_TOKENS] * 4, 4 * MAX_TOKENS),
    ],
    ids=["2x2048", "5x1025_in_8k", "4x2048"],
)
def test_chunked_steps_over_max_tokens_match_xla(loaded_model, seq_lens,
                                                 num_tokens):
    # Steps > MAX_TOKENS whose individual requests are each <= MAX_TOKENS run
    # through the Next-Fit chunked megakernel and agree with the XLA path.
    import tpu_inference.models.jax.jina_bert as jina_bert_mod

    hf_config = loaded_model.vllm_config.model_config.hf_config
    input_ids, metadata = _make_step(seq_lens, num_tokens,
                                     hf_config.vocab_size)
    with mock.patch.object(
            jina_bert_mod,
            "jina_bert_encoder_megakernel_chunked",
            wraps=jina_bert_mod.jina_bert_encoder_megakernel_chunked,
    ) as spy:
        got = _hidden(loaded_model, input_ids, metadata)
        assert spy.call_count == 1
    with _xla_path(loaded_model):
        want = _hidden(loaded_model, input_ids, metadata)
    assert np.isfinite(got[:sum(seq_lens)]).all()
    _, token_cos, pooled_cos = _compare(got, want, seq_lens)
    assert token_cos > MIN_TOKEN_COS
    assert pooled_cos > MIN_POOLED_COS


def test_jit_dynamic_lax_cond_routes_both_branches(loaded_model):
    # Under jax.jit with max_model_len > MAX_TOKENS, one compiled lax.cond
    # executable handles both chunked megakernel steps (all reqs <= 2048) and
    # XLA fallback steps (a req > 2048).
    hf_config = loaded_model.vllm_config.model_config.hf_config
    jit_hidden = jax.jit(lambda ids, meta: loaded_model(
        kv_caches=[], input_ids=ids, attention_metadata=meta)[1])
    for seq_lens in ([MAX_TOKENS, MAX_TOKENS], [MAX_TOKENS + 1, 600]):
        input_ids, metadata = _make_step(seq_lens, 2 * MAX_TOKENS,
                                         hf_config.vocab_size)
        got = np.asarray(jit_hidden(input_ids, metadata))
        with _xla_path(loaded_model):
            want = _hidden(loaded_model, input_ids, metadata)
        assert np.isfinite(got[:sum(seq_lens)]).all()
        _, token_cos, pooled_cos = _compare(got, want, seq_lens)
        assert token_cos > MIN_TOKEN_COS
        assert pooled_cos > MIN_POOLED_COS


def test_large_token_budget_keeps_megakernel(jina_vllm_config, jina_mesh):
    # A token budget above MAX_TOKENS no longer needs USE_JINA_BERT_MEGAKERNEL=0:
    # the megakernel stays on for single-chunk and chunked steps.
    vllm_config = copy.copy(jina_vllm_config)
    vllm_config.scheduler_config = types.SimpleNamespace(
        max_num_batched_tokens=8 * MAX_TOKENS)
    model = _build_model(vllm_config, jina_mesh, use_megakernel=True)
    assert model.model.encoder.use_megakernel


def test_max_model_len_static_chunked_path(jina_vllm_config, jina_mesh):
    # When max_model_len <= MAX_TOKENS, JinaBertEncoder takes the static
    # chunked megakernel path without tracing the XLA fallback.
    vllm_config = copy.copy(jina_vllm_config)
    vllm_config.model_config = copy.copy(jina_vllm_config.model_config)
    vllm_config.model_config.max_model_len = MAX_TOKENS
    vllm_config.scheduler_config = types.SimpleNamespace(
        max_num_batched_tokens=4 * MAX_TOKENS)
    model = _build_model(vllm_config, jina_mesh, use_megakernel=True)
    assert model.model.encoder.max_model_len == MAX_TOKENS
    assert model.model.encoder.use_megakernel
    seq_lens = [1500, 1500]
    input_ids, metadata = _make_step(
        seq_lens, 4096, vllm_config.model_config.hf_config.vocab_size)
    jit_hidden = jax.jit(lambda ids, meta: model(
        kv_caches=[], input_ids=ids, attention_metadata=meta)[1])
    with mock.patch.object(
            type(model.model.encoder.layer[0]),
            "__call__",
            side_effect=AssertionError("XLA path must not be traced"),
    ):
        got = np.asarray(jit_hidden(input_ids, metadata))
    with _xla_path(model):
        want = _hidden(model, input_ids, metadata)
    _, token_cos, pooled_cos = _compare(got, want, seq_lens)
    assert token_cos > MIN_TOKEN_COS
    assert pooled_cos > MIN_POOLED_COS


def test_unpacked_weights_fallback(jina_vllm_config, jina_mesh):
    # Without JinaBertForMaskedLM.load_weights (e.g. --load-format dummy) the
    # megakernel packs the weights inside the step instead.
    model = _build_model(jina_vllm_config, jina_mesh, use_megakernel=True)
    assert getattr(model.model.encoder, "megakernel_wqkv", None) is None
    seq_lens = [100, 20]
    input_ids, metadata = _make_step(
        seq_lens, None, jina_vllm_config.model_config.hf_config.vocab_size)
    got = _hidden(model, input_ids, metadata)
    with _xla_path(model):
        want = _hidden(model, input_ids, metadata)
    _, token_cos, pooled_cos = _compare(got, want, seq_lens)
    assert token_cos > MIN_TOKEN_COS
    assert pooled_cos > MIN_POOLED_COS


def test_chunking_switch_off_uses_xla_for_large_steps(jina_vllm_config,
                                                      jina_mesh):
    # Setting JINA_BERT_MEGAKERNEL_CHUNKING=0 keeps the single-call megakernel
    # on <= MAX_TOKENS steps while routing > MAX_TOKENS steps to XLA.
    with pytest.MonkeyPatch.context() as mp, jax.set_mesh(jina_mesh):
        mp.setenv("USE_JINA_BERT_MEGAKERNEL", "1")
        mp.setenv("JINA_BERT_MEGAKERNEL_CHUNKING", "0")
        model = JinaBertForMaskedLM(jina_vllm_config, jax.random.PRNGKey(0),
                                    jina_mesh)
    assert model.model.encoder.use_megakernel
    assert not model.model.encoder.megakernel_chunking
    seq_lens = [1500, 1500]
    input_ids, metadata = _make_step(
        seq_lens, 4096, jina_vllm_config.model_config.hf_config.vocab_size)
    got = _hidden(model, input_ids, metadata)
    with _xla_path(model):
        want = _hidden(model, input_ids, metadata)
    np.testing.assert_array_equal(got, want)


def test_switch_off_selects_xla_path(jina_vllm_config, jina_mesh):
    model = _build_model(jina_vllm_config, jina_mesh, use_megakernel=False)
    encoder = model.model.encoder
    assert not encoder.use_megakernel
    encoder.pack_megakernel_weights()  # No-op when the megakernel is off.
    assert getattr(encoder, "megakernel_wqkv", None) is None


def test_unsupported_configs_fall_back(jina_vllm_config, jina_mesh):
    hf_config = jina_vllm_config.model_config.hf_config
    assert _megakernel_unsupported_reason(hf_config, jnp.float32, jina_mesh,
                                          "default") is None
    for precision in ("default", "highest"):
        for version in ("v1", "v2"):
            assert _megakernel_unsupported_reason(hf_config, jnp.float32,
                                                  jina_mesh, precision,
                                                  version) is None
    assert "single chip" in _megakernel_unsupported_reason(
        hf_config, jnp.float32, types.SimpleNamespace(size=4), "default")
    assert "float32" in _megakernel_unsupported_reason(hf_config, jnp.bfloat16,
                                                       jina_mesh, "default")
