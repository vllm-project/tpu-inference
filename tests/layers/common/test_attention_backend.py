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
"""The TPU attention backend interface, exercised with fake kernels.
tests/layers/vllm/backends/test_flywheel.py covers registering a backend name,
with the flywheel backend."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from tokamax._src.ops.causal_conv1d_gated_delta_rule import \
    wrapper as tokamax_gdn
from vllm.config.attention import AttentionConfig
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import \
    QwenGatedDeltaNetAttention
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.attention.backends.registry import AttentionBackendEnum

import tpu_inference.kernels.ragged_paged_attention.v3.kernel as rpa
import tpu_inference.kernels.ragged_paged_attention.v3.kernel_hd64 as rpa_hd64
from tpu_inference import envs
from tpu_inference.layers.common import (attention_backend,
                                         attention_interface, gdn_attention)
from tpu_inference.layers.common.attention_backend import (
    GDNLinearAttentionBackend, RPAAttentionBackend)
from tpu_inference.layers.common.attention_metadata import (
    AttentionMetadata, MambaMetadata, SharedAttentionMetadata)
from tpu_inference.layers.common.sharding import MESH_AXIS_NAMES
from tpu_inference.layers.vllm.backends import flash_attn
from tpu_inference.layers.vllm.backends.flash_attn import (
    PallasAttentionBackend, PallasAttentionBackendImpl)
from tpu_inference.layers.vllm.custom_ops.gdn_attention_op import \
    VllmGatedDeltaNetAttention
from tpu_inference.platforms.tpu_platform import TpuPlatform
from tpu_inference.runner import kv_cache as kv_cache_mod

FAKE_OUTPUT = 7
NUM_TOKENS, NUM_HEADS, HEAD_DIM, KERNEL_SIZE = 8, 2, 128, 4
QKV_DIM = 3 * NUM_HEADS * HEAD_DIM
NUM_STATE_SLOTS, WRITE_SLOT, READ_SLOT = 4, 2, 1
TOKAMAX_MARKER, FAKE_MARKER = 1, 2


def stub_gdn_kernel(marker: int):
    """A GDN kernel that copies the read slot plus marker into the write slot,
    and outputs marker."""

    def run(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
            a_log, dt_bias, query_start_loc, state_indices, distribution,
            seq_lens, read_state_indices, **options):
        new_conv_state = conv_state.at[state_indices].set(
            conv_state[read_state_indices] + marker)
        new_recurrent_state = recurrent_state.at[state_indices].set(
            recurrent_state[read_state_indices] + marker)
        output = jnp.full((qkv.shape[0], options["n_v"] * options["d_v"]),
                          marker, qkv.dtype)
        return (new_conv_state, new_recurrent_state), output

    return run


def stub_tokamax_gdn_kernel(marker: int):
    """A tokamax GDN stub matching tokamax's packed-states f32 conv_state API."""
    inner = stub_gdn_kernel(marker)

    def run(qkv, b, a, states, *args, **options):
        assert isinstance(states, tuple) and len(states) == 2
        conv_state, recurrent_state = states
        assert conv_state.dtype == jnp.float32
        return inner(qkv, b, a, conv_state, recurrent_state, *args, **options)

    return run


class FakeAttentionBackend(attention_backend.AttentionBackend):

    def get_kv_cache_shape(self, total_num_pages, page_size, num_kv_heads,
                           head_dim, kv_dtype):
        return (total_num_pages, page_size, 2 * num_kv_heads, head_dim)

    def attention(self, kv_cache, q, k, v, md, shared_md, mesh, **kwargs):
        return kv_cache, jnp.full(q.shape, FAKE_OUTPUT, q.dtype)


class FakeLinearAttentionBackend(attention_backend.LinearAttentionBackend):

    def conv1d_gdn_kernel(self):
        return stub_gdn_kernel(FAKE_MARKER)


@pytest.fixture(autouse=True)
def no_registered_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(attention_backend, "_REGISTERED_BACKENDS", {})


@pytest.fixture
def mesh() -> Mesh:
    """One CPU device over every axis the shard_map specs name."""
    devices = np.array([jax.devices("cpu")[0]])
    return Mesh(devices.reshape((1, ) * len(MESH_AXIS_NAMES)), MESH_AXIS_NAMES)


def make_vllm_config(backend: str | None):
    return SimpleNamespace(attention_config=AttentionConfig(backend=backend))


def make_gdn_inputs(mesh: Mesh) -> dict[str, object]:
    """One request of NUM_TOKENS tokens on a cached prefix, resuming from
    READ_SLOT and checkpointing into WRITE_SLOT."""
    slot_ids = jnp.arange(NUM_STATE_SLOTS, dtype=jnp.float32)
    conv_state = jnp.broadcast_to(
        slot_ids[:, None, None],
        (NUM_STATE_SLOTS, KERNEL_SIZE - 1, QKV_DIM)).astype(jnp.bfloat16)
    recurrent_state = jnp.broadcast_to(
        slot_ids[:, None, None,
                 None], (NUM_STATE_SLOTS, NUM_HEADS, HEAD_DIM, HEAD_DIM))
    return {
        "j_mixed_qkv": jnp.ones((NUM_TOKENS, QKV_DIM), jnp.bfloat16),
        "j_b": jnp.ones((NUM_TOKENS, NUM_HEADS), jnp.bfloat16),
        "j_a": jnp.ones((NUM_TOKENS, NUM_HEADS), jnp.bfloat16),
        "conv_state": conv_state,
        "recurrent_state": recurrent_state,
        "j_conv_weight": jnp.ones((QKV_DIM, 1, KERNEL_SIZE), jnp.float32),
        "j_conv_bias": None,
        "j_A_log": jnp.ones((NUM_HEADS, ), jnp.float32),
        "j_dt_bias": jnp.ones((NUM_HEADS, ), jnp.float32),
        "state_indices": jnp.array([WRITE_SLOT], jnp.int32),
        "query_start_loc": jnp.array([0, NUM_TOKENS], jnp.int32),
        "distribution": jnp.array([0, 0, 1], jnp.int32),
        "seq_lens": jnp.array([2 * NUM_TOKENS], jnp.int32),
        "n_kq": NUM_HEADS,
        "n_v": NUM_HEADS,
        "d_k": HEAD_DIM,
        "d_v": HEAD_DIM,
        "kernel_size": KERNEL_SIZE,
        "mesh": mesh,
        "read_state_indices": jnp.array([READ_SLOT], jnp.int32),
    }


def test_attention_runs_the_given_backend(mesh):
    q = jnp.ones((NUM_TOKENS, NUM_HEADS, HEAD_DIM), jnp.bfloat16)
    k = v = jnp.ones((NUM_TOKENS, 1, HEAD_DIM), jnp.bfloat16)
    kv_cache = jnp.zeros((2, 16, 2, HEAD_DIM), jnp.bfloat16)

    new_kv_cache, output = attention_interface.attention(
        kv_cache,
        q,
        k,
        v,
        AttentionMetadata(input_positions=jnp.arange(NUM_TOKENS)),
        mesh,
        attention_backend=FakeAttentionBackend())

    assert new_kv_cache is kv_cache
    np.testing.assert_array_equal(output.astype(jnp.float32), FAKE_OUTPUT)


def test_kv_cache_shape_comes_from_the_given_backend(mesh):
    args = (mesh, 8, 16, 4, HEAD_DIM, jnp.bfloat16)

    shape = kv_cache_mod.get_kv_cache_shape_with_mesh(
        *args, attention_backend=FakeAttentionBackend())

    assert tuple(shape) == (8, 16, 8, HEAD_DIM)
    assert tuple(
        kv_cache_mod.get_kv_cache_shape_with_mesh(*args)) != tuple(shape)


@pytest.mark.parametrize(("head_dim", "kernel"), [(128, rpa), (64, rpa_hd64)])
def test_rpa_kv_cache_shape(head_dim, kernel):
    args = (8, 16, 4, head_dim, jnp.bfloat16)

    assert tuple(RPAAttentionBackend().get_kv_cache_shape(*args)) == tuple(
        kernel.get_kv_cache_shape(*args))


@pytest.mark.parametrize(("backend_cls", "marker"), [
    (None, TOKAMAX_MARKER),
    (GDNLinearAttentionBackend, TOKAMAX_MARKER),
    (FakeLinearAttentionBackend, FAKE_MARKER),
])
def test_gdn_runs_the_given_kernel(mesh, monkeypatch, backend_cls, marker):
    monkeypatch.setattr(tokamax_gdn, "fused_conv1d_gdn",
                        stub_tokamax_gdn_kernel(TOKAMAX_MARKER))
    kernel = backend_cls().conv1d_gdn_kernel() if backend_cls else None

    inputs = make_gdn_inputs(mesh)
    states, output = gdn_attention.run_jax_gdn_attention(
        **inputs, conv1d_gdn_kernel=kernel)

    assert states[0].dtype == inputs["conv_state"].dtype
    assert states[1].dtype == inputs["recurrent_state"].dtype
    np.testing.assert_array_equal(output.astype(jnp.float32), marker)
    for state in states:
        np.testing.assert_array_equal(
            np.asarray(state[WRITE_SLOT], np.float32), READ_SLOT + marker)


def test_gdn_layer_resolves_its_backend_at_init(monkeypatch):
    monkeypatch.setattr(QwenGatedDeltaNetAttention, "__init__",
                        lambda self, config, vllm_config, *args: None)
    layer = VllmGatedDeltaNetAttention.__new__(VllmGatedDeltaNetAttention)

    VllmGatedDeltaNetAttention.__init__(layer, None, make_vllm_config(None))

    assert type(layer.linear_attention_backend) is GDNLinearAttentionBackend


@pytest.mark.parametrize(("backend", "name"), [
    (None, "rpa"),
    ("FLASH_ATTN", "rpa"),
    ("TRITON_ATTN", "rpa"),
])
def test_attention_backend_name(backend, name):
    assert attention_backend.attention_backend_name(
        make_vllm_config(backend)) == name


def test_rpa_selects_the_default_backends():
    assert type(attention_backend.create_attention_backend(
        "rpa")) is RPAAttentionBackend
    assert type(attention_backend.create_linear_attention_backend(
        "rpa")) is GDNLinearAttentionBackend


@pytest.mark.parametrize(("backend", "expected"), [
    ("FLASH_ATTN", PallasAttentionBackend),
    ("TRITON_ATTN", PallasAttentionBackend),
])
def test_platform_selects_the_vllm_backend(backend, expected):
    path = TpuPlatform.get_attn_backend_cls(AttentionBackendEnum[backend],
                                            SimpleNamespace(use_mla=False))

    assert resolve_obj_by_qualname(path) is expected


def test_default_impl_runs_rpa():
    assert PallasAttentionBackendImpl.attention_backend == "rpa"


@pytest.mark.parametrize(
    ("use_batched_rpa", "num_spec_tokens", "expected_decode_query_size"),
    [
        (True, 3, 4),
        (False, 3, 1),
        (True, 0, 1),
        (True, None, 1),
    ],
)
def test_pallas_backend_passes_decode_query_size(mesh, monkeypatch,
                                                 use_batched_rpa,
                                                 num_spec_tokens,
                                                 expected_decode_query_size):
    import torch
    import torchax
    from torchax.interop import torch_view

    from tpu_inference.models.vllm.vllm_model_wrapper_context import \
        set_vllm_model_wrapper_context

    class CapturingAttentionBackend(FakeAttentionBackend):

        def attention(self, kv_cache, q, k, v, md, shared_md, mesh, **kwargs):
            return kv_cache, jnp.full(q.shape, kwargs["decode_query_size"],
                                      q.dtype)

    monkeypatch.setattr(flash_attn, "create_attention_backend",
                        lambda _: CapturingAttentionBackend())
    monkeypatch.setattr(envs, "USE_BATCHED_RPA_KERNEL", use_batched_rpa)

    impl = PallasAttentionBackendImpl(
        num_heads=NUM_HEADS,
        head_size=HEAD_DIM,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    layer = SimpleNamespace(layer_name="0")
    positions = jnp.arange(NUM_TOKENS)
    kv_cache = jnp.zeros((2, 16, 2, HEAD_DIM), jnp.bfloat16)
    vllm_config = (None if num_spec_tokens is None else SimpleNamespace(
        speculative_config=SimpleNamespace(
            num_speculative_tokens=num_spec_tokens)))

    flash_attn._jax_attn_func.clear_cache()
    try:
        with torchax.default_env(), set_vllm_model_wrapper_context(
                kv_caches=[kv_cache],
                mesh=mesh,
                layer_name_to_kvcache_index={"0": 0},
                vllm_config=vllm_config,
                shared_attn_metadata=SharedAttentionMetadata(
                    input_positions=positions),
        ):
            q = torch_view(
                jnp.ones((NUM_TOKENS, NUM_HEADS * HEAD_DIM), jnp.bfloat16))
            k = torch_view(jnp.ones((NUM_TOKENS, HEAD_DIM), jnp.bfloat16))
            v = torch_view(jnp.ones((NUM_TOKENS, HEAD_DIM), jnp.bfloat16))
            out = impl.forward(
                layer,
                q,
                k,
                v,
                torch.tensor([]),
                AttentionMetadata(input_positions=positions),
            )
            out_np = np.asarray(jax.device_get(out._elem), dtype=np.float32)
    finally:
        flash_attn._jax_attn_func.clear_cache()

    np.testing.assert_array_equal(out_np, expected_decode_query_size)


def test_draft_step_fun_populates_vllm_config_in_wrapper_context(
        mesh, monkeypatch):
    from contextlib import nullcontext

    import torch

    from tpu_inference.models.vllm import vllm_model_wrapper
    from tpu_inference.models.vllm.vllm_model_wrapper import VllmModelWrapper
    from tpu_inference.models.vllm.vllm_model_wrapper_context import \
        get_vllm_model_wrapper_context

    monkeypatch.setattr(vllm_model_wrapper, "get_tpu_quantization_config",
                        lambda vllm_config, mesh: None)
    monkeypatch.setattr(vllm_model_wrapper, "set_forward_context",
                        lambda **kwargs: nullcontext())
    monkeypatch.setattr(VllmModelWrapper, "_apply_pp_patch", lambda self: None)

    vllm_config = SimpleNamespace(
        quant_config=None,
        speculative_config=SimpleNamespace(method="mtp",
                                           num_speculative_tokens=3),
    )
    wrapper = VllmModelWrapper(
        vllm_config=vllm_config,
        rng=jax.random.key(0),
        mesh=mesh,
        is_draft_model=True,
    )
    wrapper.model = SimpleNamespace()

    captured = {}

    def fake_functional_call(model, params, kwargs, tie_weights=False):
        ctx = get_vllm_model_wrapper_context()
        captured["vllm_config"] = ctx.vllm_config
        captured["shared_attn_metadata"] = ctx.shared_attn_metadata
        captured["layer_name_to_kvcache_index"] = (
            ctx.layer_name_to_kvcache_index)
        captured["spec_step_idx"] = kwargs.get("spec_step_idx")
        return kwargs["hidden_states"]

    monkeypatch.setattr(torch.func, "functional_call", fake_functional_call)

    draft_step_fn = wrapper.jit_step_func()
    kv_cache = jnp.zeros((2, 16, 2, HEAD_DIM), jnp.bfloat16)
    input_ids = jnp.zeros((NUM_TOKENS, ), dtype=jnp.int32)
    hidden = jnp.ones((NUM_TOKENS, HEAD_DIM), dtype=jnp.bfloat16)
    positions = jnp.arange(NUM_TOKENS)

    with jax.disable_jit():
        new_kv_caches, out_hidden, aux_hidden, _ = draft_step_fn(
            {},
            [kv_cache],
            input_ids,
            hidden,
            AttentionMetadata(input_positions=positions),
            (("0", 0), ),
            spec_step_idx=1,
        )

    assert captured["vllm_config"] is vllm_config
    assert captured["shared_attn_metadata"] is None
    assert captured["layer_name_to_kvcache_index"] == {"0": 0}
    assert captured["spec_step_idx"] == 1
    assert len(new_kv_caches) == 1
    assert out_hidden.shape == (NUM_TOKENS, HEAD_DIM)
    assert len(aux_hidden) == 1


def test_default_backend_skips_the_process_check(monkeypatch):
    monkeypatch.setenv("TPU_MULTIHOST_BACKEND", "ray")

    attention_backend.check_attention_backend_config(make_vllm_config(None))


def test_default_backend_has_no_step_metadata():
    backend = RPAAttentionBackend()

    assert backend.prepare_step(None, None) is None
    assert backend.backend_metadata({}, 0) is None
    assert backend.warmup_arrays([],
                                 num_tokens=16,
                                 max_num_reqs=8,
                                 dp_size=1,
                                 mesh=None,
                                 sharding=None) == {}


def test_gdn_forwards_read_offsets_and_num_spec_tokens(mesh):
    captured = {}

    def capturing_kernel(qkv, b, a, conv_state, recurrent_state, conv_weight,
                         conv_bias, a_log, dt_bias, query_start_loc,
                         state_indices, distribution, seq_lens,
                         read_state_indices, *extra_args, **options):
        captured["num_extra_args"] = len(extra_args)
        captured["options"] = options
        read_offset_val = extra_args[0][0]
        output = jnp.broadcast_to(
            read_offset_val.astype(qkv.dtype),
            (qkv.shape[0], options["n_v"] * options["d_v"]),
        )
        return (conv_state, recurrent_state), output

    inputs = make_gdn_inputs(mesh)
    read_offsets = jnp.array([2], jnp.int32)
    _, output = gdn_attention.run_jax_gdn_attention(
        **inputs,
        read_offsets=read_offsets,
        num_spec_tokens=3,
        conv1d_gdn_kernel=capturing_kernel,
    )

    assert captured["num_extra_args"] == 1
    assert captured["options"]["num_spec_tokens"] == 3
    np.testing.assert_array_equal(output.astype(jnp.float32), 2.0)


def test_resolve_gdn_state_slots_align_spec_forwards_to_gdn_kernel(mesh):
    captured = {}

    def capturing_kernel(qkv, b, a, conv_state, recurrent_state, conv_weight,
                         conv_bias, a_log, dt_bias, query_start_loc,
                         state_indices, distribution, seq_lens,
                         read_state_indices, *extra_args, **options):
        captured["num_spec_tokens"] = options["num_spec_tokens"]
        new_conv = conv_state.at[state_indices[0] + 1].set(conv_state[0] + 5.0)
        new_rec = recurrent_state.at[state_indices[0] +
                                     1].set(recurrent_state[0] + 9.0)
        output = jnp.zeros((qkv.shape[0], options["n_v"] * options["d_v"]),
                           qkv.dtype)
        trace_vals = jnp.stack([
            state_indices[0],
            read_state_indices[0],
            extra_args[0][0],
        ]).astype(qkv.dtype)
        output = output.at[0, :3].set(trace_vals)
        return (new_conv, new_rec), output

    md = AttentionMetadata(
        input_positions=jnp.arange(4, dtype=jnp.int32),
        block_tables=jnp.array([[1, 2]], dtype=jnp.int32),
        seq_lens=jnp.array([18], dtype=jnp.int32),
        query_start_loc=jnp.array([0, 4], dtype=jnp.int32),
        request_distribution=jnp.array([1, 1, 1], dtype=jnp.int32),
        mamba=MambaMetadata(
            state_indices=jnp.array([4], dtype=jnp.int32),
            read_offsets=jnp.array([2], dtype=jnp.int32),
        ),
        padded_num_reqs=1,
    )
    slots = gdn_attention.resolve_gdn_state_slots(
        md,
        seq_lens=md.seq_lens,
        query_start_loc=md.query_start_loc,
        padded_num_reqs_per_dp=1,
        dp_size=1,
        num_local_rows=8,
        mamba_block_size=16,
        num_spec_tokens=3,
    )
    inputs = make_gdn_inputs(mesh)
    inputs["conv_state"] = jnp.zeros((8, KERNEL_SIZE - 1, QKV_DIM),
                                     jnp.bfloat16)
    inputs["recurrent_state"] = jnp.zeros((8, NUM_HEADS, HEAD_DIM, HEAD_DIM),
                                          jnp.float32)
    inputs["state_indices"] = slots.state_indices
    inputs["query_start_loc"] = md.query_start_loc
    inputs["distribution"] = md.request_distribution
    inputs["seq_lens"] = md.seq_lens
    inputs.pop("read_state_indices")

    (new_conv, new_rec), output = gdn_attention.run_jax_gdn_attention(
        **inputs,
        conv1d_gdn_kernel=capturing_kernel,
        **slots.kernel_kwargs(),
    )
    new_conv, new_rec = slots.apply_boundary_copies(new_conv, new_rec, mesh)

    np.testing.assert_array_equal(np.asarray(output[0, :3], np.float32),
                                  [4.0, 6.0, 0.0])
    assert captured["num_spec_tokens"] == 3
    np.testing.assert_array_equal(np.asarray(new_conv[1], np.float32), 5.0)
    np.testing.assert_array_equal(np.asarray(new_rec[1], np.float32), 9.0)
