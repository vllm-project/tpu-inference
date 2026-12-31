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
"""Tests for GQA query-head padding weight loaders and numerical equivalence."""

import math
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.model_executor.layers import linear as vllm_linear

from tpu_inference.models.vllm import vllm_model_wrapper
from tpu_inference.platforms.tpu_platform import _PaddedNumHeads


def _make_padded_cfg(
    *,
    orig_heads: int = 14,
    padded_heads: int = 16,
    num_kv_heads: int = 2,
    head_dim: int = 4,
) -> SimpleNamespace:
    return SimpleNamespace(
        num_attention_heads=_PaddedNumHeads(padded_heads, orig_heads),
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
    )


def _gqa_attention_block(
    x: torch.Tensor,
    w_q: torch.Tensor,
    b_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Reference CPU PyTorch o_proj(gqa_attn(qkv(x))) with causal mask."""
    seq_len = x.shape[0]
    q = (x @ w_q.T + b_q).reshape(seq_len, num_heads, head_dim)
    k = (x @ w_k.T).reshape(seq_len, num_kv_heads, head_dim)
    v = (x @ w_v.T).reshape(seq_len, num_kv_heads, head_dim)

    q_per_kv = num_heads // num_kv_heads
    k_rep = k.repeat_interleave(q_per_kv, dim=1)
    v_rep = v.repeat_interleave(q_per_kv, dim=1)

    # (num_heads, seq_len, head_dim)
    q_h = q.transpose(0, 1)
    k_h = k_rep.transpose(0, 1)
    v_h = v_rep.transpose(0, 1)

    scores = (q_h @ k_h.transpose(-2, -1)) / math.sqrt(head_dim)
    causal_mask = torch.triu(
        torch.full((seq_len, seq_len), float("-inf"), dtype=x.dtype),
        diagonal=1,
    )
    probs = torch.softmax(scores + causal_mask, dim=-1)
    attn_out = (probs @ v_h).transpose(0, 1).reshape(seq_len,
                                                     num_heads * head_dim)
    return attn_out @ w_o.T


@pytest.mark.parametrize(
    "orig_heads,padded_heads,num_kv_heads,head_dim,hidden_size",
    [
        (14, 16, 2, 8, 112),  # Qwen2.5-0.5B ratio (7 -> 8 per KV group)
        (28, 32, 4, 8, 224),  # Qwen2.5-7B ratio (7 -> 8 per KV group)
    ],
)
def test_gqa_head_padding_numerical_equivalence_cpu(
    orig_heads: int,
    padded_heads: int,
    num_kv_heads: int,
    head_dim: int,
    hidden_size: int,
) -> None:
    """Unpadded and padded o_proj(gqa_attn(qkv(x))) match within 1e-6."""
    gen = torch.Generator().manual_seed(42)
    seq_len = 6
    x = torch.randn((seq_len, hidden_size), generator=gen, dtype=torch.float32)
    w_q = torch.randn((orig_heads * head_dim, hidden_size),
                      generator=gen,
                      dtype=torch.float32)
    b_q = torch.randn((orig_heads * head_dim, ),
                      generator=gen,
                      dtype=torch.float32)
    w_k = torch.randn((num_kv_heads * head_dim, hidden_size),
                      generator=gen,
                      dtype=torch.float32)
    w_v = torch.randn((num_kv_heads * head_dim, hidden_size),
                      generator=gen,
                      dtype=torch.float32)
    w_o = torch.randn((hidden_size, orig_heads * head_dim),
                      generator=gen,
                      dtype=torch.float32)

    cfg = _make_padded_cfg(
        orig_heads=orig_heads,
        padded_heads=padded_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    qkv_layer = SimpleNamespace(
        total_num_heads=padded_heads,
        total_num_kv_heads=num_kv_heads,
        head_size=head_dim,
    )
    w_q_pad = vllm_model_wrapper._pad_qkv_loaded_weight(
        qkv_layer, w_q, loaded_shard_id="q", hf_text_cfg=cfg)
    b_q_pad = vllm_model_wrapper._pad_qkv_loaded_weight(
        qkv_layer, b_q, loaded_shard_id="q", hf_text_cfg=cfg)
    w_o_pad = vllm_model_wrapper._pad_row_loaded_weight(
        torch.empty((hidden_size, padded_heads * head_dim)),
        w_o,
        hf_text_cfg=cfg,
    )

    out_unpadded = _gqa_attention_block(
        x,
        w_q,
        b_q,
        w_k,
        w_v,
        w_o,
        num_heads=orig_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    out_padded = _gqa_attention_block(
        x,
        w_q_pad,
        b_q_pad,
        w_k,
        w_v,
        w_o_pad,
        num_heads=padded_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    assert torch.allclose(out_unpadded, out_padded, atol=1e-6, rtol=1e-6)


def test_weight_padding_preserves_axis_order_and_bfloat16() -> None:
    """Uses non-uniform arange bfloat16 tensors to catch axis-swap bugs."""
    cfg = _make_padded_cfg(orig_heads=14,
                           padded_heads=16,
                           num_kv_heads=2,
                           head_dim=4)
    qkv_layer = SimpleNamespace(
        total_num_heads=16,
        total_num_kv_heads=2,
        head_size=4,
    )

    # 2D Q weight
    orig_q = torch.arange(14 * 4 * 8, dtype=torch.bfloat16).reshape(14 * 4, 8)
    padded_q = vllm_model_wrapper._pad_qkv_loaded_weight(
        qkv_layer, orig_q, loaded_shard_id="q", hf_text_cfg=cfg)
    assert padded_q.dtype == torch.bfloat16
    assert tuple(padded_q.shape) == (16 * 4, 8)
    grouped_q = padded_q.reshape(2, 8, 4, 8)
    expected_q = orig_q.reshape(2, 7, 4, 8)
    assert torch.equal(grouped_q[:, :7], expected_q)
    assert torch.all(grouped_q[:, 7:] == 0)

    # 1D Q bias
    orig_b = torch.arange(14 * 4, dtype=torch.bfloat16)
    padded_b = vllm_model_wrapper._pad_qkv_loaded_weight(
        qkv_layer, orig_b, loaded_shard_id="q", hf_text_cfg=cfg)
    assert padded_b.dtype == torch.bfloat16
    assert tuple(padded_b.shape) == (16 * 4, )
    grouped_b = padded_b.reshape(2, 8, 4)
    assert torch.equal(grouped_b[:, :7], orig_b.reshape(2, 7, 4))
    assert torch.all(grouped_b[:, 7:] == 0)

    # 2D Row (o_proj) weight
    orig_o = torch.arange(8 * 14 * 4, dtype=torch.bfloat16).reshape(8, 14 * 4)
    row_param = torch.empty((8, 16 * 4), dtype=torch.bfloat16)
    padded_o = vllm_model_wrapper._pad_row_loaded_weight(
        row_param, orig_o, hf_text_cfg=cfg)
    assert padded_o.dtype == torch.bfloat16
    assert tuple(padded_o.shape) == (8, 16 * 4)
    grouped_o = padded_o.reshape(8, 2, 8, 4)
    assert torch.equal(grouped_o[:, :, :7], orig_o.reshape(8, 2, 7, 4))
    assert torch.all(grouped_o[:, :, 7:] == 0)


def test_context_manager_patches_and_restores_loaders() -> None:
    """Context manager wraps v1/v2 loaders only inside the with-block."""
    orig_targets = (
        vllm_linear.QKVParallelLinear.weight_loader,
        vllm_linear.QKVParallelLinear.weight_loader_v2,
        vllm_linear.RowParallelLinear.weight_loader,
        vllm_linear.RowParallelLinear.weight_loader_v2,
    )

    # Inactive config is a complete no-op.
    unpadded_cfg = SimpleNamespace(num_attention_heads=16,
                                   num_key_value_heads=2,
                                   head_dim=4)
    with vllm_model_wrapper._gqa_head_padding_weight_loaders(unpadded_cfg):
        assert (
            vllm_linear.QKVParallelLinear.weight_loader,
            vllm_linear.QKVParallelLinear.weight_loader_v2,
            vllm_linear.RowParallelLinear.weight_loader,
            vllm_linear.RowParallelLinear.weight_loader_v2,
        ) == orig_targets
        assert vllm_model_wrapper._GQA_HEAD_PADDING_HF_TEXT_CONFIG.get() is None

    # Active config patches all 4 loaders and restores them on exit & error.
    padded_cfg = _make_padded_cfg()
    with vllm_model_wrapper._gqa_head_padding_weight_loaders(padded_cfg):
        inside_targets = (
            vllm_linear.QKVParallelLinear.weight_loader,
            vllm_linear.QKVParallelLinear.weight_loader_v2,
            vllm_linear.RowParallelLinear.weight_loader,
            vllm_linear.RowParallelLinear.weight_loader_v2,
        )
        assert all(a is not b for a, b in zip(orig_targets, inside_targets))
        assert all(
            a.__name__ == b.__name__
            for a, b in zip(orig_targets, inside_targets))
        assert (vllm_model_wrapper._GQA_HEAD_PADDING_HF_TEXT_CONFIG.get()
                is padded_cfg)

    assert (
        vllm_linear.QKVParallelLinear.weight_loader,
        vllm_linear.QKVParallelLinear.weight_loader_v2,
        vllm_linear.RowParallelLinear.weight_loader,
        vllm_linear.RowParallelLinear.weight_loader_v2,
    ) == orig_targets
    assert vllm_model_wrapper._GQA_HEAD_PADDING_HF_TEXT_CONFIG.get() is None

    # Verify restoration even when an exception occurs inside the context.
    with pytest.raises(RuntimeError, match="boom"):
        with vllm_model_wrapper._gqa_head_padding_weight_loaders(padded_cfg):
            raise RuntimeError("boom")
    assert (
        vllm_linear.QKVParallelLinear.weight_loader,
        vllm_linear.QKVParallelLinear.weight_loader_v2,
        vllm_linear.RowParallelLinear.weight_loader,
        vllm_linear.RowParallelLinear.weight_loader_v2,
    ) == orig_targets
    assert vllm_model_wrapper._GQA_HEAD_PADDING_HF_TEXT_CONFIG.get() is None


def test_wrapped_weight_loaders_v1_v2_and_passthroughs() -> None:
    """Exercises weight_loader and weight_loader_v2 with ContextVar lookup."""
    padded_cfg = _make_padded_cfg(orig_heads=14,
                                  padded_heads=16,
                                  num_kv_heads=2,
                                  head_dim=4)
    qkv_layer = SimpleNamespace(
        total_num_heads=16,
        total_num_kv_heads=2,
        head_size=4,
    )
    seen: list[tuple[str, tuple[int, ...], object]] = []

    def fake_qkv_v1(self, param, loaded_weight, loaded_shard_id=None):
        seen.append(("qkv_v1", tuple(loaded_weight.shape), loaded_shard_id))
        return loaded_weight

    def fake_qkv_v2(self, param, loaded_weight, loaded_shard_id=None):
        seen.append(("qkv_v2", tuple(loaded_weight.shape), loaded_shard_id))
        return loaded_weight

    def fake_row_v1(self, param, loaded_weight):
        seen.append(("row_v1", tuple(loaded_weight.shape), None))
        return loaded_weight

    def fake_row_v2(self, param, loaded_weight):
        seen.append(("row_v2", tuple(loaded_weight.shape), None))
        return loaded_weight

    with (
            patch.object(vllm_linear.QKVParallelLinear, "weight_loader",
                         fake_qkv_v1),
            patch.object(vllm_linear.QKVParallelLinear, "weight_loader_v2",
                         fake_qkv_v2),
            patch.object(vllm_linear.RowParallelLinear, "weight_loader",
                         fake_row_v1),
            patch.object(vllm_linear.RowParallelLinear, "weight_loader_v2",
                         fake_row_v2),
    ):
        with vllm_model_wrapper._gqa_head_padding_weight_loaders(padded_cfg):
            q_w = torch.arange(14 * 4 * 8, dtype=torch.bfloat16).reshape(
                14 * 4, 8)
            k_w = torch.arange(2 * 4 * 8, dtype=torch.bfloat16).reshape(
                2 * 4, 8)
            v_w = torch.arange(2 * 4 * 8, dtype=torch.bfloat16).reshape(
                2 * 4, 8)
            o_w = torch.arange(8 * 14 * 4, dtype=torch.bfloat16).reshape(
                8, 14 * 4)
            down_w = torch.arange(8 * 14 * 4, dtype=torch.bfloat16).reshape(
                8, 14 * 4)
            row_bias = torch.arange(8, dtype=torch.bfloat16)

            qkv_param = torch.empty((16 * 4, 8), dtype=torch.bfloat16)
            row_param = torch.empty((8, 16 * 4), dtype=torch.bfloat16)
            down_param = torch.empty((8, 14 * 4), dtype=torch.bfloat16)

            vllm_linear.QKVParallelLinear.weight_loader(
                qkv_layer, qkv_param, q_w, "q")
            vllm_linear.QKVParallelLinear.weight_loader_v2(
                qkv_layer, qkv_param, q_w, "q")
            # K and V shards pass through untouched.
            out_k = vllm_linear.QKVParallelLinear.weight_loader(
                qkv_layer, qkv_param, k_w, "k")
            out_v = vllm_linear.QKVParallelLinear.weight_loader_v2(
                qkv_layer, qkv_param, v_w, "v")
            assert out_k is k_w
            assert out_v is v_w

            # RowParallelLinear pads o_proj via ContextVar (hf_text_cfg=None).
            vllm_linear.RowParallelLinear.weight_loader(
                object(), row_param, o_w)
            vllm_linear.RowParallelLinear.weight_loader_v2(
                object(), row_param, o_w)

            # down_proj and 1D row bias pass through untouched.
            out_down = vllm_linear.RowParallelLinear.weight_loader(
                object(), down_param, down_w)
            out_bias = vllm_linear.RowParallelLinear.weight_loader_v2(
                object(), torch.empty((8, ), dtype=torch.bfloat16), row_bias)
            assert out_down is down_w
            assert out_bias is row_bias

            # Fused QKV (loaded_shard_id=None) fails fast.
            fused_qkv = torch.zeros(((14 + 2 + 2) * 4, 8),
                                    dtype=torch.bfloat16)
            with pytest.raises(ValueError, match="fused QKV"):
                vllm_linear.QKVParallelLinear.weight_loader(
                    qkv_layer, qkv_param, fused_qkv, None)

    assert seen == [
        ("qkv_v1", (16 * 4, 8), "q"),
        ("qkv_v2", (16 * 4, 8), "q"),
        ("qkv_v1", (2 * 4, 8), "k"),
        ("qkv_v2", (2 * 4, 8), "v"),
        ("row_v1", (8, 16 * 4), None),
        ("row_v2", (8, 16 * 4), None),
        ("row_v1", (8, 14 * 4), None),
        ("row_v2", (8, ), None),
    ]


def test_pad_qkv_and_row_inactive_without_padding_spec() -> None:
    """Outside a padded context, mismatched shapes are never silently padded."""
    qkv_layer = SimpleNamespace(total_num_heads=16,
                                total_num_kv_heads=2,
                                head_size=4)
    q_w = torch.arange(14 * 4 * 8, dtype=torch.bfloat16).reshape(14 * 4, 8)
    o_w = torch.arange(8 * 14 * 4, dtype=torch.bfloat16).reshape(8, 14 * 4)
    row_param = torch.empty((8, 16 * 4), dtype=torch.bfloat16)

    assert vllm_model_wrapper._pad_qkv_loaded_weight(
        qkv_layer, q_w, loaded_shard_id="q") is q_w
    assert vllm_model_wrapper._pad_row_loaded_weight(row_param, o_w) is o_w


def test_load_weights_binds_draft_model_config_for_speculative_decoding(
) -> None:
    """VllmModelWrapper(is_draft_model=True).load_weights() binds draft config."""
    target_hf_cfg = SimpleNamespace(
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=64,
    )
    draft_hf_cfg = _make_padded_cfg(orig_heads=14,
                                    padded_heads=16,
                                    num_kv_heads=2,
                                    head_dim=4)

    class _FakeVllmConfig:

        def __init__(self):
            self.device_config = SimpleNamespace(device="tpu", slice=None)
            self.compilation_config = SimpleNamespace(
                static_forward_context={},
                static_all_moe_layers=[],
            )
            self.model_config = SimpleNamespace(
                dtype=torch.bfloat16,
                hf_text_config=target_hf_cfg,
                hf_config=target_hf_cfg,
                uses_mrope=False,
                max_model_len=128,
                is_multimodal_model=False,
            )
            self.speculative_config = SimpleNamespace(
                method="draft_model",
                draft_model_config=SimpleNamespace(
                    dtype=torch.bfloat16,
                    hf_text_config=draft_hf_cfg,
                    hf_config=draft_hf_cfg,
                ),
            )
            self.parallel_config = SimpleNamespace(
                enable_expert_parallel=False)
            self.load_config = SimpleNamespace(load_format="auto")
            self.lora_config = None
            self.quant_config = None

    observed: dict[str, object] = {}

    def fake_vllm_get_model(*, vllm_config, model_config):
        active_cfg = vllm_model_wrapper._GQA_HEAD_PADDING_HF_TEXT_CONFIG.get()
        active_heads = getattr(active_cfg, "num_attention_heads", None)
        observed["active_cfg_unpadded"] = (active_heads.unpadded_num_heads
                                           if isinstance(
                                               active_heads, _PaddedNumHeads)
                                           else None)
        observed["active_cfg_padded"] = active_heads
        # Verify _pad_row_loaded_weight(..., hf_text_cfg=None) pads using the
        # draft config rather than the unpadded target config.
        o_w = torch.arange(8 * 14 * 4, dtype=torch.bfloat16).reshape(8, 14 * 4)
        padded_o = vllm_model_wrapper._pad_row_loaded_weight(
            torch.empty((8, 16 * 4), dtype=torch.bfloat16),
            o_w,
            hf_text_cfg=None,
        )
        observed["padded_o_shape"] = tuple(padded_o.shape)
        dummy_model = torch.nn.Linear(4, 4)
        return dummy_model

    wrapper = object.__new__(vllm_model_wrapper.VllmModelWrapper)
    wrapper.vllm_config = _FakeVllmConfig()
    wrapper.rng = MagicMock()
    wrapper.mesh = MagicMock()
    wrapper.is_draft_model = True
    wrapper._mm_encoder_jit_manager = None

    with (
            patch.object(vllm_model_wrapper, "vllm_get_model",
                         fake_vllm_get_model),
            patch.object(vllm_model_wrapper, "shard_model_to_tpu",
                         return_value={}),
            patch.object(vllm_model_wrapper, "set_current_vllm_config",
                         return_value=vllm_model_wrapper.nullcontext()),
            patch.object(vllm_model_wrapper.transformers_backend,
                         "global_view",
                         return_value=vllm_model_wrapper.nullcontext()),
            patch.object(vllm_model_wrapper.jax, "devices",
                         return_value=[MagicMock()]),
            patch.object(vllm_model_wrapper.jax, "default_device",
                         return_value=vllm_model_wrapper.nullcontext()),
            patch.object(vllm_model_wrapper, "is_pooling_model",
                         return_value=False),
            patch.object(vllm_model_wrapper, "apply_model_specific_patches"),
            patch.object(vllm_model_wrapper, "jax_view", return_value={}),
            patch.object(vllm_model_wrapper,
                         "maybe_create_mm_encoder_jit_manager",
                         return_value=None),
            patch.object(vllm_model_wrapper.vllm_envs,
                         "VLLM_TPU_USING_PATHWAYS", False),
    ):
        wrapper.load_weights()

    assert observed == {
        "active_cfg_unpadded": 14,
        "active_cfg_padded": 16,
        "padded_o_shape": (8, 16 * 4),
    }
    # ContextVar is reset after load_weights() exits.
    assert vllm_model_wrapper._GQA_HEAD_PADDING_HF_TEXT_CONFIG.get() is None


def test_real_vllm_qkv_and_row_parallel_linear_weight_loaders() -> None:
    """Exercises real VllmQKVParallelLinear (with KV replication) and
    RowParallelLinear loaders through _gqa_head_padding_weight_loaders."""
    from vllm.distributed.parallel_state import (
        ensure_model_parallel_initialized, init_distributed_environment)

    from tpu_inference.layers.vllm.custom_ops.linear import (
        VllmQKVParallelLinear)

    if not torch.distributed.is_initialized():
        temp_file = tempfile.mkstemp()[1]
        init_distributed_environment(
            1,
            0,
            local_rank=0,
            distributed_init_method=f"file://{temp_file}",
            backend="gloo",
        )
        ensure_model_parallel_initialized(1, 1)

    orig_heads = 14
    padded_heads = 16
    num_kv_heads = 2
    head_dim = 4
    hidden_size = 8
    padded_cfg = _make_padded_cfg(orig_heads=orig_heads,
                                  padded_heads=padded_heads,
                                  num_kv_heads=num_kv_heads,
                                  head_dim=head_dim)

    fake_vllm_cfg = MagicMock()
    fake_vllm_cfg.quant_config.mesh.shape = {"model": 8}

    q_w = torch.arange(1,
                       orig_heads * head_dim * hidden_size + 1,
                       dtype=torch.float32).reshape(orig_heads * head_dim,
                                                    hidden_size)
    q_b = torch.arange(1, orig_heads * head_dim + 1, dtype=torch.float32)
    k_w = torch.arange(1,
                       num_kv_heads * head_dim * hidden_size + 1,
                       dtype=torch.float32).reshape(num_kv_heads * head_dim,
                                                    hidden_size)
    v_w = torch.arange(101,
                       101 + num_kv_heads * head_dim * hidden_size,
                       dtype=torch.float32).reshape(num_kv_heads * head_dim,
                                                    hidden_size)
    o_w = torch.arange(1,
                       hidden_size * orig_heads * head_dim + 1,
                       dtype=torch.float32).reshape(hidden_size,
                                                    orig_heads * head_dim)

    with (
            patch(
                "tpu_inference.layers.vllm.custom_ops.linear."
                "get_current_vllm_config",
                return_value=fake_vllm_cfg,
            ),
            vllm_model_wrapper._gqa_head_padding_weight_loaders(padded_cfg),
    ):
        qkv = VllmQKVParallelLinear(
            hidden_size=hidden_size,
            head_size=head_dim,
            total_num_heads=padded_heads,
            total_num_kv_heads=num_kv_heads,
            bias=True,
            params_dtype=torch.float32,
        )
        o_proj = vllm_linear.RowParallelLinear(
            input_size=padded_heads * head_dim,
            output_size=hidden_size,
            bias=False,
            params_dtype=torch.float32,
        )

        assert qkv.num_kv_head_replicas == 4
        assert qkv.total_num_kv_heads == num_kv_heads
        assert qkv.num_kv_heads == num_kv_heads * 4

        qkv.weight.weight_loader(qkv.weight, q_w, "q")
        qkv.bias.weight_loader(qkv.bias, q_b, "q")
        qkv.weight.weight_loader(qkv.weight, k_w, "k")
        qkv.weight.weight_loader(qkv.weight, v_w, "v")
        o_proj.weight.weight_loader(o_proj.weight, o_w)

    q_size = padded_heads * head_dim
    kv_replicated_size = num_kv_heads * 4 * head_dim

    loaded_q = qkv.weight.data[:q_size].reshape(num_kv_heads, 8, head_dim,
                                                hidden_size)
    assert torch.equal(
        loaded_q[:, :7],
        q_w.reshape(num_kv_heads, 7, head_dim, hidden_size),
    )
    assert torch.all(loaded_q[:, 7] == 0)

    loaded_q_bias = qkv.bias.data[:q_size].reshape(num_kv_heads, 8, head_dim)
    assert torch.equal(loaded_q_bias[:, :7],
                       q_b.reshape(num_kv_heads, 7, head_dim))
    assert torch.all(loaded_q_bias[:, 7] == 0)

    expected_k = k_w.reshape(num_kv_heads, head_dim,
                             hidden_size).repeat_interleave(4, dim=0).reshape(
                                 kv_replicated_size, hidden_size)
    expected_v = v_w.reshape(num_kv_heads, head_dim,
                             hidden_size).repeat_interleave(4, dim=0).reshape(
                                 kv_replicated_size, hidden_size)
    assert torch.equal(qkv.weight.data[q_size:q_size + kv_replicated_size],
                       expected_k)
    assert torch.equal(
        qkv.weight.data[q_size + kv_replicated_size:q_size +
                        2 * kv_replicated_size],
        expected_v,
    )

    loaded_o = o_proj.weight.data.reshape(hidden_size, num_kv_heads, 8,
                                          head_dim)
    assert torch.equal(
        loaded_o[:, :, :7],
        o_w.reshape(hidden_size, num_kv_heads, 7, head_dim),
    )
    assert torch.all(loaded_o[:, :, 7] == 0)
