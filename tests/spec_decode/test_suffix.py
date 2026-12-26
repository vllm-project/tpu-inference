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

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec

from tpu_inference.layers.common.sharding import ShardingAxisName
from tpu_inference.runner.speculative_decoding_manager import \
    SpeculativeDecodingManager
from tpu_inference.spec_decode.jax.suffix import (PLACEHOLDER_TOKEN_ID,
                                                  TpuSuffixProposer)


def _make_mesh(dp_size: int = 1):
    devices = np.array(jax.devices()[:dp_size]).reshape((dp_size, 1))
    return jax.sharding.Mesh(devices,
                             axis_names=(ShardingAxisName.ATTN_DATA, "model"))


def _make_mock_runner(mesh, max_num_reqs=4, max_prompt_len=1024, dp_size=1):
    input_batch = SimpleNamespace(
        num_reqs=0,
        req_ids=[],
        token_ids_cpu=np.zeros((max_num_reqs, max_prompt_len), dtype=np.int32),
        num_prompt_tokens=np.zeros((max_num_reqs, ), dtype=np.int32),
    )
    return SimpleNamespace(
        mesh=mesh,
        max_num_reqs=max_num_reqs,
        dp_size=dp_size,
        input_batch=input_batch,
    )


def _make_vllm_config(num_spec=3, vocab_size=50000, max_cached_reqs=None):
    spec_cfg = SimpleNamespace(
        method="suffix",
        num_speculative_tokens=num_spec,
        suffix_decoding_max_tree_depth=24,
        suffix_decoding_max_cached_requests=max_cached_reqs,
    )
    model_cfg = SimpleNamespace(get_vocab_size=lambda: vocab_size)
    return SimpleNamespace(speculative_config=spec_cfg, model_config=model_cfg)


def _set_batch(runner, req_prompts: list[tuple[str, list[int]]]):
    runner.input_batch.num_reqs = len(req_prompts)
    runner.input_batch.req_ids = [rid for rid, _ in req_prompts]
    runner.input_batch.token_ids_cpu.fill(0)
    runner.input_batch.num_prompt_tokens.fill(0)
    for i, (_, toks) in enumerate(req_prompts):
        runner.input_batch.token_ids_cpu[i, :len(toks)] = np.asarray(
            toks, dtype=np.int32)
        runner.input_batch.num_prompt_tokens[i] = len(toks)


def _make_step_inputs(mesh, num_reqs, accepted_per_req, num_spec=3):
    """Build (spec_decode_metadata, sampled_output) matching runner layout."""
    d1 = NamedSharding(mesh, PartitionSpec(ShardingAxisName.ATTN_DATA))
    draft_lengths = np.zeros((num_reqs, ), dtype=np.int32)
    main_chunks = []
    bonus = np.full((num_reqs, ), PLACEHOLDER_TOKEN_ID, dtype=np.int32)
    for i, toks in enumerate(accepted_per_req):
        if len(toks) == 0:
            draft_lengths[i] = 0
        elif len(toks) == 1:
            draft_lengths[i] = 0
            bonus[i] = toks[0]
        else:
            n_main = len(toks) - 1
            draft_lengths[i] = n_main
            main_chunks.extend(toks[:n_main])
            bonus[i] = toks[-1]
    sampled = np.asarray(main_chunks + bonus.tolist(), dtype=np.int32)
    meta = SimpleNamespace(
        draft_lengths=jax.device_put(draft_lengths, d1),
        req_indices_dp={0: list(range(num_reqs))},
    )
    return meta, jax.device_put(sampled, d1)


def test_self_history_suffix_match_and_fallback(monkeypatch):
    monkeypatch.setenv("TPU_SUFFIX_REQ_WINDOW", "128")
    monkeypatch.setenv("TPU_SUFFIX_CORP_WINDOW", "128")
    mesh = _make_mesh()
    runner = _make_mock_runner(mesh, max_num_reqs=4)
    vllm_cfg = _make_vllm_config(num_spec=3)
    proposer = TpuSuffixProposer(vllm_cfg, runner)
    proposer.load_model()

    # Prompt contains pattern [10, 20, 30, 40, 50, 60] early on and ends with [10, 20].
    prompt = [10, 20, 30, 40, 50, 60, 70, 71, 72, 73, 10, 20]
    _set_batch(runner, [("r0", prompt)])
    # Emit token 30 -> tail is [..., 10, 20, 30], should match [10, 20, 30] -> draft [40, 50, 60].
    meta, sampled = _make_step_inputs(mesh, 1, [[30]], num_spec=3)
    drafts, lens = proposer.propose_on_tpu_with_lens(meta, sampled, [])
    assert np.asarray(drafts)[0].tolist() == [40, 50, 60]
    assert int(np.asarray(lens)[0]) >= 3

    # Emit an unseen token 9999 -> no match -> falls back to repeating last token 9999.
    meta, sampled = _make_step_inputs(mesh, 1, [[9999]], num_spec=3)
    drafts, lens = proposer.propose_on_tpu_with_lens(meta, sampled, [])
    assert np.asarray(drafts)[0].tolist() == [9999, 9999, 9999]
    assert int(np.asarray(lens)[0]) == 0


def test_live_sibling_sharing_and_corpus_archive_with_prompt_bridge(
        monkeypatch):
    monkeypatch.setenv("TPU_SUFFIX_REQ_WINDOW", "128")
    monkeypatch.setenv("TPU_SUFFIX_CORP_WINDOW", "256")
    mesh = _make_mesh()
    runner = _make_mock_runner(mesh, max_num_reqs=4)
    vllm_cfg = _make_vllm_config(num_spec=3)
    proposer = TpuSuffixProposer(vllm_cfg, runner)
    proposer.load_model()

    shared_prompt = [101, 102, 103, 104, 105, 106, 107, 108]
    _set_batch(runner, [("sib0", shared_prompt), ("sib1", shared_prompt)])

    # Step 1: sib0 generates [200, 201, 202, 203], while sib1 is still on prefill (discarded).
    meta, sampled = _make_step_inputs(mesh,
                                      2, [[200, 201, 202, 203], [999]],
                                      num_spec=3)
    proposer.propose_on_tpu(meta, sampled, [1])

    # Step 2: sib1 emits [200] -> should match live peer sib0 and draft [201, 202, 203].
    meta, sampled = _make_step_inputs(mesh, 2, [[204], [200]], num_spec=3)
    drafts, lens = proposer.propose_on_tpu_with_lens(meta, sampled, [])
    assert np.asarray(drafts)[1].tolist() == [201, 202, 203]
    assert int(np.asarray(lens)[1]) >= 1

    # Step 3: Both finish and a brand-new request with the same prompt arrives.
    # The 3-token prompt bridge [106, 107, 108] archived ahead of sib0's output
    # lets req2 draft [200, 201, 202] immediately after its prompt ends!
    _set_batch(runner, [("req2", shared_prompt)])
    meta, sampled = _make_step_inputs(mesh, 1, [[]], num_spec=3)
    drafts, lens = proposer.propose_on_tpu_with_lens(meta, sampled, [])
    assert np.asarray(drafts)[0].tolist() == [200, 201, 202]
    assert int(np.asarray(lens)[0]) >= 3


def test_vlm_image_pad_prefix_group_separation(monkeypatch):
    """Distinct VLM prompts with long shared <|image_pad|> prefixes must not collide."""
    monkeypatch.setenv("TPU_SUFFIX_REQ_WINDOW", "1024")
    monkeypatch.setenv("TPU_SUFFIX_CORP_WINDOW", "256")
    mesh = _make_mesh()
    runner = _make_mock_runner(mesh, max_num_reqs=4, max_prompt_len=1024)
    vllm_cfg = _make_vllm_config(num_spec=3)
    proposer = TpuSuffixProposer(vllm_cfg, runner)

    image_pads = [151655] * 512
    prompt_a = [151644, 8948, 151645] + image_pads + [10, 20, 30, 40]
    prompt_b = [151644, 8948, 151645] + image_pads + [50, 60, 70, 80]

    g_a1 = proposer._get_group_slot("req_a1",
                                    np.asarray(prompt_a, dtype=np.int32))
    g_a2 = proposer._get_group_slot("req_a2",
                                    np.asarray(prompt_a, dtype=np.int32))
    g_b1 = proposer._get_group_slot("req_b1",
                                    np.asarray(prompt_b, dtype=np.int32))

    assert g_a1 == g_a2
    assert g_a1 != g_b1


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_speculative_decoding_manager_suffix_dispatch(monkeypatch,
                                                      async_scheduling):
    monkeypatch.setenv("TPU_SUFFIX_REQ_WINDOW", "128")
    monkeypatch.setenv("TPU_SUFFIX_CORP_WINDOW", "128")
    mesh = _make_mesh()
    runner = _make_mock_runner(mesh, max_num_reqs=4)
    vllm_cfg = _make_vllm_config(num_spec=3)
    runner.speculative_config = vllm_cfg.speculative_config
    runner.drafter = TpuSuffixProposer(vllm_cfg, runner)
    runner.drafter.load_model()

    manager = SpeculativeDecodingManager(runner)
    prompt = [5, 6, 7, 8, 9, 10, 11, 12, 13, 5, 6]
    _set_batch(runner, [("r0", prompt)])
    meta, sampled = _make_step_inputs(mesh, 1, [[7]], num_spec=3)

    manager.propose_draft_token_ids(
        sampled_output=sampled,
        logits_indices_selector=np.zeros((1, ), dtype=np.int32),
        last_sampled_token_id=jnp.zeros((1, ), dtype=jnp.int32),
        num_rejected_tokens=jnp.zeros((1, ), dtype=jnp.int32),
        discard_sampled_tokens_req_indices=[],
        aux_hidden_states=None,
        attn_metadata=None,
        async_scheduling=async_scheduling,
        spec_decode_metadata=meta,
    )

    if async_scheduling:
        assert isinstance(manager._draft_token_ids, jax.Array)
        assert np.asarray(manager._draft_token_ids)[0].tolist() == [8, 9, 10]
    else:
        out = manager.take_draft_token_ids()
        assert out is not None
        assert out.req_ids == ["r0"]
        assert out.draft_token_ids[:len(out.req_ids)] == [[8, 9, 10]]


def test_dp2_cross_rank_sibling_sharing(monkeypatch):
    """Under DP=2, siblings on different DP ranks share live drafts via shard_map."""
    if len(jax.devices()) < 2:
        pytest.skip("Requires at least 2 devices for DP=2 test")
    monkeypatch.setenv("TPU_SUFFIX_REQ_WINDOW", "128")
    monkeypatch.setenv("TPU_SUFFIX_CORP_WINDOW", "128")
    mesh = _make_mesh(dp_size=2)
    runner = _make_mock_runner(mesh, max_num_reqs=4, dp_size=2)
    vllm_cfg = _make_vllm_config(num_spec=3)
    proposer = TpuSuffixProposer(vllm_cfg, runner)
    proposer.load_model()

    shared_prompt = [301, 302, 303, 304, 305, 306, 307, 308]
    _set_batch(runner, [("dp0_r0", shared_prompt), ("dp1_r0", shared_prompt)])

    d1 = NamedSharding(mesh, PartitionSpec(ShardingAxisName.ATTN_DATA))
    dl = np.asarray([3, 3], dtype=np.int32)
    s_rank0 = [400, 401, 402, 403]
    s_rank1 = [
        PLACEHOLDER_TOKEN_ID, PLACEHOLDER_TOKEN_ID, PLACEHOLDER_TOKEN_ID, 999
    ]
    meta = SimpleNamespace(
        draft_lengths=jax.device_put(dl, d1),
        req_indices_dp={
            0: [0],
            1: [1]
        },
    )
    proposer.propose_on_tpu(
        meta, jax.device_put(np.asarray(s_rank0 + s_rank1, dtype=np.int32),
                             d1), [1])

    dl2 = np.asarray([0, 0], dtype=np.int32)
    sampled2 = np.asarray([404, 400], dtype=np.int32)
    meta2 = SimpleNamespace(
        draft_lengths=jax.device_put(dl2, d1),
        req_indices_dp={
            0: [0],
            1: [1]
        },
    )
    drafts, lens = proposer.propose_on_tpu_with_lens(
        meta2, jax.device_put(sampled2, d1), [])
    # dp_slot for rank 1 req 0 is 0 + 1 * (4 // 2) = 2.
    assert np.asarray(drafts)[2].tolist() == [401, 402, 403]
    assert int(np.asarray(lens)[2]) >= 1
