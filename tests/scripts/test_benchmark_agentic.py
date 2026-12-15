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

import argparse
import asyncio
import importlib.util
import json
import random
from pathlib import Path

import pytest

_SCRIPT_PATH = (Path(__file__).parents[2] / "scripts" / "vllm" /
                "benchmarking" / "agentic_benchmark" / "benchmark_agentic.py")
_SPEC = importlib.util.spec_from_file_location("benchmark_agentic",
                                               _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
ba = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ba)


def _report_args(**overrides) -> argparse.Namespace:
    defaults = {
        "time_between_batches": 0.0,
        "concurrency": 4,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _turn_stat(**overrides) -> dict:
    stat = {
        "batch_idx": 0,
        "group_idx": 0,
        "stream_idx": 0,
        "traj_id": "b0_g0_s0",
        "turn": 1,
        "num_turns": 1,
        "start_time_s": 0.0,
        "end_time_s": 1.0,
        "model_time_s": 1.0,
        "tool_time_s": 0.0,
        "ttft_ms": 200.0,
        "tpot_ms": 20.0,
        "total_time_ms": 1000.0,
        "output_tokens": 50,
        "input_history_tokens": 4000,
        "cached_tokens": None,
        "success": True,
        "response_text": "ok",
    }
    stat.update(overrides)
    return stat


def test_print_report_no_cached_tokens_does_not_claim_hits(capsys):
    """Random Turn-1 TTFTs without cached_tokens must not report (G-1)/G hits."""
    rng = random.Random(0)
    stats = [
        _turn_stat(group_idx=g,
                   stream_idx=i,
                   ttft_ms=rng.uniform(900.0, 1100.0)) for g in range(4)
        for i in range(16)
    ]

    ba.print_report(stats, 10.0, _report_args())
    out = capsys.readouterr().out

    assert "not reported by server" in out
    assert "--enable-prompt-tokens-details" in out
    assert "Turn 1 - Slowest in Group" in out
    assert "Turn 1 - Rest of Group" in out
    assert "60/64" not in out
    assert "93.75%" not in out
    assert "Prefix Cache Speedup" not in out


def test_print_report_token_weighted_cached_tokens(capsys):
    """Turn 1 and Turns 2+ use token-weighted ratios and ignore failed turns."""
    # Unequal Turn-1 prompt lengths distinguish token weighting (4500/8000 =
    # 56.25%) from an unweighted mean of per-turn rates ((0% + 75%)/2 = 37.5%).
    stats = [
        _turn_stat(stream_idx=0,
                   ttft_ms=1000.0,
                   input_history_tokens=2000,
                   cached_tokens=0),
        _turn_stat(stream_idx=1,
                   ttft_ms=200.0,
                   input_history_tokens=6000,
                   cached_tokens=4500),
        _turn_stat(stream_idx=2,
                   success=False,
                   input_history_tokens=0,
                   cached_tokens=None,
                   error="TimeoutError"),
        _turn_stat(turn=2, input_history_tokens=5000, cached_tokens=4000),
    ]

    ba.print_report(stats, 5.0, _report_args(concurrency=1))
    out = capsys.readouterr().out

    assert "Turn 1 Prefix Cache Hits:" in out
    assert "4,500/8,000 tokens (56.25%)" in out
    assert "Turns 2+ Prefix Cache Hits:" in out
    assert "4,000/5,000 tokens (80.00%)" in out


def test_print_report_zero_cached_tokens(capsys):
    """Prefix caching off with details enabled reports 0.00% hits."""
    stats = [
        _turn_stat(stream_idx=i,
                   ttft_ms=900.0 + i * 10.0,
                   input_history_tokens=2000,
                   cached_tokens=0) for i in range(4)
    ]

    ba.print_report(stats, 2.0, _report_args(concurrency=1))
    out = capsys.readouterr().out

    assert "0/8,000 tokens (0.00%)" in out


@pytest.mark.parametrize(
    "usage,expected",
    [
        (None, None),
        ({}, None),
        ({
            "prompt_tokens_details": None
        }, None),
        ({
            "prompt_tokens_details": {}
        }, None),
        ({
            "prompt_tokens_details": {
                "cached_tokens": None
            }
        }, None),
        ({
            "prompt_tokens_details": {
                "cached_tokens": True
            }
        }, None),
        ({
            "prompt_tokens_details": {
                "cached_tokens": -1
            }
        }, None),
        ({
            "prompt_tokens": 100,
            "prompt_tokens_details": {
                "cached_tokens": 150
            }
        }, None),
        ({
            "prompt_tokens": 100,
            "prompt_tokens_details": {
                "cached_tokens": 0
            }
        }, 0),
        ({
            "prompt_tokens": 4000,
            "prompt_tokens_details": {
                "cached_tokens": 3584
            }
        }, 3584),
    ],
)
def test_extract_cached_tokens(usage, expected):
    assert ba.extract_cached_tokens(usage) == expected


def test_format_prefix_cache_hit_rate_partial_and_invalid():
    assert ba.format_prefix_cache_hit_rate([]) == "N/A"
    assert ba.format_prefix_cache_hit_rate([
        _turn_stat(input_history_tokens=0, cached_tokens=0)
    ]) == "N/A"
    assert "not reported by server" in ba.format_prefix_cache_hit_rate([
        _turn_stat(input_history_tokens=4000, cached_tokens=None),
        _turn_stat(input_history_tokens=4000, cached_tokens=-5),
        _turn_stat(input_history_tokens=4000, cached_tokens=5000),
    ])

    # Partial reporting computes ratio strictly over reporting turns.
    partial = ba.format_prefix_cache_hit_rate([
        _turn_stat(input_history_tokens=4000, cached_tokens=None),
        _turn_stat(input_history_tokens=4000, cached_tokens=3000),
    ])
    assert partial == "3,000/4,000 tokens (75.00%; measured on 1/2 turns)"


def test_run_grpo_stream_extracts_cached_tokens():
    """End-to-end streaming SSE usage payload populates stat['cached_tokens']."""
    sse_lines = [
        b'data: {"choices": [{"delta": {"content": "hi"}}]}\n',
        (b'data: {"choices": [], "usage": {"prompt_tokens": 4000, '
         b'"completion_tokens": 2, "prompt_tokens_details": '
         b'{"cached_tokens": 3072}}}\n'),
        b"data: [DONE]\n",
    ]

    class _FakeContent:

        def __aiter__(self):
            self._it = iter(sse_lines)
            return self

        async def __anext__(self):
            try:
                return next(self._it)
            except StopIteration:
                raise StopAsyncIteration

    class _FakeResponse:
        status = 200
        content = _FakeContent()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    class _FakeSession:

        def post(self, *args, **kwargs):
            return _FakeResponse()

    class _FakeTokenizer:

        def encode(self, text, add_special_tokens=False):
            return text.split()

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(i) for i in ids)

    args = _report_args(
        turns_min=1,
        turns_max=1,
        output_len_min=2,
        output_len_max=2,
        temperature=0.0,
        ignore_eos=False,
        tool_time_min=0.0,
        tool_time_max=0.0,
        save_responses_file=None,
    )
    stats = asyncio.run(
        ba.run_grpo_stream(
            session=_FakeSession(),
            url="http://localhost:8000/v1/chat/completions",
            model="test-model",
            tokenizer=_FakeTokenizer(),
            initial_prompt="hello",
            stream_idx=0,
            group_idx=0,
            args=args,
            spec={"out_lens": [2], "obs_lens": [0], "tool_times": [0.0]},
            batch_idx=0,
            bench_start_time=0.0,
        ))
    assert len(stats) == 1
    assert stats[0]["success"] is True
    assert stats[0]["input_history_tokens"] == 4000
    assert stats[0]["cached_tokens"] == 3072


def test_saved_records_include_cached_tokens(tmp_path):
    responses_path = tmp_path / "responses.jsonl"
    traj_path = tmp_path / "trajectories.jsonl"
    args = _report_args(
        save_responses_file=str(responses_path),
        save_trajectory_file=str(traj_path),
    )
    stat = _turn_stat(cached_tokens=2048)

    ba.record_response_turn(stat, args)
    ba.save_trajectory_metrics([stat], 1.0, 1, 0.0, 1, [0.0], args)

    resp_rec = json.loads(responses_path.read_text(encoding="utf-8").strip())
    assert resp_rec["cached_tokens"] == 2048

    traj_lines = [
        json.loads(line)
        for line in traj_path.read_text(encoding="utf-8").splitlines()
    ]
    turn_recs = [r for r in traj_lines if r.get("type") == "turn"]
    assert len(turn_recs) == 1
    assert turn_recs[0]["cached_tokens"] == 2048
