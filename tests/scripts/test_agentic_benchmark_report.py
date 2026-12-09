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
import importlib.util
import random
from pathlib import Path

_SCRIPT = (Path(__file__).parents[2] / "scripts" / "vllm" / "benchmarking" /
           "agentic_benchmark" / "benchmark_agentic.py")
_SPEC = importlib.util.spec_from_file_location("benchmark_agentic", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

format_cache_hit_rate = _MODULE.format_cache_hit_rate
print_report = _MODULE.print_report

_ARGS = argparse.Namespace(time_between_batches=0.0, concurrency=4)


def _stats(cached_tokens, turns=(1, )):
    """4 groups x 16 streams with random TTFTs, i.e. no cache effect."""
    rng = random.Random(0)
    return [
        dict(success=True,
             turn=turn,
             group_idx=g,
             stream_idx=i,
             ttft_ms=rng.uniform(900, 1100),
             tpot_ms=20.0,
             input_history_tokens=4000,
             output_tokens=100,
             cached_tokens=cached_tokens) for g in range(4) for i in range(16)
        for turn in turns
    ]


def test_turn1_hit_rate_does_not_come_from_ttft_rank(capsys):
    # Without server-reported cached tokens, nothing is counted as a hit.
    print_report(_stats(cached_tokens=None), 10.0, _ARGS)
    out = capsys.readouterr().out
    assert "Prefix Cache Hits" not in out
    assert "faster TTFT on hits" not in out
    assert "Turn 1:" in out and "not reported by server" in out


def test_hit_rate_comes_from_cached_tokens(capsys):
    stats = _stats(cached_tokens=0, turns=(1, 2))
    for s in stats:
        if s["turn"] == 1 and s["stream_idx"] > 0:
            s["cached_tokens"] = 3000
        elif s["turn"] == 2:
            s["cached_tokens"] = 4000
    print_report(stats, 10.0, _ARGS)
    out = capsys.readouterr().out
    # Turn 1: 60 of 64 requests have 3000 of 4000 tokens cached.
    assert "Turn 1:                    180,000/256,000 tokens (70.31%)" in out
    assert "Turns 2+:                  256,000/256,000 tokens (100.00%)" in out


def test_format_cache_hit_rate():
    assert format_cache_hit_rate([]) == "N/A"
    stats = [
        dict(cached_tokens=0, input_history_tokens=100),
        dict(cached_tokens=None, input_history_tokens=100),
    ]
    assert format_cache_hit_rate(stats).startswith("not reported by server")
    stats[1]["cached_tokens"] = 50
    assert format_cache_hit_rate(stats) == "50/200 tokens (25.00%)"
    assert format_cache_hit_rate(
        [dict(cached_tokens=0,
              input_history_tokens=0)]) == "0/0 tokens (0.00%)"
