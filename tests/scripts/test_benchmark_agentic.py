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
import random

from scripts.vllm.benchmarking.agentic_benchmark import benchmark_agentic


def test_turn1_cache_hits_require_server_usage(capsys):
    rng = random.Random(0)
    stats = [
        dict(success=True,
             turn=1,
             group_idx=g,
             stream_idx=i,
             ttft_ms=rng.uniform(900, 1100),
             tpot_ms=20.0,
             input_history_tokens=4000,
             output_tokens=100) for g in range(4) for i in range(16)
    ]
    args = argparse.Namespace(time_between_batches=0.0, concurrency=4)
    benchmark_agentic.print_report(stats, 10.0, args)
    output = capsys.readouterr().out
    assert "60/64 (93.75%)" not in output
    assert "not reported by server" in output
    assert "Prefix Cache Speedup" not in output

    for stat in stats:
        stat["cached_tokens"] = 0
    benchmark_agentic.print_report(stats, 10.0, args)
    output = capsys.readouterr().out
    assert "0/64 (0.00%)" in output
    assert "Prefix Cache Speedup" not in output

    stats[0]["cached_tokens"] = None
    benchmark_agentic.print_report(stats, 10.0, args)
    assert "not reported by server" in capsys.readouterr().out


def test_turn1_cache_hit_can_be_slowest_request(capsys):
    stats = [
        dict(success=True,
             turn=1,
             group_idx=0,
             stream_idx=i,
             ttft_ms=100 + cached,
             tpot_ms=20.0,
             cached_tokens=cached,
             input_history_tokens=4000,
             output_tokens=100) for i, cached in enumerate([0, 0, 100])
    ]
    args = argparse.Namespace(time_between_batches=0.0, concurrency=1)
    benchmark_agentic.print_report(stats, 10.0, args)
    output = capsys.readouterr().out
    assert "1/3 (33.33%)" in output
    assert "0.50x" in output
