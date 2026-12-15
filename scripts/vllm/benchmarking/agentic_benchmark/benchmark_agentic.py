# SPDX-License-Identifier: Apache-2.0
"""Inference benchmark to model large-scale async RL training with GRPO in vLLM.

This script simulates a continuous stream of GRPO training requests:
- A prompt of 4k-16k tokens is shared across a group of g=16 streams.
- Each stream is a multi-turn conversation (10-100 turns).
- Each turn generates 200-2k tokens, followed by a simulated environment
  response of 10-100 tokens.
- Between turns the stream sits idle for the tool-call time (running the
  environment), leaving a hole in the batch that continuous batching must
  fill from other streams.
- All streams run concurrently and asynchronously, testing vLLM's ability
  to handle prefix caching and async scheduling of multi-turn conversations.
- Requests are grouped into batches of size --concurrency, dispatched to the
  server at intervals of --time-between-batches seconds.
"""

import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from typing import Any

import aiohttp
from transformers import AutoTokenizer

DEFAULT_GROUP_SIZE = 16


def resolve_group_size(args: argparse.Namespace,
                       available: int | None = None) -> int:
    """Resolves how many streams to run in one group.

    Args:
        args: Parsed command line arguments.
        available: Streams the trace offers for this group, when replaying.

    Returns:
        int: Stream count, never more than the trace provides.
    """
    if available is None:
        return (DEFAULT_GROUP_SIZE
                if args.group_size is None else args.group_size)
    if args.group_size is None:
        return available
    return min(args.group_size, available)


def make_client_session() -> aiohttp.ClientSession:
    return aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None,
                                      sock_read=None,
                                      sock_connect=30),
        connector=aiohttp.TCPConnector(force_close=True, limit=0),
    )


def get_percentile(data: list[float], percentile: float) -> float:
    """Calculates the percentile value of a list of numbers.

    Args:
        data: List of numbers.
        percentile: Percentile value between 0 and 100.

    Returns:
        float: Calculated percentile.
    """
    if not data:
        return 0.0
    sorted_data = sorted(data)
    index = (len(sorted_data) - 1) * percentile / 100.0
    lower = int(index)
    upper = lower + 1
    weight = index - lower
    if upper < len(sorted_data):
        return sorted_data[lower] * (1.0 -
                                     weight) + sorted_data[upper] * weight
    return sorted_data[lower]


def make_token_text(tokenizer: AutoTokenizer, num_tokens: int,
                    rng: random.Random) -> str:
    """Builds text of about num_tokens tokens.

    Args:
        tokenizer: Tokenizer used to decode the sampled ids.
        num_tokens: Approximate token count.
        rng: Random source, so shared spans can be reproduced exactly.

    Returns:
        str: Generated text.
    """
    if num_tokens <= 0:
        return ""
    # Safe token ID range, avoiding special control characters.
    ids = [rng.randint(1000, 50000) for _ in range(num_tokens)]
    text = tokenizer.decode(ids, skip_special_tokens=True)
    trimmed = tokenizer.encode(text, add_special_tokens=False)[:num_tokens]
    return tokenizer.decode(trimmed, skip_special_tokens=True)


def generate_initial_prompt(tokenizer: AutoTokenizer,
                            args: argparse.Namespace) -> str:
    """Generates a random initial prompt of a specific token length.

    Args:
        tokenizer: Tokenizer to decode tokens.
        args: Parsed command line arguments.

    Returns:
        str: Generated prompt text.
    """
    length = random.randint(args.initial_prompt_len_min,
                            args.initial_prompt_len_max)
    return make_token_text(tokenizer, length, random)


def build_initial_prompt(tokenizer: AutoTokenizer, global_prefix: str,
                         total_len: int, group_idx: int) -> str:
    global_len = len(tokenizer.encode(
        global_prefix, add_special_tokens=False)) if global_prefix else 0
    remainder = max(0, total_len - global_len)
    group_text = make_token_text(tokenizer, remainder,
                                 random.Random(1_000_000 + group_idx))
    if not global_prefix:
        return group_text
    return global_prefix + "\n" + group_text


def read_trace(path: str) -> str:
    """Reads a trace file from a local path or a gs:// URI.

    Traces are small, so the whole file is read at once.

    Args:
        path: Local path, or "gs://bucket/object".

    Returns:
        str: The file's contents.
    """
    if not path.startswith("gs://"):
        with open(path) as f:
            return f.read()

    bucket, _, blob = path[len("gs://"):].partition("/")
    if not bucket or not blob:
        raise ValueError(f"malformed GCS URI: {path}")

    try:
        from google.cloud import storage
    except ImportError:
        # No client library here, so fall back to the gsutil CLI.
        proc = subprocess.run(["gsutil", "cat", path],
                              capture_output=True,
                              text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"cannot read {path}: install google-cloud-storage, or make "
                f"gsutil usable ({proc.stderr.strip()})") from None
        return proc.stdout
    return storage.Client().bucket(bucket).blob(blob).download_as_text()


def load_trace(path: str) -> list[list[dict[str, Any]]]:
    """Loads a rollout trace, returning per-group lists of trajectory specs.

    Args:
        path: Path to the JSONL trace, local or gs://.

    Returns:
        List[List[Dict[str, Any]]]: Trajectories grouped by "group", each
        inner list sorted by "stream".
    """
    groups: dict[Any, list[dict[str, Any]]] = {}
    for line in read_trace(path).splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        groups.setdefault(rec["group"], []).append(rec)
    for specs in groups.values():
        specs.sort(key=lambda r: r.get("stream", 0))
    return [groups[k] for k in sorted(groups)]


def extract_cached_tokens(usage: dict[str, Any] | None) -> int | None:
    """Extracts validated cached prompt tokens from a server usage payload."""
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, dict):
        return None
    cached = details.get("cached_tokens")
    if isinstance(cached, bool) or not isinstance(cached, int) or cached < 0:
        return None
    prompt_tokens = usage.get("prompt_tokens")
    if (isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool)
            and cached > prompt_tokens):
        return None
    return cached


def format_prefix_cache_hit_rate(stats: list[dict[str, Any]]) -> str:
    """Formats token-weighted prefix cache hit rate from server-reported counts."""
    if not stats:
        return "N/A"
    total_all_prompt = sum(
        p for s in stats
        for p in (s.get("input_history_tokens"), )
        if isinstance(p, int) and not isinstance(p, bool) and p > 0)
    if total_all_prompt <= 0:
        return "N/A"
    valid_turns = [
        (cached, prompt) for s in stats
        for cached, prompt in ((s.get("cached_tokens"),
                                s.get("input_history_tokens")), )
        if (isinstance(cached, int) and not isinstance(cached, bool)
            and isinstance(prompt, int) and not isinstance(prompt, bool)
            and 0 <= cached <= prompt and prompt > 0)
    ]
    if not valid_turns:
        return ("not reported by server "
                "(start vLLM with --enable-prompt-tokens-details)")
    total_cached = sum(c for c, _ in valid_turns)
    total_prompt = sum(p for _, p in valid_turns)
    ratio = (total_cached / total_prompt) * 100.0
    if len(valid_turns) < len(stats):
        return (f"{total_cached:,}/{total_prompt:,} tokens "
                f"({ratio:.2f}%; measured on {len(valid_turns)}/{len(stats)} "
                "turns)")
    return f"{total_cached:,}/{total_prompt:,} tokens ({ratio:.2f}%)"


def record_response_turn(stat: dict[str, Any],
                         args: argparse.Namespace) -> None:
    """Saves individual turn responses to a JSONL and text file if requested."""
    out_path = getattr(args, "save_responses_file", None)
    if not out_path:
        return
    try:
        parent_dir = os.path.dirname(os.path.abspath(out_path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        rec = {
            "batch_idx": stat.get("batch_idx", 0),
            "group_idx": stat.get("group_idx"),
            "stream_idx": stat.get("stream_idx"),
            "traj_id": stat.get("traj_id"),
            "turn": stat.get("turn"),
            "num_turns": stat.get("num_turns"),
            "output_tokens": stat.get("output_tokens"),
            "input_history_tokens": stat.get("input_history_tokens"),
            "cached_tokens": stat.get("cached_tokens"),
            "success": stat.get("success"),
            "response_text": stat.get("response_text", ""),
        }
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

        txt_path = (out_path + ".txt" if not out_path.endswith(".jsonl") else
                    out_path[:-6] + ".txt")
        with open(txt_path, "a", encoding="utf-8") as f:
            f.write(
                f"=== Batch {stat.get('batch_idx', 0)} | Group {stat.get('group_idx')} | "
                f"Stream {stat.get('stream_idx')} | Turn {stat.get('turn')}/{stat.get('num_turns')} | "
                f"Tokens: {stat.get('output_tokens')} ===\n")
            f.write(stat.get("response_text", "") + "\n\n")
            f.flush()
    except Exception:
        pass


def save_trajectory_metrics(
    all_stats: list[dict[str, Any]],
    total_duration_sec: float,
    num_batches: int,
    time_between_batches: float,
    concurrency: int,
    batch_launch_times: list[float],
    args: argparse.Namespace,
) -> None:
    """Saves turn-by-turn and trajectory-level metrics in JSONL for visualization."""
    out_path = getattr(args, "save_trajectory_file", None)
    if not out_path:
        return
    try:
        parent_dir = os.path.dirname(os.path.abspath(out_path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        trajectories: dict[str, list[dict[str, Any]]] = {}
        for stat in all_stats:
            traj_id = stat.get("traj_id") or (
                f"b{stat.get('batch_idx', 0)}_g{stat.get('group_idx')}_s{stat.get('stream_idx')}"
            )
            trajectories.setdefault(traj_id, []).append(stat)

        meta = {
            "type": "benchmark_meta",
            "num_batches": num_batches,
            "time_between_batches": round(time_between_batches, 3),
            "concurrency": concurrency,
            "total_groups": len(set(s["group_idx"] for s in all_stats)),
            "total_trajectories": len(trajectories),
            "total_turns": len(all_stats),
            "total_duration_sec": round(total_duration_sec, 3),
            "batch_launch_times": [round(t, 3) for t in batch_launch_times],
        }

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")

            # Trajectory summary rows
            for traj_id, turns in sorted(trajectories.items()):
                turns.sort(key=lambda t: t.get("turn", 0))
                first = turns[0]
                last = turns[-1]
                tot_out = sum(t.get("output_tokens", 0) for t in turns)
                tot_model = sum(t.get("model_time_s", 0.0) for t in turns)
                tot_tool = sum(t.get("tool_time_s", 0.0) for t in turns)
                t_start = first.get("start_time_s", 0.0)
                t_end = last.get("end_time_s", 0.0) + last.get(
                    "tool_time_s", 0.0)
                traj_rec = {
                    "type":
                    "trajectory",
                    "traj_id":
                    traj_id,
                    "batch_idx":
                    first.get("batch_idx", 0),
                    "group_idx":
                    first.get("group_idx", 0),
                    "stream_idx":
                    first.get("stream_idx", 0),
                    "num_turns":
                    len(turns),
                    "start_time_s":
                    round(t_start, 4),
                    "end_time_s":
                    round(t_end, 4),
                    "duration_s":
                    round(max(0.0, t_end - t_start), 4),
                    "model_time_s":
                    round(tot_model, 4),
                    "tool_time_s":
                    round(tot_tool, 4),
                    "prompt_tokens":
                    first.get("input_history_tokens", 0),
                    "output_tokens":
                    tot_out,
                    "status": ("COMPLETED" if all(
                        t.get("success", False) for t in turns) else "FAILED"),
                }
                f.write(json.dumps(traj_rec, ensure_ascii=False) + "\n")

            # Turn-by-turn records
            for stat in all_stats:
                rec = {
                    "type":
                    "turn",
                    "batch_idx":
                    stat.get("batch_idx", 0),
                    "group_idx":
                    stat.get("group_idx"),
                    "stream_idx":
                    stat.get("stream_idx"),
                    "traj_id":
                    stat.get("traj_id") or
                    (f"b{stat.get('batch_idx', 0)}_g{stat.get('group_idx')}_s{stat.get('stream_idx')}"
                     ),
                    "turn":
                    stat.get("turn"),
                    "num_turns":
                    stat.get("num_turns"),
                    "start_time_s":
                    stat.get("start_time_s"),
                    "end_time_s":
                    stat.get("end_time_s"),
                    "model_time_s":
                    stat.get("model_time_s"),
                    "tool_time_s":
                    stat.get("tool_time_s"),
                    "ttft_ms":
                    stat.get("ttft_ms"),
                    "tpot_ms":
                    stat.get("tpot_ms"),
                    "total_time_ms":
                    stat.get("total_time_ms"),
                    "output_tokens":
                    stat.get("output_tokens"),
                    "input_history_tokens":
                    stat.get("input_history_tokens"),
                    "cached_tokens":
                    stat.get("cached_tokens"),
                    "success":
                    stat.get("success"),
                }
                if not stat.get("success"):
                    rec["error"] = stat.get("error")
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Saved trajectory and turn metrics to {out_path}")
    except Exception as e:
        print(f"Warning: Failed to save trajectory metrics: {e}")


async def run_grpo_stream(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    tokenizer: AutoTokenizer,
    initial_prompt: str,
    stream_idx: int,
    group_idx: int,
    args: argparse.Namespace,
    spec: dict[str, Any] | None = None,
    batch_idx: int = 0,
    bench_start_time: float = 0.0,
) -> list[dict[str, Any]]:
    """Runs a single GRPO stream as a multi-turn conversation.

    Args:
        session: aiohttp ClientSession for making requests.
        url: URL of the OpenAI Chat Completion API.
        model: Model name to use in the API request.
        tokenizer: Tokenizer to count/generate tokens.
        initial_prompt: The long shared initial prompt.
        stream_idx: Index of the stream within the group.
        group_idx: Index of the group/request.
        args: Parsed command line arguments.
        spec: Optional trajectory spec when replaying a trace.
        batch_idx: Index of the batch launching this stream.
        bench_start_time: Benchmark launch time for timeline tracking.

    Returns:
        List[Dict[str, Any]]: Statistics of each turn in the stream.
    """
    traj_id = f"b{batch_idx}_g{group_idx}_s{stream_idx}"
    out_lens = spec.get("out_lens") if spec else None
    obs_lens = spec.get("obs_lens") if spec else None
    tool_times = spec.get("tool_times") if spec else None
    num_turns = (len(out_lens) if out_lens is not None else random.randint(
        args.turns_min, args.turns_max))
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant."
        },
        {
            "role": "user",
            "content": initial_prompt
        },
    ]

    stats = []

    for turn in range(1, num_turns + 1):
        if out_lens is not None:
            max_tokens = out_lens[turn - 1]
        else:
            max_tokens = random.randint(args.output_len_min,
                                        args.output_len_max)
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
            "temperature": args.temperature,
        }
        if args.ignore_eos:
            payload["ignore_eos"] = True
        # Ask the server to report the token counts it actually processed.
        # Sent as a final chunk with an empty "choices" list.
        payload["stream_options"] = {"include_usage": True}

        headers = {"Authorization": f"Bearer {os.getenv('HF_TOKEN', '')}"}
        turn_start_sec = time.perf_counter()
        ttft = None
        usage = None
        full_response_text = []

        try:
            async with session.post(url, json=payload,
                                    headers=headers) as response:
                if response.status != 200:
                    err_text = await response.text()
                    raise RuntimeError(f"Status {response.status}: {err_text}")

                async for line in response.content:
                    line = line.decode("utf-8").strip()
                    if not line:
                        continue
                    if line.startswith("data: "):
                        data_str = line[6:]
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                            if ttft is None:
                                ttft = (
                                    (time.perf_counter() - turn_start_sec) *
                                    1000.0)

                            if data.get("usage"):
                                usage = data["usage"]

                            if "choices" in data and len(data["choices"]) > 0:
                                delta = data["choices"][0].get("delta", {})
                                content = delta.get("content", "")
                                if content:
                                    full_response_text.append(content)
                        except Exception:
                            pass

            turn_end_sec = time.perf_counter()
            model_time_sec = turn_end_sec - turn_start_sec
            total_time_ms = model_time_sec * 1000.0

            assistant_response = "".join(full_response_text)

            # Token counts come from the server: they are what the engine
            # actually processed.
            if not usage:
                raise RuntimeError(
                    "server did not report usage; it must support "
                    "stream_options.include_usage")

            prompt_tokens = usage["prompt_tokens"]
            assistant_tokens = usage["completion_tokens"]
            cached_tokens = extract_cached_tokens(usage)

            if ttft is None:
                ttft = total_time_ms

            if assistant_tokens > 1:
                tpot = (total_time_ms - ttft) / (assistant_tokens - 1)
            else:
                tpot = total_time_ms

            messages.append({
                "role": "assistant",
                "content": assistant_response
            })

            turn_stat = {
                "batch_idx": batch_idx,
                "group_idx": group_idx,
                "stream_idx": stream_idx,
                "traj_id": traj_id,
                "turn": turn,
                "num_turns": num_turns,
                "start_time_s": round(turn_start_sec - bench_start_time, 4),
                "end_time_s": round(turn_end_sec - bench_start_time, 4),
                "model_time_s": round(model_time_sec, 4),
                "ttft_ms": round(ttft, 2),
                "tpot_ms": round(tpot, 2),
                "total_time_ms": round(total_time_ms, 2),
                "output_tokens": assistant_tokens,
                "input_history_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "success": True,
                "response_text": assistant_response,
            }

            # Simulate environment response of 10-100 tokens
            if obs_lens is not None:
                idx = turn - 1
                env_len = obs_lens[idx] if idx < len(obs_lens) else 0
            else:
                env_len = random.randint(args.env_len_min, args.env_len_max)
            env_text = make_token_text(tokenizer, env_len, random)

            messages.append({"role": "user", "content": env_text})
            turn_stat["env_tokens"] = len(tokenizer.encode(env_text))

            # The stream is idle while the environment executes the tool
            # call; the next turn only starts once it finishes.
            idle = 0.0
            if turn < num_turns:
                if tool_times is not None:
                    idx = turn - 1
                    idle = tool_times[idx] if idx < len(tool_times) else 0.0
                else:
                    idle = random.uniform(args.tool_time_min,
                                          args.tool_time_max)
            turn_stat["tool_time_s"] = round(idle, 4)
            stats.append(turn_stat)
            record_response_turn(turn_stat, args)
            if idle > 0:
                await asyncio.sleep(idle)

        except Exception as e:
            turn_end_sec = time.perf_counter()
            total_time_ms = (turn_end_sec - turn_start_sec) * 1000.0
            error_msg = f"{type(e).__name__}: {e}" if str(e) else type(
                e).__name__
            stats.append({
                "batch_idx":
                batch_idx,
                "group_idx":
                group_idx,
                "stream_idx":
                stream_idx,
                "traj_id":
                traj_id,
                "turn":
                turn,
                "num_turns":
                num_turns,
                "start_time_s":
                round(turn_start_sec - bench_start_time, 4),
                "end_time_s":
                round(turn_end_sec - bench_start_time, 4),
                "model_time_s":
                round(turn_end_sec - turn_start_sec, 4),
                "tool_time_s":
                0.0,
                "ttft_ms":
                round(total_time_ms, 2),
                "tpot_ms":
                0.0,
                "total_time_ms":
                round(total_time_ms, 2),
                "output_tokens":
                0,
                "input_history_tokens":
                0,
                "cached_tokens":
                None,
                "success":
                False,
                "error":
                error_msg,
            })
            # End conversation on error
            break

    return stats


async def run_group(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    tokenizer: AutoTokenizer,
    group_idx: int,
    args: argparse.Namespace,
    global_prefix: str = "",
    specs: list[dict[str, Any]] | None = None,
    batch_idx: int = 0,
    bench_start_time: float = 0.0,
) -> list[dict[str, Any]]:
    """Runs a single GRPO group of G parallel streams.

    Args:
        session: aiohttp ClientSession.
        url: API URL.
        model: Model name.
        tokenizer: Model tokenizer.
        group_idx: Index of this group.
        args: Parsed arguments.
        global_prefix: Shared global prefix string across all groups.
        specs: List of stream specs for this group when replaying a trace.
        batch_idx: Index of the batch containing this group.
        bench_start_time: Benchmark launch time for timeline tracking.

    Returns:
        List[Dict[str, Any]]: Accumulated stats of all streams in the group.
    """
    if specs:
        target_len = specs[0].get("prompt_len") or args.initial_prompt_len_max
        initial_prompt = build_initial_prompt(tokenizer, global_prefix,
                                              target_len, group_idx)
        num_streams = len(specs)
    elif global_prefix:
        target_len = random.randint(args.initial_prompt_len_min,
                                    args.initial_prompt_len_max)
        initial_prompt = build_initial_prompt(tokenizer, global_prefix,
                                              target_len, group_idx)
        num_streams = resolve_group_size(args)
    else:
        initial_prompt = generate_initial_prompt(tokenizer, args)
        num_streams = resolve_group_size(args)

    initial_prompt_len = len(tokenizer.encode(initial_prompt))
    print(
        f"Batch {batch_idx} | Group {group_idx}: Starting {num_streams} streams with "
        f"shared initial prompt of {initial_prompt_len} tokens...")

    tasks = []
    for stream_idx in range(num_streams):
        tasks.append(
            run_grpo_stream(
                session,
                url,
                model,
                tokenizer,
                initial_prompt,
                stream_idx,
                group_idx,
                args,
                specs[stream_idx] if specs else None,
                batch_idx=batch_idx,
                bench_start_time=bench_start_time,
            ))

    results = await asyncio.gather(*tasks)

    flat_results = []
    for stream_result in results:
        flat_results.extend(stream_result)
    return flat_results


def print_report(
    all_stats: list[dict[str, Any]],
    total_duration_sec: float,
    args: argparse.Namespace,
    num_batches: int = 1,
) -> None:
    """Calculates and prints the benchmark performance report.

    Args:
        all_stats: List of all turn statistics collected.
        total_duration_sec: Total duration of the benchmark run.
        args: Parsed arguments.
        num_batches: Total number of batches simulated.
    """
    print("\n" + "=" * 80)
    print("GRPO BENCHMARK PERFORMANCE REPORT")
    print("=" * 80)

    # General execution info
    total_turns = len(all_stats)
    successful_turns = sum(1 for s in all_stats if s["success"])
    failed_turns = total_turns - successful_turns
    success_rate = ((successful_turns / total_turns) *
                    100.0 if total_turns > 0 else 0.0)

    total_groups = len(set(s["group_idx"] for s in all_stats))
    total_streams = len(
        set((s["group_idx"], s["stream_idx"]) for s in all_stats))

    total_input_tokens = sum(s["input_history_tokens"] for s in all_stats)
    total_output_tokens = sum(s["output_tokens"] for s in all_stats)
    total_tokens = total_input_tokens + total_output_tokens

    print(f"Total Benchmark Time:      {total_duration_sec:.2f} seconds")
    print(
        f"Simulated Batches:         {num_batches} (Time between batches: {args.time_between_batches:.2f}s)"
    )
    print(f"Concurrency per Batch:     {args.concurrency} groups/batch")
    print(f"Simulated GRPO Groups:     {total_groups}")
    print(f"Simulated Streams (g):     {total_streams}")
    print(f"Total Conversational Turns:{total_turns} (Success: "
          f"{successful_turns}, Failed: {failed_turns}, "
          f"Rate: {success_rate:.2f}%)")
    if failed_turns:
        reasons = Counter(s["error"] for s in all_stats if not s["success"])
        print("Failure Breakdown:")
        for reason, count in reasons.most_common():
            print(f"  {count:6d} x {reason}")
    print(f"Total Input Tokens (Pref): {total_input_tokens:,}")
    print(f"Total Output Tokens (Dec): {total_output_tokens:,}")
    print(f"Total Tokens Processed:    {total_tokens:,}")
    tool_idle = [s["tool_time_s"] for s in all_stats if "tool_time_s" in s]
    if any(tool_idle):
        print(f"Tool-Call Idle (per str.): {sum(tool_idle):.1f} s total, "
              f"p50 {get_percentile(tool_idle, 50)*1000:.0f} ms, "
              f"p99 {get_percentile(tool_idle, 99)*1000:.0f} ms per gap")

    # Throughput metrics
    groups_per_sec = total_groups / total_duration_sec if total_duration_sec > 0 else 0
    streams_per_sec = total_streams / total_duration_sec if total_duration_sec > 0 else 0
    turns_per_sec = total_turns / total_duration_sec if total_duration_sec > 0 else 0
    input_tokens_per_sec = total_input_tokens / total_duration_sec if total_duration_sec > 0 else 0
    output_tokens_per_sec = total_output_tokens / total_duration_sec if total_duration_sec > 0 else 0
    total_tokens_per_sec = total_tokens / total_duration_sec if total_duration_sec > 0 else 0

    print("-" * 80)
    print("THROUGHPUT METRICS")
    print("-" * 80)
    print(f"GRPO Groups / sec:         {groups_per_sec:.4f}")
    print(f"Streams (Rollouts) / sec:  {streams_per_sec:.4f}")
    print(f"Conversation Turns / sec:  {turns_per_sec:.4f}")
    print(f"Input Tokens / sec:        {input_tokens_per_sec:.2f}")
    print(f"Output Tokens / sec:       {output_tokens_per_sec:.2f}")
    print(f"Total Tokens / sec:        {total_tokens_per_sec:.2f}")

    # Split Turn 1 TTFT into slowest vs. rest of each group (order-based only;
    # actual prefix cache hit rates come from server-reported cached_tokens).
    turn1_slowest_ttft = []
    turn1_rest_ttft = []
    subsequent_ttft = []
    all_tpot = []
    turn1_stats: list[dict[str, Any]] = []
    subsequent_stats: list[dict[str, Any]] = []

    groups_turn1: dict[int, list[dict[str, Any]]] = {}
    for stat in all_stats:
        if not stat["success"]:
            continue
        all_tpot.append(stat["tpot_ms"])
        if stat["turn"] == 1:
            turn1_stats.append(stat)
            g_idx = stat["group_idx"]
            if g_idx not in groups_turn1:
                groups_turn1[g_idx] = []
            groups_turn1[g_idx].append(stat)
        else:
            subsequent_stats.append(stat)
            subsequent_ttft.append(stat["ttft_ms"])

    for g_idx, stats in groups_turn1.items():
        if not stats:
            continue
        sorted_stats = sorted(stats, key=lambda x: x["ttft_ms"], reverse=True)
        turn1_slowest_ttft.append(sorted_stats[0]["ttft_ms"])
        for rem in sorted_stats[1:]:
            turn1_rest_ttft.append(rem["ttft_ms"])

    print("-" * 80)
    print("LATENCY METRICS")
    print("-" * 80)

    def print_latency_row(label: str, latencies: list[float]):
        if not latencies:
            print(f"{label:<30} N/A")
            return
        avg = sum(latencies) / len(latencies)
        p50 = get_percentile(latencies, 50)
        p90 = get_percentile(latencies, 90)
        p99 = get_percentile(latencies, 99)
        print(f"{label:<30} Avg: {avg:8.2f}ms | p50: {p50:8.2f}ms | "
              f"p90: {p90:8.2f}ms | p99: {p99:8.2f}ms")

    print_latency_row("Turn 1 - Slowest in Group", turn1_slowest_ttft)
    print_latency_row("Turn 1 - Rest of Group", turn1_rest_ttft)
    print_latency_row("Turns 2+ - TTFT (Multi-turn)", subsequent_ttft)
    print_latency_row("TPOT (Time per Output Token)", all_tpot)

    # Prefix Cache Hit Ratio Analysis (from usage.prompt_tokens_details)
    if turn1_stats or subsequent_stats:
        print(f"\nTurn 1 Prefix Cache Hits:   "
              f"{format_prefix_cache_hit_rate(turn1_stats)}")
        if subsequent_stats:
            print(f"Turns 2+ Prefix Cache Hits: "
                  f"{format_prefix_cache_hit_rate(subsequent_stats)}")
    print("=" * 80 + "\n")


async def main_async(args: argparse.Namespace):
    """Asynchronous entry point for running the GRPO benchmark.

    Args:
        args: Parsed command line arguments.
    """
    random.seed(args.seed)

    print(f"Loading tokenizer from: {args.model_path_or_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path_or_id,
                                              trust_remote_code=True)

    url = f"http://{args.host}:{args.port}/v1/chat/completions"
    print(f"Connecting to vLLM server at {url}...")

    async with make_client_session() as session:
        try:
            async with session.get(
                    f"http://{args.host}:{args.port}/health") as resp:
                if resp.status != 200:
                    print(
                        f"Warning: Server health check returned status {resp.status}"
                    )
                else:
                    print("Server health check OK.")
            async with session.get(
                    f"http://{args.host}:{args.port}/v1/models") as resp:
                if resp.status == 200:
                    models_data = await resp.json()
                    available_models = [
                        m.get("id") for m in models_data.get("data", [])
                    ]
                    if args.model not in available_models and len(
                            available_models) > 0:
                        for cand in [
                                args.model, f"{args.model}-FP8",
                                args.model_path_or_id
                        ]:
                            if cand in available_models:
                                print(
                                    f"Resolved model '{args.model}' -> '{cand}' on server."
                                )
                                args.model = cand
                                break
                        else:
                            print(
                                f"Using server model '{available_models[0]}' for '{args.model}'."
                            )
                            args.model = available_models[0]
        except Exception as e:
            print(f"Error connecting to server health endpoint: {e}")
            print("Please ensure vLLM serve was started before running.")
            sys.exit(1)

    trace_groups: list[list[dict[str, Any]]] | None = None
    if args.trace_file:
        trace_groups = load_trace(args.trace_file)
        # Honour --group-size by keeping only its first streams of each group.
        widest = max((len(g) for g in trace_groups), default=0)
        trace_groups = [
            g[:resolve_group_size(args, len(g))] for g in trace_groups
        ]
        if args.group_size is not None and args.group_size > widest:
            print(f"Warning: --group-size {args.group_size} exceeds the "
                  f"{widest} streams the trace holds; running {widest}.")

    # Resolve number of batches and total groups
    # Each batch runs "concurrency" number of groups
    if args.num_batches is not None:
        num_batches = max(1, args.num_batches)
        total_groups = num_batches * args.concurrency
        if trace_groups is not None:
            if len(trace_groups) < total_groups:
                print(
                    f"Notice: trace has {len(trace_groups)} groups; "
                    f"cycling to fill {total_groups} groups across {num_batches} batches."
                )
                extended = []
                while len(extended) < total_groups:
                    extended.extend(trace_groups)
                trace_groups = extended[:total_groups]
            else:
                trace_groups = trace_groups[:total_groups]
    elif trace_groups is not None:
        if args.num_groups is not None:
            trace_groups = trace_groups[:args.num_groups]
        total_groups = len(trace_groups)
        num_batches = max(1, (total_groups + args.concurrency - 1) //
                          args.concurrency)
    elif args.num_groups is not None:
        total_groups = args.num_groups
        num_batches = max(1, (total_groups + args.concurrency - 1) //
                          args.concurrency)
    else:
        # Default behavior: 1 batch running args.concurrency groups (or at least 2 groups if concurrency is 1)
        total_groups = 2 if (args.time_between_batches == 0.0
                             and args.concurrency == 1) else args.concurrency
        num_batches = max(1, (total_groups + args.concurrency - 1) //
                          args.concurrency)

    if trace_groups is not None:
        turns = sum(
            len(s.get("out_lens", [])) for g in trace_groups for s in g)
        streams = sum(len(g) for g in trace_groups)
        print(
            f"Replaying trace {args.trace_file}: {num_batches} batches, "
            f"{len(trace_groups)} groups, {streams} streams, {turns:,} turns")
    else:
        print(
            f"Configured benchmark: {num_batches} batches of {args.concurrency} groups "
            f"({total_groups} total groups), launched {args.time_between_batches}s apart"
        )

    global_prefix = ""
    if args.global_prefix_len > 0:
        global_prefix = make_token_text(tokenizer, args.global_prefix_len,
                                        random.Random(0))
        got = len(tokenizer.encode(global_prefix, add_special_tokens=False))
        print(f"Global prefix shared by every trajectory: {got} tokens")

    if getattr(args, "save_responses_file", None):
        out_path = args.save_responses_file
        parent_dir = os.path.dirname(os.path.abspath(out_path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        with open(out_path, "w", encoding="utf-8"):
            pass
        txt_path = (out_path + ".txt" if not out_path.endswith(".jsonl") else
                    out_path[:-6] + ".txt")
        with open(txt_path, "w", encoding="utf-8"):
            pass

    start_time = time.perf_counter()
    all_group_tasks = []
    batch_launch_times: list[float] = []

    async with make_client_session() as session:
        for batch_idx in range(num_batches):
            start_g = batch_idx * args.concurrency
            end_g = min(start_g + args.concurrency, total_groups)
            batch_items = []
            for g in range(start_g, end_g):
                g_idx = g + 1
                spec = trace_groups[g] if trace_groups is not None else None
                batch_items.append((g_idx, spec))

            launch_offset = time.perf_counter() - start_time
            batch_launch_times.append(launch_offset)
            print(
                f"Batch {batch_idx + 1}/{num_batches}: Launching {len(batch_items)} groups "
                f"(concurrency={args.concurrency}) at +{launch_offset:.2f}s..."
            )

            for g_idx, spec in batch_items:
                task = asyncio.create_task(
                    run_group(
                        session=session,
                        url=url,
                        model=args.model,
                        tokenizer=tokenizer,
                        group_idx=g_idx,
                        args=args,
                        global_prefix=global_prefix,
                        specs=spec,
                        batch_idx=batch_idx,
                        bench_start_time=start_time,
                    ))
                all_group_tasks.append(task)

            # Wait time_between_batches seconds before launching next batch
            if batch_idx < num_batches - 1 and args.time_between_batches > 0:
                await asyncio.sleep(args.time_between_batches)

        results = await asyncio.gather(*all_group_tasks)

    end_time = time.perf_counter()
    total_duration_sec = end_time - start_time

    all_stats = []
    for group_res in results:
        all_stats.extend(group_res)

    if getattr(args, "save_trajectory_file", None):
        save_trajectory_metrics(all_stats, total_duration_sec, num_batches,
                                args.time_between_batches, args.concurrency,
                                batch_launch_times, args)

    print_report(all_stats, total_duration_sec, args, num_batches=num_batches)


def parse_time_seconds(val: Any) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if s.endswith(("s", "S")):
        s = s[:-1]
    return float(s)


def main():
    """Main parsing entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Benchmark vLLM for GRPO RL multi-turn streams.")
    parser.add_argument(
        "--model-path-or-id",
        type=str,
        default="Qwen/Qwen3-1.7B-base",
        help="Model path or Hugging Face ID for loading the tokenizer.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-1.7B-base",
        help="Model name in OpenAI API requests.",
    )
    parser.add_argument("--host",
                        type=str,
                        default="localhost",
                        help="vLLM server host.")
    parser.add_argument("--port",
                        type=int,
                        default=8000,
                        help="vLLM server port.")
    parser.add_argument(
        "--num-groups",
        "--num_groups",
        type=int,
        default=None,
        dest="num_groups",
        help=
        "Total number of GRPO groups (requests) to simulate. Defaults to 2, "
        "or to every group in --trace-file when replaying a trace.",
    )
    parser.add_argument(
        "--num-batches",
        "--num_batches",
        type=int,
        default=None,
        dest="num_batches",
        help="Number of batches of requests to simulate. Each batch runs "
        "--concurrency number of groups. If not set, runs a single batch "
        "(or ceil(num_groups / concurrency) batches when num_groups is set).",
    )
    parser.add_argument(
        "--time-between-batches",
        "--time_between_batches",
        type=parse_time_seconds,
        default=0.0,
        dest="time_between_batches",
        help="Time in seconds between launching consecutive batches to the "
        "server. Each batch of --concurrency groups is dispatched at intervals "
        "of time_between_batches seconds.",
    )
    parser.add_argument(
        "--group-size",
        "--group_size",
        "-g",
        type=int,
        default=None,
        dest="group_size",
        help="Group size (number of parallel streams per prompt). Defaults "
        f"to {DEFAULT_GROUP_SIZE}, or to every stream a --trace-file group "
        "holds when replaying a trace. Replaying a trace keeps the first "
        "streams of each group and never invents more than the trace has.",
    )
    parser.add_argument(
        "--initial-prompt-len-min",
        type=int,
        default=4000,
        help="Minimum initial prompt length in tokens.",
    )
    parser.add_argument(
        "--initial-prompt-len-max",
        type=int,
        default=16000,
        help="Maximum initial prompt length in tokens.",
    )
    parser.add_argument(
        "--turns-min",
        type=int,
        default=10,
        help="Minimum conversation turns.",
    )
    parser.add_argument(
        "--turns-max",
        type=int,
        default=100,
        help="Maximum conversation turns.",
    )
    parser.add_argument(
        "--output-len-min",
        type=int,
        default=200,
        help="Minimum assistant output length in tokens per turn.",
    )
    parser.add_argument(
        "--output-len-max",
        type=int,
        default=2000,
        help="Maximum assistant output length in tokens per turn.",
    )
    parser.add_argument(
        "--env-len-min",
        type=int,
        default=10,
        help="Minimum simulated environment response length in tokens.",
    )
    parser.add_argument(
        "--env-len-max",
        type=int,
        default=100,
        help="Maximum simulated environment response length in tokens.",
    )
    parser.add_argument(
        "--tool-time-min",
        type=float,
        default=0.0,
        help="Minimum simulated tool-call time in seconds; the stream idles "
        "this long between turns.",
    )
    parser.add_argument(
        "--tool-time-max",
        type=float,
        default=0.0,
        help="Maximum simulated tool-call time in seconds.",
    )
    parser.add_argument(
        "--trace-file",
        type=str,
        default=None,
        help="Replay a recorded rollout trace (JSONL), local path or "
        "gs://bucket/object, instead of sampling turn counts and lengths. "
        "Each row is one trajectory: "
        '{"group", "stream", "prompt_len", "out_lens", "obs_lens"} plus an '
        'optional "tool_times" list of seconds the stream idles between '
        "consecutive turns (aligned with obs_lens). "
        "Overrides --turns-*, --output-len-*, --env-len-*, "
        "--initial-prompt-len-* and --tool-time-*.",
    )
    parser.add_argument(
        "--global-prefix-len",
        type=int,
        default=0,
        help="Tokens of prompt shared by *every* trajectory, mimicking the "
        "system prompt and tool definitions of a real agent. The remainder "
        "of each initial prompt is shared only within a group. Real "
        "SWE-agent rollouts measure ~6476 tokens global and ~1100 "
        "per-group.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of GRPO groups running concurrently per batch.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--no-ignore-eos",
        action="store_false",
        dest="ignore_eos",
        help="Do not ignore EOS tokens during generation.",
    )
    parser.add_argument("--seed",
                        type=int,
                        default=42,
                        help="Random seed for generation.")
    parser.add_argument(
        "--save-trajectory-file",
        type=str,
        default=None,
        help="Optional path to save trajectory and turn metrics (JSONL) for "
        "visualization.",
    )
    parser.add_argument(
        "--save-responses-file",
        type=str,
        default=None,
        help="Optional path to save all turn responses to a JSONL file.",
    )

    args = parser.parse_args()

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
