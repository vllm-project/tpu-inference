# SPDX-License-Identifier: Apache-2.0
import io
import logging
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, mock_open, patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.interpreters import pxla
from jax._src.pallas.utils import next_power_of_2

from tpu_inference.runner.utils import (
    MAX_TRACED_REQUEST_IDS, PHASED_PROFILER_NUM_STEPS_TO_PROFILE_FOR,
    AggregatedStatsLogger, ForbidCompile, InferencePhase, LatencyTracker,
    PhasedBasedProfiler, build_token_paddings,
    determine_phase_from_batch_composition_stats,
    extract_request_ids_for_tracing, get_batch_composition_stats,
    get_eos_token_id, get_padded_num_reqs_with_upper_limit,
    get_padded_token_len, get_req_paddings, get_token_paddings,
    host_extract_sampled_tokens)


def test_min_token_size_alignment():
    """
    Simulates the logic in tpu_runner.py to verify that non-power-of-two 
    Data Parallel (DP) sizes are correctly aligned.
    """
    # Scenario 1: dp_size=5, kv_packing=1
    dp_size = 5
    kv_packing = 1
    min_token_size = max(16, next_power_of_2(dp_size * kv_packing))
    assert min_token_size == 16
    # Ensure it satisfies the downstream power-of-two assertion
    assert (min_token_size & (min_token_size - 1) == 0)

    # Scenario 2: dp_size=5, kv_packing=8
    dp_size = 5
    kv_packing = 8
    # raw_val = 5 * 8 = 40 -> next_p2 is 64 -> max(16, 64) = 64
    min_token_size = max(16, next_power_of_2(dp_size * kv_packing))

    assert min_token_size == 64
    assert (min_token_size & (min_token_size - 1) == 0)


def test_min_req_size_alignment():
    """
    Simulates the logic in tpu_runner.py to verify that non-power-of-two 
    Data Parallel (DP) sizes are correctly aligned.
    """
    # Simulate a scenario with DP=6 (non-power-of-two)
    dp_size = 6
    MIN_NUM_SEQS = 8

    min_num_reqs = max(MIN_NUM_SEQS, next_power_of_2(dp_size))

    # Assert that 6 correctly aligns to 8
    assert min_num_reqs == 8
    assert (min_num_reqs & (min_num_reqs - 1) == 0) and min_num_reqs > 0


def test_get_padded_num_reqs_with_upper_limit():
    """Tests the get_padded_num_reqs_with_upper_limit function."""
    # From utils.py, MIN_NUM_SEQS = 8
    assert get_padded_num_reqs_with_upper_limit(4, 128) == 8
    assert get_padded_num_reqs_with_upper_limit(8, 128) == 8
    assert get_padded_num_reqs_with_upper_limit(9, 128) == 16
    assert get_padded_num_reqs_with_upper_limit(16, 128) == 16
    assert get_padded_num_reqs_with_upper_limit(17, 128) == 32
    assert get_padded_num_reqs_with_upper_limit(100, 64) == 64
    assert get_padded_num_reqs_with_upper_limit(1, 128) == 8


def test_get_paddings():
    # Bucketed padding
    min_token_size, max_token_size, padding_gap = 16, 512, 64
    expected_paddings = [16, 32, 64, 128, 192, 256, 320, 384, 448, 512]
    actual_paddings = get_token_paddings(min_token_size, max_token_size,
                                         padding_gap)

    # Bucketed padding with max_token_size not a power of two.
    max_token_size = 317
    expected_paddings = [16, 32, 64, 128, 192, 256, 320]
    actual_paddings = get_token_paddings(min_token_size, max_token_size,
                                         padding_gap)
    assert actual_paddings == expected_paddings

    # Exponential padding.
    max_token_size, padding_gap = 1024, 0
    expected_paddings = [16, 32, 64, 128, 256, 512, 1024]
    actual_paddings = get_token_paddings(min_token_size, max_token_size,
                                         padding_gap)
    assert actual_paddings == expected_paddings
    # Exponential padding with max_token_size not a power of two.
    max_token_size = 317
    expected_paddings = [16, 32, 64, 128, 256, 512]
    actual_paddings = get_token_paddings(min_token_size, max_token_size,
                                         padding_gap)
    assert actual_paddings == expected_paddings


def test_build_token_paddings_caps_at_budget():
    # Budget 16640 with the exponential gap: the stock list ends ..., 16384,
    # 32768; the runner list ends at the budget itself.
    assert build_token_paddings(
        256, 16640, 0) == [256, 512, 1024, 2048, 4096, 8192, 16384, 16640]
    # A budget that is already a bucket yields the stock list.
    assert build_token_paddings(16, 512, 0) == get_token_paddings(16, 512, 0)
    # Bucketed gap: the last bucket is the budget, not the overshoot.
    assert build_token_paddings(16, 317,
                                64) == [16, 32, 64, 128, 192, 256, 320]
    # The budget is rounded up to a multiple of min_token_size.
    assert build_token_paddings(32, 16640 * 16, 0)[-1] == 266240


def test_build_token_paddings_keeps_compilation_sizes():
    # User-supplied sizes are merged as given (even above the budget) and
    # deduplicated against the generated buckets.
    assert build_token_paddings(256,
                                16640,
                                0,
                                additional_sizes=[4096, 12288, 32768]) == [
                                    256, 512, 1024, 2048, 4096, 8192, 12288,
                                    16384, 16640, 32768
                                ]


def _tracing_batch(num_reqs):
    input_batch = MagicMock()
    input_batch.num_reqs = num_reqs
    input_batch.req_ids = [f"cmpl-{i}" for i in range(num_reqs)]
    scheduler_output = MagicMock()
    scheduler_output.num_scheduled_tokens = {
        rid: 1
        for rid in input_batch.req_ids
    }
    return input_batch, scheduler_output


def test_extract_request_ids_for_tracing():
    input_batch, scheduler_output = _tracing_batch(3)
    scheduler_output.num_scheduled_tokens["cmpl-1"] = 0
    kwargs = extract_request_ids_for_tracing(input_batch, scheduler_output)
    # Requests with nothing scheduled this step are skipped; numbering is
    # contiguous over the traced ones.
    assert kwargs == {"request_id1": "cmpl-0", "request_id2": "cmpl-2"}


def test_extract_request_ids_for_tracing_caps_kwargs():
    num_reqs = MAX_TRACED_REQUEST_IDS + 500
    input_batch, scheduler_output = _tracing_batch(num_reqs)
    kwargs = extract_request_ids_for_tracing(input_batch, scheduler_output)
    assert len(kwargs) == MAX_TRACED_REQUEST_IDS
    assert kwargs["request_id1"] == "cmpl-0"
    assert kwargs[f"request_id{MAX_TRACED_REQUEST_IDS}"] == (
        f"cmpl-{MAX_TRACED_REQUEST_IDS - 1}")
    # nanobind rejects calls with more than 1024 keyword arguments; the
    # capped mapping must still be accepted by TraceAnnotation.
    with jax.profiler.TraceAnnotation("execute_model", **kwargs):
        pass


def test_get_padded_token_len():
    min_token_size, max_token_size, padding_gap = 16, 512, 64
    paddings = get_token_paddings(min_token_size, max_token_size, padding_gap)
    assert get_padded_token_len(paddings, 1) == 16
    assert get_padded_token_len(paddings, 16) == 16
    assert get_padded_token_len(paddings, 20) == 32
    assert get_padded_token_len(paddings, 300) == 320
    assert get_padded_token_len(paddings, 512) == 512


def test_get_req_paddings():
    assert get_req_paddings(1, 32) == [8, 16, 32]
    assert get_req_paddings(8, 32) == [8, 16, 32]
    assert get_req_paddings(8, 36) == [8, 16, 32, 36]


def test_latency_tracker(caplog):
    """Tests the LatencyTracker context manager."""
    logger_name = "vllm.tpu_inference.runner.utils"
    logger = logging.getLogger(logger_name)

    original_level = logger.level
    original_propagate = logger.propagate

    # Create an in-memory stream to capture log output
    log_capture_string = io.StringIO()
    # Create a handler that writes to our in-memory stream
    capture_handler = logging.StreamHandler(log_capture_string)

    try:
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        logger.addHandler(capture_handler)

        sleep_duration = 0.01
        with LatencyTracker("test_op") as tracker:
            time.sleep(sleep_duration)

        elapsed = tracker.end_time - tracker.start_time
        assert elapsed >= sleep_duration
        log_contents = log_capture_string.getvalue()

        assert "Latency for 'test_op'" in log_contents
        assert f"{elapsed:.3f} seconds" in log_contents

    finally:
        # --- IMPORTANT: Clean up and restore the logger's original state ---
        logger.setLevel(original_level)
        logger.propagate = original_propagate
        logger.removeHandler(capture_handler)


# Define a fixture to clear the JAX cache before each test
@pytest.fixture(autouse=True)
def clear_jax_cache():
    jax.clear_caches()
    yield
    jax.clear_caches()


@pytest.fixture
def jitted_function():
    """Defines a jitted function for testing."""

    @jax.jit
    def my_jitted_func(x):
        return x * 2

    return my_jitted_func


@pytest.fixture
def jnp_array_input():
    return jnp.ones((2, 3))


@pytest.fixture
def jnp_array_input_same_shape():
    return jnp.zeros((2, 3))


@pytest.fixture
def jnp_array_input_new():
    return jnp.ones((3, 3))


def test_forbid_compile_raises_error_on_first_call(jitted_function,
                                                   jnp_array_input):
    """Test that ForbidCompile raises an error when a compilation occurs."""
    with pytest.raises(RuntimeError, match="JAX compilation occurred"):
        with ForbidCompile():
            jitted_function(jnp_array_input)


def test_forbid_compile_succeeds_on_cached_call(jitted_function,
                                                jnp_array_input):
    """Test that ForbidCompile does not raise an error on a cached call."""
    # Warm up the cache
    jitted_function(jnp_array_input)
    with ForbidCompile():
        jitted_function(jnp_array_input)


def test_forbid_compile_restores_original_function():
    """Test that ForbidCompile restores the original JAX function after exit."""
    original_func = pxla._cached_lowering_to_hlo
    with ForbidCompile():
        pass
    assert pxla._cached_lowering_to_hlo is original_func


def test_forbid_compile_with_exception():
    """Test that ForbidCompile restores the original function even if an exception occurs."""
    original_func = pxla._cached_lowering_to_hlo
    with pytest.raises(ValueError, match="Test exception"):
        with ForbidCompile():
            raise ValueError("Test exception")
    assert pxla._cached_lowering_to_hlo is original_func


def test_forbid_compile_raises_on_new_shape(jitted_function, jnp_array_input,
                                            jnp_array_input_same_shape,
                                            jnp_array_input_new):
    """
    Tests that ForbidCompile raises a RuntimeError when a jitted function
    is called with an input shape that triggers a new compilation.
    """
    # Clear cache for a clean test state.
    pxla._cached_lowering_to_hlo.cache_clear()

    # Warm up the JIT cache with the SCALAR input.
    # This causes the first compilation and cache miss.
    jitted_function(jnp_array_input)
    misses_after_warmup = pxla._cached_lowering_to_hlo.cache_info().misses
    assert misses_after_warmup == 1

    # This call uses the same shape/dtype, so it should be a cache HIT.
    # No RuntimeError expected.
    with ForbidCompile():
        jitted_function(jnp_array_input_same_shape)
    assert pxla._cached_lowering_to_hlo.cache_info(
    ).misses == misses_after_warmup  # No new misses

    # Now, call with a VECTOR input. This has a different shape,
    # forcing a NEW compilation (cache MISS).
    # This *should* raise a RuntimeError within the ForbidCompile context.
    expected_error_message = "JAX compilation occurred but was forbidden in this context."
    with pytest.raises(RuntimeError, match=expected_error_message):
        with ForbidCompile(message=expected_error_message):
            jitted_function(jnp_array_input_new)


class MockInputBatch:

    def __init__(self, req_ids, num_computed_tokens_cpu):
        self.req_ids = req_ids
        self.num_computed_tokens_cpu = np.array(num_computed_tokens_cpu)


class MockSchedulerOutput:

    def __init__(self,
                 num_scheduled_tokens,
                 scheduled_spec_decode_tokens=None):
        self.num_scheduled_tokens = num_scheduled_tokens
        self.scheduled_spec_decode_tokens = scheduled_spec_decode_tokens or {}


@pytest.mark.parametrize(
    "scenario, num_reqs, req_ids, computed, scheduled, spec_tokens, expected_prefill, expected_decode, expected_phase",
    [
        ("prefill_only", 2, [101, 102], [0, 0], {
            101: 50,
            102: 100
        }, None, 150, 0, "PREFILL_ONLY"),
        ("decode_only", 3, [201, 202, 203], [10, 20, 5], {
            201: 1,
            202: 1,
            203: 1
        }, None, 0, 3, "DECODE_ONLY"),
        ("mixed_batch", 4, [301, 302, 303, 304], [0, 10, 0, 20], {
            301: 100,
            302: 1,
            303: 50,
            304: 1
        }, None, 150, 2, "PREFILL_HEAVY"),
        ("chunked_prefill", 2, [401, 402], [50, 10], {
            401: 50,
            402: 1
        }, None, 50, 1, "PREFILL_HEAVY"),
        # Speculative decoding: 1 target token + 3 draft tokens per request
        # should all count as decode tokens, not chunked prefill.
        ("spec_decode_only", 2, [501, 502], [10, 20], {
            501: 4,
            502: 4
        }, {
            501: [1, 2, 3],
            502: [4, 5, 6]
        }, 0, 8, "DECODE_ONLY"),
        # Mixed: one request is doing chunked prefill, the other is verifying
        # draft tokens. Spec tokens must not be misclassified as prefill.
        ("spec_decode_with_chunked_prefill", 2, [601, 602], [0, 10], {
            601: 50,
            602: 4
        }, {
            602: [1, 2, 3]
        }, 50, 4, "PREFILL_HEAVY"),
    ])
def test_get_batch_composition_stats(scenario, num_reqs, req_ids, computed,
                                     scheduled, spec_tokens, expected_prefill,
                                     expected_decode, expected_phase):
    """Tests get_batch_composition_stats for various scenarios."""
    input_batch = MockInputBatch(req_ids, computed)
    scheduler_output = MockSchedulerOutput(scheduled, spec_tokens)
    total_tokens = sum(scheduled.values())
    batch_id = 42

    stats = get_batch_composition_stats(
        batch_id=batch_id,
        input_batch=input_batch,
        total_num_scheduled_tokens=total_tokens,
        num_reqs=num_reqs,
        padded_total_num_scheduled_tokens=total_tokens + 8,
        scheduler_output=scheduler_output)

    assert stats["batch_id"] == batch_id
    assert stats["num_prefill_tokens"] == expected_prefill
    assert stats["num_decode_tokens"] == expected_decode
    assert stats["num_reqs"] == num_reqs
    assert stats["total_num_scheduled_tokens"] == total_tokens
    assert stats["phase"] == expected_phase


@pytest.mark.parametrize("prefill_tokens, total_tokens, expected_phase", [
    (90, 100, InferencePhase.PREFILL_HEAVY),
    (89, 100, InferencePhase.AMBIGUOUS),
    (15, 100, InferencePhase.DECODE_HEAVY),
    (50, 100, InferencePhase.BALANCED),
    (70, 100, InferencePhase.AMBIGUOUS),
    (30, 100, InferencePhase.AMBIGUOUS),
    (40, 100, InferencePhase.BALANCED),
    (50, 100, InferencePhase.BALANCED),
    (60, 100, InferencePhase.BALANCED),
    (100, 100, InferencePhase.PREFILL_ONLY),
    (20, 100, InferencePhase.DECODE_HEAVY),
    (21, 100, InferencePhase.AMBIGUOUS),
    (0, 100, InferencePhase.DECODE_ONLY),
])
def test_determine_phase_from_batch_composition_stats(prefill_tokens,
                                                      total_tokens,
                                                      expected_phase):
    """Tests the phase determination logic based on prefill ratios."""
    stats = {
        "num_prefill_tokens": prefill_tokens,
        "total_num_scheduled_tokens": total_tokens
    }
    phase = determine_phase_from_batch_composition_stats(stats)
    assert phase == expected_phase


@pytest.fixture
def aggregated_stats_logger_fixture(tmp_path):
    """Fixture to mock dependencies for AggregatedStatsLogger."""
    target_module = "tpu_inference.runner.utils"
    mock_storage = MagicMock()
    cloud_mock = MagicMock()
    cloud_mock.storage = mock_storage
    with patch(f"{target_module}.datetime") as mock_datetime, \
         patch(f"{target_module}.atexit") as mock_atexit, \
         patch("threading.Thread") as mock_thread, \
         patch.dict("sys.modules", {"google.cloud": cloud_mock, "google.cloud.storage": mock_storage}), \
         patch("tempfile.gettempdir", return_value=str(tmp_path)):

        mock_now = MagicMock()
        mock_now.strftime.return_value = "2025_01_01_12_00_00"
        mock_datetime.datetime.now.return_value = mock_now

        yield {
            "mock_datetime": mock_datetime,
            "mock_atexit": mock_atexit,
            "mock_thread": mock_thread,
            "mock_storage": mock_storage,
            "tmp_path": tmp_path,
        }


def test_aggregated_stats_logger_initialization_local_path(
        aggregated_stats_logger_fixture):
    """Test logger initialization with a local directory."""
    tmp_path = aggregated_stats_logger_fixture["tmp_path"]
    profile_dir = tmp_path / "profiles"
    logger = AggregatedStatsLogger(profile_dir=str(profile_dir))

    expected_filename = "all_batches_stats_2025_01_01_12_00_00.jsonl"
    expected_path = profile_dir / expected_filename

    assert logger.profile_dir == str(profile_dir)
    assert logger.local_temp_file == str(expected_path)
    assert logger.target_file == str(expected_path)
    assert profile_dir.exists()
    assert expected_path.exists()
    assert expected_path.read_text() == ""

    aggregated_stats_logger_fixture[
        "mock_atexit"].register.assert_called_once_with(logger.close)


def test_aggregated_stats_logger_initialization_gcs_path(
        aggregated_stats_logger_fixture):
    """Test logger initialization with a GCS directory."""
    tmp_path = aggregated_stats_logger_fixture["tmp_path"]
    profile_dir = "gs://my-bucket/profiles"
    logger = AggregatedStatsLogger(profile_dir=profile_dir)

    expected_filename = "all_batches_stats_2025_01_01_12_00_00.jsonl"
    expected_local_path = tmp_path / expected_filename
    expected_target_path = f"gs://my-bucket/profiles/{expected_filename}"

    assert logger.profile_dir == profile_dir
    assert logger.local_temp_file == str(expected_local_path)
    assert logger.target_file == expected_target_path
    assert expected_local_path.exists()
    assert expected_local_path.read_text() == ""

    aggregated_stats_logger_fixture[
        "mock_atexit"].register.assert_called_once_with(logger.close)


def test_aggregated_stats_logger_log_single_entry(
        aggregated_stats_logger_fixture):
    """Test logging a single statistics dictionary."""
    tmp_path = aggregated_stats_logger_fixture["tmp_path"]
    profile_dir = tmp_path / "logs"
    logger = AggregatedStatsLogger(profile_dir=str(profile_dir))

    stats = {"batch_id": 1, "tokens": 100}
    logger.log(stats)
    logger.flush()

    expected_json = '{"batch_id": 1, "tokens": 100}\n'
    local_file_path = Path(logger.local_temp_file)
    assert local_file_path.read_text() == expected_json


def test_aggregated_stats_logger_auto_flush(aggregated_stats_logger_fixture):
    """Test that flush is called automatically after flush_interval."""
    profile_dir = "gs://my-bucket/logs"
    flush_interval = 3
    logger = AggregatedStatsLogger(profile_dir=profile_dir,
                                   flush_interval=flush_interval)
    mock_thread = aggregated_stats_logger_fixture["mock_thread"]
    mock_storage = aggregated_stats_logger_fixture["mock_storage"]

    for i in range(flush_interval - 1):
        logger.log({"step": i})
    mock_thread.assert_not_called()
    mock_storage.Client.assert_not_called()

    logger.log({"step": flush_interval - 1})
    mock_thread.assert_called_once()
    mock_thread.return_value.start.assert_called_once()
    mock_storage.Client.assert_not_called()


def test_aggregated_stats_logger_close_flushes_and_cleans_up_gcs(
        aggregated_stats_logger_fixture):
    """Test that close() flushes and removes the local temp file for GCS."""
    profile_dir = "gs://my-bucket/logs"
    logger = AggregatedStatsLogger(profile_dir=profile_dir)
    mock_thread = aggregated_stats_logger_fixture["mock_thread"]
    mock_storage = aggregated_stats_logger_fixture["mock_storage"]
    logger.log({"step": 1})
    local_file_path = Path(logger.local_temp_file)

    assert local_file_path.exists()

    logger.close()
    mock_thread.assert_not_called()
    mock_storage.Client.assert_called_once()
    assert not local_file_path.exists()


@pytest.fixture
def profiler_fixture(tmp_path):
    """Fixture to set up a PhasedBasedProfiler with mocked dependencies."""
    target_module = "tpu_inference.runner.utils"
    with patch(f"{target_module}.jax.profiler.start_trace") as mock_start, \
         patch(f"{target_module}.jax.profiler.stop_trace") as mock_stop, \
         patch("builtins.open", mock_open()) as mock_file, \
         patch(f"{target_module}.datetime") as mock_datetime, \
         patch(f"{target_module}.InferencePhase", InferencePhase), \
         patch(f"{target_module}.determine_phase_from_batch_composition_stats") as mock_determine_phase, \
         patch.object(PhasedBasedProfiler, "_resolve_canonical_dst_ts",
                      return_value="2024_01_01_12_00_00"), \
         patch.object(PhasedBasedProfiler, "_merge_profile_directories"):

        mock_now = MagicMock()
        mock_now.strftime.return_value = "2024_01_01_12_00_00"
        mock_datetime.datetime.now.return_value = mock_now

        profiler = PhasedBasedProfiler(profile_dir=str(tmp_path))
        profiler.track_concurrency = True
        profiler.num_steps_to_profile_for = PHASED_PROFILER_NUM_STEPS_TO_PROFILE_FOR

        yield {
            "profiler": profiler,
            "mock_start": mock_start,
            "mock_stop": mock_stop,
            "mock_file": mock_file,
            "mock_determine_phase": mock_determine_phase,
        }


def test_phased_profiler_full_cycle(profiler_fixture):
    """Tests a full start-step-stop profiling cycle for one phase."""
    profiler = profiler_fixture["profiler"]
    mock_start = profiler_fixture["mock_start"]
    mock_stop = profiler_fixture["mock_stop"]
    mock_file = profiler_fixture["mock_file"]
    mock_determine_phase = profiler_fixture["mock_determine_phase"]

    stats = {"num_reqs": 2, "total_num_scheduled_tokens": 100}

    # 1. Start profiling on PREFILL_HEAVY phase
    mock_determine_phase.return_value = InferencePhase.PREFILL_HEAVY
    profiler.step(stats)
    mock_start.assert_called_once()
    assert profiler.profiling_n_steps_left == PHASED_PROFILER_NUM_STEPS_TO_PROFILE_FOR
    assert profiler.current_phase == "prefill_heavy_concur_2"
    assert (InferencePhase.PREFILL_HEAVY,
            2) in profiler.inference_phases_profiled
    assert mock_file().write.call_count == 1  # Wrote stats on start

    # 2. Step profiling (N-1 steps)
    for i in range(PHASED_PROFILER_NUM_STEPS_TO_PROFILE_FOR - 1):
        profiler.step(stats)
        assert profiler.profiling_n_steps_left == PHASED_PROFILER_NUM_STEPS_TO_PROFILE_FOR - 1 - i
        mock_start.assert_called_once()  # Not called again
        mock_stop.assert_not_called()

    # 3. Final step stops profiling
    profiler.step(stats)
    mock_stop.assert_called_once()
    assert profiler.profiling_n_steps_left == 0
    assert profiler.current_phase == ""
    assert mock_file(
    ).write.call_count == PHASED_PROFILER_NUM_STEPS_TO_PROFILE_FOR + 1


def test_phased_profiler_ignores_initial_request(profiler_fixture):
    """Tests that profiling is not triggered for initial single-token requests."""
    profiler = profiler_fixture["profiler"]
    mock_start = profiler_fixture["mock_start"]
    mock_determine_phase = profiler_fixture["mock_determine_phase"]

    mock_determine_phase.return_value = InferencePhase.PREFILL_HEAVY

    profiler.step({"num_reqs": 1, "total_num_scheduled_tokens": 1})
    mock_start.assert_not_called()

    profiler.step({"num_reqs": 2, "total_num_scheduled_tokens": 1})
    mock_start.assert_not_called()

    profiler.step({"num_reqs": 2, "total_num_scheduled_tokens": 2})
    mock_start.assert_called_once()


def test_phased_profiler_handles_all_phases(profiler_fixture):
    """Tests that the profiler can profile all defined phases sequentially."""
    profiler = profiler_fixture["profiler"]
    mock_start = profiler_fixture["mock_start"]
    mock_stop = profiler_fixture["mock_stop"]
    mock_determine_phase = profiler_fixture["mock_determine_phase"]

    stats = {"num_reqs": 2, "total_num_scheduled_tokens": 100}
    phases_to_profile = [
        InferencePhase.PREFILL_ONLY, InferencePhase.PREFILL_HEAVY,
        InferencePhase.DECODE_ONLY, InferencePhase.DECODE_HEAVY,
        InferencePhase.BALANCED
    ]

    for i, phase in enumerate(phases_to_profile):
        # Start profiling for the new phase
        mock_determine_phase.return_value = phase
        profiler.step(stats)
        assert mock_start.call_count == i + 1
        assert profiler.current_phase == f"{phase.name.lower()}_concur_2"
        assert (phase, 2) in profiler.inference_phases_profiled

        # Step until profiling stops for this phase
        for _ in range(PHASED_PROFILER_NUM_STEPS_TO_PROFILE_FOR):
            profiler.step(stats)

        assert mock_stop.call_count == i + 1
        assert profiler.current_phase == ""

    # After all phases seen, should not start again
    mock_determine_phase.return_value = InferencePhase.PREFILL_HEAVY
    profiler.step(stats)
    assert mock_start.call_count == len(phases_to_profile)


def test_phased_profiler_skips_decode_steps_before_profiling(profiler_fixture):
    """Tests that the profiler skips N decode-heavy steps before profiling."""
    profiler = profiler_fixture["profiler"]
    mock_start = profiler_fixture["mock_start"]
    mock_stop = profiler_fixture["mock_stop"]
    mock_determine_phase = profiler_fixture["mock_determine_phase"]

    num_steps_to_skip = 3
    profiler.num_decode_steps_to_skip = num_steps_to_skip

    stats = {"num_reqs": 2, "total_num_scheduled_tokens": 100}
    mock_determine_phase.return_value = InferencePhase.DECODE_HEAVY

    # Each of these steps should be skipped (no profiling started)
    for i in range(num_steps_to_skip):
        profiler.step(stats)
        assert profiler.decode_steps_skipped == i + 1
        mock_start.assert_not_called()
        assert (InferencePhase.DECODE_HEAVY,
                2) not in profiler.inference_phases_profiled

    # The next step should actually start profiling
    profiler.step(stats)
    mock_start.assert_called_once()
    assert (InferencePhase.DECODE_HEAVY,
            2) in profiler.inference_phases_profiled
    assert profiler.current_phase == "decode_heavy_concur_2"
    assert profiler.profiling_n_steps_left == PHASED_PROFILER_NUM_STEPS_TO_PROFILE_FOR

    # Complete the profiling cycle
    for _ in range(PHASED_PROFILER_NUM_STEPS_TO_PROFILE_FOR):
        profiler.step(stats)
    mock_stop.assert_called_once()
    assert profiler.current_phase == ""


def test_phased_profiler_skip_only_affects_decode_heavy(profiler_fixture):
    """Tests that the skip logic only applies to the DECODE_HEAVY phase."""
    profiler = profiler_fixture["profiler"]
    mock_start = profiler_fixture["mock_start"]
    mock_stop = profiler_fixture["mock_stop"]
    mock_determine_phase = profiler_fixture["mock_determine_phase"]

    profiler.num_decode_steps_to_skip = 5  # Large skip count

    stats = {"num_reqs": 2, "total_num_scheduled_tokens": 100}

    # PREFILL_HEAVY should start profiling immediately (no skipping)
    mock_determine_phase.return_value = InferencePhase.PREFILL_HEAVY
    profiler.step(stats)
    mock_start.assert_called_once()
    assert (InferencePhase.PREFILL_HEAVY,
            2) in profiler.inference_phases_profiled
    assert profiler.decode_steps_skipped == 0  # Not incremented

    # Complete the PREFILL_HEAVY profiling cycle
    for _ in range(PHASED_PROFILER_NUM_STEPS_TO_PROFILE_FOR):
        profiler.step(stats)
    mock_stop.assert_called_once()

    # BALANCED should also start immediately (no skipping)
    mock_determine_phase.return_value = InferencePhase.BALANCED
    profiler.step(stats)
    assert mock_start.call_count == 2
    assert (InferencePhase.BALANCED, 2) in profiler.inference_phases_profiled
    assert profiler.decode_steps_skipped == 0  # Still not incremented

    # Complete the BALANCED profiling cycle
    for _ in range(PHASED_PROFILER_NUM_STEPS_TO_PROFILE_FOR):
        profiler.step(stats)
    assert mock_stop.call_count == 2

    # DECODE_HEAVY should be skipped
    mock_determine_phase.return_value = InferencePhase.DECODE_HEAVY
    profiler.step(stats)
    assert mock_start.call_count == 2  # Not started yet
    assert profiler.decode_steps_skipped == 1


def test_phased_profiler_skips_decode_only_steps_based_on_kv_len(
        profiler_fixture):
    """Tests that the profiler skips DECODE_ONLY steps until min KV len reaches threshold."""
    profiler = profiler_fixture["profiler"]
    mock_start = profiler_fixture["mock_start"]
    mock_stop = profiler_fixture["mock_stop"]
    mock_determine_phase = profiler_fixture["mock_determine_phase"]

    kv_len_threshold = 10
    profiler.decode_kv_len_threshold = kv_len_threshold

    stats = {"num_reqs": 2, "total_num_scheduled_tokens": 100, "min_kv_len": 5}
    mock_determine_phase.return_value = InferencePhase.DECODE_ONLY

    # Should be skipped as min_kv_len (5) < threshold (10)
    profiler.step(stats)
    mock_start.assert_not_called()
    assert (InferencePhase.DECODE_ONLY,
            2) not in profiler.inference_phases_profiled

    # Should start profiling as min_kv_len (10) >= threshold (10)
    stats["min_kv_len"] = 10
    profiler.step(stats)
    mock_start.assert_called_once()
    assert (InferencePhase.DECODE_ONLY,
            2) in profiler.inference_phases_profiled
    assert profiler.current_phase == "decode_only_concur_2"
    assert profiler.profiling_n_steps_left == PHASED_PROFILER_NUM_STEPS_TO_PROFILE_FOR

    # Profiling continues
    stats["min_kv_len"] = 11
    profiler.step(stats)
    mock_start.assert_called_once()

    # Complete the profiling cycle (1 more step already done in the step above)
    for _ in range(PHASED_PROFILER_NUM_STEPS_TO_PROFILE_FOR - 1):
        profiler.step(stats)
    mock_stop.assert_called_once()
    assert profiler.current_phase == ""


def test_phased_profiler_track_concurrency_disabled(profiler_fixture):
    """Tests that when track_concurrency is False, phase names omit concurrency suffix."""
    profiler = profiler_fixture["profiler"]
    profiler.track_concurrency = False
    mock_start = profiler_fixture["mock_start"]
    mock_determine_phase = profiler_fixture["mock_determine_phase"]

    stats = {"num_reqs": 2, "total_num_scheduled_tokens": 100}
    mock_determine_phase.return_value = InferencePhase.PREFILL_HEAVY

    profiler.step(stats)
    mock_start.assert_called_once()
    assert profiler.current_phase == "prefill_heavy"
    assert InferencePhase.PREFILL_HEAVY in profiler.inference_phases_profiled


def _stage_dp_rank_capture(rank_dir, ts_name, filename, content):
    """Helper: simulate JAX writing one xplane file under dp_rank_N/plugins/profile/<ts>/."""
    ts_dir = rank_dir / "plugins" / "profile" / ts_name
    ts_dir.mkdir(parents=True)
    (ts_dir / filename).write_text(content)
    return ts_dir


def test_resolve_canonical_dst_ts_rank_zero_writes_marker(tmp_path):
    """Rank 0 picks the canonical ts and writes a marker keyed by ppid."""
    profiler = PhasedBasedProfiler(profile_dir=str(tmp_path), worker_rank=0)
    phase_dir = tmp_path / "prefill_heavy"
    phase_dir.mkdir()

    ts = profiler._resolve_canonical_dst_ts(str(phase_dir))

    marker = phase_dir / f".canonical_ts_{os.getppid()}"
    assert marker.exists()
    assert marker.read_text().strip() == ts


def test_resolve_canonical_dst_ts_non_zero_rank_reads_marker(tmp_path):
    """Non-zero rank reads whatever rank 0 already published."""
    phase_dir = tmp_path / "prefill_heavy"
    phase_dir.mkdir()
    marker = phase_dir / f".canonical_ts_{os.getppid()}"
    marker.write_text("2026_05_06_04_47_36")

    profiler = PhasedBasedProfiler(profile_dir=str(tmp_path), worker_rank=2)
    ts = profiler._resolve_canonical_dst_ts(str(phase_dir))

    assert ts == "2026_05_06_04_47_36"


def test_resolve_canonical_dst_ts_non_zero_rank_falls_back_on_timeout(
        tmp_path):
    """When rank 0 never publishes, a non-zero rank falls back to own ts."""
    phase_dir = tmp_path / "prefill_heavy"
    phase_dir.mkdir()

    profiler = PhasedBasedProfiler(profile_dir=str(tmp_path), worker_rank=1)
    # Speed the test up by shrinking the timeout.
    profiler._CANONICAL_TS_POLL_TIMEOUT_S = 0.1
    profiler._CANONICAL_TS_POLL_INTERVAL_S = 0.02

    ts = profiler._resolve_canonical_dst_ts(str(phase_dir))

    # Format check: looks like a strftime("%Y_%m_%d_%H_%M_%S") string.
    import datetime as _dt
    _dt.datetime.strptime(ts, "%Y_%m_%d_%H_%M_%S")


def test_merge_profile_directories_single_rank(tmp_path):
    """Single rank, non-MPMD: capture moves from sandbox to <phase>/plugins/
    profile/<canonical_ts>/ with original filename preserved."""
    profiler = PhasedBasedProfiler(profile_dir=str(tmp_path), worker_rank=0)
    phase_dir = tmp_path / "prefill_heavy"
    rank_dir = phase_dir / "dp_rank_0"
    rank_dir.mkdir(parents=True)
    profiler.profile_dir_with_phase_suffix = str(rank_dir)
    profiler._canonical_dst_ts = "2026_05_06_04_47_36"
    _stage_dp_rank_capture(rank_dir, "2026_05_06_04_47_36_jax",
                           "t1v-n-host-w-0.xplane.pb", "data_0")

    profiler._merge_profile_directories()

    dst = phase_dir / "plugins" / "profile" / "2026_05_06_04_47_36"
    assert (dst / "t1v-n-host-w-0.xplane.pb").read_text() == "data_0"
    # Sandbox plugins/ subtree cleaned up; dp_rank_0/ itself remains for stats.
    assert not (rank_dir / "plugins").exists()
    assert rank_dir.exists()


def test_merge_profile_directories_mpmd(tmp_path, monkeypatch):
    """MPMD: 4 ranks captured to their own sandboxes with identical
    filenames; each moves to the SAME canonical ts dir with dp{N}_ prefix."""
    monkeypatch.setenv("TPU_MULTIPROCESS_DP", "1")
    phase_dir = tmp_path / "prefill_heavy"

    canonical_ts = "2026_05_06_04_47_36"
    for rank in range(4):
        profiler = PhasedBasedProfiler(profile_dir=str(tmp_path),
                                       worker_rank=rank)
        rank_dir = phase_dir / f"dp_rank_{rank}"
        rank_dir.mkdir(parents=True)
        profiler.profile_dir_with_phase_suffix = str(rank_dir)
        profiler._canonical_dst_ts = canonical_ts
        # Each rank's stop_trace lands in its own jax ts dir, identical filenames.
        _stage_dp_rank_capture(rank_dir, f"jax_ts_{rank}",
                               "t1v-n-host-w-0.xplane.pb",
                               f"rank_{rank}_xplane")
        # Add the trace file in the same staged ts dir.
        (rank_dir / "plugins" / "profile" / f"jax_ts_{rank}" /
         "t1v-n-host-w-0.trace.json.gz").write_text(f"rank_{rank}_trace")
        profiler._merge_profile_directories()

    dst = phase_dir / "plugins" / "profile" / canonical_ts
    assert dst.exists()
    for rank in range(4):
        assert (dst / f"dp{rank}_t1v-n-host-w-0.xplane.pb"
                ).read_text() == f"rank_{rank}_xplane"
        assert (dst / f"dp{rank}_t1v-n-host-w-0.trace.json.gz"
                ).read_text() == f"rank_{rank}_trace"
        assert not (phase_dir / f"dp_rank_{rank}" / "plugins").exists()


def test_merge_profile_directories_ignores_stale_prior_run_data(tmp_path):
    """Stale ts dirs from prior runs in <phase>/plugins/profile/ stay put;
    the new run lands in its own canonical ts dir and never reads stale dirs."""
    phase_dir = tmp_path / "prefill_heavy"
    # Prior run leftover.
    stale = phase_dir / "plugins" / "profile" / "2025_01_01_00_00_00"
    stale.mkdir(parents=True)
    (stale / "old_data.xplane.pb").write_text("OLD")

    profiler = PhasedBasedProfiler(profile_dir=str(tmp_path), worker_rank=0)
    rank_dir = phase_dir / "dp_rank_0"
    rank_dir.mkdir()
    profiler.profile_dir_with_phase_suffix = str(rank_dir)
    profiler._canonical_dst_ts = "2026_05_06_04_47_36"
    _stage_dp_rank_capture(rank_dir, "jax_ts", "new.xplane.pb", "NEW")

    profiler._merge_profile_directories()

    # Stale data untouched.
    assert (stale / "old_data.xplane.pb").read_text() == "OLD"
    # New data lands in its own canonical dir.
    new_dst = phase_dir / "plugins" / "profile" / "2026_05_06_04_47_36"
    assert (new_dst / "new.xplane.pb").read_text() == "NEW"


def test_host_extract_sampled_tokens_multihost_replicated_shards():
    """Extracts tokens from local shard when safe_device_get raises on non-addressable array."""
    shard_data = np.array([42, 43], dtype=np.int32)
    fake_shard = MagicMock()
    fake_shard.data = shard_data
    fake_shard.index = (slice(None), )

    fake_arr = MagicMock(spec=jax.Array)
    fake_arr.shape = (2, )
    fake_arr.dtype = np.int32
    fake_arr.is_fully_addressable = False
    fake_arr.is_fully_replicated = False
    fake_arr.sharding.has_addressable_devices = True
    fake_arr.addressable_shards = [fake_shard]

    with patch("tpu_inference.runner.utils.common_utils.safe_device_get",
               side_effect=RuntimeError("Non-addressable array")):
        tokens = host_extract_sampled_tokens(
            runner=MagicMock(),
            spec_decode_metadata=None,
            sampled_output=fake_arr,
            logits_indices_selector=None,
            discard_sampled_tokens_req_indices=[],
            num_reqs=2,
        )
    assert tokens == [[42], [43]]


def test_host_extract_sampled_tokens_multihost_partitioned_shards():
    """Reconstructs partitioned tokens from addressable_shards via shard.index."""
    shard0 = MagicMock()
    shard0.data = np.array([10, 11], dtype=np.int32)
    shard0.index = (slice(0, 2), )

    shard1 = MagicMock()
    shard1.data = np.array([12, 13], dtype=np.int32)
    shard1.index = (slice(2, 4), )

    fake_arr = MagicMock(spec=jax.Array)
    fake_arr.shape = (4, )
    fake_arr.dtype = np.int32
    fake_arr.is_fully_addressable = False
    fake_arr.is_fully_replicated = False
    fake_arr.sharding.has_addressable_devices = True
    fake_arr.addressable_shards = [shard0, shard1]

    with patch("tpu_inference.runner.utils.common_utils.safe_device_get",
               side_effect=RuntimeError("Non-addressable array")):
        tokens = host_extract_sampled_tokens(
            runner=MagicMock(),
            spec_decode_metadata=None,
            sampled_output=fake_arr,
            logits_indices_selector=None,
            discard_sampled_tokens_req_indices=[],
            num_reqs=4,
        )
    assert tokens == [[10], [11], [12], [13]]


def test_host_extract_sampled_tokens_multihost_partial_shards_raises():
    """Raises when local shards do not cover the full sampled token array."""
    shard0 = MagicMock()
    shard0.data = np.array([10, 11], dtype=np.int32)
    shard0.index = (slice(0, 2), )

    fake_arr = MagicMock(spec=jax.Array)
    fake_arr.shape = (4, )
    fake_arr.dtype = np.int32
    fake_arr.is_fully_addressable = False
    fake_arr.is_fully_replicated = False
    fake_arr.sharding.has_addressable_devices = True
    fake_arr.addressable_shards = [shard0]

    with patch("tpu_inference.runner.utils.common_utils.safe_device_get",
               side_effect=RuntimeError("Non-addressable array")):
        with pytest.raises(RuntimeError, match="covered 2/4"):
            host_extract_sampled_tokens(
                runner=MagicMock(),
                spec_decode_metadata=None,
                sampled_output=fake_arr,
                logits_indices_selector=None,
                discard_sampled_tokens_req_indices=[],
                num_reqs=4,
            )


def test_host_extract_sampled_tokens_no_addressable_devices():
    """Returns zero-initialized tokens when sharding has no addressable devices."""
    fake_arr = MagicMock(spec=jax.Array)
    fake_arr.shape = (3, )
    fake_arr.dtype = np.int32
    fake_arr.is_fully_addressable = False
    fake_arr.sharding.has_addressable_devices = False
    fake_arr.addressable_shards = []

    tokens = host_extract_sampled_tokens(
        runner=MagicMock(),
        spec_decode_metadata=None,
        sampled_output=fake_arr,
        logits_indices_selector=None,
        discard_sampled_tokens_req_indices=[],
        num_reqs=3,
    )
    assert tokens == [[0], [0], [0]]


class TestGetEosTokenId:
    """Tests for get_eos_token_id config extraction, deduplication, and fallbacks."""

    def test_single_eos_from_hf_config(self):
        cfg = SimpleNamespace(hf_config=SimpleNamespace(eos_token_id=151643))
        assert get_eos_token_id(cfg) == (151643, )

    def test_list_eos_from_hf_config(self):
        cfg = SimpleNamespace(hf_config=SimpleNamespace(
            eos_token_id=[151643, 151645]))
        assert get_eos_token_id(cfg) == (151643, 151645)

    def test_eos_from_hf_text_config(self):
        cfg = SimpleNamespace(hf_text_config=SimpleNamespace(eos_token_id=42))
        assert get_eos_token_id(cfg) == (42, )

    def test_eos_from_generation_config(self):
        cfg = SimpleNamespace(
            try_get_generation_config=lambda: {"eos_token_id": [100, 200]})
        assert get_eos_token_id(cfg) == (100, 200)

    def test_deduplication_and_order_preservation(self):
        cfg = SimpleNamespace(
            hf_config=SimpleNamespace(eos_token_id=[10, 20]),
            hf_text_config=SimpleNamespace(eos_token_id=20),
            try_get_generation_config=lambda: {"eos_token_id": [30, 10]},
        )
        assert get_eos_token_id(cfg) == (10, 20, 30)

    def test_filters_invalid_types_and_mocks(self):
        cfg = SimpleNamespace(
            hf_config=SimpleNamespace(eos_token_id=MagicMock()),
            hf_text_config=SimpleNamespace(
                eos_token_id=["invalid", True, False, None, 99]),
            try_get_generation_config=lambda: {"eos_token_id": "bad"},
        )
        assert get_eos_token_id(cfg) == (99, )

    def test_fallback_to_vocab_size(self):
        cfg = SimpleNamespace(
            hf_config=SimpleNamespace(eos_token_id=None),
            get_vocab_size=lambda: 32000,
        )
        assert get_eos_token_id(cfg) == (31999, )

    def test_fallback_to_empty_when_no_config(self):
        cfg = SimpleNamespace()
        assert get_eos_token_id(cfg) == ()

    def test_generation_config_exception_handled(self):

        def bad_gen():
            raise RuntimeError("corrupted")

        cfg = SimpleNamespace(
            try_get_generation_config=bad_gen,
            get_vocab_size=lambda: 1000,
        )
        assert get_eos_token_id(cfg) == (999, )


def test_phased_profiler_explicit_config_overrides_env(monkeypatch, tmp_path):
    """Explicit PhasedBasedProfiler args take precedence over env vars."""
    monkeypatch.setenv("PHASED_PROFILER_NUM_STEPS_TO_PROFILE_FOR", "99")
    monkeypatch.setenv("PHASED_PROFILER_NUM_DECODE_STEPS_TO_SKIP", "50")
    monkeypatch.setenv("PHASED_PROFILER_DECODE_ONLY_KV_LEN_THRESHOLD", "256")
    monkeypatch.setenv("PHASED_PROFILER_TRACK_CONCURRENCY", "false")

    profiler = PhasedBasedProfiler(
        profile_dir=str(tmp_path),
        num_steps_to_profile_for=7,
        num_decode_steps_to_skip=3,
        decode_kv_len_threshold=128,
        track_concurrency=True,
    )
    assert profiler.num_steps_to_profile_for == 7
    assert profiler.num_decode_steps_to_skip == 3
    assert profiler.decode_kv_len_threshold == 128
    assert profiler.track_concurrency is True


def test_phased_profiler_explicit_falsy_overrides_and_type_check(
        monkeypatch, tmp_path):
    monkeypatch.setenv("PHASED_PROFILER_NUM_DECODE_STEPS_TO_SKIP", "50")
    monkeypatch.setenv("PHASED_PROFILER_TRACK_CONCURRENCY", "true")

    profiler = PhasedBasedProfiler(
        profile_dir=str(tmp_path),
        num_decode_steps_to_skip=0,
        track_concurrency=False,
    )
    assert profiler.num_decode_steps_to_skip == 0
    assert profiler.track_concurrency is False

    with pytest.raises(TypeError, match="track_concurrency must be a bool"):
        PhasedBasedProfiler(
            profile_dir=str(tmp_path),
            track_concurrency="false",
        )
