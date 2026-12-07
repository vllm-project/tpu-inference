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
from unittest.mock import call, patch

import numba
import numpy as np
import pytest

from tpu_inference.spec_decode import ngram_proposer
from tpu_inference.spec_decode.ngram_proposer import NgramProposer

MAX_NUM_SEQS = 4
MAX_MODEL_LEN = 64
MIN_N = 2
MAX_N = 4
K = 3


def _vllm_config(max_num_seqs=MAX_NUM_SEQS, max_model_len=MAX_MODEL_LEN):
    return SimpleNamespace(
        speculative_config=SimpleNamespace(prompt_lookup_min=MIN_N,
                                           prompt_lookup_max=MAX_N,
                                           num_speculative_tokens=K),
        model_config=SimpleNamespace(max_model_len=max_model_len),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
    )


def _runner_batch():
    """A batch shaped and typed like the runner's InputBatch buffers."""
    token_ids_cpu = np.zeros((MAX_NUM_SEQS, MAX_MODEL_LEN), dtype=np.int32)
    token_ids_cpu[0, :6] = [10, 20, 30, 40, 10, 20]
    num_tokens_no_spec = np.zeros(MAX_NUM_SEQS, dtype=np.int32)
    num_tokens_no_spec[0] = 6
    sampled_token_ids = [[20]] + [[]] * (MAX_NUM_SEQS - 1)
    return sampled_token_ids, num_tokens_no_spec, token_ids_cpu


def _random_batch(rng, num_requests, max_model_len):
    """Random contexts over a tiny vocabulary, so that n-grams repeat.

    Covers empty and full contexts and requests without sampled tokens.
    """
    token_ids_cpu = rng.integers(0,
                                 4,
                                 size=(num_requests, max_model_len),
                                 dtype=np.int32)
    num_tokens_no_spec = rng.integers(0, max_model_len + 1,
                                      size=num_requests).astype(np.int32)
    sampled_token_ids = [[1] if rng.random() < 0.8 else []
                         for _ in range(num_requests)]
    return sampled_token_ids, num_tokens_no_spec, token_ids_cpu


def _reference_draft(context, max_model_len):
    """Brute-force statement of what the proposer drafts for one request."""
    total = len(context)
    k = min(K, max_model_len - total)
    if total < MIN_N or k <= 0:
        return []
    # The longest suffix n-gram that also occurs earlier in the context; the
    # earliest occurrence wins, and the draft is what followed it.
    for n in range(min(MAX_N, total - 1), MIN_N - 1, -1):
        suffix = context[total - n:]
        for start in range(total - n):
            if context[start:start + n] == suffix:
                return context[start + n:start + n + k]
    return []


def test_init_warms_up_the_kernel_with_the_runner_types():
    """__init__ must run the kernel, with the argument types real batches use.

    Numba compiles one specialization per argument type signature, so a
    warm-up that never reaches the kernel, or reaches it with other types,
    leaves the compilation to the first request.
    """
    with patch.object(ngram_proposer, "batch_propose_numba") as kernel:
        proposer = NgramProposer(_vllm_config())
        kernel.assert_called_once()
        warmup_types = [numba.typeof(a) for a in kernel.call_args.args]

        kernel.reset_mock()
        proposer.propose(K, *_runner_batch())
        kernel.assert_called_once()
        request_types = [numba.typeof(a) for a in kernel.call_args.args]

    assert warmup_types == request_types


def test_init_leaves_no_drafts_behind():
    proposer = NgramProposer(_vllm_config())

    assert not proposer.valid_ngram_num_drafts.any()
    assert not proposer.valid_ngram_draft.any()


def test_propose_after_init():
    proposer = NgramProposer(_vllm_config())

    drafts = proposer.propose(K, *_runner_batch())

    # [10, 20] matches the start of the context, so the draft is what
    # followed it there; requests without sampled tokens get no draft.
    assert drafts == [[30, 40, 10], [], [], []]


@pytest.mark.parametrize(
    "cpu_count, numba_threads, multiprocess_dp, expected",
    [
        (64, 64, None, 8),  # capped
        (8, 8, None, 4),  # half of the logical cores
        (64, 64, "0", 8),  # single-process DP: still one proposer
        (64, 64, "1", 1),  # one proposer per DP engine process
        (64, 2, None, 2),  # numba was started with fewer threads
        (1, 1, None, 1),
        (None, 64, None, 1),  # cpu count unknown
    ])
def test_thread_budget(monkeypatch, cpu_count, numba_threads, multiprocess_dp,
                       expected):
    if multiprocess_dp is None:
        monkeypatch.delenv("TPU_MULTIPROCESS_DP", raising=False)
    else:
        monkeypatch.setenv("TPU_MULTIPROCESS_DP", multiprocess_dp)

    with patch.object(ngram_proposer.os, "cpu_count", return_value=cpu_count), \
         patch.object(numba.config, "NUMBA_NUM_THREADS", numba_threads), \
         patch.object(ngram_proposer, "batch_propose_numba"), \
         patch.object(ngram_proposer, "set_num_threads"):
        proposer = NgramProposer(_vllm_config())

    assert proposer.num_numba_thread_available == expected


@pytest.mark.parametrize(
    "num_tokens_threshold, num_requests, expected_threads",
    [
        (10**9, 8, 1),  # small batch: a single thread
        (0, 3, 3),  # large batch: one thread per request...
        (0, 8, 4),  # ...up to the budget
    ])
def test_threads_used_for_a_batch(num_tokens_threshold, num_requests,
                                  expected_threads):
    proposer = NgramProposer(_vllm_config(max_num_seqs=num_requests))
    proposer.num_numba_thread_available = 4
    proposer.num_tokens_threshold = num_tokens_threshold
    token_ids_cpu = np.zeros((num_requests, MAX_MODEL_LEN), dtype=np.int32)
    num_tokens_no_spec = np.full(num_requests, 6, dtype=np.int32)

    with patch.object(ngram_proposer, "batch_propose_numba"), \
         patch.object(ngram_proposer, "set_num_threads") as set_num_threads:
        proposer.propose(K, [[1]] * num_requests, num_tokens_no_spec,
                         token_ids_cpu)

    # Set for the kernel, then restored.
    assert set_num_threads.call_args_list == [
        call(expected_threads),
        call(numba.get_num_threads())
    ]


def test_finished_requests_do_not_count_towards_the_threshold():
    """The runner passes its whole buffer, and the slots past the live
    requests keep the token counts of requests that have finished."""
    max_num_reqs, num_requests = 8, 2
    proposer = NgramProposer(_vllm_config(max_num_seqs=max_num_reqs))
    proposer.num_numba_thread_available = 4
    token_ids_cpu = np.zeros((max_num_reqs, MAX_MODEL_LEN), dtype=np.int32)
    num_tokens_no_spec = np.full(max_num_reqs,
                                 proposer.num_tokens_threshold,
                                 dtype=np.int32)
    num_tokens_no_spec[:num_requests] = 6

    with patch.object(ngram_proposer, "batch_propose_numba"), \
         patch.object(ngram_proposer, "set_num_threads") as set_num_threads:
        proposer.propose(K, [[1]] * num_requests, num_tokens_no_spec,
                         token_ids_cpu)

    assert set_num_threads.call_args_list == [
        call(1), call(numba.get_num_threads())
    ]


@pytest.mark.parametrize("num_threads", [1, 4])
def test_propose_matches_brute_force(num_threads):
    num_requests, max_model_len = 16, 48
    proposer = NgramProposer(
        _vllm_config(max_num_seqs=num_requests, max_model_len=max_model_len))
    # Take the multi-threaded path whatever the batch size.
    proposer.num_numba_thread_available = min(num_threads,
                                              numba.config.NUMBA_NUM_THREADS)
    proposer.num_tokens_threshold = 0
    threads_before = numba.get_num_threads()
    rng = np.random.default_rng(0)

    for _ in range(50):
        sampled_token_ids, num_tokens_no_spec, token_ids_cpu = _random_batch(
            rng, num_requests, max_model_len)

        drafts = proposer.propose(K, sampled_token_ids, num_tokens_no_spec,
                                  token_ids_cpu)

        expected = [
            _reference_draft(token_ids_cpu[i, :num_tokens_no_spec[i]].tolist(),
                             max_model_len) if sampled_token_ids[i] else []
            for i in range(num_requests)
        ]
        assert drafts == expected

    assert numba.get_num_threads() == threads_before
