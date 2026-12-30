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
from unittest.mock import patch

import numba
import numpy as np

from tpu_inference.spec_decode import ngram_proposer
from tpu_inference.spec_decode.ngram_proposer import NgramProposer

MAX_NUM_SEQS = 4
MAX_MODEL_LEN = 64
K = 3


def _vllm_config():
    return SimpleNamespace(
        speculative_config=SimpleNamespace(prompt_lookup_min=2,
                                           prompt_lookup_max=4,
                                           num_speculative_tokens=K),
        model_config=SimpleNamespace(max_model_len=MAX_MODEL_LEN),
        scheduler_config=SimpleNamespace(max_num_seqs=MAX_NUM_SEQS),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )


def _runner_batch():
    """A batch shaped and typed like the runner's InputBatch buffers."""
    token_ids_cpu = np.zeros((MAX_NUM_SEQS, MAX_MODEL_LEN), dtype=np.int32)
    token_ids_cpu[0, :6] = [10, 20, 30, 40, 10, 20]
    num_tokens_no_spec = np.zeros(MAX_NUM_SEQS, dtype=np.int32)
    num_tokens_no_spec[0] = 6
    sampled_token_ids = [[20]] + [[]] * (MAX_NUM_SEQS - 1)
    return sampled_token_ids, num_tokens_no_spec, token_ids_cpu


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
