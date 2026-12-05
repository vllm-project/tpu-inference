# Copyright 2025 Google LLC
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

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from vllm.sampling_params import SamplingParams

from tpu_inference.layers.common.attention_metadata import \
    MAMBA_READ_OFFSET_FROM_BLOCK_TABLE
from tpu_inference.runner.input_batch import CachedRequestState, InputBatch
from tpu_inference.runner.persistent_batch_manager import \
    PersistentBatchManager


def _create_cached_request(req_id: str) -> CachedRequestState:
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=[1, 2, 3],
        mm_features=[],
        sampling_params=SamplingParams(temperature=0.0),
        pooling_params=None,
        block_ids=[[1]],
        num_computed_tokens=0,
        prefill_token_ids=[1, 2, 3],
        lora_request=None,
        output_token_ids=[],
    )


def _make_new_request_data(req_id: str, prefill_token_ids, block_ids):
    """A NewRequestData for a request resumed after preemption: since
    vllm-project/vllm#63373 it is re-sent in full, with prefill_token_ids
    holding the prompt ([1, 2, 3]) plus the tokens generated before."""
    new_req = MagicMock()
    new_req.req_id = req_id
    new_req.prompt_token_ids = [1, 2, 3]
    new_req.prefill_token_ids = list(prefill_token_ids)
    new_req.mm_features = []
    new_req.sampling_params = SamplingParams(temperature=0.0)
    new_req.pooling_params = None
    new_req.block_ids = block_ids
    new_req.num_computed_tokens = 0
    new_req.lora_request = None
    return new_req


def _make_scheduler_output(*,
                           scheduled_req_ids=(),
                           preempted_req_ids=None,
                           new_reqs=(),
                           new_block_ids=None):
    scheduler_output = MagicMock()
    req_data = MagicMock()
    req_data.req_ids = list(scheduled_req_ids)
    req_data.num_computed_tokens = [0] * len(req_data.req_ids)
    req_data.new_token_ids = [[] for _ in req_data.req_ids]
    if new_block_ids is None:
        req_data.new_block_ids = [None for _ in req_data.req_ids]
    else:
        req_data.new_block_ids = new_block_ids
    req_data.num_output_tokens = [0] * len(req_data.req_ids)
    scheduler_output.scheduled_cached_reqs = req_data
    scheduler_output.scheduled_new_reqs = list(new_reqs)
    scheduler_output.scheduled_spec_decode_tokens = {}
    scheduler_output.num_scheduled_tokens = {
        req_id: 1
        for req_id in list(scheduled_req_ids) +
        [new_req.req_id for new_req in new_reqs]
    }
    scheduler_output.total_num_scheduled_tokens = len(
        scheduler_output.num_scheduled_tokens)
    scheduler_output.finished_req_ids = set()
    scheduler_output.free_encoder_mm_hashes = []
    scheduler_output.preempted_req_ids = set(preempted_req_ids or ())
    scheduler_output.assigned_dp_rank = {}
    return scheduler_output


class MockInputBatch:
    """Lightweight mock InputBatch that tracks the state needed by
    _reorder_batch: req_ids, request_distribution, and swap_states."""

    def __init__(self, req_ids: list[str]):
        self.max_decode_tokens = 1
        self._req_ids = list(req_ids)
        self.req_id_to_index = {rid: i for i, rid in enumerate(req_ids)}
        self.request_distribution = [0, 0, 0]

    @property
    def num_reqs(self):
        return len(self._req_ids)

    @property
    def req_ids(self):
        return self._req_ids

    def swap_states(self, i: int, j: int):
        self._req_ids[i], self._req_ids[j] = (self._req_ids[j],
                                              self._req_ids[i])
        id_i, id_j = self._req_ids[i], self._req_ids[j]
        self.req_id_to_index[id_i] = i
        self.req_id_to_index[id_j] = j


def _create_manager(req_ids, num_scheduled_tokens_map):
    """Helper to create a PersistentBatchManager with a MockInputBatch
    and a mock scheduler_output.

    Args:
        req_ids: list of request id strings, in the order they appear
            in the batch.
        num_scheduled_tokens_map: dict mapping req_id -> num_scheduled_tokens.

    Returns:
        (manager, scheduler_output) tuple.
    """
    input_batch = MockInputBatch(req_ids)

    manager = PersistentBatchManager(
        requests={},
        input_batch=input_batch,
        encoder_cache={},
        uses_mrope=False,
        model_config=MagicMock(),
        is_last_rank=True,
    )

    scheduler_output = MagicMock()
    scheduler_output.num_scheduled_tokens = num_scheduled_tokens_map
    scheduler_output.total_num_scheduled_tokens = sum(
        num_scheduled_tokens_map.values())

    return manager, scheduler_output


class TestReorderBatch(unittest.TestCase):
    """Tests for the _reorder_batch method."""

    def test_empty_batch(self):
        """An empty batch should return 0 swaps and not modify anything."""
        manager, sched_out = _create_manager([], {})

        swap_cnt = manager._reorder_batch(sched_out)

        self.assertEqual(swap_cnt, 0)

    def test_all_decode_fast_path(self):
        """When all requests are decode (1 token each), the fast path should
        skip the two-pointer loop, return 0 swaps, and set distribution to
        all-decode."""
        req_ids = ["r0", "r1", "r2", "r3"]
        num_scheduled = {r: 1 for r in req_ids}
        manager, sched_out = _create_manager(req_ids, num_scheduled)

        with patch.object(manager.input_batch,
                          'swap_states',
                          wraps=manager.input_batch.swap_states) as mock_swap:
            swap_cnt = manager._reorder_batch(sched_out)

            self.assertEqual(swap_cnt, 0)
            self.assertEqual(manager.input_batch.request_distribution,
                             [4, 4, 4])
            mock_swap.assert_not_called()

    def test_mixed_batch_needs_swap(self):
        """Batch is [prefill, decode, decode, prefill] — needs reordering
        to move decodes to front."""
        req_ids = ["r0", "r1", "r2", "r3"]
        num_scheduled = {"r0": 10, "r1": 1, "r2": 1, "r3": 20}
        manager, sched_out = _create_manager(req_ids, num_scheduled)

        swap_cnt = manager._reorder_batch(sched_out)

        self.assertEqual(swap_cnt, 1)
        self.assertEqual(manager.input_batch.request_distribution, [2, 2, 4])
        result_ids = manager.input_batch.req_ids
        # First 2 should be decode requests
        for rid in result_ids[:2]:
            self.assertEqual(num_scheduled[rid], 1)
        # Last 2 should be prefill requests
        for rid in result_ids[2:]:
            self.assertGreater(num_scheduled[rid], 1)


class TestPersistentBatchManager(unittest.TestCase):

    def test_update_states_preserves_mamba_slot_for_unscheduled_request(self):
        req = _create_cached_request("req-0")
        requests = {req.req_id: req}
        input_batch = InputBatch(
            max_num_reqs=4,
            max_model_len=16,
            max_num_batched_tokens=16,
            pin_memory=False,
            vocab_size=128,
            block_sizes=[16],
        )
        input_batch.has_mamba_layers = True
        input_batch.add_request(req)
        req.mamba_read_offset = 2
        slot = int(input_batch.mamba_state_indices_cpu[0])

        manager = PersistentBatchManager(requests,
                                         input_batch,
                                         encoder_cache={},
                                         uses_mrope=False,
                                         model_config=MagicMock(),
                                         is_last_rank=True)

        manager.update_states(_make_scheduler_output(), None)

        self.assertEqual(req.mamba_state_slot, slot)
        self.assertEqual(req.mamba_read_offset, 2)
        self.assertFalse(
            any(slot in pool
                for pool in input_batch._free_mamba_slots_per_rank))

    def test_update_states_releases_mamba_slot_for_preempted_request(self):
        req = _create_cached_request("req-0")
        requests = {req.req_id: req}
        input_batch = InputBatch(
            max_num_reqs=4,
            max_model_len=16,
            max_num_batched_tokens=16,
            pin_memory=False,
            vocab_size=128,
            block_sizes=[16],
        )
        input_batch.has_mamba_layers = True
        input_batch.add_request(req)
        req.mamba_read_offset = 2
        slot = int(input_batch.mamba_state_indices_cpu[0])

        manager = PersistentBatchManager(requests,
                                         input_batch,
                                         encoder_cache={},
                                         uses_mrope=False,
                                         model_config=MagicMock(),
                                         is_last_rank=True)

        manager.update_states(
            _make_scheduler_output(preempted_req_ids={req.req_id}), None)

        self.assertIsNone(req.mamba_state_slot)
        self.assertEqual(req.mamba_read_offset,
                         MAMBA_READ_OFFSET_FROM_BLOCK_TABLE)
        self.assertTrue(
            any(slot in pool
                for pool in input_batch._free_mamba_slots_per_rank))
        # The worker state of a preempted request is dropped.
        self.assertNotIn(req.req_id, requests)
        self.assertEqual(input_batch.num_reqs, 0)

    def test_update_states_releases_preserved_mamba_slot_when_preempted(self):
        req = _create_cached_request("req-0")
        requests = {req.req_id: req}
        input_batch = InputBatch(
            max_num_reqs=4,
            max_model_len=16,
            max_num_batched_tokens=16,
            pin_memory=False,
            vocab_size=128,
            block_sizes=[16],
        )
        input_batch.has_mamba_layers = True
        input_batch.add_request(req)
        req.mamba_read_offset = 2
        slot = int(input_batch.mamba_state_indices_cpu[0])

        manager = PersistentBatchManager(requests,
                                         input_batch,
                                         encoder_cache={},
                                         uses_mrope=False,
                                         model_config=MagicMock(),
                                         is_last_rank=True)

        manager.update_states(_make_scheduler_output(), None)
        self.assertEqual(req.mamba_state_slot, slot)
        self.assertEqual(input_batch.num_reqs, 0)
        self.assertFalse(
            any(slot in pool
                for pool in input_batch._free_mamba_slots_per_rank))

        manager.update_states(
            _make_scheduler_output(preempted_req_ids={req.req_id}), None)

        self.assertIsNone(req.mamba_state_slot)
        self.assertEqual(req.mamba_read_offset,
                         MAMBA_READ_OFFSET_FROM_BLOCK_TABLE)
        self.assertTrue(
            any(slot in pool
                for pool in input_batch._free_mamba_slots_per_rank))

    def test_update_states_resets_preserved_mamba_slot_when_resumed(self):
        req = _create_cached_request("req-0")
        requests = {req.req_id: req}
        input_batch = InputBatch(
            max_num_reqs=4,
            max_model_len=16,
            max_num_batched_tokens=16,
            pin_memory=False,
            vocab_size=128,
            block_sizes=[16],
        )
        input_batch.has_mamba_layers = True
        input_batch.add_request(req)
        req.mamba_read_offset = 2
        slot = int(input_batch.mamba_state_indices_cpu[0])

        manager = PersistentBatchManager(requests,
                                         input_batch,
                                         encoder_cache={},
                                         uses_mrope=False,
                                         model_config=MagicMock(),
                                         is_last_rank=True)

        manager.update_states(_make_scheduler_output(), None)
        self.assertEqual(req.mamba_state_slot, slot)

        # A resumed request is re-sent as a new request (vllm#63373).
        with patch.object(input_batch,
                          "release_mamba_slot",
                          wraps=input_batch.release_mamba_slot) as release:
            manager.update_states(
                _make_scheduler_output(new_reqs=[
                    _make_new_request_data(req.req_id, [1, 2, 3], [[2]])
                ]), None)

        release.assert_called_with(slot)
        self.assertEqual(input_batch.num_reqs, 1)
        resumed = requests[req.req_id]
        self.assertIsNot(resumed, req)
        self.assertEqual(resumed.block_ids, [[2]])
        self.assertEqual(resumed.mamba_read_offset,
                         MAMBA_READ_OFFSET_FROM_BLOCK_TABLE)
        self.assertEqual(resumed.mamba_state_slot,
                         int(input_batch.mamba_state_indices_cpu[0]))

    def test_update_states_resumed_request_restores_output_tokens(self):
        """A request preempted after generating tokens is re-sent with
        prefill_token_ids = prompt + generated tokens; those must come back as
        output_token_ids so sampling (penalties, stop checks) sees them."""
        req = _create_cached_request("req-0")
        req.output_token_ids.extend([7, 8])
        requests = {req.req_id: req}
        input_batch = InputBatch(
            max_num_reqs=4,
            max_model_len=16,
            max_num_batched_tokens=16,
            pin_memory=False,
            vocab_size=128,
            block_sizes=[16],
        )
        input_batch.add_request(req)
        manager = PersistentBatchManager(requests,
                                         input_batch,
                                         encoder_cache={},
                                         uses_mrope=False,
                                         model_config=MagicMock(),
                                         is_last_rank=True)

        manager.update_states(
            _make_scheduler_output(preempted_req_ids={req.req_id}), None)
        self.assertNotIn(req.req_id, requests)
        self.assertEqual(input_batch.num_reqs, 0)

        manager.update_states(
            _make_scheduler_output(new_reqs=[
                _make_new_request_data(req.req_id, [1, 2, 3, 7, 8], [[3]])
            ]), None)

        resumed = requests[req.req_id]
        self.assertEqual(resumed.prompt_token_ids, [1, 2, 3])
        self.assertEqual(resumed.output_token_ids, [7, 8])
        self.assertEqual(resumed.num_tokens, 5)
        index = input_batch.req_id_to_index[req.req_id]
        self.assertEqual(input_batch.token_ids_cpu[index, :5].tolist(),
                         [1, 2, 3, 7, 8])
        self.assertEqual(int(input_batch.num_tokens[index]), 5)

    def test_update_states_pp_non_last_rank(self):
        """
        the current rank is not the last rank.

        This test verifies that when new tokens are received from the scheduler,
        the internal state of the PersistentBatchManager (including request
        states and the input batch) is correctly updated.
        """

        req_id = 101
        initial_output_tokens = [10, 20]

        req_state = MagicMock()
        req_state.num_tokens = 2
        req_state.output_token_ids = list(initial_output_tokens)

        requests = {req_id: req_state}

        input_batch = MagicMock()
        input_batch.max_decode_tokens = 1
        input_batch.req_id_to_index = {req_id: 0}
        input_batch.num_prompt_tokens = np.array([2], dtype=np.int32)
        input_batch.token_ids_cpu = np.zeros((1, 10), dtype=np.int32)
        input_batch.num_tokens = np.array([2], dtype=np.int32)
        input_batch.num_tokens_no_spec = np.array([2], dtype=np.int32)
        input_batch.num_reqs = 1
        input_batch.req_ids = [req_id]
        input_batch.request_distribution = [0, 0, 0]

        encoder_cache = MagicMock()
        model_config = MagicMock()

        manager = PersistentBatchManager(requests,
                                         input_batch,
                                         encoder_cache,
                                         False,
                                         model_config,
                                         is_last_rank=False)

        scheduler_output = MagicMock()
        req_data = MagicMock()
        req_data.req_ids = [req_id]
        req_data.num_computed_tokens = [2]
        new_token_id = [30]
        req_data.new_token_ids = [new_token_id]
        req_data.new_block_ids = [None]
        req_data.num_output_tokens = [len(initial_output_tokens) + 1]
        scheduler_output.scheduled_cached_reqs = req_data
        scheduler_output.scheduled_spec_decode_tokens = {}
        scheduler_output.num_scheduled_tokens = {req_id: 1}
        scheduler_output.total_num_scheduled_tokens = 1

        manager.update_states(scheduler_output, None)

        expected_output_token_ids = initial_output_tokens + new_token_id
        self.assertEqual(req_state.output_token_ids, expected_output_token_ids)

        np.testing.assert_array_equal(
            manager.input_batch.token_ids_cpu[0, 2:3],
            np.array(new_token_id, dtype=np.int32))

        self.assertEqual(manager.input_batch.num_tokens[0], 3)
        self.assertEqual(manager.input_batch.num_tokens_no_spec[0], 3)

    def test_update_states_non_last_rank_empty_new_token_ids(self):
        req_id = "req_pp_empty"
        initial_prompt_tokens = [1, 2, 3]
        initial_output_tokens = []
        req_state = _create_cached_request(req_id)
        req_state.prompt_token_ids = initial_prompt_tokens
        req_state.output_token_ids = list(initial_output_tokens)
        requests = {req_id: req_state}

        input_batch = InputBatch(
            max_num_reqs=4,
            max_model_len=16,
            max_num_batched_tokens=16,
            pin_memory=False,
            vocab_size=128,
            block_sizes=[16],
        )
        input_batch.add_request(req_state)

        manager = PersistentBatchManager(requests,
                                         input_batch,
                                         encoder_cache={},
                                         uses_mrope=False,
                                         model_config=MagicMock(),
                                         is_last_rank=False)

        scheduler_output = MagicMock()
        req_data = MagicMock()
        req_data.req_ids = [req_id]
        req_data.num_computed_tokens = [3]
        req_data.new_token_ids = [[]]
        req_data.new_block_ids = [None]
        req_data.num_output_tokens = [0]
        scheduler_output.scheduled_cached_reqs = req_data
        scheduler_output.scheduled_spec_decode_tokens = {}
        scheduler_output.num_scheduled_tokens = {req_id: 1}
        scheduler_output.total_num_scheduled_tokens = 1

        manager.update_states(scheduler_output, None)

        # Output tokens should remain empty and not fail on slice assignment
        self.assertEqual(req_state.output_token_ids, [])

        # Verify AssertionError when new_token_ids is None on non-last PP ranks
        req_data.new_token_ids = None
        with self.assertRaises(AssertionError):
            manager.update_states(scheduler_output, None)

        req_data.new_token_ids = [None]
        with self.assertRaises(AssertionError):
            manager.update_states(scheduler_output, None)

    def test_assert_mamba_state_invariants_conditional_execution(self):
        req = _create_cached_request("req-0")
        requests = {req.req_id: req}
        input_batch = InputBatch(
            max_num_reqs=4,
            max_model_len=16,
            max_num_batched_tokens=16,
            pin_memory=False,
            vocab_size=128,
            block_sizes=[16],
        )
        input_batch.add_request(req)

        manager = PersistentBatchManager(requests,
                                         input_batch,
                                         encoder_cache={},
                                         uses_mrope=False,
                                         model_config=MagicMock(),
                                         is_last_rank=True)

        with patch.object(input_batch,
                          "assert_mamba_state_invariants") as mock_assert:
            # Case 1: has_mamba_layers is False
            input_batch.has_mamba_layers = False
            manager.update_states(
                _make_scheduler_output(scheduled_req_ids=[req.req_id]), None)
            mock_assert.assert_not_called()

            # Case 2: has_mamba_layers is True, but batch did not change (batch_changed=False, swap_cnt=0)
            input_batch.has_mamba_layers = True
            scheduler_output = _make_scheduler_output(
                scheduled_req_ids=[req.req_id], )
            manager.update_states(scheduler_output, None)
            mock_assert.assert_not_called()

            # Case 3: has_mamba_layers is True, and batch changed (batch_changed=True)
            scheduler_output_changed = _make_scheduler_output(
                scheduled_req_ids=["new-req"], )
            # Create request state for "new-req"
            manager.requests["new-req"] = _create_cached_request("new-req")

            manager.update_states(scheduler_output_changed, None)
            mock_assert.assert_called_once()

    def test_update_states_restores_spec_decode_tokens_for_readded_request(
            self):
        req = _create_cached_request("req-0")
        req.output_token_ids = [10]
        req.num_computed_tokens = 3
        requests = {req.req_id: req}
        input_batch = InputBatch(
            max_num_reqs=4,
            max_model_len=16,
            max_num_batched_tokens=16,
            pin_memory=False,
            vocab_size=128,
            block_sizes=[16],
            is_spec_decode=True,
            num_speculative_tokens=3,
        )
        input_batch.add_request(req)

        manager = PersistentBatchManager(requests,
                                         input_batch,
                                         encoder_cache={},
                                         uses_mrope=False,
                                         model_config=MagicMock(),
                                         is_last_rank=True)

        # Unschedule req-0 on step t
        manager.update_states(_make_scheduler_output(), None)
        self.assertEqual(input_batch.num_reqs, 0)

        # Re-schedule req-0 on step t+1 with 3 draft tokens
        sched_out = _make_scheduler_output(scheduled_req_ids=[req.req_id])
        sched_out.scheduled_cached_reqs.num_computed_tokens = [3]
        sched_out.scheduled_cached_reqs.num_output_tokens = [1]
        sched_out.scheduled_spec_decode_tokens = {req.req_id: [20, 21, 22]}
        sched_out.num_scheduled_tokens = {req.req_id: 4}
        sched_out.total_num_scheduled_tokens = 4

        manager.update_states(sched_out, None)

        self.assertEqual(input_batch.num_reqs, 1)
        self.assertEqual(input_batch.num_tokens_no_spec[0], 4)
        self.assertEqual(input_batch.num_tokens[0], 7)
        np.testing.assert_array_equal(
            input_batch.token_ids_cpu[0, :7],
            np.array([1, 2, 3, 10, 20, 21, 22], dtype=np.int32),
        )
