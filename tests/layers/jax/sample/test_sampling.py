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

import dataclasses
from dataclasses import replace
from unittest import mock

# /home/pooyam/tpu_inference/tests/models/jax/layers/test_sampling.py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import mesh_utils
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from vllm.v1.outputs import LogprobsTensors

from tpu_inference import envs
from tpu_inference.layers.common.binary_search import topk_mask, topp_mask
from tpu_inference.layers.common.sharding import (MESH_AXIS_NAMES,
                                                  ShardingAxisName,
                                                  ShardingAxisNameBase)
from tpu_inference.layers.jax.sample import sampling
from tpu_inference.layers.jax.sample.sampling import (
    PromptLogprobsAsyncData, PromptLogprobsReqSnap, _apply_sampling_transforms,
    _apply_sampling_transforms_microbatched, _can_sample_distributed,
    _distributed_sampling_fits, _distributed_topk_sample,
    _merge_topk_candidates, _prefiltered_top_k, _shard_topk_candidates,
    _topk_prefilter_chunk, _topp_mask_sorted, compute_logprobs,
    compute_prompt_logprobs, distributed_sampling_allowed, gather_logprobs,
    sample, with_distributed_sampling_support)
from tpu_inference.layers.jax.sample.sampling_metadata import \
    TPUSupportedSamplingMetadata


class TestSampling:

    @staticmethod
    def test_distributed_sampling_allowed():
        assert distributed_sampling_allowed(False, "processed_logprobs")
        assert distributed_sampling_allowed(True, "raw_logprobs")
        assert distributed_sampling_allowed(True, "raw_logits")
        assert not distributed_sampling_allowed(True, "processed_logprobs")
        assert not distributed_sampling_allowed(True, "processed_logits")

    def test_distributed_sampling_requires_positive_top_p(self):
        metadata = TPUSupportedSamplingMetadata(
            temperature=jnp.array([0.7, 0.7], dtype=jnp.float32),
            top_k=jnp.array([20, 20], dtype=jnp.int32),
            top_p=jnp.array([0.9, 0.0], dtype=jnp.float32),
            do_sampling=True,
            logprobs=False,
        )
        assert not bool(_can_sample_distributed(metadata))

        greedy_metadata = TPUSupportedSamplingMetadata(
            temperature=jnp.array([0.7, 0.0], dtype=jnp.float32),
            top_k=metadata.top_k,
            top_p=metadata.top_p,
            do_sampling=True,
            logprobs=False,
        )
        assert bool(_can_sample_distributed(greedy_metadata))

    def test_precomputed_distributed_support(self):
        metadata = TPUSupportedSamplingMetadata(
            temperature=jnp.array([0.7, 0.7], dtype=jnp.float32),
            top_k=jnp.array([20, 20], dtype=jnp.int32),
            top_p=jnp.array([0.9, 0.0], dtype=jnp.float32),
            do_sampling=True,
            logprobs=False,
        )
        precomputed = with_distributed_sampling_support(metadata)
        assert not bool(precomputed.distributed_sampling_supported)
        assert not bool(_can_sample_distributed(precomputed))
        # A precomputed value is used as is.
        forced = replace(metadata,
                         distributed_sampling_supported=jnp.array(True))
        assert bool(_can_sample_distributed(forced))
        # Greedy-only batches have nothing to precompute.
        greedy = TPUSupportedSamplingMetadata(do_sampling=False)
        assert with_distributed_sampling_support(greedy) is greedy

    @pytest.mark.parametrize("topk_prefilter", [False, True])
    def test_distributed_candidates_match_full_vocab_filters(
            self, topk_prefilter):
        batch_size = 2
        num_shards = 8
        shard_vocab_size = 256
        vocab_size = num_shards * shard_vocab_size
        logits = jax.random.normal(jax.random.key(7), (batch_size, vocab_size),
                                   dtype=jnp.float32)
        temperature = jnp.array([1.0, 0.7], dtype=jnp.float32)
        top_p = jnp.array([0.95, 0.8], dtype=jnp.float32)
        metadata = TPUSupportedSamplingMetadata(
            temperature=temperature,
            top_k=jnp.array([20, 64], dtype=jnp.int32),
            top_p=top_p,
            do_sampling=True,
            logprobs=False,
        )
        expected = _apply_sampling_transforms(logits, metadata)

        scaled = logits / temperature[:, None]
        sharded = scaled.reshape(batch_size, num_shards, shard_vocab_size)
        local_values, local_ids = jax.lax.top_k(sharded, 128)
        shard_offsets = (jnp.arange(num_shards, dtype=jnp.int32) *
                         shard_vocab_size)
        local_ids += shard_offsets[None, :, None]
        candidate_values = local_values.reshape(batch_size, -1)
        candidate_ids = local_ids.reshape(batch_size, -1)
        with mock.patch.object(envs, "ENABLE_TOPK_PREFILTER", topk_prefilter):
            filtered_values, filtered_ids, incomplete = (
                _merge_topk_candidates(candidate_values, candidate_ids,
                                       metadata.top_k, top_p))

        actual = jnp.full_like(expected, -1e12)
        actual = actual.at[jnp.arange(batch_size)[:, None],
                           filtered_ids].set(filtered_values)
        assert not np.asarray(incomplete).any()
        np.testing.assert_array_equal(actual, expected)

    def test_distributed_candidates_preserve_topk_boundary_tie(self):
        candidate_values = jnp.linspace(1.0, 0.0, 256,
                                        dtype=jnp.float32)[None, :]
        candidate_values = candidate_values.at[0, 64].set(candidate_values[0,
                                                                           63])
        candidate_ids = jnp.arange(256, dtype=jnp.int32)[None, :]
        filtered, _, incomplete = _merge_topk_candidates(
            candidate_values,
            candidate_ids,
            jnp.array([64], dtype=jnp.int32),
            jnp.array([1.0], dtype=jnp.float32),
        )
        assert not bool(incomplete[0])
        assert int(jnp.sum(filtered[0] > -1e11)) >= 65

    def test_distributed_candidates_detect_truncated_tie_group(self):
        candidate_values = jnp.concatenate((jnp.full(
            (128, ),
            10.0, dtype=jnp.float32), jnp.arange(0,
                                                 -128,
                                                 -1,
                                                 dtype=jnp.float32)))[None, :]
        candidate_ids = jnp.arange(256, dtype=jnp.int32)[None, :]
        _, _, incomplete = _merge_topk_candidates(
            candidate_values,
            candidate_ids,
            jnp.array([64], dtype=jnp.int32),
            jnp.array([0.95], dtype=jnp.float32),
        )
        assert bool(incomplete[0])

    def test_distributed_sampling_fits(self):
        devices = np.array(jax.devices())
        num_devices = len(devices)
        assert not _distributed_sampling_fits(Mesh(devices, ("data", )), 4096)
        assert _distributed_sampling_fits(
            Mesh(devices.reshape(num_devices, 1), ("data", "model")), 256)
        assert not _distributed_sampling_fits(
            Mesh(devices.reshape(num_devices, 1), ("data", "model")), 64)
        if num_devices >= 2 and num_devices % 2 == 0:
            mesh_tp2 = Mesh(devices.reshape(num_devices // 2, 2),
                            ("data", "model"))
            assert _distributed_sampling_fits(mesh_tp2, 512)
            assert not _distributed_sampling_fits(mesh_tp2, 513)

    def test_distributed_sample_across_dp_tp_and_overlapping_base_meshes(self):
        devices = np.array(jax.devices())
        num_devices = len(devices)
        if num_devices < 8 or num_devices % 8 != 0:
            pytest.skip("Requires at least 8 devices")

        batch_size = 16
        vocab_size = 4096
        raw_logits = jax.random.normal(jax.random.key(19),
                                       (batch_size, vocab_size),
                                       dtype=jnp.float32)
        temperature = jnp.linspace(0.5, 1.5, batch_size, dtype=jnp.float32)
        temperature = temperature.at[0].set(0.0)
        top_k = (jnp.arange(batch_size, dtype=jnp.int32) % 64) + 1
        top_k = top_k.at[1].set(1)
        top_p = jnp.linspace(0.75, 1.0, batch_size, dtype=jnp.float32)
        ref_meta = TPUSupportedSamplingMetadata(
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            do_sampling=True,
            logprobs=False,
        )
        ref_filtered = np.asarray(
            _apply_sampling_transforms(raw_logits, ref_meta))
        greedy_argmax = int(np.argmax(np.asarray(raw_logits[0])))
        top1_argmax = int(np.argmax(np.asarray(raw_logits[1])))

        def _check_mesh(mesh, logits_spec, param_spec):
            sharded_logits = jax.device_put(raw_logits,
                                            NamedSharding(mesh, logits_spec))
            sharded_meta = TPUSupportedSamplingMetadata(
                temperature=jax.device_put(temperature,
                                           NamedSharding(mesh, param_spec)),
                top_k=jax.device_put(top_k, NamedSharding(mesh, param_spec)),
                top_p=jax.device_put(top_p, NamedSharding(mesh, param_spec)),
                do_sampling=True,
                logprobs=False,
            )
            tokens = np.asarray(
                sample(
                    jax.random.PRNGKey(42),
                    mesh,
                    sharded_logits,
                    sharded_meta,
                    allow_distributed_sampling=True,
                )[0])
            assert int(tokens[0]) == greedy_argmax
            assert int(tokens[1]) == top1_argmax
            chosen = ref_filtered[np.arange(1, batch_size), tokens[1:]]
            assert np.all(chosen > -1e11)
            return tokens

        # 1. Bit-exact DP invariance at fixed TP=2: (4, 2) vs (1, 2).
        mesh_dp4_tp2 = Mesh(devices[:8].reshape(4, 2), ("data", "model"))
        mesh_dp1_tp2 = Mesh(devices[:2].reshape(1, 2), ("data", "model"))
        tokens_dp4_tp2 = _check_mesh(mesh_dp4_tp2, P("data", "model"),
                                     P("data"))
        tokens_dp1_tp2 = _check_mesh(mesh_dp1_tp2, P("data", "model"),
                                     P("data"))
        np.testing.assert_array_equal(tokens_dp4_tp2, tokens_dp1_tp2)

        # 2. Pure DP with single vocab shard: (8, 1) skips vocab all_gather.
        mesh_dp8_tp1 = Mesh(devices[:8].reshape(8, 1), ("data", "model"))
        _check_mesh(mesh_dp8_tp1, P("data", "model"), P("data"))

        # 3. Unaligned batch size (B=1 % DP=4 != 0) falls back cleanly.
        single_meta = TPUSupportedSamplingMetadata(
            temperature=temperature[1:2],
            top_k=top_k[1:2],
            top_p=top_p[1:2],
            do_sampling=True,
            logprobs=False,
        )
        unaligned_tokens, _ = sample(
            jax.random.PRNGKey(7),
            mesh_dp4_tp2,
            raw_logits[1:2],
            single_meta,
            allow_distributed_sampling=True,
        )
        assert int(np.asarray(unaligned_tokens)[0]) == top1_argmax

        # 4. 7D ShardingAxisNameBase mesh with overlapping `attn_dp` active in
        # both ATTN_DATA and MLP_TENSOR: vocab shards across (attn_dp, model)
        # while batch shards across (data,).
        mesh_7d = Mesh(devices[:8].reshape(2, 2, 1, 1, 2, 1, 1),
                       MESH_AXIS_NAMES)
        with mock.patch.object(ShardingAxisName, "_cls", ShardingAxisNameBase):
            _check_mesh(mesh_7d, P("data", ("attn_dp", "model")), P("data"))

    def test_distributed_topk_sample_keeps_batch_sharded_across_dp(self):
        devices = jax.devices()
        num_devices = len(devices)
        if num_devices < 4 or num_devices % 2 != 0:
            pytest.skip("Requires >= 4 devices (even) for DP > 1 with TP = 2")

        dp_size = num_devices // 2
        tp_size = 2
        mesh = Mesh(
            np.array(devices).reshape(dp_size, tp_size), ("data", "model"))
        batch_size = dp_size * 4
        vocab_size = 4096
        logits = jax.device_put(
            jnp.zeros((batch_size, vocab_size), dtype=jnp.float32),
            NamedSharding(mesh, P("data", "model")),
        )
        temperature = jax.device_put(
            jnp.ones((batch_size, ), dtype=jnp.float32),
            NamedSharding(mesh, P("data")),
        )
        top_k = jax.device_put(
            jnp.full((batch_size, ), 32, dtype=jnp.int32),
            NamedSharding(mesh, P("data")),
        )
        top_p = jax.device_put(
            jnp.full((batch_size, ), 0.95, dtype=jnp.float32),
            NamedSharding(mesh, P("data")),
        )

        @jax.jit
        def run_fn(logits_in, temp_in, top_k_in, top_p_in):
            return _distributed_topk_sample(jax.random.key(0), mesh, logits_in,
                                            temp_in, top_k_in, top_p_in)

        hlo = run_fn.lower(logits, temperature, top_k,
                           top_p).compile().as_text()
        local_vocab_size = vocab_size // tp_size
        all_gather_lines = [
            line for line in hlo.splitlines() if "all-gather(" in line
        ]
        assert len(all_gather_lines) >= 1
        for line in all_gather_lines:
            # Only gathered per-shard candidates (`2 * max_top_k` per TP shard)
            # may be all-gathered, never the `[batch_size, local_vocab_size]`
            # logits shard.
            assert f",{local_vocab_size}]" not in line, line

    @staticmethod
    def _check_prefiltered_top_k(values):
        """Tied values may pick other ids, but each id points at its value."""
        expected, _ = jax.lax.top_k(values, 128)
        top_values, top_ids = _prefiltered_top_k(values, 128)
        np.testing.assert_array_equal(top_values, expected)
        # Sorted like lax.top_k: _merge_topk_candidates reads the last value
        # as each shard's smallest candidate.
        assert np.all(top_values[:, 1:] <= top_values[:, :-1])
        top_ids = np.asarray(top_ids)
        assert np.all((top_ids >= 0) & (top_ids < values.shape[1]))
        np.testing.assert_array_equal(
            np.take_along_axis(np.asarray(values), top_ids, axis=1),
            top_values)
        for row in top_ids:
            assert len(set(row.tolist())) == row.size

    # Per-shard vocab sizes of Qwen3 (151936) with 1, 2 and 8 vocab shards,
    # Qwen2.5 (152064) and Llama 4 with 16 vocab shards (12628: no multiple
    # of 8 divides it, so it uses chunk 11).
    @pytest.mark.parametrize("num_values,chunk", [(151936, None), (151936, 16),
                                                  (75968, None), (18992, None),
                                                  (152064, None),
                                                  (12628, None)])
    def test_prefiltered_top_k_matches_lax_top_k(self, num_values, chunk):
        # Rows of distinct values, so the ids must match lax.top_k too.
        keys = jax.random.split(jax.random.key(3), 4)
        values = jax.vmap(lambda key: jax.random.permutation(key, num_values))(
            keys).astype(jnp.float32)
        expected_values, expected_ids = jax.lax.top_k(values, 128)
        top_values, top_ids = _prefiltered_top_k(values, 128, chunk=chunk)
        np.testing.assert_array_equal(top_values, expected_values)
        np.testing.assert_array_equal(top_ids, expected_ids)

    @pytest.mark.parametrize("num_values", [151936, 18992])
    def test_prefiltered_top_k_with_ties(self, num_values):
        values = jax.random.randint(jax.random.key(5), (4, num_values), 0,
                                    8).astype(jnp.float32)
        self._check_prefiltered_top_k(values)

    @pytest.mark.parametrize("num_allowed", [5, 300])
    def test_prefiltered_top_k_with_masked_logits(self, num_allowed):
        # Structured output sets the logits of disallowed tokens to -inf.
        rng = np.random.default_rng(num_allowed)
        allowed = np.zeros((4, 151936), dtype=bool)
        for row in allowed:
            row[rng.choice(row.size, num_allowed, replace=False)] = True
        logits = jax.random.normal(jax.random.key(7),
                                   allowed.shape,
                                   dtype=jnp.float32)
        self._check_prefiltered_top_k(jnp.where(allowed, logits, -jnp.inf))

    def test_prefiltered_top_k_falls_back_to_lax_top_k(self):
        # 4099 is prime, so no chunk size divides it.
        values = jax.random.normal(jax.random.key(9), (2, 4099),
                                   dtype=jnp.float32)
        for actual, expected in zip(_prefiltered_top_k(values, 128),
                                    jax.lax.top_k(values, 128)):
            np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parametrize(
        "num_values,expected",
        [
            # 151936 = 128 * 1187: chunk 32 sorts 4748 maxima + 4096
            # candidates.
            pytest.param(151936, 32, id="qwen3_tp1"),
            pytest.param(75968, 32, id="qwen3_tp2"),
            pytest.param(18992, 16, id="qwen3_tp8"),
            # Multiples of 8 come first: chunk 33 would sort slightly fewer
            # values for 152064, but 32 fills whole TPU tiles.
            pytest.param(152064, 32, id="qwen2_5_tp1_multiple_of_8_first"),
            # 12628 = 4 * 7 * 11 * 41: no multiple of 8 divides it.
            pytest.param(12628, 11, id="llama4_tp16_any_divisor"),
            # No divisor up to 256 leaves enough chunks: plain top-k.
            pytest.param(4099, 0, id="no_divisor"),
            # Too few values for the prefilter to help.
            pytest.param(256, 0, id="too_few_values"),
        ])
    def test_topk_prefilter_chunk(self, num_values, expected):
        assert _topk_prefilter_chunk(num_values, 128) == expected

    @pytest.mark.parametrize("topk_prefilter", [False, True])
    def test_shard_topk_candidates_uses_prefilter_only_when_enabled(
            self, topk_prefilter):
        values = jax.random.normal(jax.random.key(13), (4, 151936),
                                   dtype=jnp.float32)
        with mock.patch.object(envs, "ENABLE_TOPK_PREFILTER",
                               topk_prefilter), mock.patch.object(
                                   sampling,
                                   "_prefiltered_top_k",
                                   wraps=_prefiltered_top_k) as prefilter:
            top_values, top_ids = _shard_topk_candidates(values, 128)
        assert prefilter.called == topk_prefilter
        expected_values, expected_ids = jax.lax.top_k(values, 128)
        np.testing.assert_array_equal(top_values, expected_values)
        np.testing.assert_array_equal(top_ids, expected_ids)

    @pytest.mark.parametrize("num_values,expected_prefilter", [
        (8192, False),
        (16384, True),
    ])
    def test_shard_topk_candidates_auto_threshold(self, num_values,
                                                  expected_prefilter):
        values = jax.random.normal(jax.random.key(15), (4, num_values),
                                   dtype=jnp.float32)
        with mock.patch.object(envs, "ENABLE_TOPK_PREFILTER",
                               None), mock.patch.object(
                                   sampling,
                                   "_prefiltered_top_k",
                                   wraps=_prefiltered_top_k) as prefilter:
            top_values, _ = _shard_topk_candidates(values, 65)
        assert prefilter.called == expected_prefilter
        expected_values, _ = jax.lax.top_k(values, 65)
        np.testing.assert_array_equal(top_values, expected_values)

    def test_single_shard_distributed_topk_and_topp_only(self):
        device = jax.devices()[0]
        mesh = Mesh(np.array([[device]]), ("data", "model"))
        vocab_size = 16384
        batch_size = 4

        peaked_logits = jax.random.normal(jax.random.key(29),
                                          (batch_size, vocab_size),
                                          dtype=jnp.float32) * 0.5
        # Give each row 6 dominant tokens (~98% mass) so top-p <= 0.95 stays
        # inside the candidate set while top_k=0 rows still test full-vocab
        # normalization.
        peaked_logits = peaked_logits.at[:, :6].add(14.0)

        cases = [
            # Standard top-k + top-p
            ([20, 32, 64, 1], [0.95, 0.9, 1.0, 0.8], True, True),
            # Top-k only (skips top-p mask)
            ([10, 20, 50, 64], [1.0, 1.0, 1.0, 1.0], True, False),
            # Pure top-p only (top_k <= 0, top_p < 1.0)
            ([0, -1, 0, -1], [0.9, 0.95, 0.8, 0.5], False, True),
            # Mixed top-k and top-p-only rows
            ([20, 0, 10, -1], [0.95, 0.9, 1.0, 0.85], True, True),
        ]
        temp = jnp.array([0.8, 1.0, 0.7, 1.2], dtype=jnp.float32)

        for top_k_vals, top_p_vals, needs_top_k, needs_top_p in cases:
            top_k = jnp.array(top_k_vals, dtype=jnp.int32)
            top_p = jnp.array(top_p_vals, dtype=jnp.float32)
            meta = TPUSupportedSamplingMetadata(
                temperature=temp,
                top_k=top_k,
                top_p=top_p,
                do_sampling=True,
                logprobs=False,
                needs_top_k=needs_top_k,
                needs_top_p=needs_top_p,
            )
            assert bool(_can_sample_distributed(meta))
            sampled_ids, incomplete = _distributed_topk_sample(
                jax.random.key(3),
                mesh,
                peaked_logits,
                temp,
                top_k,
                top_p,
                needs_top_k=needs_top_k,
                needs_top_p=needs_top_p,
            )
            assert not bool(incomplete)
            ref = np.asarray(_apply_sampling_transforms(peaked_logits, meta))
            chosen = ref[np.arange(batch_size), np.asarray(sampled_ids)]
            assert np.all(chosen > -1e11)

        # Single-shard top-k boundary tie across position 64 triggers fallback.
        tied_logits = peaked_logits.at[0, :65].set(50.0)
        _, incomplete_tie = _distributed_topk_sample(
            jax.random.key(5),
            mesh,
            tied_logits,
            temp,
            jnp.full((batch_size, ), 64, dtype=jnp.int32),
            jnp.ones((batch_size, ), dtype=jnp.float32),
            needs_top_k=True,
            needs_top_p=False,
        )
        assert bool(incomplete_tie)

        # Structured-output -inf masked tail on top_p-only must NOT spuriously
        # mark incomplete when allowed tokens sum to >= top_p.
        masked_logits = jnp.full((batch_size, vocab_size),
                                 -jnp.inf,
                                 dtype=jnp.float32)
        masked_logits = masked_logits.at[:, :4].set(2.0)
        masked_ids, incomplete_masked = _distributed_topk_sample(
            jax.random.key(7),
            mesh,
            masked_logits,
            temp,
            jnp.zeros((batch_size, ), dtype=jnp.int32),
            jnp.full((batch_size, ), 0.9, dtype=jnp.float32),
            needs_top_k=False,
            needs_top_p=True,
        )
        assert not bool(incomplete_masked)
        assert np.all(np.asarray(masked_ids) < 4)

        # Flat high-entropy logits where top-p needs > 65 tokens triggers
        # incomplete=True, and sample() falls back to full-vocab sampling.
        flat_logits = jnp.zeros((batch_size, vocab_size), dtype=jnp.float32)
        top_p_flat = jnp.full((batch_size, ), 0.95, dtype=jnp.float32)
        _, incomplete_flat = _distributed_topk_sample(
            jax.random.key(9),
            mesh,
            flat_logits,
            temp,
            jnp.zeros((batch_size, ), dtype=jnp.int32),
            top_p_flat,
            needs_top_k=False,
            needs_top_p=True,
        )
        assert bool(incomplete_flat)
        fallback_meta = TPUSupportedSamplingMetadata(
            temperature=temp,
            top_k=jnp.zeros((batch_size, ), dtype=jnp.int32),
            top_p=top_p_flat,
            do_sampling=True,
            logprobs=False,
            needs_top_k=False,
            needs_top_p=True,
        )
        tokens_flat, _ = sample(
            jax.random.key(9),
            mesh,
            flat_logits,
            fallback_meta,
            allow_distributed_sampling=True,
        )
        assert tokens_flat.shape == (batch_size, )

    def test_topk_and_topp_mask_2bit_parity(self):
        from tpu_inference.layers.common.binary_search import float32_bsearch

        rng = jax.random.key(31)
        logits = jax.random.normal(rng, (6, 256), dtype=jnp.float32) * 5.0
        # Include ties, negative infinities (structured output), and 1D input.
        logits = logits.at[0, :10].set(3.25)
        logits = logits.at[1, 16:].set(-jnp.inf)
        top_k = jnp.array([1, 5, 20, 64, 128, 256], dtype=jnp.int32)
        top_p = jnp.array([0.2, 0.5, 0.8, 0.95, 0.99, 0.999],
                          dtype=jnp.float32)

        def ref_topk_mask(x, k):
            cutoff = -float32_bsearch(
                x.shape[:-1],
                lambda t: jnp.sum(x > -t[..., None], axis=-1) >= k)
            return jnp.where(x >= cutoff[..., None], x, -1e12)

        def ref_topp_mask(x, p):
            probs = jax.nn.softmax(x, axis=-1)
            thresh = float32_bsearch(
                x.shape[:-1],
                lambda t: jnp.sum(jnp.where(probs >= t[..., None], probs, 0.0),
                                  axis=-1) < p)
            return jnp.where(probs >= thresh[..., None], x, -1e12)

        np.testing.assert_array_equal(
            np.asarray(topk_mask(logits, top_k, replace_val=-1e12)),
            np.asarray(ref_topk_mask(logits, top_k)))
        np.testing.assert_array_equal(
            np.asarray(topp_mask(logits, top_p, replace_val=-1e12)),
            np.asarray(ref_topp_mask(logits, top_p)))
        # Scalar / 1D batch_shape=() coverage.
        np.testing.assert_array_equal(
            np.asarray(topk_mask(logits[0], top_k[2], replace_val=-1e12)),
            np.asarray(ref_topk_mask(logits[0], top_k[2])))
        np.testing.assert_array_equal(
            np.asarray(topp_mask(logits[0], top_p[3], replace_val=-1e12)),
            np.asarray(ref_topp_mask(logits[0], top_p[3])))

    def test_topp_mask_sorted_matches_topp_mask(self):
        logits = jax.random.normal(jax.random.key(11), (4, 256),
                                   dtype=jnp.float32) * 3.0
        top_p = jnp.array([0.5, 0.8, 0.9, 0.95], dtype=jnp.float32)
        expected = topp_mask(logits, top_p, replace_val=-1e12)
        actual = _topp_mask_sorted(logits, top_p, -1e12)
        np.testing.assert_array_equal(actual > -1e11, expected > -1e11)
        np.testing.assert_array_equal(
            jnp.where(actual > -1e11, actual, 0.0),
            jnp.where(expected > -1e11, expected, 0.0))

    def test_compute_logprobs(self):
        logits = jnp.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]],
                           dtype=jnp.float32)
        logprobs = compute_logprobs(logits)

        # Expected values computed with scipy.special.log_softmax
        expected_logprobs = np.array(
            [
                [-2.40760596, -1.40760596, -0.40760596],
                [-0.40760596, -1.40760596, -2.40760596],
            ],
            dtype=np.float32,
        )
        assert np.allclose(logprobs, expected_logprobs, atol=1e-6)

    def test_gather_logprobs(self):
        logprobs = jnp.array(
            [
                [-2.40760596, -1.40760596, -0.40760596, -3.40760596],
                [-0.40760596, -1.40760596, -2.40760596, -3.40760596],
            ],
            dtype=jnp.float32,
        )
        token_ids = jnp.array([2, 0], dtype=jnp.int32)
        num_logprobs = 2

        result: LogprobsTensors = gather_logprobs(logprobs, token_ids,
                                                  num_logprobs)

        # check indices
        expected_indices = np.array(
            [
                [2, 2, 1],  # token id 2, top-k are 2, 1
                [0, 0, 1],  # token id 0, top-k are 0, 1
            ],
            dtype=np.int32,
        )
        assert np.array_equal(result.logprob_token_ids, expected_indices)

        # check logprobs
        expected_logprobs_values = np.array(
            [
                [-0.40760596, -0.40760596, -1.40760596],
                [-0.40760596, -0.40760596, -1.40760596],
            ],
            dtype=np.float32,
        )
        assert np.allclose(result.logprobs,
                           expected_logprobs_values,
                           atol=1e-6)

        # check ranks
        expected_ranks = np.array([1, 1], dtype=np.int32)
        assert np.array_equal(result.selected_token_ranks, expected_ranks)

    def test_gather_logprobs_with_ties(self):
        logprobs = jnp.array(
            [
                [-1.0, -1.0, -2.0, -2.0],
            ],
            dtype=jnp.float32,
        )
        token_ids = jnp.array([1], dtype=jnp.int32)
        num_logprobs = 3

        result: LogprobsTensors = gather_logprobs(logprobs, token_ids,
                                                  num_logprobs)

        # check logprobs
        expected_logprobs_values = np.array(
            [
                [-1.0, -1.0, -1.0, -2.0],
            ],
            dtype=np.float32,
        )
        assert np.allclose(result.logprobs,
                           expected_logprobs_values,
                           atol=1e-6)

        # check ranks
        # rank of token 1 is 2 because there are 2 values >= -1.0
        expected_ranks = np.array([2], dtype=np.int32)
        assert np.array_equal(result.selected_token_ranks, expected_ranks)

        # check indices
        # The order of tied elements is not guaranteed.
        # token id is 1. top-k indices are a permutation of {0, 1, 2} or {0, 1, 3}.
        assert result.logprob_token_ids[0, 0] == 1
        top_k_indices = sorted(result.logprob_token_ids[0, 1:].tolist())
        assert top_k_indices == [0, 1, 2] or top_k_indices == [0, 1, 3]


class TestProcessedLogprobs:
    """Tests for the processed_logprobs mode (logprobs computed after
    temperature / top-k / top-p transforms)."""

    @staticmethod
    def _make_sampling_metadata(
        batch_size,
        temperature=0.7,
        top_k=0,
        top_p=1.0,
        do_sampling=True,
    ):
        """Helper to build a TPUSupportedSamplingMetadata for testing."""
        return TPUSupportedSamplingMetadata(
            temperature=jnp.full((batch_size, ),
                                 temperature,
                                 dtype=jnp.float32),
            top_k=jnp.full((batch_size, ), top_k, dtype=jnp.int32),
            top_p=jnp.full((batch_size, ), top_p, dtype=jnp.float32),
            _cache_collision_dummy=None,
            do_sampling=do_sampling,
            logprobs=True,
        )

    @staticmethod
    def _get_fake_mesh():
        """Create a fake mesh for testing purposes."""
        devices = jax.devices()
        num_devices = len(devices)
        mesh_shape = (num_devices, )
        axis_names = (ShardingAxisName.ATTN_DATA, )
        device_mesh = mesh_utils.create_device_mesh(mesh_shape, devices)
        return Mesh(device_mesh, axis_names)

    def test_processed_logprobs_with_temperature(self):
        """Temperature scaling should change the logprobs distribution."""
        logits = jnp.array([[1.0, 2.0, 3.0]], dtype=jnp.float32)

        raw_logprobs = compute_logprobs(logits)

        metadata = self._make_sampling_metadata(1, temperature=0.5)
        with mock.patch.object(envs, "SAMPLING_MICROBATCH_SIZE", 16):
            _, processed_logits = sample(jax.random.PRNGKey(0),
                                         self._get_fake_mesh(), logits,
                                         metadata)
        processed = compute_logprobs(processed_logits)

        # With temperature < 1, processed logprobs should be more peaked
        # (higher max, lower others) compared to raw logprobs.
        assert not np.allclose(raw_logprobs, processed, atol=1e-4)
        # The argmax should still be the same token.
        assert np.argmax(processed[0]) == np.argmax(raw_logprobs[0])
        # The max logprob should be closer to 0 (more confident).
        assert float(jnp.max(processed[0])) > float(jnp.max(raw_logprobs[0]))

    def test_processed_logprobs_matches_manual_temperature(self):
        """Verify processed_logprobs produces the same result as manually
        dividing by temperature then computing log_softmax."""
        logits = jnp.array([[1.0, 2.0, 3.0, 0.5]], dtype=jnp.float32)
        temperature = 0.8

        metadata = self._make_sampling_metadata(1, temperature=temperature)
        fake_mesh = self._get_fake_mesh()
        _, processed_logits = sample(jax.random.PRNGKey(0), fake_mesh, logits,
                                     metadata)
        processed = compute_logprobs(processed_logits)

        expected = jnp.log(
            jnp.exp(logits / temperature) /
            jnp.sum(jnp.exp(logits / temperature), axis=-1, keepdims=True))
        assert np.allclose(processed, expected, atol=1e-5)

    def test_processed_logprobs_with_topk(self):
        """After top-k masking, tokens outside top-k should get -inf logprobs."""
        logits = jnp.array([[1.0, 5.0, 3.0, 2.0, 4.0]], dtype=jnp.float32)

        metadata = self._make_sampling_metadata(1, temperature=1.0, top_k=2)
        with mock.patch.object(envs, "SAMPLING_MICROBATCH_SIZE", 16):
            _, processed_logits = sample(jax.random.PRNGKey(0),
                                         self._get_fake_mesh(), logits,
                                         metadata)
        processed = compute_logprobs(processed_logits)

        # Top-2 tokens are indices 1 (5.0) and 4 (4.0).
        # After masking, only those two should have non-tiny logprobs.
        processed_np = np.array(processed[0])
        top2_indices = set(np.argsort(processed_np)[-2:])
        assert top2_indices == {1, 4}
        # Masked tokens should have very negative logprobs.
        for i in range(5):
            if i not in top2_indices:
                assert processed_np[i] < -10.0

    def test_processed_logprobs_with_topp(self):
        """After top-p filtering, low-probability tokens should be masked."""
        # Make logits where one token dominates.
        logits = jnp.array([[10.0, 1.0, 0.0, -1.0]], dtype=jnp.float32)

        metadata = self._make_sampling_metadata(1, temperature=1.0, top_p=0.5)
        with mock.patch.object(envs, "SAMPLING_MICROBATCH_SIZE", 16):
            _, processed_logits = sample(jax.random.PRNGKey(0),
                                         self._get_fake_mesh(), logits,
                                         metadata)
        processed = compute_logprobs(processed_logits)

        # Token 0 has very high probability and should remain.
        processed_np = np.array(processed[0])
        assert processed_np[0] > -0.1  # close to 0 = probability close to 1

    def test_processed_logprobs_greedy_fallback(self):
        """For greedy requests (temperature < eps), processed logprobs should
        match raw logprobs."""
        logits = jnp.array([[1.0, 2.0, 3.0]], dtype=jnp.float32)

        raw_logprobs = compute_logprobs(logits)

        # Temperature < _SAMPLING_EPS (1e-5)
        metadata = self._make_sampling_metadata(1, temperature=1e-7)
        with mock.patch.object(envs, "SAMPLING_MICROBATCH_SIZE", 16):
            _, processed_logits = sample(jax.random.PRNGKey(0),
                                         self._get_fake_mesh(), logits,
                                         metadata)
        processed = compute_logprobs(processed_logits)

        assert np.allclose(raw_logprobs, processed, atol=1e-6)

    def test_sampling_transforms_microbatch_preserves_results(self):
        """A batch of 32 should match two independent batches of 16."""
        batch_size = 32
        logits = jnp.arange(batch_size * 64,
                            dtype=jnp.float32).reshape(batch_size, 64)
        logits = (logits % 37) / 10.0
        metadata = TPUSupportedSamplingMetadata(
            temperature=jnp.linspace(0.5, 1.5, batch_size),
            top_k=jnp.arange(batch_size, dtype=jnp.int32) % 8 + 1,
            top_p=jnp.linspace(0.6, 0.95, batch_size),
            do_sampling=True,
            logprobs=True,
        )

        with mock.patch.object(envs, "SAMPLING_MICROBATCH_SIZE", 16):
            _, processed_logits = sample(jax.random.PRNGKey(0),
                                         self._get_fake_mesh(), logits,
                                         metadata)

        chunk_results = []
        for start in (0, 16):
            chunk_metadata = TPUSupportedSamplingMetadata(
                temperature=metadata.temperature[start:start + 16],
                top_k=metadata.top_k[start:start + 16],
                top_p=metadata.top_p[start:start + 16],
                do_sampling=True,
                logprobs=True,
            )
            _, chunk_logits = sample(jax.random.PRNGKey(0),
                                     self._get_fake_mesh(),
                                     logits[start:start + 16], chunk_metadata)
            chunk_results.append(chunk_logits)

        assert np.array_equal(processed_logits,
                              jnp.concatenate(chunk_results, axis=0))


class TestStaticFilterFlags:
    """`needs_top_k` / `needs_top_p` skip unused top-k / top-p searches."""

    CASES = [
        pytest.param([-1, -1, 0, -1], [1.0, 1.0, 1.0, 1.0], id="unfiltered"),
        pytest.param([5, 10, 1, 20], [1.0, 1.0, 1.0, 1.0], id="only_topk"),
        pytest.param([-1, -1, 0, -1], [0.5, 0.8, 0.9, 0.95], id="only_topp"),
        pytest.param([8, 16, 4, 32], [0.7, 0.85, 0.9, 0.95], id="both"),
        pytest.param([-1, 5, 0, 12], [1.0, 1.0, 1.0, 1.0], id="mixed_topk"),
        pytest.param([-1, 6, 0, 10], [0.8, 1.0, 1.0, 0.7], id="mixed_both"),
    ]

    @staticmethod
    def _metadata(top_k, top_p, needs_top_k=True, needs_top_p=True):
        return TPUSupportedSamplingMetadata(
            temperature=jnp.array([0.7, 1.0, 1.3, 0.5], dtype=jnp.float32),
            top_k=jnp.array(top_k, dtype=jnp.int32),
            top_p=jnp.array(top_p, dtype=jnp.float32),
            do_sampling=True,
            logprobs=False,
            needs_top_k=needs_top_k,
            needs_top_p=needs_top_p,
        )

    @pytest.mark.parametrize("top_k,top_p", CASES)
    def test_host_flags_bit_exact(self, top_k, top_p):
        """Flags computed like `from_input_batch` give identical logits to
        always running both searches."""
        logits = jax.random.normal(jax.random.key(42), (4, 128),
                                   dtype=jnp.float32) * 5.0
        logits = logits.at[0, 0].set(-jnp.inf)
        needs = (bool(np.any(np.array(top_k) > 0)),
                 bool(np.any(np.array(top_p) < 1.0)))
        fn = jax.jit(_apply_sampling_transforms)
        expected = fn(logits, self._metadata(top_k, top_p))
        actual = fn(logits, self._metadata(top_k, top_p, *needs))
        np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parametrize("needs_top_k,needs_top_p,num_searches", [
        (True, True, 2),
        (True, False, 1),
        (False, True, 1),
        (False, False, 0),
    ])
    def test_unused_search_not_traced(self, needs_top_k, needs_top_p,
                                      num_searches):
        logits = jnp.zeros((4, 64), dtype=jnp.float32)
        meta = self._metadata([-1] * 4, [1.0] * 4, needs_top_k, needs_top_p)
        jaxpr = jax.make_jaxpr(_apply_sampling_transforms)(logits, meta)
        # Each binary search's 31-step `lax.fori_loop` traces to one `scan`
        # (possibly nested inside a jit sub-jaxpr, so count on the printed
        # form).
        assert str(jaxpr).count("scan[") == num_searches

    def test_microbatched_respects_flags(self):
        logits = jax.random.normal(jax.random.key(23), (32, 64),
                                   dtype=jnp.float32)
        top_k = [-1] * 16 + [4] * 16
        top_p = [1.0] * 32
        full = TPUSupportedSamplingMetadata(
            temperature=jnp.ones((32, ), dtype=jnp.float32),
            top_k=jnp.array(top_k, dtype=jnp.int32),
            top_p=jnp.array(top_p, dtype=jnp.float32),
            do_sampling=True,
            logprobs=False,
        )
        skip_p = dataclasses.replace(full, needs_top_p=False)
        with mock.patch.object(envs, "SAMPLING_MICROBATCH_SIZE", 8):
            fn = jax.jit(_apply_sampling_transforms_microbatched)
            np.testing.assert_array_equal(fn(logits, skip_p), fn(logits, full))


class TestComputePromptLogprobs:

    def test_compute_prompt_logprobs_success(self):
        from unittest.mock import MagicMock

        # Setup inputs
        full_logits = jnp.array([
            [1.0, 2.0, 3.0],
            [3.0, 2.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
                                dtype=jnp.float32)
        num_prompt_logprobs = {"req1": 2}

        # Mock CachedRequestState and VllmSchedulerOutput
        mock_req_state = MagicMock()
        mock_req_state.num_computed_tokens = 0
        mock_req_state.num_prompt_tokens = 3
        # Targets are read from here.
        mock_req_state.prompt_token_ids = [0, 1, 2]
        requests = {"req1": mock_req_state}

        mock_scheduler_output = MagicMock()
        mock_scheduler_output.num_scheduled_tokens = {"req1": 2}

        req_ids_dp = {0: ["req1"]}
        dp_size = 1

        with jax.set_mesh(TestProcessedLogprobs._get_fake_mesh()):
            res = compute_prompt_logprobs(
                full_logits=full_logits,
                num_prompt_logprobs=num_prompt_logprobs,
                requests=requests,
                scheduler_output=mock_scheduler_output,
                req_ids_dp=req_ids_dp,
                dp_size=dp_size,
                max_logprobs=2,
            )

        assert res.tensors.logprobs.sharding.is_fully_replicated
        assert res is not None
        assert isinstance(res, PromptLogprobsAsyncData)
        assert len(res.req_snaps) == 1
        snap = res.req_snaps[0]
        assert isinstance(snap, PromptLogprobsReqSnap)
        assert snap.req_id == "req1"
        assert snap.num_k == 2
        assert snap.start_idx == 0
        assert snap.num_logits == 2
        assert snap.is_last_chunk is False


def test_prompt_targets_do_not_cross_a_chunk_boundary():
    """A boundary row must not look ahead into the request packed after it.

    Two requests back to back. The first is mid-prompt, so every row of its
    chunk is scored, including the last one -- whose target is the next token
    of its own prompt, not the first token of the second request.
    """
    from unittest.mock import MagicMock

    from tpu_inference.layers.jax.sample.sampling import (
        PromptLogprobsReqSnap, _build_prompt_target_ids)

    def snap(offset, start_idx, num_logits, prompt_token_ids):
        st = MagicMock()
        st.prompt_token_ids = prompt_token_ids
        return PromptLogprobsReqSnap(req_id="r",
                                     req_state=st,
                                     req_offset=offset,
                                     start_idx=start_idx,
                                     num_logits=num_logits,
                                     is_last_chunk=False,
                                     num_k=1)

    # req A: prompt [10..17], first chunk of 4 rows at offset 0.
    # req B: prompt [90..93], 2 rows at offset 4.
    a = list(range(10, 18))
    b = list(range(90, 94))
    targets = np.asarray(
        _build_prompt_target_ids(
            8, [snap(0, 0, 4, a), snap(4, 0, 2, b)]))

    # Row 3 is the chunk boundary: its target is A's token 4, never B's first.
    assert targets[:4].tolist() == [11, 12, 13, 14]
    assert targets[3] != b[0]
    assert targets[4:6].tolist() == [91, 92]
    # Rows no request claims stay 0 and are never read back.
    assert targets[6:].tolist() == [0, 0]
