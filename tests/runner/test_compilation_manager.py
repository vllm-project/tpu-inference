# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, PartitionSpec

from tpu_inference.layers.common.attention_metadata import \
    SharedAttentionMetadata
from tpu_inference.layers.common.sharding import (MESH_AXIS_NAMES,
                                                  ShardingAxisName)
from tpu_inference.layers.jax.sample.rejection_sampler import RejectionSampler
from tpu_inference.layers.jax.sample.sampling import \
    logprobs_use_processed_logits
from tpu_inference.layers.jax.sample.sampling_metadata import \
    TPUSupportedSamplingMetadata
from tpu_inference.runner.compilation_manager import (CompilationManager,
                                                      _describe_signature)
from tpu_inference.utils import device_array


class TestDescribeSignature:
    """`Precompile ...` lines name one padding combination each.

    `_run_compilation` uses its `**kwargs` only to build that line (the
    lowering goes through `*args` / `call_kwargs`), so the line should carry
    the scalars that identify the variant and nothing else.
    """

    def test_keeps_the_scalars_that_name_the_variant(self):
        assert _describe_signature({
            "num_tokens": 64,
            "num_reqs": 64,
        }) == {
            "num_tokens": 64,
            "num_reqs": 64,
        }

    def test_keeps_every_scalar_kind(self):
        kwargs = {
            "num_tokens": 64,
            "ratio": 0.5,
            "do_sampling": True,
            "kind": "decode",
            "spec_step_idx": None,
        }
        assert _describe_signature(kwargs) == kwargs

    def test_drops_array_payloads(self):
        # Guards the log line against any non-scalar kwarg; array reprs would
        # print every element of every array, once per padding combination.
        num_reqs = 64
        ones = jnp.ones((num_reqs, ), dtype=jnp.int32)
        kwargs = {
            "num_tokens":
            num_reqs,
            "num_reqs":
            num_reqs,
            "shared_attention_metadata":
            SharedAttentionMetadata(
                input_positions=jnp.ones((2, num_reqs), dtype=jnp.int32),
                seq_lens=ones,
                query_start_loc=ones,
                request_distribution=jnp.zeros((3, ), dtype=jnp.int32),
                padded_num_reqs=num_reqs,
            ),
        }

        described = _describe_signature(kwargs)

        assert described == {"num_tokens": num_reqs, "num_reqs": num_reqs}
        # The point of the change: the line stays one line.
        assert "\n" not in f"{described}"
        assert len(f"{described}") < len(f"{kwargs}") / 10

    def test_drops_bare_arrays(self):
        kwargs = {"num_tokens": 8, "positions": jnp.arange(64)}
        assert _describe_signature(kwargs) == {"num_tokens": 8}


def _precompiled_logits_specs(logprobs_mode):
    """PartitionSpecs `_precompile_gather_logprobs` warms up for a mode."""
    # Only the PartitionSpec that gets selected matters here, not the mesh
    # extent, so size the mesh off one device to stay portable across lanes.
    # Name every axis: ShardingAxisName resolves to ShardingAxisNameBase under
    # NEW_MODEL_DESIGN/USE_2D_TP, whose specs reference pcp/dcp/expert/... and
    # NamedSharding rejects a spec naming an axis the mesh does not have.
    devices = np.array(jax.devices()[:1]).reshape((1, ) * len(MESH_AXIS_NAMES))
    mesh = Mesh(devices, MESH_AXIS_NAMES)
    runner = SimpleNamespace(
        mesh=mesh,
        rank=0,
        vocab_size=256,
        num_reqs_paddings=[8, 16],
        num_tokens_paddings=[],
        speculative_config=None,
        model_config=SimpleNamespace(max_logprobs=5,
                                     logprobs_mode=logprobs_mode),
    )
    manager = CompilationManager.__new__(CompilationManager)
    manager.runner = runner

    specs = []

    def record(name, fn, logits, token_ids, *args, **kwargs):
        if name.endswith("gather_logprobs"):
            specs.append(logits.sharding.spec)

    manager._run_compilation = record
    CompilationManager._precompile_gather_logprobs(manager)
    return specs


class TestPrecompileGatherLogprobsSharding:
    """Precompiled logits sharding has to match what the runner passes in.

    `compute_and_gather_logprobs` is a `jax.jit`, so a mismatched input
    sharding is a silent cache miss: serving pays a full compile of the
    vocab-wide log_softmax/gather for every `num_reqs` bucket.
    """

    @pytest.mark.parametrize("logprobs_mode", ["raw_logprobs", "raw_logits"])
    def test_raw_modes_use_the_compute_logits_sharding(self, logprobs_mode):
        # Raw modes hand compute_logits' output straight to the logprobs jit.
        expected = PartitionSpec(ShardingAxisName.MLP_DATA,
                                 ShardingAxisName.MLP_TENSOR)
        assert _precompiled_logits_specs(logprobs_mode) == [expected] * 2

    @pytest.mark.parametrize("logprobs_mode",
                             ["processed_logprobs", "processed_logits"])
    def test_processed_modes_use_the_sample_output_sharding(
            self, logprobs_mode):
        # Processed modes hand sample()'s output in, which sample_full_vocab
        # constrains to P(ATTN_DATA, None).
        expected = PartitionSpec(ShardingAxisName.ATTN_DATA, None)
        assert _precompiled_logits_specs(logprobs_mode) == [expected] * 2

    @pytest.mark.parametrize("logprobs_mode", [
        "raw_logprobs", "raw_logits", "processed_logprobs", "processed_logits"
    ])
    def test_matches_the_branch_the_runner_takes(self, logprobs_mode):
        # Both sides must read the mode the same way, or the warmup misses.
        uses_processed = logprobs_use_processed_logits(logprobs_mode)
        spec = _precompiled_logits_specs(logprobs_mode)[0]
        assert (spec == PartitionSpec(ShardingAxisName.ATTN_DATA,
                                      None)) is uses_processed


class TestMultiHostLockstep:
    """On multi-host, every host must finish compiling before any host
    starts the warmup collectives, or the PJRT stream can deadlock."""

    def _manager(self, tasks):
        manager = CompilationManager.__new__(CompilationManager)
        manager.runner = SimpleNamespace(
            mesh=Mesh(np.array(jax.devices()[:1]), ("x", )))
        manager._compile_futures = []
        manager._warmup_tasks = tasks
        return manager

    def test_barrier_runs_before_warmup_on_multi_host(self):
        events = []
        tasks = [("t", lambda: events.append("warmup") or jnp.zeros(
            ()), (), {}, None)]
        manager = self._manager(tasks)
        with mock.patch("jax.process_count", return_value=2), mock.patch(
                "tpu_inference.runner.compilation_manager.multihost_utils."
                "sync_global_devices",
                side_effect=lambda name: events.append(name)):
            manager._flush_compilations()
        assert events == ["flush_pre_warmup", "warmup"]

    def test_no_barrier_on_single_host(self):
        manager = self._manager([])
        with mock.patch("jax.process_count", return_value=1), mock.patch(
                "tpu_inference.runner.compilation_manager.multihost_utils."
                "sync_global_devices") as mock_sync:
            manager._flush_compilations()
        mock_sync.assert_not_called()


class TestPrecompileBackboneSharedAttentionMetadata:
    """`_run_compilation` lowers with `call_kwargs`; `**kwargs` only names the
    log line. The backbone metadata has to go through `call_kwargs`, or AOT
    traces the `None` variant and the warm-up compiles the backbone again."""

    def test_lowers_with_the_metadata_the_warmup_passes(self):
        devices = np.array(jax.devices()[:1]).reshape(
            (1, ) * len(MESH_AXIS_NAMES))
        model_fn = mock.Mock(return_value=([], None, [], None))
        runner = SimpleNamespace(
            mesh=Mesh(devices, MESH_AXIS_NAMES),
            vllm_config=SimpleNamespace(sharding_config=SimpleNamespace(
                total_dp_size=1, prefill_cp_size=1)),
            attn_max_num_seqs=8,
            max_num_reqs=8,
            attention_backend=SimpleNamespace(
                warmup_arrays=lambda *args, **kwargs: None,
                backend_metadata=lambda *args: None),
            kv_cache_config=SimpleNamespace(
                has_mamba_layers=False,
                kv_cache_groups=[SimpleNamespace(layer_names=["attn"])]),
            input_batch=SimpleNamespace(
                block_table=[SimpleNamespace(max_num_blocks_per_req=4)]),
            lora_config=None,
            maybe_select_dummy_loras=mock.MagicMock(),
            lora_utils=SimpleNamespace(extract_lora_metadata=lambda: None),
            model_fn=model_fn,
            state_leaves=(),
            kv_caches=[],
            layer_name_to_kvcache_index={"attn": 0},
        )
        manager = CompilationManager.__new__(CompilationManager)
        manager.runner = runner
        manager._run_compilation = mock.Mock()

        tokens = jnp.zeros((16, ), dtype=jnp.int32)
        manager._precompile_backbone_helper("backbone",
                                            input_ids=tokens,
                                            positions=tokens,
                                            inputs_embeds=None,
                                            num_reqs=8)

        manager._run_compilation.assert_called_once()
        kwargs = manager._run_compilation.call_args.kwargs
        # Lowered through call_kwargs, not left in the log-only **kwargs.
        assert "shared_attention_metadata" not in kwargs
        lowered = kwargs["call_kwargs"]["shared_attention_metadata"]
        assert isinstance(lowered, SharedAttentionMetadata)
        # The warm-up calls model_fn with the same metadata the AOT traced.
        kwargs["warmup_handler"](None, (), {})
        warmup_kwargs = model_fn.call_args.kwargs
        assert warmup_kwargs["shared_attention_metadata"] is lowered


class TestPrecompileSamplingTokenLayout:
    """Warmup compiles `sample` with the token layout the runner serves
    with, so a step never compiles it again."""

    @pytest.mark.parametrize("shard_sampled_tokens", [True, False])
    def test_passes_the_runner_token_layout(self, shard_sampled_tokens):
        devices = np.array(jax.devices()[:1]).reshape(
            (1, ) * len(MESH_AXIS_NAMES))
        runner = SimpleNamespace(
            mesh=Mesh(devices, MESH_AXIS_NAMES),
            vocab_size=32,
            num_reqs_paddings=[8],
            speculative_config=None,
            model_config=SimpleNamespace(logprobs_mode="raw_logprobs"),
            rank=0,
            rng_params_for_sampling=jax.random.key(0),
            shard_sampled_tokens=shard_sampled_tokens,
        )
        manager = CompilationManager.__new__(CompilationManager)
        manager.runner = runner
        manager._create_dummy_tensor = (
            lambda shape, dtype, sharding=None: jnp.zeros(shape, dtype))
        manager._run_compilation = mock.Mock()

        manager._precompile_sampling()

        calls = manager._run_compilation.call_args_list
        assert calls
        for call in calls:
            assert (call.kwargs["call_kwargs"]["shard_tokens"]
                    is shard_sampled_tokens)


def _decode_only_shapes(*,
                        dp_size=1,
                        token_paddings_per_dp,
                        attn_req_paddings_per_dp,
                        max_decode_tokens=1):
    runner = SimpleNamespace(
        dp_size=dp_size,
        num_tokens_paddings_per_dp=token_paddings_per_dp,
        attn_num_reqs_paddings_per_dp=attn_req_paddings_per_dp,
        input_batch=SimpleNamespace(max_decode_tokens=max_decode_tokens),
    )
    manager = CompilationManager.__new__(CompilationManager)
    manager.runner = runner
    return CompilationManager._decode_only_backbone_shapes(manager)


class TestDecodeOnlyBackboneShapes:
    """The DCP decode-only backbone (`is_decode=True`) is a separate compiled
    variant per (num_tokens, num_reqs) padding pair, so the warm-up has to
    enumerate exactly the pairs `_prepare_inputs` can produce.
    """

    TOKENS = [16, 32, 64, 128, 256, 512, 1024, 2048]

    def test_smallest_request_bucket_pairs_with_smallest_token_bucket(self):
        # Regression: with ATTN_CUSTOM_NUM_REQS_BUCKETS=4 and max_num_seqs=16
        # a decode-only step with <= 4 live requests pads to 16 tokens x 4
        # reqs. The old `num_tokens == num_reqs` rule only warmed up (16, 16),
        # and the first such step paid a ~30 s JIT compile mid-benchmark.
        shapes = _decode_only_shapes(token_paddings_per_dp=self.TOKENS,
                                     attn_req_paddings_per_dp=[4, 16])
        assert shapes == {(16, 4), (16, 16)}

    def test_matches_runtime_padding_for_power_of_two_buckets(self):
        shapes = _decode_only_shapes(token_paddings_per_dp=self.TOKENS,
                                     attn_req_paddings_per_dp=[8, 16, 32, 64])
        # 1..8 reqs -> 16 tokens; 9..16 -> 16; 17..32 -> 32; 33..64 -> 64.
        assert shapes == {(16, 8), (16, 16), (32, 32), (64, 64)}

    def test_scales_by_dp_size(self):
        shapes = _decode_only_shapes(dp_size=4,
                                     token_paddings_per_dp=self.TOKENS,
                                     attn_req_paddings_per_dp=[16, 64])
        # Per rank: 1..16 reqs -> 16 tokens; 17..32 -> 32; 33..64 -> 64.
        assert shapes == {(64, 64), (128, 256), (256, 256)}

    def test_spec_decode_covers_up_to_max_decode_tokens_per_request(self):
        # 16 reqs x 3 tokens = 48 -> buckets 16, 32 and 64 are all reachable.
        shapes = _decode_only_shapes(token_paddings_per_dp=self.TOKENS,
                                     attn_req_paddings_per_dp=[16],
                                     max_decode_tokens=3)
        assert shapes == {(16, 16), (32, 16), (64, 16)}

    def test_never_exceeds_the_step_token_budget(self):
        # max_num_batched_tokens=32: a decode-only step can never hold more
        # than 32 live requests, so the 64-request bucket is unreachable and
        # nothing pads past the largest token bucket.
        shapes = _decode_only_shapes(token_paddings_per_dp=[16, 32],
                                     attn_req_paddings_per_dp=[16, 64],
                                     max_decode_tokens=4)
        assert shapes == {(16, 16), (32, 16), (32, 64)}


class TestPrecompileSpecDecodeExtendLogitsDtypes:
    """`target_logits` (and `bonus_logits` for `extend_logits_simple`) arrive
    straight from `_select_from_array_fn` in `model_config.dtype` (each helper
    fuses `.astype(jnp.float32)` inside its `@jax.jit`), whereas
    `processed_bonus_logits` comes from `sample()` in `jnp.float32`.
    """

    def _make_manager(self, model_dtype):
        devices = np.array(jax.devices()[:1]).reshape(
            (1, ) * len(MESH_AXIS_NAMES))
        mesh = Mesh(devices, MESH_AXIS_NAMES)
        manager = CompilationManager.__new__(CompilationManager)
        manager.runner = SimpleNamespace(
            mesh=mesh,
            rank=0,
            vocab_size=256,
            num_logits_paddings=[8],
            num_reqs_paddings=[4],
            model_config=SimpleNamespace(dtype=model_dtype),
            vllm_config=SimpleNamespace(parallel_config=None),
        )
        return manager

    @pytest.mark.parametrize("model_dtype", [jnp.bfloat16, jnp.float32])
    def test_process_and_extend_logits_uses_model_dtype_for_target_logits(
            self, model_dtype):
        manager = self._make_manager(model_dtype)
        recorded = []

        def record(_name, _fn, _mesh, target_logits, processed_bonus_logits,
                   *_args, **_kwargs):
            recorded.append(
                (target_logits.dtype, processed_bonus_logits.dtype))

        manager._run_compilation = record
        manager._precompile_process_and_extend_logits()

        # One compilation per static-flag specialization.
        num_variants = len(
            TPUSupportedSamplingMetadata(do_sampling=True).static_variants())
        assert recorded == [(jnp.dtype(model_dtype), jnp.dtype(jnp.float32))
                            ] * num_variants

    @pytest.mark.parametrize("model_dtype", [jnp.bfloat16, jnp.float32])
    def test_extend_logits_simple_uses_model_dtype_for_both_inputs(
            self, model_dtype):
        manager = self._make_manager(model_dtype)
        recorded = []

        def record(_name, _fn, target_logits, bonus_logits, *_args, **_kwargs):
            recorded.append((target_logits.dtype, bonus_logits.dtype))

        manager._run_compilation = record
        manager._precompile_extend_logits_simple()

        assert recorded == [(jnp.dtype(model_dtype), jnp.dtype(model_dtype))]


class TestPrecompileSpecDecodeDPSharding:
    """Under DP attention (dp_size > 1), precompiled speculative decoding
    helpers and rejection sampler must use P(ATTN_DATA, ...) sharding and
    the target model's actual logits dtype."""

    def _make_manager(self):
        devices = np.array(jax.devices()[:1]).reshape(
            (1, ) * len(MESH_AXIS_NAMES))
        mesh = Mesh(devices, MESH_AXIS_NAMES)
        runner = SimpleNamespace(
            mesh=mesh,
            rank=0,
            dp_size=2,
            vocab_size=256,
            max_num_reqs=8,
            num_reqs_paddings=[8],
            num_logits_paddings=[32],
            num_tokens_paddings=[32],
            attn_num_reqs_paddings=[8],
            rng_params_for_sampling=jnp.zeros((2, ), dtype=jnp.uint32),
            rejection_sampler=mock.MagicMock(),
            vllm_config=SimpleNamespace(parallel_config=None),
            scheduler_config=SimpleNamespace(async_scheduling=True),
            speculative_config=SimpleNamespace(
                num_speculative_tokens=3,
                method="mtp",
                draft_model_config=SimpleNamespace(get_hidden_size=lambda: 64),
            ),
            model_config=SimpleNamespace(
                max_logprobs=5,
                logprobs_mode="processed_logprobs",
                get_hidden_size=lambda: 64,
                dtype=jnp.bfloat16,
            ),
        )
        manager = CompilationManager.__new__(CompilationManager)
        manager.runner = runner
        manager._get_logits_dtype = lambda: jnp.float32
        manager._should_skip_padding_combination = lambda *args, **kwargs: False
        return manager

    def test_precompile_rejection_sampler_uses_attn_data_sharding_and_logits_dtype(
            self):
        manager = self._make_manager()
        calls = []

        def record(name, fn, *args, **kwargs):
            calls.append((name, args))

        manager._run_compilation = record
        CompilationManager._precompile_rejection_sampler(manager)

        expected_calls = 1 + len(
            TPUSupportedSamplingMetadata(do_sampling=True).static_variants())
        assert len(calls) == expected_calls
        for _name, args in calls:
            draft_token_ids, num_draft_tokens, _draft_probs, target_probs, _bonus_ids, sampling_meta, _rng = args
            assert draft_token_ids.sharding.spec == PartitionSpec(
                ShardingAxisName.ATTN_DATA)
            assert num_draft_tokens.sharding.spec == PartitionSpec(
                ShardingAxisName.ATTN_DATA)
            assert target_probs.sharding.spec == PartitionSpec(
                ShardingAxisName.ATTN_DATA, None)
            assert target_probs.dtype == jnp.float32
            if sampling_meta.do_sampling:
                assert sampling_meta.temperature.sharding.spec == PartitionSpec(
                    ShardingAxisName.ATTN_DATA)

    def test_precompile_extract_last_sampled_tokens_uses_attn_data_sharding(
            self):

        class _NonFullyAddressableArray:

            def __init__(self, arr):
                self._arr = arr
                self.sharding = arr.sharding
                self.shape = arr.shape
                self.dtype = arr.dtype
                self.is_fully_addressable = False

        def run_for(async_scheduling: bool):
            manager = self._make_manager()
            manager.runner.scheduler_config.async_scheduling = async_scheduling
            manager.runner.num_logits_paddings = [4, 32]
            manager.runner.num_reqs_paddings = [8]
            manager._should_skip_padding_combination = (
                CompilationManager._should_skip_padding_combination.__get__(
                    manager, CompilationManager))
            orig_create = CompilationManager._create_dummy_tensor.__get__(
                manager, CompilationManager)
            manager._create_dummy_tensor = (
                lambda *a, **kw: _NonFullyAddressableArray(
                    orig_create(*a, **kw)))
            calls = []

            def record(name, fn, *args, **kwargs):
                calls.append((name, args, kwargs))

            manager._run_compilation = record
            CompilationManager._precompile_extract_last_sampled_tokens(manager)
            return calls

        async_calls = run_for(async_scheduling=True)
        # (num_logits=4, num_reqs=8) must be skipped; only (32, 8) runs.
        assert [name for name, _, _ in async_calls] == [
            "worker0 extract_last_sampled_tokens",
            "worker0 _replicate_tokens_for_host",
        ]
        extract_args = async_calls[0][1]
        spec_meta, sampled_token_ids = extract_args[0], extract_args[1]
        assert spec_meta.draft_lengths.sharding.spec == PartitionSpec(
            ShardingAxisName.ATTN_DATA)
        assert sampled_token_ids.sharding.spec == PartitionSpec(
            ShardingAxisName.ATTN_DATA)
        replicate_args = async_calls[1][1]
        assert replicate_args == (sampled_token_ids, )

        sync_calls = run_for(async_scheduling=False)
        assert [name for name, _, _ in sync_calls] == [
            "worker0 extract_last_sampled_tokens",
        ]

    def test_precompile_extend_logits_simple_and_gather_logprobs_use_attn_data_sharding(
            self):
        manager = self._make_manager()
        calls = {}

        def record(name, fn, *args, **kwargs):
            calls[name] = args

        manager._run_compilation = record
        CompilationManager._precompile_extend_logits_simple(manager)
        CompilationManager._precompile_gather_logprobs(manager)

        extend_args = calls["worker0 _extend_logits_simple"]
        target_logits, bonus_logits = extend_args[0], extend_args[1]
        assert target_logits.sharding.spec == PartitionSpec(
            ShardingAxisName.ATTN_DATA, None)
        assert bonus_logits.sharding.spec == PartitionSpec(
            ShardingAxisName.ATTN_DATA, None)

        gather_spec_args = calls["worker0 gather_logprobs_spec"]
        spec_logits, spec_token_ids = gather_spec_args[0], gather_spec_args[1]
        assert spec_logits.sharding.spec == PartitionSpec(
            ShardingAxisName.ATTN_DATA, None)
        assert spec_token_ids.sharding.spec == PartitionSpec(
            ShardingAxisName.ATTN_DATA)

    def test_precompile_rejection_sampler_enables_parallel_aot_and_zero_recompiles(
            self):
        manager = self._make_manager()
        manager.runner.vocab_size = 32
        manager.runner.num_logits_paddings = [4]
        manager.runner.num_reqs_paddings = [2]
        manager.runner.rng_params_for_sampling = jax.random.key(0)
        rs = RejectionSampler(manager.runner.mesh)
        manager.runner.rejection_sampler = rs
        manager._compile_futures = []
        manager._warmup_tasks = []
        manager._compile_executor = ThreadPoolExecutor(max_workers=2)
        try:
            CompilationManager._precompile_rejection_sampler(manager)
            expected_variants = 1 + len(
                TPUSupportedSamplingMetadata(
                    do_sampling=True).static_variants())
            # Every variant must enter parallel AOT (not skipped as "not a jit").
            assert len(manager._compile_futures) == expected_variants
            assert len(manager._warmup_tasks) == expected_variants

            # Flush AOT + warmup, then verify runtime __call__ hits pjit cache
            # with zero recompilations.
            CompilationManager._flush_compilations(manager)
            cache_after_precompile = RejectionSampler.forward._cache_size()
            assert cache_after_precompile >= expected_variants

            with jax.set_mesh(manager.runner.mesh):
                # Re-run exact precompiled inputs via RejectionSampler.__call__.
                dp_sharding = jax.sharding.NamedSharding(
                    manager.runner.mesh,
                    PartitionSpec(ShardingAxisName.ATTN_DATA))
                logits_sharding = jax.sharding.NamedSharding(
                    manager.runner.mesh,
                    PartitionSpec(ShardingAxisName.ATTN_DATA, None))
                logits = manager._create_dummy_tensor((4, 32), jnp.float32,
                                                      logits_sharding)
                draft = manager._create_dummy_tensor((4, ), jnp.int32,
                                                     dp_sharding)
                num_draft = manager._create_dummy_tensor((2, ), jnp.int32,
                                                         dp_sharding)
                bonus = manager._create_dummy_tensor((2, ), jnp.int32)
                dummy = device_array(manager.runner.mesh,
                                     jnp.zeros((2, ), dtype=jnp.int32))
                temp = manager._create_dummy_tensor((2, ), np.float32,
                                                    dp_sharding)
                top_k = manager._create_dummy_tensor((2, ), np.int32,
                                                     dp_sharding)
                top_p = manager._create_dummy_tensor((2, ), np.float32,
                                                     dp_sharding)
                for meta in (
                        TPUSupportedSamplingMetadata(
                            _cache_collision_dummy=dummy, do_sampling=False),
                        *TPUSupportedSamplingMetadata(
                            temperature=temp,
                            top_k=top_k,
                            top_p=top_p,
                            _cache_collision_dummy=dummy,
                            do_sampling=True,
                        ).static_variants(),
                ):
                    rs(draft, num_draft, None, logits, bonus, meta, manager.
                       runner.rng_params_for_sampling).block_until_ready()
            assert (RejectionSampler.forward._cache_size() ==
                    cache_after_precompile)
        finally:
            manager._compile_executor.shutdown(wait=True)
