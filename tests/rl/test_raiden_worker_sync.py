# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project
"""Unit tests for tpu_inference.rl.raiden_worker_sync."""

import itertools
import unittest
import unittest.mock
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from tpu_inference.rl import raiden_worker_sync as rws


class MaxTextForCausalLM:
    """Named to match the real class by `__name__`; see `is_maxtext_model`."""


class TestIsMaxtextModel(unittest.TestCase):

    def test_matches_by_class_name(self):
        self.assertTrue(rws.is_maxtext_model(MaxTextForCausalLM()))

    def test_none_model(self):
        self.assertFalse(rws.is_maxtext_model(None))

    def test_other_model(self):
        self.assertFalse(rws.is_maxtext_model(object()))


class TestExtractWeightState(unittest.TestCase):

    def test_maxtext_unwraps_model_key(self):
        state = {"model": {"params": 1}}
        result = rws.extract_weight_state(state, MaxTextForCausalLM())
        self.assertEqual(result, {"base": {"params": 1}})

    def test_maxtext_missing_model_key_falls_back_to_state(self):
        state = {"other": {"params": 1}}
        result = rws.extract_weight_state(state, MaxTextForCausalLM())
        self.assertIs(result, state)

    def test_non_maxtext_returns_state_as_is(self):
        state = {"params": 1}
        result = rws.extract_weight_state(state, object())
        self.assertIs(result, state)

    def test_no_state_no_model_returns_none(self):
        self.assertIsNone(rws.extract_weight_state(None, None))

    def test_maxtext_model_without_state_and_no_inner_model_returns_none(self):
        model = MaxTextForCausalLM()  # no `.model` attribute
        self.assertIsNone(rws.extract_weight_state(None, model))


class TestFlattenWeights(unittest.TestCase):

    def test_flattens_leaves_with_shape_and_dtype(self):
        leaf = SimpleNamespace(shape=(2, 2), dtype="float32")
        names, arrays = rws.flatten_weights({"w": leaf})
        self.assertEqual(len(names), 1)
        self.assertIs(arrays[0], leaf)

    def test_skips_leaves_without_shape_or_dtype(self):
        names, arrays = rws.flatten_weights({"w": 3})
        self.assertEqual(names, [])
        self.assertEqual(arrays, [])


class TestAxisName(unittest.TestCase):

    def test_none(self):
        self.assertEqual(rws._axis_name(None), "")

    def test_str(self):
        self.assertEqual(rws._axis_name("fsdp"), "fsdp")

    def test_tuple(self):
        self.assertEqual(rws._axis_name(("fsdp", "tp")), "fsdp,tp")


class TestIsWeight(unittest.TestCase):
    """`_filter_bindable` drops KV-cache leaves; the trainer has no counterpart
    for them and the controller pairs by name."""

    def test_keeps_ordinary_weights(self):
        self.assertTrue(
            rws._is_weight("['base']['decoder']['layers_0']['mlp']['kernel']"))

    def test_drops_cache_leaves(self):
        self.assertFalse(
            rws._is_weight(
                "['base']['decoder']['layers_0']['attention']['cache']"
                "['cached_prefill_key']"))

    def test_filter_bindable_drops_cache_without_touching_weights(self):
        leaf = SimpleNamespace(shape=(2, ), dtype="float32")
        names = ["['w']", "['attention']['cache']['cached_prefill_key']"]
        kept_names, kept_arrays = rws._filter_bindable(names, [leaf, leaf])
        # The cache leaf is dropped before `_bindable` is consulted, so it goes
        # even though it is an ordinary float array.
        self.assertEqual(kept_names, [])
        self.assertEqual(kept_arrays, [])


class _RngModel(nnx.Module):
    """A flax_nnx model that keeps its nnx.Rngs, as llama3 does (`self.rng`)."""

    def __init__(self):
        self.rng = nnx.Rngs(jax.random.key(0))
        self.proj = nnx.Linear(4, 4, rngs=self.rng)
        # A 0-d float weight (say, a per-tensor scale): unbindable, but real.
        self.scale = nnx.Param(jnp.float32(2.0))


def _bindable_off_tpu(arr):
    """`_bindable` minus its tpu platform check: CPU arrays stand in."""
    return arr.ndim >= 1 and jnp.issubdtype(arr.dtype, jnp.floating)


class TestFilterBindableRngState(unittest.TestCase):
    """The nnx.Rngs key and counter in a flax_nnx state are 0-d and never
    bindable, but they are not weights: dropping them is not a partial sync
    and must not be reported as one on every bind()."""

    def test_rng_state_is_dropped_without_a_warning(self):
        _, state = nnx.split(_RngModel())
        names, arrays = rws.flatten_weights(state)
        self.assertTrue(any("['rng']" in n for n in names))
        with unittest.mock.patch.object(rws, "_bindable", _bindable_off_tpu), \
             unittest.mock.patch.object(rws.logger, "info") as info, \
             unittest.mock.patch.object(rws.logger, "warning") as warning:
            kept, _ = rws._filter_bindable(names, arrays)
        self.assertEqual(
            kept, ["['proj']['bias'].value", "['proj']['kernel'].value"])
        # Only the 0-d float weight is reported as not synced.
        warning.assert_called_once()
        self.assertEqual(warning.call_args.args[1:4],
                         (1, 3, ["['scale'].value"]))
        # The RNG key and counter count as non-weight leaves.
        info.assert_called_once()
        self.assertEqual(info.call_args.args[1], 2)

    def test_is_rng_state(self):
        self.assertTrue(rws._is_rng_state(jax.random.key(0)))
        self.assertTrue(rws._is_rng_state(jnp.uint32(0)))
        not_rng_state = [
            jnp.float32(2.0),
            # The stream counter is unsigned; a 0-d signed int is not one.
            jnp.int32(0),
            jnp.zeros((2, ), jnp.uint32),
            jnp.zeros((2, 2), jnp.int8),
            object(),
        ]
        for leaf in not_rng_state:
            self.assertFalse(rws._is_rng_state(leaf))


class TestFilterBindableWarnsOnDroppedWeights(unittest.TestCase):
    """A weight leaf that cannot be bound is a silent partial sync, so
    `_filter_bindable` logs it, with counts that leave out non-weight
    state."""

    def _filter(self, names, arrays):
        with unittest.mock.patch.object(rws, "_bindable", _bindable_off_tpu), \
             unittest.mock.patch.object(rws.logger, "warning") as warning:
            kept, _ = rws._filter_bindable(names, arrays)
        return kept, warning

    def test_warns_with_counts_when_some_weights_are_dropped(self):
        names = ["['w']", "['q']", "['attention']['cache']['k']"]
        arrays = [
            jnp.zeros((2, 2)),
            jnp.zeros((2, 2), jnp.int8),
            jnp.zeros((2, 2)),
        ]
        kept, warning = self._filter(names, arrays)
        self.assertEqual(kept, ["['w']"])
        warning.assert_called_once()
        # 1 of 2 weight leaves (the cache leaf is not a weight) is dropped.
        self.assertEqual(warning.call_args.args[1:], (1, 2, ["['q']"], ""))

    def test_warning_lists_the_first_eight_dropped_weights(self):
        names = [f"['q{i}']" for i in range(10)]
        arrays = [jnp.zeros((2, ), jnp.int8)] * 10
        kept, warning = self._filter(names, arrays)
        self.assertEqual(kept, [])
        self.assertEqual(warning.call_args.args[1:],
                         (10, 10, names[:8], " ..."))

    def test_no_warning_when_every_weight_binds(self):
        names = ["['w']", "['attention']['cache']['k']"]
        kept, warning = self._filter(names, [jnp.zeros((2, 2))] * 2)
        self.assertEqual(kept, ["['w']"])
        warning.assert_not_called()


class TestBindWithNothingBindable(unittest.TestCase):
    """bind() raises instead of binding nothing, which would register fine
    and then sync zero bytes every round."""

    def _bind_error(self, state):
        mock_ws_cls = unittest.mock.MagicMock()
        # CI runs this file on a TPU host, where these arrays would be on TPU
        # and bindable. Turning off only the platform check keeps the real
        # ndim and dtype checks and gives the same result on CPU and TPU.
        with unittest.mock.patch.object(
                rws, "_ws_lib",
                SimpleNamespace(WeightSynchronizer=mock_ws_cls)), \
             unittest.mock.patch.object(rws, "_on_tpu", lambda _arr: False):
            sync = rws.RaidenWorkerSync("rollout", bind_ip="10.0.0.1")
            with self.assertRaises(RuntimeError) as ctx:
                sync.bind(state)
        mock_ws_cls.assert_not_called()
        return str(ctx.exception)

    def test_raises_naming_the_unbindable_weight_leaves(self):
        # With the platform check off, neither leaf is bindable.
        message = self._bind_error({
            "w": jnp.zeros((2, 2), jnp.float32),
            "q": jnp.zeros((4, ), jnp.int8),
        })
        self.assertIn("found 2 weight array leaves", message)
        self.assertIn("none are bindable", message)
        self.assertIn("['q']: type=", message)
        self.assertIn("dtype=int8 shape=(4,)", message)
        self.assertIn("['w']: type=", message)
        self.assertIn("dtype=float32 shape=(2, 2)", message)

    def test_kv_cache_only_state_raises_too(self):
        message = self._bind_error(
            {"attention": {
                "cache": {
                    "k": jnp.zeros((2, 2))
                }
            }})
        self.assertIn("found 0 weight array leaves", message)
        self.assertIn("<no array leaves at all>", message)


class TestWaitUntilSettled(unittest.TestCase):

    def _sync_with_digests(self, digests):
        sync = rws.RaidenWorkerSync("rollout")
        sync.arrays = [object()]
        seq = iter(digests)
        last = [digests[-1]]

        def fake_digest():
            try:
                last[0] = next(seq)
            except StopIteration:
                pass
            return last[0]

        return sync, fake_digest

    def test_returns_once_the_digest_stops_changing(self):
        sync, fake = self._sync_with_digests([1.0, 2.0, 3.0, 3.0, 3.0, 3.0])
        with unittest.mock.patch.object(sync, "_digest", fake), \
             unittest.mock.patch.object(rws.time, "sleep", lambda _s: None):
            sync._wait_until_settled(timeout_s=5.0, interval_s=0.0)

    def test_returns_early_when_the_transfer_has_not_started(self):
        """Known limitation: a digest that has not moved yet reads as settled.

        `stable` counts *unchanged* reads and there is no "saw it change at
        least once" precondition, so if h2d() returns before Raiden has DMA'd
        any bytes this declares success on the pre-sync weights.
        """
        sync, fake = self._sync_with_digests([7.0] * 6)
        with unittest.mock.patch.object(sync, "_digest", fake), \
             unittest.mock.patch.object(rws.time, "sleep", lambda _s: None):
            sync._wait_until_settled(timeout_s=5.0, interval_s=0.0)


class TestRaidenWorkerSyncMetadataDict(unittest.TestCase):

    def test_raises_without_a_sharded_array(self):
        sync = rws.RaidenWorkerSync("rollout")
        sync.names = ["w"]
        sync.arrays = [
            SimpleNamespace(shape=(2, ),
                            dtype=SimpleNamespace(itemsize=4),
                            sharding=None,
                            ndim=1)
        ]
        with self.assertRaises(RuntimeError):
            sync.metadata_dict()

    def test_metadata_dict_dual_nic_partitions_shards_across_nics(self):
        sync = rws.RaidenWorkerSync("rollout", bind_ip="10.11.0.5")
        sync.names = ["w"]
        mock_mesh = SimpleNamespace(
            axis_names=("x", "y"),
            shape={
                "x": 2,
                "y": 8
            },
            local_mesh=None,
        )
        mock_devices = [object() for _ in range(8)]
        indices_map = {dev: (slice(0, 1), slice(0, 1)) for dev in mock_devices}
        mock_sharding = SimpleNamespace(
            mesh=mock_mesh,
            spec=(),
            shard_shape=lambda shape: shape,
            devices_indices_map=lambda shape: indices_map,
        )
        sync.arrays = [
            SimpleNamespace(
                shape=(2, 4),
                dtype=SimpleNamespace(itemsize=4),
                sharding=mock_sharding,
                ndim=2,
                addressable_shards=[
                    SimpleNamespace(device=d) for d in mock_devices
                ],
            )
        ]
        sync._sync = SimpleNamespace(
            num_shards=8,
            local_port=12345,
            listener_port=23456,
        )
        with unittest.mock.patch.object(
                rws,
                "_resolve_data_nic_ips",
                return_value=["10.11.0.5", "10.12.0.5"],
        ):
            meta = sync.metadata_dict()
        self.assertEqual(
            meta["shards"],
            ["10.11.0.5:12345"] * 4 + ["10.12.0.5:12345"] * 4,
        )
        self.assertEqual(meta["control_plane_rpc_address"], "10.11.0.5:23456")

    def test_metadata_dict_dual_nic_stripes_single_manager_get_local_endpoints(
            self):
        sync = rws.RaidenWorkerSync("rollout", bind_ip="10.11.0.5")
        sync.names = ["w"]
        mock_mesh = SimpleNamespace(
            axis_names=("x", "y"),
            shape={
                "x": 2,
                "y": 8
            },
            local_mesh=None,
        )
        mock_devices = [object() for _ in range(8)]
        indices_map = {dev: (slice(0, 1), slice(0, 1)) for dev in mock_devices}
        mock_sharding = SimpleNamespace(
            mesh=mock_mesh,
            spec=(),
            shard_shape=lambda shape: shape,
            devices_indices_map=lambda shape: indices_map,
        )
        sync.arrays = [
            SimpleNamespace(
                shape=(2, 4),
                dtype=SimpleNamespace(itemsize=4),
                sharding=mock_sharding,
                ndim=2,
                addressable_shards=[
                    SimpleNamespace(device=d) for d in mock_devices
                ],
            )
        ]
        sync._sync = SimpleNamespace(
            num_shards=8,
            local_port=12345,
            listener_port=23456,
            get_local_endpoints=lambda: [{
                "endpoint": "10.11.0.5:12345",
                "shards": list(range(8)),
            }],
        )
        with unittest.mock.patch.object(
                rws,
                "_resolve_data_nic_ips",
                return_value=["10.11.0.5", "10.12.0.5"],
        ):
            meta = sync.metadata_dict()
        self.assertEqual(
            meta["shards"],
            ["10.11.0.5:12345"] * 4 + ["10.12.0.5:12345"] * 4,
        )
        self.assertEqual(meta["control_plane_rpc_address"], "10.11.0.5:23456")

    def test_metadata_dict_uses_get_local_endpoints_when_available(self):
        sync = rws.RaidenWorkerSync("rollout", bind_ip="1.2.3.4")
        sync.names = ["w"]
        dev0, dev1 = object(), object()
        mock_sharding = SimpleNamespace(
            mesh=SimpleNamespace(axis_names=("x", ), shape={"x": 2}),
            spec=("x", ),
            shard_shape=lambda shape: (4, ),
            devices_indices_map=lambda shape: {
                dev0: (slice(0, 4), ),
                dev1: (slice(4, 8), ),
            },
        )
        sync.arrays = [
            SimpleNamespace(
                shape=(8, ),
                dtype=SimpleNamespace(itemsize=4),
                sharding=mock_sharding,
                ndim=1,
                addressable_shards=[
                    SimpleNamespace(device=dev0),
                    SimpleNamespace(device=dev1),
                ],
            )
        ]
        sync._sync = SimpleNamespace(
            num_shards=2,
            local_port=12345,
            listener_port=23456,
            get_local_endpoints=lambda: [
                {
                    "endpoint": "10.0.0.1:12345",
                    "shards": [0]
                },
                {
                    "endpoint": "10.0.0.2:12345",
                    "shards": [1]
                },
            ],
        )
        meta = sync.metadata_dict()
        self.assertEqual(meta["shards"], ["10.0.0.1:12345", "10.0.0.2:12345"])

    def test_metadata_dict_worker_index_zero_is_preserved(self):
        sync = rws.RaidenWorkerSync("rollout",
                                    worker_index=0,
                                    bind_ip="1.2.3.4")
        sync.names = ["w"]
        dev0 = object()
        mock_sharding = SimpleNamespace(
            mesh=SimpleNamespace(axis_names=("x", ), shape={"x": 1}),
            spec=("x", ),
            shard_shape=lambda shape: (4, ),
            devices_indices_map=lambda shape: {dev0: (slice(0, 4), )},
        )
        sync.arrays = [
            SimpleNamespace(
                shape=(4, ),
                dtype=SimpleNamespace(itemsize=4),
                sharding=mock_sharding,
                ndim=1,
                addressable_shards=[SimpleNamespace(device=dev0)],
            )
        ]
        sync._sync = SimpleNamespace(num_shards=1,
                                     local_port=12345,
                                     listener_port=23456)
        meta = sync.metadata_dict()
        self.assertEqual(meta["unit"]["job_replica_id"], "0")

    def test_bound_is_false_until_bind(self):
        sync = rws.RaidenWorkerSync("rollout")
        self.assertFalse(sync.bound)
        sync.names = ["w"]
        self.assertTrue(sync.bound)

    def test_metadata_dict_publishes_one_global_shard_index_per_shard(self):
        """Index j describes shards[j], i.e. addressable_shards[j]'s slice."""
        sync = rws.RaidenWorkerSync("rollout", bind_ip="1.2.3.4")
        sync.names = ["w"]
        dev0, dev1 = object(), object()
        # (8, 8) sharded P("x", "y") on a 2x2 mesh; this host owns the x=1 row:
        # (1,0) -> rows 4:8 / cols 0:4 and (1,1) -> rows 4:8 / cols 4:8.
        indices_map = {
            object(): (slice(0, 4), slice(0, 4)),
            object(): (slice(0, 4), slice(4, 8)),
            dev0: (slice(4, 8), slice(0, 4)),
            dev1: (slice(4, 8), slice(4, 8)),
        }
        mock_sharding = SimpleNamespace(
            mesh=SimpleNamespace(axis_names=("x", "y"), shape={
                "x": 2,
                "y": 2
            }),
            spec=("x", "y"),
            shard_shape=lambda shape: (4, 4),
            devices_indices_map=lambda shape: indices_map,
        )
        sync.arrays = [
            SimpleNamespace(
                shape=(8, 8),
                dtype=SimpleNamespace(itemsize=4),
                sharding=mock_sharding,
                ndim=2,
                addressable_shards=[
                    SimpleNamespace(device=dev0),
                    SimpleNamespace(device=dev1),
                ],
            )
        ]
        sync._sync = SimpleNamespace(num_shards=2,
                                     local_port=12345,
                                     listener_port=23456)
        meta = sync.metadata_dict()
        self.assertEqual(meta["shards"], ["1.2.3.4:12345"] * 2)
        self.assertEqual(meta["mesh_shape"], [2, 2])
        self.assertEqual(meta["variables"][0]["mesh_shape"], [2, 2])
        # Row-major over the (2, 2) shard grid: (1,0) -> 2, (1,1) -> 3.
        self.assertEqual(meta["variables"][0]["global_shard_indices"], [2, 3])
        self.assertNotIn("host_subgrid", meta)

    def test_metadata_dict_indices_follow_addressable_shard_order(self):
        """The index list follows addressable_shards, not the mesh order."""
        sync = rws.RaidenWorkerSync("rollout", bind_ip="1.2.3.4")
        sync.names = ["w"]
        dev0, dev1 = object(), object()
        indices_map = {
            dev0: (slice(4, 8), slice(0, 4)),
            dev1: (slice(4, 8), slice(4, 8)),
        }
        mock_sharding = SimpleNamespace(
            mesh=SimpleNamespace(axis_names=("x", "y"), shape={
                "x": 2,
                "y": 2
            }),
            spec=("x", "y"),
            shard_shape=lambda shape: (4, 4),
            devices_indices_map=lambda shape: indices_map,
        )
        sync.arrays = [
            SimpleNamespace(
                shape=(8, 8),
                dtype=SimpleNamespace(itemsize=4),
                sharding=mock_sharding,
                ndim=2,
                addressable_shards=[
                    SimpleNamespace(device=dev1),
                    SimpleNamespace(device=dev0),
                ],
            )
        ]
        sync._sync = SimpleNamespace(num_shards=2,
                                     local_port=12345,
                                     listener_port=23456)
        meta = sync.metadata_dict()
        self.assertEqual(meta["variables"][0]["global_shard_indices"], [3, 2])

    def test_metadata_dict_replicated_variable_repeats_index_zero(self):
        """Every local shard of a fully replicated variable holds slice 0."""
        sync = rws.RaidenWorkerSync("rollout", bind_ip="1.2.3.4")
        sync.names = ["w"]
        dev0, dev1 = object(), object()
        indices_map = {
            dev0: (slice(None), slice(None)),
            dev1: (slice(None), slice(None)),
        }
        mock_sharding = SimpleNamespace(
            mesh=SimpleNamespace(axis_names=("x", "y"), shape={
                "x": 1,
                "y": 2
            }),
            spec=(),
            shard_shape=lambda shape: shape,
            devices_indices_map=lambda shape: indices_map,
        )
        sync.arrays = [
            SimpleNamespace(
                shape=(8, 8),
                dtype=SimpleNamespace(itemsize=4),
                sharding=mock_sharding,
                ndim=2,
                addressable_shards=[
                    SimpleNamespace(device=dev0),
                    SimpleNamespace(device=dev1),
                ],
            )
        ]
        sync._sync = SimpleNamespace(num_shards=2,
                                     local_port=12345,
                                     listener_port=23456)
        meta = sync.metadata_dict()
        self.assertEqual(meta["variables"][0]["mesh_shape"], [1, 1])
        self.assertEqual(meta["variables"][0]["global_shard_indices"], [0, 0])

    def test_metadata_dict_rejects_a_num_shards_mismatch(self):
        sync = rws.RaidenWorkerSync("rollout", bind_ip="1.2.3.4")
        sync.names = ["w"]
        dev0 = object()
        mock_sharding = SimpleNamespace(
            mesh=SimpleNamespace(axis_names=("x", ), shape={"x": 1}),
            spec=(),
            shard_shape=lambda shape: shape,
            devices_indices_map=lambda shape: {dev0: (slice(None), )},
        )
        sync.arrays = [
            SimpleNamespace(
                shape=(8, ),
                dtype=SimpleNamespace(itemsize=4),
                sharding=mock_sharding,
                ndim=1,
                addressable_shards=[SimpleNamespace(device=dev0)],
            )
        ]
        sync._sync = SimpleNamespace(num_shards=2,
                                     local_port=12345,
                                     listener_port=23456)
        with self.assertRaisesRegex(RuntimeError,
                                    "1 addressable shard.*num_shards=2"):
            sync.metadata_dict()

    def test_metadata_dict_rejects_an_index_count_mismatch(self):
        sync = rws.RaidenWorkerSync("rollout", bind_ip="1.2.3.4")
        sync.names = ["w"]
        mock_sharding = SimpleNamespace(
            mesh=SimpleNamespace(axis_names=("x", ), shape={"x": 1}),
            spec=(),
            shard_shape=lambda shape: shape,
            devices_indices_map=lambda shape: {},
        )
        sync.arrays = [
            SimpleNamespace(
                shape=(8, ),
                dtype=SimpleNamespace(itemsize=4),
                sharding=mock_sharding,
                ndim=1,
                addressable_shards=[SimpleNamespace(device=object())],
            )
        ]
        sync._sync = SimpleNamespace(num_shards=1,
                                     local_port=12345,
                                     listener_port=23456)
        with unittest.mock.patch.object(sync,
                                        "_shard_devices",
                                        return_value=[]):
            with self.assertRaisesRegex(
                    RuntimeError,
                    "'w' publishes 0 global_shard_indices for 1 shards"):
                sync.metadata_dict()


class TestGlobalShardIndex(unittest.TestCase):

    def test_1d(self):
        index = rws._global_shard_index
        self.assertEqual(index("w", (slice(0, 2), ), (8, ), (4, )), 0)
        self.assertEqual(index("w", (slice(6, 8), ), (8, ), (4, )), 3)

    def test_2d_is_row_major(self):
        self.assertEqual(
            rws._global_shard_index("w", (slice(4, 8), slice(2, 4)), (8, 8),
                                    (2, 4)), 1 * 4 + 1)

    def test_replicated_dimension_is_coordinate_zero(self):
        index = rws._global_shard_index
        self.assertEqual(
            index("w", (slice(None), slice(4, 8)), (8, 8), (1, 2)), 1)
        self.assertEqual(
            index("w", (slice(4, 8), slice(None)), (8, 8), (2, 1)), 1)

    def test_rejects_misaligned_start(self):
        with self.assertRaisesRegex(ValueError, "'w'.*multiple of tile 2"):
            rws._global_shard_index("w", (slice(1, 3), ), (8, ), (4, ))

    def test_rejects_start_beyond_the_grid(self):
        with self.assertRaisesRegex(ValueError, "'w'.*below 2 tiles"):
            rws._global_shard_index("w", (slice(8, 12), ), (8, ), (2, ))

    def test_rejects_rank_mismatch(self):
        with self.assertRaisesRegex(ValueError, "same rank"):
            rws._global_shard_index("w", (slice(0, 4), ), (8, 8), (2, 1))


class TestTensorMetadataDict(unittest.TestCase):

    def test_without_real_sharding_leaves_indices_empty(self):
        arr = SimpleNamespace(shape=(8, ),
                              dtype=SimpleNamespace(itemsize=4),
                              sharding=None,
                              ndim=1)
        md = rws._tensor_metadata_dict("w", arr, 0, [object()])
        self.assertEqual(md["mesh_shape"], [1])
        self.assertEqual(md["global_shard_indices"], [])


class TestRaidenWorkerSyncH2D(unittest.TestCase):

    def test_h2d_calls_wait_for_transfer_completion_when_available(self):
        sync = rws.RaidenWorkerSync("rollout")
        mock_ws = unittest.mock.MagicMock()
        sync._sync = mock_ws
        sync.arrays = [SimpleNamespace()]

        with unittest.mock.patch("jax.block_until_ready"
                                 ) as mock_block, unittest.mock.patch.object(
                                     sync,
                                     "_wait_until_settled") as mock_settle:
            sync.h2d(uuid=42)
            mock_ws.wait_for_transfer_completion.assert_called_once_with(42)
            mock_ws.h2d.assert_not_called()
            mock_block.assert_called_once_with(sync.arrays)
            mock_settle.assert_not_called()

    def test_h2d_fallback_when_wait_for_transfer_completion_missing(self):
        sync = rws.RaidenWorkerSync("rollout")
        mock_ws = unittest.mock.MagicMock(
            spec=["h2d"])  # lacks wait_for_transfer_completion
        sync._sync = mock_ws
        sync.arrays = [SimpleNamespace()]

        with unittest.mock.patch("jax.block_until_ready"
                                 ) as mock_block, unittest.mock.patch.object(
                                     sync,
                                     "_wait_until_settled") as mock_settle:
            sync.h2d()
            mock_ws.h2d.assert_called_once()
            mock_block.assert_called_once_with(sync.arrays)
            mock_settle.assert_called_once()

    def test_h2d_fallback_does_not_settle_when_env_disabled(self):
        sync = rws.RaidenWorkerSync("rollout")
        mock_ws = unittest.mock.MagicMock(
            spec=["h2d"])  # lacks wait_for_transfer_completion
        sync._sync = mock_ws
        sync.arrays = [SimpleNamespace()]

        with unittest.mock.patch("jax.block_until_ready"
                                 ) as mock_block, unittest.mock.patch.object(
                                     rws.envs, "RAIDEN_H2D_SETTLE",
                                     False), unittest.mock.patch.object(
                                         sync,
                                         "_wait_until_settled") as mock_settle:
            sync.h2d()
            mock_ws.h2d.assert_called_once()
            mock_block.assert_called_once_with(sync.arrays)
            mock_settle.assert_not_called()

    def test_deferred_h2d_waits_for_transfer_completion_and_calls_h2d(self):
        sync = rws.RaidenWorkerSync("rollout", auto_h2d=False)
        mock_ws = unittest.mock.MagicMock()
        sync._sync = mock_ws
        sync.arrays = [SimpleNamespace()]

        with unittest.mock.patch("jax.block_until_ready"
                                 ) as mock_block, unittest.mock.patch.object(
                                     rws.envs, "RAIDEN_H2D_SETTLE",
                                     False), unittest.mock.patch.object(
                                         sync,
                                         "_wait_until_settled") as mock_settle:
            sync.h2d(uuid=42)
            mock_ws.wait_for_transfer_completion.assert_called_once_with(42)
            mock_ws.h2d.assert_called_once()
            mock_block.assert_called_once_with(sync.arrays)
            mock_settle.assert_not_called()

    def test_deferred_h2d_rejects_missing_or_non_positive_uuid(self):
        sync = rws.RaidenWorkerSync("rollout", auto_h2d=False)
        sync._sync = unittest.mock.MagicMock()
        sync.arrays = [SimpleNamespace()]

        for bad_uuid in (None, 0, -5):
            with self.assertRaises(ValueError):
                sync.h2d(uuid=bad_uuid)

    def test_parallel_h2h_env_defaults_auto_h2d_to_false(self):
        with unittest.mock.patch.dict("os.environ",
                                      {"WEIGHT_SYNC_PARALLEL_H2H": "1"}):
            sync = rws.RaidenWorkerSync("rollout")
            self.assertFalse(sync._auto_h2d)
            self.assertFalse(sync._effective_auto_h2d)


class TestRaidenWorkerSyncBindIp(unittest.TestCase):
    """bind() hands the native layer an explicit source-bind policy.

    With several data NICs and ENABLE_MULTI_NUMA off, the native default
    binds every outbound socket to NIC 0's IP; packets then leave NIC 1 with
    NIC 0's source address and VPC anti-spoofing drops them. "0.0.0.0" tells
    the native layer to skip the bind and let the kernel route per peer.
    """

    def _bind_and_capture_bind_ip(self, env: dict, nic_ips: list) -> object:
        mock_ws_cls = unittest.mock.MagicMock()
        mock_ws_lib = SimpleNamespace(WeightSynchronizer=mock_ws_cls)
        with unittest.mock.patch.dict("os.environ", env, clear=False), \
             unittest.mock.patch.object(rws, "_ws_lib", mock_ws_lib), \
             unittest.mock.patch.object(rws, "_resolve_data_nic_ips",
                                        return_value=nic_ips), \
             unittest.mock.patch.object(rws, "flatten_weights",
                                        return_value=(["w"], [object()])), \
             unittest.mock.patch.object(rws, "_filter_bindable",
                                        side_effect=lambda n, a: (n, a)):
            sync = rws.RaidenWorkerSync("rollout", bind_ip="10.11.0.5")
            sync.bind({"w": object()})
        mock_ws_cls.assert_called_once()
        return mock_ws_cls.call_args.kwargs["bind_ip"]

    def test_multi_nic_without_multi_numa_lets_kernel_route(self):
        bind_ip = self._bind_and_capture_bind_ip(
            {
                "ENABLE_MULTI_NUMA": "0",
                "TPU_RAIDEN_DATA_NICS": "eth0,eth1"
            }, ["10.11.0.5", "10.10.0.5"])
        self.assertEqual(bind_ip, "0.0.0.0")

    def test_multi_nic_with_multi_numa_keeps_native_binding(self):
        bind_ip = self._bind_and_capture_bind_ip(
            {
                "ENABLE_MULTI_NUMA": "1",
                "TPU_RAIDEN_DATA_NICS": "eth0,eth1"
            }, ["10.11.0.5", "10.10.0.5"])
        self.assertIsNone(bind_ip)

    def test_single_nic_keeps_native_binding(self):
        bind_ip = self._bind_and_capture_bind_ip(
            {
                "ENABLE_MULTI_NUMA": "0",
                "TPU_RAIDEN_DATA_NICS": ""
            }, ["10.11.0.5"])
        self.assertIsNone(bind_ip)


class TestRaidenWorkerSyncMultihostParallel(unittest.TestCase):

    def test_raiden_parallelism_env_override(self):
        with unittest.mock.patch.dict("os.environ",
                                      {"RAIDEN_PARALLELISM": "8"}):
            sync = rws.RaidenWorkerSync("rollout", parallelism=4)
            self.assertEqual(sync._parallelism, 8)

    def test_bind_logs_weight_footprint(self):
        sync = rws.RaidenWorkerSync("rollout")
        fake_arr = SimpleNamespace(
            nbytes=1024,
            addressable_shards=[
                SimpleNamespace(data=SimpleNamespace(nbytes=512))
            ],
        )
        with unittest.mock.patch.object(
                rws, "flatten_weights",
                return_value=(["w"], [fake_arr])), unittest.mock.patch.object(
                    rws, "_filter_bindable", side_effect=lambda n, a:
                    (n, a)), unittest.mock.patch.object(
                        rws,
                        "_ws_lib",
                        SimpleNamespace(
                            WeightSynchronizer=unittest.mock.MagicMock()),
                    ), unittest.mock.patch.object(rws.logger,
                                                  "info") as mock_info:
            sync.bind({"w": fake_arr})
            mock_info.assert_called_once()
            log_msg = mock_info.call_args[0][0]
            self.assertIn("binding %d weight arrays", log_msg)

    def test_bind_logs_weight_footprint_shards_without_data(self):
        """Addressable shards without a .data attribute (mock namespaces) shouldn't crash."""
        sync = rws.RaidenWorkerSync("rollout")
        fake_arr = SimpleNamespace(
            nbytes=1024,
            addressable_shards=[SimpleNamespace(device=object())],
        )
        with unittest.mock.patch.object(
                rws, "flatten_weights",
                return_value=(["w"], [fake_arr])), unittest.mock.patch.object(
                    rws, "_filter_bindable", side_effect=lambda n, a:
                    (n, a)), unittest.mock.patch.object(
                        rws,
                        "_ws_lib",
                        SimpleNamespace(
                            WeightSynchronizer=unittest.mock.MagicMock()),
                    ), unittest.mock.patch.object(rws.logger,
                                                  "info") as mock_info:
            sync.bind({"w": fake_arr})
            mock_info.assert_called_once()
            log_msg = mock_info.call_args[0][0]
            self.assertIn("binding %d weight arrays", log_msg)


def _fp4_from_nibbles(nibbles):
    """A float4_e2m1fn array holding exactly these 4-bit codes."""
    return jnp.asarray(
        np.asarray(nibbles, np.uint8).view(jnp.dtype(jnp.float4_e2m1fn)))


def _host_bytes(arr):
    """The raw bytes (4-bit codes for a 4-bit array) of a device array.

    Read on the host so no device op can rewrite them; value comparisons and
    abs-sums cannot see a sign flip such as 0xFF -> 0x7F.
    """
    raw = np.asarray(arr).view(np.uint8)
    if jnp.dtype(arr.dtype) == jnp.dtype(jnp.float4_e2m1fn):
        return raw & 0xF
    return raw


class _FourBitModel(nnx.Module):
    """Stand-in for a flax_nnx model with FP4 expert weights."""

    def __init__(self, experts, dense):
        self.experts = nnx.Param(experts)
        self.dense = nnx.Param(dense)


class TestFourBitWeights(unittest.TestCase):
    """4-bit leaves are bound as float8 byte views and written back after h2d."""

    def _fp4(self, seed: int, shape=(2, 4, 8)):
        values = jax.random.uniform(jax.random.key(seed),
                                    shape,
                                    minval=-6,
                                    maxval=6)
        return values.astype(jnp.float4_e2m1fn)

    def test_pack_unpack_round_trip(self):
        for arr in (self._fp4(0), jnp.arange(-8, 8,
                                             dtype=jnp.int4).reshape(2, 8)):
            packed = rws._pack_4bit(arr)
            self.assertEqual(packed.dtype, jnp.float8_e4m3fnuz)
            self.assertEqual(packed.shape,
                             (*arr.shape[:-1], arr.shape[-1] // 2))
            restored = rws._unpack_4bit(packed, arr.dtype, arr.shape)
            self.assertEqual(restored.dtype, arr.dtype)
            np.testing.assert_array_equal(np.asarray(restored, np.float32),
                                          np.asarray(arr, np.float32))

    def test_only_even_width_4bit_leaves_are_packable(self):
        self.assertTrue(rws._is_packable_4bit(self._fp4(0)))
        self.assertFalse(rws._is_packable_4bit(self._fp4(0, shape=(2, 3))))
        self.assertFalse(rws._is_packable_4bit(jnp.zeros((2, 4),
                                                         jnp.bfloat16)))
        self.assertFalse(
            rws._is_packable_4bit(jnp.zeros((2, 4), jnp.float8_e4m3fnuz)))

    def test_l1_norm_does_not_wrap_on_int4_minimum(self):
        # abs() in int4 maps -8 to -8; the digest must widen first.
        self.assertEqual(rws._l1_norm([jnp.full((4, ), -8, jnp.int4)]), 32.0)
        self.assertEqual(rws._l1_norm([jnp.arange(-8, 8, dtype=jnp.int4)]),
                         float(np.abs(np.arange(-8, 8)).sum()))

    def _bind(self, state, **kwargs):
        mock_ws_cls = unittest.mock.MagicMock()
        with unittest.mock.patch.object(rws, "_ws_lib",
                                        SimpleNamespace(WeightSynchronizer=mock_ws_cls)), \
             unittest.mock.patch.object(rws, "_resolve_data_nic_ips",
                                        return_value=["10.0.0.1"]), \
             unittest.mock.patch.object(rws, "_filter_bindable",
                                        side_effect=lambda n, a: (n, a)):
            sync = rws.RaidenWorkerSync("rollout",
                                        bind_ip="10.0.0.1",
                                        **kwargs)
            sync.bind(state)
        return sync, mock_ws_cls

    @staticmethod
    def _nnx_state(experts, dense):
        """The Param state a flax_nnx model hands to bind(), as in production."""
        return rws.extract_weight_state(None, _FourBitModel(experts, dense))

    @staticmethod
    def _name(sync, key):
        """The bound name of `key`, as `flatten_weights` spells it."""
        (name, ) = [n for n in sync.names if f"['{key}']" in n]
        return name

    def test_bind_packs_nnx_4bit_leaves_and_h2d_writes_them_back(self):
        old_fp4 = self._fp4(0)
        bf16 = jnp.ones((2, 4), jnp.bfloat16)
        state = self._nnx_state(old_fp4, bf16)
        self.assertIsInstance(state, nnx.State)
        sync, mock_ws_cls = self._bind(state)

        bound = mock_ws_cls.call_args.args[0]
        by_name = dict(zip(sync.names, bound))
        experts, dense = self._name(sync, "experts"), self._name(sync, "dense")
        self.assertEqual(by_name[experts].dtype, jnp.float8_e4m3fnuz)
        self.assertEqual(by_name[experts].shape, (2, 4, 4))
        self.assertIs(by_name[dense], bf16)

        # Simulate the transfer landing new trainer weights in the byte view.
        new_fp4 = self._fp4(1)
        sync.arrays[sync.names.index(experts)] = rws._pack_4bit(new_fp4)
        sync.h2d(uuid=1)

        restored = state["experts"].value
        self.assertEqual(restored.dtype, jnp.float4_e2m1fn)
        self.assertEqual(restored.shape, new_fp4.shape)
        np.testing.assert_array_equal(np.asarray(restored, np.float32),
                                      np.asarray(new_fp4, np.float32))
        self.assertIs(state["dense"].value, bf16)
        # What the runner's refresh_state_leaves() hands to model_fn.
        leaves = [
            getattr(leaf, "value", leaf)
            for leaf in jax.tree_util.tree_leaves(state)
        ]
        self.assertTrue(any(leaf is restored for leaf in leaves))

    def test_bind_writes_back_through_maxtext_base_wrapper(self):
        inner = self._nnx_state(self._fp4(0), jnp.ones((2, 4), jnp.bfloat16))
        state = rws.extract_weight_state({"model": inner},
                                         MaxTextForCausalLM())
        self.assertIs(state["base"], inner)
        sync, _ = self._bind(state)
        experts = self._name(sync, "experts")
        self.assertTrue(experts.startswith("['base']"))

        new_fp4 = self._fp4(1)
        sync.arrays[sync.names.index(experts)] = rws._pack_4bit(new_fp4)
        sync.h2d(uuid=1)

        np.testing.assert_array_equal(
            np.asarray(inner["experts"].value, np.float32),
            np.asarray(new_fp4, np.float32))

    def test_bind_writes_back_into_vllm_impl_params_dict(self):
        # MODEL_IMPL_TYPE=vllm: state is a flat {name: jax.Array} dict, and the
        # runner's state_leaves aliases the same dict.
        key = "model.layers.0.mlp.experts.w13_weight"
        bf16 = jnp.ones((2, 4), jnp.bfloat16)
        state = {key: self._fp4(0), "model.embed_tokens.weight": bf16}
        sync, mock_ws_cls = self._bind(state)
        bound = dict(zip(sync.names, mock_ws_cls.call_args.args[0]))
        self.assertEqual(bound[f"['{key}']"].dtype, jnp.float8_e4m3fnuz)

        new_fp4 = self._fp4(1)
        sync.arrays[sync.names.index(f"['{key}']")] = rws._pack_4bit(new_fp4)
        sync.h2d(uuid=1)

        self.assertEqual(state[key].dtype, jnp.float4_e2m1fn)
        np.testing.assert_array_equal(np.asarray(state[key], np.float32),
                                      np.asarray(new_fp4, np.float32))
        self.assertIs(state["model.embed_tokens.weight"], bf16)

    def test_bind_rejects_4bit_leaf_in_immutable_container(self):
        with self.assertRaisesRegex(RuntimeError, "immutable container"):
            self._bind({"experts": (self._fp4(0), )})

    def test_checksums_report_logical_4bit_values(self):
        fp4 = self._fp4(2)
        int4 = jnp.full((2, 4), -8, jnp.int4)
        sync, _ = self._bind({"experts": fp4, "int4": int4})
        sums = sync.checksums()
        self.assertEqual(sums["__element_count__"], fp4.size + int4.size)
        self.assertAlmostEqual(
            sums["__grand_total__"],
            float(np.abs(np.asarray(fp4, np.float32)).sum()) + 8.0 * int4.size,
            places=3)

    def test_settle_digest_converges_on_4bit_nan_bytes(self):
        """Runs the real h2d settle loop over a packed 4-bit leaf.

        An FP4 (+0.0, -0.0) pair packs into byte 0x80, the carrier's NaN, so a
        digest over the raw byte views would never compare equal to itself.
        A (-6.0, -6.0) pair packs into 0xFF, the float8_e4m3fn NaN that TPU
        relayouts canonicalized to 0x7F; it must land unchanged.
        """
        nibbles = np.tile(np.array([0x0, 0x8, 0xF, 0xF], np.uint8),
                          16).reshape(2, 4, 8)
        state = self._nnx_state(_fp4_from_nibbles(nibbles),
                                jnp.ones((2, 4), jnp.bfloat16))
        sync, _ = self._bind(state, auto_h2d=True)
        idx = sync.names.index(self._name(sync, "experts"))
        self.assertTrue(np.isnan(rws._l1_norm([sync.arrays[idx]])))

        def land():
            sync.arrays[idx] = rws._pack_4bit(_fp4_from_nibbles(nibbles))

        # No wait_for_transfer_completion: the fallback path that settles.
        sync._sync = unittest.mock.MagicMock(spec=["h2d"])
        sync._sync.h2d.side_effect = land
        clock = itertools.count(0.0, 1.0)
        fake_time = SimpleNamespace(time=lambda: next(clock),
                                    sleep=lambda _s: None)
        with unittest.mock.patch.object(rws.envs, "RAIDEN_H2D_SETTLE", True), \
             unittest.mock.patch.object(rws, "time", fake_time), \
             unittest.mock.patch.object(sync, "_digest",
                                        wraps=sync._digest) as digest, \
             unittest.mock.patch.object(rws, "_unpacked_abs_sum",
                                        wraps=rws._unpacked_abs_sum) as fused, \
             unittest.mock.patch.object(rws.logger, "warning") as warn:
            sync.h2d()

        sync._sync.h2d.assert_called_once()
        warn.assert_not_called()
        # One baseline read plus `stable_reads` unchanged reads.
        self.assertEqual(digest.call_count, 4)
        # Each read sums the 4-bit leaf in its logical dtype.
        self.assertEqual(fused.call_count, 4)
        self.assertEqual(fused.call_args.args[1:],
                         (jnp.dtype(jnp.float4_e2m1fn), (2, 4, 8)))
        np.testing.assert_array_equal(_host_bytes(state["experts"].value),
                                      nibbles)

    def test_pack_unpack_is_bit_exact_for_every_byte(self):
        """Every byte pattern survives `_pack_4bit` and `_unpack_4bit`.

        Compared as raw bytes on the host. (16, 32) and (128, 2048) needed a
        relayout when packed on TPU v7x, which turned float8_e4m3fn's 0xFF
        into 0x7F; (2, 4, 8) is the shape whose 0xFF bytes flipped on v6e.
        """
        mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("x", ))
        replicated = jax.sharding.NamedSharding(mesh,
                                                jax.sharding.PartitionSpec())
        for shape in ((2, 4, 8), (16, 32), (128, 2048)):
            # Descending, so even the smallest shape holds 0xFF; the larger
            # ones hold all 256 bytes.
            want = np.resize(np.arange(255, -1, -1, dtype=np.uint8),
                             (*shape[:-1], shape[-1] // 2))
            nibbles = np.stack([want & 0xF, want >> 4], -1).reshape(shape)
            fp4 = _fp4_from_nibbles(nibbles)
            for path, arr in (("plain", fp4), ("named",
                                               jax.device_put(fp4,
                                                              replicated))):
                with self.subTest(shape=shape, path=path):
                    packed = rws._pack_4bit(arr)
                    self.assertEqual(packed.dtype, rws._FOUR_BIT_CARRIER_DTYPE)
                    np.testing.assert_array_equal(_host_bytes(packed), want)
                    np.testing.assert_array_equal(
                        _host_bytes(rws._unpack_4bit(packed, fp4.dtype,
                                                     shape)), nibbles)
            with self.subTest(shape=shape, path="unpack"):
                landed = jnp.asarray(
                    want.view(jnp.dtype(rws._FOUR_BIT_CARRIER_DTYPE)))
                np.testing.assert_array_equal(
                    _host_bytes(rws._unpack_4bit(landed, fp4.dtype, shape)),
                    nibbles)

    def test_bind_without_4bit_leaves_is_unchanged(self):
        bf16 = jnp.ones((2, 4), jnp.bfloat16)
        state = rws.extract_weight_state(
            None, _FourBitModel(jnp.zeros((2, 4), jnp.bfloat16), bf16))
        sync, mock_ws_cls = self._bind(state)
        self.assertEqual(sync._packed_4bit, [])
        bound = dict(zip(sync.names, mock_ws_cls.call_args.args[0]))
        self.assertIs(bound[self._name(sync, "dense")], bf16)

    def test_packed_bytes_survive_layout_changing_copies(self):
        """The carrier keeps every byte through copies that change layout.

        Packing alone may or may not need a relayout, depending on the chip,
        shape and jit; these ops do on TPU v7x, where they turned
        float8_e4m3fn's NaN byte 0xFF into 0x7F. Compared on the host.
        """
        reshape = jax.jit(lambda x: x.reshape(-1))
        drop_first = jax.jit(lambda x: x[..., 1:])
        for shape in ((16, 32), (64, 512)):
            # Every row of bytes starts at 0xFF.
            want = np.resize(np.arange(255, -1, -1, dtype=np.uint8),
                             (*shape[:-1], shape[-1] // 2))
            nibbles = np.stack([want & 0xF, want >> 4], -1).reshape(shape)
            packed = rws._pack_4bit(_fp4_from_nibbles(nibbles))
            twice = jnp.concatenate([packed, packed], axis=-1)
            for op, got, expected in (
                ("jit reshape", reshape(packed), want.reshape(-1)),
                ("jit slice", drop_first(packed), want[..., 1:]),
                ("concatenate", twice, np.concatenate([want, want], -1)),
            ):
                with self.subTest(shape=shape, op=op):
                    np.testing.assert_array_equal(_host_bytes(got), expected)
            with self.subTest(shape=shape, op="unpack after concatenate"):
                np.testing.assert_array_equal(
                    _host_bytes(
                        rws._unpack_4bit(twice, jnp.dtype(jnp.float4_e2m1fn),
                                         (*shape[:-1], 2 * shape[-1]))),
                    np.concatenate([nibbles, nibbles], -1))

    def _nan_byte_fp4(self):
        # Each row repeats one value pair, first element in the low nibble:
        # (+6,-6) packs to 0xF7, (+0,-0) to 0x80 (the carrier's only NaN),
        # (-6,-6) to 0xFF (finite in float8_e4m3fnuz) and (0.5,-1.5) to 0xB1.
        pairs = [(0x7, 0xF), (0x0, 0x8), (0xF, 0xF), (0x1, 0xB)]
        return _fp4_from_nibbles([list(p) * 4 for p in pairs])

    def test_checksums_and_digest_match_logical_arrays(self):
        nan_bytes = self._nan_byte_fp4()
        fp4 = self._fp4(3)
        int4 = jnp.arange(-8, 8, dtype=jnp.int4).reshape(2, 8)
        bf16 = jnp.linspace(-2, 2, 8, dtype=jnp.bfloat16).reshape(2, 4)
        state = {"a": nan_bytes, "b": fp4, "c": int4, "d": bf16}
        sync, _ = self._bind(state)
        self.assertEqual(len(sync._packed_4bit), 3)
        packed = np.asarray(sync.arrays[sync.names.index("['a']")], np.float32)
        np.testing.assert_array_equal(
            np.isnan(packed).all(axis=1), [False, True, False, False])

        logical = [state[name[2:-2]] for name in sync.names]
        sums = sync.checksums(sample=len(sync.names))
        for name, arr in zip(sync.names, logical):
            self.assertEqual(sums[name], rws._l1_norm([arr]))
        self.assertEqual(sums["__grand_total__"], rws._l1_norm(logical))
        self.assertFalse(np.isnan(sums["__grand_total__"]))
        self.assertEqual(sums["__tensor_count__"], 4)
        self.assertEqual(sums["__element_count__"],
                         sum(a.size for a in logical))
        self.assertEqual(sync._digest(), rws._l1_norm(logical))
        self.assertEqual(sums["['a']"], 6.0 * 8 * 2 + 2.0 * 4)

    def test_checksums_unpack_inside_one_jitted_reduction_per_leaf(self):
        state = {
            "a": self._fp4(4),
            "b": self._nan_byte_fp4(),
            "c": self._fp4(5)
        }
        sync, _ = self._bind(state)
        eager_unpacks = []
        real_unpack = rws._unpack_4bit

        def spy_unpack(packed, dtype, shape):
            if not isinstance(packed, jax.core.Tracer):
                eager_unpacks.append(shape)
            return real_unpack(packed, dtype, shape)

        with unittest.mock.patch.object(rws, "_unpack_4bit", spy_unpack), \
             unittest.mock.patch.object(rws, "_unpacked_abs_sum",
                                        wraps=rws._unpacked_abs_sum) as fused:
            sums = sync._abs_sums()
            sync.checksums()
        # Unpacking only ever happens while tracing the fused reduction, so
        # no unpacked copy is created outside a kernel.
        self.assertEqual(eager_unpacks, [])
        self.assertEqual(fused.call_count, 2 * 3)
        self.assertTrue(all(s.shape == () for s in sums))

    def _mesh(self):
        if jax.device_count() < 8:
            self.skipTest(
                "needs 8 devices "
                "(XLA_FLAGS=--xla_force_host_platform_device_count=8)")
        return jax.sharding.Mesh(np.array(jax.devices()[:8]), ("x", ))

    def test_packability_uses_the_local_shard_width(self):
        mesh = self._mesh()
        sharding = jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec(None, "x"))
        narrow = jax.device_put(self._fp4(6, shape=(2, 8)), sharding)
        wide = jax.device_put(self._fp4(7, shape=(2, 16)), sharding)
        # Global widths are both even; only `wide` has even per-device shards.
        self.assertFalse(rws._is_packable_4bit(narrow))
        self.assertTrue(rws._is_packable_4bit(wide))

        state = {"narrow": narrow, "wide": wide}
        with unittest.mock.patch.object(rws.logger, "warning") as warn:
            sync, _ = self._bind(state)
        warn.assert_called_once()
        self.assertIn("['narrow']", warn.call_args.args)
        self.assertEqual([idx for idx, *_ in sync._packed_4bit],
                         [sync.names.index("['wide']")])

        packed = sync.arrays[sync.names.index("['wide']")]
        self.assertIs(sync.arrays[sync.names.index("['narrow']")], narrow)
        self.assertEqual(packed.dtype, jnp.float8_e4m3fnuz)
        self.assertEqual(packed.shape, (2, 8))
        self.assertEqual(packed.sharding, sharding)
        # Every device keeps its own bytes: its packed shard unpacks to the
        # 4-bit shard it held before.
        before = {s.device: s for s in wide.addressable_shards}
        for shard in packed.addressable_shards:
            self.assertEqual(shard.data.shape, (2, 1))
            orig = before[shard.device]
            self.assertEqual(shard.index[-1].start * 2, orig.index[-1].start)
            np.testing.assert_array_equal(
                np.asarray(rws._unpack_4bit(shard.data, wide.dtype, (2, 2)),
                           np.float32), np.asarray(orig.data, np.float32))

        sums = sync.checksums(sample=2)
        self.assertEqual(sums["['wide']"], rws._l1_norm([wide]))
        self.assertEqual(sums["__grand_total__"], rws._l1_norm([narrow, wide]))


class TestRaidenWorkerSyncDelta(unittest.TestCase):

    def test_param_key_normalizes_weight_paths(self):
        cases = [
            ("['model']['layers_0']['w'].value", "layers.0.w"),
            (
                "['base']['decoder']['layers_0']['moe']['wi_0']['kernel']",
                "decoder.layers.0.moe.wi.0.kernel",
            ),
            ("['base']['']['w']", "w"),
            ("['base']['model']['value']", ""),
            (
                "decoder.layers.0.moe.wi.0.kernel",
                "decoder.layers.0.moe.wi.0.kernel",
            ),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(rws._param_key(raw), expected)
                # Idempotent on canonical output.
                self.assertEqual(rws._param_key(expected), expected)

    def test_bind_without_delta_layers_omits_delta_kwarg(self):
        for delta_layers in (None, {}):
            with self.subTest(delta_layers=delta_layers):
                mock_ws_cls = unittest.mock.MagicMock()
                mock_ws_lib = SimpleNamespace(WeightSynchronizer=mock_ws_cls)
                with unittest.mock.patch.object(
                        rws, "_ws_lib",
                        mock_ws_lib), unittest.mock.patch.object(
                            rws,
                            "flatten_weights",
                            return_value=(["w"],
                                          [object()
                                           ])), unittest.mock.patch.object(
                                               rws,
                                               "_filter_bindable",
                                               side_effect=lambda n, a:
                                               (n, a)):
                    sync = rws.RaidenWorkerSync(
                        "rollout",
                        bind_ip="1.2.3.4",
                        delta_layers=delta_layers,
                    )
                    sync.bind({"w": object()})
                mock_ws_cls.assert_called_once()
                self.assertNotIn("delta_layers", mock_ws_cls.call_args.kwargs)

    def test_native_delta_layers_maps_names_to_indices_and_copies_defensively(
            self):
        caller_shards = [4, 8]
        caller_delta = {
            "w_moe": {
                "capacity": 64,
                "trainer_shards": caller_shards,
            },
            "w_tuple": {
                "capacity": np.int64(32),
                "trainer_shards": (np.int32(2), 4),
            },
        }
        sync = rws.RaidenWorkerSync("rollout", delta_layers=caller_delta)
        caller_shards.append(999)
        caller_delta["w_moe"]["capacity"] = 999
        sync.names = ["w_dense", "w_moe", "w_tuple"]
        self.assertEqual(
            sync._native_delta_layers(),
            {
                1: {
                    "patch_capacity": 64,
                    "sender_shards": [4, 8],
                },
                2: {
                    "patch_capacity": 32,
                    "sender_shards": [2, 4],
                },
            },
        )

    def test_native_delta_layers_validates_specs_and_rejects_bools(self):
        # Boundary valid values succeed.
        valid = rws.RaidenWorkerSync(
            "rollout",
            delta_layers={
                "w_min": {
                    "capacity": 1,
                    "trainer_shards": (1, ),
                },
                "w_max": {
                    "capacity": (1 << 32) - 1,
                    "trainer_shards": [(1 << 63) - 1],
                },
            },
        )
        valid.names = ["w_min", "w_max"]
        self.assertEqual(
            valid._native_delta_layers(),
            {
                0: {
                    "patch_capacity": 1,
                    "sender_shards": [1],
                },
                1: {
                    "patch_capacity": (1 << 32) - 1,
                    "sender_shards": [(1 << 63) - 1],
                },
            },
        )

        invalid_delta_layers = [
            [("w", {
                "capacity": 4,
                "trainer_shards": [1]
            })],
            {
                "": {
                    "capacity": 4,
                    "trainer_shards": [1]
                }
            },
            {
                123: {
                    "capacity": 4,
                    "trainer_shards": [1]
                }
            },
            {
                "w": "not_a_mapping"
            },
            {
                "w": {
                    "capacity": 4
                }
            },
            {
                "w": {
                    "trainer_shards": [1]
                }
            },
            {
                "w": {
                    "capacity": 4,
                    "trainer_shards": [1],
                    "extra": 2
                }
            },
            {
                "w": {
                    "capacity": True,
                    "trainer_shards": [1]
                }
            },
            {
                "w": {
                    "capacity": False,
                    "trainer_shards": [1]
                }
            },
            {
                "w": {
                    "capacity": np.bool_(True),
                    "trainer_shards": [1]
                }
            },
            {
                "w": {
                    "capacity": 0,
                    "trainer_shards": [1]
                }
            },
            {
                "w": {
                    "capacity": -1,
                    "trainer_shards": [1]
                }
            },
            {
                "w": {
                    "capacity": 1 << 32,
                    "trainer_shards": [1]
                }
            },
            {
                "w": {
                    "capacity": 1.5,
                    "trainer_shards": [1]
                }
            },
            {
                "w": {
                    "capacity": "64",
                    "trainer_shards": [1]
                }
            },
            {
                "w": {
                    "capacity": 4,
                    "trainer_shards": "4"
                }
            },
            {
                "w": {
                    "capacity": 4,
                    "trainer_shards": b"4"
                }
            },
            {
                "w": {
                    "capacity": 4,
                    "trainer_shards": 4
                }
            },
            {
                "w": {
                    "capacity": 4,
                    "trainer_shards": []
                }
            },
            {
                "w": {
                    "capacity": 4,
                    "trainer_shards": [True]
                }
            },
            {
                "w": {
                    "capacity": 4,
                    "trainer_shards": [False]
                }
            },
            {
                "w": {
                    "capacity": 4,
                    "trainer_shards": [np.bool_(True)]
                }
            },
            {
                "w": {
                    "capacity": 4,
                    "trainer_shards": [0]
                }
            },
            {
                "w": {
                    "capacity": 4,
                    "trainer_shards": [-2]
                }
            },
            {
                "w": {
                    "capacity": 4,
                    "trainer_shards": [1 << 63]
                }
            },
            {
                "w": {
                    "capacity": 4,
                    "trainer_shards": [2.0]
                }
            },
        ]
        for bad in invalid_delta_layers:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    rws.RaidenWorkerSync("rollout", delta_layers=bad)

        # Direct mutation of _delta_layers is still rejected by _native_delta_layers().
        mutated = rws.RaidenWorkerSync("rollout")
        mutated.names = ["w"]
        mutated._delta_layers = {
            "w": {
                "capacity": True,
                "trainer_shards": [1]
            }
        }
        with self.assertRaises(ValueError):
            mutated._native_delta_layers()

    def test_native_delta_layers_rejects_unbound_weight(self):
        sync = rws.RaidenWorkerSync(
            "rollout",
            delta_layers={
                "missing_weight": {
                    "capacity": 64,
                    "trainer_shards": [4],
                }
            },
        )
        sync.names = ["w_dense"]
        with self.assertRaisesRegex(RuntimeError, "missing_weight"):
            sync._native_delta_layers()

    def test_bind_passes_native_delta_layers_to_synchronizer(self):
        mock_ws_cls = unittest.mock.MagicMock()
        mock_ws_lib = SimpleNamespace(WeightSynchronizer=mock_ws_cls)
        with unittest.mock.patch.object(
                rws, "_ws_lib", mock_ws_lib), unittest.mock.patch.object(
                    rws,
                    "flatten_weights",
                    return_value=(["w_dense", "w_moe"], [
                        object(), object()
                    ])), unittest.mock.patch.object(rws,
                                                    "_filter_bindable",
                                                    side_effect=lambda n, a:
                                                    (n, a)):
            sync = rws.RaidenWorkerSync(
                "rollout",
                bind_ip="1.2.3.4",
                delta_layers={
                    "w_moe": {
                        "capacity": 128,
                        "trainer_shards": [2, 4, 1],
                    }
                },
            )
            sync.bind({"w_dense": object(), "w_moe": object()})
        mock_ws_cls.assert_called_once()
        self.assertEqual(
            mock_ws_cls.call_args.kwargs["delta_layers"],
            {1: {
                "patch_capacity": 128,
                "sender_shards": [2, 4, 1],
            }},
        )
        # _delta_layers stays intact for tpu_worker rebind validation.
        self.assertEqual(
            sync._delta_layers,
            {"w_moe": {
                "capacity": 128,
                "trainer_shards": [2, 4, 1],
            }},
        )

    def test_native_delta_layers_rejects_ambiguous_and_duplicate_keys(self):
        sync = rws.RaidenWorkerSync(
            "rollout",
            delta_layers={"w": {
                "capacity": 16,
                "trainer_shards": [1],
            }},
        )
        sync.names = ["['base']['w']", "['model']['w']"]
        with self.assertRaisesRegex(RuntimeError, "multiple bound weights"):
            sync._native_delta_layers()

        dup_sync = rws.RaidenWorkerSync(
            "rollout",
            delta_layers={
                "['base']['w']": {
                    "capacity": 16,
                    "trainer_shards": [1],
                },
                "w": {
                    "capacity": 16,
                    "trainer_shards": [1],
                },
            },
        )
        dup_sync.names = ["['base']['w']"]
        with self.assertRaisesRegex(RuntimeError, "duplicate entries"):
            dup_sync._native_delta_layers()

    def test_validate_rebind_delta_layers_equivalence_and_mismatches(self):
        raw = "['base']['decoder']['layers_0']['moe']['wi']"
        canonical = "decoder.layers.0.moe.wi"
        sync = rws.RaidenWorkerSync(
            "rollout",
            delta_layers={raw: {
                "capacity": 64,
                "trainer_shards": [4, 8],
            }},
        )
        sync.names = ["['base']['dense']", raw]

        # Canonical key + tuple shards resolves to the same bound layer/spec.
        sync.validate_rebind_delta_layers(
            {canonical: {
                "capacity": 64,
                "trainer_shards": (4, 8),
            }}, )
        # Exact key + list shards matches.
        sync.validate_rebind_delta_layers(
            {raw: {
                "capacity": 64,
                "trainer_shards": [4, 8],
            }}, )

        # Turning delta off or changing capacity/shards/weights fails loudly.
        for mismatched in (
            {},
            {
                canonical: {
                    "capacity": 128,
                    "trainer_shards": [4, 8]
                }
            },
            {
                canonical: {
                    "capacity": 64,
                    "trainer_shards": [8, 4]
                }
            },
            {
                "unbound.weight": {
                    "capacity": 64,
                    "trainer_shards": [4, 8]
                }
            },
        ):
            with self.subTest(mismatched=mismatched):
                with self.assertRaisesRegex(RuntimeError, "delta_layers"):
                    sync.validate_rebind_delta_layers(mismatched)

        # Invalid spec raises ValueError.
        with self.assertRaises(ValueError):
            sync.validate_rebind_delta_layers(
                {canonical: {
                    "capacity": True,
                    "trainer_shards": [4, 8]
                }})

        # Existing delta-OFF sync accepts empty dict and rejects non-empty.
        off_sync = rws.RaidenWorkerSync("rollout")
        off_sync.names = [raw]
        off_sync.validate_rebind_delta_layers({})
        with self.assertRaisesRegex(RuntimeError, "delta_layers"):
            off_sync.validate_rebind_delta_layers(
                {canonical: {
                    "capacity": 64,
                    "trainer_shards": [4, 8]
                }})

    def test_metadata_dict_appends_patch_variables(self):
        sync = rws.RaidenWorkerSync(
            "rollout",
            bind_ip="1.2.3.4",
            delta_layers={
                "w_moe": {
                    "capacity": 64,
                    "trainer_shards": [4, 4],
                }
            },
        )
        dev0, dev1 = object(), object()
        mesh = SimpleNamespace(axis_names=("x", "y"), shape={"x": 2, "y": 2})
        moe_sharding = SimpleNamespace(
            mesh=mesh,
            spec=("x", "y"),
            shard_shape=lambda shape: (4, 8),
            devices_indices_map=lambda shape: {
                dev0: (slice(4, 8), slice(0, 8)),
                dev1: (slice(4, 8), slice(8, 16)),
            },
        )
        dense_sharding = SimpleNamespace(
            mesh=mesh,
            spec=(),
            shard_shape=lambda shape: shape,
            devices_indices_map=lambda shape: {
                dev0: (slice(None), ),
                dev1: (slice(None), ),
            },
        )
        sync.names = ["w_moe", "w_dense"]
        sync.arrays = [
            SimpleNamespace(
                shape=(8, 16),
                dtype=SimpleNamespace(itemsize=1),
                sharding=moe_sharding,
                ndim=2,
                addressable_shards=[
                    SimpleNamespace(device=dev0),
                    SimpleNamespace(device=dev1),
                ],
            ),
            SimpleNamespace(
                shape=(8, ),
                dtype=SimpleNamespace(itemsize=4),
                sharding=dense_sharding,
                ndim=1,
                addressable_shards=[
                    SimpleNamespace(device=dev0),
                    SimpleNamespace(device=dev1),
                ],
            ),
        ]
        sync._sync = SimpleNamespace(
            num_shards=2,
            local_port=12345,
            listener_port=23456,
            delta_patch_layers=lambda: [{
                "patch_layer_idx": 2,
                "weight_layer_idx": 0,
                "patch_capacity": 64,
                "segment_words": 81,
                "segments_per_shard": [4, 4],
            }],
        )
        meta = sync.metadata_dict()
        self.assertEqual(len(meta["variables"]), 3)
        patch_var = meta["variables"][2]
        self.assertEqual(
            patch_var,
            {
                "name": "w_moe" + rws.DELTA_PATCH_SUFFIX,
                "shape": [4, 4, 81],
                "mesh_shape": [2, 2, 1],
                "layout": [2, 1, 0],
                "item_size": 4,
                "layer_idx": 2,
                "sharding_spec": ["x", "y", ""],
                "global_shard_indices": [2, 3],
            },
        )

    def test_metadata_dict_patch_variable_preserves_empty_sharding_spec(self):
        sync = rws.RaidenWorkerSync(
            "rollout",
            bind_ip="1.2.3.4",
            delta_layers={
                "w_rep": {
                    "capacity": 32,
                    "trainer_shards": [2, 2],
                }
            },
        )
        dev0 = object()
        mesh = SimpleNamespace(axis_names=("x", ), shape={"x": 1})
        rep_sharding = SimpleNamespace(
            mesh=mesh,
            spec=(),
            shard_shape=lambda shape: shape,
            devices_indices_map=lambda shape: {
                dev0: (slice(None), slice(None)),
            },
        )
        sync.names = ["w_rep"]
        sync.arrays = [
            SimpleNamespace(
                shape=(8, 8),
                dtype=SimpleNamespace(itemsize=1),
                sharding=rep_sharding,
                ndim=2,
                addressable_shards=[SimpleNamespace(device=dev0)],
            )
        ]
        sync._sync = SimpleNamespace(
            num_shards=1,
            local_port=12345,
            listener_port=23456,
            delta_patch_layers=lambda: [{
                "patch_layer_idx": 1,
                "weight_layer_idx": 0,
                "patch_capacity": 32,
                "segment_words": 49,
                "segments_per_shard": [4],
            }],
        )
        meta = sync.metadata_dict()
        self.assertEqual(len(meta["variables"]), 2)
        self.assertEqual(meta["variables"][1]["sharding_spec"], ["", "", ""])
        self.assertEqual(meta["variables"][1]["mesh_shape"], [1, 1, 1])
        self.assertEqual(meta["variables"][1]["shape"], [2, 2, 49])
        self.assertEqual(meta["variables"][1]["global_shard_indices"], [0])

        # Direct call with an empty sharding_spec keeps it empty.
        empty_spec_var = dict(meta["variables"][0], sharding_spec=[])
        patches = sync._patch_variables([empty_spec_var])
        self.assertEqual(len(patches), 1)
        self.assertEqual(patches[0]["sharding_spec"], [])

    def test_delta_layers_matches_canonical_keys_against_bracketed_names(self):
        canonical = "decoder.layers.0.moe_block.wi"
        raw = "['base']['decoder']['layers_0']['moe_block']['wi']"
        sync = rws.RaidenWorkerSync(
            "rollout",
            bind_ip="1.2.3.4",
            delta_layers={
                canonical: {
                    "capacity": 64,
                    "trainer_shards": [2, 2],
                }
            },
        )
        sync.names = [raw]
        self.assertEqual(
            sync._native_delta_layers(),
            {0: {
                "patch_capacity": 64,
                "sender_shards": [2, 2],
            }},
        )
        sync._sync = SimpleNamespace(
            delta_patch_layers=lambda: [{
                "patch_layer_idx": 1,
                "weight_layer_idx": 0,
                "patch_capacity": 64,
                "segment_words": 81,
                "segments_per_shard": [4],
            }], )
        patches = sync._patch_variables([{
            "name": raw,
            "shape": [8, 8],
            "mesh_shape": [1, 1],
            "sharding_spec": ["", ""],
            "global_shard_indices": [0],
        }])
        self.assertEqual(len(patches), 1)
        self.assertEqual(patches[0]["name"], raw + rws.DELTA_PATCH_SUFFIX)
        self.assertEqual(patches[0]["shape"], [2, 2, 81])

        # Also pairs canonical key against a `.value`-suffixed nnx leaf name.
        val_raw = "['model']['layers_0']['w'].value"
        val_sync = rws.RaidenWorkerSync(
            "rollout",
            delta_layers={
                "layers.0.w": {
                    "capacity": 32,
                    "trainer_shards": [2],
                }
            },
        )
        val_sync.names = [val_raw]
        self.assertEqual(
            val_sync._native_delta_layers(),
            {0: {
                "patch_capacity": 32,
                "sender_shards": [2],
            }},
        )
        val_sync._sync = SimpleNamespace(
            delta_patch_layers=lambda: [{
                "patch_layer_idx": 1,
                "weight_layer_idx": 0,
                "patch_capacity": 32,
                "segment_words": 49,
                "segments_per_shard": [2],
            }], )
        val_patches = val_sync._patch_variables([{
            "name": val_raw,
            "shape": [8],
            "mesh_shape": [2],
            "sharding_spec": ["x"],
            "global_shard_indices": [0],
        }])
        self.assertEqual(val_patches[0]["name"],
                         val_raw + rws.DELTA_PATCH_SUFFIX)
        self.assertEqual(val_patches[0]["shape"], [2, 49])

    def test_weight_mesh_shapes_handles_4bit_and_canonical_collisions(self):
        self.assertEqual(rws.weight_mesh_shapes(None), {})

        class _FakeDev:

            def __init__(self, platform):
                self.platform = platform

        tpu_dev = _FakeDev("tpu")
        cpu_dev = _FakeDev("cpu")

        def _fake_arr(shape, dtype, mesh_shape=None, dev=tpu_dev):
            sharding = (SimpleNamespace(
                shard_shape=lambda s: tuple(g // m for g, m in zip(
                    s, mesh_shape))) if mesh_shape is not None else None)
            return SimpleNamespace(
                shape=shape,
                dtype=dtype,
                ndim=len(shape),
                sharding=sharding,
                devices=lambda: {dev},
            )

        state = {
            "base": {
                "w_bf16":
                _fake_arr((8, 16), jnp.dtype(jnp.bfloat16), (2, 4)),
                "w_int4":
                _fake_arr((8, 16), jnp.dtype(jnp.int4), (2, 2)),
                "w_int4_odd":
                _fake_arr((8, 6), jnp.dtype(jnp.int4), (1, 2)),
                "w_unsharded":
                _fake_arr((4, 4), jnp.dtype(jnp.float32), None),
                "w_bad_shard":
                SimpleNamespace(
                    shape=(8, 16),
                    dtype=jnp.dtype(jnp.float32),
                    ndim=2,
                    sharding=SimpleNamespace(shard_shape=lambda s: (3, 0)),
                    devices=lambda: {tpu_dev},
                ),
                "value":
                _fake_arr((4, 4), jnp.dtype(jnp.float32), (1, 1)),
                "w_cpu":
                _fake_arr((4, 4), jnp.dtype(jnp.float32), (1, 1), cpu_dev),
                "cache": {
                    "k": _fake_arr((4, 8), jnp.dtype(jnp.float32), (1, 1)),
                },
            }
        }
        with unittest.mock.patch.object(rws, "_pack_4bit") as mock_pack:
            shapes = rws.weight_mesh_shapes(state)
        mock_pack.assert_not_called()
        self.assertEqual(
            shapes,
            {
                "w_bf16": [2, 4],
                "w_int4": [2, 2],
                "w_unsharded": [1, 1],
                "w_bad_shard": [1, 1],
            },
        )

        # Identical mesh shape collision warns and keeps the shared shape.
        same_collision = {
            "base": {
                "w": _fake_arr((8, 8), jnp.dtype(jnp.float32), (2, 2))
            },
            "model": {
                "w": _fake_arr((8, 8), jnp.dtype(jnp.float32), (2, 2))
            },
        }
        with unittest.mock.patch.object(rws.logger, "warning") as warn:
            self.assertEqual(rws.weight_mesh_shapes(same_collision),
                             {"w": [2, 2]})
        warn.assert_called_once()

        # Conflicting mesh shape collision raises RuntimeError.
        conflict_collision = {
            "base": {
                "w": _fake_arr((8, 8), jnp.dtype(jnp.float32), (2, 4))
            },
            "model": {
                "w": _fake_arr((8, 8), jnp.dtype(jnp.float32), (4, 2))
            },
        }
        with self.assertRaisesRegex(RuntimeError, "ambiguous"):
            rws.weight_mesh_shapes(conflict_collision)

    def test_round_metrics_extracts_known_finite_floats_and_handles_missing(
            self):
        sync = rws.RaidenWorkerSync("rollout")
        self.assertEqual(sync.round_metrics(), {})

        sync._sync = SimpleNamespace(
            get_metrics=lambda: {
                "last_h2h_recv_span_ms": 120.5,
                "last_h2d_active_ms": 34.25,
                "last_h2d_span_ms": 110.0,
                "last_h2d_work_ms": 48.0,
                "last_h2d_time_ms": 5.5,
                "last_delta_validate_ms": 1.25,
                "last_delta_apply_ms": 9.75,
                "last_delta_h2d_ms": 4.0,
                "last_d2h_time_ms": 999.0,  # ignored
                "bad_bool": True,
            })
        self.assertEqual(
            sync.round_metrics(),
            {
                "h2h_recv_span_ms": 120.5,
                "h2d_active_ms": 34.25,
                "h2d_span_ms": 110.0,
                "h2d_work_ms": 48.0,
                "h2d_tail_ms": 5.5,
                "delta_validate_ms": 1.25,
                "delta_apply_ms": 9.75,
                "delta_h2d_ms": 4.0,
            },
        )

        # Partial, non-finite, bool, and complex values are filtered cleanly.
        sync._sync = SimpleNamespace(
            get_metrics=lambda: {
                "last_h2d_time_ms": np.float32(2.0),
                "last_h2d_active_ms": float("nan"),
                "last_h2d_span_ms": float("inf"),
                "last_h2d_work_ms": True,
                "last_delta_apply_ms": np.bool_(True),
                "last_delta_h2d_ms": complex(1.0, 2.0),
            })
        self.assertEqual(sync.round_metrics(), {"h2d_tail_ms": 2.0})

        # Non-mapping return or errors degrade gracefully to empty dict.
        sync._sync = SimpleNamespace(get_metrics=lambda: ["not", "a", "dict"])
        self.assertEqual(sync.round_metrics(), {})

        def _boom():
            raise RuntimeError("metrics unavailable")

        sync._sync = SimpleNamespace(get_metrics=_boom)
        self.assertEqual(sync.round_metrics(), {})


if __name__ == "__main__":
    unittest.main()
