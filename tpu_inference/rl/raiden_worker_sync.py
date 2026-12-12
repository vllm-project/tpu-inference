# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project
"""Binds a TPUWorker's live model weights to the Raiden transport, in-process.

Runs inside the EngineCore subprocess where the live TPU arrays live; only
plain-data metadata (`RaidenWorkerSync.metadata_dict`) crosses the
`collective_rpc` boundary back to `RLVllmSampler` (in Tunix).

Duplicates (rather than imports) tunix's
`raiden_synchronizer.RaidenSynchronizer` binding mechanics, since
`tpu-inference` has no Tunix dependency. Keep the two in sync by hand;
tunix's `weight_sync.dict_to_metadata` defines the metadata shape.
"""

from __future__ import annotations

import collections.abc
import functools
import math
import os
import re
import socket
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from tpu_inference import envs
from tpu_inference.logger import init_logger

logger = init_logger(__name__)

_ws_lib: Any = None
_RAIDEN_IMPORT_ERROR: Optional[Exception] = None

try:
    from tpu_sync.api.jax import \
        weight_synchronizer as _ws_lib  # pylint: disable=g-import-not-at-top
except ImportError as exc:
    _RAIDEN_IMPORT_ERROR = exc


def is_parallel_h2h_enabled() -> bool:
    """Returns True if WEIGHT_SYNC_PARALLEL_H2H is enabled in the environment."""
    return os.environ.get("WEIGHT_SYNC_PARALLEL_H2H",
                          "").strip().lower() in ("1", "true")


def local_ip() -> str:
    for family, probe in (
        (socket.AF_INET, ("8.8.8.8", 80)),
        (socket.AF_INET6, ("2001:4860:4860::8888", 80)),
    ):
        try:
            s = socket.socket(family, socket.SOCK_DGRAM)
            try:
                s.connect(probe)
                ip = s.getsockname()[0]
            finally:
                s.close()
            return f"[{ip}]" if ":" in ip else ip
        except OSError:
            continue
    return "localhost"


_TRUTHY = ("1", "true", "yes", "on")

# Appended to a weight's name to name its delta patch variable. The trainer
# side (tunix) uses the same suffix.
DELTA_PATCH_SUFFIX = "#delta_patch"

_DELTA_LAYER_SPEC_KEYS = frozenset({"capacity", "trainer_shards"})
_UINT32_MAX = (1 << 32) - 1
_INT64_MAX = (1 << 63) - 1

# Receiver-side `get_metrics()` keys surfaced after `h2d()` completes.
_ROUND_METRIC_KEYS: Tuple[Tuple[str, str], ...] = (
    ("last_h2h_recv_span_ms", "h2h_recv_span_ms"),
    ("last_h2d_active_ms", "h2d_active_ms"),
    ("last_h2d_span_ms", "h2d_span_ms"),
    ("last_h2d_work_ms", "h2d_work_ms"),
    ("last_h2d_time_ms", "h2d_tail_ms"),
    ("last_delta_validate_ms", "delta_validate_ms"),
    ("last_delta_apply_ms", "delta_apply_ms"),
    ("last_delta_h2d_ms", "delta_h2d_ms"),
)

# Matches tunix.dist_rl.weight_sync.weight_utils.param_key so canonical dotted
# keys in `delta_layers` pair with raw `jax.tree_util.keystr` names in `names`.
_PATH_COMPONENT_RE = re.compile(r"\[([^\]]*)\]|([^.\[\]]+)")
_FOLDED_INDEX_RE = re.compile(r"^(.+?)_(\d+)$")


def _param_key(name: str) -> str:
    """Canonical dotted key matching Tunix `weight_utils.param_key`."""
    segments: List[str] = []
    for bracketed, dotted in _PATH_COMPONENT_RE.findall(name):
        component = (bracketed or dotted).strip("'\"")
        if not component:
            continue
        folded = _FOLDED_INDEX_RE.match(component)
        segments.extend(folded.groups() if folded else (component, ))
    while segments and segments[0] in ("base", "model"):
        segments.pop(0)
    if segments and segments[-1] == "value":
        segments.pop()
    return ".".join(segments)


def _require_delta_int(
    value: Any,
    name: str,
    *,
    min_value: int,
    max_value: int,
) -> int:
    """Validates an integer delta option (rejecting bool) within bounds."""
    if isinstance(value,
                  (bool, np.bool_)) or not isinstance(value,
                                                      (int, np.integer)):
        raise ValueError(f"{name} must be an int (not bool), got "
                         f"{type(value).__name__}: {value!r}")
    int_value = int(value)
    if int_value < min_value or int_value > max_value:
        raise ValueError(
            f"{name} must be in [{min_value}, {max_value}], got {int_value}")
    return int_value


def _parse_delta_layer_spec(
    delta_name: str,
    spec: Any,
) -> Tuple[int, List[int]]:
    """Validates one `delta_layers` entry and returns `(capacity, shards)`."""
    if not isinstance(spec, collections.abc.Mapping):
        raise ValueError(
            f"delta_layers[{delta_name!r}]: spec must be a mapping, got "
            f"{type(spec).__name__}")
    keys = set(spec.keys())
    if keys != _DELTA_LAYER_SPEC_KEYS:
        missing = sorted(_DELTA_LAYER_SPEC_KEYS - keys, key=repr)
        extra = sorted(keys - _DELTA_LAYER_SPEC_KEYS, key=repr)
        raise ValueError(f"delta_layers[{delta_name!r}]: invalid keys "
                         f"(missing={missing}, unexpected={extra})")
    capacity = _require_delta_int(
        spec["capacity"],
        f"delta_layers[{delta_name!r}]['capacity']",
        min_value=1,
        max_value=_UINT32_MAX,
    )
    raw_shards = spec["trainer_shards"]
    if isinstance(raw_shards, (str, bytes, bytearray)) or not isinstance(
            raw_shards, collections.abc.Sequence):
        raise ValueError(
            f"delta_layers[{delta_name!r}]['trainer_shards'] must be a "
            f"sequence of ints, got {type(raw_shards).__name__}")
    if not raw_shards:
        raise ValueError(
            f"delta_layers[{delta_name!r}]['trainer_shards'] must be "
            "non-empty")
    trainer_shards = [
        _require_delta_int(
            n,
            f"delta_layers[{delta_name!r}]['trainer_shards'][{dim_idx}]",
            min_value=1,
            max_value=_INT64_MAX,
        ) for dim_idx, n in enumerate(raw_shards)
    ]
    return capacity, trainer_shards


def _normalize_delta_layers(
    delta_layers: Optional[collections.abc.Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Validates and defensively copies a `delta_layers` mapping."""
    if delta_layers is None:
        return {}
    if not isinstance(delta_layers, collections.abc.Mapping):
        raise ValueError("delta_layers must be a mapping or None, got "
                         f"{type(delta_layers).__name__}")
    normalized: Dict[str, Dict[str, Any]] = {}
    for delta_name, spec in delta_layers.items():
        if not isinstance(delta_name, str) or not delta_name:
            raise ValueError(
                "delta_layers keys must be non-empty strings, got "
                f"{delta_name!r}")
        capacity, trainer_shards = _parse_delta_layer_spec(delta_name, spec)
        normalized[delta_name] = {
            "capacity": capacity,
            "trainer_shards": trainer_shards,
        }
    return normalized


def _resolve_data_nic_ips(default_ip: str) -> List[str]:
    """Resolves IPv4 addresses for interfaces in TPU_RAIDEN_DATA_NICS."""
    nics_env = os.environ.get("TPU_RAIDEN_DATA_NICS", "").strip()
    if not nics_env:
        return [default_ip]
    ips: List[str] = []
    try:
        import fcntl  # pylint: disable=g-import-not-at-top
        import struct  # pylint: disable=g-import-not-at-top

        for nic in nics_env.split(","):
            nic = nic.strip()
            if not nic:
                continue
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                info = fcntl.ioctl(
                    s.fileno(),
                    0x8915,  # SIOCGIFADDR
                    struct.pack("256s", nic[:15].encode("utf-8")),
                )
                ips.append(socket.inet_ntoa(info[20:24]))
            except OSError:
                continue
            finally:
                s.close()
    except ImportError:
        pass
    return ips if ips else [default_ip]


def is_maxtext_model(model: Any) -> bool:
    """True if `model` is a MaxTextForCausalLM (checked by class name to
    avoid a maxtext dependency)."""
    return type(model).__name__ == "MaxTextForCausalLM"


def extract_weight_state(state: Any, model: Any) -> Any:
    """Returns the Param state ready for Raiden binding/inspection.

    For MaxText, params nest one level down under the wrapper's `model`
    key (not `base`, unlike the trainer side); unwrapped here either way.
    """
    maxtext = is_maxtext_model(model)
    if state is not None:
        if maxtext:
            try:
                return {"base": state["model"]}
            except (KeyError, TypeError):
                pass
        return state
    if model is not None:
        if maxtext:
            inner = getattr(model, "model", None)
            if inner is not None:
                from flax import nnx
                return {"base": nnx.state(inner, nnx.Param)}
            return None
        from flax import nnx
        return nnx.state(model, nnx.Param)
    return None


def flatten_weights(state: Any) -> Tuple[List[str], List[Any]]:
    """Returns (names, arrays) for every array leaf, in stable tree order."""
    names, arrays = [], []
    for path, leaf in jax.tree_util.tree_leaves_with_path(state):
        arr = getattr(leaf, "value", leaf)
        if hasattr(arr, "shape") and hasattr(arr, "dtype"):
            names.append(jax.tree_util.keystr(path))
            arrays.append(arr)
    return names, arrays


# 4-bit leaves (e.g. FP4 MoE expert weights) are packed two per byte on TPU,
# but `dtype.itemsize` reports one byte per element, so the native layer would
# size their transfer buffers wrong. They are bound as float8 views with half the
# last dimension (same bytes) and bitcast back into the model after each h2d.
_FOUR_BIT_DTYPES = (jnp.dtype(jnp.float4_e2m1fn), jnp.dtype(jnp.int4),
                    jnp.dtype(jnp.uint4))
# The carrier must keep every byte pattern bit-exact. Not float8_e4m3fn:
# XLA TPU relayout copies of it canonicalize its NaN byte 0xFF to 0x7F,
# flipping the sign of the high nibble (an FP4 (-6, -6) pair arrives as
# (-6, +6)). float8_e4m3fnuz has a single NaN, 0x80, so canonicalizing it is
# a no-op. tunix's Raiden source must use the same carrier.
_FOUR_BIT_CARRIER_DTYPE = jnp.float8_e4m3fnuz


def _is_4bit(arr: Any) -> bool:
    try:
        return jnp.dtype(arr.dtype) in _FOUR_BIT_DTYPES
    except Exception:  # no or unknown dtype
        return False


def _is_packable_4bit(arr: Any) -> bool:
    """True for a 4-bit array whose shards can be split into byte pairs.

    The check is on each shard's last dimension, not the global one: a pair
    must not straddle two devices, or a shard's bytes would not cover whole
    values. Arrays without a sharding (one shard) use the global width.
    """
    if not _is_4bit(arr) or len(getattr(arr, "shape", ())) < 1:
        return False
    sharding = getattr(arr, "sharding", None)
    try:
        shape = (sharding.shard_shape(tuple(arr.shape))
                 if sharding is not None else tuple(arr.shape))
    except Exception:  # e.g. uneven sharding
        return False
    return shape[-1] % 2 == 0


def _pack_4bit_impl(arr: Any) -> Any:
    pairs = arr.reshape(*arr.shape[:-1], arr.shape[-1] // 2, 2)
    return jax.lax.bitcast_convert_type(pairs, _FOUR_BIT_CARRIER_DTYPE)


@functools.lru_cache(maxsize=None)
def _pack_4bit_fn(sharding: Any) -> Callable[[Any], Any]:
    # One executable per output sharding; jit caches the shapes. Keeping the
    # input sharding keeps every shard's bytes on the device that owned them.
    return jax.jit(_pack_4bit_impl, out_shardings=sharding)


def _pack_4bit(arr: Any) -> Any:
    """Reinterprets a 4-bit array as float8 bytes, halving its last dimension."""
    sharding = getattr(arr, "sharding", None)
    if isinstance(sharding, jax.sharding.NamedSharding):
        return _pack_4bit_fn(sharding)(arr)
    return _pack_4bit_impl(arr)


def _unpack_4bit(packed: Any, dtype: Any, shape: Tuple[int, ...]) -> Any:
    """Inverse of `_pack_4bit`."""
    return jax.lax.bitcast_convert_type(packed, dtype).reshape(shape)


def _weight_writers_by_name(state: Any) -> Dict[str, Callable[[Any], None]]:
    """Maps each leaf name `flatten_weights` can produce to a write-back fn.

    A variable leaf (`nnx.Param` and friends) is written through `.value`.
    `flatten_weights` names it either by its own path or by `<path>.value`,
    depending on how the tree flattens it; both are mapped. A bare array leaf,
    as in the `MODEL_IMPL_TYPE=vllm` params dict (FP4 MoE weights are stored
    there as plain `float4_e2m1fn` arrays), is written into its parent
    container. Leaves under an immutable container get no writer.
    """
    writers: Dict[str, Callable[[Any], None]] = {}
    for path, leaf in jax.tree_util.tree_leaves_with_path(
            state, is_leaf=lambda x: hasattr(x, "value")):
        name = jax.tree_util.keystr(path)
        if hasattr(leaf, "value"):
            writers[name] = writers[name + ".value"] = functools.partial(
                setattr, leaf, "value")
        else:
            writer = _container_writer(state, path)
            if writer is not None:
                writers[name] = writer
    return writers


def _container_writer(
        root: Any, path: Tuple[Any, ...]) -> Optional[Callable[[Any], None]]:
    """Returns a fn that replaces the leaf at `path` in its parent, if mutable."""
    if not path:
        return None
    parent = root
    try:
        for key in path[:-1]:
            if isinstance(key, jax.tree_util.DictKey):
                parent = parent[key.key]
            elif isinstance(key, jax.tree_util.SequenceKey):
                parent = parent[key.idx]
            elif isinstance(key, jax.tree_util.GetAttrKey):
                parent = getattr(parent, key.name)
            else:
                return None
    except (KeyError, IndexError, AttributeError, TypeError):
        return None
    key = path[-1]
    if (isinstance(key, jax.tree_util.DictKey)
            and isinstance(parent, collections.abc.MutableMapping)):
        return functools.partial(parent.__setitem__, key.key)
    if (isinstance(key, jax.tree_util.SequenceKey)
            and isinstance(parent, collections.abc.MutableSequence)):
        return functools.partial(parent.__setitem__, key.idx)
    return None


def _on_tpu(arr: Any) -> bool:
    """True if `arr` lives exclusively on TPU devices."""
    try:
        devices = arr.devices()
        if not devices:
            return False
        return all(getattr(d, "platform", "?") == "tpu" for d in devices)
    except Exception:
        return False


def _bindable(arr: Any) -> bool:
    """True if the native layer can bind this leaf."""
    try:
        if not hasattr(arr, "shape") or not hasattr(arr, "dtype"):
            return False
        if arr.ndim < 1:
            return False
        if not jnp.issubdtype(arr.dtype, jnp.floating):
            return False
        return _on_tpu(arr)
    except Exception:
        return False


# KV-cache leaves are ordinary float arrays in the weight tree, so _bindable
# accepts them, but the trainer has no counterpart to pair them with.
_NON_WEIGHT_PATH_PARTS = ("['cache']", )


def _is_weight(name: str) -> bool:
    return not any(part in name for part in _NON_WEIGHT_PATH_PARTS)


def _is_rng_state(arr: Any) -> bool:
    """True for the state of an `nnx.Rngs` stream: its PRNG key and counter.

    A flax_nnx model that keeps its `nnx.Rngs` (e.g. `self.rng` in llama3)
    has them in the `nnx.split` state that bind() gets, next to the weights.
    Both are 0-d, so never bindable, and the trainer has no counterpart.
    """
    try:
        if jax.dtypes.issubdtype(arr.dtype, jax.dtypes.prng_key):
            return True
        # The stream's call counter.
        return arr.ndim == 0 and jnp.issubdtype(arr.dtype, jnp.unsignedinteger)
    except Exception:
        return False


def _is_weight_leaf(name: str, arr: Any) -> bool:
    """Neither KV cache (by path) nor RNG state (by dtype)."""
    return _is_weight(name) and not _is_rng_state(arr)


def _filter_bindable(names: List[str],
                     arrays: List[Any]) -> Tuple[List[str], List[Any]]:
    """Drops leaves the native layer cannot bind, and non-weight state.

    Dropping non-weight state (KV cache, RNG keys and counters) is silent by
    design, but a dropped *weight* is a silent partial sync -- the rollout
    keeps a stale copy of that tensor with no error anywhere. Log what went,
    so the drop is at least auditable.
    """
    keep_names: List[str] = []
    keep_arrays: List[Any] = []
    dropped_non_weight = 0
    dropped: List[str] = []
    for name, arr in zip(names, arrays):
        if not _is_weight_leaf(name, arr):
            dropped_non_weight += 1
            continue
        if _bindable(arr):
            if hasattr(arr, "block_until_ready"):
                arr.block_until_ready()
            keep_names.append(name)
            keep_arrays.append(arr)
        else:
            dropped.append(name)
    if dropped_non_weight:
        logger.info(
            "skipped %d non-weight leaves (KV cache, RNG state) when binding",
            dropped_non_weight)
    if dropped:
        logger.warning(
            "raiden bind: %d of %d weight leaves are not bindable and will "
            "NOT be synced: %s%s", len(dropped),
            len(names) - dropped_non_weight, dropped[:8],
            " ..." if len(dropped) > 8 else "")
    return keep_names, keep_arrays


def _describe(names: List[str], arrays: List[Any], limit: int = 5) -> str:
    """Type/dtype/shape of the first few leaves, for failure diagnostics.

    `_bindable` swallows every exception, so when it rejects everything the
    reason is invisible. Reporting the leaf *type* alongside dtype/shape is
    what distinguishes the plausible causes: a framework tensor that never
    became a `jax.Array` (torch/torchax dtype, no `.devices()`), an
    integer/quantised leaf, or arrays sitting on a non-TPU platform.
    """
    out = []
    for name, arr in list(zip(names, arrays))[:limit]:
        out.append(f"{name}: "
                   f"type={type(arr).__module__}.{type(arr).__name__} "
                   f"dtype={getattr(arr, 'dtype', '?')} "
                   f"shape={tuple(getattr(arr, 'shape', ()))}")
    if len(names) > limit:
        out.append(f"... and {len(names) - limit} more")
    return "; ".join(out) if out else "<no array leaves at all>"


def _bindable_for_inspection(arr: Any) -> bool:
    """True if `bind()` would bind `arr` (directly or via 4-bit packing)."""
    return _bindable(arr) or (_is_packable_4bit(arr) and _on_tpu(arr))


def weight_mesh_shapes(state: Any) -> Dict[str, List[int]]:
    """Returns bindable weights' logical mesh shapes by canonical name.

    Read-only and side-effect-free: inspects live weight shardings directly
    without packing arrays or constructing `RaidenWorkerSync`.

    Raises:
      RuntimeError: If two bindable weights map to the same canonical key with
        conflicting mesh shapes.
    """
    if state is None:
        return {}
    names, arrays = flatten_weights(state)
    mesh_shapes: Dict[str, List[int]] = {}
    first_name_by_key: Dict[str, str] = {}
    for name, arr in zip(names, arrays):
        if not _is_weight(name) or not _bindable_for_inspection(arr):
            continue
        key = _param_key(name)
        if not key:
            continue
        shape = tuple(int(d) for d in arr.shape)
        sharding = getattr(arr, "sharding", None)
        try:
            local = sharding.shard_shape(shape)
            if len(local) != len(shape) or any(
                    int(s) <= 0 or g % int(s) != 0
                    for g, s in zip(shape, local)):
                raise ValueError(
                    f"invalid shard_shape {local} for shape {shape}")
            mesh_shape = [int(g // int(s)) for g, s in zip(shape, local)]
        except Exception:  # pylint: disable=broad-exception-caught
            mesh_shape = [1] * arr.ndim
        if key in mesh_shapes:
            prev_name = first_name_by_key[key]
            if mesh_shapes[key] != mesh_shape:
                raise RuntimeError(
                    f"Canonical weight key {key!r} is ambiguous across "
                    f"bindable weights {prev_name!r} "
                    f"(mesh_shape={mesh_shapes[key]}) and {name!r} "
                    f"(mesh_shape={mesh_shape}).")
            logger.warning(
                "Canonical weight key %r matched multiple bindable weights "
                "(%r, %r) with identical mesh_shape=%s.", key, prev_name, name,
                mesh_shape)
            continue
        mesh_shapes[key] = mesh_shape
        first_name_by_key[key] = name
    return mesh_shapes


def _axis_name(axis: Any) -> str:
    if axis is None:
        return ""
    if isinstance(axis, str):
        return axis
    return ",".join(axis)


def _global_shard_index(
    name: str,
    slices: Tuple[slice, ...],
    shape: Tuple[int, ...],
    mesh_shape: Tuple[int, ...],
) -> int:
    """Row-major index of a device's slice in the variable's shard grid.

    The controller enumerates a variable's slices in row-major order over
    `mesh_shape` with tile `shape[i] // mesh_shape[i]` along each dimension
    (`nd_slice_math.compute_nd_shard_slices`); this returns the position of
    `slices` in that enumeration. A replicated dimension has mesh size 1 and
    coordinate 0, so replicated devices share an index.

    Args:
      name: Variable name, for error messages.
      slices: The device's slice per tensor dimension, as returned by
        `Sharding.devices_indices_map`. `start=None` means 0.
      shape: Global tensor shape.
      mesh_shape: The variable's logical mesh shape (shards per dimension).

    Returns:
      The flat row-major shard index in `[0, prod(mesh_shape))`.

    Raises:
      ValueError: If the ranks disagree, or a slice does not start on a tile
        boundary inside the grid (ragged shardings are not representable).
    """
    if not len(slices) == len(shape) == len(mesh_shape):
        raise ValueError(
            f"variable {name!r}: slices {slices}, shape {shape} and mesh_shape"
            f" {mesh_shape} must have the same rank")
    flat_index = 0
    for dim_slice, dim_size, dim_shards in zip(slices, shape, mesh_shape):
        tile = dim_size // dim_shards
        if tile == 0:
            raise ValueError(
                f"variable {name!r}: mesh_shape {mesh_shape} splits shape"
                f" {shape} into more shards than elements")
        start = 0 if dim_slice.start is None else int(dim_slice.start)
        coord = start // tile
        if start % tile != 0 or not 0 <= coord < dim_shards:
            raise ValueError(
                f"variable {name!r}: slice {slices} is not a tile of shape"
                f" {shape} sharded as mesh_shape {mesh_shape}; shard start"
                f" {start} must be a multiple of tile {tile} below"
                f" {dim_shards} tiles")
        flat_index = flat_index * dim_shards + coord
    return flat_index


def _tensor_metadata_dict(name: str, arr: Any, layer_idx: int,
                          shard_devices: List[Any]) -> dict:
    """Describes `arr` for registration.

    Args:
      name: Variable name.
      arr: The bound array.
      layer_idx: Stable batching ordinal.
      shard_devices: The devices behind the work unit's `shards`, in `shards`
        order; `global_shard_indices[j]` describes `shard_devices[j]`. Empty
        when the unit publishes no shards.

    Returns:
      The variable's metadata. `global_shard_indices` is populated only when
      `arr` carries a real sharding; otherwise it is left empty and the
      controller falls back to its own placement inference.
    """
    sharding: Any = getattr(arr, "sharding", None)
    spec = tuple(getattr(sharding, "spec", ()) or ())
    spec = (spec + (None, ) * arr.ndim)[:arr.ndim]
    shape = tuple(arr.shape)
    global_shard_indices: Tuple[int, ...] = ()
    try:
        local = sharding.shard_shape(shape)
        mesh_shape = tuple(g // s for g, s in zip(shape, local))
    except Exception:  # pylint: disable=broad-exception-caught
        mesh_shape = (1, ) * arr.ndim
    else:
        # Which slice of the shard grid each local shard holds. Derived from
        # the array's own sharding rather than from the host's position in
        # the device mesh: with expert parallelism or a non-identity device
        # order, the controller cannot recover it from `mesh_shape` alone.
        devices_indices_map = sharding.devices_indices_map(shape)
        global_shard_indices = tuple(
            _global_shard_index(name, devices_indices_map[d], shape,
                                mesh_shape) for d in shard_devices)
    return {
        "name": name,
        "shape": list(shape),
        "mesh_shape": list(mesh_shape),
        "layout": list(reversed(range(arr.ndim))),
        "item_size": arr.dtype.itemsize,
        "layer_idx": layer_idx,
        "sharding_spec": [_axis_name(a) for a in spec],
        "global_shard_indices": list(global_shard_indices),
    }


def _l1_norm(arrays: List[Any]) -> float:
    """L1 norm over every array, as one stacked device sync."""
    return _host_total([_abs_sum(a) for a in arrays])


def _host_total(per_tensor: List[Any]) -> float:
    """Sums per-tensor float32 abs-sums with one stacked device sync.

    Accumulated in float64 on the host: float32 loses the low digits at 35b
    scale, which blinds _wait_until_settled to a small tensor still landing.
    Not bit-comparable against tunix's source-side total, which sums
    sequentially in Python -- compare with a tolerance.
    """
    if not per_tensor:
        return 0.0
    return float(np.asarray(jnp.stack(per_tensor), dtype=np.float64).sum())


def _abs_sum_impl(a: Any) -> Any:
    return jnp.sum(jnp.abs(a.astype(jnp.float32)))


@jax.jit
def _abs_sum(a: Any) -> Any:
    """float32 sum of |a|, widened before abs().

    abs() in a narrow signed integer type wraps at its minimum (int4 -8 stays
    -8), so cast first. Jitted so the float32 copy fuses into the reduction
    instead of materializing a full-size temporary next to the weights.
    """
    return _abs_sum_impl(a)


@functools.partial(jax.jit, static_argnums=(1, 2))
def _unpacked_abs_sum(packed: Any, dtype: Any, shape: Tuple[int, ...]) -> Any:
    """`_abs_sum` of `_unpack_4bit(packed, dtype, shape)`, in one kernel.

    Unpacking inside the jitted reduction keeps the 4-bit copy transient, so
    checksumming many packed leaves never holds their unpacked forms at once.
    """
    return _abs_sum_impl(_unpack_4bit(packed, dtype, shape))


class RaidenWorkerSync:
    """One TPUWorker's weights on the Raiden transport, plus wire-safe metadata.

    In-process counterpart to tunix's `RaidenSynchronizer`. Construct once
    per `TPUWorker`, rebind on every sync round via `bind()`.
    """

    def __init__(
        self,
        job_name: str,
        *,
        worker_index: int = 0,
        parallelism: int = 4,
        bind_ip: Optional[str] = None,
        auto_h2d: Optional[bool] = None,
        delta_layers: Optional[collections.abc.Mapping[str, Any]] = None,
    ):
        """Initializes the Raiden worker synchronizer.

        Args:
          job_name: Raiden job name published in registration metadata.
          worker_index: Worker replica index within the job.
          parallelism: Number of parallel Raiden transfer threads.
          bind_ip: Explicit host IP to advertise; auto-detected when None.
          auto_h2d: Whether the receiver auto-ingests slices on arrival; falls
            back to `not is_parallel_h2h_enabled()` when None.
          delta_layers: Turns on delta weight sync. Maps the name of each
            delta-encoded weight (exact name in `names` after `bind()` or
            canonical dotted `_param_key(name)`) to `{"capacity": entries per
            patch segment, "trainer_shards": the trainer's shard count per
            dimension of the weight}`, both as on the trainer. Fixed once the
            synchronizer exists. None or empty leaves delta sync off.
        """
        self.job_name = job_name
        self._delta_layers: Dict[str, Dict[str, Any]] = (
            _normalize_delta_layers(delta_layers))
        self.worker_index = worker_index
        self.names: List[str] = []
        self.arrays: List[Any] = []
        # (index into self.arrays, write-back fn, dtype, shape) for each 4-bit
        # leaf bound as a float8 view.
        self._packed_4bit: List[Tuple[int, Callable[[Any], None], Any,
                                      Tuple[int, ...]]] = []
        self.ip = bind_ip or local_ip()
        self._parallelism = int(
            os.getenv("RAIDEN_PARALLELISM", str(parallelism)))
        self._auto_h2d: bool = ((not is_parallel_h2h_enabled())
                                if auto_h2d is None else bool(auto_h2d))
        self._effective_auto_h2d: bool = self._auto_h2d
        self._sync: Any = None

    @property
    def bound(self) -> bool:
        return bool(self.names)

    def bind(self, state: Any, *, auto_h2d: Optional[bool] = None) -> None:
        """Binds (or rebinds after a weight update) this worker's weights."""
        if auto_h2d is not None:
            requested_auto_h2d = bool(auto_h2d)
            if self._sync is not None and requested_auto_h2d != self._effective_auto_h2d:
                logger.warning(
                    "%s: ignoring auto_h2d=%s on rebind because WeightSynchronizer "
                    "was already created with auto_h2d=%s.",
                    self.job_name,
                    requested_auto_h2d,
                    self._effective_auto_h2d,
                )
            else:
                self._auto_h2d = requested_auto_h2d
        names, arrays = flatten_weights(state)
        four_bit = {}
        for name, arr in zip(names, arrays):
            if _is_packable_4bit(arr):
                four_bit[name] = (arr.dtype, tuple(arr.shape))
            elif _is_4bit(arr):
                logger.warning(
                    "%s: cannot bind 4-bit leaf %s (shape %s, sharding %s) as"
                    " a float8 view: a shard's last dimension is odd",
                    self.job_name, name, getattr(arr, "shape", None),
                    getattr(arr, "sharding", None))
        if four_bit:
            arrays = [
                _pack_4bit(arr) if name in four_bit else arr
                for name, arr in zip(names, arrays)
            ]
        self.names, self.arrays = _filter_bindable(names, arrays)
        self._packed_4bit = []
        if four_bit:
            writers = _weight_writers_by_name(state)
            for idx, name in enumerate(self.names):
                if name not in four_bit:
                    continue
                if name not in writers:
                    raise RuntimeError(
                        f"{self.job_name}: 4-bit leaf {name!r} sits in an"
                        " immutable container, so the transferred weights"
                        " cannot be written back into the model.")
                dtype, shape = four_bit[name]
                self._packed_4bit.append((idx, writers[name], dtype, shape))
            logger.info("binding %d 4-bit weight arrays as %s byte views",
                        len(self._packed_4bit),
                        jnp.dtype(_FOUR_BIT_CARRIER_DTYPE).name)
        # The synchronizer's host-side allocation is the usual suspect when bind
        # fails with a bare `MemoryError: std::bad_alloc`, and the message says
        # nothing about size. Log both footprints: `global` is every shard of
        # every bound array, `addressable` only the shards this process owns.
        # They differ by the number of hosts, so which one the allocation tracks
        # decides whether a given model fits.
        _global_bytes = sum(getattr(a, "nbytes", 0) for a in self.arrays)
        _local_bytes = sum(
            getattr(getattr(s, "data", None), "nbytes", getattr(
                s, "nbytes", 0)) for a in self.arrays
            for s in getattr(a, "addressable_shards", ()))
        logger.info(
            "binding %d weight arrays: global=%.1f GiB, addressable=%.1f GiB",
            len(self.arrays), _global_bytes / 2**30, _local_bytes / 2**30)
        if _ws_lib is None:
            raise RuntimeError(
                f"{self.job_name}: tpu_sync is not importable, cannot bind "
                f"weight_synchronizer. Original error: {_RAIDEN_IMPORT_ERROR}")
        # Binding nothing is not a benign no-op: registration succeeds, every
        # sync round moves zero bytes, and the rollout silently serves the
        # initial policy forever. Without this check the run instead dies
        # further down in metadata_dict(), which reports the *absence of a
        # sharding mesh* -- an accidental guard that names the wrong cause and
        # sends debugging at sharding config. Fail here, with the real one.
        if not self.names:
            weights = [(n, a) for n, a in zip(names, arrays)
                       if _is_weight_leaf(n, a)]
            weight_names = [n for n, _ in weights]
            weight_arrays = [a for _, a in weights]
            raise RuntimeError(
                f"{self.job_name}: bind() found {len(weight_names)} weight "
                f"array leaves in the state but none are bindable, so there "
                f"is nothing to synchronise. Bindable requires ndim >= 1, a "
                f"floating dtype, and all devices on the tpu platform. "
                f"Leaves seen: {_describe(weight_names, weight_arrays)}")
        if self._sync is None:
            multi_numa_env = os.environ.get("ENABLE_MULTI_NUMA", "0")
            is_multi_numa = multi_numa_env.strip().lower() in _TRUTHY
            multi_nic = len(_resolve_data_nic_ips(self.ip)) > 1
            bind_ip_arg = "0.0.0.0" if multi_nic and not is_multi_numa else None
            # Passed only when delta sync is on, so that the call is unchanged
            # otherwise.
            delta_kwargs: Dict[str, Any] = {}
            if self._delta_layers:
                delta_kwargs["delta_layers"] = self._native_delta_layers()
            self._sync = _ws_lib.WeightSynchronizer(
                self.arrays,
                local_port=0,
                parallelism=self._parallelism,
                unsafe_skip_buffer_lock=True,
                listener_port=0,
                # Under ENABLE_MULTI_NUMA=0 with several data NICs, leave the
                # outbound source address to the kernel: binding to NIC 0's IP
                # and routing out NIC 1 trips VPC anti-spoofing and the connect
                # times out. Multi-NUMA keeps the per-submanager binding.
                bind_ip=bind_ip_arg,
                # When auto_h2d=True (default), ingest each slice as it lands.
                # When auto_h2d=False (parallel H2H mode), stage slices in host
                # DRAM while rollout generation continues on TPU, then wait for
                # transfer completion and trigger explicit h2d() during the pause
                # window.
                auto_h2d=self._auto_h2d,
                **delta_kwargs,
            )
            self._effective_auto_h2d = self._auto_h2d
        else:
            self._sync.bind_weights(self.arrays)

    def _native_delta_layers(
        self,
        delta_layers: Optional[collections.abc.Mapping[str, Any]] = None,
    ) -> Dict[int, Dict[str, Any]]:
        """Returns `delta_layers` keyed by position in `names`.

        Accepts either exact bound names from `self.names` or canonical dotted
        keys matching `_param_key(name)` (as published by the trainer).

        Returns:
          Mapping from bound weight layer index to native delta layer options.

        Raises:
          ValueError: If `delta_layers` or any entry fails type/range/key
            validation.
          RuntimeError: If a delta-encoded weight is not among the bound ones,
            matches multiple bound weights, or is specified twice.
        """
        source = self._delta_layers if delta_layers is None else delta_layers
        normalized = _normalize_delta_layers(source)
        exact_index = {name: idx for idx, name in enumerate(self.names)}
        canonical_indices: Dict[str, List[int]] = {}
        for idx, name in enumerate(self.names):
            key = _param_key(name)
            if key:
                canonical_indices.setdefault(key, []).append(idx)

        native: Dict[int, Dict[str, Any]] = {}
        missing: List[str] = []
        for delta_name, spec in normalized.items():
            if delta_name in exact_index:
                idx = exact_index[delta_name]
            else:
                matches = canonical_indices.get(delta_name)
                if not matches:
                    missing.append(delta_name)
                    continue
                if len(matches) > 1:
                    dup_names = [self.names[i] for i in matches]
                    raise RuntimeError(
                        f"{self.job_name}: delta_layers key {delta_name!r}"
                        f" matches multiple bound weights: {dup_names}")
                idx = matches[0]
            if idx in native:
                raise RuntimeError(
                    f"{self.job_name}: delta_layers specifies duplicate"
                    f" entries for bound weight {self.names[idx]!r}")
            native[idx] = {
                "patch_capacity": spec["capacity"],
                "sender_shards": list(spec["trainer_shards"]),
            }
        if missing:
            raise RuntimeError(
                f"{self.job_name}: delta_layers names weights that are not"
                f" bound: {sorted(missing)}")
        return native

    def validate_rebind_delta_layers(
        self,
        delta_layers: collections.abc.Mapping[str, Any],
    ) -> None:
        """Verifies `delta_layers` matches this synchronizer's bound config.

        Args:
          delta_layers: Requested delta-layer mapping on rebind.

        Raises:
          ValueError: If `delta_layers` fails type, range, or key validation.
          RuntimeError: If `delta_layers` does not resolve to the same bound
            layers and options as this synchronizer's existing configuration.
        """
        try:
            requested = self._native_delta_layers(delta_layers)
        except RuntimeError as exc:
            raise RuntimeError("bind_raiden_sync received incompatible "
                               f"delta_layers={delta_layers!r} for existing "
                               f"RaidenWorkerSync: {exc}") from exc
        if requested != self._native_delta_layers():
            raise RuntimeError(
                "bind_raiden_sync received "
                f"delta_layers={delta_layers!r}, which differs from the "
                "existing RaidenWorkerSync's "
                f"delta_layers={self._delta_layers!r}.")

    def _patch_variables(
        self,
        variables: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Returns registration metadata of the delta patch layers.

        One entry is emitted per delta-encoded weight in layer order. The patch
        variable of weight W is a tensor with one leading dimension per
        dimension of W, sized by the trainer's shard count on it, and a trailing
        dimension of `segment_words` 32-bit words. It is sharded like W, so each
        device receives the patch segments of the trainer shards that make up
        its slice of W.

        Args:
          variables: Weight variable metadata dicts in layer order.

        Returns:
          Patch variable metadata dicts in layer order.
        """
        if not self._delta_layers or self._sync is None:
            return []
        patch_variables = []
        for info in self._sync.delta_patch_layers():
            weight = variables[info["weight_layer_idx"]]
            weight_name = weight["name"]
            if weight_name in self._delta_layers:
                spec = self._delta_layers[weight_name]
            else:
                spec = self._delta_layers[_param_key(weight_name)]
            rank = len(weight["shape"])
            patch_variables.append({
                "name":
                weight_name + DELTA_PATCH_SUFFIX,
                "shape": ([int(n) for n in spec["trainer_shards"]] +
                          [int(info["segment_words"])]),
                "mesh_shape":
                list(weight["mesh_shape"]) + [1],
                "layout":
                list(reversed(range(rank + 1))),
                "item_size":
                4,
                "layer_idx":
                info["patch_layer_idx"],
                "sharding_spec": (list(weight["sharding_spec"]) +
                                  [""] if weight["sharding_spec"] else []),
                "global_shard_indices":
                list(weight["global_shard_indices"]),
            })
        return patch_variables

    def _require_sync(self, op: str) -> Any:
        if self._sync is None:
            raise RuntimeError(f"{self.job_name}: bind() must run before {op}")
        return self._sync

    def h2d(self, uuid: Optional[int] = None) -> None:
        """Waits for the transfer to land, then exposes it to the model."""
        self._h2d_transfer(uuid)
        self._unpack_4bit_into_state()

    def _unpack_4bit_into_state(self) -> None:
        """Bitcasts each 4-bit leaf's float8 view back into the model."""
        if not self._packed_4bit:
            return
        unpacked = []
        for idx, write_back, dtype, shape in self._packed_4bit:
            arr = _unpack_4bit(self.arrays[idx], dtype, shape)
            write_back(arr)
            unpacked.append(arr)
        jax.block_until_ready(unpacked)

    def _abs_sums(self) -> List[Any]:
        """Per bound tensor float32 abs-sum of its logical (model) values.

        A 4-bit leaf is unpacked inside its own jitted reduction, so only
        scalars outlive each call and peak HBM stays flat.
        """
        packed = {
            idx: (dtype, shape)
            for idx, _, dtype, shape in self._packed_4bit
        }
        return [
            _unpacked_abs_sum(arr, *packed[idx])
            if idx in packed else _abs_sum(arr)
            for idx, arr in enumerate(self.arrays)
        ]

    def _digest(self) -> float:
        """L1 norm over every bound tensor's logical values."""
        return _host_total(self._abs_sums())

    def _h2d_transfer(self, uuid: Optional[int] = None) -> None:
        # h2d() is async; block so a checksum/read right after sees the
        # transferred data.
        sync = self._require_sync("h2d()")
        if not self._effective_auto_h2d:
            if uuid is not None and int(uuid) <= 0:
                raise ValueError(
                    f"{self.job_name}: invalid transfer uuid={uuid}; uuid must be > 0"
                )
            if hasattr(sync, "wait_for_transfer_completion"):
                if uuid is None:
                    raise ValueError(
                        f"{self.job_name}: h2d() with auto_h2d=False requires a "
                        "valid transfer uuid > 0")
                sync.wait_for_transfer_completion(int(uuid))
            sync.h2d()
            jax.block_until_ready(self.arrays)
            if envs.RAIDEN_H2D_SETTLE:
                self._wait_until_settled()
            return
        if hasattr(sync, "wait_for_transfer_completion"):
            sync.wait_for_transfer_completion(uuid)
            jax.block_until_ready(self.arrays)
            return
        sync.h2d()
        jax.block_until_ready(self.arrays)
        # `block_until_ready` only orders JAX computations. Raiden's H2D is
        # documented as asynchronous and writes these buffers via DMA outside
        # the JAX graph, so it is not a completion barrier -- without the wait
        # below the rollout can resume generating from half-written weights.
        if envs.RAIDEN_H2D_SETTLE:
            self._wait_until_settled()

    def _wait_until_settled(self,
                            timeout_s: float = 180.0,
                            interval_s: float = 0.5,
                            stable_reads: int = 3) -> None:
        """Blocks until a digest over all bound arrays stops changing.

        Interim stand-in for a real completion signal; drop it once
        `WeightSynchronizer` exposes one (its API has no wait/join today).
        """
        prev = None
        stable = 0
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            # Logical values: a float8 view of 4-bit bytes can hold NaN bit
            # patterns, and NaN never compares equal to itself.
            cur = self._digest()
            if prev is not None and cur == prev:
                stable += 1
                if stable >= stable_reads:
                    return
            else:
                stable = 0
            prev = cur
            time.sleep(interval_s)
        logger.warning("raiden h2d did not settle within %.0fs", timeout_s)

    def metrics(self) -> dict:
        if self._sync is None:
            return {}
        getter = getattr(self._sync, "get_metrics",
                         getattr(self._sync, "metrics", None))
        return getter() if getter is not None else {}

    def round_metrics(self) -> Dict[str, float]:
        """Returns compact receiver-side latency metrics (ms) for this round."""
        try:
            raw = self.metrics()
        except Exception:  # pylint: disable=broad-exception-caught
            return {}
        if not isinstance(raw, collections.abc.Mapping):
            return {}
        out: Dict[str, float] = {}
        for src_key, dst_key in _ROUND_METRIC_KEYS:
            val = raw.get(src_key)
            if (isinstance(val, (int, float, np.integer, np.floating))
                    and not isinstance(val, (bool, np.bool_))
                    and math.isfinite(val)):
                out[dst_key] = float(val)
        return out

    def checksums(self, sample: int = 3) -> dict:
        """Per-tensor float32 abs-sums for cross-process verification.

        `__grand_total__` covers every bound tensor: a three-tensor sample
        says nothing about how much of the model actually arrived.
        """

        # Logical (unpacked) values, so 4-bit leaves compare with the trainer.
        sums = self._abs_sums()
        out = {
            name: _host_total([s])
            for name, s in list(zip(self.names, sums))[:sample]
        }
        out["__grand_total__"] = _host_total(sums)
        # Totals only compare if both sides bound the same tensors.
        out["__tensor_count__"] = len(sums)
        packed_sizes = {
            idx: int(np.prod(shape))
            for idx, _, _, shape in self._packed_4bit
        }
        out["__element_count__"] = int(
            sum(
                packed_sizes.get(idx, a.size)
                for idx, a in enumerate(self.arrays)))
        return out

    def _shard_devices(self) -> List[Any]:
        """Devices behind `shards`, in the order `metadata_dict` lists them.

        Empty when the unit publishes no shards (nothing bound, or the
        transport is not up yet), so the variables' `global_shard_indices`
        stay empty too.

        Raises:
          RuntimeError: If the local shard count disagrees with the native
            synchronizer's `num_shards`.
        """
        if not self.arrays or self._sync is None:
            return []
        # The native layer stages local shard j from `addressable_shards[j]`,
        # and `shards` repeats this host's data address once per such shard.
        devices = [shard.device for shard in self.arrays[0].addressable_shards]
        if len(devices) != self._sync.num_shards:
            raise RuntimeError(
                f"{self.job_name}: {len(devices)} addressable shard(s) on"
                f" {self.names[0]!r} but the native synchronizer reports"
                f" num_shards={self._sync.num_shards}")
        return devices

    def metadata_dict(self) -> dict:
        """Wire-safe registration metadata, shaped for tunix's
        `weight_sync.dict_to_metadata`."""
        mesh_axes: tuple = ()
        mesh_shape = None
        for arr in self.arrays:
            mesh = getattr(getattr(arr, "sharding", None), "mesh", None)
            if mesh is not None:
                mesh_axes = tuple(mesh.axis_names)
                mesh_shape = tuple(mesh.shape[a] for a in mesh.axis_names)
                break
        if mesh_shape is None:
            raise RuntimeError(
                f"{self.job_name}: no bound array carries a sharding mesh; "
                "cannot determine mesh_shape/mesh_axes for registration "
                "metadata.")

        shard_devices = self._shard_devices()
        # Positional index, not name-derived -- must match tunix's side.
        variables = [
            _tensor_metadata_dict(name, arr, idx, shard_devices)
            for idx, (name, arr) in enumerate(zip(self.names, self.arrays))
        ]

        variables += self._patch_variables(variables)

        num_shards = self._sync.num_shards if self._sync else 1
        shards_list = [""] * num_shards
        nic_ips = _resolve_data_nic_ips(self.ip)
        primary_ip = nic_ips[0] if nic_ips else self.ip
        if self._sync and hasattr(self._sync, "get_local_endpoints"):
            try:
                for ep in self._sync.get_local_endpoints():
                    ep_addr = ep.get("endpoint", "")
                    if ep_addr.startswith(":"):
                        ep_addr = f"{primary_ip}{ep_addr}"
                    elif ":" in ep_addr:
                        parts = ep_addr.split(":")
                        if parts[0] in ("0.0.0.0", "127.0.0.1", ""):
                            ep_addr = f"{primary_ip}:{parts[1]}"
                    for s in ep.get("shards", []):
                        if 0 <= s < num_shards:
                            shards_list[s] = ep_addr
            except Exception:
                pass
        # Only one distinct endpoint reported means the native layer did not
        # stripe shards across NICs itself; do it here from the NIC list.
        single_endpoint = len({s for s in shards_list if s}) <= 1
        if (self._sync and self._sync.local_port and len(nic_ips) > 1
                and num_shards >= len(nic_ips) and single_endpoint):
            port = self._sync.local_port
            shards_per_nic = max(1, num_shards // len(nic_ips))
            shards_list = [
                f"{nic_ips[min(i // shards_per_nic, len(nic_ips) - 1)]}:{port}"
                for i in range(num_shards)
            ]
        elif not all(shards_list):
            data_addr = (f"{primary_ip}:{self._sync.local_port}"
                         if self._sync else "")
            shards_list = [s or data_addr
                           for s in shards_list] if data_addr else []

        control_addr = (f"{primary_ip}:{self._sync.listener_port}"
                        if self._sync and self._sync.listener_port else "")
        # The controller reads `global_shard_indices[j]` as the slice behind
        # `shards[j]`; a length mismatch would silently misplace every shard.
        if shards_list:
            for variable in variables:
                if len(variable["global_shard_indices"]) != len(shards_list):
                    raise RuntimeError(
                        f"{self.job_name}: variable {variable['name']!r}"
                        f" publishes {len(variable['global_shard_indices'])}"
                        f" global_shard_indices for {len(shards_list)} shards")
        return {
            "unit": {
                "job_name":
                self.job_name,
                "job_replica_id":
                str(self.worker_index)
                if self.worker_index is not None else "",
            },
            "shards": shards_list,
            "control_plane_rpc_address": control_addr,
            "mesh_shape": list(mesh_shape),
            "variables": variables,
            "mesh_axes": list(mesh_axes) if mesh_axes else None,
            "auto_h2d": bool(self._effective_auto_h2d),
        }
