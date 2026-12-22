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
"""Host-side pooling paths for flax_nnx pooling models (`--runner pooling`).

The pooling runner copies the step's hidden states to the host and runs
vLLM's pooler on CPU. Three optional speed-ups live here:

* `pool_on_host`: the same D2H copy and the same vLLM pooler call as before,
  but the pooler runs as plain torch on the host instead of under torchax's
  dispatch modes, which intercept every torch op in Python (for a pooler call
  with only CPU tensors that costs ~1.4 ms per step and changes nothing).
  Selected by `TPU_POOLING_FAST_PATH` (default on).
* `DeviceMeanPooler`: mean pooling as one small jitted reduction on the TPU.
  Only [num_reqs, hidden] is copied to the host (instead of [num_tokens,
  hidden]); vLLM's pooler then runs on those means as length-1 prompts, so
  its embedding head (normalization, `dimensions`, ST projector) is applied
  exactly as before. Used for models that declare
  `supports_device_mean_pooling` (JinaBert); `JINA_BERT_DEVICE_POOLING=0`
  turns it off.
* `DeviceSeqClassifier`: the `classify` counterpart for models that declare
  `supports_device_classifier` (JinaBertForSequenceClassification): mean
  pooling, the classification head (single linear or multi-layer MLP with
  optional LayerNorm and residual skip), and activation (sigmoid for 1 label,
  softmax otherwise) all run on the TPU and only [num_reqs, num_labels] is
  copied to the host.

Steps the device paths cannot serve (other tasks, partial prefills, more
requests than they handle) fall back to vLLM's CPU pooler.
"""

import dataclasses
import math
from typing import Any, NamedTuple, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax import lax
from jax.sharding import Mesh, NamedSharding

from tpu_inference.logger import init_logger

logger = init_logger(__name__)

# Smallest request bucket of the device pooling function (requests per step
# are padded up to a power of two >= this).
MIN_REQ_BUCKET = 8
# Steps with more requests than this fall back to the CPU pooler.
MAX_DEVICE_POOLING_REQS = 256
# Maximum requests per step computed by the in-model fused pooling output
# (`JINA_BERT_FUSED_POOLING=1`); steps with more requests fall back to the
# standalone jitted reduction in `DeviceMeanPooler`.
FUSED_POOLING_MAX_REQS = 32
# Maximum requests per step computed by the in-model fused classification
# output. Outputs are [R, num_labels] (~512 bytes for 64x2), so fusing up to
# 64 requests/step avoids standalone XLA dispatch, H2D bounds transfer, and
# standalone precompile buckets under `--max-num-seqs 64`.
FUSED_CLASSIFY_MAX_REQS = 64

_VALID_CLASSIFIER_ACTIVATIONS = ("relu", "gelu", "tanh", "silu", "none")


class ClassifierHiddenStage(NamedTuple):
    """Parameters for one hidden stage of an MLP classification head.

    Executed as `Linear(weight, bias) -> [LayerNorm(norm_weight, norm_bias)] ->
    Activation`. Stored as a NamedTuple so JAX treats it as a standard pytree.
    """
    weight: jax.Array  # [in_dim, out_dim]
    bias: jax.Array  # [out_dim]
    norm_weight: Optional[jax.Array] = None  # [out_dim]
    norm_bias: Optional[jax.Array] = None  # [out_dim]


class ClassifierResidualProj(NamedTuple):
    """Linear projection for a residual skip connection across MLP stages."""
    weight: jax.Array  # [in_dim, last_hidden_dim]
    bias: jax.Array  # [last_hidden_dim]


class ClassifierHeadParams(NamedTuple):
    """JAX arrays parameterizing a linear or multi-layer MLP classifier head."""
    kernel: jax.Array  # [last_dim, num_labels]
    bias: jax.Array  # [num_labels]
    hidden_stages: tuple[ClassifierHiddenStage, ...] = ()
    residual_proj: Optional[ClassifierResidualProj] = None


@dataclasses.dataclass(frozen=True)
class ClassifierHeadConfig:
    """Static configuration for a sequence classification head.

    Frozen and hashable so it can be passed via `static_argnames` to `jax.jit`.
    """
    activation: str = "relu"
    layer_norm_eps: float = 1e-5
    use_residual: bool = False

    def __post_init__(self) -> None:
        if (not isinstance(self.activation, str)
                or self.activation not in _VALID_CLASSIFIER_ACTIVATIONS):
            raise ValueError(
                f"Unsupported classifier activation {self.activation!r}; "
                f"expected one of {_VALID_CLASSIFIER_ACTIVATIONS}.")
        if (isinstance(self.layer_norm_eps, (bool, np.bool_))
                or not isinstance(self.layer_norm_eps,
                                  (int, float, np.integer, np.floating))
                or not math.isfinite(self.layer_norm_eps)
                or self.layer_norm_eps <= 0.0):
            raise ValueError(
                "layer_norm_eps must be a finite float > 0, got "
                f"{self.layer_norm_eps!r}.")
        object.__setattr__(self, "layer_norm_eps", float(self.layer_norm_eps))
        if not isinstance(self.use_residual, bool):
            raise ValueError(
                f"use_residual must be a bool, got {self.use_residual!r}.")


def _per_request_list(outputs: Any) -> Any:
    """vLLM's DispatchPooler returns a dense [num_reqs, ...] tensor when all
    requests share a task (vllm#62940); the runner needs a per-request list.
    """
    if isinstance(outputs, torch.Tensor):
        return list(outputs.unbind(0))
    return outputs


def pool_on_host(pooler: Any, hidden_states: jax.Array, pooling_metadata: Any,
                 seq_lens: np.ndarray,
                 num_scheduled_tokens: np.ndarray) -> Any:
    """Copies `hidden_states` to the host and runs vLLM's pooler on it.

    Same conversion and pooler call as the original path, minus torchax's
    dispatch modes around the (CPU-only) pooler: `Tensor.to('cpu')` on a
    torchax view returns a plain torch CPU tensor, so the pooler's ops are
    ordinary torch ops either way and the result is bitwise identical.
    The pooler only gets the scheduled tokens: the rows after them pad the
    step to its token bucket, and vLLM's MeanPool expects exactly
    sum(prompt_lens) rows.
    """
    import torchax
    from torchax.interop import torch_view

    torch_states = torch_view(hidden_states)
    with torchax.default_env():
        torch_states = torch_states.to('cpu', non_blocking=True)
    torch_states = torch_states[:int(np.sum(num_scheduled_tokens))]
    pooling_metadata.build_pooling_cursor(
        num_scheduled_tokens,
        torch.tensor(seq_lens),
        device=torch_states.device,
    )
    return _per_request_list(pooler(torch_states, pooling_metadata))


def _segment_means(hidden: jax.Array, bounds: jax.Array) -> jax.Array:
    """Per-request mean of `hidden` rows.

    Args:
      hidden: [T, D] hidden states of the step.
      bounds: int32 [2, R]: request r owns rows [bounds[0, r], bounds[1, r]);
        unused slots have an empty range.

    Returns:
      float32 [R, D] means; zeros for unused slots.
    """
    num_tokens = hidden.shape[0]
    starts, ends = bounds[0][:, None], bounds[1][:, None]  # [R, 1]
    tok = lax.broadcasted_iota(jnp.int32, (1, num_tokens), 1)
    member = ((tok >= starts) & (tok < ends)).astype(jnp.float32)  # [R, T]
    # Rows past the last request are padding with unspecified contents:
    # zero them so that a non-finite value there cannot reach any mean
    # through the (0 * x) terms of the matmul.
    row = lax.broadcasted_iota(jnp.int32, (num_tokens, 1), 0)
    h = jnp.where(row < jnp.max(bounds[1]), hidden.astype(jnp.float32), 0.0)
    # 0/1 weights are exact in every MXU pass, so HIGHEST gives float32
    # sums (only the summation order differs from the CPU pooler's).
    sums = lax.dot(member,
                   h,
                   precision=lax.Precision.HIGHEST,
                   preferred_element_type=jnp.float32)
    counts = (bounds[1] - bounds[0]).astype(jnp.float32)[:, None]
    return sums / jnp.maximum(counts, 1.0)


def _segment_means_and_norm(hidden: jax.Array,
                            bounds: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Per-request mean and L2-normalized mean of `hidden` rows.

    Args:
      hidden: [T, D] hidden states of the step.
      bounds: int32 [2, R]: request r owns rows [bounds[0, r], bounds[1, r]);
        unused slots have an empty range.

    Returns:
      (means, normed_means), each float32 [R, D]; zeros for unused slots.
    """
    means = _segment_means(hidden, bounds)
    norms = jnp.linalg.norm(means, axis=-1, keepdims=True)
    normed = means / jnp.maximum(norms, 1e-12)
    return means, normed


def _bounds_from_seq_lens(seq_lens: jax.Array, max_reqs: int) -> jax.Array:
    r = min(max_reqs, seq_lens.shape[0])
    lens = jnp.maximum(seq_lens[:r].astype(jnp.int32), 0)
    ends = jnp.cumsum(lens, dtype=jnp.int32)
    starts = ends - lens
    return jnp.stack([starts, ends], axis=0)


def _mean_pool_unnorm_from_seq_lens(
    hidden: jax.Array,
    seq_lens: jax.Array,
    max_reqs: int = FUSED_CLASSIFY_MAX_REQS,
) -> jax.Array:
    """Per-request unnormalized mean of `hidden` from `seq_lens`."""
    return _segment_means(hidden, _bounds_from_seq_lens(seq_lens, max_reqs))


def mean_pool_from_seq_lens(
    hidden: jax.Array,
    seq_lens: jax.Array,
    max_reqs: int = FUSED_POOLING_MAX_REQS,
) -> tuple[jax.Array, jax.Array]:
    """Per-request mean and L2-normalized mean of `hidden` from `seq_lens`.

    Used when mean pooling is fused into the primary model JIT (`run_model`):
    `seq_lens` is already on the device inside `AttentionMetadata`, so the
    reduction and L2 normalization run in the same XLA launch as the encoder
    without a second dispatch or H2D bounds transfer.
    """
    return _segment_means_and_norm(hidden,
                                   _bounds_from_seq_lens(seq_lens, max_reqs))


def _req_bucket(num_reqs: int) -> int:
    return max(MIN_REQ_BUCKET, 1 << (max(num_reqs, 1) - 1).bit_length())


class DeviceMeanPooler:
    """Mean pooling on the device for a vLLM `DispatchPooler`'s embed task.

    Use `maybe_create`, which returns None where this does not apply.
    """

    def __init__(self,
                 pooler: Any,
                 max_num_reqs: int,
                 fused_max_reqs: int = 0):
        from vllm.model_executor.layers.pooler.activations import \
            PoolerNormalize
        from vllm.model_executor.layers.pooler.seqwise.heads import \
            EmbeddingPoolerHead

        self.pooler = pooler
        self.max_reqs = min(MAX_DEVICE_POOLING_REQS,
                            _req_bucket(max(max_num_reqs, 1)))
        self.fused_max_reqs = min(max(fused_max_reqs, 0), self.max_reqs)
        self._means_and_norm = jax.jit(_segment_means_and_norm)

        embed = getattr(pooler, "poolers_by_task", {}).get("embed")
        head = getattr(embed, "head", None)
        self._can_bypass_cpu_head = (
            isinstance(head, EmbeddingPoolerHead) and head.projector is None
            and head.head_dtype in (None, torch.float32, "float32")
            and (head.activation is None
                 or isinstance(head.activation, PoolerNormalize)))
        self._has_normalize_activation = (head is not None and isinstance(
            head.activation, PoolerNormalize))

    @classmethod
    def maybe_create(cls,
                     pooler: Any,
                     mesh: Mesh,
                     max_num_reqs: int,
                     fused_max_reqs: int = 0) -> Optional["DeviceMeanPooler"]:
        from vllm.model_executor.layers.pooler.seqwise.methods import MeanPool
        from vllm.model_executor.layers.pooler.seqwise.poolers import \
            SequencePooler

        embed = getattr(pooler, "poolers_by_task", {}).get("embed")
        if not (isinstance(embed, SequencePooler)
                and type(embed.pooling) is MeanPool):
            logger.warning(
                "Device mean pooling requested but the embed pooler is %r, "
                "not mean pooling; using vLLM's CPU pooler.", embed)
            return None
        if mesh.size != 1:
            logger.warning(
                "Device mean pooling supports a single-device mesh only (got "
                "%d devices); using vLLM's CPU pooler.", mesh.size)
            return None
        obj = cls(pooler, max_num_reqs, fused_max_reqs=fused_max_reqs)
        logger.info(
            "Mean pooling runs on the device (up to %d requests per "
            "step, fused_max_reqs=%d).",
            obj.max_reqs,
            obj.fused_max_reqs,
        )
        return obj

    def __call__(
        self,
        hidden_states: jax.Array,
        pooling_metadata: Any,
        num_scheduled_tokens: np.ndarray,
        aux_hidden_states: Optional[Sequence[jax.Array]] = None,
    ) -> Optional[list]:
        """Pooler output for this step, or None to use the CPU pooler."""
        num_reqs = len(num_scheduled_tokens)
        if not 0 < num_reqs <= self.max_reqs:
            return None
        if any(task != "embed" for task in pooling_metadata.tasks):
            return None
        lens = np.asarray(num_scheduled_tokens, dtype=np.int64)
        # Partial prefills: leave them to the CPU pooler (which rejects mean
        # pooling of partial prompts exactly as before).
        if not np.array_equal(lens, pooling_metadata.prompt_lens.numpy()):
            return None
        ends = np.cumsum(lens)
        if ends[-1] > hidden_states.shape[0]:
            return None

        if (aux_hidden_states is not None and len(aux_hidden_states) == 2
                and num_reqs <= aux_hidden_states[0].shape[0]):
            means_dev, normed_dev = aux_hidden_states
        else:
            bounds = np.zeros((2, _req_bucket(num_reqs)), np.int32)
            bounds[0, :num_reqs] = ends - lens
            bounds[1, :num_reqs] = ends
            means_dev, normed_dev = self._means_and_norm(hidden_states, bounds)

        pooling_params = pooling_metadata.pooling_params
        if (self._can_bypass_cpu_head
                and all(p.dimensions is None for p in pooling_params)):
            flags = [
                self._has_normalize_activation and bool(p.use_activation)
                for p in pooling_params
            ]
            if all(flags):
                arr = np.array(np.asarray(normed_dev)[:num_reqs], copy=True)
                return list(torch.from_numpy(arr))
            if not any(flags):
                arr = np.array(np.asarray(means_dev)[:num_reqs], copy=True)
                return list(torch.from_numpy(arr))

        means = np.asarray(means_dev)[:num_reqs]
        pooled = torch.from_numpy(np.array(means, copy=True))

        # vLLM's pooler on the means as length-1 prompts: the mean of one
        # row is that row exactly, then the embedding head runs as usual.
        ones = np.ones(num_reqs, np.int32)
        metadata = dataclasses.replace(
            pooling_metadata,
            prompt_lens=torch.ones(num_reqs,
                                   dtype=pooling_metadata.prompt_lens.dtype),
            pooling_cursor=None)
        metadata.build_pooling_cursor(ones,
                                      torch.from_numpy(ones),
                                      device=pooled.device)
        return _per_request_list(self.pooler(pooled, metadata))

    def precompile(self, num_tokens_paddings: Sequence[int], hidden_size: int,
                   dtype: Any, sharding: NamedSharding) -> None:
        """Compiles the reduction for every (token bucket, request bucket)."""
        for num_tokens in num_tokens_paddings:
            hidden = jax.device_put(
                jnp.zeros((num_tokens, hidden_size), dtype), sharding)
            for reqs in self._req_buckets(num_tokens):
                if reqs <= self.fused_max_reqs:
                    continue
                bounds = np.zeros((2, reqs), np.int32)
                jax.block_until_ready(self._means_and_norm(hidden, bounds))

    def _req_buckets(self, num_tokens: int):
        # A step of `num_tokens` (padded) tokens holds at most that many
        # requests.
        limit = min(self.max_reqs, _req_bucket(num_tokens))
        reqs = MIN_REQ_BUCKET
        while reqs <= limit:
            yield reqs
            reqs *= 2


def _layer_norm_f32(x: jax.Array, weight: jax.Array, bias: jax.Array,
                    eps: float) -> jax.Array:
    """Two-pass float32 LayerNorm matching PyTorch `nn.LayerNorm`."""
    x = x.astype(jnp.float32)
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
    return ((x - mean) * lax.rsqrt(var + jnp.float32(eps)) *
            weight.astype(jnp.float32) + bias.astype(jnp.float32))


def _apply_classifier_activation(x: jax.Array, activation: str) -> jax.Array:
    if activation == "relu":
        return jax.nn.relu(x)
    if activation == "gelu":
        return jax.nn.gelu(x, approximate=False)
    if activation == "tanh":
        return jnp.tanh(x)
    if activation == "silu":
        return jax.nn.silu(x)
    if activation == "none":
        return x
    raise ValueError(
        f"Unsupported classifier activation {activation!r}; "
        f"expected one of {_VALID_CLASSIFIER_ACTIVATIONS}.")


def classifier_logits_and_probs(
    means: jax.Array,
    kernel: jax.Array,
    bias: jax.Array,
    hidden_stages: Sequence[ClassifierHiddenStage] = (),
    head_config: ClassifierHeadConfig = ClassifierHeadConfig(),
    residual_proj: Optional[ClassifierResidualProj] = None,
) -> tuple[jax.Array, jax.Array]:
    """float32 [R, L] logits and activated scores of a linear or MLP head.

    Runs optional `hidden_stages` (`Linear -> [LayerNorm] -> Activation`),
    optional residual skip from the pooled input (projected via `residual_proj`
    if provided, else identity), and the final linear projection (`kernel`
    `[last_dim, L]`, `bias` `[L]`). Applies sigmoid when `L == 1`
    (single-label / cross-encoder heads) and softmax otherwise, matching
    vLLM's `PoolerClassify`. HIGHEST precision keeps the head in true float32
    on the MXU so scores near a decision threshold match the PyTorch reference.
    """
    x = means.astype(jnp.float32)
    x_in = x
    for idx, stage in enumerate(hidden_stages):
        x = (lax.dot(x,
                     stage.weight.astype(jnp.float32),
                     precision=lax.Precision.HIGHEST,
                     preferred_element_type=jnp.float32) +
             stage.bias.astype(jnp.float32))
        if (stage.norm_weight is None) != (stage.norm_bias is None):
            raise ValueError(
                f"ClassifierHiddenStage[{idx}] must provide both "
                "norm_weight and norm_bias or neither.")
        if stage.norm_weight is not None and stage.norm_bias is not None:
            x = _layer_norm_f32(x, stage.norm_weight, stage.norm_bias,
                                head_config.layer_norm_eps)
        x = _apply_classifier_activation(x, head_config.activation)

    if head_config.use_residual and hidden_stages:
        if residual_proj is not None:
            res = (lax.dot(x_in,
                           residual_proj.weight.astype(jnp.float32),
                           precision=lax.Precision.HIGHEST,
                           preferred_element_type=jnp.float32) +
                   residual_proj.bias.astype(jnp.float32))
            x = x + res
        else:
            if x_in.shape[-1] != x.shape[-1]:
                raise ValueError(
                    "Residual connection without residual_proj requires "
                    f"input dim ({x_in.shape[-1]}) == final hidden dim "
                    f"({x.shape[-1]}).")
            x = x + x_in

    logits = lax.dot(x,
                     kernel.astype(jnp.float32),
                     precision=lax.Precision.HIGHEST,
                     preferred_element_type=jnp.float32)
    logits = logits + bias.astype(jnp.float32)
    probs = (jax.nn.sigmoid(logits)
             if bias.shape[0] == 1 else jax.nn.softmax(logits, axis=-1))
    return logits, probs


def _segment_classify(
    hidden: jax.Array,
    bounds: jax.Array,
    kernel: jax.Array,
    bias: jax.Array,
    hidden_stages: Sequence[ClassifierHiddenStage] = (),
    head_config: ClassifierHeadConfig = ClassifierHeadConfig(),
    residual_proj: Optional[ClassifierResidualProj] = None,
) -> tuple[jax.Array, jax.Array]:
    """Per-request (logits, probs) of a linear/MLP head on segment means."""
    return classifier_logits_and_probs(
        _segment_means(hidden, bounds),
        kernel,
        bias,
        hidden_stages=hidden_stages,
        head_config=head_config,
        residual_proj=residual_proj,
    )


def classify_from_seq_lens(
    hidden: jax.Array,
    seq_lens: jax.Array,
    kernel: jax.Array,
    bias: jax.Array,
    max_reqs: int = FUSED_CLASSIFY_MAX_REQS,
    hidden_stages: Sequence[ClassifierHiddenStage] = (),
    head_config: ClassifierHeadConfig = ClassifierHeadConfig(),
    residual_proj: Optional[ClassifierResidualProj] = None,
) -> tuple[jax.Array, jax.Array]:
    """(logits, probs) [max_reqs, L], fused into the model step's XLA program.

    Same role as `mean_pool_from_seq_lens` for the classify task: the mean
    pooling, head (linear or MLP) and activation run in the encoder's XLA
    launch.
    """
    means = _mean_pool_unnorm_from_seq_lens(hidden, seq_lens, max_reqs)
    return classifier_logits_and_probs(
        means,
        kernel,
        bias,
        hidden_stages=hidden_stages,
        head_config=head_config,
        residual_proj=residual_proj,
    )


class DeviceSeqClassifier:
    """Mean pooling + linear/MLP head + activation on the device (`classify`).

    Drop-in for `DeviceMeanPooler` (same `__call__` / `precompile`), selected
    for models with `supports_device_classifier`. Returns, per request, the
    activated scores (sigmoid for `num_labels == 1`, softmax otherwise — or
    raw logits when the request sets `use_activation=False`) as float32
    [num_labels] CPU tensors, i.e. what vLLM's ClassifierPoolerHead returns.
    Pooler-config score calibration (`logit_mean` / `logit_sigma`) is not
    applied here: steps that need it are left to the CPU pooler.
    """

    def __init__(
        self,
        kernel: jax.Array,
        bias: jax.Array,
        max_num_reqs: int,
        fused_max_reqs: int = 0,
        hidden_stages: Sequence[ClassifierHiddenStage] = (),
        head_config: ClassifierHeadConfig = ClassifierHeadConfig(),
        residual_proj: Optional[ClassifierResidualProj] = None,
    ):
        self.kernel = kernel
        self.bias = bias
        self.hidden_stages = tuple(hidden_stages)
        self.head_config = head_config
        self.residual_proj = residual_proj
        self.max_reqs = min(MAX_DEVICE_POOLING_REQS,
                            _req_bucket(max(max_num_reqs, 1)))
        self.fused_max_reqs = min(max(fused_max_reqs, 0), self.max_reqs)
        self._classify = jax.jit(_segment_classify,
                                 static_argnames=("head_config", ))

    @classmethod
    def maybe_create(
        cls,
        kernel: jax.Array,
        bias: jax.Array,
        mesh: Mesh,
        max_num_reqs: int,
        fused_max_reqs: int = 0,
        calibrated: bool = False,
        pooler: Any = None,
        hidden_stages: Sequence[ClassifierHiddenStage] = (),
        head_config: ClassifierHeadConfig = ClassifierHeadConfig(),
        residual_proj: Optional[ClassifierResidualProj] = None,
    ) -> Optional["DeviceSeqClassifier"]:
        if mesh.size != 1:
            logger.warning(
                "Device classification supports a single-device mesh only "
                "(got %d devices); using vLLM's CPU pooler.", mesh.size)
            return None
        if calibrated:
            logger.warning(
                "Pooler config sets logit_mean/logit_sigma; using vLLM's CPU "
                "pooler for classification.")
            return None
        if pooler is not None:
            from vllm.model_executor.layers.pooler.activations import \
                PoolerClassify
            from vllm.model_executor.layers.pooler.seqwise.methods import \
                MeanPool
            from vllm.model_executor.layers.pooler.seqwise.poolers import \
                SequencePooler

            classify = getattr(pooler, "poolers_by_task", {}).get("classify")
            activation = getattr(getattr(classify, "head", None), "activation",
                                 None)
            if not (isinstance(classify, SequencePooler)
                    and type(classify.pooling) is MeanPool
                    and type(activation) is PoolerClassify):
                logger.warning(
                    "Device classification requires MeanPool + PoolerClassify "
                    "(got pooler=%r, activation=%r); using vLLM's CPU pooler.",
                    classify, activation)
                return None
        obj = cls(
            kernel,
            bias,
            max_num_reqs,
            fused_max_reqs=fused_max_reqs,
            hidden_stages=hidden_stages,
            head_config=head_config,
            residual_proj=residual_proj,
        )
        logger.info(
            "Mean pooling + classifier head run on the device (up to %d "
            "requests per step, fused_max_reqs=%d, num_labels=%d, "
            "hidden_stages=%d).",
            obj.max_reqs,
            obj.fused_max_reqs,
            int(bias.shape[0]),
            len(obj.hidden_stages),
        )
        return obj

    def __call__(
        self,
        hidden_states: jax.Array,
        pooling_metadata: Any,
        num_scheduled_tokens: np.ndarray,
        aux_hidden_states: Optional[Sequence[jax.Array]] = None,
    ) -> Optional[list]:
        """Pooler output for this step, or None to use the CPU pooler."""
        num_reqs = len(num_scheduled_tokens)
        if not 0 < num_reqs <= self.max_reqs:
            return None
        if any(task != "classify" for task in pooling_metadata.tasks):
            return None
        lens = np.asarray(num_scheduled_tokens, dtype=np.int64)
        # Partial prefills: leave them to the CPU pooler.
        if not np.array_equal(lens, pooling_metadata.prompt_lens.numpy()):
            return None
        ends = np.cumsum(lens)
        if ends[-1] > hidden_states.shape[0]:
            return None

        if (aux_hidden_states is not None and len(aux_hidden_states) == 2
                and num_reqs <= aux_hidden_states[0].shape[0]):
            logits_dev, probs_dev = aux_hidden_states
        else:
            bounds = np.zeros((2, _req_bucket(num_reqs)), np.int32)
            bounds[0, :num_reqs] = ends - lens
            bounds[1, :num_reqs] = ends
            logits_dev, probs_dev = self._classify(
                hidden_states,
                bounds,
                self.kernel,
                self.bias,
                hidden_stages=self.hidden_stages,
                head_config=self.head_config,
                residual_proj=self.residual_proj,
            )

        # Same rule as vLLM's ClassifierPoolerHead: activation iff
        # bool(use_activation) (the serving layer resolves None to the
        # pooler default before requests reach the runner).
        use_act = [
            bool(getattr(p, "use_activation", None))
            for p in pooling_metadata.pooling_params
        ]
        if all(use_act):
            arr = np.array(np.asarray(probs_dev)[:num_reqs], copy=True)
        elif not any(use_act):
            arr = np.array(np.asarray(logits_dev)[:num_reqs], copy=True)
        else:
            probs = np.asarray(probs_dev)[:num_reqs]
            logits = np.asarray(logits_dev)[:num_reqs]
            arr = np.where(np.asarray(use_act)[:, None], probs, logits)
        return list(torch.from_numpy(np.ascontiguousarray(arr)))

    def precompile(self, num_tokens_paddings: Sequence[int], hidden_size: int,
                   dtype: Any, sharding: NamedSharding) -> None:
        """Compiles the standalone (non-fused) path for every bucket pair."""
        for num_tokens in num_tokens_paddings:
            hidden = jax.device_put(
                jnp.zeros((num_tokens, hidden_size), dtype), sharding)
            limit = min(self.max_reqs, _req_bucket(num_tokens))
            reqs = MIN_REQ_BUCKET
            while reqs <= limit:
                if reqs > self.fused_max_reqs:
                    bounds = np.zeros((2, reqs), np.int32)
                    jax.block_until_ready(
                        self._classify(
                            hidden,
                            bounds,
                            self.kernel,
                            self.bias,
                            hidden_stages=self.hidden_stages,
                            head_config=self.head_config,
                            residual_proj=self.residual_proj,
                        ))
                reqs *= 2
