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
"""JAX-native JinaBert (jina-embeddings-v2) encoder-only model.

Implements the "JinaBert" architecture (`jinaai/jina-bert-implementation`):
a BERT variant with symmetric encoder ALiBi (no position embeddings),
GEGLU feed-forward, and post-LayerNorm — e.g.
`jinaai/jina-embeddings-v2-small-en`.

Runs prefill-only under `--runner pooling` and never reads or writes the KV
cache. `JinaBertForMaskedLM` serves embeddings (`--convert embed`) and
`JinaBertForSequenceClassification` serves `/classify` (`--convert
classify`). Mean pooling, and the classification head, run on the TPU by
default (`tpu_inference/models/common/pooling.py`, wired up in
model_loader).

Module attribute names deliberately mirror the HF checkpoint tensor names
(`embeddings.word_embeddings.weight`,
`encoder.layer.N.attention.self.query.weight`, `...mlp.gated_layers.weight`,
etc.) so that `JaxAutoWeightsLoader` matches them without a rename table.

By default the whole encoder stack runs as one Pallas TPU megakernel
(`tpu_inference/kernels/jina_bert_megakernel`, see its README for the design
and matmul precision) for every step of at most `MAX_TOKENS` (2048) tokens.
Longer multi-request steps whose individual requests are each at most
`MAX_TOKENS` tokens run via contiguous Next-Fit chunked megakernel calls
(controlled by `JINA_BERT_MEGAKERNEL_CHUNKING=1`). Steps containing a single
request longer than `MAX_TOKENS` tokens, steps with chunking disabled, and
every step with `USE_JINA_BERT_MEGAKERNEL=0` run the per-layer XLA path (XLA
matmuls and the encoder flash-attention kernel, which computes the ALiBi bias
in-kernel). The per-layer path is also used wherever the megakernel does not
apply (more than one device, a non-float32 dtype, other head/MLP geometries,
or models too large for its VMEM budget).
"""

import functools
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
from flax import nnx
from jax.sharding import Mesh
from vllm.config import VllmConfig

from tpu_inference import envs, utils
from tpu_inference.kernels.jina_bert_megakernel import (
    MAX_TOKENS, JinaBertPackedWeights, clip_seq_lens,
    jina_bert_encoder_megakernel, jina_bert_encoder_megakernel_chunked,
    pack_jina_bert_weights, unsupported_geometry_reason,
    unsupported_vmem_reason)
from tpu_inference.layers.common.attention_interface import \
    encoder_only_attention
from tpu_inference.layers.common.attention_metadata import AttentionMetadata
from tpu_inference.layers.jax import JaxModule, JaxModuleList
from tpu_inference.layers.jax.embed import JaxEmbed
from tpu_inference.layers.jax.linear import JaxEinsum, JaxLinear
from tpu_inference.layers.jax.norm import JaxLayerNorm
from tpu_inference.logger import init_logger
from tpu_inference.models.common.pooling import (ClassifierHeadConfig,
                                                 ClassifierHeadParams,
                                                 ClassifierHiddenStage,
                                                 ClassifierResidualProj)
from tpu_inference.models.jax.jax_intermediate_tensor import \
    JaxIntermediateTensors
from tpu_inference.models.jax.utils.weight_utils import (
    LoadableWithIterator, load_nnx_param_from_reshaped_torch)

logger = init_logger(__name__)

init_fn = nnx.initializers.uniform()


def get_alibi_slopes(n_heads: int) -> List[float]:
    """Standard ALiBi head slopes (geometric sequence), incl. non-power-of-2.

    Matches `_get_alibi_head_slopes` in the JinaBert reference implementation.
    """

    def slopes_power_of_2(n):
        start = 2**(-(2**-(math.log2(n) - 3)))
        ratio = start
        return [start * ratio**i for i in range(n)]

    if math.log2(n_heads).is_integer():
        return slopes_power_of_2(n_heads)
    closest_power_of_2 = 2**math.floor(math.log2(n_heads))
    return (slopes_power_of_2(closest_power_of_2) + get_alibi_slopes(
        2 * closest_power_of_2)[0::2][:n_heads - closest_power_of_2])


def _set_weight_loader(param: nnx.Param,
                       param_name: str,
                       reshape_dims: Optional[Tuple[int, ...]] = None,
                       permute_dims: Optional[Tuple[int, ...]] = None) -> None:
    """Attach an explicit HF->JAX weight loader to a param.

    Needed where the auto-loader's name-based heuristics (q_proj/o_proj/
    embed_tokens) don't match the HF BERT-style names used here.
    """
    param.set_metadata(
        "weight_loader",
        functools.partial(load_nnx_param_from_reshaped_torch,
                          reshape_dims=reshape_dims,
                          permute_dims=permute_dims,
                          param_name=param_name))


class JinaBertEmbeddings(JaxModule):
    """word + token_type embeddings -> LayerNorm. No position embeddings."""

    def __init__(self, config, dtype: jnp.dtype, rng: nnx.Rngs):
        self.word_embeddings = JaxEmbed(
            num_embeddings=config.vocab_size,
            features=config.hidden_size,
            dtype=dtype,
            embedding_init=nnx.with_partitioning(init_fn, ("model", None)),
            rngs=rng,
        )
        self.token_type_embeddings = JaxEmbed(
            num_embeddings=config.type_vocab_size,
            features=config.hidden_size,
            dtype=dtype,
            embedding_init=nnx.with_partitioning(init_fn, (None, None)),
            rngs=rng,
        )
        self.LayerNorm = JaxLayerNorm(
            num_features=config.hidden_size,
            epsilon=config.layer_norm_eps,
            dtype=dtype,
            rngs=rng,
        )
        # Embedding tables must be loaded as-is (no 2D transpose).
        _set_weight_loader(self.word_embeddings.weight,
                           "embeddings.word_embeddings.weight",
                           permute_dims=(0, 1))
        _set_weight_loader(self.token_type_embeddings.weight,
                           "embeddings.token_type_embeddings.weight",
                           permute_dims=(0, 1))

    def __call__(self, input_ids: jax.Array) -> jax.Array:
        x = self.word_embeddings(input_ids)
        # Embedding use: token_type_ids are all zeros -> row 0 broadcast.
        x = x + self.token_type_embeddings.weight.value[0]
        return self.LayerNorm(x)


class JinaBertSelfAttention(JaxModule):
    """QKV projections + encoder-only flash attention with ALiBi bias."""

    def __init__(self, config, dtype: jnp.dtype, rng: nnx.Rngs, mesh: Mesh,
                 prefix: str):
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim_original = self.hidden_size // self.num_heads
        self.head_dim = utils.get_padded_head_dim(self.head_dim_original)
        sharding_size = mesh.shape["model"]
        self.num_heads = utils.get_padded_num_heads(self.num_heads,
                                                    sharding_size)
        self.mesh = mesh

        def qkv(name):
            proj = JaxEinsum(
                "TD,DNH->TNH",
                (self.hidden_size, self.num_heads, self.head_dim),
                bias_shape=(self.num_heads, self.head_dim),
                dtype=dtype,
                kernel_init=nnx.with_partitioning(init_fn,
                                                  (None, "model", None)),
                bias_init=nnx.with_partitioning(init_fn, ("model", None)),
                rngs=rng,
                prefix=f"{prefix}.{name}",
            )
            # HF: [N*H, D] -> reshape (N, H, D) -> permute to (D, N, H).
            _set_weight_loader(proj.weight,
                               f"{prefix}.{name}.weight",
                               reshape_dims=(self.num_heads, self.head_dim,
                                             self.hidden_size),
                               permute_dims=(2, 0, 1))
            _set_weight_loader(proj.bias,
                               f"{prefix}.{name}.bias",
                               reshape_dims=(self.num_heads, self.head_dim),
                               permute_dims=(0, 1))
            return proj

        self.query = qkv("query")
        self.key = qkv("key")
        self.value = qkv("value")

        # Constant per-head ALiBi slopes; a plain tuple of floats so Flax
        # treats it as static (arrays in static attributes are rejected by
        # Flax >= 0.12 pytree checks).
        self.alibi_slopes = tuple(get_alibi_slopes(self.num_heads))

    def __call__(self, x: jax.Array,
                 attention_metadata: AttentionMetadata) -> jax.Array:
        q = self.query(x)  # [T, N, H]
        k = self.key(x)
        v = self.value(x)
        return encoder_only_attention(
            q,
            k,
            v,
            attention_metadata,
            self.mesh,
            sm_scale=self.head_dim_original**-0.5,
            alibi_slopes=jnp.asarray(self.alibi_slopes, dtype=jnp.float32),
        )


class JinaBertSelfOutput(JaxModule):
    """attention output dense + residual + post-LayerNorm."""

    def __init__(self, config, dtype: jnp.dtype, rng: nnx.Rngs, num_heads: int,
                 head_dim: int, prefix: str):
        hidden_size = config.hidden_size
        self.dense = JaxEinsum(
            "TNH,NHD->TD",
            (num_heads, head_dim, hidden_size),
            bias_shape=(hidden_size, ),
            dtype=dtype,
            kernel_init=nnx.with_partitioning(init_fn, ("model", None, None)),
            bias_init=nnx.with_partitioning(init_fn, (None, )),
            rngs=rng,
            prefix=prefix + ".dense",
        )
        # HF: [D_out, N*H] -> reshape (D, N, H) -> permute to (N, H, D).
        _set_weight_loader(self.dense.weight,
                           f"{prefix}.dense.weight",
                           reshape_dims=(hidden_size, num_heads, head_dim),
                           permute_dims=(1, 2, 0))
        self.LayerNorm = JaxLayerNorm(
            num_features=hidden_size,
            epsilon=config.layer_norm_eps,
            dtype=dtype,
            rngs=rng,
        )

    def __call__(self, x: jax.Array, residual: jax.Array) -> jax.Array:
        return self.LayerNorm(self.dense(x) + residual)


class JinaBertAttention(JaxModule):

    def __init__(self, config, dtype: jnp.dtype, rng: nnx.Rngs, mesh: Mesh,
                 prefix: str):
        self_attention = JinaBertSelfAttention(config,
                                               dtype,
                                               rng,
                                               mesh,
                                               prefix=prefix + ".self")
        # HF checkpoint path is `attention.self.*`; `self` is a valid
        # attribute name in Python.
        setattr(self, "self", self_attention)
        self.output = JinaBertSelfOutput(
            config,
            dtype,
            rng,
            num_heads=self_attention.num_heads,
            head_dim=self_attention.head_dim,
            prefix=prefix + ".output",
        )

    def __call__(self, x: jax.Array,
                 attention_metadata: AttentionMetadata) -> jax.Array:
        attn = getattr(self, "self")(x, attention_metadata)
        return self.output(attn, x)


class JinaBertGLUMLP(JaxModule):
    """GEGLU MLP with internal residual + post-LayerNorm.

    forward: x -> gated_layers -> gelu(first half) * second half -> wo
             -> LayerNorm(out + x)
    """

    def __init__(self, config, dtype: jnp.dtype, rng: nnx.Rngs, prefix: str):
        hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        assert getattr(config, "feed_forward_type", "geglu") == "geglu", (
            "Only feed_forward_type='geglu' is supported")
        self.gated_layers = JaxLinear(
            hidden_size,
            2 * self.intermediate_size,
            use_bias=False,
            dtype=dtype,
            kernel_init=nnx.with_partitioning(init_fn, (None, "model")),
            rngs=rng,
            prefix=prefix + ".gated_layers",
        )
        self.wo = JaxLinear(
            self.intermediate_size,
            hidden_size,
            use_bias=True,
            dtype=dtype,
            kernel_init=nnx.with_partitioning(init_fn, ("model", None)),
            bias_init=nnx.with_partitioning(init_fn, (None, )),
            rngs=rng,
            prefix=prefix + ".wo",
        )
        self.layernorm = JaxLayerNorm(
            num_features=hidden_size,
            epsilon=config.layer_norm_eps,
            dtype=dtype,
            rngs=rng,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        residual = x
        h = self.gated_layers(x)
        gated = h[..., :self.intermediate_size]
        non_gated = h[..., self.intermediate_size:]
        # HF reference uses torch.nn.GELU() (exact erf form).
        h = jax.nn.gelu(gated, approximate=False) * non_gated
        h = self.wo(h)
        return self.layernorm(h + residual)


class JinaBertLayer(JaxModule):

    def __init__(self, config, dtype: jnp.dtype, rng: nnx.Rngs, mesh: Mesh,
                 prefix: str):
        self.attention = JinaBertAttention(config,
                                           dtype,
                                           rng,
                                           mesh,
                                           prefix=prefix + ".attention")
        self.mlp = JinaBertGLUMLP(config, dtype, rng, prefix=prefix + ".mlp")

    def __call__(self, x: jax.Array,
                 attention_metadata: AttentionMetadata) -> jax.Array:
        x = self.attention(x, attention_metadata)
        return self.mlp(x)


class JinaBertMegakernelWeight(nnx.Variable):
    """Derived, re-laid-out encoder weights consumed by the megakernel.

    Built from the loaded params by `JinaBertEncoder.pack_megakernel_weights`.
    Deliberately not an `nnx.Param`: it is not a checkpoint tensor, and
    checkpoint loaders (and vLLM's "weights not initialized from checkpoint"
    check) only look at `nnx.Param`s.
    """


def _megakernel_unsupported_reason(
        config,
        dtype: Any,
        mesh: Mesh,
        precision: str,
        version: Optional[str] = None,
        max_tokens: int = MAX_TOKENS) -> Optional[str]:
    """Why the encoder megakernel can't serve this model (None if it can)."""
    if mesh.size != 1:
        return (f"it runs on a single chip (TP=1) but the mesh has "
                f"{mesh.size} devices")
    if utils.to_jax_dtype(dtype) != jnp.float32:
        return (f"it is float32-only but the model dtype is "
                f"{utils.to_jax_dtype(dtype)}")
    head_dim = config.hidden_size // config.num_attention_heads
    if utils.get_padded_head_dim(head_dim) != head_dim:
        return f"head_dim={head_dim} is padded to a different size"
    reason = unsupported_geometry_reason(
        hidden_size=config.hidden_size,
        num_heads=config.num_attention_heads,
        intermediate_size=config.intermediate_size)
    if reason is not None:
        return reason
    # VMEM use grows with the step size: check the largest chunk accepted.
    return unsupported_vmem_reason(max_tokens,
                                   hidden_size=config.hidden_size,
                                   num_heads=config.num_attention_heads,
                                   intermediate_size=config.intermediate_size,
                                   num_layers=config.num_hidden_layers,
                                   precision=precision,
                                   version=version)


def _positive_int(value: Any) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


class JinaBertEncoder(JaxModule):
    """The encoder layer stack.

    Runs as a single Pallas megakernel covering every layer (default) for
    steps of at most `MAX_TOKENS` tokens, as contiguous Next-Fit chunks of at
    most `MAX_TOKENS` tokens for longer multi-request steps when
    `JINA_BERT_MEGAKERNEL_CHUNKING=1` (statically when
    `max_model_len <= MAX_TOKENS`, or via a `lax.cond` guard on per-request
    lengths otherwise), and layer by layer with XLA + the encoder
    flash-attention kernel when a request exceeds `MAX_TOKENS`, chunking is
    disabled, `USE_JINA_BERT_MEGAKERNEL=0`, or the megakernel does not apply.
    Both paths use the same per-layer params; the megakernel additionally uses
    a packed copy built after loading (`pack_megakernel_weights`).
    """

    def __init__(self,
                 config,
                 dtype: jnp.dtype,
                 rng: nnx.Rngs,
                 mesh: Mesh,
                 prefix: str,
                 max_num_batched_tokens: Optional[int] = None,
                 max_model_len: Optional[int] = None):
        # nnx.List container: Flax >= 0.12 rejects plain Python lists of
        # modules as pytree attributes.
        self.layer = JaxModuleList([
            JinaBertLayer(config,
                          dtype,
                          rng,
                          mesh,
                          prefix=f"{prefix}.layer.{i}")
            for i in range(config.num_hidden_layers)
        ])
        self.mesh = mesh
        self.alibi_slopes = tuple(get_alibi_slopes(config.num_attention_heads))
        self.layer_norm_eps = float(config.layer_norm_eps)
        self.max_model_len = _positive_int(max_model_len)
        self.megakernel_precision = envs.JINA_BERT_MEGAKERNEL_PRECISION
        self.megakernel_version = envs.JINA_BERT_MEGAKERNEL_VERSION
        self.megakernel_chunking = bool(envs.JINA_BERT_MEGAKERNEL_CHUNKING)
        self.use_megakernel = False
        if envs.USE_JINA_BERT_MEGAKERNEL:
            self._configure_megakernel(config, dtype, mesh,
                                       _positive_int(max_num_batched_tokens))

    def _configure_megakernel(
        self,
        config,
        dtype: jnp.dtype,
        mesh: Mesh,
        max_num_batched_tokens: Optional[int],
    ) -> None:
        check_tokens = (min(MAX_TOKENS, max_num_batched_tokens)
                        if max_num_batched_tokens is not None else MAX_TOKENS)
        reason = _megakernel_unsupported_reason(config,
                                                dtype,
                                                mesh,
                                                self.megakernel_precision,
                                                self.megakernel_version,
                                                max_tokens=check_tokens)
        if reason is not None and self.megakernel_version != "v1":
            # E.g. v2's buffers don't fit VMEM: v1's may.
            v1_reason = _megakernel_unsupported_reason(
                config,
                dtype,
                mesh,
                self.megakernel_precision,
                "v1",
                max_tokens=check_tokens)
            if v1_reason is None:
                logger.warning_once(
                    "JinaBert encoder megakernel "
                    f"{self.megakernel_version} not used: {reason}. "
                    "Using megakernel v1.")
                self.megakernel_version = "v1"
                reason = None
        if reason is not None:
            logger.warning_once(
                f"JinaBert encoder megakernel not used: {reason}. "
                "Falling back to the per-layer XLA path.")
            return

        self.use_megakernel = True
        logger.info_once(
            "JinaBert encoder: using the Pallas megakernel (matmul "
            f"precision={self.megakernel_precision!r}, kernel "
            f"version={self.megakernel_version!r}).")
        if (max_num_batched_tokens is not None
                and max_num_batched_tokens > MAX_TOKENS):
            self._log_batched_tokens_mode(max_num_batched_tokens)

    def _log_batched_tokens_mode(self, max_num_batched_tokens: int) -> None:
        if not self.megakernel_chunking:
            logger.info_once(
                "JinaBert encoder: max_num_batched_tokens="
                f"{max_num_batched_tokens} with "
                "JINA_BERT_MEGAKERNEL_CHUNKING=0; steps over "
                f"{MAX_TOKENS} tokens use the per-layer XLA path.")
        elif (self.max_model_len is not None
              and self.max_model_len <= MAX_TOKENS):
            logger.info_once(
                "JinaBert encoder: max_num_batched_tokens="
                f"{max_num_batched_tokens} with max_model_len="
                f"{self.max_model_len} <= {MAX_TOKENS}; steps over "
                f"{MAX_TOKENS} tokens run via chunked megakernel "
                f"({MAX_TOKENS}-token chunks).")
        else:
            logger.info_once(
                "JinaBert encoder: max_num_batched_tokens="
                f"{max_num_batched_tokens} exceeds the megakernel's "
                f"{MAX_TOKENS}-token chunk size; steps with all requests <= "
                f"{MAX_TOKENS} tokens run via chunked megakernel, steps with "
                "a longer request use the per-layer XLA path.")

    def __call__(self, x: jax.Array,
                 attention_metadata: AttentionMetadata) -> jax.Array:

        def _run_xla(x_in: jax.Array) -> jax.Array:
            for layer in self.layer:
                x_in = layer(x_in, attention_metadata)
            return x_in

        if not self.use_megakernel:
            return _run_xla(x)

        # x.shape[0] is the (static) padded token count of the step.
        num_tokens = x.shape[0]
        if num_tokens <= MAX_TOKENS:
            return jina_bert_encoder_megakernel(
                x,
                attention_metadata.seq_lens,
                self._megakernel_weights(),
                alibi_slopes=self.alibi_slopes,
                eps=self.layer_norm_eps,
                precision=self.megakernel_precision,
                mesh=self.mesh,
                version=self.megakernel_version,
            )

        if not self.megakernel_chunking:
            return _run_xla(x)

        def _run_chunked(x_in: jax.Array) -> jax.Array:
            return jina_bert_encoder_megakernel_chunked(
                x_in,
                attention_metadata.seq_lens,
                self._megakernel_weights(),
                alibi_slopes=self.alibi_slopes,
                eps=self.layer_norm_eps,
                precision=self.megakernel_precision,
                mesh=self.mesh,
                version=self.megakernel_version,
                chunk_size=MAX_TOKENS,
            )

        if (self.max_model_len is not None
                and self.max_model_len <= MAX_TOKENS):
            return _run_chunked(x)

        eff_lens, _ = clip_seq_lens(attention_metadata.seq_lens, num_tokens)
        fits_chunks = (jnp.max(eff_lens) <= MAX_TOKENS
                       if eff_lens.shape[0] > 0 else jnp.bool_(True))
        if not isinstance(fits_chunks, jax.core.Tracer):
            return _run_chunked(x) if bool(fits_chunks) else _run_xla(x)
        return jax.lax.cond(fits_chunks, _run_chunked, _run_xla, x)

    def _layer_params(self) -> List[Dict[str, jax.Array]]:
        """Per-layer params, keyed as `pack_jina_bert_weights` expects."""
        params = []
        for layer in self.layer:
            attn = getattr(layer.attention, "self")
            out = layer.attention.output
            mlp = layer.mlp
            params.append({
                "q_w": attn.query.weight.value,
                "q_b": attn.query.bias.value,
                "k_w": attn.key.weight.value,
                "k_b": attn.key.bias.value,
                "v_w": attn.value.weight.value,
                "v_b": attn.value.bias.value,
                "o_w": out.dense.weight.value,
                "o_b": out.dense.bias.value,
                "ln1_g": out.LayerNorm.weight.value,
                "ln1_b": out.LayerNorm.bias.value,
                "gate_w": mlp.gated_layers.weight.value,
                "down_w": mlp.wo.weight.value,
                "down_b": mlp.wo.bias.value,
                "ln2_g": mlp.layernorm.weight.value,
                "ln2_b": mlp.layernorm.bias.value,
            })
        return params

    def pack_megakernel_weights(self) -> None:
        """Builds the megakernel weight layout from the loaded params.

        Called once after checkpoint loading. The per-layer params are left
        as loaded; this adds a derived copy with Q/K/V fused, the
        1/sqrt(head_dim) softmax scale folded into Q (exact: a power of two),
        layers stacked, and matmul weights cast to the MXU operand dtype of
        the selected precision (bf16 for "default", fp32 for "highest").
        """
        if not self.use_megakernel:
            return
        packed = pack_jina_bert_weights(self._layer_params(),
                                        precision=self.megakernel_precision)
        for name, value in packed._asdict().items():
            setattr(self, f"megakernel_{name}",
                    JinaBertMegakernelWeight(value))

    def _megakernel_weights(self) -> JinaBertPackedWeights:
        variables = [
            getattr(self, f"megakernel_{name}", None)
            for name in JinaBertPackedWeights._fields
        ]
        if all(v is not None for v in variables):
            return JinaBertPackedWeights(*(v.value for v in variables))
        # Weights did not go through JinaBertForMaskedLM.load_weights (e.g.
        # --load-format dummy): re-lay them out inside the step instead.
        logger.warning_once(
            "JinaBert megakernel weights were not packed at load time; "
            "packing them inside every step instead (extra HBM traffic).")
        return pack_jina_bert_weights(self._layer_params(),
                                      precision=self.megakernel_precision)


class JinaBertModel(JaxModule):

    def __init__(self, vllm_config: VllmConfig, rng: nnx.Rngs, mesh: Mesh):
        config = vllm_config.model_config.hf_config
        dtype = vllm_config.model_config.dtype
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        self.embeddings = JinaBertEmbeddings(config, dtype, rng)
        self.encoder = JinaBertEncoder(
            config,
            dtype,
            rng,
            mesh,
            prefix="encoder",
            max_num_batched_tokens=getattr(scheduler_config,
                                           "max_num_batched_tokens", None),
            max_model_len=getattr(vllm_config.model_config, "max_model_len",
                                  None))

    def __call__(self, input_ids: jax.Array,
                 attention_metadata: AttentionMetadata) -> jax.Array:
        x = self.embeddings(input_ids)
        return self.encoder(x, attention_metadata)


class JinaBertForMaskedLM(JaxModule, LoadableWithIterator):
    """Embedding-only JinaBert ("JinaBertForMaskedLM" arch string).

    The MLM head (`cls.*`) and the (unused) BERT tanh pooler are not
    instantiated; the model returns per-token hidden states, which are mean
    pooled on the device (or by vLLM's CPU pooler, see below).
    """

    # vLLM registry inspection: this model only supports the pooling runner.
    is_pooling_model = True
    # Mean pooling runs on the device unless JINA_BERT_DEVICE_POOLING=0 (see
    # tpu_inference/models/common/pooling.py); vLLM's CPU pooler otherwise.
    supports_device_mean_pooling = True

    def __init__(self, vllm_config: VllmConfig, rng_key: jax.Array,
                 mesh: Mesh) -> None:
        self.vllm_config = vllm_config
        self.mesh = mesh
        rng = nnx.Rngs(rng_key)
        self.model = JinaBertModel(vllm_config, rng, mesh)

    def __call__(
        self,
        kv_caches: List[jax.Array],
        input_ids: jax.Array,
        attention_metadata: AttentionMetadata,
        inputs_embeds: Optional[jax.Array] = None,
        _input_positions=None,
        _layer_name_to_kv_cache=None,
        _lora_metadata=None,
        intermediate_tensors: Optional[JaxIntermediateTensors] = None,
        is_first_rank: bool = True,
        is_last_rank: bool = True,
        *args,
    ) -> Tuple[List[jax.Array], jax.Array, List[jax.Array],
               Optional[jax.Array]]:
        assert inputs_embeds is None, (
            "JinaBert does not support external input embeddings")
        hidden_states = self.model(input_ids, attention_metadata)
        # Encoder-only: kv_caches pass through untouched.
        return kv_caches, hidden_states, [], None

    def load_weights(self, weights):
        """Strip optional 'bert.' prefixes and drop MLM-head/pooler weights,
        then delegate to the standard JAX auto-loader. Afterwards, build the
        encoder megakernel's packed weight layout (if the megakernel is on)."""
        from tpu_inference.models.jax.utils.weight_utils import \
            JaxAutoWeightsLoader
        from tpu_inference.utils import to_torch_dtype

        # The published jina-embeddings-v2 safetensors are float16 while the
        # model params follow --dtype (float32/bfloat16); cast on load.
        torch_dtype = to_torch_dtype(self.vllm_config.model_config.dtype)

        def _filtered(weights_iter):
            for name, weight in weights_iter:
                if name.startswith("bert."):
                    name = name[len("bert."):]
                if name.startswith("cls.") or name.startswith("pooler."):
                    continue
                # Sequence-classification head (subclass): kept in float32.
                if name.startswith((
                        "classifier.",
                        "classifier_hidden.",
                        "classifier_residual_proj.",
                )):
                    yield name, weight.float()
                    continue
                yield name, weight.to(torch_dtype)

        loader = JaxAutoWeightsLoader(self, skip_prefixes=None)
        loaded = loader.load_weights(_filtered(weights))
        self.model.encoder.pack_megakernel_weights()
        return loaded


class JinaBertClassifierHiddenLayer(JaxModule):
    """One hidden stage of an MLP classification head: Linear -> [LayerNorm]."""

    def __init__(self, in_features: int, out_features: int,
                 use_layer_norm: bool, layer_norm_eps: float, rng: nnx.Rngs,
                 prefix: str):
        self.linear = JaxLinear(
            in_features,
            out_features,
            use_bias=True,
            dtype=jnp.float32,
            kernel_init=nnx.with_partitioning(init_fn, (None, None)),
            bias_init=nnx.with_partitioning(init_fn, (None, )),
            rngs=rng,
            prefix=f"{prefix}.linear",
        )
        # Explicit transpose so square matrices (e.g. 512x512) always convert
        # from HF [out, in] to JAX [in, out].
        _set_weight_loader(self.linear.weight,
                           f"{prefix}.linear.weight",
                           permute_dims=(1, 0))
        if use_layer_norm:
            self.layer_norm: Optional[JaxLayerNorm] = JaxLayerNorm(
                num_features=out_features,
                epsilon=layer_norm_eps,
                dtype=jnp.float32,
                rngs=rng,
            )
        else:
            self.layer_norm = None


class JinaBertForSequenceClassification(JinaBertForMaskedLM):
    """JinaBert + mean pooling + linear/MLP head ("...ForSequenceClassification").

    Serve with `--runner pooling --convert classify` (required: vLLM resolves
    `--convert auto` to "none" for registered pooling architectures):
    `/classify` returns activated scores (sigmoid for 1 label, softmax
    otherwise) of `head(mean_pool(hidden))`. By default the head is a single
    linear layer (`classifier.weight` [num_labels, hidden], `classifier.bias`
    [num_labels]). Optional config attributes (`cls_hidden_dims`,
    `classifier_activation`, `classifier_use_layer_norm`,
    `classifier_layer_norm_eps`, `classifier_use_residual`) enable a
    multi-layer MLP head (`classifier_hidden.i.{linear,layer_norm}.*` and
    optional `classifier_residual_proj.*`). All head weights are kept in
    float32 and applied at HIGHEST matmul precision whatever the encoder dtype,
    so scores near a decision threshold match the PyTorch reference. With
    device pooling (default) the mean pooling, head and activation are computed
    on the TPU (fused into the model step for <= FUSED_CLASSIFY_MAX_REQS
    requests), and only [num_requests, num_labels] is copied to the host.
    """

    supports_device_classifier = True

    def __init__(self, vllm_config: VllmConfig, rng_key: jax.Array,
                 mesh: Mesh) -> None:
        super().__init__(vllm_config, rng_key, mesh)
        config = vllm_config.model_config.hf_config
        self.num_labels = int(getattr(config, "num_labels", 2))

        raw_hidden_dims = getattr(config, "cls_hidden_dims", None)
        if raw_hidden_dims is None:
            self.cls_hidden_dims: Tuple[int, ...] = ()
        else:
            if (isinstance(raw_hidden_dims, (str, bytes, bytearray))
                    or not isinstance(raw_hidden_dims, Sequence)):
                raise ValueError(
                    "cls_hidden_dims must be a sequence of positive ints, "
                    f"got {raw_hidden_dims!r}.")
            parsed_dims: List[int] = []
            for dim in raw_hidden_dims:
                if isinstance(dim, bool) or not isinstance(dim,
                                                           int) or dim <= 0:
                    raise ValueError(
                        "cls_hidden_dims entries must be positive ints, "
                        f"got {dim!r} in {raw_hidden_dims!r}.")
                parsed_dims.append(dim)
            self.cls_hidden_dims = tuple(parsed_dims)

        activation = getattr(config, "classifier_activation", "relu")
        use_layer_norm = getattr(config, "classifier_use_layer_norm", True)
        if not isinstance(use_layer_norm, bool):
            raise ValueError("classifier_use_layer_norm must be a bool, "
                             f"got {use_layer_norm!r}.")
        layer_norm_eps = getattr(config, "classifier_layer_norm_eps", 1e-5)
        use_residual = getattr(config, "classifier_use_residual", False)
        if not isinstance(use_residual, bool):
            raise ValueError("classifier_use_residual must be a bool, "
                             f"got {use_residual!r}.")
        self._classifier_head_config = ClassifierHeadConfig(
            activation=activation,
            layer_norm_eps=layer_norm_eps,
            use_residual=bool(use_residual and bool(self.cls_hidden_dims)),
        )

        rng = nnx.Rngs(rng_key)
        hidden_size = int(config.hidden_size)
        prev_dim = hidden_size
        hidden_layers: List[JinaBertClassifierHiddenLayer] = []
        for idx, dim in enumerate(self.cls_hidden_dims):
            hidden_layers.append(
                JinaBertClassifierHiddenLayer(
                    in_features=prev_dim,
                    out_features=dim,
                    use_layer_norm=use_layer_norm,
                    layer_norm_eps=self._classifier_head_config.layer_norm_eps,
                    rng=rng,
                    prefix=f"classifier_hidden.{idx}",
                ))
            prev_dim = dim
        self.classifier_hidden = JaxModuleList(hidden_layers)

        if self._classifier_head_config.use_residual and hidden_size != prev_dim:
            self.classifier_residual_proj: Optional[JaxLinear] = JaxLinear(
                hidden_size,
                prev_dim,
                use_bias=True,
                dtype=jnp.float32,
                kernel_init=nnx.with_partitioning(init_fn, (None, None)),
                bias_init=nnx.with_partitioning(init_fn, (None, )),
                rngs=rng,
                prefix="classifier_residual_proj",
            )
            _set_weight_loader(self.classifier_residual_proj.weight,
                               "classifier_residual_proj.weight",
                               permute_dims=(1, 0))
        else:
            self.classifier_residual_proj = None

        self.classifier = JaxLinear(
            prev_dim,
            self.num_labels,
            use_bias=True,
            dtype=jnp.float32,
            kernel_init=nnx.with_partitioning(init_fn, (None, None)),
            bias_init=nnx.with_partitioning(init_fn, (None, )),
            rngs=rng,
            prefix="classifier",
        )
        _set_weight_loader(self.classifier.weight,
                           "classifier.weight",
                           permute_dims=(1, 0))

    def classifier_params(self) -> Tuple[jax.Array, jax.Array]:
        """(kernel [last_dim, num_labels], bias [num_labels]) as float32."""
        return (self.classifier.weight[...].astype(jnp.float32),
                self.classifier.bias[...].astype(jnp.float32))

    def classifier_head_params(self) -> ClassifierHeadParams:
        """Full classification head params (hidden stages, optional residual
        projection, and final linear classifier) as float32."""
        stages: List[ClassifierHiddenStage] = []
        for layer in self.classifier_hidden:
            norm = layer.layer_norm
            stages.append(
                ClassifierHiddenStage(
                    weight=layer.linear.weight[...].astype(jnp.float32),
                    bias=layer.linear.bias[...].astype(jnp.float32),
                    norm_weight=(norm.weight[...].astype(jnp.float32)
                                 if norm is not None else None),
                    norm_bias=(norm.bias[...].astype(jnp.float32)
                               if norm is not None else None),
                ))
        residual_proj = None
        if self.classifier_residual_proj is not None:
            residual_proj = ClassifierResidualProj(
                weight=self.classifier_residual_proj.weight[...].astype(
                    jnp.float32),
                bias=self.classifier_residual_proj.bias[...].astype(
                    jnp.float32),
            )
        kernel, bias = self.classifier_params()
        return ClassifierHeadParams(
            kernel=kernel,
            bias=bias,
            hidden_stages=tuple(stages),
            residual_proj=residual_proj,
        )

    def classifier_head_config(self) -> ClassifierHeadConfig:
        """Static configuration of the classification head."""
        return self._classifier_head_config
