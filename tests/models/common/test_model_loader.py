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

import os
import tempfile
from unittest.mock import MagicMock, patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.sharding import Mesh
from transformers import PretrainedConfig
from vllm.config import (LoadConfig, ModelConfig, ParallelConfig, VllmConfig,
                         set_current_vllm_config)
from vllm.distributed.parallel_state import (ensure_model_parallel_initialized,
                                             init_distributed_environment)
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.models.registry import ModelRegistry

from tpu_inference.distributed.jax_parallel_state import \
    init_pp_distributed_environment
from tpu_inference.models.common import model_loader
from tpu_inference.models.jax.qwen3 import Qwen3ForCausalLM


class MockModelA:

    def __init__(self, vllm_config, rng=None, mesh=None):
        pass

    def __call__(self, kv_caches, input_ids, attention_metadata):
        pass


class MockModelB:

    def __init__(self, vllm_config, rng=None, mesh=None):
        pass

    def __call__(self, kv_caches, input_ids, attention_metadata):
        pass


@pytest.fixture(scope="module")
def mesh() -> Mesh:
    """Provides a JAX device mesh for sharding."""
    devices = np.array(jax.devices()[:1])
    devices = devices.reshape((1, 1, 1, -1))
    # Pass the 1D list of devices directly. Its ndim will match len(axis_names).
    return Mesh(devices, axis_names=("data", "attn_dp", "expert", "model"))


@pytest.fixture
def vllm_config() -> MagicMock:
    """Provides a mock VllmConfig object."""
    model = "Qwen/Qwen3-0.6B"
    mock_config = MagicMock(spec=VllmConfig)
    mock_config.model_config = ModelConfig(model)
    mock_config.model_config.dtype = jnp.bfloat16
    mock_config.load_config = LoadConfig()
    mock_config.additional_config = dict()
    mock_config.cache_config = MagicMock(cache_dtype="auto")
    mock_config.parallel_config = ParallelConfig(pipeline_parallel_size=1)
    mock_config.quant_config = None
    return mock_config


# --- Added RNG Fixture ---
@pytest.fixture
def rng() -> jax.Array:
    """Provides a JAX PRNGKey."""
    return jax.random.PRNGKey(0)


# --- Added jax get_pp_group Fixture ---
@pytest.fixture
def mock_get_pp_group():
    with patch("tpu_inference.distributed.jax_parallel_state.get_pp_group",
               return_value=MagicMock(is_first_rank=True,
                                      is_last_rank=True,
                                      rank_in_group=0,
                                      world_size=1)):
        yield


@pytest.fixture(autouse=True)
def mock_register_oot():
    """Prevents Duplicate layer name errors from register_oot."""
    with patch(
            "vllm.model_executor.layers.mla.MultiHeadLatentAttentionWrapper.register_oot"
    ):
        yield


# ==============================================================================
# >> Test Cases
# ==============================================================================


def test_get_model_architecture_supported(vllm_config):
    """
    Tests that _get_model_architecture returns the correct model class
    for a supported architecture.
    """
    config = vllm_config.model_config.hf_config
    model_class = model_loader._get_model_architecture(config)
    assert model_class == Qwen3ForCausalLM


def test_get_model_architecture_unsupported():
    """
    Tests that _get_model_architecture raises a ValueError for an
    unsupported architecture.
    """
    config = PretrainedConfig(architectures=["UnsupportedModel"])
    with pytest.raises(ValueError, match="not registered"):
        model_loader._get_model_architecture(config)


@pytest.mark.parametrize("env_value,is_draft", [
    ("flax_nnx", False),
    ("vllm", False),
    ("flax_nnx", True),
    ("vllm", True),
])
def test_resolve_model_impl_type_explicit(env_value, is_draft):
    """An explicit (non-auto) impl type is returned as-is, from
    MODEL_IMPL_TYPE for the target model and DRAFT_MODEL_IMPL_TYPE for the
    draft model, without consulting the architecture."""
    env_attr = "DRAFT_MODEL_IMPL_TYPE" if is_draft else "MODEL_IMPL_TYPE"
    with patch.object(model_loader.envs, env_attr, env_value), \
         patch.object(model_loader, "resolve_model_architecture") as mock_res:
        impl = model_loader.resolve_model_impl_type(MagicMock(),
                                                    is_draft_model=is_draft)
    assert impl == env_value
    mock_res.assert_not_called()


@pytest.mark.parametrize("is_draft", [False, True])
def test_resolve_model_impl_type_auto(is_draft):
    """'auto' delegates to resolve_model_architecture with the draft flag."""
    env_attr = "DRAFT_MODEL_IMPL_TYPE" if is_draft else "MODEL_IMPL_TYPE"
    cfg = MagicMock()
    with patch.object(model_loader.envs, env_attr, "auto"), \
         patch.object(model_loader, "resolve_model_architecture",
                      return_value="flax_nnx") as mock_res:
        impl = model_loader.resolve_model_impl_type(cfg,
                                                    is_draft_model=is_draft)
    assert impl == "flax_nnx"
    mock_res.assert_called_once_with(cfg, is_draft)


@pytest.fixture(autouse=True)
def clear_model_registry_after_test():
    """Clear the model registry after each test to prevent side effects."""
    yield
    model_loader._MODEL_REGISTRY.clear()


def test_register_model_validation():
    """Tests that register_model validates the model interface."""

    class ValidModel:

        def __init__(self, vllm_config, rng=None, mesh=None):
            pass

        def __call__(self, kv_caches, input_ids, attention_metadata, **kwargs):
            pass

    class MissingInitArgModel:

        def __init__(self, rng=None, mesh=None):  # Missing vllm_config
            pass

        def __call__(self, kv_caches, input_ids, attention_metadata):
            pass

    class MissingCallArgModel:

        def __init__(self, vllm_config, rng=None, mesh=None):
            pass

        def __call__(self, kv_caches, input_ids):  # Missing attention_metadata
            pass

    class NoCallModel:

        def __init__(self, vllm_config, rng=None, mesh=None):
            pass

    # This should succeed
    model_loader.register_model("ValidModel", ValidModel)

    # These should fail
    with pytest.raises(TypeError, match="vllm_config"):
        model_loader.register_model("InvalidInit", MissingInitArgModel)

    with pytest.raises(TypeError, match="attention_metadata"):
        model_loader.register_model("InvalidCall", MissingCallArgModel)

    with pytest.raises(TypeError, match="__call__ method"):
        model_loader.register_model("NoCallModel", NoCallModel)


def test_register_model_new_arch():
    """Tests registering a new model architecture."""
    arch = "NewArch"
    model_loader.register_model(arch, MockModelA)

    # Check tpu_inference registry
    config = PretrainedConfig(architectures=[arch])
    model_class = model_loader._get_model_architecture(config)
    assert model_class == MockModelA

    # Check vLLM registry
    vllm_model_class = ModelRegistry._try_load_model_cls(arch)
    assert vllm_model_class is not None
    assert vllm_model_class.__name__ == f"VllmCompatible{MockModelA.__name__}"
    assert issubclass(vllm_model_class, MockModelA)
    assert issubclass(vllm_model_class, torch.nn.Module)


def test_register_model_update_arch():
    """Tests updating an existing registered model architecture."""
    arch = "UpdatableArch"
    config = PretrainedConfig(architectures=[arch])

    # Register initial model
    model_loader.register_model(arch, MockModelA)

    # Verify initial registration in both registries
    model_class_1 = model_loader._get_model_architecture(config)
    assert model_class_1 == MockModelA
    vllm_model_class_1 = ModelRegistry._try_load_model_cls(arch)
    assert vllm_model_class_1.__name__ == f"VllmCompatible{MockModelA.__name__}"
    assert issubclass(vllm_model_class_1, MockModelA)

    # Update the registration
    model_loader.register_model(arch, MockModelB)

    # Verify the update in both registries
    model_class_2 = model_loader._get_model_architecture(config)
    assert model_class_2 == MockModelB
    vllm_model_class_2 = ModelRegistry._try_load_model_cls(arch)
    assert vllm_model_class_2.__name__ == f"VllmCompatible{MockModelB.__name__}"
    assert issubclass(vllm_model_class_2, MockModelB)


def test_register_model_vllm_wrapper_methods():
    """Tests that the vLLM wrapper has correct dummy methods."""
    arch = "WrapperMethodTestArch"
    model_loader.register_model(arch, MockModelA)

    vllm_model_class = ModelRegistry._try_load_model_cls(arch)
    instance = vllm_model_class()

    # `forward` should be unimplemented.
    with pytest.raises(NotImplementedError, match="JAX model"):
        instance.forward(input_ids=None, positions=None)

    # `embed_input_ids` should be unimplemented.
    with pytest.raises(NotImplementedError, match="JAX model"):
        instance.embed_input_ids(input_ids=None, positions=None)

    # `load_weights` should be a no-op that returns None.
    assert instance.load_weights() is None


@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_get_flax_model(vllm_config, mesh, tie_word_embeddings):
    """
    An integration test for the main public function `get_flax_model`.
    It verifies that the function returns two valid, JIT-compiled functions
    that execute correctly and produce outputs with the expected sharding.

    The model under test is Qwen3-0.6B, whose config sets tie_word_embeddings
    to True by default, but also provides lm_head weights in the checkpoint.
    This test runs with both tie_word_embeddings=True and False to ensure
    that the model loading logic handles both cases correctly.
    """
    rng = jax.random.PRNGKey(42)
    assert hasattr(vllm_config.model_config.hf_config, "tie_word_embeddings")
    vllm_config.model_config.hf_config.tie_word_embeddings = tie_word_embeddings

    # 1. Get the compiled model and logit computation functions
    init_pp_distributed_environment(ip="",
                                    rank=0,
                                    world_size=1,
                                    device=jax.devices()[0],
                                    need_pp=False)
    with jax.set_mesh(mesh), set_current_vllm_config(vllm_config):
        model = model_loader.get_flax_model(vllm_config, rng, mesh)

    assert callable(model.model_fn)
    assert callable(model.compute_logits_fn)

    # Verify that JAX model instance possesses the named_modules attribute
    assert hasattr(model.model, "named_modules")


def test_step_fn_kv_cache_sharding_is_a_fixed_point(vllm_config, mesh, rng):
    """The step fn must return kv-caches sharded exactly as it received them.

    The runner feeds each step's kv-cache output straight back in as the next
    step's input, so any divergence between the allocated sharding and the
    sharding the step fn returns changes the jit cache key and forces a
    recompile mid-run -- which `ForbidCompile` turns into a hard error. This
    pins the fixed point across the token buckets a draining batch walks
    through, and asserts the replay compiles nothing.
    """
    from tpu_inference.layers.common.attention_metadata import \
        AttentionMetadata
    from tpu_inference.runner.kv_cache import create_kv_caches
    from tpu_inference.runner.utils import ForbidCompile

    init_pp_distributed_environment(ip="",
                                    rank=0,
                                    world_size=1,
                                    device=jax.devices()[0],
                                    need_pp=False)
    with jax.set_mesh(mesh), set_current_vllm_config(vllm_config):
        model = model_loader.get_flax_model(vllm_config, rng, mesh)

        hf_config = vllm_config.model_config.hf_config
        num_layers = hf_config.num_hidden_layers
        kv_caches = create_kv_caches(
            num_blocks=64,
            block_size=32,
            num_kv_heads=hf_config.num_key_value_heads,
            head_size=hf_config.head_dim,
            mesh=mesh,
            layer_names=[f"layer.{i}" for i in range(num_layers)],
            cache_dtype=jnp.bfloat16,
        )
        allocated = jax.tree.map(lambda c: c.sharding, kv_caches)
        cache_index = tuple((f"layer.{i}", i) for i in range(num_layers))

        def step(caches, num_tokens, with_options=True, state_leaves=None):
            if state_leaves is None:
                state_leaves = model.state_leaves
            step_fn = (model.model_fn
                       if with_options else model.model.step_fn_no_options)
            num_reqs = min(num_tokens, 8)
            attention_metadata = AttentionMetadata(
                input_positions=jnp.zeros((num_tokens, ), dtype=jnp.int32),
                block_tables=jnp.zeros((num_reqs, 4),
                                       dtype=jnp.int32).reshape(-1),
                seq_lens=jnp.ones((num_reqs, ), dtype=jnp.int32),
                query_start_loc=jnp.arange(num_reqs + 1, dtype=jnp.int32),
                request_distribution=jnp.array([0, 0, num_reqs],
                                               dtype=jnp.int32),
            )
            return step_fn(
                state_leaves,
                caches,
                jnp.ones((num_tokens, ), dtype=jnp.int32),
                attention_metadata,
                None,
                jnp.zeros((num_tokens, ), dtype=jnp.int32),
                cache_index,
                None,
                None,
                True,
                True,
            )[0]

        # A batch drains through decreasing token buckets; every one of them
        # must hand back caches sharded the way they were allocated.
        buckets = (64, 32, 16, 8)
        for num_tokens in buckets:
            kv_caches = step(kv_caches, num_tokens)
            got = jax.tree.map(lambda c: c.sharding, kv_caches)
            drifted = [(want, have) for want, have in zip(
                jax.tree.leaves(allocated), jax.tree.leaves(got))
                       if want != have]
            assert not drifted, (
                f"kv-cache sharding drifted at num_tokens={num_tokens}: "
                f"{len(drifted)} leaf(s) changed, e.g. allocated "
                f"{drifted[0][0]} came back as {drifted[0][1]}")

        # Replaying the same buckets with the returned caches must reuse the
        # compiled executables rather than trigger a fresh lowering.
        with ForbidCompile():
            for num_tokens in buckets:
                kv_caches = step(kv_caches, num_tokens)

        # The eagle3 drafter and the `continue_decode` loop both call the step
        # fn from inside an outer jit, where `kv_caches` arrives as tracers
        # with no queryable sharding. Pass `state_leaves` as an argument rather
        # than capturing it by closure so the model weights are not inlined into
        # the serialized XLA executable (>2 GiB).
        traced_step = jax.jit(lambda state_leaves, caches: step(
            caches, buckets[0], with_options=False, state_leaves=state_leaves))
        traced_step(model.state_leaves, kv_caches)


def test_get_flax_model_with_pooling(vllm_config, mesh, rng):
    """Tests that get_flax_model correctly instantiates a pooler when runner_type is 'pooling'."""
    vllm_config.model_config.runner_type = "pooling"
    from vllm.config import PoolerConfig
    vllm_config.model_config.pooler_config = PoolerConfig(
        task="embed", tok_pooling_type="STEP", seq_pooling_type="CLS")

    with patch("tpu_inference.models.common.model_loader._get_nnx_model"
               ) as mock_get_nnx:
        mock_model = MagicMock()
        mock_get_nnx.return_value = mock_model

        init_pp_distributed_environment(ip="",
                                        rank=0,
                                        world_size=1,
                                        device=jax.devices()[0],
                                        need_pp=False)

        with jax.set_mesh(mesh), set_current_vllm_config(vllm_config):
            model_interface = model_loader.get_flax_model(
                vllm_config, rng, mesh)

        assert model_interface.pooler_fn != model_loader._not_support
        assert model_interface.pooler_fn.__name__ == "compute_pooler_output"


def test_get_vllm_model(mock_get_pp_group, mesh):
    """
    An integration test for the main public function `get_vllm_model`.
    It verifies that the function returns two valid, JIT-compiled functions
    that execute correctly and produce outputs with the expected sharding.
    """
    rng = jax.random.PRNGKey(42)

    engine_args = EngineArgs(model="Qwen/Qwen3-0.6B")
    vllm_config = engine_args.create_engine_config()
    vllm_config.model_config.dtype = torch.bfloat16

    with set_current_vllm_config(vllm_config):
        temp_file = tempfile.mkstemp()[1]
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"file://{temp_file}",
            backend="gloo",
        )
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
        )

    model = model_loader.get_vllm_model(vllm_config, rng, mesh)

    assert callable(model.model_fn)
    assert callable(model.compute_logits_fn)


def test_get_vllm_model_random_weights(mock_get_pp_group, mesh):
    rng = jax.random.PRNGKey(42)

    engine_args = EngineArgs(model="Qwen/Qwen3-0.6B")
    vllm_config = engine_args.create_engine_config()
    vllm_config.model_config.dtype = torch.bfloat16
    vllm_config.load_config.load_format = "dummy"

    with set_current_vllm_config(vllm_config):
        temp_file = tempfile.mkstemp()[1]
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"file://{temp_file}",
            backend="gloo",
        )
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
        )

    with patch(
            "vllm.model_executor.model_loader.dummy_loader.DummyModelLoader.load_weights"
    ) as mock_load:
        model = model_loader.get_vllm_model(vllm_config, rng, mesh)

    assert callable(model.model_fn)
    assert callable(model.compute_logits_fn)
    mock_load.assert_called()


# ==============================================================================
# >> Test Suite for get_model Fallback Logic
# ==============================================================================


@pytest.mark.usefixtures("mesh")  # This fixture is module-scoped, but fine
class TestGetModel:
    """Tests the main get_model() entrypoint and its fallback logic."""

    @patch.dict(os.environ, {"MODEL_IMPL_TYPE": "flax_nnx"}, clear=True)
    @patch("tpu_inference.models.common.model_loader.get_vllm_model")
    @patch("tpu_inference.models.common.model_loader.get_flax_model")
    def test_get_model_flax_happy_path(self, mock_get_flax, mock_get_vllm,
                                       vllm_config, rng, mesh):
        """Tests that 'flax_nnx' impl calls get_flax_model."""
        mock_get_flax.return_value = "flax_model_sentinel"

        result = model_loader.get_model(vllm_config, rng, mesh)

        mock_get_flax.assert_called_once_with(vllm_config, rng, mesh, False)
        mock_get_vllm.assert_not_called()
        assert result == "flax_model_sentinel"

    @patch.dict(os.environ, {"MODEL_IMPL_TYPE": "flax_nnx"}, clear=True)
    @patch("tpu_inference.models.common.model_loader.get_vllm_model")
    @patch("tpu_inference.models.common.model_loader.get_flax_model")
    def test_get_model_flax_fallback_to_vllm_with_pp_on_unsupported_models(
            self, mock_get_flax, mock_get_vllm, vllm_config, rng, mesh):
        """Tests that 'flax_nnx' impl calls get_vllm_model when PP is enabled on
        unsupported models (e.g. GptOssForCausalLM)."""
        mock_get_flax.return_value = "flax_model_sentinel"
        mock_get_vllm.return_value = "vllm_model_sentinel"
        vllm_config.parallel_config.pipeline_parallel_size = 2
        vllm_config.model_config.hf_config.architectures = [
            "GptOssForCausalLM"
        ]
        result = model_loader.get_model(vllm_config, rng, mesh)

        mock_get_flax.assert_not_called()
        mock_get_vllm.assert_called_once_with(vllm_config, rng, mesh, False,
                                              None)
        assert result == "vllm_model_sentinel"

    @patch.dict(os.environ, {"MODEL_IMPL_TYPE": "flax_nnx"}, clear=True)
    @patch("tpu_inference.models.common.model_loader.get_vllm_model")
    @patch("tpu_inference.models.common.model_loader.get_flax_model")
    def test_get_model_flax_no_fallback_with_pp_on_supported_models(
            self, mock_get_flax, mock_get_vllm, vllm_config, rng, mesh):
        """Tests that 'flax_nnx' impl calls get_flax_model when PP is enabled on
        supported models (e.g. Qwen3ForCausalLM)."""
        mock_get_flax.return_value = "flax_model_sentinel"
        vllm_config.parallel_config.pipeline_parallel_size = 2
        vllm_config.model_config.hf_config.architectures = ["Qwen3ForCausalLM"]
        result = model_loader.get_model(vllm_config, rng, mesh)

        mock_get_flax.assert_called_once_with(vllm_config, rng, mesh, False)
        mock_get_vllm.assert_not_called()
        assert result == "flax_model_sentinel"

    @patch.dict(os.environ, {"MODEL_IMPL_TYPE": "vllm"}, clear=True)
    @patch("tpu_inference.models.common.model_loader.get_vllm_model")
    @patch("tpu_inference.models.common.model_loader.get_flax_model")
    def test_get_model_vllm_happy_path(self, mock_get_flax, mock_get_vllm,
                                       vllm_config, rng, mesh):
        """Tests that 'vllm' impl calls get_vllm_model."""
        mock_get_vllm.return_value = "vllm_model_sentinel"

        result = model_loader.get_model(vllm_config, rng, mesh)

        mock_get_flax.assert_not_called()
        mock_get_vllm.assert_called_once_with(vllm_config, rng, mesh, False,
                                              None)
        assert result == "vllm_model_sentinel"

    @patch.dict(os.environ, {"MODEL_IMPL_TYPE": "flax_nnx"}, clear=True)
    @patch("tpu_inference.models.common.model_loader.get_vllm_model")
    @patch("tpu_inference.models.common.model_loader.get_flax_model")
    def test_get_model_flax_fallback_on_unsupported_arch(
            self, mock_get_flax, mock_get_vllm, vllm_config, rng, mesh):
        """
        Tests that 'flax_nnx' falls back to get_vllm_model on
        UnsupportedArchitectureError.
        """
        # Mock get_flax_model to raise the specific error
        mock_get_flax.side_effect = model_loader.UnsupportedArchitectureError(
            "Model not supported")
        mock_get_vllm.return_value = "vllm_fallback_sentinel"

        result = model_loader.get_model(vllm_config, rng, mesh)

        # Check that both were called
        mock_get_flax.assert_called_once_with(vllm_config, rng, mesh, False)
        mock_get_vllm.assert_called_once_with(vllm_config, rng, mesh, False,
                                              None)
        assert result == "vllm_fallback_sentinel"

    @patch.dict(os.environ, {"MODEL_IMPL_TYPE": "flax_nnx"}, clear=True)
    @patch("tpu_inference.models.common.model_loader.get_vllm_model")
    @patch("tpu_inference.models.common.model_loader.get_flax_model")
    def test_get_model_flax_reraises_other_errors(self, mock_get_flax,
                                                  mock_get_vllm, vllm_config,
                                                  rng, mesh):
        """
        Tests that 'flax_nnx' re-raises other ValueErrors
        and does not fall back.
        """
        # Mock get_flax_model to raise a *different* error
        mock_get_flax.side_effect = ValueError("A different error")

        with pytest.raises(ValueError, match="A different error"):
            model_loader.get_model(vllm_config, rng, mesh)

        # Check that flax was called but vllm was not
        mock_get_flax.assert_called_once_with(vllm_config, rng, mesh, False)
        mock_get_vllm.assert_not_called()

    @patch.dict(os.environ, {"MODEL_IMPL_TYPE": "jetpack"}, clear=True)
    @patch("tpu_inference.models.common.model_loader.get_vllm_model")
    @patch("tpu_inference.models.common.model_loader.get_flax_model")
    def test_get_model_not_implemented(self, mock_get_flax, mock_get_vllm,
                                       vllm_config, rng, mesh):
        """Tests that an unknown impl raises NotImplementedError."""
        with pytest.raises(NotImplementedError):
            model_loader.get_model(vllm_config, rng, mesh)

        mock_get_flax.assert_not_called()
        mock_get_vllm.assert_not_called()

    @patch.dict(os.environ, {"MODEL_IMPL_TYPE": "auto"}, clear=True)
    @patch("tpu_inference.models.common.model_loader.get_vllm_model")
    @patch("tpu_inference.models.common.model_loader.get_flax_model")
    def test_get_model_auto_resolves_to_flax_nnx(self, mock_get_flax,
                                                 mock_get_vllm, vllm_config,
                                                 rng, mesh):
        """
        Tests that 'auto' resolves to 'flax_nnx' for standard architectures
        (not in _VLLM_REQUIRED_ARCHITECTURES).
        """
        # vllm_config uses Qwen3 which is NOT in _VLLM_REQUIRED_ARCHITECTURES
        mock_get_flax.return_value = "flax_model_sentinel"

        result = model_loader.get_model(vllm_config, rng, mesh)

        mock_get_flax.assert_called_once_with(vllm_config, rng, mesh, False)
        mock_get_vllm.assert_not_called()
        assert result == "flax_model_sentinel"

    @patch.dict(os.environ, {"MODEL_IMPL_TYPE": "auto"}, clear=True)
    @patch("tpu_inference.models.common.model_loader.get_vllm_model")
    @patch("tpu_inference.models.common.model_loader.get_flax_model")
    def test_get_model_auto_resolves_to_vllm_for_gpt_oss(
            self, mock_get_flax, mock_get_vllm, vllm_config, rng, mesh):
        """
        Tests that 'auto' resolves to 'vllm' for architectures in
        _VLLM_REQUIRED_ARCHITECTURES (e.g., GptOssForCausalLM).
        """
        # Mock the architecture to be GptOssForCausalLM
        vllm_config.model_config.hf_config.architectures = [
            "GptOssForCausalLM"
        ]
        mock_get_vllm.return_value = "vllm_model_sentinel"

        result = model_loader.get_model(vllm_config, rng, mesh)

        mock_get_flax.assert_not_called()
        mock_get_vllm.assert_called_once_with(vllm_config, rng, mesh, False,
                                              None)
        assert result == "vllm_model_sentinel"

    def test_get_model_auto_selects_native_sequence_classification(
            self, monkeypatch, rng, mesh):
        from tests.models.jax.test_gemma4_classification import \
            _make_supported_vllm_config
        from tpu_inference.models.jax.gemma4_classification import \
            Gemma4ForSequenceClassification

        monkeypatch.setattr(model_loader.envs, "MODEL_IMPL_TYPE", "auto")
        cfg = _make_supported_vllm_config()
        assert model_loader.resolve_model_impl_type(cfg) == "flax_nnx"

        unsupported_cfg = _make_supported_vllm_config()
        unsupported_cfg.model_config.pooler_config.seq_pooling_type = "MEAN"
        assert model_loader.resolve_model_impl_type(unsupported_cfg) == "vllm"
        # An explicit flax_nnx request still falls back through get_model's
        # UnsupportedArchitectureError handler instead of loading the class.
        with pytest.raises(model_loader.UnsupportedArchitectureError):
            model_loader.get_flax_model(unsupported_cfg, rng, mesh)

        captured = []

        class SentinelError(Exception):
            pass

        def fake_get_nnx_model(model_class, *args, **kwargs):
            captured.append(model_class)
            raise SentinelError

        monkeypatch.setattr(model_loader, "_get_nnx_model", fake_get_nnx_model)
        # Goes through get_model so the default "auto" resolution is covered.
        with set_current_vllm_config(cfg), pytest.raises(SentinelError):
            model_loader.get_model(cfg, rng, mesh)
        assert captured == [Gemma4ForSequenceClassification]

    def test_get_flax_model_replicates_expert_indices_sharding(
            self, vllm_config, rng, mesh):
        """get_flax_model must specify replicated NamedSharding(mesh, PartitionSpec())
        for the 4th output (expert_indices) of run_model_impl."""
        from flax import nnx
        from jax.sharding import NamedSharding, PartitionSpec

        class DummyMoETarget(nnx.Module):
            _self_manages_sharding = True

            def __init__(self, vllm_config, rng, mesh):
                self.w = nnx.Param(jnp.ones((4, 4), dtype=jnp.bfloat16))

            def __call__(self, kv_caches, input_ids, attention_metadata, *args,
                         **kwargs):
                out = jnp.ones((input_ids.shape[0], 4), dtype=jnp.bfloat16)
                expert_ids = jnp.zeros((1, input_ids.shape[0], 2),
                                       dtype=jnp.int32)
                return kv_caches, out, [out], expert_ids

            def compute_logits(self, hidden_states):
                return hidden_states @ self.w.value

        vllm_config.load_config.load_format = "dummy"
        vllm_config.model_config.runner_type = "generate"

        real_jit = jax.jit
        captured_out_shardings = []

        def spy_jit(*args, **kwargs):

            def _wrap(f):
                if getattr(f, "__name__", None) == "run_model_impl":
                    captured_out_shardings.append(kwargs.get("out_shardings"))
                return real_jit(f, *args[1:], **kwargs)

            if args and callable(args[0]):
                return _wrap(args[0])
            return _wrap

        with jax.set_mesh(mesh), patch(
                "tpu_inference.models.common.model_loader._get_model_architecture",
                return_value=DummyMoETarget
        ), patch(
                "tpu_inference.models.common.model_loader.maybe_create_mm_encoder_jit_manager",
                return_value=None
        ), patch(
                "tpu_inference.models.common.model_loader.get_step_fn_compiler_options",
                return_value={}), patch(
                    "tpu_inference.models.common.model_loader.jax.jit",
                    side_effect=spy_jit):
            iface = model_loader.get_flax_model(vllm_config,
                                                rng,
                                                mesh,
                                                is_draft_model=False)
            kv_caches = [jnp.zeros((2, 4), dtype=jnp.bfloat16)]
            input_ids = jnp.zeros((2, ), dtype=jnp.int32)
            _, _, _, expert_ids = iface.model_fn(
                iface.state_leaves,
                kv_caches,
                input_ids,
                None,
                None,
                None,
                None,
                None,
                None,
                True,
                True,
            )

        assert len(captured_out_shardings) == 1
        assert captured_out_shardings[0] is not None
        assert captured_out_shardings[0][3] == NamedSharding(
            mesh, PartitionSpec())
        assert expert_ids is not None
        assert expert_ids.sharding.spec == PartitionSpec()

    def test_get_flax_model_fused_device_seq_classifier_matches_cpu_pooler(
            self, vllm_config, rng, mesh, monkeypatch):
        """get_flax_model must wire DeviceSeqClassifier + fused aux_hidden_states
        for supports_device_classifier models under convert_type='classify',
        matching _build_seq_cls_pooler for both activated and raw logits."""
        from flax import nnx
        from vllm.config import PoolerConfig, SchedulerConfig
        from vllm.pooling_params import PoolingParams
        from vllm.v1.pool.metadata import PoolingMetadata, PoolingStates

        from tpu_inference.layers.common.attention_metadata import \
            AttentionMetadata
        from tpu_inference.models.common.pooling import (DeviceSeqClassifier,
                                                         pool_on_host)

        hidden_size = 8
        num_labels = 3
        rng_np = np.random.default_rng(13)
        kernel_np = rng_np.standard_normal(
            (hidden_size, num_labels)).astype(np.float32) * 0.4
        bias_np = np.array([0.2, -0.5, 0.9], dtype=np.float32)
        embed_table_np = rng_np.standard_normal(
            (32, hidden_size)).astype(np.float32)

        class DummySeqClsModel(nnx.Module):
            _self_manages_sharding = True
            is_pooling_model = True
            supports_device_classifier = True

            def __init__(self, vllm_config, rng, mesh):
                self.embed = nnx.Param(jnp.asarray(embed_table_np))
                self.clf_weight = nnx.Param(jnp.asarray(kernel_np))
                self.clf_bias = nnx.Param(jnp.asarray(bias_np))

            def classifier_params(self):
                return (self.clf_weight[...].astype(jnp.float32),
                        self.clf_bias[...].astype(jnp.float32))

            def __call__(self, kv_caches, input_ids, attention_metadata, *args,
                         **kwargs):
                hidden = self.embed[...][input_ids]
                return kv_caches, hidden, [], None

        vllm_config.load_config.load_format = "dummy"
        vllm_config.model_config.dtype = jnp.float32
        vllm_config.model_config.runner_type = "pooling"
        vllm_config.model_config.convert_type = "classify"
        vllm_config.model_config.pooler_config = PoolerConfig(
            seq_pooling_type="MEAN", tok_pooling_type="ALL")
        vllm_config.scheduler_config = SchedulerConfig(
            max_num_seqs=16, max_model_len=128, is_encoder_decoder=False)

        monkeypatch.setenv("JINA_BERT_DEVICE_POOLING", "1")
        monkeypatch.setenv("JINA_BERT_FUSED_POOLING", "1")

        with jax.set_mesh(mesh), set_current_vllm_config(vllm_config), patch(
                "tpu_inference.models.common.model_loader._get_model_architecture",
                return_value=DummySeqClsModel
        ), patch(
                "tpu_inference.models.common.model_loader.maybe_create_mm_encoder_jit_manager",
                return_value=None
        ), patch(
                "tpu_inference.models.common.model_loader.get_step_fn_compiler_options",
                return_value={}):
            iface = model_loader.get_flax_model(vllm_config,
                                                rng,
                                                mesh,
                                                is_draft_model=False)

        clf = getattr(iface.pooler_fn, "device_mean_pooler", None)
        assert isinstance(clf, DeviceSeqClassifier)
        assert clf.fused_max_reqs > 0

        # Two requests with distinct lengths + padding tokens to bucket 16.
        lens = [5, 7]
        token_ids = np.array([1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15, 16] +
                             [0] * 4,
                             dtype=np.int32)
        seq_lens_padded = np.zeros((16, ), dtype=np.int32)
        seq_lens_padded[:2] = lens
        attn_metadata = AttentionMetadata(
            input_positions=jnp.zeros((16, ), dtype=jnp.int32),
            block_tables=jnp.zeros((16, ), dtype=jnp.int32),
            seq_lens=jnp.asarray(seq_lens_padded),
            query_start_loc=jnp.array([0, 5, 12] + [12] * 14, dtype=jnp.int32),
            request_distribution=jnp.array([0, 0, 2], dtype=jnp.int32),
        )

        with jax.set_mesh(mesh):
            _, hidden_states, aux_hidden_states, _ = iface.model_fn(
                iface.state_leaves,
                [],
                jnp.asarray(token_ids),
                attn_metadata,
                None,
                jnp.zeros((16, ), dtype=jnp.int32),
                (),
                None,
                None,
                True,
                True,
            )

        assert isinstance(aux_hidden_states, list)
        assert len(aux_hidden_states) == 2
        assert aux_hidden_states[0].shape == (clf.fused_max_reqs, num_labels)
        assert aux_hidden_states[1].shape == (clf.fused_max_reqs, num_labels)

        with set_current_vllm_config(vllm_config):
            cpu_pooler = model_loader._build_seq_cls_pooler(
                vllm_config.model_config.pooler_config, iface.model)
        nst = np.array(lens, dtype=np.int32)
        for use_activation in (True, False):
            meta = PoolingMetadata(
                prompt_lens=torch.from_numpy(nst),
                prompt_token_ids=None,
                prompt_token_ids_cpu=None,
                pooling_params=[
                    PoolingParams(task="classify",
                                  use_activation=use_activation) for _ in lens
                ],
                pooling_states=[PoolingStates() for _ in lens],
            )
            got = iface.pooler_fn(hidden_states,
                                  meta,
                                  nst,
                                  nst,
                                  aux_hidden_states=aux_hidden_states)
            want = pool_on_host(cpu_pooler, hidden_states, meta, nst, nst)
            assert len(got) == len(want) == 2
            for g, w in zip(got, want):
                torch.testing.assert_close(g, w.float(), rtol=1e-5, atol=1e-5)

    def test_get_flax_model_fused_device_mean_pooler_matches_cpu_pooler(
            self, vllm_config, rng, mesh, monkeypatch):
        """get_flax_model must wire DeviceMeanPooler + fused aux_hidden_states
        for supports_device_mean_pooling models, skip fused pooling when
        is_last_rank=False, disable device pooling for pipeline_parallel_size>1,
        and match pool_on_host for both normalized and raw embeddings."""
        from flax import nnx
        from vllm.config import ParallelConfig, PoolerConfig, SchedulerConfig
        from vllm.model_executor.layers.pooler import DispatchPooler
        from vllm.pooling_params import PoolingParams
        from vllm.v1.pool.metadata import PoolingMetadata, PoolingStates

        from tpu_inference.layers.common.attention_metadata import \
            AttentionMetadata
        from tpu_inference.models.common.pooling import (DeviceMeanPooler,
                                                         pool_on_host)

        hidden_size = 8
        rng_np = np.random.default_rng(29)
        embed_table_np = rng_np.standard_normal(
            (32, hidden_size)).astype(np.float32)

        class DummyMeanEmbedModel(nnx.Module):
            _self_manages_sharding = True
            is_pooling_model = True
            supports_device_mean_pooling = True

            def __init__(self, vllm_config, rng, mesh):
                self.embed = nnx.Param(jnp.asarray(embed_table_np))

            def __call__(self, kv_caches, input_ids, attention_metadata, *args,
                         **kwargs):
                hidden = self.embed[...][input_ids]
                return kv_caches, hidden, [], None

        vllm_config.load_config.load_format = "dummy"
        vllm_config.model_config.dtype = jnp.float32
        vllm_config.model_config.runner_type = "pooling"
        vllm_config.model_config.convert_type = "embed"
        vllm_config.model_config.pooler_config = PoolerConfig(
            seq_pooling_type="MEAN", tok_pooling_type="ALL")
        vllm_config.scheduler_config = SchedulerConfig(
            max_num_seqs=16, max_model_len=128, is_encoder_decoder=False)

        monkeypatch.setenv("JINA_BERT_DEVICE_POOLING", "1")
        monkeypatch.setenv("JINA_BERT_FUSED_POOLING", "1")

        with jax.set_mesh(mesh), set_current_vllm_config(vllm_config), patch(
                "tpu_inference.models.common.model_loader._get_model_architecture",
                return_value=DummyMeanEmbedModel
        ), patch(
                "tpu_inference.models.common.model_loader.maybe_create_mm_encoder_jit_manager",
                return_value=None
        ), patch(
                "tpu_inference.models.common.model_loader.get_step_fn_compiler_options",
                return_value={}):
            iface = model_loader.get_flax_model(vllm_config,
                                                rng,
                                                mesh,
                                                is_draft_model=False)

        dmp = getattr(iface.pooler_fn, "device_mean_pooler", None)
        assert isinstance(dmp, DeviceMeanPooler)
        assert dmp.fused_max_reqs > 0

        lens = [4, 6]
        token_ids = np.array([2, 3, 4, 5, 11, 12, 13, 14, 15, 16] + [0] * 6,
                             dtype=np.int32)
        seq_lens_padded = np.zeros((16, ), dtype=np.int32)
        seq_lens_padded[:2] = lens
        attn_metadata = AttentionMetadata(
            input_positions=jnp.zeros((16, ), dtype=jnp.int32),
            block_tables=jnp.zeros((16, ), dtype=jnp.int32),
            seq_lens=jnp.asarray(seq_lens_padded),
            query_start_loc=jnp.array([0, 4, 10] + [10] * 14, dtype=jnp.int32),
            request_distribution=jnp.array([0, 0, 2], dtype=jnp.int32),
        )

        with jax.set_mesh(mesh):
            _, hidden_states, aux_hidden_states, _ = iface.model_fn(
                iface.state_leaves,
                [],
                jnp.asarray(token_ids),
                attn_metadata,
                None,
                jnp.zeros((16, ), dtype=jnp.int32),
                (),
                None,
                None,
                True,
                True,
            )
            # Non-last rank (is_last_rank=False) must skip fused pooling.
            _, _, non_last_aux, _ = iface.model_fn(
                iface.state_leaves,
                [],
                jnp.asarray(token_ids),
                attn_metadata,
                None,
                jnp.zeros((16, ), dtype=jnp.int32),
                (),
                None,
                None,
                True,
                False,
            )

        assert non_last_aux == []
        assert isinstance(aux_hidden_states, list)
        assert len(aux_hidden_states) == 2
        assert aux_hidden_states[0].shape == (dmp.fused_max_reqs, hidden_size)
        assert aux_hidden_states[1].shape == (dmp.fused_max_reqs, hidden_size)

        with set_current_vllm_config(vllm_config):
            cpu_pooler = DispatchPooler.for_embedding(
                vllm_config.model_config.pooler_config)
        nst = np.array(lens, dtype=np.int32)
        for use_activation in (True, False):
            meta = PoolingMetadata(
                prompt_lens=torch.from_numpy(nst),
                prompt_token_ids=None,
                prompt_token_ids_cpu=None,
                pooling_params=[
                    PoolingParams(task="embed", use_activation=use_activation)
                    for _ in lens
                ],
                pooling_states=[PoolingStates() for _ in lens],
            )
            got = iface.pooler_fn(hidden_states,
                                  meta,
                                  nst,
                                  nst,
                                  aux_hidden_states=aux_hidden_states)
            want = pool_on_host(cpu_pooler, hidden_states, meta, nst, nst)
            assert len(got) == len(want) == 2
            for g, w in zip(got, want):
                torch.testing.assert_close(g, w.float(), rtol=1e-5, atol=1e-5)

        # Pipeline parallelism (PP > 1) must disable on-device pooling.
        vllm_config.parallel_config = ParallelConfig(pipeline_parallel_size=2)
        with jax.set_mesh(mesh), set_current_vllm_config(vllm_config), patch(
                "tpu_inference.models.common.model_loader._get_model_architecture",
                return_value=DummyMeanEmbedModel
        ), patch(
                "tpu_inference.models.common.model_loader.maybe_create_mm_encoder_jit_manager",
                return_value=None
        ), patch(
                "tpu_inference.models.common.model_loader.get_step_fn_compiler_options",
                return_value={}):
            pp_iface = model_loader.get_flax_model(vllm_config,
                                                   rng,
                                                   mesh,
                                                   is_draft_model=False)
        assert getattr(pp_iface.pooler_fn, "device_mean_pooler", None) is None

    def test_get_flax_model_non_classify_convert_type_skips_device_seq_classifier(
            self, vllm_config, rng, mesh, monkeypatch):
        """A supports_device_classifier model served without convert_type='classify'
        must not build DeviceSeqClassifier."""
        from flax import nnx
        from vllm.config import PoolerConfig, SchedulerConfig

        from tpu_inference.models.common.pooling import DeviceSeqClassifier

        class DummySeqClsOnlyModel(nnx.Module):
            _self_manages_sharding = True
            is_pooling_model = True
            supports_device_classifier = True

            def __init__(self, vllm_config, rng, mesh):
                self.w = nnx.Param(jnp.ones((4, 2), dtype=jnp.float32))

            def classifier_params(self):
                raise AssertionError(
                    "classifier_params must not be called for non-classify")

            def __call__(self, kv_caches, input_ids, attention_metadata, *args,
                         **kwargs):
                return kv_caches, jnp.zeros((input_ids.shape[0], 4)), [], None

        vllm_config.load_config.load_format = "dummy"
        vllm_config.model_config.dtype = jnp.float32
        vllm_config.model_config.runner_type = "pooling"
        vllm_config.model_config.convert_type = "embed"
        vllm_config.model_config.pooler_config = PoolerConfig(
            seq_pooling_type="MEAN", tok_pooling_type="ALL")
        vllm_config.scheduler_config = SchedulerConfig(
            max_num_seqs=8, max_model_len=64, is_encoder_decoder=False)
        monkeypatch.setenv("JINA_BERT_DEVICE_POOLING", "1")

        with jax.set_mesh(mesh), set_current_vllm_config(vllm_config), patch(
                "tpu_inference.models.common.model_loader._get_model_architecture",
                return_value=DummySeqClsOnlyModel
        ), patch(
                "tpu_inference.models.common.model_loader.maybe_create_mm_encoder_jit_manager",
                return_value=None
        ), patch(
                "tpu_inference.models.common.model_loader.get_step_fn_compiler_options",
                return_value={}):
            iface = model_loader.get_flax_model(vllm_config,
                                                rng,
                                                mesh,
                                                is_draft_model=False)

        assert not isinstance(
            getattr(iface.pooler_fn, "device_mean_pooler", None),
            DeviceSeqClassifier)
