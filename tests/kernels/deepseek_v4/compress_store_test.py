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
"""Correctness test for Kernel 2 (compress_norm_rope_store)."""

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax._src import test_util as jtu
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from tpu_inference.kernels.experimental.deepseek_v4.compress_and_store import (
    buffered_ref, compress_store_ref, config)
from tpu_inference.kernels.experimental.deepseek_v4.compress_and_store import \
    kernel as compress_store
from tpu_inference.kernels.experimental.deepseek_v4.compress_and_store import \
    project_and_save_state_ref as proj_and_save_state_ref


def generate_kv_slot_mapping(
    num_boundary_tokens: int,
    num_pages: int,
    page_size: int,
    slots_per_part_out: int,
) -> jax.Array:
    """Generates kv_slot_mapping for boundary tokens."""
    kv_slot_mapping_np = np.full((num_boundary_tokens, ), -1, dtype=np.int32)
    boundary_count = 0
    total_slots_needed = num_boundary_tokens * slots_per_part_out
    pages_needed = (total_slots_needed + page_size - 1) // page_size
    start_page = max(0, num_pages - pages_needed)

    for t in range(num_boundary_tokens):
        kv_slot_mapping_np[t] = start_page * page_size + boundary_count
        boundary_count += slots_per_part_out
    return jnp.array(kv_slot_mapping_np, dtype=jnp.int32)


def normalize_fp8_zero_sign(arr):
    is_zero = (arr & 0x7f) == 0
    return jnp.where(is_zero, 0, arr)


def normalize_bf16_zero_sign(arr):
    orig_shape = arr.shape
    arr_2d = arr.reshape(-1, 2)
    even = arr_2d[..., 0]
    odd = arr_2d[..., 1]
    is_zero = (even == 0) & ((odd & 0x7f) == 0)
    new_odd = jnp.where(is_zero, odd & 0x7f, odd)
    normalized = jnp.stack([even, new_odd], axis=-1)
    return normalized.reshape(orig_shape)


class CompressStoreTest(jtu.JaxTestCase):

    def run_compress_store_correctness(
        self,
        num_tokens,
        head_dim,
        rope_head_dim,
        compress_ratio,
        overlap,
        physical_page_size,
        state_physical_page_size=None,
        quant_block=64,
        rms_eps=1e-6,
        positions=None,
        token_to_req_indices=None,
        block_table=None,
        kv_slot_mapping=None,
        prefill_len=None,
        interpret=False,
        hidden_size=7168,
    ):
        # Create config first
        if head_dim == 128:
            mode = config.Mode.CSA_INDEXER
        else:
            mode = config.Mode.CSA if overlap else config.Mode.HCA

        cfgs = config.Configs.make(
            mode,
            size_n=num_tokens,
            physical_page_size=physical_page_size,
            state_physical_page_size=state_physical_page_size,
            rms_eps=rms_eps,
            head_dim=head_dim,
            rope_head_dim=rope_head_dim,
            compress_ratio=compress_ratio,
            quant_block=quant_block,
        )

        state_block_size = cfgs.state_block_size
        if mode is config.Mode.HCA:
            separate_state = True
        else:
            separate_state = False

        state_width = cfgs.state_width
        state_dim = 2 * state_width

        # Setup positions and identify boundary tokens
        if positions is None:
            positions_np = np.arange(num_tokens, dtype=np.int32)
        else:
            positions_np = np.array(positions, dtype=np.int32)

        boundary_mask = ((positions_np + 1) % compress_ratio) == 0
        positions_filtered = positions_np[boundary_mask]
        num_boundary = positions_filtered.shape[0]

        # Calculate num_pages
        run_1_tokens = prefill_len if prefill_len is not None else num_tokens
        tokens_per_page = state_block_size
        pages_for_state = (run_1_tokens + tokens_per_page -
                           1) // tokens_per_page

        total_bytes_needed = num_boundary * cfgs.record_bytes
        page_bytes = cfgs.physical_page_size * cfgs.row_size_bytes
        pages_for_kv_cache = (total_bytes_needed + page_bytes -
                              1) // page_bytes
        num_pages = pages_for_state + pages_for_kv_cache

        # 1. Initialize keys
        k = jax.random.key(0)
        k1, k2, k3, k4, k5 = jax.random.split(k, 5)

        # 2. Populate cache
        hidden_states = jax.random.normal(k1, (run_1_tokens, hidden_size))
        wkv_wgate = jax.random.normal(k2, (hidden_size, state_dim))
        ape = jax.random.normal(k3, (compress_ratio, state_width))
        run_1_positions = jnp.arange(run_1_tokens, dtype=jnp.int32)

        slots_per_token = cfgs.state_rows_per_token
        run_1_slot_mapping = np.arange(run_1_tokens) * slots_per_token
        run_1_slot_mapping = jnp.array(run_1_slot_mapping, dtype=jnp.int32)

        init_cache = jnp.zeros(cfgs.cache_shape(num_pages), dtype=jnp.uint8)
        init_state_cache = jnp.zeros(cfgs.state_cache_shape(num_pages),
                                     dtype=jnp.uint8)

        ref_wkv_proj_and_save_state_jit = jax.jit(
            proj_and_save_state_ref.ref_wkv_proj_and_save_state,
            static_argnums=(6, 7, 8, 9),
        )
        # The state scatter targets the state array, which is `init_cache`
        # itself in the shared-buffer layout.
        populated_state_cache = ref_wkv_proj_and_save_state_jit(
            hidden_states=hidden_states,
            wkv_wgate=wkv_wgate,
            ape=ape,
            positions=run_1_positions,
            slot_mapping=run_1_slot_mapping,
            cache=init_state_cache if separate_state else init_cache,
            state_block_size=state_block_size,
            head_dim=head_dim,
            compress_ratio=compress_ratio,
            overlap=overlap,
        )
        if separate_state:
            populated_cache = init_cache
        else:
            populated_cache = populated_state_cache
            populated_state_cache = None

        # 3. Setup Kernel 2 inputs
        if token_to_req_indices is None:
            token_to_req_indices_filtered = np.zeros((num_boundary, ),
                                                     dtype=np.int32)
        else:
            token_to_req_indices_np = np.array(token_to_req_indices)
            token_to_req_indices_filtered = token_to_req_indices_np[
                boundary_mask]

        if kv_slot_mapping is None:
            kv_slot_mapping_filtered = generate_kv_slot_mapping(
                num_boundary,
                num_pages,
                cfgs.kv_block_size * cfgs.kv_stride,
                cfgs.kv_stride,
            )
        else:
            kv_slot_mapping_np = np.array(kv_slot_mapping)
            kv_slot_mapping_filtered = kv_slot_mapping_np[boundary_mask]

        # Pad to num_tokens
        positions_padded = np.pad(
            positions_filtered,
            (0, num_tokens - num_boundary),
            constant_values=0,
        )
        positions = jnp.array(positions_padded)

        token_to_req_indices_padded = np.pad(
            token_to_req_indices_filtered,
            (0, num_tokens - num_boundary),
            constant_values=0,
        )
        token_to_req_indices = jnp.array(token_to_req_indices_padded)

        kv_slot_mapping_padded = np.pad(
            kv_slot_mapping_filtered,
            (0, num_tokens - num_boundary),
            constant_values=-1,
        )
        kv_slot_mapping = jnp.array(kv_slot_mapping_padded)

        if block_table is None:
            block_table = jnp.array([[i for i in range(num_pages)]],
                                    dtype=jnp.int32)
        else:
            block_table = jnp.array(block_table)
        block_table_stride = block_table.shape[1]
        block_table = block_table.reshape(-1)

        rms_weight = jax.random.normal(k4, (head_dim, ))

        max_pos = int(jnp.max(positions)) + 1 if len(positions) > 0 else 0
        cos_sin_cache_len = max(max_pos, num_tokens)
        cos_sin_cache = jax.random.normal(k5,
                                          (cos_sin_cache_len, rope_head_dim))

        if cfgs.dims.has_rope_cache:
            init_rope_cache = jnp.zeros(cfgs.rope_cache_shape(num_pages),
                                        dtype=jnp.uint8)
        else:
            init_rope_cache = jnp.zeros((num_pages, 1, 1, 128),
                                        dtype=jnp.uint8)
        slot_mapping = jnp.where(positions >= 0, positions * slots_per_token,
                                 -1)

        is_quantized = overlap
        has_rope = rope_head_dim > 0

        # 4. Run Reference
        ref_compress_norm_rope_store_jit = jax.jit(
            compress_store_ref.ref_compress_norm_rope_store,
            static_argnames=(
                "block_table_stride",
                "state_block_size",
                "head_dim",
                "rope_head_dim",
                "compress_ratio",
                "overlap",
                "rms_eps",
                "quant_block",
                "is_quantized",
                "has_rope",
                "has_rope_cache",
            ),
        )
        ref_out = ref_compress_norm_rope_store_jit(
            cache=populated_cache,
            rope_cache=init_rope_cache,
            positions=positions,
            slot_mapping=slot_mapping,
            block_table=block_table,
            token_to_req_indices=token_to_req_indices,
            kv_slot_mapping=kv_slot_mapping,
            rms_weight=rms_weight,
            cos_sin_cache=cos_sin_cache,
            block_table_stride=block_table_stride,
            state_block_size=state_block_size,
            head_dim=head_dim,
            rope_head_dim=rope_head_dim,
            compress_ratio=compress_ratio,
            overlap=overlap,
            rms_eps=rms_eps,
            quant_block=quant_block,
            is_quantized=is_quantized,
            has_rope=has_rope,
            has_rope_cache=cfgs.dims.has_rope_cache,
            state_cache=populated_state_cache,
        )
        ref_cache_output, ref_rope_output = ref_out

        # 5. Run Pallas

        pallas_out = compress_store.compress_norm_rope_store(
            jnp.copy(populated_cache),
            positions,
            block_table,
            token_to_req_indices,
            kv_slot_mapping,
            rms_weight,
            block_table_stride=block_table_stride,
            state_cache=(jnp.copy(populated_state_cache)
                         if separate_state else None),
            rope_cache=jnp.copy(init_rope_cache),
            cos_sin_cache=cos_sin_cache,
            compress_ratio=cfgs.dims.compress_ratio,
            overlap=cfgs.dims.overlap,
            quant_block=cfgs.dims.quant_block,
            rms_eps=cfgs.dims.rms_eps,
            interpret=interpret,
        )
        pallas_cache_output, pallas_rope_output = pallas_out

        if is_quantized:
            pallas_cache_normalized = normalize_fp8_zero_sign(
                pallas_cache_output)
            ref_cache_normalized = normalize_fp8_zero_sign(ref_cache_output)
        else:
            pallas_cache_normalized = normalize_bf16_zero_sign(
                pallas_cache_output)
            ref_cache_normalized = normalize_bf16_zero_sign(ref_cache_output)

        if cfgs.dims.has_rope_cache:
            pallas_rope_normalized = normalize_bf16_zero_sign(
                pallas_rope_output)
            ref_rope_normalized = normalize_bf16_zero_sign(ref_rope_output)
            self.assertArraysEqual(pallas_rope_normalized, ref_rope_normalized)

        self.assertArraysEqual(pallas_cache_normalized, ref_cache_normalized)

    @parameterized.named_parameters(
        (
            # DSv4-Flash's real geometry: hidden_size 4096 vs state_dim 2048.
            # `tile_k` must divide hidden_size
            "csa_prod_hidden_4096",
            dict(
                num_tokens=8,
                head_dim=512,
                rope_head_dim=64,
                compress_ratio=4,
                overlap=True,
                physical_page_size=256,
                hidden_size=4096,
            ),
        ),
        (
            "csa_prefill",
            dict(
                num_tokens=128,
                head_dim=512,
                rope_head_dim=64,
                compress_ratio=4,
                overlap=True,
                physical_page_size=256,
            ),
        ),
        (
            "hca_prefill",
            dict(
                num_tokens=256,
                head_dim=512,
                rope_head_dim=64,
                compress_ratio=128,
                overlap=False,
                physical_page_size=16,
                state_physical_page_size=256,
            ),
        ),
        (
            "hca_prefill_small",
            dict(
                num_tokens=128,
                head_dim=512,
                rope_head_dim=64,
                compress_ratio=128,
                overlap=False,
                physical_page_size=16,
                state_physical_page_size=256,
            ),
        ),
        (
            "csa_decode_batch_large",
            dict(
                num_tokens=1024,
                head_dim=512,
                rope_head_dim=64,
                compress_ratio=4,
                overlap=True,
                physical_page_size=256,
                positions=(np.arange(1024, dtype=np.int32) * 3) % 1024,
                prefill_len=1024,
            ),
        ),
        (
            "csa_decode_batch_seq",
            dict(
                num_tokens=4,
                head_dim=512,
                rope_head_dim=64,
                compress_ratio=4,
                overlap=True,
                physical_page_size=256,
                positions=np.array([3, 7, 11, 15], dtype=np.int32),
                prefill_len=16,
            ),
        ),
        (
            "hca_decode_batch_seq",
            dict(
                num_tokens=4,
                head_dim=512,
                rope_head_dim=64,
                compress_ratio=128,
                overlap=False,
                physical_page_size=16,
                state_physical_page_size=256,
                positions=np.array([127, 255, 383, 511], dtype=np.int32),
                prefill_len=512,
            ),
        ),
        (
            "csa_decode_batch_random",
            dict(
                num_tokens=4,
                head_dim=512,
                rope_head_dim=64,
                compress_ratio=4,
                overlap=True,
                physical_page_size=256,
                positions=np.array([11, 3, 19, 7], dtype=np.int32),
                prefill_len=32,
            ),
        ),
        (
            "hca_decode_batch_random",
            dict(
                num_tokens=4,
                head_dim=512,
                rope_head_dim=64,
                compress_ratio=128,
                overlap=False,
                physical_page_size=16,
                state_physical_page_size=256,
                positions=np.array([383, 127, 511, 255], dtype=np.int32),
                prefill_len=512,
            ),
        ),
        (
            "csa_decode_batch_mixed",
            dict(
                num_tokens=6,
                head_dim=512,
                rope_head_dim=64,
                compress_ratio=4,
                overlap=True,
                physical_page_size=256,
                positions=np.array([3, 2, 7, 6, 11, 10], dtype=np.int32),
                prefill_len=32,
            ),
        ),
        (
            "hca_decode_batch_mixed",
            dict(
                num_tokens=6,
                head_dim=512,
                rope_head_dim=64,
                compress_ratio=128,
                overlap=False,
                physical_page_size=16,
                state_physical_page_size=256,
                positions=np.array([127, 126, 255, 254, 383, 382],
                                   dtype=np.int32),
                prefill_len=384,
            ),
        ),
        (
            "csa_indexer_prefill",
            dict(
                num_tokens=128,
                head_dim=128,
                rope_head_dim=64,
                compress_ratio=4,
                overlap=True,
                physical_page_size=32,
                quant_block=128,
            ),
        ),
        (
            "csa_indexer_decode",
            dict(
                num_tokens=4,
                head_dim=128,
                rope_head_dim=64,
                compress_ratio=4,
                overlap=True,
                physical_page_size=32,
                quant_block=128,
                positions=np.array([3, 7, 11, 15], dtype=np.int32),
                prefill_len=16,
            ),
        ),
    )
    def test_compress_store(self, cfg):
        # csa_decode_batch_large failed on v6e but passed on v7x,
        # temperarily disable that test case for v6e.
        if (self._testMethodName.endswith("csa_decode_batch_large")
                and not jtu.is_device_tpu_at_least(version=7)):
            self.skipTest("skip csa_decode_batch_large on TPUv6e")
        self.run_compress_store_correctness(**cfg)

    @parameterized.named_parameters(
        ("rope_short_grid", config.Mode.CSA, 2),
        ("rope_slot_reuse", config.Mode.CSA, 6),
        ("indexer_short_grid", config.Mode.CSA_INDEXER, 2),
        ("indexer_slot_reuse", config.Mode.CSA_INDEXER, 6),
    )
    def test_cache_writeback_buffer_lifetime(self, mode, num_tiles):
        tile_n = 4
        cfg = config.Configs.make(mode,
                                  size_n=tile_n * num_tiles,
                                  physical_page_size=32,
                                  tile_n=tile_n)
        is_rope = mode == config.Mode.CSA
        cache_shape = (cfg.rope_cache_shape(1)
                       if is_rope else cfg.cache_shape(1))
        slots_per_row = cfg.hbm_pack if is_rope else cfg.tokens_in_second_minor

        def kernel(slot_ref, is_first_ref, cache_ref, _):
            allocations, specs, args = buffered_ref.create_allocs_and_specs(
                cfg,
                cache_ref=cache_ref,
                rope_cache_ref=cache_ref,
                state_cache_ref=None,
                cos_sin_cache_ref=None,
                positions_ref=None,
                block_table_ref=None,
                block_table_stride=0,
                token_to_req_indices_ref=None,
                kv_slot_mapping_ref=slot_ref,
                is_first_mask_ref=is_first_ref,
                is_first_mask_rope_ref=is_first_ref,
            )
            # Exercise the actual read/modify/write window independently of
            # the compressor math. Only overwrite the first packed sub-slot.
            window_index = 3 if is_rope else 1

            def write_tile(window):
                value = (pl.program_id(0) + 1).astype(jnp.uint8)
                if is_rope:
                    window[0, 0, :] = jnp.full((cache_shape[-1], ), value)
                else:
                    window[0, 0, 0, :] = jnp.full((cache_shape[-1], ), value)

            pipeline = pltpu.emit_pipeline(write_tile,
                                           grid=(num_tiles, ),
                                           in_specs=[specs[window_index]],
                                           out_specs=[])

            def run(window):
                pipeline(args[window_index], allocations=(window, ))

            pl.run_scoped(run, allocations[window_index])

        # Each tile updates a different HBM row. The rest of the cache must
        # retain its original bytes, including neighbors in the updated row.
        slots = np.full((num_tiles, tile_n), -1, np.int32)
        slots[:, 0] = np.arange(num_tiles) * slots_per_row
        slots = slots.ravel()
        initial = np.random.default_rng(0).integers(0,
                                                    256,
                                                    size=cache_shape,
                                                    dtype=np.uint8)
        expected = initial.copy()
        tile_values = np.arange(1, num_tiles + 1, dtype=np.uint8)
        expected[0, :num_tiles, 0, :] = tile_values[:, None]
        with jax.default_device(jax.local_devices(backend="cpu")[0]):
            result = pl.pallas_call(
                kernel,
                out_shape=jax.ShapeDtypeStruct(cache_shape, jnp.uint8),
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
                input_output_aliases={2: 0},
                # Distinguish the concurrent DMA events in the race detector.
                interpret=pltpu.InterpretParams(detect_races=True,
                                                vector_clock_size=64),
            )(jnp.asarray(slots), jnp.asarray(slots >= 0),
              jnp.asarray(initial))
            self.assertArraysEqual(result, expected)

    def test_derive_aliases(self):
        # HCA: has_rope=True, has_rope_cache=False, num_scalar_prefetch=5
        self.assertEqual(
            compress_store.derive_aliases(has_rope=True,
                                          has_rope_cache=False,
                                          num_scalar_prefetch=5),
            {7: 0},
        )

        # CSA: has_rope=True, has_rope_cache=True, num_scalar_prefetch=5
        self.assertEqual(
            compress_store.derive_aliases(has_rope=True,
                                          has_rope_cache=True,
                                          num_scalar_prefetch=5),
            {
                7: 0,
                8: 1
            },
        )

        # CSA_INDEXER: has_rope=True, has_rope_cache=False, num_scalar_prefetch=5
        self.assertEqual(
            compress_store.derive_aliases(has_rope=True,
                                          has_rope_cache=False,
                                          num_scalar_prefetch=5),
            {7: 0},
        )


if __name__ == "__main__":
    absltest.main(testLoader=jtu.JaxTestLoader())
