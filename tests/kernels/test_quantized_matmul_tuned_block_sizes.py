# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for quantized_matmul tuned block sizes lookup and validity."""

from unittest import mock

import jax.numpy as jnp
import pytest

from tpu_inference.kernels.quantized_matmul import tuned_block_sizes as tbs
from tpu_inference.kernels.quantized_matmul import util

QWEN3_V6E_SHAPES = [
    # (n_batch, n_out, n_in, x_q_dtype, w_q_dtype, expected_block)
    (128, 9728, 2560, "int8", "int8", tbs.TunedValue(128, 1024, 2560)),
    (128, 2560, 9728, "int8", "int8", tbs.TunedValue(128, 512, 9728)),
    (1024, 9728, 2560, "int8", "int8", tbs.TunedValue(1024, 1024, 2560)),
    (128, 12288, 4096, "int8", "int8", tbs.TunedValue(128, 1024, 4096)),
    (512, 4096, 12288, "int8", "int8", tbs.TunedValue(512, 1024, 12288)),
    (16, 9728, 2560, "bfloat16", "int8", tbs.TunedValue(16, 1024, 2560)),
    (128, 4096, 12288, "bfloat16", "int8", tbs.TunedValue(128, 512, 12288)),
]


@pytest.mark.parametrize(
    "n_batch,n_out,n_in,x_q_dtype,w_q_dtype,expected",
    QWEN3_V6E_SHAPES,
)
def test_qwen3_v6e_tuned_block_sizes_lookup(
    n_batch: int,
    n_out: int,
    n_in: int,
    x_q_dtype: str,
    w_q_dtype: str,
    expected: tbs.TunedValue,
):
    """Verify Qwen3-4B/8B shapes hit v6e tuned entries instead of 128^3 fallback."""
    with mock.patch.object(tbs, "get_tpu_version", return_value=6):
        got = tbs.get_tuned_block_sizes(
            n_batch=n_batch,
            n_out=n_out,
            n_in=n_in,
            x_q_dtype=x_q_dtype,
            w_q_dtype=w_q_dtype,
        )
    assert got == expected


@pytest.mark.parametrize(
    "n_batch,n_out,n_in,x_q_dtype,w_q_dtype,expected",
    QWEN3_V6E_SHAPES,
)
def test_qwen3_v6e_tuned_block_sizes_fit_vmem_and_alignment(
    n_batch: int,
    n_out: int,
    n_in: int,
    x_q_dtype: str,
    w_q_dtype: str,
    expected: tbs.TunedValue,
):
    """Verify each added v6e tile has valid dimensions and fits within v6e VMEM."""
    bb, ob, ib = (expected.batch_block_size, expected.out_block_size,
                  expected.in_block_size)
    assert bb <= n_batch
    assert ob <= n_out
    assert ib <= n_in
    assert ob % 128 == 0
    assert ib % 128 == 0

    padded_b = util.next_multiple(n_batch, bb)
    padded_o = util.next_multiple(n_out, ob)
    padded_i = util.next_multiple(n_in, ib)
    nb, no, ni = padded_b // bb, padded_o // ob, padded_i // ib
    quant_act = x_q_dtype != "bfloat16"
    save_acc = ni > 1
    save_x_q = quant_act and ni == 1 and no > 1
    acc_dtype = jnp.int32 if quant_act else jnp.float32
    upper = tbs.DEVICE_VMEM_LIMIT[6]

    vmem_bytes = util.get_vmem_limit(
        n_batch=nb,
        n_out=no,
        n_in=ni,
        batch_block_size=bb,
        out_block_size=ob,
        in_block_size=ib,
        x_dtype=jnp.bfloat16,
        x_q_dtype=jnp.dtype(x_q_dtype),
        w_q_dtype=jnp.dtype(w_q_dtype),
        scale_dtype=jnp.float32,
        out_dtype=jnp.bfloat16,
        acc_dtype=acc_dtype,
        save_acc=save_acc,
        save_x_q=save_x_q,
        upper_limit_bytes=upper,
    )
    assert 0 < vmem_bytes <= upper
