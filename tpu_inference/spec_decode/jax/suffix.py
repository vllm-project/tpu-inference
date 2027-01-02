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
"""On-TPU pure-JAX suffix speculative decoding proposer.

Maintains per-request ring buffers and a shared per-group corpus ring buffer
directly in TPU HBM, executing DP-rank token extraction, ring-buffer update,
and ATTN_DATA-sharded longest-suffix matching in a single fused XLA step with
zero host-to-device transfers on steady-state decode steps.
"""

from __future__ import annotations

import hashlib
import os
from functools import partial
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec

from tpu_inference.layers.common.sharding import ShardingAxisName
from tpu_inference.logger import init_logger

logger = init_logger(__name__)

PLACEHOLDER_TOKEN_ID = -1
SENTINEL_TOKEN_ID = -1


@jax.jit
def _tpu_suffix_clear_groups(
    corpus_cursor: jax.Array,
    corpus_valid: jax.Array,
    clear_mask: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    corpus_cursor = jnp.where(clear_mask, 0, corpus_cursor)
    corpus_valid = jnp.where(clear_mask, 0, corpus_valid)
    return corpus_cursor, corpus_valid


@partial(jax.jit, static_argnames=("archive_max_len", ))
def _tpu_suffix_archive_finished(
    req_buf: jax.Array,
    req_cursor: jax.Array,
    req_valid: jax.Array,
    req_gen_len: jax.Array,
    corpus_buf: jax.Array,
    corpus_cursor: jax.Array,
    corpus_valid: jax.Array,
    fin_slots: jax.Array,
    fin_groups: jax.Array,
    fin_mask: jax.Array,
    archive_max_len: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    w_req = req_buf.shape[1]
    w_corp = corpus_buf.shape[1]
    max_len = min(archive_max_len, w_corp - 1, w_req)
    offs_src = jnp.arange(max_len, dtype=jnp.int32)
    offs_dst = jnp.arange(max_len + 1, dtype=jnp.int32)

    def _one(carry, idx):
        c_buf, c_cur, c_val = carry
        valid = fin_mask[idx]
        slot = fin_slots[idx]
        grp = fin_groups[idx]

        # Include 3 trailing prompt tokens ahead of generated output so the
        # first generated token of a subsequent matching request can draft from
        # the archived corpus.
        n = jnp.minimum(req_gen_len[slot] + 3, req_valid[slot])
        n = jnp.minimum(n, max_len)
        n = jnp.where(valid & (req_gen_len[slot] > 0), n, 0)
        do_write = n > 0

        start = (req_cursor[slot] - n) % w_req
        src_cols = (start + offs_src) % w_req
        toks = req_buf[slot, src_cols]

        toks_with_sep = jnp.concatenate(
            [toks, jnp.array([SENTINEL_TOKEN_ID], dtype=jnp.int32)], axis=0)
        toks_with_sep = jnp.where(offs_dst == n, SENTINEL_TOKEN_ID,
                                  toks_with_sep)

        cur = c_cur[grp]
        dst_cols = (cur + offs_dst) % w_corp
        write_mask = (offs_dst <= n) & do_write
        old = c_buf[grp, dst_cols]
        c_buf = c_buf.at[grp, dst_cols].set(
            jnp.where(write_mask, toks_with_sep, old))
        adv = jnp.where(do_write, n + 1, 0)
        c_cur = c_cur.at[grp].set((cur + adv) % w_corp)
        c_val = c_val.at[grp].set(jnp.minimum(c_val[grp] + adv, w_corp))
        return (c_buf, c_cur, c_val), None

    num_fin = fin_slots.shape[0]
    (corpus_buf, corpus_cursor, corpus_valid), _ = jax.lax.scan(
        _one,
        (corpus_buf, corpus_cursor, corpus_valid),
        jnp.arange(num_fin, dtype=jnp.int32),
    )
    return corpus_buf, corpus_cursor, corpus_valid


@jax.jit
def _tpu_suffix_seed_slots(
    req_buf: jax.Array,
    req_cursor: jax.Array,
    req_valid: jax.Array,
    req_gen_len: jax.Array,
    query_tail: jax.Array,
    slot_map: jax.Array,
    is_new: jax.Array,
    seed_buf: jax.Array,
    seed_len: jax.Array,
    seed_tail: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    w_req = req_buf.shape[1]
    req_buf = req_buf[slot_map]
    req_cursor = req_cursor[slot_map]
    req_valid = req_valid[slot_map]
    req_gen_len = req_gen_len[slot_map]
    query_tail = query_tail[slot_map]

    req_buf = jnp.where(is_new[:, None], seed_buf, req_buf)
    req_cursor = jnp.where(is_new, seed_len % w_req, req_cursor)
    req_valid = jnp.where(is_new, seed_len, req_valid)
    req_gen_len = jnp.where(is_new, 0, req_gen_len)
    query_tail = jnp.where(is_new[:, None], seed_tail, query_tail)
    return req_buf, req_cursor, req_valid, req_gen_len, query_tail


@partial(
    jax.jit,
    static_argnames=(
        "num_spec",
        "vocab_size",
        "max_num_reqs",
        "max_num_reqs_per_dp_rank",
        "max_match",
        "min_match",
        "enable_group_share",
        "max_siblings",
        "mesh",
    ),
)
def _tpu_suffix_fused_step(
    req_buf: jax.Array,
    req_cursor: jax.Array,
    req_valid: jax.Array,
    req_gen_len: jax.Array,
    query_tail: jax.Array,
    corpus_buf: jax.Array,
    corpus_cursor: jax.Array,
    corpus_valid: jax.Array,
    slot_map: jax.Array,
    active_mask: jax.Array,
    req_group_id: jax.Array,
    sibling_slots: jax.Array,
    sibling_mask: jax.Array,
    draft_lengths: jax.Array,
    sampled_token_ids: jax.Array,
    num_spec: int,
    vocab_size: int,
    max_num_reqs: int,
    max_num_reqs_per_dp_rank: int,
    max_match: int,
    min_match: int,
    enable_group_share: bool,
    max_siblings: int,
    mesh: jax.sharding.Mesh,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
           jax.Array]:
    """Fused step: DP token extraction, ring-buffer update, and suffix search."""
    num_slots = max_num_reqs
    w_req = req_buf.shape[1]
    max_m = max_match
    k_spec = num_spec

    rep = PartitionSpec()
    d1 = PartitionSpec(ShardingAxisName.ATTN_DATA)
    d2 = PartitionSpec(ShardingAxisName.ATTN_DATA, None)
    d1_sharding = NamedSharding(mesh, d1)
    d2_sharding = NamedSharding(mesh, d2)

    # 1. Extract newly accepted tokens per DP rank via shard_map.
    def _extract_per_rank(d_lens, s_toks):
        batch_size = d_lens.shape[0]
        idx_range = jax.lax.broadcasted_iota(jnp.int32, (batch_size, k_spec),
                                             1)
        valid_draft_mask = idx_range < d_lens[:, None]
        seg_starts = jnp.pad(jnp.cumsum(d_lens)[:-1], (1, 0),
                             constant_values=0)
        main_idx = jnp.where(valid_draft_mask, seg_starts[:, None] + idx_range,
                             0)
        main_toks = jnp.where(valid_draft_mask, s_toks[main_idx],
                              PLACEHOLDER_TOKEN_ID)
        main_toks = jnp.where((main_toks >= 0) & (main_toks < vocab_size),
                              main_toks, PLACEHOLDER_TOKEN_ID)

        bonus_toks = s_toks[-batch_size:]
        bonus_toks = jnp.where((bonus_toks >= 0) & (bonus_toks < vocab_size),
                               bonus_toks, PLACEHOLDER_TOKEN_ID)

        num_valid_main = jnp.sum(main_toks != PLACEHOLDER_TOKEN_ID, axis=1)
        has_bonus = (bonus_toks != PLACEHOLDER_TOKEN_ID).astype(jnp.int32)
        num_acc_b = num_valid_main + has_bonus

        new_toks_b = jnp.full((batch_size, k_spec + 1),
                              PLACEHOLDER_TOKEN_ID,
                              dtype=jnp.int32)
        new_toks_b = new_toks_b.at[:, :k_spec].set(main_toks)
        rows_b = jnp.arange(batch_size, dtype=jnp.int32)
        bonus_col = jnp.minimum(num_valid_main, k_spec)
        existing_at_bonus = new_toks_b[rows_b, bonus_col]
        new_toks_b = new_toks_b.at[rows_b, bonus_col].set(
            jnp.where(has_bonus > 0, bonus_toks, existing_at_bonus))

        pad_r = max_num_reqs_per_dp_rank - batch_size
        new_toks_r = jnp.pad(new_toks_b, ((0, pad_r), (0, 0)),
                             constant_values=PLACEHOLDER_TOKEN_ID)
        num_acc_r = jnp.pad(num_acc_b, (0, pad_r), constant_values=0)
        return new_toks_r, num_acc_r

    new_toks, num_acc = jax.shard_map(
        _extract_per_rank,
        mesh=mesh,
        in_specs=(d1, d1),
        out_specs=(d2, d1),
    )(draft_lengths, sampled_token_ids)

    # 2. Update replicated persistent ring buffers and query_tail.
    req_buf = req_buf[slot_map]
    req_cursor = req_cursor[slot_map]
    req_valid = req_valid[slot_map]
    req_gen_len = req_gen_len[slot_map]
    query_tail = query_tail[slot_map]

    num_acc = jnp.where(active_mask, num_acc, 0)

    offsets = jnp.arange(k_spec + 1, dtype=jnp.int32)[None, :]
    w_mask = offsets < num_acc[:, None]
    w_cols = (req_cursor[:, None] + offsets) % w_req
    w_rows = jnp.broadcast_to(
        jnp.arange(num_slots, dtype=jnp.int32)[:, None],
        (num_slots, k_spec + 1))
    req_buf = req_buf.at[w_rows, w_cols].set(
        jnp.where(w_mask, new_toks, req_buf[w_rows, w_cols]))
    req_cursor = (req_cursor + num_acc) % w_req
    req_valid = jnp.minimum(req_valid + num_acc, w_req)
    req_gen_len = jnp.minimum(req_gen_len + num_acc, w_req)

    concat_tail = jnp.concatenate(
        [query_tail, jnp.maximum(new_toks, 0)], axis=1)
    t_idx = num_acc[:, None] + jnp.arange(max_m, dtype=jnp.int32)[None, :]
    query_tail = jnp.take_along_axis(concat_tail, t_idx, axis=1)

    # 3. Sharded contiguous longest-suffix search across ATTN_DATA.
    def _search_buf(
        buf: jax.Array,
        cursor: jax.Array,
        valid_len: jax.Array,
        q: jax.Array,
        exclude_head: bool,
        check_sentinels: bool,
    ) -> tuple[jax.Array, jax.Array]:
        w_len = buf.shape[0]
        scan_len = w_len - k_spec
        buf_pad = jnp.pad(buf, (max_m - 1, 0),
                          constant_values=SENTINEL_TOKEN_ID)
        match_len = jnp.zeros((scan_len, ), dtype=jnp.int32)
        still = jnp.ones((scan_len, ), dtype=jnp.bool_)
        for j in range(max_m):
            off = max_m - 1 - j
            tok = buf_pad[off:off + scan_len]
            eq = (tok == q[off]) & (tok >= 0) & still
            still = eq
            match_len = match_len + eq.astype(jnp.int32)

        end_pos = jnp.arange(scan_len, dtype=jnp.int32)
        in_valid = (end_pos + k_spec) < valid_len
        dist_from_cursor = (cursor - end_pos) % w_len
        wrapped = valid_len >= w_len
        not_head = dist_from_cursor > (k_spec + 2 if exclude_head else k_spec +
                                       1)
        not_seam = (~wrapped) | (dist_from_cursor < (w_len - max_m))

        ok = in_valid & not_head & not_seam & (match_len >= min_match)
        if check_sentinels:
            for d in range(k_spec):
                ok = ok & (buf[1 + d:1 + d + scan_len] >= 0)

        recency = w_len - dist_from_cursor
        score = jnp.where(ok, match_len * (w_len + 1) + recency, -1)
        best_idx = jnp.argmax(score)
        best_score = score[best_idx]
        best_len = jnp.where(best_score >= 0, match_len[best_idx], 0)
        draft = jax.lax.dynamic_slice(buf_pad, (best_idx + max_m, ),
                                      (k_spec, ))
        return draft, best_len

    def _search_per_rank(
        all_req_buf,
        all_req_cur,
        all_req_val,
        all_corp_buf,
        all_corp_cur,
        all_corp_val,
        l_buf,
        l_cur,
        l_val,
        l_tail,
        l_gid,
        l_sib_slots,
        l_sib_mask,
    ):

        def _draft_one(r_buf, r_cur, r_val, q, g_id, sib_slots, sib_mask):
            best_draft, best_len = _search_buf(
                r_buf,
                r_cur,
                r_val,
                q,
                exclude_head=True,
                check_sentinels=False,
            )

            if enable_group_share:
                d_corp, l_corp = _search_buf(
                    all_corp_buf[g_id],
                    all_corp_cur[g_id],
                    all_corp_val[g_id],
                    q,
                    exclude_head=False,
                    check_sentinels=True,
                )
                use_corp = l_corp > best_len
                best_draft = jnp.where(use_corp, d_corp, best_draft)
                best_len = jnp.maximum(best_len, l_corp)

                for s in range(max_siblings):
                    s_idx = sib_slots[s]
                    s_ok = sib_mask[s]
                    d_sib, l_sib = _search_buf(
                        all_req_buf[s_idx],
                        all_req_cur[s_idx],
                        all_req_val[s_idx],
                        q,
                        exclude_head=False,
                        check_sentinels=False,
                    )
                    l_sib = jnp.where(s_ok, l_sib, 0)
                    use_sib = l_sib > best_len
                    best_draft = jnp.where(use_sib, d_sib, best_draft)
                    best_len = jnp.maximum(best_len, l_sib)

            fallback = jnp.full((k_spec, ), q[max_m - 1], dtype=jnp.int32)
            return jnp.where(best_len >= min_match, best_draft,
                             fallback), best_len

        return jax.vmap(_draft_one)(l_buf, l_cur, l_val, l_tail, l_gid,
                                    l_sib_slots, l_sib_mask)

    local_buf = jax.lax.with_sharding_constraint(req_buf, d2_sharding)
    local_cur = jax.lax.with_sharding_constraint(req_cursor, d1_sharding)
    local_val = jax.lax.with_sharding_constraint(req_valid, d1_sharding)
    local_tail = jax.lax.with_sharding_constraint(query_tail, d2_sharding)

    draft_tokens, best_len = jax.shard_map(
        _search_per_rank,
        mesh=mesh,
        in_specs=(rep, rep, rep, rep, rep, rep, d2, d1, d1, d2, d1, d2, d2),
        out_specs=(d2, d1),
    )(
        req_buf,
        req_cursor,
        req_valid,
        corpus_buf,
        corpus_cursor,
        corpus_valid,
        local_buf,
        local_cur,
        local_val,
        local_tail,
        req_group_id,
        sibling_slots,
        sibling_mask,
    )
    draft_tokens = jax.lax.with_sharding_constraint(draft_tokens, d2_sharding)
    best_len = jax.lax.with_sharding_constraint(best_len, d1_sharding)
    return (draft_tokens, best_len, req_buf, req_cursor, req_valid,
            req_gen_len, query_tail)


class TpuSuffixProposer:
    """On-TPU pure-JAX suffix proposer compatible with async scheduling."""

    def __init__(self, vllm_config: Any, runner: Any):
        self.vllm_config = vllm_config
        self.runner = runner
        self.spec_cfg = vllm_config.speculative_config
        self.num_spec = int(self.spec_cfg.num_speculative_tokens)
        self.max_num_reqs = int(runner.max_num_reqs)
        self.dp_size = int(getattr(runner, "dp_size", 1))
        assert self.max_num_reqs % self.dp_size == 0
        self.max_num_reqs_per_dp_rank = self.max_num_reqs // self.dp_size
        self.vocab_size = int(vllm_config.model_config.get_vocab_size())

        self.req_window = int(os.environ.get("TPU_SUFFIX_REQ_WINDOW", "8192"))
        self.corp_window = int(os.environ.get("TPU_SUFFIX_CORP_WINDOW",
                                              "8192"))
        self.max_groups = int(os.environ.get("TPU_SUFFIX_MAX_GROUPS", "128"))

        cfg_depth = getattr(self.spec_cfg, "suffix_decoding_max_tree_depth",
                            None)
        default_max_match = min(int(cfg_depth), 24) if cfg_depth else 24
        self.max_match = int(
            os.environ.get("TPU_SUFFIX_MAX_MATCH", str(default_max_match)))
        self.min_match = int(os.environ.get("TPU_SUFFIX_MIN_MATCH", "1"))
        self.max_siblings = int(os.environ.get("TPU_SUFFIX_MAX_SIBLINGS", "3"))
        self.archive_batch = int(
            os.environ.get("TPU_SUFFIX_ARCHIVE_BATCH", "4"))
        self.archive_max_len = int(
            os.environ.get("TPU_SUFFIX_ARCHIVE_MAX_LEN", "1024"))

        max_cached_reqs = getattr(self.spec_cfg,
                                  "suffix_decoding_max_cached_requests", None)
        default_group_share = "0" if max_cached_reqs == 0 else "1"
        self.enable_group_share = (os.environ.get("TPU_SUFFIX_GROUP_SHARE",
                                                  default_group_share) == "1")

        self._initialized = False
        self._prev_req_ids: list[Optional[str]] = [None] * self.max_num_reqs
        self._prev_group_ids: list[int] = [0] * self.max_num_reqs
        self._group_hash_to_slot: dict[bytes, int] = {}
        self._slot_to_group_hash: dict[int, bytes] = {}
        self._pending_clear_groups: set[int] = set()
        self._req_group_cache: dict[str, int] = {}
        self._next_group_slot = 0

        # Steady-state device metadata cache to avoid per-step H2D transfers.
        self._cached_layout_key: Optional[tuple] = None
        self._identity_slot_map_d: Optional[jax.Array] = None
        self._cached_active_mask_d: Optional[jax.Array] = None
        self._cached_req_group_id_d: Optional[jax.Array] = None
        self._cached_sibling_slots_d: Optional[jax.Array] = None
        self._cached_sibling_mask_d: Optional[jax.Array] = None

        self.req_buf: Optional[jax.Array] = None
        self.req_cursor: Optional[jax.Array] = None
        self.req_valid: Optional[jax.Array] = None
        self.req_gen_len: Optional[jax.Array] = None
        self.query_tail: Optional[jax.Array] = None
        self.corpus_buf: Optional[jax.Array] = None
        self.corpus_cursor: Optional[jax.Array] = None
        self.corpus_valid: Optional[jax.Array] = None

    def load_model(self, *args: Any, **kwargs: Any) -> None:
        if self._initialized:
            return
        mesh = self.runner.mesh
        rep_sharding = NamedSharding(mesh, PartitionSpec())
        num_slots = self.max_num_reqs

        self.req_buf = jax.device_put(
            jnp.full((num_slots, self.req_window),
                     SENTINEL_TOKEN_ID,
                     dtype=jnp.int32),
            rep_sharding,
        )
        self.req_cursor = jax.device_put(
            jnp.zeros((num_slots, ), dtype=jnp.int32), rep_sharding)
        self.req_valid = jax.device_put(
            jnp.zeros((num_slots, ), dtype=jnp.int32), rep_sharding)
        self.req_gen_len = jax.device_put(
            jnp.zeros((num_slots, ), dtype=jnp.int32), rep_sharding)
        self.query_tail = jax.device_put(
            jnp.zeros((num_slots, self.max_match), dtype=jnp.int32),
            rep_sharding)

        self.corpus_buf = jax.device_put(
            jnp.full((self.max_groups, self.corp_window),
                     SENTINEL_TOKEN_ID,
                     dtype=jnp.int32),
            rep_sharding,
        )
        self.corpus_cursor = jax.device_put(
            jnp.zeros((self.max_groups, ), dtype=jnp.int32), rep_sharding)
        self.corpus_valid = jax.device_put(
            jnp.zeros((self.max_groups, ), dtype=jnp.int32), rep_sharding)
        self._identity_slot_map_d = jax.device_put(
            np.arange(num_slots, dtype=np.int32), rep_sharding)
        self._initialized = True
        logger.info(
            "[TpuSuffixProposer] Initialized on TPU: R=%d (dp=%d, "
            "per_rank=%d), K=%d, W_req=%d, W_corp=%d, G=%d, max_match=%d, "
            "min_match=%d, max_siblings=%d, group_share=%s, vocab=%d",
            num_slots,
            self.dp_size,
            self.max_num_reqs_per_dp_rank,
            self.num_spec,
            self.req_window,
            self.corp_window,
            self.max_groups,
            self.max_match,
            self.min_match,
            self.max_siblings,
            self.enable_group_share,
            self.vocab_size,
        )

    def _get_group_slot(self, req_id: str, prompt_tokens: np.ndarray) -> int:
        """Assign a shared corpus/sibling group slot from the prompt tail.

        Hashing the trailing 256 prompt tokens avoids collisions on shared
        leading system prompts and on leading multimodal image-pad spans
        (e.g., hundreds of <|image_pad|> tokens before the user question).
        """
        cached = self._req_group_cache.get(req_id)
        if cached is not None:
            return cached
        n = len(prompt_tokens)
        start = max(0, n - 256)
        h = hashlib.blake2b(prompt_tokens[start:n].tobytes(),
                            digest_size=8).digest()
        slot = self._group_hash_to_slot.get(h)
        if slot is None:
            slot = self._next_group_slot % self.max_groups
            self._next_group_slot += 1
            old_h = self._slot_to_group_hash.get(slot)
            if old_h is not None and old_h != h:
                self._group_hash_to_slot.pop(old_h, None)
                self._pending_clear_groups.add(slot)
            self._group_hash_to_slot[h] = slot
            self._slot_to_group_hash[slot] = h
        self._req_group_cache[req_id] = slot
        if len(self._req_group_cache) > 8192:
            self._req_group_cache.clear()
        return slot

    def propose_on_tpu(
        self,
        spec_decode_metadata: Any,
        sampled_output: jax.Array,
        discard_sampled_tokens_req_indices: list[int],
    ) -> jax.Array:
        draft_tokens, _ = self.propose_on_tpu_with_lens(
            spec_decode_metadata,
            sampled_output,
            discard_sampled_tokens_req_indices,
        )
        return draft_tokens

    def propose_on_tpu_with_lens(
        self,
        spec_decode_metadata: Any,
        sampled_output: jax.Array,
        discard_sampled_tokens_req_indices: list[int],
    ) -> tuple[jax.Array, jax.Array]:
        if not self._initialized:
            self.load_model()

        num_slots = self.max_num_reqs
        w_req = self.req_window
        max_m = self.max_match
        s_sib = self.max_siblings
        dp_size = self.dp_size
        per_rank = self.max_num_reqs_per_dp_rank

        num_reqs = self.runner.input_batch.num_reqs
        cur_req_ids = self.runner.input_batch.req_ids[:num_reqs]
        discard_set = set(discard_sampled_tokens_req_indices)

        req_indices_dp = getattr(spec_decode_metadata, "req_indices_dp", None)
        if not req_indices_dp:
            req_indices_dp = {0: list(range(num_reqs))}

        mesh = self.runner.mesh
        rep_sharding = NamedSharding(mesh, PartitionSpec())
        d1_sharding = NamedSharding(mesh,
                                    PartitionSpec(ShardingAxisName.ATTN_DATA))
        d2_sharding = NamedSharding(
            mesh, PartitionSpec(ShardingAxisName.ATTN_DATA, None))

        # Detect steady-state decode layout to bypass host work and H2D copies.
        active_entries: list[tuple[int, int, str]] = []
        layout_slots: list[Optional[str]] = [None] * num_slots
        active_flags = [False] * num_slots
        for dp_rank in range(dp_size):
            for j, req_idx in enumerate(req_indices_dp.get(dp_rank, [])):
                dp_slot = j + dp_rank * per_rank
                rid = cur_req_ids[req_idx]
                active_entries.append((dp_slot, req_idx, rid))
                layout_slots[dp_slot] = rid
                active_flags[dp_slot] = req_idx not in discard_set

        layout_key = (tuple(layout_slots), tuple(active_flags))
        if layout_key == self._cached_layout_key:
            decode_slot_map_d = self._identity_slot_map_d
            active_mask_d = self._cached_active_mask_d
            req_group_id_d = self._cached_req_group_id_d
            sibling_slots_d = self._cached_sibling_slots_d
            sibling_mask_d = self._cached_sibling_mask_d
        else:
            cur_req_set = {rid for _, _, rid in active_entries}

            # 1. Archive finished requests into their group corpus deterministically.
            if self.enable_group_share:
                finished: list[tuple[str, int, int]] = []
                for old_slot, old_rid in enumerate(self._prev_req_ids):
                    if old_rid is not None and old_rid not in cur_req_set:
                        finished.append((old_rid, old_slot,
                                         self._prev_group_ids[old_slot]))
                if finished:
                    finished.sort(key=lambda x: x[0])
                    batch_f = self.archive_batch
                    for offset in range(0, len(finished), batch_f):
                        chunk = finished[offset:offset + batch_f]
                        fin_slots = np.zeros((batch_f, ), dtype=np.int32)
                        fin_groups = np.zeros((batch_f, ), dtype=np.int32)
                        fin_mask = np.zeros((batch_f, ), dtype=np.bool_)
                        for j, (_, sl, gr) in enumerate(chunk):
                            fin_slots[j] = sl
                            fin_groups[j] = gr
                            fin_mask[j] = True
                        fs_d, fg_d, fm_d = jax.device_put(
                            (fin_slots, fin_groups, fin_mask), rep_sharding)
                        (self.corpus_buf, self.corpus_cursor,
                         self.corpus_valid) = _tpu_suffix_archive_finished(
                             self.req_buf,
                             self.req_cursor,
                             self.req_valid,
                             self.req_gen_len,
                             self.corpus_buf,
                             self.corpus_cursor,
                             self.corpus_valid,
                             fs_d,
                             fg_d,
                             fm_d,
                             archive_max_len=self.archive_max_len,
                         )

            # 2. Remap persistent slots, assign groups, and build live sibling table.
            prev_id_to_slot = {
                rid: idx
                for idx, rid in enumerate(self._prev_req_ids)
                if rid is not None
            }
            slot_map = np.arange(num_slots, dtype=np.int32)
            is_new = np.zeros((num_slots, ), dtype=np.bool_)
            req_group_id = np.zeros((num_slots, ), dtype=np.int32)
            active_mask = np.asarray(active_flags, dtype=np.bool_)

            token_ids_cpu = self.runner.input_batch.token_ids_cpu
            num_prompt_tokens = self.runner.input_batch.num_prompt_tokens

            any_new = False
            new_entries: list[tuple[int, int, int]] = []
            new_prev_ids: list[Optional[str]] = [None] * num_slots
            new_prev_groups: list[int] = [0] * num_slots
            group_to_active_slots: dict[int, list[int]] = {}

            for dp_slot, req_idx, rid in active_entries:
                new_prev_ids[dp_slot] = rid
                old_slot = prev_id_to_slot.get(rid)
                if old_slot is not None:
                    slot_map[dp_slot] = old_slot
                    g_cached = self._req_group_cache.get(rid)
                    if g_cached is not None:
                        g = g_cached
                    else:
                        p_len = int(num_prompt_tokens[req_idx])
                        g = self._get_group_slot(
                            rid,
                            np.asarray(token_ids_cpu[req_idx, :p_len],
                                       dtype=np.int32),
                        )
                else:
                    any_new = True
                    is_new[dp_slot] = True
                    p_len = int(num_prompt_tokens[req_idx])
                    p_toks = np.asarray(token_ids_cpu[req_idx, :p_len],
                                        dtype=np.int32)
                    g = self._get_group_slot(rid, p_toks)
                    new_entries.append((dp_slot, req_idx, p_len))
                req_group_id[dp_slot] = g
                new_prev_groups[dp_slot] = g
                group_to_active_slots.setdefault(g, []).append(dp_slot)

            self._prev_req_ids = new_prev_ids
            self._prev_group_ids = new_prev_groups

            if self.enable_group_share and self._pending_clear_groups:
                clear_mask = np.zeros((self.max_groups, ), dtype=np.bool_)
                for g_cl in self._pending_clear_groups:
                    clear_mask[g_cl] = True
                self._pending_clear_groups.clear()
                clear_mask_d = jax.device_put(clear_mask, rep_sharding)
                self.corpus_cursor, self.corpus_valid = _tpu_suffix_clear_groups(
                    self.corpus_cursor, self.corpus_valid, clear_mask_d)

            sibling_slots = np.zeros((num_slots, s_sib), dtype=np.int32)
            sibling_mask = np.zeros((num_slots, s_sib), dtype=np.bool_)
            if self.enable_group_share:
                for slots in group_to_active_slots.values():
                    if len(slots) <= 1:
                        continue
                    for sl in slots:
                        k_s = 0
                        for other in slots:
                            if other == sl:
                                continue
                            sibling_slots[sl, k_s] = other
                            sibling_mask[sl, k_s] = True
                            k_s += 1
                            if k_s >= s_sib:
                                break

            if any_new:
                seed_buf = np.full((num_slots, w_req),
                                   SENTINEL_TOKEN_ID,
                                   dtype=np.int32)
                seed_len = np.zeros((num_slots, ), dtype=np.int32)
                seed_tail = np.zeros((num_slots, max_m), dtype=np.int32)
                for dp_slot, req_idx, p_len in new_entries:
                    take = min(p_len, w_req)
                    if take > 0:
                        slice_toks = np.asarray(
                            token_ids_cpu[req_idx, p_len - take:p_len],
                            dtype=np.int32,
                        )
                        seed_buf[dp_slot, :take] = slice_toks
                        seed_len[dp_slot] = take
                        t_take = min(take, max_m)
                        seed_tail[dp_slot,
                                  max_m - t_take:] = slice_toks[take - t_take:]
                slot_map_d, is_new_d, seed_buf_d, seed_len_d, seed_tail_d = (
                    jax.device_put(
                        (slot_map, is_new, seed_buf, seed_len, seed_tail),
                        rep_sharding,
                    ))
                (
                    self.req_buf,
                    self.req_cursor,
                    self.req_valid,
                    self.req_gen_len,
                    self.query_tail,
                ) = _tpu_suffix_seed_slots(
                    self.req_buf,
                    self.req_cursor,
                    self.req_valid,
                    self.req_gen_len,
                    self.query_tail,
                    slot_map_d,
                    is_new_d,
                    seed_buf_d,
                    seed_len_d,
                    seed_tail_d,
                )
                decode_slot_map_d = self._identity_slot_map_d
            else:
                if np.array_equal(slot_map, np.arange(num_slots,
                                                      dtype=np.int32)):
                    decode_slot_map_d = self._identity_slot_map_d
                else:
                    decode_slot_map_d = jax.device_put(slot_map, rep_sharding)

            active_mask_d = jax.device_put(active_mask, rep_sharding)
            req_group_id_d = jax.device_put(req_group_id, d1_sharding)
            sibling_slots_d, sibling_mask_d = jax.device_put(
                (sibling_slots, sibling_mask), d2_sharding)

            self._cached_layout_key = layout_key
            self._cached_active_mask_d = active_mask_d
            self._cached_req_group_id_d = req_group_id_d
            self._cached_sibling_slots_d = sibling_slots_d
            self._cached_sibling_mask_d = sibling_mask_d

        (
            draft_tokens,
            best_len,
            self.req_buf,
            self.req_cursor,
            self.req_valid,
            self.req_gen_len,
            self.query_tail,
        ) = _tpu_suffix_fused_step(
            self.req_buf,
            self.req_cursor,
            self.req_valid,
            self.req_gen_len,
            self.query_tail,
            self.corpus_buf,
            self.corpus_cursor,
            self.corpus_valid,
            decode_slot_map_d,
            active_mask_d,
            req_group_id_d,
            sibling_slots_d,
            sibling_mask_d,
            spec_decode_metadata.draft_lengths,
            sampled_output,
            num_spec=self.num_spec,
            vocab_size=self.vocab_size,
            max_num_reqs=num_slots,
            max_num_reqs_per_dp_rank=per_rank,
            max_match=max_m,
            min_match=self.min_match,
            enable_group_share=self.enable_group_share,
            max_siblings=s_sib,
            mesh=mesh,
        )
        return draft_tokens, best_len
