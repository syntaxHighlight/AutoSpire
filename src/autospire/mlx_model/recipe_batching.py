"""Packed recipe training shapes and empirical MLX memory estimates."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice

from autospire.training.batch_planning import BatchCandidate

_SCENE_COST_SCALE = 8192
_SCENE_DISPATCH_COST = 2048
_ACTOR_DISPATCH_COST = 32768
_CRITIC_DISPATCH_COST = 65536


def scene_capacity(rows: int) -> int:
    q_mask = (1 << (bl - 4)) - 1 if (bl := rows.bit_length()) > 9 else 31
    return (rows + q_mask) & ~q_mask


def _cuda_attention_workspace(rows: int, pairs: int, width: int, heads: int, *, backward: bool) -> int:
    row_bytes = (32 if backward else 16) * width
    score_bytes = (16 if backward else 4) * heads
    return 2 * rows * row_bytes + 4 * pairs * score_bytes


@dataclass(frozen=True, slots=True)
class RecipeDecisionWork:
    history_rows: int
    history_pool_rows: int
    scene_rows: int
    scene_pairs: int
    scene_auxiliary_rows: int
    critic_tokens: int = 0
    successor_rows: int = 0
    successor_pairs: int = 0
    public_rows: int = 0
    successor_readout_rows: int = 0
    teacher_rows: int = 0
    teacher_auxiliary_rows: int = 0
    root_score_bytes: int = 0
    critic_pool_records: int = 0
    history_recipe_terms: int = 0
    scene_recipe_terms: int = 0
    teacher_recipe_terms: int = 0
    public_recipe_terms: int = 0


@dataclass(frozen=True, slots=True)
class RecipeTrainingMemory:
    active_bytes: int
    gradient_bytes: int
    width: int
    heads: int
    scene_layers: int
    scene_hidden: int
    scene_compute_bytes: int
    history_slots: int
    history_layers: int
    history_pool_pads_keys: bool
    successor_layers: int = 0
    critic_width: int = 0
    critic_heads: int = 0
    critic_layers: int = 0
    critic_feed_forward: int = 0
    critic_readout: int = 0
    history_width: int | None = None
    history_heads: int | None = None
    embedding_width: int | None = None
    cuda_attention: bool = False
    cuda_recipe_embedding: bool = False

    def _recipe_workspace_coeff(self, *, backward: bool) -> int:
        if not self.cuda_recipe_embedding:
            return 0
        width = max(self.width, self.embedding_width or self.width)
        return (32 if backward else 16) * width + 16

    def _recipe_workspace(self, terms: int, *, backward: bool) -> int:
        return terms * self._recipe_workspace_coeff(backward=backward)

    def history_resident_bytes(self, episodes: int, longest: int) -> int:
        return 8 * episodes * (longest + 1) * self.history_slots * self.width

    def history_peak(
        self, episodes: int, longest: int, rows: int, steps: int, pool_length: int, *,
        pool_rows: int, recipe_terms: int = 0,
    ) -> tuple[int, int]:
        scan_batches = episodes * self.history_slots if longest else 0
        scan_cells = scan_batches * longest
        resident = self.history_resident_bytes(episodes, longest)
        padded_pool = pool_length * steps if self.history_pool_pads_keys else 0
        pool_queries = steps * self.history_slots
        history_width = self.history_width or self.width
        history_heads = self.history_heads or self.heads
        embedding_width = max(self.width, self.embedding_width or self.width)
        scratch = (48 * embedding_width * rows
                   + pool_rows * (16 * self.width + 16 * history_width + 4)
                   + padded_pool * (16 * history_width + 16 * history_heads * self.history_slots + 5)
                   + pool_queries * (32 * history_width + 4 * history_heads))
        scratch += self._recipe_workspace(recipe_terms, backward=True)
        scratch += self.history_layers * (scan_cells * (64 * history_width + 4)
                                          + scan_batches * 8 * history_width)
        scratch += 8 * scan_cells * history_width
        scratch += 8 * (steps + episodes) * self.history_slots * self.width
        # Always budget the RMSNorm + Linear readout projection from history width to scene width.
        scratch += 8 * steps * self.history_slots * (history_width + self.width)
        peak = self.active_bytes + 4 * self.gradient_bytes + resident + scratch
        attention_keys = padded_pool if self.history_pool_pads_keys else pool_rows
        work = 2 * self.history_layers * scan_cells + attention_keys * self.history_slots // 32
        return peak, work

    def scene(
        self, stop: int, rows: int, pairs: int, auxiliary_rows: int, resident_bytes: int, *,
        critic_count: int = 0, critic_tokens: int = 0, successor_rows: int = 0, successor_pairs: int = 0,
        successor_readout: tuple[int, int, int] = (0, 0, 0), dispatch_cost: int = _SCENE_DISPATCH_COST,
        teacher_rows: int = 0, teacher_auxiliary: int = 0, root_score_bytes: int = 0, critic_pool_records: int = 0,
        recipe_terms: int = 0, teacher_recipe_terms: int = 0,
    ) -> BatchCandidate:
        capacity = scene_capacity(rows)
        successor_capacity = scene_capacity(successor_rows)
        row_bytes = 44 * self.width + self.scene_compute_bytes * (14 * self.width + 10 * self.scene_hidden)
        workspace = (capacity * self.scene_layers + successor_capacity * self.successor_layers) * row_bytes
        workspace += (pairs + successor_pairs) * 8 * self.heads + auxiliary_rows * 32 * self.width
        if self.cuda_attention:
            workspace += self.scene_layers * _cuda_attention_workspace(
                rows, pairs, self.width, self.heads, backward=True,
            )
            workspace += max(0, self.successor_layers - 1) * _cuda_attention_workspace(
                successor_rows, successor_pairs, self.width, self.heads, backward=True,
            )
        workspace += root_score_bytes
        scenes, max_keys, max_queries = successor_readout
        workspace += scenes * (32 * self.width * (max_keys + max_queries)
                               + 16 * self.heads * max_keys * max_queries)
        if scenes > 1:
            workspace += scenes * max_queries * (16 * self.width + 4)
        workspace += (4 - self.scene_compute_bytes) * (
            14 * self.width * successor_capacity + 10 * self.scene_hidden * scenes * max_queries
        )
        excess_embedding = max(0, (self.embedding_width or self.width) - self.width)
        workspace += 16 * (rows + auxiliary_rows) * excess_embedding
        workspace += (teacher_rows * (16 * self.width + 4 * excess_embedding)
                      + teacher_auxiliary * 24 * self.width)
        workspace += self._recipe_workspace(recipe_terms, backward=True)
        workspace += self._recipe_workspace(teacher_recipe_terms, backward=False)
        if critic_count:
            workspace += self._critic_workspace(critic_count, critic_tokens, critic_pool_records)
        cost = (_SCENE_COST_SCALE * (dispatch_cost + capacity + successor_capacity)
                + rows * rows + successor_rows * successor_rows + (pairs + successor_pairs) * 8
                + _SCENE_COST_SCALE * (teacher_rows + critic_pool_records))
        return BatchCandidate(stop, self._device_peak(workspace, resident_bytes), cost)

    def _device_peak(self, workspace: int, resident_bytes: int) -> int:
        return self.active_bytes + 6 * self.gradient_bytes + (64 << 20) + workspace + resident_bytes

    def _critic_coefficients(self) -> tuple[int, int, int, int]:
        excess_embedding = max(0, (self.embedding_width or self.width) - self.width)
        per_token = (32 * self.width + 64 * self.critic_width + 4 * excess_embedding
                     + self.critic_layers * (96 * self.critic_width + 40 * self.critic_feed_forward) + 16)
        per_token_sq = self.critic_layers * 16 * self.critic_heads
        per_item = 32 * self.critic_readout
        per_record = 16 * (self.width + excess_embedding) + 48 * self.critic_width + 24
        return per_token, per_token_sq, per_item, per_record

    def _critic_workspace(self, count: int, longest: int, pool_records: int) -> int:
        per_token, per_token_sq, per_item, per_record = self._critic_coefficients()
        return count * (longest * per_token + per_token_sq * longest * longest + per_item) + pool_records * per_record

    def critic(
        self, stop: int, count: int, longest: int, rows: int, resident_bytes: int, *,
        pool_records: int = 0, recipe_terms: int = 0,
    ) -> BatchCandidate:
        cost = _SCENE_COST_SCALE * (_CRITIC_DISPATCH_COST + rows + pool_records) + rows * rows
        workspace = self._critic_workspace(count, longest, pool_records)
        workspace += self._recipe_workspace(recipe_terms, backward=True)
        return BatchCandidate(stop, self._device_peak(workspace, resident_bytes), cost)

    def plan_scenes(
        self, shapes: Sequence[RecipeDecisionWork], *, resident_bytes: int, budget_bytes: int,
        separate_critic: bool = False,
    ) -> tuple[BatchCandidate, ...] | None:
        size = len(shapes)
        if not size:
            return ()

        dispatch = _ACTOR_DISPATCH_COST if separate_critic else _SCENE_DISPATCH_COST
        dispatch_cost = _SCENE_COST_SCALE * dispatch
        two_dispatch_cost = 2 * dispatch_cost
        base_peak = self._device_peak(0, resident_bytes)
        budget_workspace = budget_bytes - base_peak

        width = self.width
        heads = self.heads
        row_bytes = 44 * width + self.scene_compute_bytes * (14 * width + 10 * self.scene_hidden)
        scene_cap_bytes = self.scene_layers * row_bytes
        fp32_delta = 4 - self.scene_compute_bytes
        succ_cap_bytes = self.successor_layers * row_bytes + fp32_delta * 14 * width
        pair_ws_coeff = 8 * heads
        excess_embedding = max(0, (self.embedding_width or width) - width)
        row_extra_ws_coeff = 16 * excess_embedding
        aux_extra_ws_coeff = 32 * width + row_extra_ws_coeff
        teacher_row_ws_coeff = 16 * width + 4 * excess_embedding
        teacher_aux_ws_coeff = 24 * width
        cuda_attention = self.cuda_attention
        if cuda_attention:
            cuda_scene_row_ws = self.scene_layers * 64 * width
            cuda_scene_pair_ws = self.scene_layers * 64 * heads
            cuda_succ_layers = max(0, self.successor_layers - 1)
            cuda_succ_row_ws = cuda_succ_layers * 64 * width
            cuda_succ_pair_ws = cuda_succ_layers * 64 * heads
        else:
            cuda_scene_row_ws = cuda_scene_pair_ws = cuda_succ_row_ws = cuda_succ_pair_ws = 0
        recipe_bw_coeff = self._recipe_workspace_coeff(backward=True)
        recipe_fw_coeff = self._recipe_workspace_coeff(backward=False)

        succ_key_ws = 32 * width
        succ_query_ws = 32 * width + fp32_delta * 10 * self.scene_hidden
        succ_multi_query_ws = 16 * width + 4
        succ_pair_ws = 16 * heads

        if not separate_critic:
            critic_per_token, critic_per_token_sq, critic_per_item, critic_per_record = self._critic_coefficients()
        else:
            critic_per_token = critic_per_token_sq = critic_per_item = critic_per_record = 0

        rows_list = [0] * size
        succ_rows_list = [0] * size
        succ_readout_list = [0] * size
        base_ws_list = [0] * size
        prefix_base_cost = [0] * (size + 1)
        critic_tokens_list = [0] * size if not separate_critic else None

        total_rows = total_rows_sq = 0
        total_succ_rows = total_succ_rows_sq = 0
        total_base_ws = total_base_cost = 0
        total_succ_count = max_succ_keys = max_succ_queries = 0
        total_critic_count = max_critic_tokens = 0

        for idx, shape in enumerate(shapes):
            r = shape.scene_rows
            p = shape.scene_pairs
            aux = shape.scene_auxiliary_rows
            sr = shape.successor_rows
            sp = shape.successor_pairs
            tr = shape.teacher_rows
            taux = shape.teacher_auxiliary_rows

            item_ws = (
                (p + sp) * pair_ws_coeff
                + aux * aux_extra_ws_coeff
                + r * row_extra_ws_coeff
                + shape.root_score_bytes
                + tr * teacher_row_ws_coeff
                + taux * teacher_aux_ws_coeff
            )
            if cuda_attention:
                item_ws += (r * cuda_scene_row_ws + p * cuda_scene_pair_ws
                            + sr * cuda_succ_row_ws + sp * cuda_succ_pair_ws)
            if recipe_bw_coeff:
                item_ws += shape.scene_recipe_terms * recipe_bw_coeff + shape.teacher_recipe_terms * recipe_fw_coeff
            item_cost = (p + sp) * 8 + _SCENE_COST_SCALE * tr

            if not separate_critic and shape.critic_tokens:
                ct = shape.critic_tokens
                cpr = shape.critic_pool_records
                assert critic_tokens_list is not None
                critic_tokens_list[idx] = ct
                total_critic_count += 1
                if ct > max_critic_tokens:
                    max_critic_tokens = ct
                item_ws += cpr * critic_per_record
                item_cost += _SCENE_COST_SCALE * cpr

            s_ro = shape.successor_readout_rows
            if s_ro:
                succ_readout_list[idx] = s_ro
                total_succ_count += 1
                if sr > max_succ_keys:
                    max_succ_keys = sr
                if s_ro > max_succ_queries:
                    max_succ_queries = s_ro

            rows_list[idx] = r
            succ_rows_list[idx] = sr
            base_ws_list[idx] = item_ws
            total_rows += r
            total_rows_sq += r * r
            total_succ_rows += sr
            total_succ_rows_sq += sr * sr
            total_base_ws += item_ws
            total_base_cost += item_cost
            prefix_base_cost[idx + 1] = total_base_cost

        total_cap = scene_capacity(total_rows)
        total_succ_cap = scene_capacity(total_succ_rows)
        total_ws = total_base_ws + total_cap * scene_cap_bytes + total_succ_cap * succ_cap_bytes
        if total_succ_count:
            total_ws += total_succ_count * (
                succ_key_ws * max_succ_keys
                + max_succ_queries * (
                    succ_query_ws
                    + (succ_multi_query_ws if total_succ_count > 1 else 0)
                    + succ_pair_ws * max_succ_keys
                )
            )
        if total_critic_count:
            total_ws += total_critic_count * (
                max_critic_tokens * (critic_per_token + critic_per_token_sq * max_critic_tokens) + critic_per_item
            )

        total_quad = total_rows * total_rows + total_succ_rows * total_succ_rows
        total_cost = (
            dispatch_cost
            + _SCENE_COST_SCALE * (total_cap + total_succ_cap)
            + total_quad
            + total_base_cost
        )

        if size == 1:
            return (BatchCandidate(1, base_peak + total_ws, total_cost),) if total_ws <= budget_workspace else None

        if total_ws <= budget_workspace:
            delta = _SCENE_COST_SCALE * ((total_cap - total_rows) + (total_succ_cap - total_succ_rows))
            if (2 * delta + total_quad <= two_dispatch_cost
                    or delta + total_quad - total_rows_sq - total_succ_rows_sq <= dispatch_cost):
                return (BatchCandidate(size, base_peak + total_ws, total_cost),)

        has_succ = total_succ_rows > 0 or total_succ_count > 0
        has_critic = total_critic_count > 0
        half_dispatch_cost = dispatch_cost // 2
        split_base_no_succ = (dispatch + 62) * _SCENE_COST_SCALE
        split_base_succ = (dispatch + 124) * _SCENE_COST_SCALE
        split_row_scale = _SCENE_COST_SCALE // 8

        best_cost = [-1] * size + [0]
        best_dispatches = [0] * (size + 1)
        best_stop = [-1] * size
        best_peak = [0] * size
        best_batch_cost = [0] * size

        tail_active = True
        t_rows = t_rows_sq = t_succ_rows = t_succ_sq = t_base_ws = 0
        t_r_lim = t_s_lim = 512
        t_r_mask = t_s_mask = 31
        t_succ_count = t_max_succ_k = t_max_succ_q = t_succ_single_ws = t_succ_multi_ws = 0
        t_critic_count = t_max_critic_t = t_critic_entry = 0

        compact = not has_critic
        compact_succ_items = (
            list(zip(rows_list, base_ws_list, succ_rows_list, succ_readout_list, strict=True))
            if compact and has_succ
            else None
        )
        compact_plain_items = (
            list(zip(rows_list, base_ws_list, strict=True))
            if compact and not has_succ
            else None
        )

        for start in range(size - 1, -1, -1):
            if tail_active:
                r = rows_list[start]
                t_rows += r
                t_rows_sq += r * r
                t_base_ws += base_ws_list[start]
                while t_rows >= t_r_lim:
                    t_r_lim <<= 1
                    t_r_mask = (t_r_mask << 1) | 1
                t_cap = (t_rows + t_r_mask) & ~t_r_mask
                t_ws = t_base_ws + t_cap * scene_cap_bytes
                if has_succ:
                    sr = succ_rows_list[start]
                    t_succ_rows += sr
                    t_succ_sq += sr * sr
                    while t_succ_rows >= t_s_lim:
                        t_s_lim <<= 1
                        t_s_mask = (t_s_mask << 1) | 1
                    t_succ_cap = (t_succ_rows + t_s_mask) & ~t_s_mask
                    t_ws += t_succ_cap * succ_cap_bytes
                    s_ro = succ_readout_list[start]
                    if s_ro:
                        t_succ_count += 1
                        if sr > t_max_succ_k or s_ro > t_max_succ_q:
                            if sr > t_max_succ_k:
                                t_max_succ_k = sr
                            if s_ro > t_max_succ_q:
                                t_max_succ_q = s_ro
                            t_succ_single_ws = (
                                succ_key_ws * t_max_succ_k
                                + t_max_succ_q * (succ_query_ws + succ_pair_ws * t_max_succ_k)
                            )
                            t_succ_multi_ws = t_succ_single_ws + t_max_succ_q * succ_multi_query_ws
                    if t_succ_count:
                        t_ws += t_succ_single_ws if t_succ_count == 1 else t_succ_count * t_succ_multi_ws
                else:
                    t_succ_cap = 0
                if has_critic:
                    assert critic_tokens_list is not None
                    ct = critic_tokens_list[start]
                    if ct:
                        t_critic_count += 1
                        if ct > t_max_critic_t:
                            t_max_critic_t = ct
                            t_critic_entry = ct * (critic_per_token + critic_per_token_sq * ct) + critic_per_item
                    if t_critic_count:
                        t_ws += t_critic_count * t_critic_entry

                if t_ws > budget_workspace:
                    tail_active = False
                else:
                    t_quad = t_rows * t_rows + t_succ_rows * t_succ_rows
                    t_delta = _SCENE_COST_SCALE * ((t_cap - t_rows) + (t_succ_cap - t_succ_rows))
                    if (start == size - 1
                            or 2 * t_delta + t_quad <= two_dispatch_cost
                            or t_delta + t_quad - t_rows_sq - t_succ_sq <= dispatch_cost):
                        t_nonadd = dispatch_cost + _SCENE_COST_SCALE * (t_cap + t_succ_cap) + t_quad
                        best_cost[start] = t_nonadd
                        best_dispatches[start] = 1
                        best_stop[start] = size
                        best_peak[start] = base_peak + t_ws
                        best_batch_cost[start] = t_nonadd
                        continue

            rows = split_rows = succ_rows = split_succ = base_ws = 0
            r_lim = s_lim = 512
            r_mask = s_mask = 31
            cur_cost = cur_dispatches = cur_peak = cur_batch_cost = 0
            cur_stop = -1

            if compact_succ_items is not None:
                succ_count = max_succ_k = max_succ_q = succ_single_ws = succ_multi_ws = 0
                stop = start
                for r, iws, sr, s_ro in islice(compact_succ_items, start, None):
                    stop += 1
                    rows += r
                    succ_rows += sr
                    base_ws += iws
                    if s_ro:
                        succ_count += 1
                        if sr > max_succ_k or s_ro > max_succ_q:
                            if sr > max_succ_k:
                                max_succ_k = sr
                            if s_ro > max_succ_q:
                                max_succ_q = s_ro
                            succ_single_ws = (
                                succ_key_ws * max_succ_k
                                + max_succ_q * (succ_query_ws + succ_pair_ws * max_succ_k)
                            )
                            succ_multi_ws = succ_single_ws + max_succ_q * succ_multi_query_ws
                    if (split_rows or split_succ) and 2 * (
                        split_rows * (rows - split_rows) + split_succ * (succ_rows - split_succ)
                    ) > (
                        (split_base_succ if succ_rows else split_base_no_succ)
                        + (rows + succ_rows) * split_row_scale
                    ):
                        break
                    while rows >= r_lim:
                        r_lim <<= 1
                        r_mask = (r_mask << 1) | 1
                    while succ_rows >= s_lim:
                        s_lim <<= 1
                        s_mask = (s_mask << 1) | 1
                    capacity = (rows + r_mask) & ~r_mask
                    succ_capacity = (succ_rows + s_mask) & ~s_mask
                    workspace = base_ws + capacity * scene_cap_bytes + succ_capacity * succ_cap_bytes
                    if succ_count:
                        workspace += succ_single_ws if succ_count == 1 else succ_count * succ_multi_ws
                    if workspace > budget_workspace:
                        break
                    suffix_cost = best_cost[stop]
                    if suffix_cost >= 0:
                        cost = (
                            dispatch_cost
                            + _SCENE_COST_SCALE * (capacity + succ_capacity)
                            + rows * rows
                            + succ_rows * succ_rows
                        )
                        cand_cost = cost + suffix_cost
                        cand_dispatches = 1 + best_dispatches[stop]
                        if (cur_stop < 0
                                or cand_cost < cur_cost
                                or (cand_cost == cur_cost and cand_dispatches <= cur_dispatches)):
                            cur_cost = cand_cost
                            cur_dispatches = cand_dispatches
                            cur_stop = stop
                            cur_peak = base_peak + workspace
                            cur_batch_cost = cost
                    if not (split_rows or split_succ) and rows * rows + succ_rows * succ_rows >= half_dispatch_cost:
                        split_rows = rows
                        split_succ = succ_rows
            elif compact_plain_items is not None:
                stop = start
                for r, iws in islice(compact_plain_items, start, None):
                    stop += 1
                    rows += r
                    base_ws += iws
                    if split_rows and 2 * split_rows * (rows - split_rows) > (
                        split_base_no_succ + rows * split_row_scale
                    ):
                        break
                    while rows >= r_lim:
                        r_lim <<= 1
                        r_mask = (r_mask << 1) | 1
                    capacity = (rows + r_mask) & ~r_mask
                    workspace = base_ws + capacity * scene_cap_bytes
                    if workspace > budget_workspace:
                        break
                    suffix_cost = best_cost[stop]
                    if suffix_cost >= 0:
                        cost = dispatch_cost + _SCENE_COST_SCALE * capacity + rows * rows
                        cand_cost = cost + suffix_cost
                        cand_dispatches = 1 + best_dispatches[stop]
                        if (cur_stop < 0
                                or cand_cost < cur_cost
                                or (cand_cost == cur_cost and cand_dispatches <= cur_dispatches)):
                            cur_cost = cand_cost
                            cur_dispatches = cand_dispatches
                            cur_stop = stop
                            cur_peak = base_peak + workspace
                            cur_batch_cost = cost
                    if not split_rows and rows * rows >= half_dispatch_cost:
                        split_rows = rows
            else:
                succ_count = max_succ_k = max_succ_q = succ_single_ws = succ_multi_ws = 0
                critic_count = max_critic_t = critic_entry = 0

                for index in range(start, size):
                    rows += rows_list[index]
                    base_ws += base_ws_list[index]
                    if has_succ:
                        sr = succ_rows_list[index]
                        succ_rows += sr
                        s_ro = succ_readout_list[index]
                        if s_ro:
                            succ_count += 1
                            if sr > max_succ_k or s_ro > max_succ_q:
                                if sr > max_succ_k:
                                    max_succ_k = sr
                                if s_ro > max_succ_q:
                                    max_succ_q = s_ro
                                succ_single_ws = (
                                    succ_key_ws * max_succ_k
                                    + max_succ_q * (succ_query_ws + succ_pair_ws * max_succ_k)
                                )
                                succ_multi_ws = succ_single_ws + max_succ_q * succ_multi_query_ws
                    if has_critic:
                        assert critic_tokens_list is not None
                        ct = critic_tokens_list[index]
                        if ct:
                            critic_count += 1
                            if ct > max_critic_t:
                                max_critic_t = ct
                                critic_entry = ct * (critic_per_token + critic_per_token_sq * ct) + critic_per_item

                    if split_rows or split_succ:
                        split_overhead = (
                            (split_base_succ if succ_rows else split_base_no_succ)
                            + (rows + succ_rows) * split_row_scale
                        )
                        if 2 * (split_rows * (rows - split_rows) + split_succ * (succ_rows - split_succ)) > split_overhead:
                            break

                    while rows >= r_lim:
                        r_lim <<= 1
                        r_mask = (r_mask << 1) | 1
                    capacity = (rows + r_mask) & ~r_mask
                    workspace = base_ws + capacity * scene_cap_bytes
                    if has_succ:
                        while succ_rows >= s_lim:
                            s_lim <<= 1
                            s_mask = (s_mask << 1) | 1
                        succ_capacity = (succ_rows + s_mask) & ~s_mask
                        workspace += succ_capacity * succ_cap_bytes
                        if succ_count:
                            workspace += succ_single_ws if succ_count == 1 else succ_count * succ_multi_ws
                    else:
                        succ_capacity = 0
                    if has_critic and critic_count:
                        workspace += critic_count * critic_entry
                    if workspace > budget_workspace:
                        break

                    stop = index + 1
                    suffix_cost = best_cost[stop]
                    if suffix_cost >= 0:
                        cost = (
                            dispatch_cost
                            + _SCENE_COST_SCALE * (capacity + succ_capacity)
                            + rows * rows
                            + succ_rows * succ_rows
                        )
                        cand_cost = cost + suffix_cost
                        cand_dispatches = 1 + best_dispatches[stop]
                        if (cur_stop < 0
                                or cand_cost < cur_cost
                                or (cand_cost == cur_cost and cand_dispatches <= cur_dispatches)):
                            cur_cost = cand_cost
                            cur_dispatches = cand_dispatches
                            cur_stop = stop
                            cur_peak = base_peak + workspace
                            cur_batch_cost = cost

                    if not (split_rows or split_succ) and rows * rows + succ_rows * succ_rows >= half_dispatch_cost:
                        split_rows = rows
                        split_succ = succ_rows

            if cur_stop >= 0:
                best_cost[start] = cur_cost
                best_dispatches[start] = cur_dispatches
                best_stop[start] = cur_stop
                best_peak[start] = cur_peak
                best_batch_cost[start] = cur_batch_cost

        if best_stop[0] < 0:
            return None
        result: list[BatchCandidate] = []
        pos = 0
        while pos < size:
            stop = best_stop[pos]
            result.append(BatchCandidate(
                stop, best_peak[pos], best_batch_cost[pos] + prefix_base_cost[stop] - prefix_base_cost[pos],
            ))
            pos = stop
        return tuple(result)

    def plan_critic(
        self, shapes: Sequence[RecipeDecisionWork], *, resident_bytes: int, budget_bytes: int,
    ) -> tuple[BatchCandidate, ...] | None:
        size = len(shapes)
        if not size:
            return ()

        dispatch_cost = _CRITIC_DISPATCH_COST * _SCENE_COST_SCALE
        half_dispatch_cost = dispatch_cost // 2
        two_dispatch_cost = 2 * dispatch_cost
        base_peak = self._device_peak(0, resident_bytes)
        budget_workspace = budget_bytes - base_peak
        per_token, per_token_sq, per_item, per_record = self._critic_coefficients()
        recipe_bw_coeff = self._recipe_workspace_coeff(backward=True)

        tokens_list = [0] * size
        base_ws_list = [0] * size
        prefix_base_cost = [0] * (size + 1)
        total_rows = total_rows_sq = total_longest = total_base_ws = total_base_cost = 0
        for idx, shape in enumerate(shapes):
            tok = shape.critic_tokens
            pool = shape.critic_pool_records
            item_ws = pool * per_record + shape.public_recipe_terms * recipe_bw_coeff
            tokens_list[idx] = tok
            base_ws_list[idx] = item_ws
            total_rows += tok
            total_rows_sq += tok * tok
            if tok > total_longest:
                total_longest = tok
            total_base_ws += item_ws
            total_base_cost += _SCENE_COST_SCALE * (tok + pool)
            prefix_base_cost[idx + 1] = total_base_cost

        total_ws = size * (total_longest * (per_token + per_token_sq * total_longest) + per_item) + total_base_ws
        total_quad = total_rows * total_rows
        total_cost = dispatch_cost + total_base_cost + total_quad
        if size == 1:
            return (BatchCandidate(1, base_peak + total_ws, total_cost),) if total_ws <= budget_workspace else None
        if total_ws <= budget_workspace and (
            total_quad <= two_dispatch_cost or total_quad - total_rows_sq <= dispatch_cost
        ):
            return (BatchCandidate(size, base_peak + total_ws, total_cost),)

        best_cost = [-1] * size + [0]
        best_dispatches = [0] * (size + 1)
        best_stop = [-1] * size
        best_peak = [0] * size
        best_batch_cost = [0] * size

        tail_active = True
        t_rows = t_rows_sq = t_longest = t_base_ws = 0
        t_longest_bytes = per_item
        critic_items = list(zip(tokens_list, base_ws_list, strict=True))

        for start in range(size - 1, -1, -1):
            if tail_active:
                tok = tokens_list[start]
                t_rows += tok
                t_rows_sq += tok * tok
                if tok > t_longest:
                    t_longest = tok
                    t_longest_bytes = tok * (per_token + per_token_sq * tok) + per_item
                t_base_ws += base_ws_list[start]
                t_ws = (size - start) * t_longest_bytes + t_base_ws
                if t_ws > budget_workspace:
                    tail_active = False
                else:
                    t_quad = t_rows * t_rows
                    if (start == size - 1
                            or t_quad <= two_dispatch_cost
                            or t_quad - t_rows_sq <= dispatch_cost):
                        t_nonadd = dispatch_cost + t_quad
                        best_cost[start] = t_nonadd
                        best_dispatches[start] = 1
                        best_stop[start] = size
                        best_peak[start] = base_peak + t_ws
                        best_batch_cost[start] = t_nonadd
                        continue

            rows = longest = split_rows = base_ws = 0
            longest_bytes = per_item
            cur_cost = cur_dispatches = cur_peak = cur_batch_cost = 0
            cur_stop = -1
            count = 0
            stop = start

            for tok, iws in islice(critic_items, start, None):
                count += 1
                stop += 1
                rows += tok
                if tok > longest:
                    longest = tok
                    longest_bytes = tok * (per_token + per_token_sq * tok) + per_item
                base_ws += iws
                if split_rows and 2 * split_rows * (rows - split_rows) > dispatch_cost:
                    break
                workspace = count * longest_bytes + base_ws
                if workspace > budget_workspace:
                    break
                suffix_cost = best_cost[stop]
                if suffix_cost >= 0:
                    cost = dispatch_cost + rows * rows
                    cand_cost = cost + suffix_cost
                    cand_dispatches = 1 + best_dispatches[stop]
                    if (cur_stop < 0
                            or cand_cost < cur_cost
                            or (cand_cost == cur_cost and cand_dispatches <= cur_dispatches)):
                        cur_cost = cand_cost
                        cur_dispatches = cand_dispatches
                        cur_stop = stop
                        cur_peak = base_peak + workspace
                        cur_batch_cost = cost
                if not split_rows and rows * rows >= half_dispatch_cost:
                    split_rows = rows

            if cur_stop >= 0:
                best_cost[start] = cur_cost
                best_dispatches[start] = cur_dispatches
                best_stop[start] = cur_stop
                best_peak[start] = cur_peak
                best_batch_cost[start] = cur_batch_cost

        if best_stop[0] < 0:
            return None
        result: list[BatchCandidate] = []
        pos = 0
        while pos < size:
            stop = best_stop[pos]
            result.append(BatchCandidate(
                stop, best_peak[pos], best_batch_cost[pos] + prefix_base_cost[stop] - prefix_base_cost[pos],
            ))
            pos = stop
        return tuple(result)

    def optimizer_peak(self, *, muon: bool) -> int:
        return self.active_bytes + (16 if muon else 9) * self.gradient_bytes
