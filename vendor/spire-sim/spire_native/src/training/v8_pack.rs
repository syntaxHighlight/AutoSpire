#![cfg_attr(not(feature = "python"), allow(dead_code))]
//! V8 fixed-width rectangular Token & Action compiler and single-pass host packer.
//!
//! Eliminates ragged CSR `DualEmbeddingBag`, `SceneEncoder` GNN scatter-add folds/owner edges,
//! `scene_experts` routing, and 1D ragged `ActionRoutes` SoA. Every surviving backbone token is
//! packed directly into warp-aligned `[32]` discrete/numeric slots + `[4]` owner-binding slots,
//! and every decision's legal actions are packed directly into dense `[K_max]` rectangular tensors
//! with `[3]` fixed backbone entity pointers (`source`, `target`, `map_node`) and `[15]` dense
//! `signed_log1p`-transformed consequence/coordinate scalars.

use super::{
    frame::Frame,
    routes::ActionRoutesData,
    scene::{Layout, ScenePolicy},
};
use std::collections::HashMap;

pub(crate) const V8_CAT_SLOTS: usize = 32;
pub(crate) const V8_NUM_SLOTS: usize = 32;
pub(crate) const V8_TAG_SLOTS: usize = 4;
pub(crate) const V8_ACTION_REF_SLOTS: usize = 3;
pub(crate) const V8_ACTION_SCALAR_DIM: usize = 15;
pub(crate) const V8_ACTION_MAX_GROUPS: usize = 12;

/// Maps Role IDs (from Vocabulary) to fixed V8 ActionHead slots.
#[derive(Clone, Debug, Default)]
pub(crate) struct V8RoleMap {
    /// Indexed by `role_id as usize`:
    /// - `0..3`: entity reference slot (`0=source, 1=target, 2=map_node`)
    /// - `3..18`: scalar slot `val - 3` (`0..15`)
    /// - `-1`: ignored (`target_preview`, etc.)
    pub(crate) by_role: Vec<i8>,
    pub(crate) target_damage_rel: i32,
}

impl V8RoleMap {
    pub(crate) fn from_maps<S1: std::hash::BuildHasher, S2: std::hash::BuildHasher>(
        roles: &HashMap<String, u32, S1>,
        relations: &HashMap<String, u32, S2>,
    ) -> Self {
        let max_id = roles.values().copied().max().unwrap_or(0) as usize;
        let mut by_role = vec![-1i8; max_id + 1];
        for &role in super::schema::Role::ALL {
            let slot = role.v8_slot();
            if slot >= 0 {
                if let Some(&rid) = roles.get(role.as_str()) {
                    let idx = rid as usize;
                    if idx < by_role.len() {
                        by_role[idx] = slot;
                    }
                }
            }
        }
        let target_damage_rel = relations
            .get(super::schema::Relation::TargetDamage.as_str())
            .map_or(-1i32, |&id| id as i32);
        Self {
            by_role,
            target_damage_rel,
        }
    }

    #[inline]
    pub(crate) fn slot(&self, role_id: i32) -> i8 {
        if role_id < 0 {
            return -1;
        }
        self.by_role.get(role_id as usize).copied().unwrap_or(-1)
    }
}

/// Count distinct contiguous runs of `expert_ids[orig_idx]` when iterating `order`.
pub(crate) fn count_rle_groups(order: &[usize], expert_ids: &[i32]) -> usize {
    let mut runs = 0usize;
    let mut prev: Option<i32> = None;
    for &orig_idx in order {
        let eid = expert_ids[orig_idx];
        if prev != Some(eid) {
            runs += 1;
            prev = Some(eid);
        }
    }
    runs
}

/// Write dense static expert routing (`group_ids[backbone_cap]`, `expert_ids[num_groups]`)
/// for ordered scene spans, matching `pack_static_grouped_slices` + `_rle_scene_slices`.
/// Assumes upfront capacity checks already verified `total_tokens <= out_groups.len()`
/// and `count_rle_groups(order, expert_ids) <= out_experts.len()`.
pub(crate) fn write_static_expert_routing(
    order: &[usize],
    output_spans: &[(i32, i32)],
    expert_ids: &[i32],
    out_groups: &mut [i32],
    out_experts: &mut [i32],
) {
    out_experts.fill(0);
    let mut tok_cursor = 0usize;
    let mut group: i32 = -1;
    let mut prev_eid: Option<i32> = None;
    for &orig_idx in order {
        let (st, sp) = output_spans[orig_idx];
        let len = (sp - st) as usize;
        let eid = expert_ids[orig_idx];
        if prev_eid != Some(eid) {
            group += 1;
            prev_eid = Some(eid);
            out_experts[group as usize] = eid;
        }
        out_groups[tok_cursor..tok_cursor + len].fill(group);
        tok_cursor += len;
    }
    let last_group = group.max(0);
    if tok_cursor < out_groups.len() {
        out_groups[tok_cursor..].fill(last_group);
    }
}

#[inline]
pub(crate) fn signed_log1p(x: f32) -> f32 {
    if x == 0.0 {
        0.0
    } else {
        x.signum() * x.abs().ln_1p()
    }
}

#[inline]
fn is_numeric_id(is_numeric: &[u8], sym_id: u32) -> bool {
    is_numeric
        .get(sym_id as usize)
        .copied()
        .is_some_and(|v| v != 0)
}

/// Append one CSR entity row's terms into fixed-width `[V8_CAT_SLOTS]` / `[V8_NUM_SLOTS]` buffers.
/// Discrete IDs are deduplicated; duplicate numeric IDs sum their coefficients.
/// Returns `(cat_overflows, num_overflows)` for terms dropped when a fixed slot cap is exceeded.
#[inline]
pub(crate) fn merge_csr_row_into_fixed(
    indices: &[u32],
    weights: &[f32],
    is_numeric: &[u8],
    cat_out: &mut [i32],
    cat_len: &mut usize,
    num_id_out: &mut [i32],
    num_val_out: &mut [f32],
    num_len: &mut usize,
) -> (usize, usize) {
    let mut cat_overflows = 0usize;
    let mut num_overflows = 0usize;
    for (&sym_u32, &w) in indices.iter().zip(weights.iter()) {
        if sym_u32 == 0 {
            continue;
        }
        let sym = sym_u32 as i32;
        if is_numeric_id(is_numeric, sym_u32) {
            if w == 0.0 {
                continue;
            }
            let cur = *num_len;
            let mut found = false;
            for j in 0..cur {
                if num_id_out[j] == sym {
                    num_val_out[j] += w;
                    found = true;
                    break;
                }
            }
            if !found {
                if cur < V8_NUM_SLOTS {
                    num_id_out[cur] = sym;
                    num_val_out[cur] = w;
                    *num_len = cur + 1;
                } else {
                    num_overflows += 1;
                }
            }
        } else {
            let cur = *cat_len;
            let mut found = false;
            for &existing in &cat_out[..cur] {
                if existing == sym {
                    found = true;
                    break;
                }
            }
            if !found {
                if cur < V8_CAT_SLOTS {
                    cat_out[cur] = sym;
                    *cat_len = cur + 1;
                } else {
                    cat_overflows += 1;
                }
            }
        }
    }
    (cat_overflows, num_overflows)
}

/// Pack a single raw CSR row (e.g., hidden map node for Critic) into fixed-width `[32]` slots.
pub(crate) fn pack_single_csr_row_fixed(
    indices: &[u32],
    weights: &[f32],
    is_numeric: &[u8],
    cat_out: &mut [i32],
    num_id_out: &mut [i32],
    num_val_out: &mut [f32],
) {
    cat_out[..V8_CAT_SLOTS].fill(0);
    num_id_out[..V8_NUM_SLOTS].fill(0);
    num_val_out[..V8_NUM_SLOTS].fill(0.0);
    let mut cat_len = 0usize;
    let mut num_len = 0usize;
    merge_csr_row_into_fixed(
        indices,
        weights,
        is_numeric,
        cat_out,
        &mut cat_len,
        num_id_out,
        num_val_out,
        &mut num_len,
    );
}

/// Pack one decision's CLS summary row + `N_tok` surviving backbone rows directly into
/// caller-owned fixed-width slices starting at token offset `token_base`.
///
/// Layout written at `[token_base .. token_base + 1 + N_tok)`:
/// - `token_base`: CLS summary row (`cat/num = 0`, `tags = -1`, `summary_scene_kinds = scene_kind`)
/// - `token_base + 1 + out_idx`: surviving entity token `out_idx`, with all non-`TargetDamage`
///   leaf-fold children merged directly into its `[32]` cat/num slots and up to `[4]` owner-binding
///   tags written directly into its tag slots.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_decision_tokens_into(
    frame: &Frame,
    layout: &Layout,
    policy: &ScenePolicy,
    scene_kind: i32,
    token_base: usize,
    cat_ids: &mut [i32],
    num_ids: &mut [i32],
    num_vals: &mut [f32],
    owner_tags: &mut [i32],
    owner_slots: &mut [i32],
    owner_pos: &mut [f32],
    summary_scene_kinds: &mut [i32],
) -> usize {
    let n_raw = frame.rows.offsets.len().saturating_sub(1);
    let n_tok = layout.retained.as_ref().map_or(n_raw, Vec::len);
    let seg_len = 1 + n_tok;

    // 1. CLS summary token at `token_base`
    let c0 = token_base * V8_CAT_SLOTS;
    let n0 = token_base * V8_NUM_SLOTS;
    let t0 = token_base * V8_TAG_SLOTS;
    cat_ids[c0..c0 + V8_CAT_SLOTS].fill(0);
    num_ids[n0..n0 + V8_NUM_SLOTS].fill(0);
    num_vals[n0..n0 + V8_NUM_SLOTS].fill(0.0);
    owner_tags[t0..t0 + V8_TAG_SLOTS].fill(-1);
    owner_slots[t0..t0 + V8_TAG_SLOTS].fill(-1);
    owner_pos[t0..t0 + V8_TAG_SLOTS].fill(0.0);
    summary_scene_kinds[token_base] = scene_kind;

    if n_tok == 0 {
        return seg_len;
    }

    // Track per-token filled counts for incremental leaf-fold merges & owner tags.
    let mut cat_lens = vec![0usize; n_tok];
    let mut num_lens = vec![0usize; n_tok];
    let mut tag_lens = vec![0usize; n_tok];

    let is_num = &policy.is_numeric;
    let rows = &frame.rows;

    // 2. Own terms of each surviving backbone token.
    for out_idx in 0..n_tok {
        let orig_r = match &layout.retained {
            Some(ret) => ret[out_idx] as usize,
            None => out_idx,
        };
        let dst_tok = token_base + 1 + out_idx;
        let co = dst_tok * V8_CAT_SLOTS;
        let no = dst_tok * V8_NUM_SLOTS;
        let to = dst_tok * V8_TAG_SLOTS;
        cat_ids[co..co + V8_CAT_SLOTS].fill(0);
        num_ids[no..no + V8_NUM_SLOTS].fill(0);
        num_vals[no..no + V8_NUM_SLOTS].fill(0.0);
        owner_tags[to..to + V8_TAG_SLOTS].fill(-1);
        owner_slots[to..to + V8_TAG_SLOTS].fill(-1);
        owner_pos[to..to + V8_TAG_SLOTS].fill(0.0);
        summary_scene_kinds[dst_tok] = -1;

        let lo = rows.offsets[orig_r] as usize;
        let hi = rows.offsets[orig_r + 1] as usize;
        merge_csr_row_into_fixed(
            &rows.indices[lo..hi],
            &rows.weights[lo..hi],
            is_num,
            &mut cat_ids[co..co + V8_CAT_SLOTS],
            &mut cat_lens[out_idx],
            &mut num_ids[no..no + V8_NUM_SLOTS],
            &mut num_vals[no..no + V8_NUM_SLOTS],
            &mut num_lens[out_idx],
        );
    }

    // 3. Merge leaf-fold children (Effect, Intent, Parameter; skip TargetDamage previews) directly into parent token.
    let skip_kind = policy.role_map.target_damage_rel;
    for &[parent_r, child_r, kind, _pos] in &layout.graph.folds {
        if kind == skip_kind {
            continue;
        }
        let parent_out = match layout.positions.get(parent_r as usize).copied() {
            Some(p) if p >= 0 => p as usize,
            _ => continue,
        };
        let child_u = child_r as usize;
        if child_u >= n_raw || parent_out >= n_tok {
            continue;
        }
        let dst_tok = token_base + 1 + parent_out;
        let co = dst_tok * V8_CAT_SLOTS;
        let no = dst_tok * V8_NUM_SLOTS;
        let lo = rows.offsets[child_u] as usize;
        let hi = rows.offsets[child_u + 1] as usize;
        merge_csr_row_into_fixed(
            &rows.indices[lo..hi],
            &rows.weights[lo..hi],
            is_num,
            &mut cat_ids[co..co + V8_CAT_SLOTS],
            &mut cat_lens[parent_out],
            &mut num_ids[no..no + V8_NUM_SLOTS],
            &mut num_vals[no..no + V8_NUM_SLOTS],
            &mut num_lens[parent_out],
        );
    }

    // 4. Write up to V8_TAG_SLOTS (4) owner-binding tags directly onto surviving tokens.
    for &[orig_r, tag, slot, pos] in &layout.graph.tags {
        let out_idx = match layout.positions.get(orig_r as usize).copied() {
            Some(p) if p >= 0 => p as usize,
            _ => continue,
        };
        if out_idx >= n_tok {
            continue;
        }
        let k = tag_lens[out_idx];
        if k < V8_TAG_SLOTS {
            let dst_tok = token_base + 1 + out_idx;
            let to = dst_tok * V8_TAG_SLOTS + k;
            owner_tags[to] = tag as i32;
            owner_slots[to] = slot as i32;
            let p_f = (pos + 1) as f32;
            owner_pos[to] = p_f / (1.0 + p_f);
            tag_lens[out_idx] = k + 1;
        }
    }

    seg_len
}

/// Pack one decision's `K` legal actions into row `decision_idx` of dense `[B, K_max]` buffers.
///
/// `token_base` is the global backbone index of this decision's CLS token; surviving entity tokens
/// sit at `token_base + 1 + local_pos`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_decision_actions_into(
    routes: &ActionRoutesData,
    policy: &ScenePolicy,
    token_base: usize,
    decision_idx: usize,
    k_max: usize,
    action_ops: &mut [i32],
    action_groups: &mut [i32],
    action_refs: &mut [i32],
    action_scalars: &mut [f32],
) -> Result<(), &'static str> {
    let k = routes.operations.len();
    if k > k_max {
        return Err("Action count exceeds K_max");
    }
    let a_base = decision_idx * k_max;
    let r_base = a_base * V8_ACTION_REF_SLOTS;
    let s_base = a_base * V8_ACTION_SCALAR_DIM;

    action_ops[a_base..a_base + k_max].fill(0);
    action_groups[a_base..a_base + k_max].fill(-1);
    action_refs[r_base..r_base + k_max * V8_ACTION_REF_SLOTS].fill(-1);
    action_scalars[s_base..s_base + k_max * V8_ACTION_SCALAR_DIM].fill(0.0);

    for i in 0..k {
        action_ops[a_base + i] = routes.operations[i];
        let g = routes.group_ids[i].clamp(0, (V8_ACTION_MAX_GROUPS as i32) - 1);
        action_groups[a_base + i] = g;
    }

    let role_map = &policy.role_map;
    let ent_base = (token_base + 1) as i32;

    // Group 0: surviving backbone entity pointers (`source`, `target`, `map_node`)
    let row_grp = &routes.groups[0];
    for idx in 0..row_grp.owners.len() {
        let owner = row_grp.owners[idx] as usize;
        if owner >= k {
            continue;
        }
        let slot = role_map.slot(row_grp.roles[idx]);
        if (0..V8_ACTION_REF_SLOTS as i8).contains(&slot) {
            action_refs[r_base + owner * V8_ACTION_REF_SLOTS + slot as usize] =
                ent_base + row_grp.values[idx];
        }
    }

    // Group 2 (raw scalars) & Group 3 (synthesized dense Travel `col` rank):
    // both map via `role_map` into `[0..15]` scalar slots with `signed_log1p`.
    for grp in [&routes.groups[2], &routes.groups[3]] {
        for idx in 0..grp.owners.len() {
            let owner = grp.owners[idx] as usize;
            if owner >= k {
                continue;
            }
            let slot = role_map.slot(grp.roles[idx]);
            if slot >= V8_ACTION_REF_SLOTS as i8 {
                let s_idx = (slot - V8_ACTION_REF_SLOTS as i8) as usize;
                if s_idx < V8_ACTION_SCALAR_DIM {
                    action_scalars[s_base + owner * V8_ACTION_SCALAR_DIM + s_idx] =
                        signed_log1p(grp.values[idx] as f32);
                }
            }
        }
    }

    Ok(())
}

/// Fill unused trailing batch slots `[n..batch)` with one harmless dummy action at `k = 0`
/// so `[batch, K_max]` softmax / argmax / CDF sampling never encounters an all-masked row.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill_dummy_action_slots(
    n: usize,
    batch: usize,
    k_max: usize,
    max_branches: usize,
    action_ops: &mut [i32],
    action_groups: &mut [i32],
    action_refs: &mut [i32],
    action_scalars: &mut [f32],
    decision_scene_kinds: &mut [i32],
    summary_indices: &mut [i32],
    draws: &mut [f32],
) {
    for d in n..batch {
        let a_base = d * k_max;
        let r_base = a_base * V8_ACTION_REF_SLOTS;
        let s_base = a_base * V8_ACTION_SCALAR_DIM;
        action_ops[a_base..a_base + k_max].fill(0);
        action_groups[a_base..a_base + k_max].fill(-1);
        action_groups[a_base] = 0; // single valid dummy action at k=0, group=0
        action_refs[r_base..r_base + k_max * V8_ACTION_REF_SLOTS].fill(-1);
        action_scalars[s_base..s_base + k_max * V8_ACTION_SCALAR_DIM].fill(0.0);
        decision_scene_kinds[d] = 0;
        summary_indices[d] = 0;
    }
    if n < batch {
        draws[n * max_branches..batch * max_branches].fill(0.0f32);
    }
}

/// One decision entry passed to the V8 static/dynamic packers.
pub(crate) struct V8Item<'a> {
    pub(crate) frame: &'a Frame,
    pub(crate) layout: &'a Layout,
    pub(crate) policy: &'a ScenePolicy,
    pub(crate) routes: Option<&'a ActionRoutesData>,
    pub(crate) scene_kind: i32,
    pub(crate) draw_uniform: f32,
}

/// Pack a static Actor CUDA Graph batch directly into caller-owned pinned host slices.
/// Returns `Ok(false)` (with zero partial writes) if any item overflows the bucket capacities.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_static_v8_into(
    items: &[V8Item<'_>],
    batch: usize,
    backbone_cap: usize,
    k_max: usize,
    char_ids: Option<&[i32]>,
    draw_keys: Option<&[u64]>,
    cat_ids: &mut [i32],
    num_ids: &mut [i32],
    num_vals: &mut [f32],
    owner_tags: &mut [i32],
    owner_slots: &mut [i32],
    owner_pos: &mut [f32],
    summary_scene_kinds: &mut [i32],
    visible: &mut [i32],
    cu_seq: &mut [i32],
    mut char_groups: Option<&mut [i32]>,
    mut char_experts: Option<&mut [i32]>,
    action_ops: &mut [i32],
    action_groups: &mut [i32],
    action_refs: &mut [i32],
    action_scalars: &mut [f32],
    decision_scene_kinds: &mut [i32],
    summary_indices: &mut [i32],
    draws: &mut [f32],
) -> Result<bool, &'static str> {
    let n = items.len();
    if n > batch || n == 0 {
        return Ok(false);
    }
    if draws.is_empty() || draws.len() % batch != 0 {
        return Err("Invalid draws buffer length for static V8 batch");
    }
    let max_branches = draws.len() / batch;
    let multi_draw_keys = if max_branches > 1 {
        let keys = draw_keys.ok_or("Missing draw_keys for multi-branch V8 draws")?;
        if keys.len() < n {
            return Err("Mismatched draw_keys length for multi-branch V8 draws");
        }
        Some(keys)
    } else {
        None
    };

    // 1. O(N) upfront capacity precheck BEFORE writing any output buffer.
    let mut total_tokens = 0usize;
    let mut max_seg_len = 0usize;
    for it in items {
        let n_raw = it.frame.rows.offsets.len().saturating_sub(1);
        let n_tok = it.layout.retained.as_ref().map_or(n_raw, Vec::len);
        let seg_len = 1 + n_tok;
        if seg_len > max_seg_len {
            max_seg_len = seg_len;
        }
        total_tokens += seg_len;
        let routes = it.routes.ok_or("Missing compiled routes in actor batch")?;
        if routes.operations.len() > k_max {
            return Ok(false);
        }
    }
    if total_tokens > backbone_cap || max_seg_len > backbone_cap.min(256) {
        return Ok(false);
    }

    let mut order: Vec<usize> = (0..n).collect();
    if let Some(cids) = char_ids {
        order.sort_by_key(|&i| cids[i]);
        if let (Some(ref cg), Some(ref ce)) = (&char_groups, &char_experts) {
            if total_tokens > cg.len() || count_rle_groups(&order, cids) > ce.len() {
                return Ok(false);
            }
        }
    }

    // 2. Pack backbone tokens directly in sorted `order` (no separate gather array needed!).
    let mut output_spans = vec![(0i32, 0i32); n];
    let mut cursor = 0usize;
    cu_seq[0] = 0;
    for (ord_pos, &orig_idx) in order.iter().enumerate() {
        let it = &items[orig_idx];
        let seg_len = pack_decision_tokens_into(
            it.frame,
            it.layout,
            it.policy,
            it.scene_kind,
            cursor,
            cat_ids,
            num_ids,
            num_vals,
            owner_tags,
            owner_slots,
            owner_pos,
            summary_scene_kinds,
        );
        output_spans[orig_idx] = (cursor as i32, (cursor + seg_len) as i32);
        cursor += seg_len;
        cu_seq[ord_pos + 1] = cursor as i32;
    }
    // Tail-pad unused backbone rows [cursor..backbone_cap) cleanly to zeros / -1 sentinels.
    if cursor < backbone_cap {
        cat_ids[cursor * V8_CAT_SLOTS..backbone_cap * V8_CAT_SLOTS].fill(0);
        num_ids[cursor * V8_NUM_SLOTS..backbone_cap * V8_NUM_SLOTS].fill(0);
        num_vals[cursor * V8_NUM_SLOTS..backbone_cap * V8_NUM_SLOTS].fill(0.0);
        owner_tags[cursor * V8_TAG_SLOTS..backbone_cap * V8_TAG_SLOTS].fill(-1);
        owner_slots[cursor * V8_TAG_SLOTS..backbone_cap * V8_TAG_SLOTS].fill(-1);
        owner_pos[cursor * V8_TAG_SLOTS..backbone_cap * V8_TAG_SLOTS].fill(0.0);
        summary_scene_kinds[cursor..backbone_cap].fill(-1);
    }
    cu_seq[n + 1..batch + 1].fill(cursor as i32);

    // 3. Build `visible` map from sorted backbone layout back into request order [0..n)
    //    so `SamplingCriticRecorder` receives contiguous per-request context spans.
    let mut vis_pos = 0usize;
    for &(start, stop) in &output_spans {
        for idx in start..stop {
            visible[vis_pos] = idx;
            vis_pos += 1;
        }
    }
    if vis_pos < backbone_cap {
        visible[vis_pos..backbone_cap].fill(0);
    }

    // 4. Optional character expert static RLE routing.
    if let (Some(cids), Some(ref mut cg), Some(ref mut ce)) =
        (char_ids, &mut char_groups, &mut char_experts)
    {
        write_static_expert_routing(&order, &output_spans, cids, cg, ce);
    }

    // 5. Pack `[batch, K_max]` actions in request order `0..n` referencing sorted `output_spans`.
    for (i, it) in items.iter().enumerate() {
        let (out_start, _) = output_spans[i];
        pack_decision_actions_into(
            it.routes.unwrap(),
            it.policy,
            out_start as usize,
            i,
            k_max,
            action_ops,
            action_groups,
            action_refs,
            action_scalars,
        )?;
        decision_scene_kinds[i] = it.scene_kind;
        summary_indices[i] = out_start;
        let d_base = i * max_branches;
        draws[d_base] = it.draw_uniform;
        if let Some(keys) = multi_draw_keys {
            if it.draw_uniform < -0.5 {
                draws[d_base + 1..d_base + max_branches].fill(-1.0f32);
            } else {
                let base_key = keys[i];
                for m in 1..max_branches {
                    let bkey = super::rollout::branch_draw_key(base_key, m as u64);
                    draws[d_base + m] = super::rollout::root_uniform_f32(bkey);
                }
            }
        }
    }
    fill_dummy_action_slots(
        n,
        batch,
        k_max,
        max_branches,
        action_ops,
        action_groups,
        action_refs,
        action_scalars,
        decision_scene_kinds,
        summary_indices,
        draws,
    );

    Ok(true)
}

/// Dynamic Learner / Eager / Play V8 batch output (owned contiguous arrays ready for Pinned Slab).
pub(crate) struct DynamicV8Batch {
    pub(crate) total_tokens: usize,
    pub(crate) cat_ids: Vec<i32>,
    pub(crate) num_ids: Vec<i32>,
    pub(crate) num_vals: Vec<f32>,
    pub(crate) owner_tags: Vec<i32>,
    pub(crate) owner_slots: Vec<i32>,
    pub(crate) owner_pos: Vec<f32>,
    pub(crate) summary_scene_kinds: Vec<i32>,
    pub(crate) token_starts: Vec<i32>,
    pub(crate) output_spans: Vec<(i32, i32)>,
    pub(crate) policy_count: usize,
    pub(crate) k_max: usize,
    pub(crate) action_ops: Vec<i32>,
    pub(crate) action_groups: Vec<i32>,
    pub(crate) action_refs: Vec<i32>,
    pub(crate) action_scalars: Vec<f32>,
    pub(crate) decision_scene_kinds: Vec<i32>,
    pub(crate) summary_indices: Vec<i32>,
}

/// Compile an arbitrary sequence of decisions into one contiguous V8 rectangular batch.
/// `policy_flags[i]` indicates whether decision `i` participates in action scoring.
pub(crate) fn pack_dynamic_v8_batch(
    items: &[V8Item<'_>],
    policy_flags: &[bool],
) -> Result<DynamicV8Batch, &'static str> {
    let n = items.len();
    let mut total_tokens = 0usize;
    let mut policy_count = 0usize;
    let mut max_k = 0usize;

    for (i, it) in items.iter().enumerate() {
        let n_raw = it.frame.rows.offsets.len().saturating_sub(1);
        let n_tok = it.layout.retained.as_ref().map_or(n_raw, Vec::len);
        total_tokens += 1 + n_tok;
        if policy_flags[i] {
            policy_count += 1;
            let routes = it.routes.ok_or("Missing compiled routes for policy decision")?;
            if routes.operations.len() > max_k {
                max_k = routes.operations.len();
            }
        }
    }

    let mut cat_ids = vec![0i32; total_tokens * V8_CAT_SLOTS];
    let mut num_ids = vec![0i32; total_tokens * V8_NUM_SLOTS];
    let mut num_vals = vec![0.0f32; total_tokens * V8_NUM_SLOTS];
    let mut owner_tags = vec![-1i32; total_tokens * V8_TAG_SLOTS];
    let mut owner_slots = vec![-1i32; total_tokens * V8_TAG_SLOTS];
    let mut owner_pos = vec![0.0f32; total_tokens * V8_TAG_SLOTS];
    let mut summary_scene_kinds = vec![-1i32; total_tokens];
    let mut token_starts = Vec::with_capacity(n + 1);
    let mut output_spans = Vec::with_capacity(n);
    token_starts.push(0i32);

    let mut cursor = 0usize;
    for it in items {
        let seg_len = pack_decision_tokens_into(
            it.frame,
            it.layout,
            it.policy,
            it.scene_kind,
            cursor,
            &mut cat_ids,
            &mut num_ids,
            &mut num_vals,
            &mut owner_tags,
            &mut owner_slots,
            &mut owner_pos,
            &mut summary_scene_kinds,
        );
        output_spans.push((cursor as i32, (cursor + seg_len) as i32));
        cursor += seg_len;
        token_starts.push(cursor as i32);
    }

    // Snap k_max up slightly? Keep exact max_k (or at least 1 if policy_count > 0) for zero waste.
    let k_max = if policy_count > 0 { max_k.max(1) } else { 0 };
    let mut action_ops = vec![0i32; policy_count * k_max];
    let mut action_groups = vec![-1i32; policy_count * k_max];
    let mut action_refs = vec![-1i32; policy_count * k_max * V8_ACTION_REF_SLOTS];
    let mut action_scalars = vec![0.0f32; policy_count * k_max * V8_ACTION_SCALAR_DIM];
    let mut decision_scene_kinds = Vec::with_capacity(policy_count);
    let mut summary_indices = Vec::with_capacity(policy_count);

    let mut p_idx = 0usize;
    for (i, it) in items.iter().enumerate() {
        if !policy_flags[i] {
            continue;
        }
        let (out_start, _) = output_spans[i];
        pack_decision_actions_into(
            it.routes.unwrap(),
            it.policy,
            out_start as usize,
            p_idx,
            k_max,
            &mut action_ops,
            &mut action_groups,
            &mut action_refs,
            &mut action_scalars,
        )?;
        decision_scene_kinds.push(it.scene_kind);
        summary_indices.push(out_start);
        p_idx += 1;
    }

    Ok(DynamicV8Batch {
        total_tokens,
        cat_ids,
        num_ids,
        num_vals,
        owner_tags,
        owner_slots,
        owner_pos,
        summary_scene_kinds,
        token_starts,
        output_spans,
        policy_count,
        k_max,
        action_ops,
        action_groups,
        action_refs,
        action_scalars,
        decision_scene_kinds,
        summary_indices,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::routes::OperandColumns;
    use crate::training::rows::Rows;
    use crate::training::scene::Graph;

    #[test]
    fn pack_decision_tokens_merges_folds_and_places_owner_tags_directly() {
        // 3 raw rows: 0 = enemy (survives), 1 = intent leaf (folded into 0), 2 = power (survives, tagged with 0).
        let mut frame = Frame::default();
        frame.rows = Rows {
            offsets: vec![0, 2, 4, 6],
            indices: vec![1, 2, 3, 4, 5, 2],
            weights: vec![1.0, 10.0, 1.0, 5.0, 1.0, 3.0],
        };
        let mut policy = ScenePolicy::default();
        policy.is_numeric = vec![0, 0, 1, 0, 1, 0]; // 2 and 4 are numeric; 1, 3, 5 are discrete.
        policy.role_map.target_damage_rel = 99;

        let layout = Layout {
            positions: vec![0, -1, 1],
            actor_inputs: None,
            retained: Some(vec![0, 2]),
            actions: Vec::new(),
            graph: Graph {
                folds: vec![[0, 1, 2, 0]], // fold row 1 into row 0 (kind=2 != target_damage)
                tags: vec![[0, 0, 10, -1], [2, 0, 11, 0]],
            },
            fold_ids: vec![2],
        };

        let mut cat_ids = vec![-9; 3 * V8_CAT_SLOTS];
        let mut num_ids = vec![-9; 3 * V8_NUM_SLOTS];
        let mut num_vals = vec![-9.0; 3 * V8_NUM_SLOTS];
        let mut owner_tags = vec![-9; 3 * V8_TAG_SLOTS];
        let mut owner_slots = vec![-9; 3 * V8_TAG_SLOTS];
        let mut owner_pos = vec![-9.0; 3 * V8_TAG_SLOTS];
        let mut summary_scene_kinds = vec![-9; 3];

        let seg = pack_decision_tokens_into(
            &frame,
            &layout,
            &policy,
            0,
            0,
            &mut cat_ids,
            &mut num_ids,
            &mut num_vals,
            &mut owner_tags,
            &mut owner_slots,
            &mut owner_pos,
            &mut summary_scene_kinds,
        );
        assert_eq!(seg, 3);
        assert_eq!(summary_scene_kinds, vec![0, -1, -1]);
        // Token 1 (enemy) merged discrete {1, 3} and numeric {(2, 10.0), (4, 5.0)}.
        assert_eq!(&cat_ids[V8_CAT_SLOTS..V8_CAT_SLOTS + 3], &[1, 3, 0]);
        assert_eq!(&num_ids[V8_NUM_SLOTS..V8_NUM_SLOTS + 3], &[2, 4, 0]);
        assert_eq!(&num_vals[V8_NUM_SLOTS..V8_NUM_SLOTS + 3], &[10.0, 5.0, 0.0]);
        assert_eq!(&owner_tags[V8_TAG_SLOTS..V8_TAG_SLOTS + 2], &[0, -1]);
        assert_eq!(&owner_slots[V8_TAG_SLOTS..V8_TAG_SLOTS + 2], &[10, -1]);
        assert_eq!(owner_pos[V8_TAG_SLOTS], 0.0);
        // Token 2 (power) has discrete {5}, numeric {(2, 3.0)}, tag (0, 11, pos=0 -> 1/(1+1)=0.5).
        assert_eq!(&cat_ids[2 * V8_CAT_SLOTS..2 * V8_CAT_SLOTS + 2], &[5, 0]);
        assert_eq!(&num_ids[2 * V8_NUM_SLOTS..2 * V8_NUM_SLOTS + 2], &[2, 0]);
        assert_eq!(owner_pos[2 * V8_TAG_SLOTS], 0.5);
    }

    #[test]
    fn pack_decision_actions_populates_fixed_refs_and_signed_log1p_scalars() {
        let mut roles = HashMap::new();
        roles.insert("source".to_string(), 3);
        roles.insert("target".to_string(), 4);
        roles.insert("actual_damage_to_target".to_string(), 6);
        roles.insert("col".to_string(), 0);
        let relations: HashMap<String, u32> = HashMap::new();
        let mut policy = ScenePolicy::default();
        policy.role_map = V8RoleMap::from_maps(&roles, &relations);

        let routes = ActionRoutesData {
            operations: vec![12, 6],
            group_ids: vec![0, 1],
            groups: [
                OperandColumns {
                    owners: vec![0, 0],
                    roles: vec![3, 4],
                    values: vec![2, 5],
                },
                OperandColumns::default(),
                OperandColumns {
                    owners: vec![0],
                    roles: vec![6],
                    values: vec![15],
                },
                OperandColumns {
                    owners: vec![1],
                    roles: vec![0],
                    values: vec![2],
                },
            ],
        };

        let mut ops = vec![0; 4];
        let mut groups = vec![-1; 4];
        let mut refs = vec![-1; 4 * V8_ACTION_REF_SLOTS];
        let mut scalars = vec![0.0; 4 * V8_ACTION_SCALAR_DIM];
        pack_decision_actions_into(&routes, &policy, 10, 0, 4, &mut ops, &mut groups, &mut refs, &mut scalars).unwrap();

        assert_eq!(ops, vec![12, 6, 0, 0]);
        assert_eq!(groups, vec![0, 1, -1, -1]);
        // token_base = 10 -> ent_base = 11 -> source=11+2=13, target=11+5=16, map_node=-1
        assert_eq!(&refs[0..3], &[13, 16, -1]);
        assert_eq!(&refs[3..6], &[-1, -1, -1]);
        assert!((scalars[2] - 15.0f32.ln_1p()).abs() < 1e-6);
        assert!((scalars[V8_ACTION_SCALAR_DIM + 1] - 2.0f32.ln_1p()).abs() < 1e-6);
    }

    #[test]
    fn write_static_expert_routing_matches_rle_and_tail_padding() {
        // Order sorted by (char, scene): items [2, 0, 3, 1] with scene experts [1, 1, 3, 0].
        let order = [2usize, 0, 3, 1];
        let output_spans = [(3i32, 5), (7, 9), (0, 3), (5, 7)];
        let scene_experts = [1i32, 0, 1, 3];
        assert_eq!(count_rle_groups(&order, &scene_experts), 3);

        let mut out_groups = vec![-1i32; 12];
        let mut out_experts = vec![99i32; 4];
        write_static_expert_routing(&order, &output_spans, &scene_experts, &mut out_groups, &mut out_experts);
        assert_eq!(out_groups, vec![0, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 2]);
        assert_eq!(out_experts, vec![1, 3, 0, 0]);
    }

    #[test]
    fn pack_static_v8_multi_branch_draws_matches_col0_and_generates_independent_branches() {
        let mut frame = Frame::default();
        frame.rows = Rows {
            offsets: vec![0, 1],
            indices: vec![1],
            weights: vec![1.0],
        };
        let policy = ScenePolicy::default();
        let layout = Layout {
            positions: vec![0],
            actor_inputs: None,
            retained: Some(vec![0]),
            actions: Vec::new(),
            graph: Graph::default(),
            fold_ids: Vec::new(),
        };
        let routes = ActionRoutesData {
            operations: vec![1, 2, 3],
            group_ids: vec![0, 0, 0],
            groups: [
                OperandColumns::default(),
                OperandColumns::default(),
                OperandColumns::default(),
                OperandColumns::default(),
            ],
        };
        let key0 = crate::training::rollout::draw_key(111);
        let key1 = crate::training::rollout::draw_key(222);
        let u0 = crate::training::rollout::root_uniform_f32(key0);
        let u1 = crate::training::rollout::root_uniform_f32(key1);
        let items = vec![
            V8Item {
                frame: &frame,
                layout: &layout,
                policy: &policy,
                routes: Some(&routes),
                scene_kind: 0,
                draw_uniform: u0,
            },
            V8Item {
                frame: &frame,
                layout: &layout,
                policy: &policy,
                routes: Some(&routes),
                scene_kind: 1,
                draw_uniform: u1,
            },
        ];
        let draw_keys = [key0, key1];

        let batch = 4usize;
        let cap = 16usize;
        let k_max = 4usize;
        let pack_with_branches = |items_slice: &[V8Item<'_>], keys: Option<&[u64]>, draws: &mut [f32]| {
            let mut cat_ids = vec![0i32; cap * V8_CAT_SLOTS];
            let mut num_ids = vec![0i32; cap * V8_NUM_SLOTS];
            let mut num_vals = vec![0.0f32; cap * V8_NUM_SLOTS];
            let mut owner_tags = vec![-1i32; cap * V8_TAG_SLOTS];
            let mut owner_slots = vec![-1i32; cap * V8_TAG_SLOTS];
            let mut owner_pos = vec![0.0f32; cap * V8_TAG_SLOTS];
            let mut summary_scene_kinds = vec![-1i32; cap];
            let mut visible = vec![0i32; cap];
            let mut cu_seq = vec![0i32; batch + 1];
            let mut action_ops = vec![0i32; batch * k_max];
            let mut action_groups = vec![-1i32; batch * k_max];
            let mut action_refs = vec![-1i32; batch * k_max * V8_ACTION_REF_SLOTS];
            let mut action_scalars = vec![0.0f32; batch * k_max * V8_ACTION_SCALAR_DIM];
            let mut decision_scene_kinds = vec![0i32; batch];
            let mut summary_indices = vec![0i32; batch];
            pack_static_v8_into(
                items_slice,
                batch,
                cap,
                k_max,
                None,
                keys,
                &mut cat_ids,
                &mut num_ids,
                &mut num_vals,
                &mut owner_tags,
                &mut owner_slots,
                &mut owner_pos,
                &mut summary_scene_kinds,
                &mut visible,
                &mut cu_seq,
                None,
                None,
                &mut action_ops,
                &mut action_groups,
                &mut action_refs,
                &mut action_scalars,
                &mut decision_scene_kinds,
                &mut summary_indices,
                draws,
            )
        };

        // 1. Single column mode
        let mut draws_1 = vec![99.0f32; batch];
        assert_eq!(pack_with_branches(&items, Some(&draw_keys), &mut draws_1), Ok(true));
        assert_eq!(draws_1[0].to_bits(), u0.to_bits());
        assert_eq!(draws_1[1].to_bits(), u1.to_bits());
        assert_eq!(&draws_1[2..4], &[0.0f32, 0.0f32]);

        // 2. Multi-branch mode (max_branches = 4)
        let mut draws_4 = vec![99.0f32; batch * 4];
        assert_eq!(pack_with_branches(&items, Some(&draw_keys), &mut draws_4), Ok(true));
        assert_eq!(draws_4[0].to_bits(), draws_1[0].to_bits());
        assert_eq!(draws_4[4].to_bits(), draws_1[1].to_bits());
        for row in 0..2 {
            let slice = &draws_4[row * 4..(row + 1) * 4];
            for &v in slice {
                assert!((-0.5..=0.5).contains(&v), "unexpected non-greedy draw {v}");
            }
            // All 4 branches must be distinct
            for a in 0..4 {
                for b in (a + 1)..4 {
                    assert_ne!(slice[a].to_bits(), slice[b].to_bits());
                }
            }
        }
        assert_eq!(&draws_4[8..16], &[0.0f32; 8]);

        // 3. Greedy mode fills -1.0 across all branches for active rows, 0.0 for dummy rows
        let greedy_items = vec![
            V8Item { draw_uniform: -1.0f32, ..items[0] },
            V8Item { draw_uniform: -1.0f32, ..items[1] },
        ];
        let mut draws_greedy = vec![99.0f32; batch * 4];
        assert_eq!(pack_with_branches(&greedy_items, Some(&draw_keys), &mut draws_greedy), Ok(true));
        assert_eq!(&draws_greedy[0..8], &[-1.0f32; 8]);
        assert_eq!(&draws_greedy[8..16], &[0.0f32; 8]);

        // 4. Invalid draws buffer length returns Err
        let mut bad_draws = vec![0.0f32; batch * 4 + 1];
        assert!(pack_with_branches(&items, Some(&draw_keys), &mut bad_draws).is_err());
    }
}
