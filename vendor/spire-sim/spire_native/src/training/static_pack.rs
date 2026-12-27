#![cfg_attr(not(feature = "python"), allow(dead_code))]
//! Single-pass out-buffer packing kernels for static Actor CUDA Graph host slabs.
//! Model layout and pinned memory ownership stay 100% in Python; Rust performs
//! zero-intermediate-allocation integer/float scatter directly into caller buffers.

use super::{
    batch::pack_csr_into,
    frame::Frame,
    scene::{CompiledGraph, Layout},
};
use std::collections::HashMap;

pub const STATIC_SCENE_BUCKETS: &[usize] = &[32, 64, 128, 192, 256, 384, 512];

pub fn scene_capacity(rows: usize) -> usize {
    if rows == 0 {
        return 0;
    }
    for &b in STATIC_SCENE_BUCKETS {
        if rows <= b {
            return b;
        }
    }
    let bit_len = (usize::BITS - rows.leading_zeros()) as usize;
    let q_mask = (1usize << (bit_len - 4)) - 1;
    (rows + q_mask) & !q_mask
}

pub(crate) struct DynamicScene {
    pub(crate) starts: Vec<usize>,
    pub(crate) indices: Vec<i64>,
    pub(crate) lengths: Vec<usize>,
    pub(crate) weights: Vec<f32>,
    pub(crate) sizes: Vec<usize>,
    pub(crate) fold_spec: Option<(usize, usize, usize, usize, usize)>,
    pub(crate) owner_spec: Option<(usize, usize, usize, usize, usize)>,
    pub(crate) cold_spec: Option<(usize, usize, usize, usize, usize, usize, usize)>,
    pub(crate) cold_kv_starts: Vec<usize>,
}

pub(crate) fn pack_dynamic_scene(graphs: &[(usize, &CompiledGraph)]) -> Option<DynamicScene> {
    let mut starts = Vec::with_capacity(graphs.len() + 1);
    starts.push(0usize);
    let mut total_rows = 0usize;
    let mut folds = Vec::new();
    let mut owners = Vec::new();
    let mut colds = Vec::new();
    let mut max_tag: i32 = -1;

    for &(size, g) in graphs {
        let base = i64::try_from(total_rows).ok()?;
        total_rows = total_rows.checked_add(size)?;
        starts.push(total_rows);
        if !g.fold_src.is_empty() {
            folds.push((
                g.fold_src.as_slice(),
                g.fold_dst.as_slice(),
                g.fold_type.as_slice(),
                g.fold_mod.as_slice(),
                base,
            ));
        }
        if !g.tag_rows.is_empty() {
            owners.push((
                g.tag_rows.as_slice(),
                g.tag_values.as_slice(),
                g.tag_slots.as_slice(),
                g.tag_mod.as_slice(),
                base,
            ));
            if g.max_tag > max_tag {
                max_tag = g.max_tag;
            }
        }
        if !g.cold_piles.is_empty() {
            colds.push((
                g.cold_piles.as_slice(),
                g.cold_lens.as_slice(),
                g.cold_members.as_slice(),
                g.hot_rows.as_slice(),
                base,
            ));
        }
    }

    let mut indices: Vec<i64> = Vec::new();
    let mut lengths: Vec<usize> = Vec::new();
    let mut weights: Vec<f32> = Vec::new();
    let mut sizes: Vec<usize> = Vec::new();
    let mut deg = vec![0u32; total_rows.max(1)];

    // 1. Single-level leaf folds
    let fold_spec = if !folds.is_empty() {
        let f_cnt: usize = folds.iter().map(|p| p.0.len()).sum();
        let src_col = lengths.len();
        let src_start = indices.len();
        indices.reserve(3 * f_cnt);
        weights.reserve(2 * f_cnt);
        for &(s, _, _, _, b) in &folds {
            for &v in s {
                let sv = i64::from(v) + b;
                indices.push(sv);
                deg[sv as usize] += 1;
            }
        }
        lengths.push(f_cnt);
        let tgt_col = lengths.len();
        for &(_, t, _, _, b) in &folds {
            for &v in t {
                indices.push(i64::from(v) + b);
            }
        }
        lengths.push(f_cnt);
        let knd_col = lengths.len();
        for &(_, _, k, _, _) in &folds {
            for &v in k {
                indices.push(i64::from(v));
            }
        }
        lengths.push(f_cnt);
        let pos_col = sizes.len();
        for &(_, _, _, p, _) in &folds {
            weights.extend_from_slice(p);
        }
        sizes.push(f_cnt);
        let scale_col = sizes.len();
        for idx in src_start..src_start + f_cnt {
            let sv = indices[idx] as usize;
            weights.push(1.0f32 / (deg[sv] as f32).sqrt());
        }
        for idx in src_start..src_start + f_cnt {
            deg[indices[idx] as usize] = 0;
        }
        sizes.push(f_cnt);
        Some((src_col, tgt_col, knd_col, pos_col, scale_col))
    } else {
        None
    };

    // 2. Typed & directed owner bindings
    let owner_spec = if !owners.is_empty() {
        let o_cnt: usize = owners.iter().map(|p| p.0.len()).sum();
        indices.reserve(3 * o_cnt);
        weights.reserve(o_cnt);
        let row_col = lengths.len();
        for &(tr, _, _, _, b) in &owners {
            for &v in tr {
                indices.push(i64::from(v) + b);
            }
        }
        lengths.push(o_cnt);
        let val_col = lengths.len();
        for &(_, tv, _, _, _) in &owners {
            for &v in tv {
                indices.push(i64::from(v));
            }
        }
        lengths.push(o_cnt);
        let slot_col = lengths.len();
        for &(_, _, ts, _, _) in &owners {
            for &v in ts {
                indices.push(i64::from(v));
            }
        }
        lengths.push(o_cnt);
        let pos_col = sizes.len();
        for &(_, _, _, tp, _) in &owners {
            weights.extend_from_slice(tp);
        }
        sizes.push(o_cnt);
        Some((row_col, val_col, slot_col, pos_col, (max_tag + 1) as usize))
    } else {
        None
    };

    // 3. Cold-pile pooling groups
    let mut cold_kv_starts = Vec::new();
    let cold_spec = if !colds.is_empty() {
        let num_cold_decs = colds.len();
        let dec_slots = num_cold_decs + 1;
        let sink = num_cold_decs as i64;
        let g_cnt: usize = colds.iter().map(|p| p.0.len()).sum();
        let m_cnt: usize = colds.iter().map(|p| p.2.len()).sum();
        indices.reserve(m_cnt + 2 * g_cnt + total_rows);
        weights.reserve(total_rows);
        let members_col = lengths.len();
        for &(_, _, members, _, b) in &colds {
            for &v in members {
                indices.push(i64::from(v) + b);
            }
        }
        lengths.push(m_cnt);
        let piles_col = lengths.len();
        cold_kv_starts.reserve(g_cnt + 1);
        cold_kv_starts.push(0usize);
        let mut running = 0usize;
        for &(piles, glens, _, _, _) in &colds {
            for (&p, &gl) in piles.iter().zip(glens) {
                indices.push(i64::from(p));
                running += gl as usize;
                cold_kv_starts.push(running);
            }
        }
        lengths.push(g_cnt);
        let cold_dec_col = lengths.len();
        for (c_dec, &(piles, _, _, _, _)) in colds.iter().enumerate() {
            for _ in 0..piles.len() {
                indices.push(c_dec as i64);
            }
        }
        lengths.push(g_cnt);
        let hot_dec_col = lengths.len();
        let hot_dec_start = indices.len();
        indices.resize(hot_dec_start + total_rows, sink);
        let hot_w_col = sizes.len();
        let hot_w_start = weights.len();
        weights.resize(hot_w_start + total_rows, 0.0f32);
        for (c_dec, &(_, _, _, hot_rows, b)) in colds.iter().enumerate() {
            if !hot_rows.is_empty() {
                let w = 1.0f32 / (hot_rows.len() as f32);
                for &r in hot_rows {
                    let idx = (b as usize) + (r as usize);
                    indices[hot_dec_start + idx] = c_dec as i64;
                    weights[hot_w_start + idx] = w;
                }
            }
        }
        lengths.push(total_rows);
        sizes.push(total_rows);
        Some((
            members_col,
            piles_col,
            g_cnt,
            cold_dec_col,
            hot_dec_col,
            hot_w_col,
            dec_slots,
        ))
    } else {
        None
    };

    Some(DynamicScene {
        starts,
        indices,
        lengths,
        weights,
        sizes,
        fold_spec,
        owner_spec,
        cold_spec,
        cold_kv_starts,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_static_scene_into(
    rows: usize,
    f_cap: usize,
    o_cap: usize,
    owner_tags: i32,
    cold_group_cap: usize,
    cold_member_cap: usize,
    graphs: &[(usize, &CompiledGraph)],
    out_edges: &mut [i32],
    out_weights: &mut [f32],
) -> Option<bool> {
    let mut total_rows = 0usize;
    let mut folds = Vec::new();
    let mut owners = Vec::new();
    let mut colds = Vec::new();
    let mut max_tag: i32 = -1;

    for &(size, g) in graphs {
        let base = i32::try_from(total_rows).ok()?;
        total_rows = total_rows.checked_add(size)?;
        if !g.fold_src.is_empty() {
            folds.push((
                g.fold_src.as_slice(),
                g.fold_dst.as_slice(),
                g.fold_type.as_slice(),
                g.fold_mod.as_slice(),
                base,
            ));
        }
        if !g.tag_rows.is_empty() {
            owners.push((
                g.tag_rows.as_slice(),
                g.tag_values.as_slice(),
                g.tag_slots.as_slice(),
                g.tag_mod.as_slice(),
                base,
            ));
            if g.max_tag > max_tag {
                max_tag = g.max_tag;
            }
        }
        if !g.cold_piles.is_empty() {
            colds.push((
                g.cold_piles.as_slice(),
                g.cold_lens.as_slice(),
                g.cold_members.as_slice(),
                g.hot_rows.as_slice(),
                base,
            ));
        }
    }
    if total_rows >= rows || max_tag >= owner_tags {
        return Some(false);
    }

    let f_cnt: usize = folds.iter().map(|p| p.0.len()).sum();
    if f_cnt > f_cap {
        return Some(false);
    }
    let o_cnt: usize = owners.iter().map(|p| p.0.len()).sum();
    if o_cnt > o_cap {
        return Some(false);
    }
    let cg_cnt: usize = colds.iter().map(|p| p.0.len()).sum();
    let cm_cnt: usize = colds.iter().map(|p| p.2.len()).sum();
    if cg_cnt > cold_group_cap || cm_cnt > cold_member_cap {
        return Some(false);
    }

    let need_i = 3 * f_cap
        + 3 * o_cap
        + cold_member_cap
        + cold_group_cap
        + (cold_group_cap + 1)
        + cold_group_cap
        + rows;
    let need_f = 2 * f_cap + o_cap + rows;
    if out_edges.len() < need_i || out_weights.len() < need_f {
        return Some(false);
    }

    out_edges[..need_i].fill(0);
    out_weights[..need_f].fill(0.0);

    let mut deg = vec![0u32; total_rows.max(1)];
    let mut i_off = 0usize;
    let mut f_off = 0usize;

    // 1. Single-level leaf folds (3 int cols [src, tgt, kind], 2 float cols [pos_mod, 1/sqrt(deg[src])])
    {
        let src_off = i_off;
        let tgt_off = i_off + f_cap;
        let knd_off = i_off + 2 * f_cap;
        let pos_off = f_off;
        let deg_off = f_off + f_cap;
        if !folds.is_empty() {
            let mut cur = 0usize;
            for &(s, t, k, p, b) in &folds {
                for idx in 0..s.len() {
                    let sv = s[idx] + b;
                    out_edges[src_off + cur] = sv;
                    out_edges[tgt_off + cur] = t[idx] + b;
                    out_edges[knd_off + cur] = k[idx];
                    out_weights[pos_off + cur] = p[idx];
                    deg[sv as usize] += 1;
                    cur += 1;
                }
            }
            for idx in 0..cur {
                let sv = out_edges[src_off + idx] as usize;
                out_weights[deg_off + idx] = 1.0f32 / (deg[sv] as f32).sqrt();
            }
            for idx in 0..cur {
                deg[out_edges[src_off + idx] as usize] = 0;
            }
        }
        i_off += 3 * f_cap;
        f_off += 2 * f_cap;
    }

    // 2. Typed & directed owner bindings (3 int cols [tag_rows, tag_vals, tag_slots], 1 float col [tag_pos_mod])
    let o_row_off = i_off;
    let o_val_off = i_off + o_cap;
    let o_slot_off = i_off + 2 * o_cap;
    let o_pos_off = f_off;
    out_edges[o_row_off..o_row_off + o_cap].fill((rows - 1) as i32);
    {
        let mut cur = 0usize;
        for &(tr, tv, ts, tp, b) in &owners {
            for idx in 0..tr.len() {
                out_edges[o_row_off + cur] = tr[idx] + b;
                out_edges[o_val_off + cur] = tv[idx];
                out_edges[o_slot_off + cur] = ts[idx];
                out_weights[o_pos_off + cur] = tp[idx];
                cur += 1;
            }
        }
    }
    // 3. Cold-pile pooling groups (5 int cols + 1 float col:
    //    members[cold_member_cap], pile_ids[cold_group_cap], kv_starts[cold_group_cap + 1],
    //    cold_dec_ids[cold_group_cap], hot_dec_ids[rows], hot_weights[rows])
    i_off += 3 * o_cap;
    f_off += o_cap;
    let c_mem_off = i_off;
    let c_pile_off = c_mem_off + cold_member_cap;
    let c_start_off = c_pile_off + cold_group_cap;
    let c_dec_off = c_start_off + (cold_group_cap + 1);
    let c_hot_dec_off = c_dec_off + cold_group_cap;
    let c_hot_w_off = f_off;
    let sink = cold_group_cap as i32;
    out_edges[c_dec_off..c_dec_off + cold_group_cap].fill(sink);
    out_edges[c_hot_dec_off..c_hot_dec_off + rows].fill(sink);
    let mut mem_cur = 0usize;
    let mut grp_cur = 0usize;
    out_edges[c_start_off] = 0;
    for (c_dec, &(piles, glens, members, hot_rows, b)) in colds.iter().enumerate() {
        for &m in members {
            out_edges[c_mem_off + mem_cur] = m + b;
            mem_cur += 1;
        }
        for (&p, &gl) in piles.iter().zip(glens) {
            out_edges[c_pile_off + grp_cur] = p;
            out_edges[c_dec_off + grp_cur] = c_dec as i32;
            let prev = out_edges[c_start_off + grp_cur];
            out_edges[c_start_off + grp_cur + 1] = prev + gl;
            grp_cur += 1;
        }
        if !hot_rows.is_empty() {
            let w = 1.0f32 / (hot_rows.len() as f32);
            for &r in hot_rows {
                let idx = (b + r) as usize;
                out_edges[c_hot_dec_off + idx] = c_dec as i32;
                out_weights[c_hot_w_off + idx] = w;
            }
        }
    }
    let final_mem = mem_cur as i32;
    out_edges[c_start_off + grp_cur + 1..c_start_off + cold_group_cap + 1].fill(final_mem);
    Some(true)
}

pub(crate) struct DirectActionItem<'a> {
    pub operations: &'a [i32],
    pub kinds: super::routes::ActionKinds<'a>,
    pub key_start: i64,
    pub key_stop: i64,
    pub out_start: i64,
    pub out_stop: i64,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_static_actions_direct_into(
    items: &[DirectActionItem<'_>],
    entity_offset: i64,
    uniforms: &[f32],
    batch: usize,
    action_cap: usize,
    operand_cap: usize,
    out_pairs: &mut [i32],
    out_arguments: &mut [i32],
    out_starts: &mut [i32],
    out_draws: &mut [f32],
) -> Result<bool, &'static str> {
    let count = items.len();
    if count > batch
        || uniforms.len() < count
        || out_pairs.len() < action_cap * 4
        || out_arguments.len() < operand_cap * 3
        || out_starts.len() < batch + 1
        || out_draws.len() < batch
    {
        return Ok(false);
    }

    let mut total_actions = 0usize;
    let mut total_operands = 0usize;
    for item in items {
        let n_ops = item.operations.len();
        total_actions += n_ops;
        for (kind, &(owners, roles, values)) in item.kinds.iter().enumerate() {
            if owners.len() != roles.len() || owners.len() != values.len() {
                return Err("Mismatched action operand column lengths");
            }
            total_operands += owners.len();
            for &o in owners {
                if o < 0 || o as usize >= n_ops {
                    return Err("Row reference outside local span");
                }
            }
            match kind {
                0 => {
                    let start = item.out_start + entity_offset;
                    let stop = item.out_stop;
                    for &v in values {
                        let Some(g) = start.checked_add(i64::from(v)) else {
                            return Err("Row reference outside local span");
                        };
                        if start < 0 || v < 0 || g >= stop {
                            return Err("Row reference outside local span");
                        }
                    }
                }
                1 => {
                    let start = item.key_start;
                    let stop = item.key_stop;
                    for &v in values {
                        let Some(g) = start.checked_add(i64::from(v)) else {
                            return Err("Row reference outside local span");
                        };
                        if start < 0 || v < 0 || g >= stop {
                            return Err("Row reference outside local span");
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if total_actions + batch - count > action_cap || total_operands > operand_cap {
        return Ok(false);
    }

    out_pairs[..action_cap * 4].fill(0);
    out_arguments[..operand_cap * 3].fill(0);
    out_draws[..batch].fill(0.0);

    out_starts[0] = 0;
    let mut action_base = 0usize;
    let mut op_cursor = 0usize;
    let mut local_cursor = Vec::new();

    for (i, item) in items.iter().enumerate() {
        let n_ops = item.operations.len();
        out_draws[i] = uniforms[i];
        for (a, &op) in item.operations.iter().enumerate() {
            let base = (action_base + a) * 4;
            out_pairs[base] = op;
            out_pairs[base + 1] = item.out_start as i32;
        }
        for &(owners, _, _) in &item.kinds {
            for &o in owners {
                out_pairs[(action_base + o as usize) * 4 + 3] += 1;
            }
        }
        local_cursor.clear();
        local_cursor.resize(n_ops, 0);
        for (a, slot) in local_cursor.iter_mut().enumerate() {
            let base = (action_base + a) * 4;
            let cnt = out_pairs[base + 3] as usize;
            out_pairs[base + 2] = op_cursor as i32;
            *slot = op_cursor;
            op_cursor += cnt;
            out_pairs[base + 3] = op_cursor as i32;
        }
        for (kind, &(owners, roles, values)) in item.kinds.iter().enumerate() {
            let kind_i32 = kind as i32;
            let shift = match kind {
                0 => item.out_start + entity_offset,
                1 => item.key_start,
                _ => 0,
            };
            for idx in 0..owners.len() {
                let a = owners[idx] as usize;
                let pos = local_cursor[a] * 3;
                local_cursor[a] += 1;
                out_arguments[pos] = kind_i32;
                out_arguments[pos + 1] = roles[idx];
                out_arguments[pos + 2] = (i64::from(values[idx]) + shift) as i32;
            }
        }
        action_base += n_ops;
        out_starts[i + 1] = action_base as i32;
    }

    for (j, dst) in out_starts[count + 1..batch + 1].iter_mut().enumerate() {
        *dst = (total_actions + 1 + j) as i32;
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_static_entities_and_gathers_into(
    parts: &[(&[u32], &[u32], Option<&[f32]>)],
    plan_gather: &[i32],
    output_spans: &[(i32, i32)],
    total_entity_rows: i32,
    static_rows: i32,
    out_indices: &mut [i32],
    out_offsets: &mut [i32],
    out_weights: &mut [f32],
    out_gather: &mut [i32],
    out_visible: &mut [i32],
) -> bool {
    if out_gather.len() < plan_gather.len() {
        return false;
    }

    // Gathers
    out_gather.fill(0);
    let threshold_cold = 1 + total_entity_rows;
    let shift_cold = static_rows - total_entity_rows;
    for (dst, &src) in out_gather[..plan_gather.len()].iter_mut().zip(plan_gather) {
        *dst = if src >= threshold_cold {
            src + shift_cold
        } else {
            src
        };
    }
    out_visible.fill(0);
    let mut cursor = 0usize;
    for &(start, stop) in output_spans {
        let length = (stop - start) as usize;
        if cursor + length > out_visible.len() {
            return false;
        }
        for k in 0..length {
            out_visible[cursor + k] = start + (k as i32);
        }
        cursor += length;
    }

    // Entity CSR
    let Some((row, term)) = pack_csr_into(parts, |v| v as i32, out_offsets, out_indices, out_weights) else {
        return false;
    };
    out_offsets[row..].fill(term as i32);
    true
}

pub(crate) fn scene_gather_vec(
    spans: &[(usize, usize, usize, Option<&[i32]>, usize, usize)],
    slots: usize,
    length: usize,
) -> Result<Vec<i32>, usize> {
    let mut output = vec![0i32; length];
    let mut rest = output.as_mut_slice();
    for (index, &(readout, start, stop, rows, cold_start, cold_count)) in spans.iter().enumerate() {
        let count = match rows {
            Some(r) => r.len(),
            None => stop.saturating_sub(start),
        };
        let Some((part, tail)) = rest.split_at_mut_checked(1 + slots + count + cold_count) else {
            return Err(index + 1);
        };
        rest = tail;
        part[0] = 0;
        for i in 0..slots {
            part[1 + i] = (readout + i) as i32;
        }
        if start > stop {
            return Err(index + 1);
        }
        let span_len = stop - start;
        match rows {
            None => {
                for i in 0..count {
                    part[1 + slots + i] = (start + i) as i32;
                }
            }
            Some(r) => {
                for (i, &local_i32) in r.iter().enumerate() {
                    let local = local_i32 as usize;
                    if local >= span_len {
                        return Err(index + 1);
                    }
                    part[1 + slots + i] = (start + local) as i32;
                }
            }
        }
        for i in 0..cold_count {
            part[1 + slots + count + i] = (cold_start + i) as i32;
        }
    }
    if rest.is_empty() {
        Ok(output)
    } else {
        Err(spans.len() + 1)
    }
}

pub(crate) const CRITIC_KIND_NORMAL: u32 = 1;
pub(crate) const CRITIC_KIND_ELITE: u32 = 2;
pub(crate) const CRITIC_KIND_MOVES: u32 = 3;
pub(crate) const CRITIC_KIND_ROOMS: u32 = 4;
pub(crate) const CRITIC_KIND_EMPTY_DRAW: u32 = 5;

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

fn section_span(frame: &Frame, section: u32) -> (i32, u32) {
    let mut first = 0;
    for &[kind, count] in &frame.sections {
        if kind == section {
            return (first, count);
        }
        first += count as i32;
    }
    (0, 0)
}

fn map_span(frame: &Frame, section: u32) -> (i32, u32) {
    frame.map_span.map_or_else(
        || section_span(frame, section),
        |span| (span.first as i32, span.count),
    )
}

// Column 7 is sorted by kind. Borrow just the requested slice, including
// neither earlier records nor the trailing known-empty draw marker.
fn critic_records(frame: &Frame, kind: u32) -> &[[u32; 4]] {
    let start = frame.critic.partition_point(|r| r[0] < kind);
    let rows = &frame.critic[start..];
    &rows[..rows.partition_point(|r| r[0] == kind)]
}

/// Compute the immutable list of local map node indices that are hidden in `layout`,
/// reachable according to `frame.map_reachable`, and not already covered by an unknown-room preview.
pub(crate) fn compute_hidden_map_locals(frame: &Frame, layout: &Layout, section: u32) -> Vec<u32> {
    if layout.retained.is_none() {
        return Vec::new();
    }
    let (first, count) = map_span(frame, section);
    let first = first as usize;
    let count = count as usize;
    let Some(pos) = layout.positions.get(first..first + count) else {
        return Vec::new();
    };
    let rooms = critic_records(frame, CRITIC_KIND_ROOMS);
    let reachable = frame.map_reachable();
    let mut locals = Vec::new();
    for (local, &p) in pos.iter().enumerate() {
        let local_u32 = local as u32;
        if p < 0
            && reachable.is_none_or(|mask| mask.get(local).copied().unwrap_or(false))
            && !rooms.iter().any(|r| r[1] == local_u32)
        {
            locals.push(local_u32);
        }
    }
    locals
}

#[cfg(test)]
pub(crate) fn critic_hidden_map_count(frame: &Frame, layout: &Layout, section: u32) -> usize {
    compute_hidden_map_locals(frame, layout, section).len()
}

#[derive(Default)]
pub(crate) struct CriticAnchorEntry<'a> {
    moves: &'a [[u32; 4]],
    enemy_off: i32,
    rooms: &'a [[u32; 4]],
    map_off: i32,
    map_len: u32,
    map_version: Option<u64>,
    map_reachable: Option<&'a [bool]>,
    positions: Option<&'a [i32]>,
}

impl<'a> CriticAnchorEntry<'a> {
    pub(crate) fn new(frame: &'a Frame, layout: &'a Layout, enemies: u32, nodes: u32) -> Self {
        let (map_off, map_len) = map_span(frame, nodes);
        let moves = critic_records(frame, CRITIC_KIND_MOVES);
        Self {
            moves,
            enemy_off: if moves.is_empty() { 0 } else { section_span(frame, enemies).0 },
            rooms: critic_records(frame, CRITIC_KIND_ROOMS),
            map_off,
            map_len,
            map_version: frame.map_span.map(|span| span.version),
            map_reachable: frame.map_reachable(),
            positions: layout.retained.as_ref().map(|_| layout.positions.as_slice()),
        }
    }
}

pub(crate) struct CriticAnchorIndices {
    pub(crate) visible_gather: Vec<i32>,
    pub(crate) visible_starts: Vec<i32>,
    pub(crate) enemy_indices: Vec<i32>,
    pub(crate) room_visible_src: Vec<i32>,
    pub(crate) room_order: Vec<i32>,
    pub(crate) hidden_room_count: usize,
    pub(crate) hidden_gather: Vec<i32>,
    pub(crate) hidden_map_counts: Vec<i32>,
    pub(crate) hidden_map_local_rows: Vec<u32>,
    pub(crate) hidden_map_nodes: Vec<(usize, Vec<i32>)>,
}

pub(crate) fn plan_critic_anchors_indices(
    output_spans: &[(i32, i32)],
    entity_offset: i32,
    entries: &[CriticAnchorEntry<'_>],
) -> Result<CriticAnchorIndices, &'static str> {
    if output_spans.len() != entries.len() {
        return Err("Mismatched output_spans and critic anchor entries");
    }
    let n = output_spans.len();
    let mut visible_starts = Vec::with_capacity(n + 1);
    visible_starts.push(0i32);
    let mut total_visible = 0i32;
    for &(start, stop) in output_spans {
        let len = stop - start - entity_offset + 1;
        if len < 1 {
            return Err("Invalid critic output span length");
        }
        total_visible += len;
        visible_starts.push(total_visible);
    }
    let mut visible_gather = Vec::with_capacity(total_visible as usize);
    for (i, &(start, _)) in output_spans.iter().enumerate() {
        let len = visible_starts[i + 1] - visible_starts[i];
        visible_gather.push(start);
        let base = start + entity_offset;
        for k in 0..(len - 1) {
            visible_gather.push(base + k);
        }
    }

    let mut enemy_indices = Vec::new();
    let mut raw_room_sources = Vec::new();
    let mut hidden_rooms = Vec::new();
    let mut hidden_nodes = Vec::new();
    let mut unique_rows = 0;
    // A version identifies one immutable static map in a rollout's frozen
    // vocabulary. Row offsets can move as the preceding sections change.
    let mut sources: HashMap<u64, Vec<i32>> = HashMap::new();
    let mut hidden_map_counts = Vec::with_capacity(n);
    let mut hidden_map_local_rows: Vec<u32> = Vec::new();
    let mut hidden_map_nodes: Vec<(usize, Vec<i32>)> = Vec::new();

    for (i, entry) in entries.iter().enumerate() {
        let base = visible_starts[i] + 1;
        for &[_, row, _, _] in entry.moves {
            let native = entry.enemy_off + row as i32;
            let p = match entry.positions {
                Some(pos) => *pos.get(native as usize).ok_or("Enemy row out of range")?,
                None => native,
            };
            if p < 0 {
                return Err("Missing visible enemy anchor");
            }
            enemy_indices.push(base + p);
        }
        let Some(pos) = entry.positions else {
            raw_room_sources.extend(entry.rooms.iter().map(|r| base + entry.map_off + r[1] as i32));
            hidden_map_counts.push(0);
            continue;
        };
        let mut selected = Vec::new();
        let mut indices = entry.map_version.map(|version| {
            sources.entry(version).or_insert_with(|| vec![-1; entry.map_len as usize])
        });
        let mut source = |local: u32| {
            if let Some(rows) = &mut indices {
                let index = &mut rows[local as usize];
                if *index >= 0 {
                    return *index;
                }
                *index = unique_rows;
            }
            selected.push(entry.map_off + local as i32);
            unique_rows += 1;
            unique_rows - 1
        };
        let start = entry.map_off as usize;
        let map = pos.get(start..start + entry.map_len as usize).ok_or("Map node row out of range")?;
        for &[_, local, _, _] in entry.rooms {
            let p = *map.get(local as usize).ok_or("Map node row out of range")?;
            if p >= 0 {
                raw_room_sources.push(base + p);
            } else {
                raw_room_sources.push(-1);
                hidden_rooms.push(source(local));
            }
        }
        let previous = hidden_nodes.len();
        for (local, &p) in map.iter().enumerate() {
            let local_u32 = local as u32;
            if p < 0
                && entry
                    .map_reachable
                    .is_none_or(|mask| mask.get(local).copied().unwrap_or(false))
                && !entry.rooms.iter().any(|r| r[1] == local_u32)
            {
                hidden_map_local_rows.push(local_u32);
                hidden_nodes.push(source(local_u32));
            }
        }
        if !selected.is_empty() {
            hidden_map_nodes.push((i, selected));
        }
        hidden_map_counts.push((hidden_nodes.len() - previous) as i32);
    }

    let (room_visible_src, room_order) = if hidden_rooms.is_empty() {
        (raw_room_sources, Vec::new())
    } else {
        let vis_count = raw_room_sources.iter().filter(|&&s| s >= 0).count();
        let mut visible = Vec::with_capacity(vis_count);
        let mut order = if vis_count > 0 {
            vec![0i32; raw_room_sources.len()]
        } else {
            Vec::new()
        };
        let mut v_cur = 0i32;
        let mut h_cur = vis_count as i32;
        for (idx, &src) in raw_room_sources.iter().enumerate() {
            if src >= 0 {
                visible.push(src);
                if vis_count > 0 {
                    order[idx] = v_cur;
                    v_cur += 1;
                }
            } else if vis_count > 0 {
                order[idx] = h_cur;
                h_cur += 1;
            }
        }
        (visible, order)
    };

    // Private projections consume hidden room previews before ordinary map
    // nodes. Skip the device gather when encoding already produced that order.
    let hidden_room_count = hidden_rooms.len();
    let hidden_gather = if hidden_room_count + hidden_nodes.len() == unique_rows as usize
        && (hidden_rooms.is_empty() || hidden_nodes.is_empty())
    {
        Vec::new()
    } else if hidden_rooms.is_empty() {
        hidden_nodes
    } else {
        hidden_rooms.extend(hidden_nodes);
        hidden_rooms
    };
    Ok(CriticAnchorIndices {
        visible_gather,
        visible_starts,
        enemy_indices,
        room_visible_src,
        room_order,
        hidden_room_count,
        hidden_gather,
        hidden_map_counts,
        hidden_map_local_rows,
        hidden_map_nodes,
    })
}

pub(crate) struct CriticBatchEntry<'a> {
    pub(crate) frame: &'a Frame,
    pub(crate) layout: &'a Layout,
    pub(crate) hidden_map_locals: &'a [u32],
}

pub(crate) struct PackedCriticBatchData {
    // Anchor fields (matching PackedCriticAnchors)
    pub(crate) visible_gather: Vec<i32>,
    pub(crate) visible_starts: Vec<i32>,
    pub(crate) enemy_indices: Vec<i32>,
    pub(crate) room_visible_src: Vec<i32>,
    pub(crate) room_order: Vec<i32>,
    pub(crate) hidden_room_count: usize,
    pub(crate) hidden_gather: Vec<i32>,
    pub(crate) hidden_map_counts: Vec<i32>,
    pub(crate) hidden_map_local_rows: Vec<u32>,
    // Directly assembled hidden_map CSR (eliminates hidden_map_pairs Python round-trip)
    pub(crate) hidden_map_csr_offsets: Vec<u32>,
    pub(crate) hidden_map_csr_indices: Vec<u32>,
    pub(crate) hidden_map_csr_weights: Vec<f32>,
    pub(crate) hidden_map_csr_row_count: usize,
    // Private batch fields (matching PackedCriticBatch)
    pub(crate) lengths: Vec<i32>,
    pub(crate) starts: Vec<i32>,
    /// Row-major `[n_decisions, 12]` float32 availability + counts matrix.
    pub(crate) availability: Vec<f32>,
    pub(crate) public_slots: Option<Vec<i32>>,
    pub(crate) draw_cards: Option<Vec<u32>>,
    pub(crate) draw_levels: Option<Vec<u32>>,
    pub(crate) draw_positions: Option<Vec<i32>>,
    pub(crate) draw_next_turn: Option<Vec<u8>>,
    pub(crate) encounter_ids: Option<Vec<u32>>,
    pub(crate) encounter_positions: Option<Vec<i32>>,
    pub(crate) enemy_local_rows: Option<Vec<u32>>,
    pub(crate) enemy_moves: Option<Vec<u32>>,
    pub(crate) room_local_rows: Option<Vec<u32>>,
    pub(crate) room_kinds: Option<Vec<u8>>,
    pub(crate) room_event_ids: Option<Vec<u32>>,
    pub(crate) private_slots: Vec<i32>,
    pub(crate) private_kinds: Vec<i32>,
}

/// Single-pass Rust Critic anchor planning + private batch packing + direct hidden-map CSR
/// assembly. Numerically identical to Python `plan_critic_anchors` + `pack_critic_batch`.
pub(crate) fn pack_critic_batch_rust(
    output_spans: &[(i32, i32)],
    entity_offset: i32,
    entries: &[Option<CriticBatchEntry<'_>>],
    enemies_section_id: u32,
    map_nodes_section_id: u32,
) -> Result<PackedCriticBatchData, &'static str> {
    if output_spans.len() != entries.len() {
        return Err("Mismatched output_spans and critic batch entries");
    }
    let n = output_spans.len();
    let mut visible_starts = Vec::with_capacity(n + 1);
    visible_starts.push(0i32);
    let mut total_visible = 0i32;
    for &(start, stop) in output_spans {
        let len = stop - start - entity_offset + 1;
        if len < 1 {
            return Err("Invalid critic output span length");
        }
        total_visible += len;
        visible_starts.push(total_visible);
    }
    let mut visible_gather = Vec::with_capacity(total_visible as usize);
    for (i, &(start, _)) in output_spans.iter().enumerate() {
        let len = visible_starts[i + 1] - visible_starts[i];
        visible_gather.push(start);
        let base = start + entity_offset;
        for k in 0..(len - 1) {
            visible_gather.push(base + k);
        }
    }

    let mut enemy_indices = Vec::new();
    let mut raw_room_sources = Vec::new();
    let mut hidden_rooms = Vec::new();
    let mut hidden_nodes = Vec::new();
    let mut unique_rows = 0i32;
    let mut sources: HashMap<u64, Vec<i32>> = HashMap::new();

    let mut hidden_map_counts = Vec::with_capacity(n);
    let mut hidden_map_local_rows = Vec::new();
    let mut hm_csr_offsets = vec![0u32];
    let mut hm_csr_indices = Vec::<u32>::new();
    let mut hm_csr_weights = Vec::<f32>::new();

    let mut draw_cards = Vec::<u32>::new();
    let mut draw_levels = Vec::<u32>::new();
    let mut draw_positions = Vec::<i32>::new();
    let mut draw_next_turn = Vec::<u8>::new();
    let mut encounter_ids = Vec::<u32>::new();
    let mut encounter_positions = Vec::<i32>::new();
    let mut enemy_local_rows = Vec::<u32>::new();
    let mut enemy_moves = Vec::<u32>::new();
    let mut room_local_rows = Vec::<u32>::new();
    let mut room_kinds = Vec::<u8>::new();
    let mut room_event_ids = Vec::<u32>::new();
    let mut has_room_event_ids = false;

    let mut lengths = Vec::with_capacity(n);
    let mut starts = Vec::with_capacity(n + 1);
    starts.push(0i32);
    let mut availability = vec![0.0f32; n * 12];
    let mut counts = vec![[0i32; 6]; n];
    let mut total_private = 0usize;

    for (i, entry_opt) in entries.iter().enumerate() {
        let pub_len = visible_starts[i + 1] - visible_starts[i];
        let base = visible_starts[i] + 1;
        let Some(entry) = entry_opt else {
            hidden_map_counts.push(0);
            let dec_len = pub_len + 2;
            lengths.push(dec_len);
            starts.push(*starts.last().unwrap() + dec_len);
            continue;
        };
        let critic = &entry.frame.critic;
        let (draw, normal, elite, moves, rooms, known_draw) = if critic.is_empty() {
            (&[][..], &[][..], &[][..], &[][..], &[][..], false)
        } else {
            let b1 = critic.partition_point(|r| r[0] < CRITIC_KIND_NORMAL);
            let b2 = b1 + critic[b1..].partition_point(|r| r[0] < CRITIC_KIND_ELITE);
            let b3 = b2 + critic[b2..].partition_point(|r| r[0] < CRITIC_KIND_MOVES);
            let b4 = b3 + critic[b3..].partition_point(|r| r[0] < CRITIC_KIND_ROOMS);
            let b5 = b4 + critic[b4..].partition_point(|r| r[0] < CRITIC_KIND_EMPTY_DRAW);
            let known_draw = b1 > 0 || (b5 < critic.len() && critic[b5][0] == CRITIC_KIND_EMPTY_DRAW);
            (
                &critic[..b1],
                &critic[b1..b2],
                &critic[b2..b3],
                &critic[b3..b4],
                &critic[b4..b5],
                known_draw,
            )
        };

        for (pos, &[_, card_def, level, next_turn]) in draw.iter().enumerate() {
            draw_cards.push(card_def);
            draw_levels.push(level);
            draw_positions.push(pos as i32);
            draw_next_turn.push(next_turn as u8);
        }
        for (pos, &[_, enc_def, _, _]) in normal.iter().enumerate() {
            encounter_ids.push(enc_def);
            encounter_positions.push(pos as i32);
        }
        for (pos, &[_, enc_def, _, _]) in elite.iter().enumerate() {
            encounter_ids.push(enc_def);
            encounter_positions.push(pos as i32);
        }

        let positions = entry.layout.retained.as_ref().map(|_| entry.layout.positions.as_slice());
        if !moves.is_empty() {
            let enemy_off = section_span(entry.frame, enemies_section_id).0;
            for &[_, row, move_idx, _] in moves {
                let native = enemy_off + row as i32;
                let p = match positions {
                    Some(pos) => *pos.get(native as usize).ok_or("Enemy row out of range")?,
                    None => native,
                };
                if p < 0 {
                    return Err("Missing visible enemy anchor");
                }
                enemy_indices.push(base + p);
                enemy_local_rows.push(row);
                enemy_moves.push(move_idx);
            }
        }

        let (map_off, map_len) = map_span(entry.frame, map_nodes_section_id);
        let hm_count: i32;
        if let Some(pos) = positions {
            let map_version = entry.frame.map_span.map(|span| span.version);
            let mut indices = map_version.map(|version| {
                sources
                    .entry(version)
                    .or_insert_with(|| vec![-1; map_len as usize])
            });
            let frame_rows = &entry.frame.rows;
            let row_limit = frame_rows.offsets.len().saturating_sub(1);
            let mut source = |local: u32| -> Result<i32, &'static str> {
                if let Some(rows) = &mut indices {
                    let slot = rows
                        .get_mut(local as usize)
                        .ok_or("Map node row out of range")?;
                    if *slot >= 0 {
                        return Ok(*slot);
                    }
                    *slot = unique_rows;
                }
                let native = (map_off + local as i32) as usize;
                if native >= row_limit {
                    return Err("Map node row out of range");
                }
                let lo = frame_rows.offsets[native] as usize;
                let hi = frame_rows.offsets[native + 1] as usize;
                hm_csr_indices.extend_from_slice(&frame_rows.indices[lo..hi]);
                hm_csr_weights.extend_from_slice(&frame_rows.weights[lo..hi]);
                hm_csr_offsets.push(hm_csr_indices.len() as u32);
                let out = unique_rows;
                unique_rows += 1;
                Ok(out)
            };
            let start = map_off as usize;
            let map = pos
                .get(start..start + map_len as usize)
                .ok_or("Map node row out of range")?;
            for &[_, local, kind, event_def] in rooms {
                let p = *map.get(local as usize).ok_or("Map node row out of range")?;
                if p >= 0 {
                    raw_room_sources.push(base + p);
                } else {
                    raw_room_sources.push(-1);
                    hidden_rooms.push(source(local)?);
                }
                room_local_rows.push(local);
                room_kinds.push(kind as u8);
                room_event_ids.push(event_def);
                has_room_event_ids |= event_def != 0;
            }
            for &local_u32 in entry.hidden_map_locals {
                hidden_map_local_rows.push(local_u32);
                hidden_nodes.push(source(local_u32)?);
            }
            hm_count = entry.hidden_map_locals.len() as i32;
        } else {
            for &[_, local, kind, event_def] in rooms {
                raw_room_sources.push(base + map_off + local as i32);
                room_local_rows.push(local);
                room_kinds.push(kind as u8);
                room_event_ids.push(event_def);
                has_room_event_ids |= event_def != 0;
            }
            hm_count = 0;
        }
        hidden_map_counts.push(hm_count);

        let c = [
            draw.len() as i32,
            normal.len() as i32,
            elite.len() as i32,
            moves.len() as i32,
            rooms.len() as i32,
            hm_count,
        ];
        counts[i] = c;
        let row_avail = &mut availability[i * 12..(i + 1) * 12];
        row_avail[0] = f32::from(u8::from(known_draw));
        row_avail[1] = f32::from(u8::from(!normal.is_empty()));
        row_avail[2] = f32::from(u8::from(!elite.is_empty()));
        row_avail[3] = f32::from(u8::from(!moves.is_empty()));
        row_avail[4] = f32::from(u8::from(!rooms.is_empty()));
        row_avail[5] = f32::from(u8::from(hm_count > 0));
        for k in 0..6 {
            row_avail[6 + k] = c[k] as f32;
        }
        let priv_sum: i32 = c.iter().sum();
        total_private += priv_sum as usize;
        let dec_len = pub_len + 2 + priv_sum;
        lengths.push(dec_len);
        starts.push(*starts.last().unwrap() + dec_len);
    }

    let public_slots = if total_visible > 0 {
        let mut slots = Vec::with_capacity(total_visible as usize);
        for i in 0..n {
            let first_pub = starts[i] + 2;
            let pub_len = visible_starts[i + 1] - visible_starts[i];
            for k in 0..pub_len {
                slots.push(first_pub + k);
            }
        }
        Some(slots)
    } else {
        None
    };

    let mut kind_starts = vec![[0i32; 6]; n];
    for i in 0..n {
        let mut cur = starts[i] + 2 + (visible_starts[i + 1] - visible_starts[i]);
        for k in 0..6 {
            kind_starts[i][k] = cur;
            cur += counts[i][k];
        }
    }
    let mut private_slots = Vec::with_capacity(total_private);
    let mut private_kinds = Vec::with_capacity(total_private);
    let mut push_kind = |dec: usize, kind: usize| {
        let cnt = counts[dec][kind];
        let s = kind_starts[dec][kind];
        for offset in 0..cnt {
            private_slots.push(s + offset);
            private_kinds.push(kind as i32);
        }
    };
    // Exact group order matching Python `pack_critic_batch`:
    // [0: draw], [1: normal then 2: elite per decision], [3: moves], [4: rooms], [5: hidden_map].
    for i in 0..n {
        push_kind(i, 0);
    }
    for i in 0..n {
        push_kind(i, 1);
        push_kind(i, 2);
    }
    for i in 0..n {
        push_kind(i, 3);
    }
    for i in 0..n {
        push_kind(i, 4);
    }
    for i in 0..n {
        push_kind(i, 5);
    }

    let (room_visible_src, room_order) = if hidden_rooms.is_empty() {
        (raw_room_sources, Vec::new())
    } else {
        let vis_count = raw_room_sources.iter().filter(|&&s| s >= 0).count();
        let mut visible = Vec::with_capacity(vis_count);
        let mut order = if vis_count > 0 {
            vec![0i32; raw_room_sources.len()]
        } else {
            Vec::new()
        };
        let mut v_cur = 0i32;
        let mut h_cur = vis_count as i32;
        for (idx, &src) in raw_room_sources.iter().enumerate() {
            if src >= 0 {
                visible.push(src);
                if vis_count > 0 {
                    order[idx] = v_cur;
                    v_cur += 1;
                }
            } else if vis_count > 0 {
                order[idx] = h_cur;
                h_cur += 1;
            }
        }
        (visible, order)
    };

    let hidden_room_count = hidden_rooms.len();
    let hidden_gather = if hidden_room_count + hidden_nodes.len() == unique_rows as usize
        && (hidden_rooms.is_empty() || hidden_nodes.is_empty())
    {
        Vec::new()
    } else if hidden_rooms.is_empty() {
        hidden_nodes
    } else {
        hidden_rooms.extend(hidden_nodes);
        hidden_rooms
    };

    let hidden_map_csr_row_count = unique_rows as usize;
    if hidden_map_csr_row_count == 0 {
        hm_csr_offsets.clear();
    }

    let has_rooms = !room_local_rows.is_empty();
    Ok(PackedCriticBatchData {
        visible_gather,
        visible_starts,
        enemy_indices,
        room_visible_src,
        room_order,
        hidden_room_count,
        hidden_gather,
        hidden_map_counts,
        hidden_map_local_rows,
        hidden_map_csr_offsets: hm_csr_offsets,
        hidden_map_csr_indices: hm_csr_indices,
        hidden_map_csr_weights: hm_csr_weights,
        hidden_map_csr_row_count,
        lengths,
        starts,
        availability,
        public_slots,
        draw_cards: (!draw_cards.is_empty()).then_some(draw_cards),
        draw_levels: (!draw_levels.is_empty()).then_some(draw_levels),
        draw_positions: (!draw_positions.is_empty()).then_some(draw_positions),
        draw_next_turn: (!draw_next_turn.is_empty()).then_some(draw_next_turn),
        encounter_ids: (!encounter_ids.is_empty()).then_some(encounter_ids),
        encounter_positions: (!encounter_positions.is_empty()).then_some(encounter_positions),
        enemy_local_rows: (!enemy_local_rows.is_empty()).then_some(enemy_local_rows),
        enemy_moves: (!enemy_moves.is_empty()).then_some(enemy_moves),
        room_local_rows: has_rooms.then_some(room_local_rows),
        room_kinds: (!room_kinds.is_empty()).then_some(room_kinds),
        room_event_ids: (has_rooms && has_room_event_ids).then_some(room_event_ids),
        private_slots,
        private_kinds,
    })
}

pub(crate) fn plan_successor_gather_vec(
    specs: &[(i32, i32, &[i32], &[i32])],
    pool_offsets: [i32; 4],
    zero_idx: i32,
    capacity: usize,
) -> Result<Vec<i32>, &'static str> {
    let mut gather = vec![zero_idx; capacity];
    let mut out_cursor = 0usize;
    for &(lo, hi, kinds, locals) in specs {
        if hi < lo || kinds.len() != locals.len() {
            return Err("Invalid successor gather spec");
        }
        let n_base = (hi - lo) as usize;
        if out_cursor + n_base + kinds.len() > capacity {
            return Err("Successor gather capacity exceeded");
        }
        for k in 0..n_base {
            gather[out_cursor + k] = lo + (k as i32);
        }
        out_cursor += n_base;
        for (&kind, &local) in kinds.iter().zip(locals) {
            let k_idx = kind as usize;
            if k_idx >= 4 {
                return Err("Invalid successor extra kind");
            }
            gather[out_cursor] = pool_offsets[k_idx] + local;
            out_cursor += 1;
        }
    }
    Ok(gather)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_capacity_matches_python_buckets() {
        let cases = [
            (0, 0),
            (1, 32),
            (20, 32),
            (32, 32),
            (33, 64),
            (64, 64),
            (200, 256),
            (300, 384),
            (512, 512),
            (513, 576),
            (1025, 1152),
        ];
        for (rows, expected) in cases {
            assert_eq!(scene_capacity(rows), expected, "rows={rows}");
        }
    }

    #[test]
    fn scene_gather_vec_basic() {
        let custom = [2i32, 0];
        let out = scene_gather_vec(&[(1, 5, 8, None, 11, 0), (3, 8, 11, Some(&custom), 11, 2)], 2, 13).unwrap();
        assert_eq!(out, vec![0, 1, 2, 5, 6, 7, 0, 3, 4, 10, 8, 11, 12]);
    }

    #[test]
    fn plan_critic_anchors_and_successor_gather_basic() {
        let pos = [0, 1, -1, 2, -1];
        let out = plan_critic_anchors_indices(
            &[(0, 6)],
            3,
            &[CriticAnchorEntry {
                moves: &[[CRITIC_KIND_MOVES, 0, 1, 0]],
                enemy_off: 1,
                rooms: &[[CRITIC_KIND_ROOMS, 0, 1, 0], [CRITIC_KIND_ROOMS, 1, 2, 0]],
                map_off: 2,
                map_len: 3,
                map_version: Some(1),
                map_reachable: None,
                positions: Some(&pos),
            }],
        )
        .unwrap();
        assert_eq!(out.visible_starts, vec![0, 4]);
        assert_eq!(out.visible_gather, vec![0, 3, 4, 5]);
        assert_eq!(out.enemy_indices, vec![2]);
        assert_eq!(out.room_visible_src, vec![3]);
        assert_eq!(out.room_order, vec![1, 0]);
        assert_eq!(out.hidden_room_count, 1);
        assert_eq!(out.hidden_gather, vec![0, 1]);
        assert_eq!(out.hidden_map_counts, vec![1]);
        assert_eq!(out.hidden_map_local_rows, vec![2]);
        assert_eq!(out.hidden_map_nodes, vec![(0, vec![2, 4])]);

        let g = plan_successor_gather_vec(&[(0, 3, &[1, 2], &[0, 1])], [0, 10, 20, 30], 99, 6).unwrap();
        assert_eq!(g, vec![0, 1, 2, 10, 21, 99]);
    }

    #[test]
    fn hidden_map_prunes_unreachable_nodes_in_both_count_and_anchors() {
        // Map has 4 nodes at rows 1..5: local 0 is visible (pos 1), local 1 is hidden & unreachable,
        // local 2 is hidden & reachable, local 3 is hidden & reachable with a room preview.
        let pos = [0, 1, -1, -1, -1];
        let reachable = [false, false, true, true];
        let mut frame = Frame::default();
        frame.sections = vec![[0, 1], [3, 4]];
        frame.critic = vec![[CRITIC_KIND_ROOMS, 3, 1, 0]];
        frame.map_reachable = Some(std::sync::Arc::new(reachable.to_vec()));
        let layout = Layout {
            positions: pos.to_vec(),
            actor_inputs: None,
            retained: Some(vec![0, 1]),
            actions: Vec::new(),
            graph: Default::default(),
            fold_ids: Vec::new(),
            cold_pool_slots: 0,
        };
        assert_eq!(critic_hidden_map_count(&frame, &layout, 3), 1);
        let out = plan_critic_anchors_indices(
            &[(0, 4)],
            1,
            &[CriticAnchorEntry::new(&frame, &layout, 2, 3)],
        )
        .unwrap();
        assert_eq!(out.hidden_map_counts, vec![1]);
        assert_eq!(out.hidden_map_local_rows, vec![2]);
        assert_eq!(out.hidden_room_count, 1);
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
        // Group 0: items 2 (len 3) + 0 (len 2) => 5 tokens, expert 1
        // Group 1: item 3 (len 2) => 2 tokens, expert 3
        // Group 2: item 1 (len 2) => 2 tokens, expert 0, tail (3 tokens) => group 2
        assert_eq!(out_groups, vec![0, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 2]);
        assert_eq!(out_experts, vec![1, 3, 0, 0]);
    }

    #[test]
    fn pack_critic_batch_rust_matches_anchors_private_slots_and_direct_csr() {
        use crate::training::frame::MapSpan;
        use crate::training::rows::Rows;

        // Frame 0: 5 entity rows: 0=player, 1=enemy0, 2=map0(hidden,room), 3=map1(visible,room), 4=map2(hidden,reachable)
        let mut f0 = Frame::default();
        f0.rows = Rows {
            offsets: vec![0, 1, 2, 4, 5, 8],
            indices: vec![10, 20, 30, 31, 40, 50, 51, 52],
            weights: vec![1.0, 1.0, 2.0, 3.0, 1.0, 4.0, 5.0, 6.0],
        };
        f0.sections = vec![[0, 1], [2, 1], [3, 3]];
        f0.map_span = Some(MapSpan {
            version: 77,
            first: 2,
            count: 3,
        });
        f0.map_reachable = Some(std::sync::Arc::new(vec![true, true, true]));
        f0.critic = vec![
            [0, 100, 1, 1],                  // draw 0 (next_turn = 1)
            [0, 101, 0, 0],                  // draw 1 (next_turn = 0)
            [CRITIC_KIND_NORMAL, 200, 0, 0], // normal 0
            [CRITIC_KIND_ELITE, 300, 0, 0],  // elite 0
            [CRITIC_KIND_MOVES, 0, 42, 0],   // enemy move 0
            [CRITIC_KIND_ROOMS, 0, 1, 900],  // hidden room preview with event_def=900
            [CRITIC_KIND_ROOMS, 1, 4, 0],    // visible room preview (shop)
        ];
        let l0 = Layout {
            positions: vec![0, 1, -1, 2, -1],
            actor_inputs: None,
            retained: Some(vec![0, 1, 3]),
            actions: Vec::new(),
            graph: Default::default(),
            fold_ids: Vec::new(),
            cold_pool_slots: 0,
        };
        let hm0 = compute_hidden_map_locals(&f0, &l0, 3);
        assert_eq!(hm0, vec![2]);

        // Frame 1: EmptyDraw marker + same map_version 77 sharing hidden map node 2 (deduped in CSR!)
        let mut f1 = Frame::default();
        f1.rows = Rows {
            offsets: f0.rows.offsets.clone(),
            indices: f0.rows.indices.clone(),
            weights: f0.rows.weights.clone(),
        };
        f1.sections = vec![[0, 1], [2, 1], [3, 3]];
        f1.map_span = Some(MapSpan {
            version: 77,
            first: 2,
            count: 3,
        });
        f1.map_reachable = Some(std::sync::Arc::new(vec![false, false, true]));
        f1.critic = vec![[CRITIC_KIND_EMPTY_DRAW, 0, 0, 0]];
        let l1 = Layout {
            positions: vec![0, 1, -1, -1, -1],
            actor_inputs: None,
            retained: Some(vec![0, 1]),
            actions: Vec::new(),
            graph: Default::default(),
            fold_ids: Vec::new(),
            cold_pool_slots: 0,
        };
        let hm1 = compute_hidden_map_locals(&f1, &l1, 3);
        assert_eq!(hm1, vec![2]);

        let spans = [(0i32, 6), (6, 11), (11, 15)];
        let packed = pack_critic_batch_rust(
            &spans,
            3,
            &[
                Some(CriticBatchEntry {
                    frame: &f0,
                    layout: &l0,
                    hidden_map_locals: &hm0,
                }),
                Some(CriticBatchEntry {
                    frame: &f1,
                    layout: &l1,
                    hidden_map_locals: &hm1,
                }),
                None,
            ],
            2,
            3,
        )
        .unwrap();

        // Cross-check anchors against `plan_critic_anchors_indices`.
        let ref_anchors = plan_critic_anchors_indices(
            &spans,
            3,
            &[
                CriticAnchorEntry::new(&f0, &l0, 2, 3),
                CriticAnchorEntry::new(&f1, &l1, 2, 3),
                CriticAnchorEntry::default(),
            ],
        )
        .unwrap();
        assert_eq!(packed.visible_gather, ref_anchors.visible_gather);
        assert_eq!(packed.visible_starts, ref_anchors.visible_starts);
        assert_eq!(packed.enemy_indices, ref_anchors.enemy_indices);
        assert_eq!(packed.room_visible_src, ref_anchors.room_visible_src);
        assert_eq!(packed.room_order, ref_anchors.room_order);
        assert_eq!(packed.hidden_room_count, ref_anchors.hidden_room_count);
        assert_eq!(packed.hidden_gather, ref_anchors.hidden_gather);
        assert_eq!(packed.hidden_map_counts, ref_anchors.hidden_map_counts);
        assert_eq!(packed.hidden_map_local_rows, ref_anchors.hidden_map_local_rows);

        // Direct hidden-map CSR: unique rows are f0 row 2 (local 0, hidden room) and row 4 (local 2, hidden map).
        // Frame 1's local 2 is deduplicated under map_version 77!
        assert_eq!(packed.hidden_map_csr_row_count, 2);
        assert_eq!(packed.hidden_map_csr_offsets, vec![0, 2, 5]);
        assert_eq!(packed.hidden_map_csr_indices, vec![30, 31, 50, 51, 52]);
        assert_eq!(packed.hidden_map_csr_weights, vec![2.0, 3.0, 4.0, 5.0, 6.0]);

        // Verify lengths, starts, availability, public_slots, private_slots & private_kinds.
        // pub_lens = [4, 3, 2], priv_counts = [[2,1,1,1,2,1]=8, [0,0,0,0,0,1]=1, [0,0,0,0,0,0]=0]
        assert_eq!(packed.lengths, vec![14, 6, 4]);
        assert_eq!(packed.starts, vec![0, 14, 20, 24]);
        // Availability row 0: all 6 present, counts [2,1,1,1,2,1]
        assert_eq!(
            &packed.availability[0..12],
            &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0, 1.0]
        );
        // Availability row 1: EmptyDraw => has_draw=1.0, n_draw=0.0; has_hm=1.0, n_hm=1.0
        assert_eq!(
            &packed.availability[12..24],
            &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        );
        // Availability row 2: None entry => all zeros
        assert_eq!(&packed.availability[24..36], &[0.0; 12]);

        assert_eq!(packed.public_slots, Some(vec![2, 3, 4, 5, 16, 17, 18, 22, 23]));
        assert_eq!(packed.draw_cards, Some(vec![100, 101]));
        assert_eq!(packed.draw_levels, Some(vec![1, 0]));
        assert_eq!(packed.draw_positions, Some(vec![0, 1]));
        assert_eq!(packed.draw_next_turn, Some(vec![1, 0]));
        assert_eq!(packed.encounter_ids, Some(vec![200, 300]));
        assert_eq!(packed.encounter_positions, Some(vec![0, 0]));
        assert_eq!(packed.enemy_local_rows, Some(vec![0]));
        assert_eq!(packed.enemy_moves, Some(vec![42]));
        assert_eq!(packed.room_local_rows, Some(vec![0, 1]));
        assert_eq!(packed.room_kinds, Some(vec![1, 4]));
        assert_eq!(packed.room_event_ids, Some(vec![900, 0]));
        // Decision 0 private starts at 6: draw[6,7], normal[8], elite[9], move[10], rooms[11,12], hm[13]
        // Decision 1 private starts at 19: hm[19]
        assert_eq!(packed.private_slots, vec![6, 7, 8, 9, 10, 11, 12, 13, 19]);
        assert_eq!(packed.private_kinds, vec![0, 0, 1, 2, 3, 4, 4, 5, 5]);
    }
}
