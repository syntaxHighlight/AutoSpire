//! Zero-copy direct-to-pinned-host `TableBatch` assembler matching `main/play/wire.py:unpack`
//! tensor-for-tensor without `wire.pack`, `wire.unpack`, Pipe IPC, or Python NumPy staging.

use crate::enc::fields::{EncodedRow, NUMBER_WIDTH};
use crate::enc::programs::EncodedEffect;
use crate::enc::representation::RustObservation;
use crate::enc::vocab::EncAssets;
use crate::pool::table_alloc::{GlobalTables, ProgKey};
use ahash::{AHashMap, AHashSet};
use serde_json::{json, Value};
use std::sync::Arc;

const BUCKETS: usize = 12;

#[inline]
fn next_pow2_bucket(n_nodes: usize) -> usize {
    if n_nodes <= 1 {
        0
    } else {
        (usize::BITS - (n_nodes - 1).leading_zeros()) as usize
    }
}

pub struct DecisionInput<'a> {
    pub obs: &'a RustObservation,
    pub legal_mask: &'a [bool],
    pub temperature: f32,
    pub with_value: bool,
    pub is_boundary: bool,
    pub priv_rows: &'a [[i32; 4]],
}

pub struct SlabWriters {
    pub i64_ptr: *mut i64,
    pub i64_cap: usize,
    pub i64_pos: usize,
    pub i32_ptr: *mut i32,
    pub i32_cap: usize,
    pub i32_pos: usize,
    pub f32_ptr: *mut f32,
    pub f32_cap: usize,
    pub f32_pos: usize,
    pub u8_ptr: *mut u8,
    pub u8_cap: usize,
    pub u8_pos: usize,
}

pub struct SlabSlice {
    pub start: usize,
    pub end: usize,
    pub shape: Vec<usize>,
}

impl SlabSlice {
    fn to_json(&self) -> Value {
        json!([self.start, self.end, self.shape])
    }
}

impl SlabWriters {
    fn alloc_i64(&mut self, n: usize, shape: Vec<usize>) -> Option<(usize, SlabSlice)> {
        let start = self.i64_pos;
        let end = start + n;
        self.i64_pos = end;
        if end > self.i64_cap {
            return None;
        }
        Some((start, SlabSlice { start, end, shape }))
    }

    fn alloc_i32(&mut self, n: usize, shape: Vec<usize>) -> Option<(usize, SlabSlice)> {
        let start = self.i32_pos;
        let end = start + n;
        self.i32_pos = end;
        if end > self.i32_cap {
            return None;
        }
        Some((start, SlabSlice { start, end, shape }))
    }

    fn alloc_f32(&mut self, n: usize, shape: Vec<usize>) -> Option<(usize, SlabSlice)> {
        let start = self.f32_pos;
        let end = start + n;
        self.f32_pos = end;
        if end > self.f32_cap {
            return None;
        }
        Some((start, SlabSlice { start, end, shape }))
    }

    fn alloc_u8(&mut self, n: usize, shape: Vec<usize>) -> Option<(usize, SlabSlice)> {
        let start = self.u8_pos;
        let end = start + n;
        self.u8_pos = end;
        if end > self.u8_cap {
            return None;
        }
        Some((start, SlabSlice { start, end, shape }))
    }
}

pub enum PackOutcome {
    Ready(Value),
    NeedResize {
        need_i64: usize,
        need_i32: usize,
        need_f32: usize,
        need_u8: usize,
    },
}

struct ProgItem<'a> {
    encoded: &'a Arc<EncodedEffect>,
    /// `(node_idx, batch_flat_tok_idx, binding_role_field_id)`
    bindings: Vec<(usize, usize, i16)>,
    bucket: usize,
}

fn write_fields_into(
    slabs: &mut SlabWriters,
    rows: &[&EncodedRow],
    width: usize,
) -> Option<(SlabSlice, SlabSlice, SlabSlice, SlabSlice)> {
    let n = rows.len();
    let cells = n * width;
    let (s_ids, h_ids) = slabs.alloc_i64(cells, vec![n, width])?;
    let (s_kinds, h_kinds) = slabs.alloc_i64(cells, vec![n, width])?;
    let (s_nums, h_nums) = slabs.alloc_f32(cells * NUMBER_WIDTH, vec![n, width, NUMBER_WIDTH])?;
    let (s_mask, h_mask) = slabs.alloc_u8(cells, vec![n, width])?;

    unsafe {
        if cells > 0 {
            let p_ids = slabs.i64_ptr.add(s_ids);
            let p_kinds = slabs.i64_ptr.add(s_kinds);
            let p_nums = slabs.f32_ptr.add(s_nums);
            let p_mask = slabs.u8_ptr.add(s_mask);
            std::ptr::write_bytes(p_ids, 0, cells);
            std::ptr::write_bytes(p_kinds, 0, cells);
            std::ptr::write_bytes(p_nums, 0, cells * NUMBER_WIDTH);
            std::ptr::write_bytes(p_mask, 0, cells);

            for (ri, r) in rows.iter().enumerate() {
                let row_off = ri * width;
                let len = r.ids.len();
                for j in 0..len {
                    *p_ids.add(row_off + j) = r.ids[j] as i64;
                    *p_kinds.add(row_off + j) = r.kinds[j] as i64;
                    let num_off = (row_off + j) * NUMBER_WIDTH;
                    std::ptr::copy_nonoverlapping(
                        r.numbers[j].as_ptr(),
                        p_nums.add(num_off),
                        NUMBER_WIDTH,
                    );
                    *p_mask.add(row_off + j) = 1u8;
                }
            }
        }
    }
    Some((h_ids, h_kinds, h_nums, h_mask))
}

/// Assemble a batch of `B` decisions directly into caller-owned pinned host slabs.
///
/// NOTE: Only mutates `tables` AFTER verifying the slabs are large enough (two-pass size check
/// or dry sizing) so `NeedResize` can be cleanly retried on the exact same batch!
pub fn assemble_batch_into_slabs(
    assets: &EncAssets,
    tables: &mut GlobalTables,
    items_in: &[DecisionInput<'_>],
    slabs: &mut SlabWriters,
    batch_id: u64,
) -> PackOutcome {
    let b = items_in.len();
    let single_stack = assets.single_stack;

    // 1. Collect flat token stream across the batch
    let mut offsets: Vec<usize> = Vec::with_capacity(b);
    let mut lengths: Vec<i64> = Vec::with_capacity(b);
    let mut cap_max: usize = 0;
    let mut total_tokens: usize = 0;
    let mut max_act: usize = 0;
    let mut in_combat_vec: Vec<u8> = Vec::with_capacity(b);
    let mut all_combat = true;
    let mut any_combat = false;
    let mut unit_temp = true;
    let mut any_value = false;
    let mut priv_w: usize = 0;
    let mut decision_rows: usize = 0;

    for d in items_in {
        offsets.push(total_tokens);
        let nt = d.obs.encoded_tokens.len();
        lengths.push(nt as i64);
        total_tokens += nt;
        cap_max = cap_max.max(d.obs.capacity_tokens());
        max_act = max_act.max(d.obs.action_indices.len()).max(d.legal_mask.len());
        let ic = d.obs.in_combat;
        in_combat_vec.push(u8::from(ic));
        all_combat &= ic;
        any_combat |= ic;
        if !d.is_boundary {
            decision_rows += 1;
        }
        if d.temperature != 1.0 {
            unit_temp = false;
        }
        if d.with_value {
            any_value = true;
            priv_w = priv_w.max(d.priv_rows.len());
        }
    }

    let mut all_tok_rows: Vec<&EncodedRow> = Vec::with_capacity(total_tokens);
    let mut all_tok_digests: Vec<[u8; 16]> = Vec::with_capacity(total_tokens);
    let mut all_tok_rslots: Vec<i32> = Vec::with_capacity(total_tokens);
    for d in items_in {
        for r in &d.obs.encoded_tokens {
            all_tok_rows.push(r);
            all_tok_digests.push(r.digest);
            all_tok_rslots.push(r.route_slot);
        }
    }

    // 2. Collect batch-local unique program items with zero-alloc fast path for unbound programs (99.9%)!
    let mut prog_items: Vec<ProgItem<'_>> = Vec::with_capacity(256);
    let mut unbound_prog_map: AHashMap<[u8; 16], usize> = AHashMap::with_capacity(256);
    let mut bound_prog_map: AHashMap<([u8; 16], Vec<(usize, usize, i16)>), usize> = AHashMap::new();
    let mut token_prog_local: Vec<usize> = Vec::with_capacity(total_tokens);
    let mut route_prog_locals: AHashSet<usize> = AHashSet::new();

    for (di, d) in items_in.iter().enumerate() {
        let base = offsets[di];
        let has_binds = !d.obs.encoded_bindings.is_empty();
        let mut bi_pos = 0usize;
        let bslice = &d.obs.encoded_bindings;
        for (ti, eeff) in d.obs.encoded_effects.iter().enumerate() {
            let pid = if !has_binds || bi_pos >= bslice.len() || (bslice[bi_pos][0] as usize) != ti {
                // Fast unbound path: zero Vec allocation!
                if let Some(&id) = unbound_prog_map.get(&eeff.digest) {
                    id
                } else {
                    let id = prog_items.len();
                    let bkt = next_pow2_bucket(eeff.nodes.len()).min(BUCKETS - 1);
                    prog_items.push(ProgItem {
                        encoded: eeff,
                        bindings: Vec::new(),
                        bucket: bkt,
                    });
                    unbound_prog_map.insert(eeff.digest, id);
                    id
                }
            } else {
                let mut bnds: Vec<(usize, usize, i16)> = Vec::new();
                while bi_pos < bslice.len() && (bslice[bi_pos][0] as usize) == ti {
                    let b = bslice[bi_pos];
                    bnds.push((b[1] as usize, base + b[2] as usize, b[3] as i16));
                    bi_pos += 1;
                }
                let lkey = (eeff.digest, bnds.clone());
                if let Some(&id) = bound_prog_map.get(&lkey) {
                    id
                } else {
                    let id = prog_items.len();
                    let bkt = next_pow2_bucket(eeff.nodes.len()).min(BUCKETS - 1);
                    prog_items.push(ProgItem {
                        encoded: eeff,
                        bindings: bnds,
                        bucket: bkt,
                    });
                    bound_prog_map.insert(lkey, id);
                    id
                }
            };
            if d.obs.encoded_tokens[ti].route_slot != 0 {
                route_prog_locals.insert(pid);
            }
            token_prog_local.push(pid);
        }
    }

    // 3. Build ProgKeys for GlobalTables placement (matching wire.py:444-458)
    let prog_keys: Vec<ProgKey> = prog_items
        .iter()
        .enumerate()
        .map(|(slot_i, pi)| {
            if !pi.bindings.is_empty() {
                let bk = pi
                    .bindings
                    .iter()
                    .map(|&(node, src_flat, role)| (node, all_tok_digests[src_flat], role))
                    .collect();
                ProgKey::Bound(pi.encoded.digest, bk)
            } else if route_prog_locals.contains(&slot_i) {
                ProgKey::Route(pi.encoded.digest)
            } else {
                ProgKey::Unbound(pi.encoded.digest)
            }
        })
        .collect();

    // 4. Collect relations and reference edges directly from pre-encoded `[q, k, rel_id, ref_fid]` (ZERO hashing!)
    let total_edges: usize = items_in.iter().map(|d| d.obs.encoded_edges.len()).sum();
    let mut relations: Vec<[i64; 4]> = Vec::with_capacity(total_edges);
    let mut refs: Vec<(i64, i64, i64)> = Vec::with_capacity(total_edges / 2);
    for (di, d) in items_in.iter().enumerate() {
        let base = offsets[di] as i64;
        let di64 = di as i64;
        for &[q, k, rel_id, ref_fid] in &d.obs.encoded_edges {
            relations.push([di64, q as i64, k as i64, rel_id as i64]);
            if ref_fid >= 0 {
                refs.push((base + q as i64, base + k as i64, ref_fid as i64));
            }
        }
    }
    if single_stack && !refs.is_empty() {
        refs.sort_by_key(|r| r.0);
    }

    // 5. Conservative worst-case slab capacity check BEFORE mutating `tables`!
    let max_tok_w = items_in.iter().map(|d| d.obs.max_tok_w).max().unwrap_or(0);
    let max_prog_node_w = prog_items
        .iter()
        .flat_map(|p| p.encoded.nodes.iter())
        .map(|r| r.ids.len())
        .max()
        .unwrap_or(0);
    let est_w = max_tok_w.max(max_prog_node_w).max(1);
    let est_prog_nodes: usize = prog_items.iter().map(|p| p.encoded.nodes.len()).sum();
    let est_prog_edges: usize = prog_items.iter().map(|p| p.encoded.edges.len()).sum();
    let est_prog_binds: usize = prog_items.iter().map(|p| p.bindings.len()).sum();

    let worst_i64 = 2 * (total_tokens + est_prog_nodes) * est_w
        + b
        + 3 * refs.len()
        + 2 * total_tokens
        + total_tokens
        + 4 * relations.len()
        + b * max_act
        + 2 * prog_items.len()
        + 4 * est_prog_edges
        + 3 * est_prog_binds
        + est_prog_nodes
        + total_tokens
        + 1024;
    let worst_f32 = (total_tokens + est_prog_nodes) * est_w * NUMBER_WIDTH + b + 256;
    let worst_u8 = (total_tokens + est_prog_nodes) * est_w + b + b * max_act + 256;
    let worst_i32 = b * priv_w * 4 + 256;

    if worst_i64 > slabs.i64_cap
        || worst_i32 > slabs.i32_cap
        || worst_f32 > slabs.f32_cap
        || worst_u8 > slabs.u8_cap
    {
        return PackOutcome::NeedResize {
            need_i64: worst_i64,
            need_i32: worst_i32,
            need_f32: worst_f32,
            need_u8: worst_u8,
        };
    }

    // 6. Place tokens & programs into GlobalTables (now guaranteed slabs cannot overflow!)
    let (token_rows, new_tok_items) = tables.place_tokens_fast(&all_tok_digests, &all_tok_rslots);
    let (program_rows, new_programs) = tables.place_programs(&prog_keys);

    let mut new_tok_ptrs: Vec<&EncodedRow> = Vec::with_capacity(new_tok_items.len());
    let mut new_tok_rows_out: Vec<i64> = Vec::with_capacity(new_tok_items.len());
    for (i, r) in new_tok_items {
        new_tok_ptrs.push(all_tok_rows[i]);
        new_tok_rows_out.push(r);
    }

    let token_programs_out: Vec<i64> = token_prog_local
        .iter()
        .map(|&l| program_rows[l])
        .collect();

    // Host route counts for every token in the batch (mirrors `tables.host_counts[token_rows]`)
    let host_route_slots: Vec<i64> = token_rows
        .iter()
        .map(|&r| tables.token_route_slots[r as usize])
        .collect();
    let mut wanted_routes: AHashSet<i64> = AHashSet::new();
    if single_stack {
        for (&rs, &tp) in host_route_slots.iter().zip(token_programs_out.iter()) {
            if rs != 0 {
                wanted_routes.insert(tp);
            }
        }
    }
    let host_route_referenced = single_stack
        && refs
            .iter()
            .any(|&(_, src, _)| host_route_slots[src as usize] != 0);

    // 7. Group newly-unseen programs into single_stack bucket groups: (0,), (1..7), (7..12)
    let group_defs: &[&[usize]] = if single_stack {
        &[&[0], &[1, 2, 3, 4, 5, 6], &[7, 8, 9, 10, 11]]
    } else {
        &[&[0, 1, 2, 3, 4, 5, 6], &[7, 8, 9, 10, 11]]
    };

    // Bucket -> list of local prog_items indices that are NEW
    let mut by_bucket: [Vec<usize>; BUCKETS] = Default::default();
    for (slot_i, &is_new) in new_programs.iter().enumerate() {
        if is_new {
            by_bucket[prog_items[slot_i].bucket].push(slot_i);
        }
    }

    let mut active_groups: Vec<(usize, Vec<usize>, usize)> = Vec::new();
    for &buckets in group_defs {
        let mut present_buckets = Vec::new();
        let mut members = Vec::new();
        let mut grp_w = 0usize;
        for &bkt in buckets {
            if !by_bucket[bkt].is_empty() {
                present_buckets.push(bkt);
                for &slot_i in &by_bucket[bkt] {
                    for nr in &prog_items[slot_i].encoded.nodes {
                        grp_w = grp_w.max(nr.ids.len());
                    }
                    members.push(slot_i);
                }
            }
        }
        if !present_buckets.is_empty() {
            let max_b = *present_buckets.last().unwrap();
            let length = 1usize << max_b;
            active_groups.push((length, members, grp_w));
        }
    }

    let mut tok_w = new_tok_ptrs.iter().map(|r| r.ids.len()).max().unwrap_or(0);
    let common_w = if single_stack && !new_tok_ptrs.is_empty() && !active_groups.is_empty() {
        let cw = active_groups
            .iter()
            .map(|g| g.2)
            .fold(tok_w, usize::max);
        tok_w = cw;
        Some(cw)
    } else {
        None
    };

    // 8. Write all tensors directly into pinned host slabs!
    let (h_tok_ids, h_tok_kinds, h_tok_nums, h_tok_mask) =
        write_fields_into(slabs, &new_tok_ptrs, tok_w).unwrap();

    // Write ProgramGroups
    let mut groups_json: Vec<Value> = Vec::with_capacity(active_groups.len());
    for (length, members, grp_w) in &active_groups {
        let g_w = common_w.unwrap_or(*grp_w);
        let n_progs = members.len();
        let mut node_ptrs: Vec<&EncodedRow> = Vec::new();
        let mut g_lengths: Vec<i64> = Vec::with_capacity(n_progs);
        let mut g_edges: Vec<[i64; 4]> = Vec::new();
        let mut g_bt: Vec<i64> = Vec::new();
        let mut g_bs: Vec<i64> = Vec::new();
        let mut g_br: Vec<i64> = Vec::new();
        let mut g_slots: Vec<i64> = Vec::with_capacity(n_progs);
        let mut g_nodes: Vec<i64> = Vec::new();
        let mut route_pairs: Vec<[i64; 2]> = Vec::new();

        for (local_i, &slot_i) in members.iter().enumerate() {
            let pi = &prog_items[slot_i];
            let tbl_slot = program_rows[slot_i];
            g_slots.push(tbl_slot);
            if wanted_routes.contains(&tbl_slot) {
                route_pairs.push([local_i as i64, tbl_slot]);
            }
            let nn = pi.encoded.nodes.len();
            g_lengths.push(nn as i64);
            let base_pos = (local_i * *length) as i64;
            for (ni, nr) in pi.encoded.nodes.iter().enumerate() {
                node_ptrs.push(nr);
                g_nodes.push(base_pos + ni as i64);
            }
            for ed in &pi.encoded.edges {
                g_edges.push([local_i as i64, ed[0] as i64, ed[1] as i64, ed[2] as i64]);
            }
            for &(node, src_flat, role) in &pi.bindings {
                g_bt.push(base_pos + node as i64);
                g_bs.push(token_rows[src_flat]);
                g_br.push(role as i64);
            }
        }

        let (hp_ids, hp_kinds, hp_nums, hp_mask) =
            write_fields_into(slabs, &node_ptrs, g_w).unwrap();
        let (s_len, h_len) = slabs.alloc_i64(n_progs, vec![n_progs]).unwrap();
        let (s_edg, h_edg) = slabs
            .alloc_i64(g_edges.len() * 4, vec![g_edges.len(), 4])
            .unwrap();
        let (s_bt, h_bt) = slabs.alloc_i64(g_bt.len(), vec![g_bt.len()]).unwrap();
        let (s_bs, h_bs) = slabs.alloc_i64(g_bs.len(), vec![g_bs.len()]).unwrap();
        let (s_br, h_br) = slabs.alloc_i64(g_br.len(), vec![g_br.len()]).unwrap();
        let (s_sl, h_sl) = slabs.alloc_i64(n_progs, vec![n_progs]).unwrap();
        let (s_nd, h_nd) = slabs.alloc_i64(g_nodes.len(), vec![g_nodes.len()]).unwrap();

        unsafe {
            if !g_lengths.is_empty() {
                std::ptr::copy_nonoverlapping(g_lengths.as_ptr(), slabs.i64_ptr.add(s_len), n_progs);
            }
            if !g_edges.is_empty() {
                std::ptr::copy_nonoverlapping(
                    g_edges.as_ptr() as *const i64,
                    slabs.i64_ptr.add(s_edg),
                    g_edges.len() * 4,
                );
            }
            if !g_bt.is_empty() {
                std::ptr::copy_nonoverlapping(g_bt.as_ptr(), slabs.i64_ptr.add(s_bt), g_bt.len());
                std::ptr::copy_nonoverlapping(g_bs.as_ptr(), slabs.i64_ptr.add(s_bs), g_bs.len());
                std::ptr::copy_nonoverlapping(g_br.as_ptr(), slabs.i64_ptr.add(s_br), g_br.len());
            }
            if !g_slots.is_empty() {
                std::ptr::copy_nonoverlapping(g_slots.as_ptr(), slabs.i64_ptr.add(s_sl), n_progs);
            }
            if !g_nodes.is_empty() {
                std::ptr::copy_nonoverlapping(
                    g_nodes.as_ptr(),
                    slabs.i64_ptr.add(s_nd),
                    g_nodes.len(),
                );
            }
        }

        groups_json.push(json!({
            "ids": hp_ids.to_json(),
            "kinds": hp_kinds.to_json(),
            "nums": hp_nums.to_json(),
            "mask": hp_mask.to_json(),
            "length": *length,
            "lengths": h_len.to_json(),
            "edges": h_edg.to_json(),
            "bt": h_bt.to_json(),
            "bs": h_bs.to_json(),
            "br": h_br.to_json(),
            "slots": h_sl.to_json(),
            "nodes": h_nd.to_json(),
            "route_pairs": route_pairs,
        }));
    }

    // Write global TableBatch arrays
    let (s_lengths, h_lengths) = slabs.alloc_i64(b, vec![b]).unwrap();
    let (s_rt, h_rt) = slabs.alloc_i64(refs.len(), vec![refs.len()]).unwrap();
    let (s_rs, h_rs) = slabs.alloc_i64(refs.len(), vec![refs.len()]).unwrap();
    let (s_rr, h_rr) = slabs.alloc_i64(refs.len(), vec![refs.len()]).unwrap();
    let (s_tp, h_tp) = slabs.alloc_i64(total_tokens, vec![total_tokens]).unwrap();
    let (s_rels, h_rels) = slabs
        .alloc_i64(relations.len() * 4, vec![relations.len(), 4])
        .unwrap();
    let (s_act, h_act) = slabs.alloc_i64(b * max_act, vec![b, max_act]).unwrap();
    let (s_trows, h_trows) = slabs.alloc_i64(total_tokens, vec![total_tokens]).unwrap();
    let (s_nrows, h_nrows) = slabs
        .alloc_i64(new_tok_rows_out.len(), vec![new_tok_rows_out.len()])
        .unwrap();
    let (s_ic, h_ic) = slabs.alloc_u8(b, vec![b]).unwrap();
    let (s_leg, h_leg) = slabs.alloc_u8(b * max_act, vec![b, max_act]).unwrap();
    // Host-side route slots stored at tail of i64 slab (NOT even copied to GPU — or read straight from pinned host!)
    let (s_hrslots, h_hrslots) = slabs.alloc_i64(total_tokens, vec![total_tokens]).unwrap();

    unsafe {
        std::ptr::copy_nonoverlapping(lengths.as_ptr(), slabs.i64_ptr.add(s_lengths), b);
        for (i, &(t, s, r)) in refs.iter().enumerate() {
            *slabs.i64_ptr.add(s_rt + i) = t;
            *slabs.i64_ptr.add(s_rs + i) = s;
            *slabs.i64_ptr.add(s_rr + i) = r;
        }
        if total_tokens > 0 {
            std::ptr::copy_nonoverlapping(
                token_programs_out.as_ptr(),
                slabs.i64_ptr.add(s_tp),
                total_tokens,
            );
            std::ptr::copy_nonoverlapping(
                token_rows.as_ptr(),
                slabs.i64_ptr.add(s_trows),
                total_tokens,
            );
            std::ptr::copy_nonoverlapping(
                host_route_slots.as_ptr(),
                slabs.i64_ptr.add(s_hrslots),
                total_tokens,
            );
        }
        if !new_tok_rows_out.is_empty() {
            std::ptr::copy_nonoverlapping(
                new_tok_rows_out.as_ptr(),
                slabs.i64_ptr.add(s_nrows),
                new_tok_rows_out.len(),
            );
        }
        if !relations.is_empty() {
            std::ptr::copy_nonoverlapping(
                relations.as_ptr() as *const i64,
                slabs.i64_ptr.add(s_rels),
                relations.len() * 4,
            );
        }
        let act_cells = b * max_act;
        if act_cells > 0 {
            std::ptr::write_bytes(slabs.i64_ptr.add(s_act), 0, act_cells);
            std::ptr::write_bytes(slabs.u8_ptr.add(s_leg), 0, act_cells);
            for (di, d) in items_in.iter().enumerate() {
                let row_off = di * max_act;
                for (j, &ai) in d.obs.action_indices.iter().enumerate() {
                    *slabs.i64_ptr.add(s_act + row_off + j) = ai as i64;
                }
                for (j, &mk) in d.legal_mask.iter().enumerate() {
                    *slabs.u8_ptr.add(s_leg + row_off + j) = u8::from(mk);
                }
            }
        }
        std::ptr::copy_nonoverlapping(in_combat_vec.as_ptr(), slabs.u8_ptr.add(s_ic), b);
    }

    // Optional extras: temperatures & private
    let h_temps = if !unit_temp {
        let (s_tmp, h) = slabs.alloc_f32(b, vec![b]).unwrap();
        unsafe {
            for (di, d) in items_in.iter().enumerate() {
                *slabs.f32_ptr.add(s_tmp + di) = d.temperature;
            }
        }
        Some(h.to_json())
    } else {
        None
    };

    let h_priv = if any_value && priv_w > 0 {
        let n_cells = b * priv_w * 4;
        let (s_pr, h) = slabs.alloc_i32(n_cells, vec![b, priv_w, 4]).unwrap();
        unsafe {
            std::ptr::write_bytes(slabs.i32_ptr.add(s_pr), 0, n_cells);
            for (di, d) in items_in.iter().enumerate() {
                if d.with_value && !d.priv_rows.is_empty() {
                    let dst = slabs.i32_ptr.add(s_pr + di * priv_w * 4);
                    std::ptr::copy_nonoverlapping(
                        d.priv_rows.as_ptr() as *const i32,
                        dst,
                        d.priv_rows.len() * 4,
                    );
                }
            }
        }
        Some(h.to_json())
    } else {
        None
    };

    let phase_mode = if b > 0 && all_combat {
        "combat"
    } else if b > 0 && !any_combat {
        "outside"
    } else {
        "mixed"
    };

    let value_any_combat = if any_value { Some(any_combat) } else { None };

    PackOutcome::Ready(json!({
        "kind": "batch",
        "batch_id": batch_id,
        "rows": b,
        "decision_rows": decision_rows,
        "pad": cap_max,
        "i64_gpu_end": s_hrslots, // everything before host_route_slots goes to GPU in 1 H2D copy!
        "i32_gpu_end": slabs.i32_pos,
        "f32_gpu_end": slabs.f32_pos,
        "u8_gpu_end": slabs.u8_pos,
        "tok_ids": h_tok_ids.to_json(),
        "tok_kinds": h_tok_kinds.to_json(),
        "tok_nums": h_tok_nums.to_json(),
        "tok_mask": h_tok_mask.to_json(),
        "lengths": h_lengths.to_json(),
        "ref_t": h_rt.to_json(),
        "ref_s": h_rs.to_json(),
        "ref_r": h_rr.to_json(),
        "tok_progs": h_tp.to_json(),
        "rels": h_rels.to_json(),
        "actions": h_act.to_json(),
        "tok_rows": h_trows.to_json(),
        "new_rows": h_nrows.to_json(),
        "in_combat": h_ic.to_json(),
        "legal": h_leg.to_json(),
        "host_route_slots": h_hrslots.to_json(),
        "groups": groups_json,
        "phase_mode": phase_mode,
        "host_route_referenced": host_route_referenced,
        "unit_temp": unit_temp,
        "temps": h_temps,
        "any_value": any_value,
        "value_any_combat": value_any_combat,
        "private": h_priv,
    }))
}
