#![allow(dead_code)]
//! Single-pass out-buffer packing kernels for static Actor CUDA Graph host slabs.
//! Model layout and pinned memory ownership stay 100% in Python; Rust performs
//! zero-intermediate-allocation integer/float scatter directly into caller buffers.

#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_static_actions_into(
    packed: &[i64],
    root_starts: &[i64],
    root_owners: &[i64],
    output_starts: &[i64],
    uniforms: &[f32],
    kind_sizes: [usize; 5],
    batch: usize,
    sampling_width: usize,
    max_choices: usize,
    out_pairs: &mut [i32],
    out_arguments: &mut [i32],
    out_starts: &mut [i32],
    out_draws: &mut [f32],
) -> bool {
    let count = output_starts.len();
    if root_starts.is_empty() {
        return false;
    }
    let actions = root_starts[root_starts.len() - 1] as usize;
    if packed.len() < actions || (packed.len() - actions) % 3 != 0 {
        return false;
    }
    let operands = (packed.len() - actions) / 3;
    let capacity = batch * 16;
    if count > batch
        || actions + batch - count > capacity
        || operands > batch * 48
        || sampling_width > max_choices
        || out_pairs.len() < capacity * 4
        || out_arguments.len() < batch * 48 * 3
        || out_starts.len() < batch + 1
        || out_draws.len() < batch
        || root_starts.len() < count + 1
        || root_owners.len() < actions
        || uniforms.len() < count
    {
        return false;
    }
    let values = &packed[actions..actions + operands];
    let owners = &packed[actions + operands..actions + 2 * operands];
    let roles = &packed[actions + 2 * operands..actions + 3 * operands];
    for &v in values {
        if v < i64::from(i32::MIN) || v > i64::from(i32::MAX) {
            return false;
        }
    }

    out_pairs[..capacity * 4].fill(0);
    out_arguments[..batch * 48 * 3].fill(0);
    out_draws[..batch].fill(0.0);

    for (dst, &src) in out_starts[..count + 1].iter_mut().zip(&root_starts[..count + 1]) {
        *dst = src as i32;
    }
    for (i, dst) in out_starts[count + 1..batch + 1].iter_mut().enumerate() {
        *dst = (actions + 1 + i) as i32;
    }
    out_draws[..count].copy_from_slice(&uniforms[..count]);

    for a in 0..actions {
        let base = a * 4;
        out_pairs[base] = packed[a] as i32;
        out_pairs[base + 1] = output_starts[root_owners[a] as usize] as i32;
    }

    if operands > 0 {
        // Count operands per action into out_pairs[a * 4 + 3].
        for &o in owners {
            let a = o as usize;
            if a >= actions {
                return false;
            }
            out_pairs[a * 4 + 3] += 1;
        }
        // Exclusive start into out_pairs[a * 4 + 2], inclusive end into out_pairs[a * 4 + 3].
        let mut cursor = vec![0usize; actions];
        let mut running = 0i32;
        for a in 0..actions {
            let base = a * 4;
            let cnt = out_pairs[base + 3];
            out_pairs[base + 2] = running;
            cursor[a] = running as usize;
            running += cnt;
            out_pairs[base + 3] = running;
        }
        // Stable scatter by kind 0..5, preserving exact order within each owner.
        let mut offset = 0usize;
        for (kind, &sz) in kind_sizes.iter().enumerate() {
            let kind_i32 = kind as i32;
            for idx in offset..offset + sz {
                let a = owners[idx] as usize;
                let pos = cursor[a] * 3;
                cursor[a] += 1;
                out_arguments[pos] = kind_i32;
                out_arguments[pos + 1] = roles[idx] as i32;
                out_arguments[pos + 2] = values[idx] as i32;
            }
            offset += sz;
        }
    }
    true
}

pub(crate) fn pack_static_scene_tiles_into(
    starts: &[i32],
    bucket_len: usize,
    block: usize,
    max_scenes: usize,
    out_offsets: &mut [i32],
    out_tile_scene: &mut [i32],
    out_tile_start: &mut [i32],
) {
    let dummy_scene = (max_scenes + 1) as i32;
    out_offsets.fill(0);
    out_tile_scene.fill(dummy_scene);
    out_tile_start.fill(0);

    if starts.len() < 2 || block == 0 || bucket_len == 0 {
        return;
    }
    let mut ne_idx = 0usize;
    let mut tile_idx = 0usize;
    let block_i32 = block as i32;
    for pair in starts.windows(2) {
        let start = pair[0];
        let stop = pair[1];
        let len = stop - start;
        if len <= 0 {
            continue;
        }
        out_offsets[ne_idx] = start;
        let tiles = ((len as usize) + block - 1) / block;
        let scene_i32 = ne_idx as i32;
        for local in 0..tiles {
            out_tile_scene[tile_idx] = scene_i32;
            out_tile_start[tile_idx] = start + (local as i32) * block_i32;
            tile_idx += 1;
        }
        ne_idx += 1;
    }
    if ne_idx > 0 {
        out_offsets[ne_idx] = starts[starts.len() - 1];
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_static_history_into(
    rec_indices: &[i64],
    sizes: [usize; 5],
    active: &[i64],
    boundaries: &[i64],
    csr_indices: &[u32],
    csr_offsets: &[u32],
    csr_coeffs: Option<&[f32]>,
    pos_vals: Option<&[f32]>,
    batch: usize,
    out_indices: &mut [i32],
    out_offsets: &mut [i32],
    out_coeffs: &mut [f32],
    out_source: &mut [i32],
    out_target: &mut [i32],
    out_actions: &mut [i32],
    out_operands: &mut [i32],
    out_changes: &mut [i32],
    out_positions: &mut [f32],
    out_starts: &mut [i32],
    out_advance: &mut [i32],
) -> bool {
    let side = 28 * batch;
    let rows = 56 * batch;
    let terms = 640 * batch;
    let operand_count = 8 * batch;
    let [n_before, n_after, n_action, n_operands, n_change] = sizes;
    let row_count = csr_offsets.len().saturating_sub(1);
    if n_before > side
        || n_after > side
        || n_operands > 3 * operand_count
        || row_count > rows
        || csr_indices.len() > terms
        || n_before + n_after + n_action + n_operands + n_change != rec_indices.len()
        || active.len() > batch
        || boundaries.len() != active.len() + 1
    {
        return false;
    }
    let s0 = n_before;
    let s1 = s0 + n_after;
    let s2 = s1 + n_action;
    let s3 = s2 + n_operands;
    let before = &rec_indices[..s0];
    let after = &rec_indices[s0..s1];
    let action = &rec_indices[s1..s2];
    let operand = &rec_indices[s2..s3];
    let change = &rec_indices[s3..];

    for &v in operand {
        if v < i64::from(i32::MIN) || v > i64::from(i32::MAX) {
            return false;
        }
    }

    out_indices.fill(0);
    out_offsets.fill(0);
    out_coeffs.fill(1.0);
    out_source.fill(0);
    out_target.fill(0);
    out_actions.fill(0);
    out_operands.fill(0);
    out_changes.fill(0);
    out_positions.fill(0.0);
    out_starts.fill(0);
    out_advance.fill(0);

    // Sentinel -1 in first column of actions (batch, 8) and changes (side * 2, 2).
    for b in 0..batch {
        out_actions[b * 8] = -1;
    }
    for c in 0..side * 2 {
        out_changes[c * 2] = -1;
    }

    for (dst, &src) in out_source[..n_before].iter_mut().zip(before) {
        *dst = src as i32;
    }
    for (dst, &src) in out_target[..n_after].iter_mut().zip(after) {
        *dst = src as i32;
    }
    for (dst, &src) in out_actions[..n_action].iter_mut().zip(action) {
        *dst = src as i32;
    }
    for (dst, &src) in out_operands[..n_operands].iter_mut().zip(operand) {
        *dst = src as i32;
    }
    let before_change_len = 2 * n_before;
    for (dst, &src) in out_changes[..before_change_len].iter_mut().zip(&change[..before_change_len]) {
        *dst = src as i32;
    }
    let after_change_start = side * 2;
    let after_change_len = change.len() - before_change_len;
    for (dst, &src) in out_changes[after_change_start..after_change_start + after_change_len]
        .iter_mut()
        .zip(&change[before_change_len..])
    {
        *dst = src as i32;
    }
    if let Some(pv) = pos_vals {
        out_positions[..pv.len()].copy_from_slice(pv);
    }
    for (dst, &src) in out_indices[..csr_indices.len()].iter_mut().zip(csr_indices) {
        *dst = src as i32;
    }
    for (dst, &src) in out_offsets[..row_count].iter_mut().zip(&csr_offsets[..row_count]) {
        *dst = src as i32;
    }
    let terms_i32 = csr_indices.len() as i32;
    out_offsets[row_count..].fill(terms_i32);
    if let Some(coeffs) = csr_coeffs {
        out_coeffs[..coeffs.len()].copy_from_slice(coeffs);
    }
    for (idx, &slot) in active.iter().enumerate() {
        let s = slot as usize;
        out_advance[s] = 1;
        out_starts[s + 1] = (boundaries[idx + 1] - boundaries[idx] + 1) as i32;
    }
    let mut acc = 0i32;
    for val in out_starts.iter_mut() {
        acc += *val;
        *val = acc;
    }
    true
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn pack_static_scene_into(
    rows: usize,
    total_rows: usize,
    max_tag: i64,
    fold_levels: &[Vec<(&[i64], &[i64], &[i64], &[f32], i64)>],
    owners: &[(&[i64], &[i64], i64)],
    maps: &[Vec<(&[i64], &[i64], i64)>],
    relations: &[(&[i64], &[i64], &[i64], &[f32], i64)],
    out_edges: &mut [i32],
    out_weights: &mut [f32],
) -> bool {
    const OWNER_TAGS: i64 = 64;
    if total_rows >= rows || fold_levels.len() > 3 || maps.len() > 3 || max_tag >= OWNER_TAGS {
        return false;
    }
    let f_caps = [(rows * 3 / 8).max(16), (rows / 16).max(8), (rows / 32).max(8)];
    let o_cap = (rows / 4).max(16);
    let m_cap = (rows / 4).max(96);
    let r_cap = (rows / 2).max(16);

    for (lvl, &cap) in fold_levels.iter().zip(&f_caps) {
        let cnt: usize = lvl.iter().map(|p| p.0.len()).sum();
        if cnt > cap {
            return false;
        }
    }
    let o_cnt: usize = owners.iter().map(|p| p.0.len()).sum();
    if o_cnt > o_cap {
        return false;
    }
    for hop in maps {
        let cnt: usize = hop.iter().map(|p| p.0.len()).sum();
        if cnt > m_cap {
            return false;
        }
    }
    let r_cnt: usize = relations.iter().map(|p| p.0.len()).sum();
    if r_cnt > r_cap {
        return false;
    }

    let need_i = 3 * (f_caps[0] + f_caps[1] + f_caps[2]) + 2 * o_cap + 6 * m_cap + 3 * r_cap;
    let need_f = 2 * (f_caps[0] + f_caps[1] + f_caps[2]) + 6 * m_cap + 3 * r_cap;
    if out_edges.len() < need_i || out_weights.len() < need_f {
        return false;
    }

    out_edges[..need_i].fill(0);
    out_weights[..need_f].fill(0.0);

    let mut deg = vec![0u32; total_rows.max(1)];
    let mut i_off = 0usize;
    let mut f_off = 0usize;

    // 1. Fold levels (3 levels, each: 3 int cols [src, tgt, kind], 2 float cols [pos_mod, 1/sqrt(deg[src])])
    for (d, &cap) in f_caps.iter().enumerate() {
        let src_off = i_off;
        let tgt_off = i_off + cap;
        let knd_off = i_off + 2 * cap;
        let pos_off = f_off;
        let deg_off = f_off + cap;
        if let Some(parts) = fold_levels.get(d) {
            let mut cur = 0usize;
            for &(s, t, k, p, base) in parts {
                let b = base as i32;
                for idx in 0..s.len() {
                    let sv = s[idx] as i32 + b;
                    out_edges[src_off + cur] = sv;
                    out_edges[tgt_off + cur] = t[idx] as i32 + b;
                    out_edges[knd_off + cur] = k[idx] as i32;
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
        i_off += 3 * cap;
        f_off += 2 * cap;
    }

    // 2. Owner tags (2 int cols [tag_rows, tag_vals]; tag_rows sentinel = rows - 1)
    let o_row_off = i_off;
    let o_val_off = i_off + o_cap;
    out_edges[o_row_off..o_row_off + o_cap].fill((rows - 1) as i32);
    {
        let mut cur = 0usize;
        for &(tr, tv, base) in owners {
            let b = base as i32;
            for idx in 0..tr.len() {
                out_edges[o_row_off + cur] = tr[idx] as i32 + b;
                out_edges[o_val_off + cur] = tv[idx] as i32;
                cur += 1;
            }
        }
    }
    i_off += 2 * o_cap;

    // 3. Map hops (3 hops, each: 2 int cols [parent, child], 2 float cols [0.5/sqrt(deg[p]), 0.5/sqrt(deg[c])])
    for h in 0..3 {
        let p_off = i_off;
        let c_off = i_off + m_cap;
        let dp_off = f_off;
        let dc_off = f_off + m_cap;
        if let Some(parts) = maps.get(h) {
            let mut cur = 0usize;
            for &(p, c, base) in parts {
                let b = base as i32;
                for idx in 0..p.len() {
                    let pv = p[idx] as i32 + b;
                    out_edges[p_off + cur] = pv;
                    out_edges[c_off + cur] = c[idx] as i32 + b;
                    deg[pv as usize] += 1;
                    cur += 1;
                }
            }
            for idx in 0..cur {
                let pv = out_edges[p_off + idx] as usize;
                out_weights[dp_off + idx] = 0.5f32 / (deg[pv] as f32).sqrt();
            }
            for idx in 0..cur {
                deg[out_edges[p_off + idx] as usize] = 0;
            }
            for idx in 0..cur {
                deg[out_edges[c_off + idx] as usize] += 1;
            }
            for idx in 0..cur {
                let cv = out_edges[c_off + idx] as usize;
                out_weights[dc_off + idx] = 0.5f32 / (deg[cv] as f32).sqrt();
            }
            for idx in 0..cur {
                deg[out_edges[c_off + idx] as usize] = 0;
            }
        }
        i_off += 2 * m_cap;
        f_off += 2 * m_cap;
    }

    // 4. Bidirectional relations (3 int cols [src, tgt, kind], 3 float cols [pos_mod, 0.5/sqrt(deg[src]), 0.5/sqrt(deg[tgt])])
    {
        let src_off = i_off;
        let tgt_off = i_off + r_cap;
        let knd_off = i_off + 2 * r_cap;
        let pos_off = f_off;
        let ds_off = f_off + r_cap;
        let dt_off = f_off + 2 * r_cap;
        let mut cur = 0usize;
        for &(s, t, k, p, base) in relations {
            let b = base as i32;
            for idx in 0..s.len() {
                let sv = s[idx] as i32 + b;
                out_edges[src_off + cur] = sv;
                out_edges[tgt_off + cur] = t[idx] as i32 + b;
                out_edges[knd_off + cur] = k[idx] as i32;
                out_weights[pos_off + cur] = p[idx];
                deg[sv as usize] += 1;
                cur += 1;
            }
        }
        for idx in 0..cur {
            let sv = out_edges[src_off + idx] as usize;
            out_weights[ds_off + idx] = 0.5f32 / (deg[sv] as f32).sqrt();
        }
        for idx in 0..cur {
            deg[out_edges[src_off + idx] as usize] = 0;
        }
        for idx in 0..cur {
            deg[out_edges[tgt_off + idx] as usize] += 1;
        }
        for idx in 0..cur {
            let tv = out_edges[tgt_off + idx] as usize;
            out_weights[dt_off + idx] = 0.5f32 / (deg[tv] as f32).sqrt();
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_actions_stable_kind_order_and_dummy_tail() {
        // 2 actions, 3 operands across kinds [1, 0, 1, 0, 1]
        // packed = [ops(2), values(3), owners(3), roles(3)]
        let packed = [10, 20, 100, 200, 300, 1, 0, 1, 5, 6, 7];
        let root_starts = [0, 2];
        let root_owners = [0, 0];
        let output_starts = [42];
        let uniforms = [0.25f32];
        let mut pairs = vec![0i32; 4 * 16 * 4];
        let mut args = vec![0i32; 4 * 48 * 3];
        let mut starts = vec![0i32; 5];
        let mut draws = vec![0.0f32; 4];
        assert!(pack_static_actions_into(
            &packed,
            &root_starts,
            &root_owners,
            &output_starts,
            &uniforms,
            [1, 0, 1, 0, 1],
            4,
            2,
            64,
            &mut pairs,
            &mut args,
            &mut starts,
            &mut draws,
        ));
        assert_eq!(starts, vec![0, 2, 3, 4, 5]);
        assert_eq!(draws[0], 0.25);
        // action 0 has 1 operand (idx 1 -> kind 2, role 6, val 200)
        assert_eq!(&pairs[0..4], &[10, 42, 0, 1]);
        // action 1 has 2 operands (idx 0 -> kind 0, role 5, val 100; idx 2 -> kind 4, role 7, val 300)
        assert_eq!(&pairs[4..8], &[20, 42, 1, 3]);
        assert_eq!(&args[0..9], &[2, 6, 200, 0, 5, 100, 4, 7, 300]);
    }

    #[test]
    fn pack_tiles_skips_empty_scenes() {
        let starts = [0, 10, 10, 45];
        let mut offsets = vec![0i32; 7];
        let mut tile_scene = vec![0i32; 8];
        let mut tile_start = vec![0i32; 8];
        pack_static_scene_tiles_into(
            &starts,
            64,
            32,
            4,
            &mut offsets,
            &mut tile_scene,
            &mut tile_start,
        );
        assert_eq!(&offsets[..4], &[0, 10, 45, 0]);
        assert_eq!(&tile_scene[..4], &[0, 1, 1, 5]);
        assert_eq!(&tile_start[..4], &[0, 10, 42, 0]);
    }
}
