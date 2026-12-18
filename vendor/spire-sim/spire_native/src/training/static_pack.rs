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
        || n_action != 4 * active.len()
        || out_actions.len() < batch * 4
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

    // Sentinel -1 in first column of actions (batch, 4) and changes (side * 2, 2).
    for b in 0..batch {
        out_actions[b * 4] = -1;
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

/// Read a size and its contiguous columns from Storage::graph. The diagnostic
/// position and relation IDs share storage with the model's fold IDs.
fn columns<'a, const N: usize>(raw: &mut &'a [i32]) -> Option<[&'a [i32]; N]> {
    let count = usize::try_from(*raw.split_off_first()?).ok()?;
    let mut result = [&[][..]; N];
    for column in &mut result {
        *column = raw.split_off(..count)?;
    }
    Some(result)
}

pub(crate) fn pack_static_scene_into(
    rows: usize,
    graphs: &[(usize, &[i32], &[f32])],
    out_edges: &mut [i32],
    out_weights: &mut [f32],
) -> Option<bool> {
    const OWNER_TAGS: i32 = 64;
    let mut total_rows = 0usize;
    let mut fold_levels = [Vec::new(), Vec::new(), Vec::new()];
    let mut owners = Vec::new();
    let mut maps = [Vec::new(), Vec::new(), Vec::new()];
    let mut relations = Vec::new();
    for &(size, mut raw, mut modulation) in graphs {
        let base = i32::try_from(total_rows).ok()?;
        total_rows = total_rows.checked_add(size)?;
        let depth = usize::try_from(*raw.split_off_first()?).ok()?;
        if total_rows >= rows || depth > fold_levels.len() {
            return Some(false);
        }
        for level in &mut fold_levels[..depth] {
            let [src, dst, _, _, kind] = columns(&mut raw)?;
            let positions = modulation.split_off(..src.len())?;
            level.push((src, dst, kind, positions, base));
        }
        let [src, dst, kind, _] = columns(&mut raw)?;
        if src.len() != modulation.len() {
            return None;
        }
        if !src.is_empty() {
            relations.push((src, dst, kind, modulation, base));
        }
        let max_tag = *raw.split_off_first()?;
        let hops = usize::try_from(*raw.split_off_first()?).ok()?;
        if max_tag >= OWNER_TAGS || hops > maps.len() {
            return Some(false);
        }
        let [tag_rows, tag_values] = columns(&mut raw)?;
        if !tag_rows.is_empty() {
            owners.push((tag_rows, tag_values, base));
        }
        let [parents, children] = columns(&mut raw)?;
        for hop in &mut maps[..hops] {
            hop.push((parents, children, base));
        }
        if !raw.is_empty() {
            return None;
        }
    }

    let f_caps = [(rows * 3 / 8).max(16), (rows / 16).max(8), (rows / 32).max(8)];
    let o_cap = (rows / 4).max(16);
    let m_cap = (rows / 4).max(96);
    let r_cap = (rows / 2).max(16);

    for (lvl, &cap) in fold_levels.iter().zip(&f_caps) {
        let cnt: usize = lvl.iter().map(|p| p.0.len()).sum();
        if cnt > cap {
            return Some(false);
        }
    }
    let o_cnt: usize = owners.iter().map(|p| p.0.len()).sum();
    if o_cnt > o_cap {
        return Some(false);
    }
    for hop in &maps {
        let cnt: usize = hop.iter().map(|p| p.0.len()).sum();
        if cnt > m_cap {
            return Some(false);
        }
    }
    let r_cnt: usize = relations.iter().map(|p| p.0.len()).sum();
    if r_cnt > r_cap {
        return Some(false);
    }

    let need_i = 3 * (f_caps[0] + f_caps[1] + f_caps[2]) + 2 * o_cap + 6 * m_cap + 3 * r_cap;
    let need_f = 2 * (f_caps[0] + f_caps[1] + f_caps[2]) + 6 * m_cap + 3 * r_cap;
    if out_edges.len() < need_i || out_weights.len() < need_f {
        return Some(false);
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
        let parts = &fold_levels[d];
        if !parts.is_empty() {
            let mut cur = 0usize;
            for &(s, t, k, p, b) in parts {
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
        i_off += 3 * cap;
        f_off += 2 * cap;
    }

    // 2. Owner tags (2 int cols [tag_rows, tag_vals]; tag_rows sentinel = rows - 1)
    let o_row_off = i_off;
    let o_val_off = i_off + o_cap;
    out_edges[o_row_off..o_row_off + o_cap].fill((rows - 1) as i32);
    {
        let mut cur = 0usize;
        for &(tr, tv, b) in &owners {
            for idx in 0..tr.len() {
                out_edges[o_row_off + cur] = tr[idx] + b;
                out_edges[o_val_off + cur] = tv[idx];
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
        let parts = &maps[h];
        if !parts.is_empty() {
            let mut cur = 0usize;
            for &(p, c, b) in parts {
                for idx in 0..p.len() {
                    let pv = p[idx] + b;
                    out_edges[p_off + cur] = pv;
                    out_edges[c_off + cur] = c[idx] + b;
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
        for &(s, t, k, p, b) in &relations {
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
    Some(true)
}

#[derive(Clone, Copy)]
pub(crate) enum PosPairs<'a> {
    Contiguous(&'a [u32]),
    Strided {
        data: &'a [u32],
        rows: usize,
        row_stride: usize,
    },
}

impl<'a> PosPairs<'a> {
    fn rows(&self) -> usize {
        match *self {
            PosPairs::Contiguous(s) => s.len() / 2,
            PosPairs::Strided { rows, .. } => rows,
        }
    }

    fn write_ln1p(&self, dst: &mut [f32]) -> usize {
        match *self {
            PosPairs::Contiguous(s) => {
                for (out, &v) in dst.iter_mut().zip(s) {
                    *out = (v as f32).ln_1p();
                }
                s.len()
            }
            PosPairs::Strided {
                data,
                rows,
                row_stride,
            } => {
                let mut cur = 0usize;
                for r in 0..rows {
                    let base = r * row_stride;
                    dst[cur] = (data[base] as f32).ln_1p();
                    dst[cur + 1] = (data[base + 1] as f32).ln_1p();
                    cur += 2;
                }
                cur
            }
        }
    }
}

pub(crate) struct DirectSettledStep<'a> {
    pub record: &'a [u8],
    pub operation: i32,
    pub row_roles: &'a [i32],
    pub scalar_roles: &'a [i32],
    pub scalar_values: &'a [i32],
    pub cat_roles: &'a [i32],
    pub cat_values: &'a [i32],
    pub csr_offsets: &'a [u32],
    pub csr_indices: &'a [u32],
    pub csr_coeffs: Option<&'a [f32]>,
    pub before_pos: PosPairs<'a>,
    pub after_pos: PosPairs<'a>,
}

fn decode_history_record(bytes: &[u8]) -> Option<[i64; 4]> {
    if bytes.len() != 32 {
        return None;
    }
    let mut vals = [0i64; 4];
    for (i, chunk) in bytes.chunks_exact(8).enumerate() {
        vals[i] = i64::from_ne_bytes(chunk.try_into().ok()?);
    }
    Some(vals)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_settled_steps_direct_into(
    active: &[i64],
    steps: &[DirectSettledStep<'_>],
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
    if steps.len() != active.len()
        || active.len() > batch
        || out_indices.len() < terms
        || out_offsets.len() < rows + 1
        || out_coeffs.len() < terms
        || out_source.len() < side
        || out_target.len() < side
        || out_actions.len() < batch * 4
        || out_operands.len() < 3 * operand_count
        || out_changes.len() < side * 4
        || out_positions.len() < 4 * side
        || out_starts.len() < batch + 1
        || out_advance.len() < batch
    {
        return false;
    }
    let mut prev_slot: i64 = -1;
    for &slot in active {
        if slot <= prev_slot || slot as usize >= batch {
            return false;
        }
        prev_slot = slot;
    }

    let mut decoded = Vec::with_capacity(steps.len());
    let mut total_rows = 0usize;
    let mut total_terms = 0usize;
    let mut total_before = 0usize;
    let mut total_after = 0usize;
    let mut total_operands = 0usize;
    for step in steps {
        let Some(rec) = decode_history_record(step.record) else {
            return false;
        };
        let [operands_cnt, old, new, removed] = rec;
        if operands_cnt < 0 || old < 0 || new < 0 || removed < 0 {
            return false;
        }
        let step_rows = (operands_cnt + old + removed + new) as usize;
        if step.csr_offsets.len() != step_rows + 1
            || step.csr_offsets[0] != 0
            || step.csr_offsets[step_rows] as usize != step.csr_indices.len()
        {
            return false;
        }
        if let Some(coeffs) = step.csr_coeffs {
            if coeffs.len() != step.csr_indices.len() {
                return false;
            }
        }
        if step.scalar_roles.len() != step.scalar_values.len()
            || step.cat_roles.len() != step.cat_values.len()
        {
            return false;
        }
        if step.before_pos.rows() != old as usize || step.after_pos.rows() != new as usize {
            return false;
        }
        total_rows += step_rows;
        total_terms += step.csr_indices.len();
        total_before += (old + removed) as usize;
        total_after += new as usize;
        total_operands += step.row_roles.len() + step.scalar_roles.len() + step.cat_roles.len();
        decoded.push(rec);
    }
    if total_before > side
        || total_after > side
        || total_operands > operand_count
        || total_rows > rows
        || total_terms > terms
    {
        return false;
    }

    out_indices[..terms].fill(0);
    out_offsets[..rows + 1].fill(0);
    out_coeffs[..terms].fill(1.0);
    out_source[..side].fill(0);
    out_target[..side].fill(0);
    out_actions[..batch * 4].fill(0);
    out_operands[..3 * operand_count].fill(0);
    out_changes[..side * 4].fill(0);
    out_positions[..4 * side].fill(0.0);
    out_starts[..batch + 1].fill(0);
    out_advance[..batch].fill(0);

    for b in 0..batch {
        out_actions[b * 4] = -1;
    }
    for c in 0..side * 2 {
        out_changes[c * 2] = -1;
    }

    let mut row_base = 0usize;
    let mut term_base = 0usize;
    let mut slot_base = 0usize;
    let mut pos_base = 0usize;
    let mut op_cursor = 0usize;
    let mut src_cursor = 0usize;
    let mut dst_cursor = 0usize;
    let mut pos_flt_cursor = 0usize;

    for (i, (step, rec)) in steps.iter().zip(&decoded).enumerate() {
        let [operands_cnt, old, new, removed] = rec.map(|n| n as usize);
        let step_rows = operands_cnt + old + removed + new;
        let step_ops = step.row_roles.len() + step.scalar_roles.len() + step.cat_roles.len();

        // Action descriptor: [dest, op, op_start, op_stop].
        let ab = i * 4;
        out_actions[ab] = (slot_base + i) as i32;
        out_actions[ab + 1] = step.operation;
        out_actions[ab + 2] = op_cursor as i32;
        out_actions[ab + 3] = (op_cursor + step_ops) as i32;

        // Operands in stable kind order: 0=row, 1=scalar, 2=category.
        for (j, &role) in step.row_roles.iter().enumerate() {
            let ob = op_cursor * 3;
            out_operands[ob] = 0;
            out_operands[ob + 1] = role;
            out_operands[ob + 2] = (row_base + j) as i32;
            op_cursor += 1;
        }
        for (&role, &val) in step.scalar_roles.iter().zip(step.scalar_values) {
            let ob = op_cursor * 3;
            out_operands[ob] = 1;
            out_operands[ob + 1] = role;
            out_operands[ob + 2] = val;
            op_cursor += 1;
        }
        for (&role, &val) in step.cat_roles.iter().zip(step.cat_values) {
            let ob = op_cursor * 3;
            out_operands[ob] = 2;
            out_operands[ob + 1] = role;
            out_operands[ob + 2] = val;
            op_cursor += 1;
        }

        // Source rows & before-half changes (old, then removed).
        let source_start_row = row_base + operands_cnt;
        for j in 0..old {
            out_source[src_cursor + j] = (source_start_row + j) as i32;
            let cb = (src_cursor + j) * 2;
            out_changes[cb] = (slot_base + j + i + 1) as i32;
            out_changes[cb + 1] = (pos_base + j) as i32;
        }
        for j in 0..removed {
            out_source[src_cursor + old + j] = (source_start_row + old + j) as i32;
            let cb = (src_cursor + old + j) * 2;
            out_changes[cb] = (slot_base + old + new + j + i + 1) as i32;
            out_changes[cb + 1] = -1;
        }
        src_cursor += old + removed;

        // Target rows & after-half changes (at offset side * 2).
        let after_start_row = source_start_row + old + removed;
        for j in 0..new {
            out_target[dst_cursor + j] = (after_start_row + j) as i32;
            let cb = (side + dst_cursor + j) * 2;
            out_changes[cb] = (slot_base + old + j + i + 1) as i32;
            out_changes[cb + 1] = (pos_base + old + j) as i32;
        }
        dst_cursor += new;

        // Position values: ln1p(before_pos), then ln1p(after_pos).
        pos_flt_cursor += step.before_pos.write_ln1p(&mut out_positions[pos_flt_cursor..]);
        pos_flt_cursor += step.after_pos.write_ln1p(&mut out_positions[pos_flt_cursor..]);

        // CSR: offsets, indices, coefficients.
        for r in 0..step_rows {
            out_offsets[row_base + r] = (term_base as u32 + step.csr_offsets[r]) as i32;
        }
        for (dst, &src) in out_indices[term_base..term_base + step.csr_indices.len()]
            .iter_mut()
            .zip(step.csr_indices)
        {
            *dst = src as i32;
        }
        if let Some(coeffs) = step.csr_coeffs {
            out_coeffs[term_base..term_base + coeffs.len()].copy_from_slice(coeffs);
        }

        let slot = active[i] as usize;
        out_advance[slot] = 1;
        out_starts[slot + 1] = (old + new + removed + 1) as i32;

        row_base += step_rows;
        term_base += step.csr_indices.len();
        slot_base += old + new + removed;
        pos_base += old + new;
    }

    out_offsets[total_rows..rows + 1].fill(total_terms as i32);
    let mut acc = 0i32;
    for val in &mut out_starts[..batch + 1] {
        acc += *val;
        *val = acc;
    }
    true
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
    sampling_width: usize,
    max_choices: usize,
    out_pairs: &mut [i32],
    out_arguments: &mut [i32],
    out_starts: &mut [i32],
    out_draws: &mut [f32],
) -> Result<bool, &'static str> {
    let count = items.len();
    let capacity = batch * 16;
    if count > batch
        || sampling_width > max_choices
        || uniforms.len() < count
        || out_pairs.len() < capacity * 4
        || out_arguments.len() < batch * 48 * 3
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
    if total_actions + batch - count > capacity || total_operands > batch * 48 {
        return Ok(false);
    }

    out_pairs[..capacity * 4].fill(0);
    out_arguments[..batch * 48 * 3].fill(0);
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
    slots: &[i32],
    parts: &[(&[u32], &[u32], Option<&[f32]>)],
    plan_gather: &[i32],
    output_spans: &[(i32, i32)],
    history_slots: i32,
    batch: usize,
    out_slots: &mut [i32],
    out_indices: &mut [i32],
    out_offsets: &mut [i32],
    out_weights: &mut [f32],
    out_gather: &mut [i32],
    out_visible: &mut [i32],
) -> bool {
    let n = output_spans.len();
    if slots.len() > batch
        || out_slots.len() < batch
        || out_gather.len() < plan_gather.len()
        || n > batch
    {
        return false;
    }
    out_slots[..slots.len()].copy_from_slice(slots);
    out_slots[slots.len()..batch].fill(-1);

    // Gathers
    out_gather.fill(0);
    let threshold = 1 + history_slots * (n as i32);
    let shift = ((batch - n) as i32) * history_slots;
    for (dst, &src) in out_gather[..plan_gather.len()].iter_mut().zip(plan_gather) {
        *dst = if src >= threshold { src + shift } else { src };
    }
    out_visible.fill(0);
    let mut cursor = 0usize;
    for &(start, stop) in output_spans {
        let length = (stop - start - history_slots) as usize;
        if cursor + length > out_visible.len() {
            return false;
        }
        out_visible[cursor] = start;
        let base = start + 1 + history_slots;
        for k in 1..length {
            out_visible[cursor + k] = base + (k as i32) - 1;
        }
        cursor += length;
    }

    // Entity CSR
    let mut row = 0usize;
    let mut term = 0usize;
    for &(offsets, indices, coeffs) in parts {
        let row_count = offsets.len().saturating_sub(1);
        let term_count = indices.len();
        if row + row_count > out_offsets.len().saturating_sub(1)
            || term + term_count > out_indices.len()
            || term + term_count > out_weights.len()
        {
            return false;
        }
        for (dst, &src) in out_indices[term..term + term_count].iter_mut().zip(indices) {
            *dst = src as i32;
        }
        if let Some(c) = coeffs {
            if c.len() != term_count {
                return false;
            }
            out_weights[term..term + term_count].copy_from_slice(c);
        } else {
            out_weights[term..term + term_count].fill(1.0);
        }
        let term_i32 = term as i32;
        for (dst, &src) in out_offsets[row..row + row_count]
            .iter_mut()
            .zip(&offsets[..row_count])
        {
            *dst = (src as i32) + term_i32;
        }
        row += row_count;
        term += term_count;
    }
    out_offsets[row..].fill(term as i32);
    true
}

pub(crate) fn scene_gather_vec(
    spans: &[(usize, usize, usize, Option<&[i32]>)],
    slots: usize,
    length: usize,
) -> Result<Vec<i32>, usize> {
    let mut output = vec![0i32; length];
    let mut rest = output.as_mut_slice();
    for (index, &(readout, start, stop, rows)) in spans.iter().enumerate() {
        let count = match rows {
            Some(r) => r.len(),
            None => stop.saturating_sub(start),
        };
        let Some((part, tail)) = rest.split_at_mut_checked(1 + slots + count) else {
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
    }
    if rest.is_empty() {
        Ok(output)
    } else {
        Err(spans.len() + 1)
    }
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

    #[test]
    fn pack_actions_direct_matches_packed_kernel() {
        let item0 = DirectActionItem {
            operations: &[10, 20],
            kinds: [
                (&[1], &[5], &[3]),        // row: local 3 -> out_start(42)+entity_offset(2)+3 = 47
                (&[], &[], &[]),           // preview
                (&[0], &[6], &[200]),      // scalar
                (&[], &[], &[]),           // category
                (&[1], &[7], &[300]),      // position
            ],
            key_start: 0,
            key_stop: 10,
            out_start: 42,
            out_stop: 60,
        };
        let uniforms = [0.25f32];
        let mut pairs = vec![0i32; 4 * 16 * 4];
        let mut args = vec![0i32; 4 * 48 * 3];
        let mut starts = vec![0i32; 5];
        let mut draws = vec![0.0f32; 4];
        assert_eq!(
            pack_static_actions_direct_into(
                &[item0],
                2,
                &uniforms,
                4,
                2,
                64,
                &mut pairs,
                &mut args,
                &mut starts,
                &mut draws,
            ),
            Ok(true)
        );
        assert_eq!(starts, vec![0, 2, 3, 4, 5]);
        assert_eq!(draws[0], 0.25);
        assert_eq!(&pairs[0..4], &[10, 42, 0, 1]);
        assert_eq!(&pairs[4..8], &[20, 42, 1, 3]);
        assert_eq!(&args[0..9], &[2, 6, 200, 0, 5, 47, 4, 7, 300]);
    }

    #[test]
    fn pack_settled_direct_strided_positions_and_slots() {
        let mut rec = [0u8; 32];
        // Two operand rows, one old, one new, one removed.
        for (i, v) in [2i64, 1, 1, 1].iter().enumerate() {
            rec[i * 8..(i + 1) * 8].copy_from_slice(&v.to_ne_bytes());
        }
        // Strided (1, 2) with row_stride=3 (simulating BorrowedFrame[:, 1:])
        let before_raw = [1u32, 3];
        let after_raw = [2u32, 4];
        let step = DirectSettledStep {
            record: &rec,
            operation: 9,
            row_roles: &[5, 7],
            scalar_roles: &[6],
            scalar_values: &[42],
            cat_roles: &[],
            cat_values: &[],
            csr_offsets: &[0, 1, 2, 3, 4, 5],
            csr_indices: &[10, 11, 12, 13, 14],
            csr_coeffs: Some(&[1.0, 2.0, 3.0, 4.0, 5.0]),
            before_pos: PosPairs::Strided {
                data: &before_raw,
                rows: 1,
                row_stride: 3,
            },
            after_pos: PosPairs::Contiguous(&after_raw),
        };
        let batch = 4;
        let side = 28 * batch;
        let mut out_indices = vec![0i32; 640 * batch];
        let mut out_offsets = vec![0i32; 56 * batch + 1];
        let mut out_coeffs = vec![0.0f32; 640 * batch];
        let mut out_source = vec![0i32; side];
        let mut out_target = vec![0i32; side];
        let mut out_actions = vec![0i32; batch * 4];
        let mut out_operands = vec![0i32; 3 * 8 * batch];
        let mut out_changes = vec![0i32; side * 4];
        let mut out_positions = vec![0.0f32; 4 * side];
        let mut out_starts = vec![0i32; batch + 1];
        let mut out_advance = vec![0i32; batch];
        assert!(pack_settled_steps_direct_into(
            &[2],
            &[step],
            batch,
            &mut out_indices,
            &mut out_offsets,
            &mut out_coeffs,
            &mut out_source,
            &mut out_target,
            &mut out_actions,
            &mut out_operands,
            &mut out_changes,
            &mut out_positions,
            &mut out_starts,
            &mut out_advance,
        ));
        assert_eq!(out_advance, vec![0, 0, 1, 0]);
        assert_eq!(out_starts, vec![0, 0, 0, 4, 4]);
        assert_eq!(&out_actions[0..4], &[0, 9, 0, 3]);
        assert_eq!(out_actions[4], -1);
        assert_eq!(&out_operands[0..9], &[0, 5, 0, 0, 7, 1, 1, 6, 42]);
        assert_eq!(&out_source[0..2], &[2, 3]);
        assert_eq!(&out_target[0..1], &[4]);
        assert_eq!(&out_changes[0..4], &[1, 0, 3, -1]);
        assert_eq!(&out_changes[side * 2..side * 2 + 2], &[2, 1]);
        assert!((out_positions[0] - 1.0f32.ln_1p()).abs() < 1e-6);
        assert!((out_positions[3] - 4.0f32.ln_1p()).abs() < 1e-6);
    }

    #[test]
    fn scene_gather_vec_basic() {
        let custom = [2i32, 0];
        let out = scene_gather_vec(&[(1, 5, 8, None), (3, 8, 11, Some(&custom))], 2, 11).unwrap();
        assert_eq!(out, vec![0, 1, 2, 5, 6, 7, 0, 3, 4, 10, 8]);
    }
}
