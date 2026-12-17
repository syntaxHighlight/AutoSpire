#![allow(dead_code)]
//! Model-independent native step settlement: fuses after_scene, visible target
//! filtering, target_encoding, target_recipes, compact_history, history_record,
//! and planning_record into a single Rust pass.

use super::{
    routes::{compact, retain_csr, select_i64},
    scene::{
        ffi::{Storage, View},
        Layout, Symbols,
    },
    session::Published,
};

#[derive(Default)]
pub(crate) struct RawView {
    pub(crate) layout: usize,
    pub(crate) data: usize,
    pub(crate) len: usize,
    pub(crate) modulation: usize,
    pub(crate) count: usize,
}

impl RawView {
    fn from_view(view: View) -> Self {
        Self {
            layout: view.layout as usize,
            data: view.data as usize,
            len: view.len,
            modulation: view.modulation as usize,
            count: view.count,
        }
    }
}

pub(crate) struct SettledNative {
    pub(crate) after_view: RawView,
    pub(crate) after_row_count: usize,
    pub(crate) visible_before_rows: Vec<i64>,
    pub(crate) visible_target_rows: Vec<i64>,
    pub(crate) visible_removed_rows: Vec<i64>,
    pub(crate) has_target: bool,
    pub(crate) target_view: RawView,
    pub(crate) target_csr_ptr: usize,
    pub(crate) target_csr_len: usize,
    pub(crate) target_csr_count: usize,
    pub(crate) target_csr_full: bool,
    pub(crate) history_csr_ptr: usize,
    pub(crate) history_csr_len: usize,
    pub(crate) history_before_count: usize,
    pub(crate) history_after_count: usize,
    pub(crate) history_record: [u8; 56],
    pub(crate) planning_record: [u8; 52],
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn settle_native_step(
    before: &Published,
    after: &Published,
    before_layout: &Layout,
    symbols: &Symbols,
    depth: usize,
    command_ordinal: usize,
    has_root_choice: bool,
    has_action_choice: bool,
    picks: &[i64],
    ordered_multi: bool,
    control: i64,
    prefix_rows: u32,
    before_encoding_stats: [u32; 5],
) -> Result<SettledNative, String> {
    // 1. Build after_scene + fused actor encoding and publish once into after's arena.
    let after_layout = Layout::new(&after.frame, symbols, depth);
    let after_row_count = after_layout.positions.len();
    let actor = after_layout.actor();
    let mut after_storage = Storage::default();
    after_storage.rows(after_layout.retained.as_deref());
    after_storage.rows(Some(&after_layout.positions));
    after_storage.rows(Some(&after_layout.actions));
    after_storage.graph(&after_layout.graph, None);
    after_storage.rows(actor.inputs.as_deref());
    after_storage.rows(actor.outputs.as_deref());
    after_storage.graph(&actor.graph, Some(&after_layout.fold_ids));
    after_storage.layout = Some(after_layout);

    let after_view = after_storage
        .publish(after)
        .ok_or("Native frame budget exceeded by after_scene allocation")?;
    let published_after_layout = &*after_view.layout;

    // 2. Filter visible target & removed rows.
    let b_full = before_layout.retained.is_none();
    let a_full = published_after_layout.retained.is_none();
    let b_pos = &before_layout.positions;
    let a_pos = &published_after_layout.positions;
    let mut visible_before_rows = Vec::with_capacity(after.pairs.len());
    let mut visible_target_rows = Vec::with_capacity(after.pairs.len());
    for &[b_row, t_row] in &after.pairs {
        let b_idx = b_row as usize;
        let t_idx = t_row as usize;
        if (b_full || b_pos[b_idx] >= 0) && (a_full || a_pos[t_idx] >= 0) {
            visible_before_rows.push(i64::from(b_row));
            visible_target_rows.push(i64::from(t_row));
        }
    }
    let mut visible_removed_rows = Vec::with_capacity(after.removed.len());
    for &r_row in &after.removed {
        if b_full || b_pos[r_row as usize] >= 0 {
            visible_removed_rows.push(i64::from(r_row));
        }
    }

    // 3. Target encoding + target_recipes CSR (only when visible targets exist).
    let mut has_target = false;
    let mut target_raw = RawView::default();
    let mut target_csr_ptr = 0usize;
    let mut target_csr_len = 0usize;
    let mut target_csr_count = 0usize;
    let mut target_csr_full = false;
    let mut teacher_row_count = 0u32;
    let mut teacher_message_count = 0u32;

    if !visible_target_rows.is_empty() {
        has_target = true;
        let target_enc = published_after_layout.target(&visible_target_rows);
        teacher_row_count = target_enc
            .inputs
            .as_ref()
            .map_or(after_row_count, Vec::len) as u32;
        let fold_sum: usize = target_enc.graph.folds.iter().map(Vec::len).sum();
        teacher_message_count = (target_enc.graph.relations.len() * 2
            + fold_sum
            + target_enc.graph.map.len() * 2 * target_enc.graph.hops)
            as u32;

        if let Some(inputs) = &target_enc.inputs {
            let selected = select_i64(&after.frame.rows, inputs)
                .ok_or_else(|| "Target recipe row index out of range".to_string())?;
            target_csr_count = inputs.len();
            let (p, l) = retain_csr(after, selected)
                .ok_or("Native frame budget exceeded by target CSR allocation")?;
            target_csr_ptr = p;
            target_csr_len = l;
        } else {
            target_csr_full = true;
        }

        let mut target_storage = Storage::default();
        target_storage.rows(target_enc.inputs.as_deref());
        target_storage.rows(target_enc.outputs.as_deref());
        target_storage.graph(&target_enc.graph, Some(&published_after_layout.fold_ids));
        let target_view = target_storage
            .publish(after)
            .ok_or("Native frame budget exceeded by target_encoding allocation")?;
        target_raw = RawView::from_view(target_view);
    }

    // 4. Extract row operands and counts directly from before.frame.operands (no Python _Actions._read).
    let mut row_operands = Vec::new();
    let mut non_preview_operands = 0usize;
    let mut action_all_operands = 0usize;
    if !has_root_choice && command_ordinal < before.frame.operations.len() {
        for &[ord, role, scalar, value] in &before.frame.operands {
            if ord as usize == command_ordinal {
                action_all_operands += 1;
                if role != symbols.preview {
                    non_preview_operands += 1;
                }
                if scalar == 0 {
                    row_operands.push(value as u32);
                }
            }
        }
    }

    // 5. Build compact history CSR.
    let before_entity_count = before.frame.rows.offsets.len().saturating_sub(1);
    let obs_before_len = after.observed.before.len();
    let obs_after_len = after.observed.after.len();
    let removed_len = after.removed.len();
    let mut before_hist =
        Vec::with_capacity(row_operands.len() + picks.len() + obs_before_len + removed_len);
    for &r in &row_operands {
        if (r as usize) >= before_entity_count {
            return Err("Settled recipe row is outside the prior decision".into());
        }
        before_hist.push(r);
    }
    for &p in picks {
        let idx = usize::try_from(p)
            .map_err(|_| "Settled recipe row is outside the prior decision".to_string())?;
        if idx >= before_entity_count {
            return Err("Settled recipe row is outside the prior decision".into());
        }
        before_hist.push(idx as u32);
    }
    for &[r, _, _] in &after.observed.before {
        if (r as usize) >= before_entity_count {
            return Err("Settled recipe row is outside the prior decision".into());
        }
        before_hist.push(r);
    }
    for &r in &after.removed {
        if (r as usize) >= before_entity_count {
            return Err("Settled recipe row is outside the prior decision".into());
        }
        before_hist.push(r);
    }
    let after_hist: Vec<u32> = after.observed.after.iter().map(|&[r, _, _]| r).collect();
    let history_before_count = before_hist.len();
    let history_after_count = after_hist.len();
    let hist_data = compact([
        (&before.frame.rows, &before_hist),
        (&after.frame.rows, &after_hist),
    ])
    .ok_or_else(|| "Failed to compact native history CSR".to_string())?;
    let (history_csr_ptr, history_csr_len) = retain_csr(before, hist_data)
        .ok_or("Native frame budget exceeded by history CSR allocation")?;

    // 6. Pack history_record (=7q, 56 bytes little-endian).
    let history_vals: [i64; 7] = [
        row_operands.len() as i64,
        picks.len() as i64,
        i64::from(ordered_multi),
        control,
        obs_before_len as i64,
        obs_after_len as i64,
        removed_len as i64,
    ];
    let mut history_record = [0u8; 56];
    for (i, val) in history_vals.iter().enumerate() {
        history_record[i * 8..(i + 1) * 8].copy_from_slice(&val.to_ne_bytes());
    }

    // 7. Pack planning_record (=13I, 52 bytes native-endian), matching planning.py:40-52.
    let [tokens, enc_row_count, messages, stage_max, msg_plus_tags] = before_encoding_stats;
    let roots: u32 = if has_root_choice {
        1
    } else {
        before.frame.operations.len() as u32
    };
    let route_operands: u32 = if has_root_choice {
        0
    } else {
        before.frame.operands.len() as u32
    };
    let mut policy_rows = 2 * roots + route_operands;
    if prefix_rows > 0 {
        policy_rows += 2 * prefix_rows + 1 + action_all_operands as u32;
    }
    let planning_vals: [u32; 13] = [
        (history_before_count + history_after_count + 1) as u32,
        (1 + obs_before_len + obs_after_len + removed_len) as u32,
        tokens + 1,
        messages + enc_row_count.saturating_sub(tokens),
        policy_rows,
        roots,
        (1 + non_preview_operands + usize::from(has_action_choice) + picks.len()) as u32,
        (visible_before_rows.len() + visible_removed_rows.len()) as u32,
        teacher_row_count,
        teacher_message_count,
        enc_row_count,
        stage_max,
        msg_plus_tags,
    ];
    let mut planning_record = [0u8; 52];
    for (i, val) in planning_vals.iter().enumerate() {
        planning_record[i * 4..(i + 1) * 4].copy_from_slice(&val.to_ne_bytes());
    }

    Ok(SettledNative {
        after_view: RawView::from_view(after_view),
        after_row_count,
        visible_before_rows,
        visible_target_rows,
        visible_removed_rows,
        has_target,
        target_view: target_raw,
        target_csr_ptr,
        target_csr_len,
        target_csr_count,
        target_csr_full,
        history_csr_ptr,
        history_csr_len,
        history_before_count,
        history_after_count,
        history_record,
        planning_record,
    })
}
