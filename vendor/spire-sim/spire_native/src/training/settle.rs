#![allow(dead_code)]
//! Model-independent native step settlement: fuses after_scene, visible target
//! filtering, target_encoding, target_recipes, compact_history, history_record,
//! and planning_record into a single Rust pass.

use super::{
    routes::{compact, retain_csr, select_indices},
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

// Native-endian u32 columns of representation.planning.PlanningCounts.
enum PlanningField {
    HistoryRows,
    HistoryPoolRows,
    PublicRows,
    AuxiliaryRows,
    PolicyRows,
    Roots,
    SuccessorSuffixRows,
    SuccessorReadoutRows,
    TeacherRows,
    TeacherAuxiliaryRows,
    CriticEntityRows,
    CriticStageMessages,
    CriticMessageCount,
    Count,
}

const PLANNING_FIELDS: usize = PlanningField::Count as usize;
type PlanningRecord = [u8; PLANNING_FIELDS * size_of::<u32>()];

fn pack_planning(fields: [(PlanningField, u32); PLANNING_FIELDS]) -> PlanningRecord {
    let mut record = [0; size_of::<PlanningRecord>()];
    for (field, value) in fields {
        let offset = field as usize * size_of::<u32>();
        record[offset..offset + size_of::<u32>()].copy_from_slice(&value.to_ne_bytes());
    }
    record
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
    pub(crate) history_record: [u8; 32],
    pub(crate) planning_record: PlanningRecord,
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn settle_native_step(
    before: &Published,
    after: &Published,
    before_layout: &Layout,
    symbols: &Symbols,
    depth: usize,
    command_ordinal: usize,
    before_encoding_stats: [u32; 5],
) -> Result<SettledNative, String> {
    if command_ordinal >= before.frame.operations.len() {
        return Err("Invalid native action".into());
    }
    // 1. Build after_scene + fused actor encoding and publish once into after's arena.
    let after_view = Storage::root(&after.frame, symbols, depth)?
        .publish(after)
        .ok_or("Native frame budget exceeded by after_scene allocation")?;
    let published_after_layout = &*after_view.layout;
    let after_row_count = published_after_layout.positions.len();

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
        teacher_row_count = target_enc.inputs.as_ref().map_or(after_row_count, Vec::len) as u32;
        let fold_sum: usize = target_enc.graph.folds.iter().map(Vec::len).sum();
        teacher_message_count = (target_enc.graph.relations.len() * 2
            + fold_sum
            + target_enc.graph.map.len() * 2 * target_enc.graph.hops)
            as u32;

        if let Some(inputs) = &target_enc.inputs {
            let selected = select_indices(&after.frame.rows, inputs)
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
    for &[ord, role, scalar, value] in &before.frame.operands {
        if ord as usize == command_ordinal {
            if role != symbols.preview {
                non_preview_operands += 1;
            }
            if scalar == 0 {
                row_operands.push(value as u32);
            }
        }
    }

    // 5. Build compact history CSR.
    let before_entity_count = before.frame.rows.offsets.len().saturating_sub(1);
    let obs_before_len = after.observed.before.len();
    let obs_after_len = after.observed.after.len();
    let removed_len = after.removed.len();
    let operand_count = row_operands.len();
    let mut before_hist = row_operands;
    before_hist.reserve(obs_before_len + removed_len);
    before_hist.extend(after.observed.before.iter().map(|&[r, _, _]| r));
    before_hist.extend_from_slice(&after.removed);
    if before_hist
        .iter()
        .any(|&r| r as usize >= before_entity_count)
    {
        return Err("Settled recipe row is outside the prior decision".into());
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

    // 6. Pack history_record (=4q, 32 bytes native-endian).
    let history_vals = [
        operand_count as i64,
        obs_before_len as i64,
        obs_after_len as i64,
        removed_len as i64,
    ];
    let mut history_record = [0u8; 32];
    for (i, val) in history_vals.iter().enumerate() {
        history_record[i * 8..(i + 1) * 8].copy_from_slice(&val.to_ne_bytes());
    }

    // 7. Capture public planning counts. Private Critic counts join at round planning.
    use PlanningField::*;
    let [tokens, enc_row_count, messages, stage_max, msg_plus_tags] = before_encoding_stats;
    let roots = before.frame.operations.len() as u32;
    let planning_record = pack_planning([
        (
            HistoryRows,
            (history_before_count + history_after_count + 1) as u32,
        ),
        (
            HistoryPoolRows,
            (1 + obs_before_len + obs_after_len + removed_len) as u32,
        ),
        (PublicRows, tokens + 1),
        (
            AuxiliaryRows,
            messages + enc_row_count.saturating_sub(tokens),
        ),
        (PolicyRows, 2 * roots + before.frame.operands.len() as u32),
        (Roots, roots),
        (SuccessorSuffixRows, (1 + non_preview_operands) as u32),
        (
            SuccessorReadoutRows,
            (visible_before_rows.len() + visible_removed_rows.len()) as u32,
        ),
        (TeacherRows, teacher_row_count),
        (TeacherAuxiliaryRows, teacher_message_count),
        (CriticEntityRows, enc_row_count),
        (CriticStageMessages, stage_max),
        (CriticMessageCount, msg_plus_tags),
    ]);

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

#[test]
fn planning_record_matches_python_sentinels() {
    use PlanningField::*;
    // Distinct values for every field, including counts that often coincide on real frames.
    let record = pack_planning([
        (Roots, 6),
        (HistoryRows, 1),
        (HistoryPoolRows, 2),
        (PublicRows, 3),
        (AuxiliaryRows, 4),
        (PolicyRows, 5),
        (SuccessorSuffixRows, 7),
        (SuccessorReadoutRows, 8),
        (TeacherRows, 9),
        (TeacherAuxiliaryRows, 10),
        (CriticEntityRows, 11),
        (CriticStageMessages, 12),
        (CriticMessageCount, 13),
    ]);
    assert_eq!(
        record.as_slice(),
        (1u32..=13).flat_map(u32::to_ne_bytes).collect::<Vec<_>>()
    );
}
