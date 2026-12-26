#![allow(dead_code)]
//! Model-independent native step settlement: fuses after_scene, visible target
//! filtering, target_encoding, target_recipes, and planning_record into a single Rust pass.

use super::{
    routes::{retain_csr, select_indices},
    scene::{CompiledEncoding, CompiledLayout, Layout},
    session::Published,
};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlanningCounts {
    pub(crate) public_rows: u32,
    pub(crate) roots: u32,
    pub(crate) successor_suffix_rows: u32,
    pub(crate) successor_readout_rows: u32,
}

pub(crate) struct SettledNative {
    pub(crate) after_layout: Arc<CompiledLayout>,
    pub(crate) visible_before_rows: Vec<i64>,
    pub(crate) visible_target_rows: Vec<i64>,
    pub(crate) visible_removed_rows: Vec<i64>,
    pub(crate) target_encoding: Option<Arc<CompiledEncoding>>,
    pub(crate) target_csr_ptr: usize,
    pub(crate) target_csr_len: usize,
    pub(crate) target_csr_count: usize,
    pub(crate) target_csr_full: bool,
    pub(crate) planning: PlanningCounts,
}

pub(crate) unsafe fn settle_native_step(
    before: &Published,
    after: &Published,
    before_layout: &Layout,
    depth: usize,
    command_ordinal: usize,
    need_successor: bool,
) -> Result<SettledNative, String> {
    if command_ordinal >= before.frame.operations.len() {
        return Err("Invalid native action".into());
    }
    // 1. Build after_scene + fused actor encoding and publish once into after's arena.
    let after_layout = CompiledLayout::root(&after.frame, &after.scene_policy, depth)?
        .publish(after)
        .ok_or("Native frame budget exceeded by after_scene allocation")?;
    let tokens = before_layout
        .retained
        .as_ref()
        .map_or(before_layout.positions.len(), Vec::len)
        + before_layout.graph.cold_groups.len() * before_layout.cold_pool_slots;
    let mut settled = SettledNative {
        after_layout,
        visible_before_rows: Vec::new(),
        visible_target_rows: Vec::new(),
        visible_removed_rows: Vec::new(),
        target_encoding: None,
        target_csr_ptr: 0,
        target_csr_len: 0,
        target_csr_count: 0,
        target_csr_full: false,
        planning: PlanningCounts {
            public_rows: (tokens + 1) as u32,
            roots: before.frame.operations.len() as u32,
            successor_suffix_rows: 0,
            successor_readout_rows: 0,
        },
    };
    // Continuity evidence lives on the publication independently of supervision.
    if !need_successor {
        return Ok(settled);
    }

    // 2. Filter visible target & removed rows.
    let published_after_layout = &settled.after_layout.layout;
    let b_full = before_layout.retained.is_none();
    let a_full = published_after_layout.retained.is_none();
    let b_pos = &before_layout.positions;
    let a_pos = &published_after_layout.positions;
    settled.visible_before_rows.reserve(after.pairs.len());
    settled.visible_target_rows.reserve(after.pairs.len());
    for &[b_row, t_row] in &after.pairs {
        let b_idx = b_row as usize;
        let t_idx = t_row as usize;
        if (b_full || b_pos[b_idx] >= 0) && (a_full || a_pos[t_idx] >= 0) {
            settled.visible_before_rows.push(i64::from(b_row));
            settled.visible_target_rows.push(i64::from(t_row));
        }
    }
    settled.visible_removed_rows.reserve(after.removed.len());
    for &r_row in &after.removed {
        if b_full || b_pos[r_row as usize] >= 0 {
            settled.visible_removed_rows.push(i64::from(r_row));
        }
    }

    // 3. Target encoding + target_recipes CSR (only when visible targets exist).
    if !settled.visible_target_rows.is_empty() {
        let target_enc = published_after_layout.target(&settled.visible_target_rows);

        if let Some(inputs) = &target_enc.inputs {
            let selected = select_indices(&after.frame.rows, inputs)
                .ok_or_else(|| "Target recipe row index out of range".to_string())?;
            settled.target_csr_count = inputs.len();
            let (p, l) = retain_csr(after, selected)
                .ok_or("Native frame budget exceeded by target CSR allocation")?;
            settled.target_csr_ptr = p;
            settled.target_csr_len = l;
        } else {
            settled.target_csr_full = true;
        }

        let published_target = CompiledEncoding::from_encoding(
            &target_enc,
            &published_after_layout.fold_ids,
            a_pos.len(),
        )
        .publish(after)
        .ok_or("Native frame budget exceeded by target_encoding allocation")?;
        settled.target_encoding = Some(published_target);
    }

    // 4. Count non-preview operands directly from before.frame.operands.
    let mut non_preview_operands = 0usize;
    let op_lo = before
        .frame
        .operands
        .partition_point(|r| (r[0] as usize) < command_ordinal);
    for &[ord, role, _scalar, _value] in &before.frame.operands[op_lo..] {
        if ord as usize != command_ordinal {
            break;
        }
        if role != before.scene_policy.target_preview_role {
            non_preview_operands += 1;
        }
    }

    settled.planning.successor_suffix_rows = (1 + non_preview_operands) as u32;
    settled.planning.successor_readout_rows =
        (settled.visible_before_rows.len() + settled.visible_removed_rows.len()) as u32;
    Ok(settled)
}
