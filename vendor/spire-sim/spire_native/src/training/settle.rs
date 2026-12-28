#![cfg_attr(not(feature = "python"), allow(dead_code))]
//! Model-independent native step settlement: builds non-terminal `after_layout`
//! and records `before` planning counts without continuity tracking.

use super::{
    scene::{CompiledLayout, Layout},
    session::Published,
};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlanningCounts {
    pub(crate) public_rows: u32,
    pub(crate) roots: u32,
}

pub(crate) struct SettledNative {
    pub(crate) after_layout: Option<Arc<CompiledLayout>>,
    pub(crate) planning: PlanningCounts,
}

pub(crate) unsafe fn settle_native_step(
    before: &Published,
    after: &Published,
    before_layout: &Layout,
    depth: usize,
    command_ordinal: usize,
) -> Result<SettledNative, String> {
    if command_ordinal >= before.frame.operations.len() {
        return Err("Invalid native action".into());
    }
    // Terminal steps never need a next-step scene layout.
    let after_layout = if after.frame.outcome != 0 {
        None
    } else {
        Some(
            CompiledLayout::root(&after.frame, &after.scene_policy, depth)?
                .publish(after)
                .ok_or("Native frame budget exceeded by after_scene allocation")?,
        )
    };
    let tokens = before_layout
        .retained
        .as_ref()
        .map_or(before_layout.positions.len(), Vec::len)
        + before_layout.graph.cold_groups.len() * before_layout.cold_pool_slots;
    Ok(SettledNative {
        after_layout,
        planning: PlanningCounts {
            public_rows: (tokens + 1) as u32,
            roots: before.frame.operations.len() as u32,
        },
    })
}
