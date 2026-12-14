//! A completed action retains the exact immutable publications used for sampling.
//! Consecutive actions share a boundary. Prefixes do not create training positions.
use super::session::{Published, View};
use std::sync::Arc;

struct Action {
    path: Vec<(Arc<Published>, usize)>,
    logp: f64,
}

#[derive(Default)]
pub struct Trajectory {
    pub(super) boundary: Option<Arc<Published>>,
    pending: Vec<(Arc<Published>, usize)>,
    actions: Vec<Action>,
}

pub(super) unsafe fn retain(view: &View) -> Arc<Published> {
    Arc::increment_strong_count(view.owner);
    Arc::from_raw(view.owner)
}

#[no_mangle]
pub extern "C" fn training_trajectory_new() -> *mut Trajectory {
    Box::into_raw(Box::<Trajectory>::default())
}

#[no_mangle]
pub unsafe extern "C" fn training_trajectory_drop(ptr: *mut Trajectory) {
    drop(Box::from_raw(ptr))
}

impl Trajectory {
    pub(super) fn accepts(&self, before: &View, complete: bool, logp: f64) -> bool {
        self.boundary
            .as_ref()
            .is_none_or(|p| Arc::as_ptr(p) == before.owner)
            && (!complete || (logp.is_finite() && logp <= 0.))
    }

    pub(super) unsafe fn push(
        &mut self,
        before: &View,
        route: usize,
        after: &View,
        complete: bool,
        logp: f64,
    ) {
        let source = self.boundary.take().unwrap_or_else(|| retain(before));
        self.pending.push((source, route));
        self.boundary = Some(retain(after));
        if complete {
            self.actions.push(Action {
                path: std::mem::take(&mut self.pending),
                logp,
            });
        }
    }
}

// Bind the learner's positions to the executed path, not just to a count.
// The first token is the root ordinal. -1 denotes no selection (including
// cancel), 0 denotes empty submit. Picks use the original root option order.
#[no_mangle]
pub unsafe extern "C" fn training_trajectory_logps(
    t: &Trajectory,
    output: *mut f64,
    count: usize,
    path: *const i32,
    len: usize,
    select: u32,
    submit: u32,
    cancel: u32,
) -> bool {
    if !t.pending.is_empty() || t.actions.len() != count {
        return false;
    }
    let mut tokens = std::slice::from_raw_parts(path, len).iter().copied();
    for (i, a) in t.actions.iter().enumerate() {
        let (root, route) = &a.path[0];
        let ops = &root.frame.operations;
        let choice = !root.frame.selection.is_empty()
            && ops
                .iter()
                .all(|&op| op == select || op == submit || op == cancel);
        if !choice {
            if a.path.len() != 1
                || tokens.next() != Some(*route as i32)
                || tokens.next() != Some(-1)
            {
                return false;
            }
        } else {
            let ((last, end), picks) = a.path.split_last().unwrap();
            let final_op = last.frame.operations[*end];
            let n = if final_op == cancel && picks.is_empty() {
                -1
            } else if final_op == submit {
                picks.len() as i32
            } else {
                return false;
            };
            if tokens.next() != Some(0) || tokens.next() != Some(n) {
                return false;
            }
            for (prefix, index) in picks {
                let source = |p: &Published, k: usize| {
                    p.frame
                        .operands
                        .iter()
                        .find(|row| row[0] == k as i32)
                        .map(|row| row[3])
                };
                let Some(row) = source(prefix, *index) else {
                    return false;
                };
                let ordinal = ops
                    .iter()
                    .enumerate()
                    .filter(|(_, op)| **op == select)
                    .position(|(k, _)| source(root, k) == Some(row));
                if prefix.frame.operations[*index] != select
                    || ordinal.is_none()
                    || tokens.next() != ordinal.map(|n| n as i32)
                {
                    return false;
                }
            }
        }
        output.add(i).write(a.logp);
    }
    tokens.next().is_none()
}
