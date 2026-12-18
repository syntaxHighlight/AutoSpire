//! One immutable publication per decision, plus the final boundary.
use super::session::{Published, View};
use std::sync::Arc;

struct Action {
    // The frame's borrowed columns stay live until the trajectory is released.
    _before: Arc<Published>,
    route: usize,
    logp: f64,
}

#[derive(Default)]
pub struct Trajectory {
    pub(super) boundary: Option<Arc<Published>>,
    actions: Vec<Action>,
}

pub(super) unsafe fn retain(view: &View) -> Arc<Published> {
    Arc::increment_strong_count(view.owner);
    Arc::from_raw(view.owner)
}

impl Trajectory {
    pub(super) fn accepts(&self, before: &View, logp: f64) -> bool {
        self.boundary
            .as_ref()
            .is_none_or(|p| Arc::as_ptr(p) == before.owner)
            && logp.is_finite()
            && logp <= 0.
    }

    pub(super) unsafe fn push(
        &mut self,
        before: &View,
        route: usize,
        after: Arc<Published>,
        logp: f64,
    ) {
        let source = self
            .boundary
            .replace(after)
            .unwrap_or_else(|| retain(before));
        self.actions.push(Action {
            _before: source,
            route,
            logp,
        });
    }
}

// Bind each probability to the ordinal actually executed in that decision.
#[no_mangle]
pub unsafe extern "C" fn training_trajectory_logps(
    t: &Trajectory,
    output: *mut f64,
    count: usize,
    routes: *const i32,
) -> bool {
    if t.actions.len() != count {
        return false;
    }
    for (i, action) in t.actions.iter().enumerate() {
        if usize::try_from(*routes.add(i)) != Ok(action.route) {
            return false;
        }
        output.add(i).write(action.logp);
    }
    true
}
