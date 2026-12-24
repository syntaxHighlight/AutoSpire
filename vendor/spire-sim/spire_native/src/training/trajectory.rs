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
    // Bind each probability to the ordinal actually executed in that decision.
    pub(crate) fn logps(&self, routes: &[i32]) -> Option<Vec<f64>> {
        if self.actions.len() != routes.len() {
            return None;
        }
        let mut output = Vec::with_capacity(routes.len());
        for (action, &route) in self.actions.iter().zip(routes) {
            if usize::try_from(route) != Ok(action.route) {
                return None;
            }
            output.push(action.logp);
        }
        Some(output)
    }
}
