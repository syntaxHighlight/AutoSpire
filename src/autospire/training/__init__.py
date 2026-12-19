"""Whole-run Route B training, fixed-input updates, and training tools."""

TRANSIENT_TRAINING_EVENT_TYPES = ("rloo_rollout_progress", "rloo_evaluation_progress")
DASHBOARD_EVENT_TYPES = (
    "rloo_started", "rloo_round_committed", "rloo_evaluation", "rloo_evaluation_restored", "rloo_checkpoint_synced",
)
