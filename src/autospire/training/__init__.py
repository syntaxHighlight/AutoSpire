"""Whole-run Route B training, fixed-input updates, and training tools."""

from autospire.config import normalize_character_name

TRANSIENT_TRAINING_EVENT_TYPES = ("rloo_rollout_progress", "rloo_evaluation_progress")
DASHBOARD_EVENT_TYPES = (
    "rloo_started",
    "rloo_round_committed",
    "rloo_evaluation",
    "rloo_evaluation_restored",
    "rloo_evaluation_summary",
    "rloo_curriculum",
    "rloo_checkpoint_synced",
    "rloo_completed",
    "bootstrap_started",
    "bootstrap_epoch_committed",
    "bootstrap_completed",
)

_CHARACTERS = {
    "IRONCLAD": "铁甲战士",
    "SILENT": "静默猎手",
    "DEFECT": "故障机器人",
    "REGENT": "储君",
    "NECROBINDER": "亡灵契约师",
    "FOOL": "愚者",
}


def character_label(character: str) -> str:
    return _CHARACTERS.get(normalize_character_name(character), character)
