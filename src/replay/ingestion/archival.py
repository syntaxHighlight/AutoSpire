"""Raw archive policy; no archived source is automatically training eligible."""

from collections.abc import Mapping
from functools import partial

from replay.ingestion import journal
from replay.ingestion.dataset import Dataset


def source_metadata(checker):
    return {
        "header": checker.header,
        "events": checker.events,
        "console_events": checker.console_events,
        "has_end": bool(checker.last and checker.last["t"] == "end"),
        "capture_status": checker.last.get("capture_status") if checker.last else None,
        "training_eligible": False,
        "eligibility_assessed": False,
        "screening": dict(checker.screening),
    }


class ArchivePolicy:
    lock_name = "archive.lock"
    state_name = "archive-state.json"
    success = "archived"
    rejected = "out_of_scope"
    default_reason = "archived"
    terminal = {"archived", "out_of_scope", "unavailable", "outside_time_window"}
    metadata = staticmethod(source_metadata)

    def __init__(self, args):
        self.game_version = args.game_version
        self.versions = tuple(getattr(args, "recorder_version", None) or (6, 7))
        self.old_version_limit = getattr(args, "old_version_streak", 50)
        if self.old_version_limit < 0:
            raise ValueError("invalid_old_version_streak")
        if set(self.versions) != {7}:
            self.old_version_limit = 0
        self.journal_factory = partial(journal.ArchiveJournal, recorder_versions=self.versions)

    def recheck(self, value):
        # A changed scope must reconsider prior scope rejections as well as successes.
        return (
            value.get("reason") == "outside_recorder_versions"
            and value.get("header", {}).get("replay_version") in self.versions
        )

    def retained_reason(self, value: Mapping[str, object]) -> str | None:
        header = value.get("header")
        version = header.get("replay_version") if isinstance(header, dict) else None
        if version is not None and version not in self.versions:
            return "outside_recorder_versions"
        return None

    @staticmethod
    def needs_metadata(value: Mapping[str, object]) -> bool:
        screening = value.get("screening")
        if not value.get("header") or not isinstance(screening, dict):
            return True
        version = screening.get("screening_version")
        return not isinstance(version, int) or version < 2

    @staticmethod
    def is_older(value):
        version = value.get("header", {}).get("replay_version")
        return (
            value.get("status") == "out_of_scope"
            and value.get("reason") == "outside_recorder_versions"
            and type(version) is int
            and version < 7
        )


def collect_archive(args):
    Dataset(args, ArchivePolicy(args)).run()
