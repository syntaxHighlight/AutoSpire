"""Raw archive policy; no archived source is automatically training eligible."""

from functools import partial

from autospire.replay.ingestion import journal
from autospire.replay.ingestion.dataset import Dataset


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
    manifest_name = "archive-manifest.json"
    success = "archived"
    rejected = "out_of_scope"
    default_reason = "archived"
    terminal = {"archived", "out_of_scope", "unavailable", "outside_time_window"}
    metadata = staticmethod(source_metadata)
    refresh_metadata = True

    def __init__(self, args):
        self.game_version = args.game_version
        self.versions = tuple(getattr(args, "recorder_version", None) or (6, 7))
        self.old_version_limit = getattr(args, "old_version_streak", 50)
        if self.old_version_limit < 0:
            raise ValueError("invalid_old_version_streak")
        if set(self.versions) != {7}:
            self.old_version_limit = 0
        self.journal_factory = partial(journal.ArchiveJournal, recorder_versions=self.versions)
        self.manifest = dict(
            purpose="raw_archive_only",
            game_version=self.game_version,
            recorder_versions=list(self.versions),
            submitted_since=args.submitted_since,
            training_eligible=False,
        )

    def recheck(self, value):
        # A changed scope must reconsider prior scope rejections as well as successes.
        return (
            value.get("reason") == "outside_recorder_versions"
            and value.get("header", {}).get("replay_version") in self.versions
        )

    @staticmethod
    def is_older(value):
        version = value.get("header", {}).get("replay_version")
        return (
            value.get("status") == "out_of_scope"
            and value.get("reason") == "outside_recorder_versions"
            and type(version) is int
            and version < 7
        )

    @staticmethod
    def manifest_row(row, value):
        return dict(row, **value)

    def additional_manifests(self, rows):
        return {
            "candidates-manifest.json": dict(
                purpose="replay_candidates",
                build_id=self.game_version,
                sampling="Source screening only; engine validation required",
                training_eligible=False,
                runs=[row for row in rows if row.get("screening", {}).get("status") == "ready"],
            )
        }


def collect_archive(args):
    Dataset(args, ArchivePolicy(args)).run()
