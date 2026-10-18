"""Training candidate policy; acquisition does not imply engine validation."""

from autospire.replay.ingestion import journal
from autospire.replay.ingestion.dataset import Dataset


class CandidatePolicy:
    game_version = "v0.111.0"
    lock_name = "download.lock"
    state_name = "screening.json"
    manifest_name = "manifest.json"
    success = "ready"
    rejected = "rejected"
    default_reason = "eligible"
    terminal = {"ready", "rejected", "unavailable"}
    journal_factory = journal.TrainingJournal
    manifest = {
        "build_id": game_version,
        "sampling": "All discovered single-player candidates; "
        "source screening only, engine validation required",
    }

    @staticmethod
    def recheck(value):
        return (
            value.get("reason") == "unsupported_version"
            and value.get("replay_version") == 7
            and value.get("screening_version", 1) < 2
        )

    @staticmethod
    def metadata(checker):
        value = {
            name: checker.header.get(name)
            for name in ("build_id_full", "replay_version", "build_id", "mods", "modifiers")
        }
        value["screening_version"] = 2
        if checker.last and checker.last.get("t") == "end":
            value["capture_status"] = checker.last.get("capture_status")
        return value

    @staticmethod
    def manifest_row(row, value):
        return dict(row, **{k: value[k] for k in ("path", "sha256", "bytes")})


def collect_candidates(args):
    Dataset(args, CandidatePolicy()).run()
