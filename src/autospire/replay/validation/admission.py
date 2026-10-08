"""Source admission for verified replays and isolated unknown-environment candidates."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from autospire.replay.validation.compatibility import game_version_matches

NATIVE_CHARACTERS = frozenset({"IRONCLAD", "SILENT", "DEFECT", "NECROBINDER", "REGENT"})


@dataclass(frozen=True)
class ReplayAdmission:
    reason: str | None
    recorder_versions: tuple[int, ...]
    unknown_environment_headers: tuple[int, ...]

    @property
    def environment(self) -> str:
        return "unknown" if self.unknown_environment_headers else "declared_unmodified"

    @property
    def eligibility_version(self) -> int:
        # Training currently only accepts v1. v2 must remain an explicit,
        # separate candidate pool until its use has been evaluated.
        return 2 if self.unknown_environment_headers else 1


def admit_replay(
    logs: Sequence[Mapping[str, object]],
    listed_build: object = None,
    *,
    allow_unknown_environment: bool = False,
) -> ReplayAdmission:
    versions: list[int] = []
    unknown: list[int] = []

    def result(reason: str | None) -> ReplayAdmission:
        return ReplayAdmission(reason, tuple(sorted(set(versions))), tuple(unknown))

    if not logs or logs[0].get("t") != "header":
        return result("missing_header")
    for index, header in enumerate(logs):
        if header.get("t") != "header":
            continue
        version = header.get("replay_version")
        if type(version) is not int or version not in (6, 7):
            return result("unsupported_recorder_version")
        versions.append(version)
        if not game_version_matches(header, listed_build):
            return result("unsupported_version")
        if type(header.get("player_count")) is not int or header.get("player_count") != 1:
            return result("multiplayer")
        character = header.get("character")
        if not isinstance(character, str) or character not in NATIVE_CHARACTERS:
            return result("unsupported_character")
        if not isinstance(header.get("modifiers"), list):
            return result("unknown_run_modifiers")
        if header.get("modifiers") or header.get("game_mode") == "daily":
            return result("unsupported_run_modifiers")
        mode = header.get("game_mode")
        if not isinstance(mode, str) or mode not in {"standard", "custom"}:
            return result("unsupported_game_mode")
        mods = header.get("mods")
        if mods is None:
            unknown.append(index)
        elif not isinstance(mods, list) or any(
            not isinstance(mod, dict) or type(mod.get("affects_gameplay")) is not bool
            for mod in mods
        ):
            return result("invalid_mod_metadata")
        elif any(mod["affects_gameplay"] for mod in mods):
            return result("declared_gameplay_mod")
    if any(event.get("t") == "console" for event in logs):
        return result("excluded_console_commands")
    floor = logs[0].get("floor")
    if type(floor) is not int or floor != 0:
        return result("excluded_missing_run_start")
    initial = next((e for e in logs[1:] if e.get("t") not in {"deck", "map"}), {})
    if initial.get("t") == "resume":
        return result("excluded_missing_run_start")
    if logs[-1].get("t") != "end" or logs[-1].get("capture_status") != "complete":
        return result("incomplete_capture")
    if unknown and not allow_unknown_environment:
        return result("unknown_environment")
    return result(None)
