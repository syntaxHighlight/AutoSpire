"""Mixed-format sources cannot hide modified segments or enter training implicitly."""

import pytest

from autospire.replay.validation.admission import admit_replay
from autospire.training.data.input import eligible_rows


def header(version=7, **extra):
    result = dict(t="header", replay_version=version, build_id_full="v0.111.0+41cef1ea",
                  player_count=1, character="IRONCLAD", game_mode="standard", modifiers=[], floor=0)
    if version == 7:
        result["mods"] = []
    return dict(result, **extra)


def logs(*headers):
    return [*headers, {"t": "end", "capture_status": "complete"}]


def test_v7_remains_eligible_with_existing_marker():
    admission = admit_replay(logs(header()))
    assert admission.reason is None
    assert admission.eligibility_version == 1
    assert admission.environment == "declared_unmodified"


def test_v6_environment_requires_explicit_candidate_opt_in():
    source = logs(header(6))
    assert admit_replay(source).reason == "unknown_environment"
    admission = admit_replay(source, allow_unknown_environment=True)
    assert admission.reason is None
    assert admission.eligibility_version == 2
    assert admission.unknown_environment_headers == (0,)
    with pytest.raises(ValueError, match="Reconvert dataset"):
        eligible_rows([{"samples": 10, "replay_eligibility_version": admission.eligibility_version}])


def test_mixed_version_headers_preserve_unknown_prefix():
    admission = admit_replay(logs(header(6), header(7)), allow_unknown_environment=True)
    assert admission.reason is None
    assert admission.recorder_versions == (6, 7)
    assert admission.environment == "unknown"
    assert admission.eligibility_version == 2


@pytest.mark.parametrize("changed,reason", [
    ({"mods": [{"affects_gameplay": True}]}, "declared_gameplay_mod"),
    ({"modifiers": ["extra"]}, "unsupported_run_modifiers"),
    ({"build_id_full": "v0.110.0+41cef1ea"}, "unsupported_version"),
    ({"replay_version": 5}, "unsupported_recorder_version"),
    ({"mods": [{"id": "unknown"}]}, "invalid_mod_metadata"),
    ({"mods": "unknown"}, "invalid_mod_metadata"),
])
def test_unknown_environment_opt_in_never_hides_later_bad_headers(changed, reason):
    admission = admit_replay(logs(header(6), header(7, **changed)), allow_unknown_environment=True)
    assert admission.reason == reason


def test_console_anywhere_excludes_source_and_missing_start_still_excluded():
    source = logs(header(6), {"t": "console"}, header())
    assert admit_replay(source, allow_unknown_environment=True).reason == "excluded_console_commands"
    source = logs(header(6, floor=3))
    assert admit_replay(source, allow_unknown_environment=True).reason == "excluded_missing_run_start"


def test_incomplete_capture_remains_excluded():
    source = logs(header(6))
    source[-1]["capture_status"] = "truncated"
    assert admit_replay(source, allow_unknown_environment=True).reason == "incomplete_capture"
