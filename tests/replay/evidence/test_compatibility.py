"""Build suffix tolerance must not admit other game releases."""

import pytest

from autospire.replay.validation.compatibility import LEGACY_BUILD_ALIAS, game_version_matches


@pytest.mark.parametrize("suffix", ["", "+41cef1ea", "+different-build"])
def test_game_release_accepts_any_build_suffix(suffix):
    assert game_version_matches({"build_id": "v0.111.0", "build_id_full": "v0.111.0" + suffix})


@pytest.mark.parametrize("version", ["v0.110.0", "v0.111.1", "0.1.0", "v0.111.00"])
def test_index_label_cannot_override_a_different_game_release(version):
    assert not game_version_matches({"build_id_full": version + "+other"}, "v0.111.0")


def test_legacy_alias_requires_index_corroboration():
    header = {"build_id": "0.1.0", "build_id_full": LEGACY_BUILD_ALIAS}
    assert game_version_matches(header, "v0.111.0")
    assert not game_version_matches(header)
    assert not game_version_matches(header, "v0.110.0")


def test_conflicting_and_missing_version_fields_fail():
    assert not game_version_matches({})
    assert not game_version_matches({"build_id": "v0.111.0", "build_id_full": "v0.110.0+abc"})
