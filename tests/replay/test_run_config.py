import json
from pathlib import Path

import pytest
import yaml

from replay.config import load_config


def write_config(root: Path, **updates: object) -> Path:
    config = {
        "engine": "engine",
        "dotnet": "runtime/dotnet",
        "output": "results",
        "sources": [{"name": "v6", "manifest": "sources/v6.json"}],
    } | updates
    path = root / "nested" / "run.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_compact_wire_profile_is_explicit_and_validated(tmp_path: Path) -> None:
    path = write_config(tmp_path, replay_wire_profile='compact_v1')
    assert load_config(path, {}, root=tmp_path)['replay_wire_profile'] == 'compact_v1'
    path = write_config(tmp_path, replay_wire_profile='unknown')
    with pytest.raises(ValueError, match='unsupported replay wire profile'):
        load_config(path, {}, root=tmp_path)


def test_search_reuse_requires_explicit_boolean_opt_in(tmp_path: Path) -> None:
    assert load_config(write_config(tmp_path), {}, root=tmp_path)['search_reuse'] is False
    assert load_config(write_config(tmp_path, search_reuse=True), {}, root=tmp_path)['search_reuse'] is True
    for value in ('true', 1, None):
        with pytest.raises(ValueError, match='search_reuse'):
            load_config(write_config(tmp_path, search_reuse=value), {}, root=tmp_path)


def test_defaults_and_paths_are_relative_to_project_root(tmp_path: Path) -> None:
    path = write_config(tmp_path)
    config = load_config(path.relative_to(tmp_path), {}, root=tmp_path)
    assert config == {
        "engine": str(tmp_path / "engine"),
        "dotnet": str(tmp_path / "runtime/dotnet"),
        "output": str(tmp_path / "results"),
        "sources": [{
            "name": "v6",
            "manifest": str(tmp_path / "sources/v6.json"),
            "allow_unknown_environment": False,
        }],
        "workers": 2,
        "worker_timeout": 180,
        "recovery": "auto",
        "reload_limit": 8,
        "search_limit": 32,
        "backtrack_limit": 256,
        "include_noncombat": True,
        "reuse": True,
        "diagnostics": "off",
        "initialization": "off",
        "initialization_history": "auto",
        "session_reuse": False,
        "search_reuse": False,
        "cache_adjacent": False,
        "probe_cache": None,
        "replay_evidence_profile": "full",
        "replay_wire_profile": "full",
        "output_mode": "single",
        "snapshot_store": None,
    }
    json.dumps(config)


def test_overrides_preserve_explicit_false_and_ignore_none(tmp_path: Path) -> None:
    path = write_config(tmp_path, workers=3, include_noncombat=True)
    config = load_config(path, {
        "workers": None,
        "include_noncombat": False,
        "reuse": False,
        "reload_limit": 1,
        "search_limit": 0,
        "output": Path("override"),
        "recovery": "off",
        "worker_timeout": 0.5,
    }, root=tmp_path)
    assert config["workers"] == 3
    assert config["include_noncombat"] is False
    assert config["reuse"] is False
    assert config["reload_limit"] == 1
    assert config["search_limit"] == 0
    assert config["output"] == str(tmp_path / "override")
    assert config["recovery"] == "off"
    assert config["worker_timeout"] == 0.5


@pytest.mark.parametrize(("key", "value", "message"), [
    ("workers", True, "workers"),
    ("workers", 0, "workers"),
    ("workers", 1.5, "workers"),
    ("reload_limit", False, "reload_limit"),
    ("reload_limit", 0, "reload_limit"),
    ("reload_limit", -1, "reload_limit"),
    ("search_limit", -1, "search_limit"),
    ("search_limit", True, "search_limit"),
    ("search_limit", 1.5, "search_limit"),
    ("worker_timeout", True, "worker_timeout"),
    ("worker_timeout", 0, "worker_timeout"),
    ("worker_timeout", float("inf"), "worker_timeout"),
    ("worker_timeout", float("nan"), "worker_timeout"),
    ("include_noncombat", "false", "include_noncombat"),
    ("reuse", 1, "reuse"),
    ("recovery", "on", "recovery"),
    ("engine", "", "engine"),
    ("dotnet", 123, "dotnet"),
    ("output", None, "output"),
    ("sources", [], "sources"),
    ("sources", {}, "sources"),
    ("unexpected", 1, "unknown keys"),
])
def test_invalid_config(tmp_path: Path, key: str, value: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_config(write_config(tmp_path, **{key: value}), {}, root=tmp_path)


@pytest.mark.parametrize("sources", [
    [None],
    [{"name": "../outside", "manifest": "one"}],
    [{"name": "", "manifest": "one"}],
    [{"name": "safe", "manifest": ""}],
    [{"name": "safe"}],
    [{"name": "safe", "manifest": "one", "allow_unknown_environment": "false"}],
    [{"name": "safe", "manifest": "one", "unknown": True}],
    [{"name": "same", "manifest": "one"}, {"name": "same", "manifest": "two"}],
])
def test_invalid_source_configs(tmp_path: Path, sources: object) -> None:
    with pytest.raises(ValueError):
        load_config(write_config(tmp_path, sources=sources), {}, root=tmp_path)


def test_multiple_sources_and_absolute_paths(tmp_path: Path) -> None:
    absolute = tmp_path / "absolute.json"
    path = write_config(tmp_path, sources=[
        {"name": "v6", "manifest": str(absolute), "allow_unknown_environment": True},
        {"name": "v7", "manifest": "v7.json"},
    ])
    config = load_config(path, {}, root=tmp_path)
    assert config["sources"][0]["manifest"] == str(absolute)
    assert config["sources"][0]["allow_unknown_environment"] is True
    assert config["sources"][1]["manifest"] == str(tmp_path / "v7.json")


def test_unknown_override_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="replay overrides.*unknown keys"):
        load_config(write_config(tmp_path), {"workres": 4}, root=tmp_path)


def test_profiles_path_resolves_and_cli_can_override(tmp_path: Path) -> None:
    path = write_config(tmp_path, profiles="data/profiles.json")
    assert load_config(path, {}, root=tmp_path)["profiles"] == str(
        tmp_path / "data/profiles.json"
    )
    assert load_config(path, {"profiles": Path("override.json")}, root=tmp_path)["profiles"] == str(
        tmp_path / "override.json"
    )


@pytest.mark.parametrize("value", ["", 1, False])
def test_invalid_profiles_path(tmp_path: Path, value: object) -> None:
    with pytest.raises(ValueError, match="profiles"):
        load_config(write_config(tmp_path, profiles=value), {}, root=tmp_path)


def test_missing_required_keys(tmp_path: Path) -> None:
    path = tmp_path / "run.yaml"
    path.write_text("workers: 2", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required keys.*dotnet.*engine.*output.*sources"):
        load_config(path, {}, root=tmp_path)


@pytest.mark.parametrize("content", ["", "- list", "key: [invalid"])
def test_invalid_yaml_reports_error(tmp_path: Path, content: str) -> None:
    path = tmp_path / "run.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path, {}, root=tmp_path)


def test_missing_config_reports_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot read replay config.*missing.yaml"):
        load_config(Path("missing.yaml"), {}, root=tmp_path)


def test_legacy_rerun_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='unknown keys'):
        load_config(write_config(tmp_path), dict(rerun_from=Path('old')), root=tmp_path)


@pytest.mark.parametrize('overrides', [
    {'run_hash': ['a']}, {'rerun_from': 'old', 'run_hash': ['../bad']},
    {'rerun_from': 'old', 'run_hash': 'a'}, {'diagnostics': 'unknown'},
])
def test_invalid_debug_selection(tmp_path, overrides):
    with pytest.raises(ValueError):
        load_config(write_config(tmp_path), overrides, root=tmp_path)


def test_initialization_history_path_is_optional_and_root_relative(tmp_path: Path) -> None:
    path = write_config(tmp_path)
    config = load_config(path, {'initialization': 'infer', 'initialization_history': 'previous-batch'}, root=tmp_path)
    assert config['initialization_history'] == str(tmp_path / 'previous-batch')
    assert load_config(path, {}, root=tmp_path)['initialization_history'] == 'auto'
    assert load_config(path, {'initialization_history': 'off'}, root=tmp_path)['initialization_history'] == 'off'


def test_session_reuse_requires_fixed_inference_history(tmp_path):
    path = write_config(tmp_path)
    with pytest.raises(ValueError, match='fixed history'):
        load_config(path, {'initialization': 'infer', 'session_reuse': True}, root=tmp_path)
    result = load_config(path, {'initialization': 'infer', 'session_reuse': True,
                               'initialization_history': 'off'}, root=tmp_path)
    assert result['session_reuse'] is True


def test_session_reuse_accepts_five_workers(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path), {
        'workers': 5, 'session_reuse': True, 'initialization': 'infer',
        'initialization_history': 'off',
    }, root=tmp_path)
    assert config['workers'] == 5


@pytest.mark.parametrize('value', [True, False])
def test_extra_verification_setting_is_no_longer_a_batch_option(tmp_path, value):
    with pytest.raises(ValueError, match='unknown keys'):
        load_config(write_config(tmp_path, verify=value), {}, root=tmp_path)
