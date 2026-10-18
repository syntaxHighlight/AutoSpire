"""Acquisition contracts exercised through the public local commands."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

from autospire.replay.ingestion import acquisition, archive, download


def source(version=7, **extra):
    header = dict(
        t="header",
        build_id="v0.111.0",
        build_id_full="v0.111.0+test",
        replay_version=version,
        player_count=1,
        mods=[],
        modifiers=[],
        game_mode="standard",
        floor=0,
    )
    header.update(extra)
    return json.dumps(header).encode() + b'\n{"t":"end","capture_status":"complete"}\n'


def setup(tmp_path, monkeypatch, payloads):
    rows = {
        f"{i:016x}": dict(run_hash=f"{i:016x}", build_id="v0.111.0")
        for i in range(1, len(payloads) + 1)
    }
    acquisition.save(
        tmp_path / "index.json",
        dict(
            filters={"build_id": "v0.111.0", "players": 1},
            runs=rows,
            complete=True,
            page=1,
            **{"pass": 2},
        ),
    )
    requests = []

    class Client:
        rate = 15
        api_key = None

        def __init__(self, *args, journal_factory, **kwargs):
            self.factory = journal_factory

        def request(self, route, **kwargs):
            requests.append(route)
            if route.startswith("/api/replays?"):
                return (
                    json.dumps(
                        dict(runs=list(rows.values()), total=len(rows), per_page=100)
                    ).encode(),
                    None,
                    {},
                    False,
                )
            body = payloads[int(route.split("/")[-2], 16) - 1]
            if isinstance(body, Exception):
                raise body
            checker = self.factory(kwargs["listed_build"])
            checker.feed(body)
            checker.reason = checker.reason or checker.finish()
            return body, checker, {}, bool(checker.reason)

    monkeypatch.setattr(acquisition, "Client", Client)
    return rows, requests


def run(monkeypatch, path, mode="download", *extra):
    argv = [mode, "--output", str(path)]
    if mode == "archive":
        argv += ["--game-version", "v0.111.0"]
    monkeypatch.setattr(sys, "argv", [*argv, *extra])
    (download if mode == "download" else archive).main()


def read(path, name):
    return json.loads((path / name).read_text())


def test_archive_screens_retained_sources_and_rebuilds_candidates(tmp_path, monkeypatch):
    good = source()
    console = good.replace(b'{"t":"end"', b'{"t":"console"}\n{"t":"end"')
    incomplete = good.replace(b'"complete"', b'"truncated"')
    unknown = source(mods=[{}])
    rows, requests = setup(tmp_path, monkeypatch, [good, console, incomplete, unknown])
    run(monkeypatch, tmp_path, "archive", "--recorder-version", "7")
    state = read(tmp_path, "archive-state.json")
    assert [value["status"] for value in state.values()] == ["archived"] * 4
    screening = {key: value["screening"] for key, value in state.items()}
    keys = list(rows)
    assert screening[keys[0]]["status"] == "ready"
    assert screening[keys[1]]["reason"] == "excluded_console_commands"
    assert screening[keys[2]]["reason"] == "incomplete_capture"
    assert screening[keys[3]]["status"] == "pending"
    candidates = read(tmp_path, "candidates-manifest.json")
    assert [row["run_hash"] for row in candidates["runs"]] == keys[:1]
    assert candidates["training_eligible"] is False
    for key, value in state.items():
        assert (
            gzip.decompress(Path(value["path"]).read_bytes())
            == [good, console, incomplete, unknown][keys.index(key)]
        )
        del value["screening"]  # Simulate archives created before integrated screening.
    acquisition.save(tmp_path / "archive-state.json", state)
    requests.clear()
    run(monkeypatch, tmp_path, "archive", "--recorder-version", "7")
    assert requests == []
    assert read(tmp_path, "candidates-manifest.json") == candidates
    assert all("screening" in row for row in read(tmp_path, "archive-state.json").values())
    Path(state[keys[0]]["path"]).write_bytes(b"corrupt")
    run(monkeypatch, tmp_path, "archive", "--max-downloads", "0")
    assert read(tmp_path, "candidates-manifest.json")["runs"] == []


@pytest.mark.parametrize(
    "mode,state_name,success",
    [
        ("download", "screening.json", "ready"),
        ("archive", "archive-state.json", "archived"),
    ],
)
def test_resume_repairs_missing_and_corrupt_sources(
    tmp_path, monkeypatch, mode, state_name, success
):
    raw = source()
    rows, requests = setup(tmp_path, monkeypatch, [raw, raw])
    missing = tmp_path / "missing.gz"
    corrupt = tmp_path / "corrupt.gz"
    corrupt.write_bytes(b"broken gzip")
    acquisition.save(
        tmp_path / state_name,
        {
            key: dict(status=success, path=str(path), sha256=hashlib.sha256(raw).hexdigest())
            for key, path in zip(rows, (missing, corrupt))
        },
    )
    run(monkeypatch, tmp_path, mode)
    assert len(requests) == 2
    state = read(tmp_path, state_name)
    assert all(v["status"] == success for v in state.values())
    assert all(gzip.decompress(Path(v["path"]).read_bytes()) == raw for v in state.values())
    requests.clear()
    run(monkeypatch, tmp_path, mode)
    assert requests == []  # Locks released and verified files reused on the next run.


def test_bad_external_cache_falls_back_and_does_not_replace_cache(tmp_path, monkeypatch):
    rows, requests = setup(tmp_path, monkeypatch, [source()])
    cached = tmp_path / "cached.gz"
    cached.write_bytes(b"bad cache")
    cache = tmp_path / "cache.json"
    acquisition.save(
        cache, {"runs": [dict(run_hash=next(iter(rows)), path=str(cached), sha256="bad")]}
    )
    run(monkeypatch, tmp_path, "download", "--cache-manifest", str(cache))
    value = next(iter(read(tmp_path, "screening.json").values()))
    assert value["status"] == "ready"
    assert value["cache_error"]
    assert len(requests) == 1
    assert cached.read_bytes() == b"bad cache"


def test_v7_archive_scope_can_narrow_and_expand_without_losing_files(tmp_path, monkeypatch):
    _, requests = setup(tmp_path, monkeypatch, [source(6), source(7)])
    run(monkeypatch, tmp_path, "archive")
    assert len(read(tmp_path, "archive-manifest.json")["runs"]) == 2
    requests.clear()
    run(monkeypatch, tmp_path, "archive", "--recorder-version", "7")
    manifest = read(tmp_path, "archive-manifest.json")
    assert manifest["recorder_versions"] == [7]
    assert [r["header"]["replay_version"] for r in manifest["runs"]] == [7]
    assert requests == []
    assert len(list((tmp_path / "raw").glob("*.gz"))) == 2
    run(monkeypatch, tmp_path, "archive")
    assert len(read(tmp_path, "archive-manifest.json")["runs"]) == 2
    assert requests == []


def test_v7_only_archive_retains_console_without_training_admission(tmp_path, monkeypatch, capsys):
    raw = source(7).replace(b'{"t":"end"', b'{"t":"console"}\n{"t":"end"')
    setup(tmp_path, monkeypatch, [source(6), raw])
    run(monkeypatch, tmp_path, "archive", "--recorder-version", "7")
    manifest = read(tmp_path, "archive-manifest.json")
    assert manifest["training_eligible"] is False
    assert len(manifest["runs"]) == 1
    assert manifest["runs"][0]["console_events"] == 1
    assert json.loads(capsys.readouterr().out)["counts"] == {"out_of_scope": 1, "archived": 1}


def test_download_budget_is_shared_and_later_cache_still_processed(tmp_path, monkeypatch, capsys):
    rows, requests = setup(tmp_path, monkeypatch, [source()] * 4)
    cached = tmp_path / "cached.gz"
    cached.write_bytes(gzip.compress(source()))
    cache = tmp_path / "cache.json"
    acquisition.save(
        cache,
        {
            "runs": [
                dict(
                    run_hash=list(rows)[-1],
                    path=str(cached),
                    sha256=hashlib.sha256(source()).hexdigest(),
                )
            ]
        },
    )
    run(
        monkeypatch,
        tmp_path,
        "download",
        "--workers",
        "2",
        "--max-downloads",
        "1",
        "--cache-manifest",
        str(cache),
    )
    assert len(requests) == 1
    assert len(read(tmp_path, "manifest.json")["runs"]) == 2
    assert json.loads(capsys.readouterr().out)["phase"] == "download_budget_reached"


def test_archive_refresh_discovers_new_sources(tmp_path, monkeypatch):
    rows, requests = setup(tmp_path, monkeypatch, [source(), source()])
    index = read(tmp_path, "index.json")
    index["runs"] = {next(iter(rows)): next(iter(rows.values()))}
    acquisition.save(tmp_path / "index.json", index)
    run(monkeypatch, tmp_path, "archive", "--refresh-index", "--recorder-version", "7")
    assert len(read(tmp_path, "archive-manifest.json")["runs"]) == 2
    assert sum(r.startswith("/api/replays?") for r in requests) == 2


def test_unavailable_is_terminal_and_errors_remain_retryable(tmp_path, monkeypatch, capsys):
    setup(tmp_path, monkeypatch, [ValueError("http_404_curl_0"), ValueError("missing_end")])
    run(monkeypatch, tmp_path)
    state = read(tmp_path, "screening.json")
    assert state["0000000000000001"]["status"] == "unavailable"
    assert state["0000000000000002"]["status"] == "pending"
    assert json.loads(capsys.readouterr().out)["phase"] == "finished_with_pending"
    _, requests = setup(tmp_path, monkeypatch, [source(), source()])
    run(monkeypatch, tmp_path)
    assert requests == ["/api/runs/0000000000000002/replay"]


def test_consecutive_errors_preserve_all_completed_batch_results(tmp_path, monkeypatch, capsys):
    setup(tmp_path, monkeypatch, [ValueError("missing_end")] * 8)
    with pytest.raises(RuntimeError, match="Five consecutive"):
        run(monkeypatch, tmp_path, "download", "--workers", "4")
    assert len(read(tmp_path, "screening.json")) == 8
    assert "连续失败，已暂停" in capsys.readouterr().err
    assert not (tmp_path / "progress.json").exists()


def test_dataset_modes_cannot_overwrite_each_other(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch, [source()])
    run(monkeypatch, tmp_path)
    manifest = (tmp_path / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="dataset_policy_mismatch"):
        run(monkeypatch, tmp_path, "archive")
    assert (tmp_path / "manifest.json").read_bytes() == manifest


def test_imported_index_hash_is_validated_before_file_access(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch, [])
    index = read(tmp_path, "index.json")
    index["runs"] = {"../escape": {"run_hash": "../escape", "build_id": "v0.111.0"}}
    acquisition.save(tmp_path / "index.json", index)
    with pytest.raises(ValueError, match="invalid_run_hash"):
        run(monkeypatch, tmp_path)
    assert not (tmp_path / "manifest.json").exists()


def dated_setup(tmp_path, monkeypatch, payloads):
    rows, requests = setup(tmp_path, monkeypatch, payloads)
    for position, row in enumerate(rows.values()):
        row["submitted_at"] = f"2026-10-{20 - position:02d}T00:00:00Z"
    index = read(tmp_path, "index.json")
    # Persist in the opposite order to ensure ordering is not inherited from JSON.
    index["runs"] = dict(reversed(list(rows.items())))
    acquisition.save(tmp_path / "index.json", index)
    return requests


def test_old_version_streak_stops_and_resume_can_disable_it(tmp_path, monkeypatch, capsys):
    requests = dated_setup(tmp_path, monkeypatch, [source(7), source(6), source(5), source(7)])
    args = ("--recorder-version", "7", "--workers", "1", "--old-version-streak", "2")
    run(monkeypatch, tmp_path, "archive", *args)
    assert len(requests) == 3
    assert "0000000000000004" not in read(tmp_path, "archive-state.json")
    summary = json.loads(capsys.readouterr().out)
    assert summary["phase"] == "old_version_boundary_reached"
    assert summary["early_stop"]["unprocessed"] == 1
    assert read(tmp_path, "archive-manifest.json")["acquisition_stop"]["exhaustive"] is False
    requests.clear()
    run(monkeypatch, tmp_path, "archive", *args)
    assert not requests  # Prior confirmed old records still establish the same stop.
    run(monkeypatch, tmp_path, "archive", "--recorder-version", "7", "--old-version-streak", "0")
    assert requests == ["/api/runs/0000000000000004/replay"]
    assert len(read(tmp_path, "archive-manifest.json")["runs"]) == 2
    assert read(tmp_path, "archive-manifest.json")["acquisition_stop"] is None


@pytest.mark.parametrize(
    "middle", [source(7), source(8), ValueError("http_404_curl_0"), ValueError("missing_end")]
)
def test_newer_version_or_unknown_outcome_breaks_old_streak(tmp_path, monkeypatch, middle):
    requests = dated_setup(tmp_path, monkeypatch, [source(6), middle, source(6), source(7)])
    run(
        monkeypatch,
        tmp_path,
        "archive",
        "--recorder-version",
        "7",
        "--workers",
        "1",
        "--old-version-streak",
        "2",
    )
    assert len(requests) == 4
    assert read(tmp_path, "archive-manifest.json")["acquisition_stop"] is None


def test_missing_dates_cannot_trigger_early_stop(tmp_path, monkeypatch):
    _, requests = setup(tmp_path, monkeypatch, [source(6), source(6), source(7)])
    run(
        monkeypatch,
        tmp_path,
        "archive",
        "--recorder-version",
        "7",
        "--workers",
        "1",
        "--old-version-streak",
        "2",
    )
    assert len(requests) == 3


def test_new_v7_in_same_inflight_batch_resets_boundary(tmp_path, monkeypatch):
    requests = dated_setup(
        tmp_path, monkeypatch, [source(6), source(6), source(6), source(7), source(7)]
    )
    run(
        monkeypatch,
        tmp_path,
        "archive",
        "--recorder-version",
        "7",
        "--workers",
        "4",
        "--old-version-streak",
        "2",
    )
    assert len(requests) == 5
    assert len(read(tmp_path, "archive-manifest.json")["runs"]) == 2
