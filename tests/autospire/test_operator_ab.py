"""Automated smoke and CLI help tests for `autospire.bench.operator_ab`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autospire.bench import operator_ab


def test_operator_ab_help_matches_registered_benchmarks(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        operator_ab.main(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    expected_list = ",".join(operator_ab._BENCHMARKS)
    assert expected_list in help_text
    for stale in ("a4_ffn", "a10"):
        assert stale not in help_text


def test_operator_ab_quick_cpu_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    json_out = tmp_path / "operator_ab.json"
    rc = operator_ab.main(["--quick", "--device", "cpu", "--json-out", str(json_out)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "Device: cpu" in stdout
    rows = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(rows) >= len(operator_ab._BENCHMARKS)
    assert all(row["parity_ok"] is True for row in rows)
    groups = {row["group"] for row in rows}
    assert {
        "A5_token_bag_fb",
        "owner_tag_tail_fb",
        "action_refs_fb",
        "A4_grouped_tile",
        "A7_q1_readout_fwd",
        "A7_q1_readout_fb",
        "A9_policy_loss_fb",
        "A9_critic_loss_fb",
    } <= groups
