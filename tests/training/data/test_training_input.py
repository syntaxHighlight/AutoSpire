"""Prepared replay input is the common surface for training and validation passes."""

import gzip
import json
import random
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest

from autospire.monitoring.terminal import TrainingUI
from autospire.training.data import cache, preflight, streams
from autospire.training.data.input import InputOptions, TrainingInput
from autospire.training.data.streams import ResumableShuffle


def dataset(directory):
    fixture = json.loads((Path(__file__).parents[2] / "fixtures/protocol/card-selection.json").read_text())
    (directory / "converted").mkdir()
    rows = []
    for index in range(4):
        name = str(index)
        rows.append({
            "run_hash": name, "player_group": name, "seed_hash": name,
            "samples": 3, "ascension": index, "replay_eligibility_version": 1,
        })
        with gzip.open(directory / "converted" / f"{name}.samples.jsonl.gz", "wt") as target:
            for _ in range(3):
                target.write(json.dumps({
                    "observation": fixture["before"], "action": fixture["action"],
                }) + "\n")
    (directory / "conversion-summary.json").write_text(json.dumps(rows))
    return InputOptions(directory, cache_workers=1, shuffle_buffer=2)


@pytest.mark.parametrize("mode", ["buffered", "global"])
def test_prepared_input_resume_and_validation_share_counts_and_split(tmp_path, mode):
    options = replace(dataset(tmp_path), shuffle_mode=mode)
    random.seed(11)
    before = random.getstate()
    with tempfile.TemporaryFile() as store:
        inputs = TrainingInput.prepare(options, TrainingUI(), store)
        metadata = inputs.report_metadata()
        assert metadata["samples"] == {"train": 9, "validation": 3}
        assert set(metadata["split_runs"]["train"]).isdisjoint(metadata["split_runs"]["validation"])
        reference = list(inputs.samples("train", epoch=2))
        stream = inputs.samples("train", epoch=2)
        prefix = [next(stream) for _ in range(4)]
        resumed = inputs.samples("train", epoch=2, state=stream.state_dict())
        assert prefix + list(resumed) == reference
        assert len(list(inputs.samples("validation"))) == inputs.counts["validation"]
        assert len(list(inputs.records("validation"))) == inputs.counts["validation"]
    assert random.getstate() == before


def test_prepared_input_cache_hit_skips_preflight_and_buffered_decoding(tmp_path, monkeypatch):
    options = dataset(tmp_path)
    with tempfile.TemporaryFile() as store:
        initial = TrainingInput.prepare(options, TrainingUI(), store)

    def forbidden(*args, **kwargs):
        raise AssertionError("cache hit must not decode input or rebuild vocabulary")

    monkeypatch.setattr(cache, "build_preflight", forbidden)
    monkeypatch.setattr(preflight, "decode_record", forbidden)
    monkeypatch.setattr(streams, "decode_record", forbidden)
    with tempfile.TemporaryFile() as store:
        restored = TrainingInput.prepare(options, TrainingUI(), store, initial.fingerprint)
        assert restored.cache_status == "hit"
        assert restored.report_metadata()["split_runs"] == initial.report_metadata()["split_runs"]
        assert restored.vocabulary.fingerprint() == initial.vocabulary.fingerprint()
        assert restored.counts == initial.counts


def test_prepared_input_rejects_changed_data_before_preflight(tmp_path, monkeypatch):
    options = dataset(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("fingerprint mismatch must be reported before sample preflight")

    monkeypatch.setattr(cache, "preflight", forbidden)
    with tempfile.TemporaryFile() as store:
        with pytest.raises(ValueError, match="Dataset or catalog changed"):
            TrainingInput.prepare(options, TrainingUI(), store, "old-content")


def test_prepared_input_rejects_validation_shuffle_and_state_without_epoch(tmp_path):
    with tempfile.TemporaryFile() as store:
        inputs = TrainingInput.prepare(dataset(tmp_path), TrainingUI(), store)
        with pytest.raises(ValueError, match="training partition"):
            inputs.samples("validation", epoch=0)
        with pytest.raises(ValueError, match="requires a training epoch"):
            inputs.samples("train", state={})


def test_ui_summary_persists_across_stages_and_can_leave_signal_handling_to_trainer(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("outer trainer owns signals")

    monkeypatch.setattr("autospire.monitoring.terminal.signal.signal", forbidden)
    with TrainingUI(manage_signals=False) as ui:
        ui.summary({"验证损失": "0.8", "完整游戏动作准确率": "40%"})
        ui.stage("训练", 10)
        ui.update(completed=3)
        assert ui.progress.tasks[0].completed == 3
        assert ui.metrics["完整游戏动作准确率"] == "40%"
        ui.summary({"验证损失": "0.6"})
        assert ui.metrics["验证损失"] == "0.6"


@pytest.mark.parametrize("state", [
    {"consumed": 3, "buffer": [0, 0], "draining": False},
    {"consumed": 3, "buffer": [3], "draining": False},
    {"consumed": -1, "buffer": [], "draining": False},
    {"consumed": 3, "buffer": [0], "draining": "false"},
])
def test_buffered_checkpoint_rejects_positions_that_could_duplicate_or_drop_samples(state):
    state["rng"] = random.Random(42).getstate()
    with pytest.raises(ValueError, match="Invalid buffered shuffle checkpoint"):
        ResumableShuffle(range(4), 2, random.Random(42), state)


def test_buffered_checkpoint_reports_source_truncation():
    state = {"consumed": 8, "buffer": [6], "draining": False,
             "rng": random.Random(42).getstate()}
    with pytest.raises(ValueError, match="exceeds source length"):
        ResumableShuffle(range(4), 2, random.Random(42), state)


@pytest.mark.parametrize("mode", ["buffered", "global"])
def test_prepared_input_applies_same_exclusion_positions_to_every_pass(tmp_path, monkeypatch, mode):
    options = replace(dataset(tmp_path), shuffle_mode=mode)
    with tempfile.TemporaryFile() as store:
        original = TrainingInput.prepare(options, TrainingUI(), store)
    prepared = original.prepared
    prepared["excluded_indices"] = {row["run_hash"]: [1] for row in original.rows}
    prepared["sample_counts"] = {"train": 6, "validation": 2}
    prepared["excluded_samples"] = {"train": 3, "validation": 1}
    for row in original.rows:
        path = tmp_path / "converted" / f"{row['run_hash']}.samples.jsonl.gz"
        with gzip.open(path, "rb") as source:
            lines = list(source)
        lines[1] = b"excluded record is deliberately undecodable\n"
        with gzip.open(path, "wb") as target:
            target.writelines(lines)
    monkeypatch.setattr(cache, "preflight", lambda *args: (
        original.vocabulary, prepared, "hit",
    ))
    with tempfile.TemporaryFile() as store:
        inputs = TrainingInput.prepare(options, TrainingUI(), store)
        assert len(list(inputs.samples("train", epoch=0))) == 6
        assert len(list(inputs.records("train"))) == 6
        assert len(list(inputs.samples("validation"))) == 2
        assert len(list(inputs.records("validation"))) == 2



def test_ui_unknown_progress_and_summary_table_remain_readable_at_terminal_width():
    from rich.console import Console
    from rich.table import Table

    ui = TrainingUI(manage_signals=False)
    ui.summary({"平均楼层": "12.4", "最近检查点": "checkpoints/step-000000012345.pt"})
    ui.stage("正在校验输入")
    rendered = ui.render()
    assert isinstance(rendered.renderables[1].renderable, Table)
    console = Console(record=True, width=72)
    console.print(rendered)
    text = console.export_text()
    assert "进行中" in text
    assert "0/None" not in text
    assert "平均楼层" in text and "12.4" in text
    ui.stage("训练", total=10)
    ui.update(completed=3)
    console = Console(record=True, width=72)
    console.print(ui.render())
    assert "3/10" in console.export_text()
