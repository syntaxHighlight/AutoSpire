"""Dataset separation must survive transitive player/seed overlap."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "bootstrap_policy", Path(__file__).parents[1] / "scripts/bootstrap_policy.py"
)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
split_runs = _module.split_runs


def test_transitive_shared_player_and_seed_stay_together():
    rows = [
        {"run_hash": "a", "player_group": "p1", "seed_hash": "s1"},
        {"run_hash": "b", "player_group": "p2", "seed_hash": "s2"},
        {"run_hash": "c", "player_group": "p1", "seed_hash": "s2"},
        {"run_hash": "d", "player_group": "p3", "seed_hash": "s3"},
    ]
    validation, count = split_runs(rows)
    assert count == 2
    assert len({run in validation for run in ("a", "b", "c")}) == 1
    assert ("a" in validation) != ("d" in validation)
    assert split_runs(rows) == (validation, count)


def test_single_connected_group_cannot_supply_independent_validation():
    rows = [
        {"run_hash": "a", "player_group": "p1", "seed_hash": "s1"},
        {"run_hash": "b", "player_group": "p1", "seed_hash": "s2"},
    ]
    with pytest.raises(ValueError, match="independent"):
        split_runs(rows)


def test_training_rejects_unscreened_legacy_samples():
    with pytest.raises(ValueError, match="Reconvert dataset"):
        _module.eligible_rows([{"samples": 20}])
    assert _module.eligible_rows(
        [
            {"samples": 20, "excluded": True},
            {"samples": 0},
            {"samples": 5, "replay_eligibility_version": 1},
        ]
    ) == [{"samples": 5, "replay_eligibility_version": 1}]


def test_unknown_categories_fail_training_unless_exclusion_is_explicit():
    from autospire.observation import Entity, Observation
    from autospire.tensors import Vocabulary

    obs = Observation(
        "24724944",
        "autospire-v1",
        (
            Entity(
                "choice",
                "choice",
                {"kind": "new_option", "context": "new_page"},
                {},
            ),
        ),
        (),
    )
    with pytest.raises(ValueError, match="new_option.*new_page|new_page.*new_option"):
        _module.covered_samples([(obs, None, ())], Vocabulary.from_observations([]))
    valid, errors = _module.covered_samples(
        [(obs, None, ())], Vocabulary.from_observations([]), allow_exclusions=True
    )
    assert valid == []
    assert len(errors) == 2


@pytest.mark.parametrize("optimizer_name", ["adamw", "muon"])
def test_optimizer_partition_and_real_policy_update(optimizer_name):
    import json

    import torch

    from autospire.actions import ActionSpace
    from autospire.observation import ObservationAdapter
    from autospire.policy import PolicyModel
    from autospire.tensors import Vocabulary, collate

    torch.set_num_threads(2)
    sample = json.loads((Path(__file__).parent / "fixtures/protocol/card-selection.json").read_text())
    observation = ObservationAdapter(game_build="24724944", ascension=0).encode(sample["before"])
    vocabulary = Vocabulary.from_observations([observation])
    args = _module.parse_args([
        "--dataset", "unused", "--optimizer", optimizer_name,
        "--dimension", "32", "--encoder-layers", "1", "--decoder-layers", "2",
    ])
    model = PolicyModel(_module.model_config(args, vocabulary))
    assert model.policy_config.dimension == 32
    assert len(model.decoder.layer) == 2
    optimizers = _module.build_optimizers(model, args)
    assigned = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    assert len({id(p) for p in assigned}) == len(assigned)
    assert {id(p) for p in assigned} == {id(p) for p in model.parameters()}
    if optimizer_name == "muon":
        muon_ids = {id(p) for g in optimizers[0].param_groups for p in g["params"]}
        assert isinstance(optimizers[0], torch.optim.Muon)
        assert all(p.ndim == 2 for g in optimizers[0].param_groups for p in g["params"])
        assert id(model.encoder.layer[0].attention.self.query.weight) in muon_ids
        for module in model.modules():
            if isinstance(module, (torch.nn.Embedding, torch.nn.LayerNorm)):
                assert all(id(p) not in muon_ids for p in module.parameters())
        for head in (model.pointer_query, model.pointer_key, model.symbol_head):
            assert id(head.weight) not in muon_ids
        assert all(id(p) not in muon_ids for p in model.entities.relation_update.parameters())

    watched = [model.encoder.layer[0].attention.self.query.weight, model.symbols.weight]
    before = [p.detach().clone() for p in watched]
    space = ActionSpace.from_response(sample["before"])
    for _ in range(2):
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        loss = model.loss(model.encode(collate([observation], vocabulary)),
                          [space], [tuple(sample["action"])])
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in optimizers:
            opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert all(not torch.equal(old, new) for old, new in zip(before, watched, strict=True))


@pytest.mark.parametrize("flag,value", [
    ("--batch-size", "0"), ("--epochs", "-1"), ("--lr", "nan"),
    ("--muon-lr", "0"), ("--muon-momentum", "1"), ("--weight-decay", "-1"),
])
def test_training_rejects_invalid_options(flag, value):
    with pytest.raises(SystemExit):
        _module.parse_args(["--dataset", "unused", flag, value])


@pytest.mark.parametrize("tensorboard", [True, False])
def test_muon_training_cli_saves_configuration_and_model(tmp_path, monkeypatch, tensorboard):
    import gzip
    import json
    import sys

    import yaml

    dataset = tmp_path / "dataset"
    converted = dataset / "converted"
    converted.mkdir(parents=True)
    sample = json.loads((Path(__file__).parent / "fixtures/protocol/card-selection.json").read_text())
    rows = []
    for name in ("a", "b"):
        rows.append({
            "run_hash": name, "player_group": name, "seed_hash": name,
            "samples": 1, "replay_eligibility_version": 1, "ascension": 0,
        })
        with gzip.open(converted / f"{name}.samples.jsonl.gz", "wt") as target:
            target.write(json.dumps({"observation": sample["before"], "action": sample["action"]})
                         + "\n")
    (dataset / "conversion-summary.json").write_text(json.dumps(rows))
    output = tmp_path / "experiment"
    config = tmp_path / "train.yaml"
    config.write_text(yaml.safe_dump({
        "data": {"dataset": str(dataset)},
        "output": {"directory": str(output)},
        "optimizer": {"name": "muon", "muon_lr": 0.01},
        "model": {"dimension": 32, "encoder_layers": 1},
        "training": {"epochs": 3, "seed": 17, "threads": 2},
        "compilation": {"enabled": not tensorboard, "backend": "aot_eager"},
        "logging": {"tensorboard": tensorboard, "log_every": 1},
    }))
    monkeypatch.setattr(sys, "argv", [
        "bootstrap_policy", "--config", str(config), "--epochs", "1",
    ])
    _module.main()
    report = json.loads((output / "bootstrap-metrics.json").read_text())
    assert (output / "model/model.safetensors").is_file()
    assert len(report["epochs"]) == 1
    assert report["training_config"]["muon_lr"] == 0.01
    assert [group["type"] for group in report["optimizer_groups"]] == ["Muon", "AdamW"]
    config = json.loads((output / "model/config.json").read_text())
    assert config["dimension"] == 32
    assert config["encoder_layers"] == 1
    assert not (dataset / "model").exists()
    resolved = yaml.safe_load((output / "resolved-config.yaml").read_text())
    assert resolved["training"]["epochs"] == 1
    assert report["seed"] == 17
    assert resolved["logging"]["tensorboard"] is tensorboard
    if tensorboard:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        events = EventAccumulator(str(output / "tensorboard" / "initial")).Reload()
        assert len(events.Scalars("train/step_token_ce")) == 1
        assert events.Scalars("learning_rate/Muon")[0].value == pytest.approx(0.01)
        assert events.Scalars("learning_rate/AdamW")[0].value == pytest.approx(0.0003)
        validation = events.Scalars("validation/token_ce")
        assert [event.step for event in validation] == [0, 1]
        assert validation[-1].value == pytest.approx(report["epochs"][0]["validation"]["token_ce"])
        assert events.Scalars("loss/train")[0].value == pytest.approx(
            report["epochs"][0]["train_token_ce"]
        )
    else:
        assert not (output / "tensorboard").exists()
    with pytest.raises(ValueError, match="already contains"):
        _module.main()



def test_yaml_precedence_and_resolved_roundtrip(tmp_path):
    import yaml

    config = tmp_path / "experiment.yaml"
    config.write_text(
        "model:\n  dimension: 128\noptimizer:\n  name: muon\n"
        "data:\n  dataset: example\n  allow_vocabulary_exclusions: true\n"
        "training:\n  seed: 17\nlogging:\n  tensorboard: true\n"
    )
    args = _module.parse_args([
        "--config", str(config), "--dimension", "32", "--no-tensorboard",
        "--no-allow-vocabulary-exclusions",
    ])
    assert args.dimension == 32
    assert args.optimizer == "muon"
    assert args.seed == 17
    assert args.epochs == 8
    assert not args.tensorboard
    assert not args.allow_vocabulary_exclusions
    config.write_text(yaml.safe_dump(_module.resolved_config(args)))
    restored = _module.parse_args(["--config", str(config)])
    assert _module.resolved_config(restored) == _module.resolved_config(args)


@pytest.mark.parametrize("text", [
    "unknown: {}",
    "model:\n  dimensoin: 64",
    "model:\n  dimension: true",
    "model:\n  dimension: '64'",
    "training:\n  device: mystery",
    "compilation:\n  backend: mystery",
    "optimizer:\n  name: mystery",
    "optimizer:\n  adamw_lr: .nan",
    "optimizer:\n  muon_adjust_lr_fn: mystery",
    "schedule:\n  name: mystery",
    "schedule:\n  warmup_ratio: 1.0",
    "schedule:\n  min_lr_ratio: .nan",
    "logging:\n  tensorboard: 'false'",
    "training:\n  threads: 0",
    "model:\n  dimension: 32\n  dimension: 64",
    "model: []",
    "[]",
])
def test_yaml_rejects_bad_configuration(tmp_path, text):
    config = tmp_path / "bad.yaml"
    config.write_text(text)
    with pytest.raises(SystemExit):
        _module.parse_args(["--config", str(config), "--dataset", "unused"])


def test_buffered_shuffle_is_bounded_repeatable_and_complete():
    import random

    read = 0

    def source():
        nonlocal read
        for i in range(10000):
            read += 1
            yield i

    stream = _module.buffered_shuffle(source(), 8, random.Random(7))
    first = next(stream)
    assert read <= 9  # buffer plus one incoming sample, not the full source
    result = [first, *stream]
    assert sorted(result) == list(range(10000))
    assert result == list(_module.buffered_shuffle(range(10000), 8, random.Random(7)))
    assert result != list(_module.buffered_shuffle(range(10000), 8, random.Random(8)))
    assert list(_module.buffered_shuffle(range(3), 8, random.Random(7)))


def test_stream_batches_include_tail_without_reading_ahead():
    read = []

    def source():
        for i in range(7):
            read.append(i)
            yield i

    batches = _module.sample_batches(source(), 3)
    assert next(batches) == [0, 1, 2]
    assert read == [0, 1, 2]
    assert list(batches) == [[3, 4, 5], [6]]


def test_reader_opens_later_runs_only_when_consumed(tmp_path):
    import gzip
    import json

    converted = tmp_path / "converted"
    converted.mkdir()
    sample = json.loads((Path(__file__).parent / "fixtures/protocol/card-selection.json").read_text())
    with gzip.open(converted / "a.samples.jsonl.gz", "wt") as target:
        target.write(json.dumps({"observation": sample["before"], "action": sample["action"]}) + "\n")
    rows = [{"run_hash": name, "ascension": 0, "samples": 1} for name in ("a", "missing")]
    stream = _module.read_samples(tmp_path, rows)
    assert next(stream)[2] == tuple(sample["action"])
    with pytest.raises(FileNotFoundError):
        next(stream)
    # Each pass reopens the source instead of consuming a stored list.
    assert len(list(_module.read_samples(tmp_path, rows[:1]))) == 1


def test_configurable_split_preserves_groups_and_nonempty_partitions():
    rows = [
        {"run_hash": str(i), "player_group": str(i), "seed_hash": str(i)}
        for i in range(10)
    ]
    validation, groups = split_runs(rows, seed=9, validation_fraction=0.3)
    assert groups == 10 and len(validation) == 3
    assert split_runs(rows, seed=9, validation_fraction=0.3)[0] == validation
    assert split_runs(rows, seed=10, validation_fraction=0.3)[0] != validation
    assert len(split_runs(rows, validation_fraction=0.99)[0]) == 9
    assert len(split_runs(rows, validation_fraction=0.01)[0]) == 1
    args = _module.parse_args([
        "--dataset", "unused", "--validation-fraction", "0.3",
        "--split-seed", "9", "--seed", "17", "--shuffle-buffer", "8",
    ])
    assert args.split_seed == 9 and args.seed == 17 and args.shuffle_buffer == 8


def test_streaming_pipeline_retains_only_buffer_and_batches():
    import random
    import weakref

    live = weakref.WeakSet()
    peak = 0

    class Sample:
        pass

    def source():
        nonlocal peak
        for _ in range(1000):
            item = Sample()
            live.add(item)
            peak = max(peak, len(live))
            yield item

    count = 0
    for batch in _module.sample_batches(
        _module.buffered_shuffle(source(), 16, random.Random(42)), 7,
    ):
        count += len(batch)
    assert count == 1000
    # Previous consumer batch + next batch + shuffle buffer and generator locals.
    assert peak <= 16 + 2 * 7 + 3


@pytest.mark.parametrize("flag,value", [
    ("--shuffle-buffer", "0"),
    ("--validation-fraction", "0"),
    ("--validation-fraction", "1"),
    ("--validation-fraction", "nan"),
    ("--split-seed", "-1"),
])
def test_stream_configuration_rejects_invalid_bounds(flag, value):
    with pytest.raises(SystemExit):
        _module.parse_args(["--dataset", "unused", flag, value])


@pytest.mark.parametrize("interrupt_kind", ["crash", "sigint"])
@pytest.mark.parametrize("shuffle_mode", ["buffered", "global"])
@pytest.mark.parametrize("schedule", ["constant", "cosine"])
def test_mid_epoch_checkpoint_resume_matches_uninterrupted_training(
    tmp_path, monkeypatch, interrupt_kind, shuffle_mode, schedule,
):
    import gzip
    import json
    import sys

    import torch

    dataset = tmp_path / "data"
    (dataset / "converted").mkdir(parents=True)
    sample = json.loads((Path(__file__).parent / "fixtures/protocol/card-selection.json").read_text())
    rows = []
    for name in ("a", "b"):
        rows.append({"run_hash": name, "player_group": name, "seed_hash": name,
                     "samples": 5, "replay_eligibility_version": 1, "ascension": 0})
        with gzip.open(dataset / "converted" / f"{name}.samples.jsonl.gz", "wt") as target:
            for _ in range(5):
                target.write(json.dumps({
                    "observation": sample["before"], "action": sample["action"],
                }) + "\n")
    (dataset / "conversion-summary.json").write_text(json.dumps(rows))
    common = [
        "bootstrap_policy", "--dataset", str(dataset), "--optimizer", "muon",
        "--dimension", "16", "--encoder-layers", "1", "--epochs", "2",
        "--batch-size", "2", "--shuffle-buffer", "2", "--no-tensorboard",
        "--checkpoint-every-steps", "1", "--checkpoint-keep-last", "2",
        "--shuffle-mode", shuffle_mode, "--identity-embedding-dim", "12",
        "--lr-schedule", schedule, "--warmup-ratio", "0.2",
        "--muon-adjust-lr-fn", "match_rms_adamw", "--muon-lr", "0.0003",
    ]
    reference = tmp_path / "reference"
    interrupted = tmp_path / "interrupted"
    monkeypatch.setattr(sys, "argv", common + ["--output", str(reference)])
    _module.main()
    save = _module.save_checkpoint

    def interrupt(*args, **kwargs):
        save(*args, **kwargs)
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(sys, "argv", common + ["--output", str(interrupted)])
    if interrupt_kind == "crash":
        monkeypatch.setattr(_module, "save_checkpoint", interrupt)
        with pytest.raises(RuntimeError, match="simulated"):
            _module.main()
        monkeypatch.setattr(_module, "save_checkpoint", save)
    else:
        import signal

        original_step = torch.optim.Muon.step

        def signal_during_update(self, *args, **kwargs):
            result = original_step(self, *args, **kwargs)
            signal.raise_signal(signal.SIGINT)
            return result

        monkeypatch.setattr(torch.optim.Muon, "step", signal_during_update)
        assert _module.main() == 130
        monkeypatch.setattr(torch.optim.Muon, "step", original_step)
    monkeypatch.setattr(sys, "argv", common + [
        "--output", str(interrupted), "--resume", "latest",
    ])
    _module.main()
    left = torch.load(sorted((reference / "checkpoints").glob("*.pt"))[-1], weights_only=True)
    right = torch.load(sorted((interrupted / "checkpoints").glob("*.pt"))[-1], weights_only=True)
    assert left["step"] == right["step"] == 6
    assert left["schedulers"] == right["schedulers"]
    for a, b in zip(left["optimizers"], right["optimizers"], strict=True):
        assert a["param_groups"] == b["param_groups"]
    for key in left["model"]:
        torch.testing.assert_close(left["model"][key], right["model"][key], rtol=0, atol=0)
    for a, b in zip(left["report"]["epochs"], right["report"]["epochs"], strict=True):
        assert a["train_token_ce"] == b["train_token_ce"]
        assert a["validation"] == b["validation"]
    assert len(list((interrupted / "checkpoints").glob("*.pt"))) == 2
    # Model size or data changes must not silently resume.
    monkeypatch.setattr(sys, "argv", common + [
        "--output", str(interrupted), "--resume", "latest", "--dimension", "32",
    ])
    with pytest.raises(ValueError, match="configuration"):
        _module.main()


def test_shuffle_state_restores_both_filling_and_draining():
    import random

    for consumed in (2, 9):
        stream = _module.ResumableShuffle(iter(range(11)), 4, random.Random(7))
        prefix = [next(stream) for _ in range(consumed)]
        restored = _module.ResumableShuffle(
            iter(range(11)), 4, random.Random(99), stream.state_dict(),
        )
        remaining = list(stream)
        assert list(restored) == remaining
        assert sorted(prefix + remaining) == list(range(11))


def test_global_shuffle_is_complete_repeatable_and_resumes_at_boundaries():
    import random

    source = range(100)
    order = list(_module.GlobalShuffle(source, random.Random(42)))
    assert sorted(order) == list(source)
    assert order == list(_module.GlobalShuffle(source, random.Random(42)))
    assert order != list(_module.GlobalShuffle(source, random.Random(43)))
    assert any(i >= 50 for i in order[:10])
    for count in (0, 7, 99, 100):
        stream = _module.GlobalShuffle(source, random.Random(42))
        prefix = [next(stream) for _ in range(count)]
        resumed = _module.GlobalShuffle(source, random.Random(0), stream.state_dict())
        assert prefix + list(resumed) == order


def test_indexed_samples_preserve_source_metadata_exclusions_and_lazy_decoding(tmp_path, monkeypatch):
    import gzip
    import json
    import tempfile

    (tmp_path / "converted").mkdir()
    rows = []
    for name, ascension in (("a", 0), ("b", 10)):
        rows.append({"run_hash": name, "samples": 3, "ascension": ascension})
        with gzip.open(tmp_path / "converted" / f"{name}.samples.jsonl.gz", "wt") as target:
            for i in range(3):
                target.write(json.dumps({"id": f"{name}{i}"}) + "\n")
    decoded = []

    def decode(ascension, line):
        result = (ascension, json.loads(line)["id"])
        decoded.append(result)
        return result

    monkeypatch.setattr(_module, "decode_record", decode)
    with tempfile.TemporaryFile(dir=tmp_path) as file:
        indexed = _module.IndexedSamples(file, _module.read_records(tmp_path, rows, {"a": [1]}))
        assert len(indexed) == 5 and not decoded
        assert indexed[4] == (10, "b2")
        assert indexed[1] == (0, "a2")
        assert indexed[0] == (0, "a0")
        assert len(decoded) == 3


@pytest.mark.parametrize("field", [
    "identity_embedding_dim", "category_embedding_dim", "number_embedding_dim",
])
def test_embedding_width_validation_and_yaml_override(tmp_path, field):
    from autospire.observation import ProtocolError

    config = tmp_path / "width.yaml"
    config.write_text(f"model:\n  {field}: 12\ndata:\n  dataset: unused\n")
    args = _module.parse_args(["--config", str(config), "--" + field.replace("_", "-"), "16"])
    assert getattr(_module.model_config(args), field) == 16
    with pytest.raises(ProtocolError, match="embedding dimensions"):
        _module.parse_args(["--dataset", "unused", "--" + field.replace("_", "-"), "0"])


def test_ctrl_c_during_preflight_exits_without_traceback(tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr(sys, "argv", [
        "bootstrap_policy", "--dataset", str(tmp_path / "data"),
        "--output", str(tmp_path / "run"), "--no-tensorboard",
    ])

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(_module, "train", interrupted)
    try:
        result = _module.main()
    except KeyboardInterrupt:
        pytest.fail("Ctrl+C escapes main and produces a traceback")
    assert result == 130


def test_rich_log_panel_is_bounded_and_plain_text():
    from rich.console import Console

    ui = _module.TrainingUI()
    for index in range(20):
        ui.log(f"message {index} [not markup]")
    console = Console(record=True, width=100)
    console.print(ui.render())
    text = console.export_text()
    assert "训练日志" in text
    assert "message 19 [not markup]" in text
    assert "message 0 " not in text
    assert len(ui.messages) == 6


def test_preflight_cache_hit_corruption_and_invalidation(tmp_path, monkeypatch):
    import gzip
    import json

    sample = json.loads((Path(__file__).parent / "fixtures/protocol/card-selection.json").read_text())
    (tmp_path / "converted").mkdir()
    rows = []
    for name in ("a", "b"):
        row = {"run_hash": name, "ascension": 0, "samples": 1}
        rows.append(row)
        with gzip.open(tmp_path / "converted" / f"{name}.samples.jsonl.gz", "wt") as target:
            target.write(json.dumps({
                "observation": sample["before"], "action": sample["action"],
            }) + "\n")
    args = _module.parse_args(["--dataset", str(tmp_path)])
    partitions = {"train": rows[:1], "validation": rows[1:]}
    fingerprint = _module.data_fingerprint(args, rows)
    ui = _module.TrainingUI()
    vocabulary, initial, status = _module.preflight(args, partitions, fingerprint, ui)
    assert status == "rebuilt"
    assert initial["sample_counts"] == {"train": 1, "validation": 1}
    original = _module.build_preflight

    def forbidden(*args, **kwargs):
        raise AssertionError("cache hit must not decode any samples")

    monkeypatch.setattr(_module, "build_preflight", forbidden)
    restored, cached, status = _module.preflight(args, partitions, fingerprint, ui)
    assert status == "hit"
    assert restored.fingerprint() == vocabulary.fingerprint()
    assert cached["sample_counts"] == initial["sample_counts"]
    monkeypatch.setattr(_module, "build_preflight", original)
    cache = next((tmp_path / ".cache/preflight").glob("*.json"))
    cache.write_text('{"broken":')
    assert _module.preflight(args, partitions, fingerprint, ui)[2] == "rebuilt"
    args.rebuild_cache = True
    assert _module.preflight(args, partitions, fingerprint, ui)[2] == "rebuilt"
    args.rebuild_cache = False
    key = _module.preflight_key(args, fingerprint)
    args.split_seed += 1
    assert _module.preflight_key(args, fingerprint) != key
    args.split_seed -= 1
    args.allow_vocabulary_exclusions = True
    assert _module.preflight_key(args, fingerprint) != key
    args.allow_vocabulary_exclusions = False
    with (tmp_path / "converted/a.samples.jsonl.gz").open("ab") as target:
        target.write(b"changed")
    assert _module.data_fingerprint(args, rows) != fingerprint
    args.preflight_cache = False
    assert _module.training_signature(args) == _module.training_signature(
        _module.parse_args(["--dataset", str(tmp_path)])
    )


def test_cached_exclusion_positions_skip_only_selected_records(tmp_path):
    import gzip
    import json

    sample = json.loads((Path(__file__).parent / "fixtures/protocol/card-selection.json").read_text())
    (tmp_path / "converted").mkdir()
    with gzip.open(tmp_path / "converted/a.samples.jsonl.gz", "wt") as target:
        target.write("excluded line is never decoded\n")
        target.write(json.dumps({
            "observation": sample["before"], "action": sample["action"],
        }) + "\n")
    rows = [{"run_hash": "a", "ascension": 0, "samples": 2}]
    assert len(list(_module.read_samples(tmp_path, rows, {"a": [0]}))) == 1


def test_preflight_key_only_tracks_data_and_preprocessing_options(tmp_path, monkeypatch):
    args = _module.parse_args(["--dataset", str(tmp_path)])
    key = _module.preflight_key(args, "source-content")

    def forbidden(*args, **kwargs):
        raise AssertionError("cache key must not read implementation files")

    monkeypatch.setattr(Path, "read_bytes", forbidden)
    args.cache_workers = 3
    args.shuffle_mode = "buffered"
    args.shuffle_buffer += 1
    args.dimension *= 2
    args.batch_size *= 2
    assert _module.preflight_key(args, "source-content") == key
    assert _module.preflight_key(args, "changed-content") != key
    args.validation_fraction = 0.3
    assert _module.preflight_key(args, "source-content") != key


def test_parallel_preflight_matches_serial_and_propagates_source_errors(tmp_path):
    import gzip
    import json

    from autospire.tensors import Vocabulary

    sample = json.loads((Path(__file__).parent / "fixtures/protocol/card-selection.json").read_text())
    (tmp_path / "converted").mkdir()
    rows = [{"run_hash": name, "ascension": i, "samples": 1}
            for i, name in enumerate(("a", "b", "c", "d"))]
    for row in rows:
        with gzip.open(tmp_path / "converted" / f"{row['run_hash']}.samples.jsonl.gz", "wt") as f:
            f.write(json.dumps({"observation": sample["before"], "action": sample["action"]}) + "\n")
    args = _module.parse_args(["--dataset", str(tmp_path), "--cache-workers", "1"])
    partitions = {"train": rows[:2], "validation": rows[2:]}
    fingerprint = _module.data_fingerprint(args, rows)
    vocabulary, serial, _ = _module.preflight(args, partitions, fingerprint, _module.TrainingUI())
    reference = Vocabulary.from_observations(
        sample[0] for sample in _module.read_samples(tmp_path, rows[:2])
    ).with_catalog(json.loads(Path("data/catalog-24724944.json").read_text()))
    assert vocabulary.fingerprint() == reference.fingerprint()
    args.cache_workers = 2
    assert _module.preflight(args, partitions, fingerprint, _module.TrainingUI())[2] == "hit"
    args.rebuild_cache = True
    restored, parallel, status = _module.preflight(
        args, partitions, fingerprint, _module.TrainingUI(),
    )
    assert status == "rebuilt"
    assert restored.fingerprint() == vocabulary.fingerprint()
    assert parallel == serial
    rows[0]["samples"] = 2
    with pytest.raises(ValueError, match="Sample count mismatch for a"):
        _module.preflight(args, partitions, fingerprint, _module.TrainingUI())


def test_negative_cache_workers_rejected(tmp_path):
    with pytest.raises(SystemExit):
        _module.parse_args(["--dataset", str(tmp_path), "--cache-workers", "-1"])


@pytest.mark.parametrize("total_steps,warmup_ratio", [(20, 0.2), (20, 0.0), (1, 0.05)])
def test_cosine_warmup_curve_and_floor(total_steps, warmup_ratio):
    import math

    import torch

    args = _module.parse_args([
        "--dataset", "unused", "--lr-schedule", "cosine",
        "--warmup-ratio", str(warmup_ratio), "--min-lr-ratio", "0.1",
    ])
    optimizers = [torch.optim.AdamW([torch.nn.Parameter(torch.ones(2))], lr=lr)
                  for lr in (3e-4, 6e-4)]
    schedulers = _module.build_schedulers(optimizers, args, total_steps)
    rates = []
    for _ in range(total_steps):
        rates.append([opt.param_groups[0]["lr"] for opt in optimizers])
        for opt, scheduler in zip(optimizers, schedulers, strict=True):
            opt.step()
            scheduler.step()
    warmup_steps = min(math.ceil(total_steps * warmup_ratio), total_steps - 1)
    assert rates[0][0] == pytest.approx(3e-4 / (warmup_steps + 1))
    assert rates[warmup_steps][0] == pytest.approx(3e-4)
    assert all(a[0] < b[0] for a, b in zip(rates[:warmup_steps], rates[1:]))
    assert all(a[0] > b[0] for a, b in zip(rates[warmup_steps:], rates[warmup_steps + 1:]))
    assert all(rate[1] == pytest.approx(rate[0] * 2) for rate in rates)
    assert optimizers[0].param_groups[0]["lr"] == pytest.approx(3e-5)


def test_cosine_training_horizon_is_part_of_resume_signature():
    def signature(schedule, epochs):
        return _module.training_signature(_module.parse_args([
            "--dataset", "unused", "--lr-schedule", schedule, "--epochs", str(epochs),
        ]))
    assert signature("cosine", 4) != signature("cosine", 6)
    assert signature("constant", 4) == signature("constant", 6)
