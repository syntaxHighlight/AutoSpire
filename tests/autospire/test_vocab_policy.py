"""Tests for Rust schema.rs SSOT metadata export and PyVocabulary overrides ablation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autospire.engine.native import load_native_extension
from autospire.engine.training_vocabulary import InstalledVocabulary

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor/spire-sim"


def test_rust_schema_metadata_and_default_vocabulary_transforms() -> None:
    ext = load_native_extension(FORK)
    meta = json.loads(ext.schema_metadata())
    assert meta["version"] == 1
    assert meta["cold_pool_slots"] == 4
    assert len(meta["digest"]) == 64

    vocab = InstalledVocabulary.load(ext, ROOT, FORK)
    plan = json.loads(vocab.plan.payload)
    assert plan["scaled_log_divisor"] == 4.0
    assert plan["transforms"]["probability"] == "linear"
    assert plan["transforms"]["cost"] == "two_hot:small_cost"
    assert plan["transforms"]["hp"] == "two_hot:combat_val"
    assert plan["transforms"]["gold"] == "two_hot:economy"
    assert vocab.table_size == len(plan["ids"]) + 1


def test_pyvocabulary_overrides_ablation_and_validation() -> None:
    ext = load_native_extension(FORK)
    base = InstalledVocabulary.load(ext, ROOT, FORK)

    ablated = InstalledVocabulary.load(
        ext,
        ROOT,
        FORK,
        overrides={
            "transforms": {"cost": "linear"},
            "scaled_log_divisor": 2.0,
            "mechanisms_enabled": False,
        },
    )
    assert ablated.vocabulary_id != base.vocabulary_id
    plan = json.loads(ablated.plan.payload)
    assert plan["transforms"]["cost"] == "linear"
    assert plan["scaled_log_divisor"] == 2.0
    assert plan["effects"] == {}

    with pytest.raises(ValueError, match="unknown field"):
        InstalledVocabulary.load(ext, ROOT, FORK, overrides={"unexpected_key": 1})
    with pytest.raises(ValueError, match="scaled_log_divisor"):
        InstalledVocabulary.load(ext, ROOT, FORK, overrides={"scaled_log_divisor": 0.0})
    with pytest.raises(ValueError, match="anchor profile"):
        InstalledVocabulary.load(ext, ROOT, FORK, overrides={"anchors": {"small_cost": [0.0, 2.0, 2.0]}})
    with pytest.raises(ValueError, match="Unknown numeric fields"):
        InstalledVocabulary.load(ext, ROOT, FORK, overrides={"transforms": {"not_a_field": "linear"}})
