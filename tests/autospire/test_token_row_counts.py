import numpy as np
import pytest

from autospire.mlx_model import inputs
from autospire.mlx_model.inputs import (
    EntityRecord,
    EntityTokenPreparation,
    EntityVocabulary,
    ModelInputError,
    ModelToken,
    TokenComponent,
    known,
)


def _vocabulary() -> EntityVocabulary:
    return EntityVocabulary.from_catalog({
        "definitions": [{"id": "CARD.A", "accepted_tags": known(["draw"])}],
        "accepted_tag_vocabulary": ["draw"],
    }, "a" * 64)


def _record() -> EntityRecord:
    return EntityRecord("card", {
        "key": "native-ref",
        "group": 2,
        "description": {
            "definition": known("CARD.A"),
            "cost": known({"kind": "decimal", "value": "-0"}),
            "states": [
                {"state": "unknown"}, {"state": "not_applicable"}, {"state": "not_provided"}, known(False), None,
            ],
            "options": known([{"amount": known({"kind": "integer", "value": -(2**63)})}, {}]),
        },
    })


def test_row_count_matches_projected_fields_components_and_vocabulary_paths() -> None:
    vocabulary = _vocabulary()
    baseline = EntityTokenPreparation(vocabulary)
    exact_paths = EntityVocabulary.from_json({
        "fields": [{"kind": "card", "path": ["description", "options", "value", "0", "amount"]}],
        "categories": [], "definitions": [], "mechanismTagNames": [], "tagIDsByDefinition": {},
    })
    alternate = EntityTokenPreparation(exact_paths)
    assert baseline.vocabulary_id != alternate.vocabulary_id

    record = _record()
    source = TokenComponent(record, "source")
    target = TokenComponent(record, "target")
    assert set(source.record.fields) == {"description"}
    assert record.fields["key"] == "native-ref" and record.fields["group"] == 2
    empty = ModelToken()
    single = ModelToken(components=(source,))
    repeated = ModelToken(components=(source, target, source))

    for tokens, expected in (((), 0), ((empty,), 0), ((single,), 16), ((empty, repeated, single), 64)):
        for preparation in (baseline, alternate):
            columns = preparation.prepare(tokens)
            assert preparation.count_rows(tokens) == columns.record_count == expected
            if tokens and tokens[0] is empty:
                assert columns.field_counts[0] == 1
            if expected:
                assert np.signbit(columns.records.columns[7]).any()


def test_count_only_skips_numeric_encoding_and_column_preparation(monkeypatch: pytest.MonkeyPatch) -> None:
    preparation = EntityTokenPreparation(_vocabulary())
    tokens = (ModelToken(_record()), ModelToken(), ModelToken(_record()))
    expected = preparation.prepare(tokens).record_count

    def unexpected_encoding(*args: object, **kwargs: object) -> None:
        pytest.fail("count-only preparation did encoding work")

    monkeypatch.setattr(inputs.np, "asarray", unexpected_encoding)
    monkeypatch.setattr(inputs.np, "empty", unexpected_encoding)
    monkeypatch.setattr(inputs, "PreparedRecordColumns", unexpected_encoding)
    monkeypatch.setattr(inputs, "PreparedEntityTokens", unexpected_encoding)
    monkeypatch.setattr(inputs, "_indices", unexpected_encoding)
    monkeypatch.setattr(inputs, "_counts", unexpected_encoding)
    monkeypatch.setattr(inputs, "asinh", unexpected_encoding)
    monkeypatch.setattr(inputs, "sorted", unexpected_encoding, raising=False)
    monkeypatch.setattr(inputs._VocabularyPaths, "root", unexpected_encoding)
    monkeypatch.setattr(EntityTokenPreparation, "prepare", unexpected_encoding)
    assert preparation.count_rows(tokens) == expected == 32


def test_row_count_collapses_only_supported_nested_wrappers() -> None:
    preparation = EntityTokenPreparation(_vocabulary())
    root = ModelToken(EntityRecord("card", known(False)))
    assert preparation.count_rows((root,)) == preparation.prepare((root,)).record_count == 3
    cases = (
        (known(None), 1),
        (known([]), 3),
        ({"state": "unknown", "value": "extra"}, 3),
        ({"state": "known", "after": False}, 3),
        (known({"kind": "integer", "value": 2.0}), 1),
        (known({"kind": "integer", "value": 2**63 - 1}), 1),
        (known({"kind": "integer", "value": 2**63}), 5),
        (known({"kind": "integer", "value": True}), 5),
        (known({"kind": "decimal", "value": "NaN"}), 5),
        (known({"kind": "decimal", "value": "bad"}), 5),
        (known({"kind": "decimal", "amount": "1.5"}), 5),
        ({"kind": "integer", "value": 3}, 3),
    )
    for value, count in cases:
        tokens = (ModelToken(EntityRecord("card", {"cost": value})),)
        assert preparation.count_rows(tokens) == preparation.prepare(tokens).record_count == count + 1


@pytest.mark.parametrize("number", [float("inf"), float("nan")])
def test_field_preparation_rejects_nonfinite_values_at_conversion(number: float) -> None:
    preparation = EntityTokenPreparation(_vocabulary())
    tokens = (ModelToken(EntityRecord("card", {"cost": number})),)
    assert preparation.count_rows(tokens) == 2
    with pytest.raises(ModelInputError, match="value is not representable as finite float32"):
        preparation.prepare(tokens)
