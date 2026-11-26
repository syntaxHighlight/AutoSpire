"""Cross-language, bitwise public encoding checks without loading a game."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from protobuf import Oneof

from autospire import preparation_pb as pb
from autospire.encoding_plan import (
    PreparationPlanError, PreparationProbe, assert_prepared_equal,
    compare_preparation, compare_publication, encoding_plan, prepared_records, public_record_input,
)
from autospire.mlx_model.inputs import (
    EntityRecord, EntityTokenPreparation, EntityVocabulary, ModelToken, TokenComponent,
)
from autospire.json_types import JSONObject, JSONValue

_ROOT = Path(__file__).resolve().parents[2]
_PROBE = _ROOT / "vendor/sts2-cli/tests/Preparation.Checks/bin/Release/net9.0/Preparation.Checks.dll"


def _vocabulary() -> EntityVocabulary:
    return EntityVocabulary.from_catalog({
        "accepted_tag_vocabulary": ["attack", "block"],
        "categories": [],
        "definitions": [{"id": "CARD.STRIKE", "accepted_tags": {"state": "known", "value": ["attack"]}}],
    }, "catalog-test-identity")


def _tokens() -> tuple[ModelToken, ...]:
    fields: JSONObject = {
        "definition": {"state": "known", "value": "CARD.STRIKE"},
        "count": {"state": "known", "value": 0},
        "amount": {"state": "known", "value": {"kind": "integer", "value": 9223372036854775807}},
        "counter": {"state": "known", "value": {"kind": "decimal", "value": "-0"}},
        "damage": [0.0, -0.0, 1e-300, -1e-300, 1e300, -1e300],
        "enabled": {"state": "known", "value": False},
        "hp": {"state": "unknown"}, "block": {"state": "not_provided"},
        "energy": {"state": "not_applicable"}, "missing_category": "unsupported-category",
        "source": "CARD.STRIKE", "target": "unsupported-definition",
    }
    component = TokenComponent(EntityRecord("card", fields), "selected_card")
    return (ModelToken(components=(component, component)), ModelToken(EntityRecord("scene", {})),
            ModelToken(components=()))


@pytest.fixture
def probe() -> Iterator[PreparationProbe]:
    if not _PROBE.exists():
        pytest.skip("Build the standalone Preparation.Checks probe to run cross-language tests")
    instance = PreparationProbe(_PROBE, encoding_plan(_vocabulary()),
                                dotnet=_ROOT / ".local/runtime/dotnet/dotnet")
    yield instance
    instance.close()


def test_plan_binds_ordered_content() -> None:
    plan = encoding_plan(_vocabulary())
    identifier = plan.plan_id
    plan.plan_id = ""
    assert hashlib.sha256(plan.to_binary()).hexdigest() == identifier
    plan.categories.append("tampered")
    assert hashlib.sha256(plan.to_binary()).hexdigest() != identifier


def test_pure_preparer_bitwise_states_roles_numbers_and_routes(probe: PreparationProbe) -> None:
    tokens = _tokens()
    expected = EntityTokenPreparation(_vocabulary()).prepare(tokens)
    actual, measurement = probe.prepare(tokens)
    assert_prepared_equal(expected, actual)
    assert not actual.records.present.flags.writeable
    assert all(not column.flags.writeable and column.base is not None for column in actual.records.columns)
    assert np.signbit(actual.records.columns[7]).any()
    assert measurement.request_bytes > 0 and measurement.reply_bytes > 0
    assert actual.count == 3
    compact_expected = expected.records.distinct_rows(1000)
    compact_actual = actual.records.distinct_rows(1000)
    assert compact_expected is not None and compact_actual is not None
    assert np.array_equal(compact_expected[1], compact_actual[1])
    assert all(a.tobytes() == b.tobytes() for a, b in
               zip(compact_expected[0].columns, compact_actual[0].columns, strict=True))


def test_numeric_boundary_grid(probe: PreparationProbe) -> None:
    # Includes f32 midpoints, signed zero, subnormals and a wide exponent range.
    numbers: list[JSONValue] = [math.ldexp(sign * (1 + step / 32), exponent)
               for sign in (-1, 1) for exponent in range(-1000, 1001, 17) for step in range(33)]
    numbers.extend((0.0, -0.0))
    tokens = (ModelToken(EntityRecord("card", {"damage": numbers})),)
    expected = EntityTokenPreparation(_vocabulary()).prepare(tokens)
    actual, _ = probe.prepare(tokens)
    assert_prepared_equal(expected, actual)


def test_probe_requires_install_identity_and_valid_fact(probe: PreparationProbe) -> None:
    bad = public_record_input(probe.plan, _tokens())
    bad.plan_id = "wrong-plan"
    request = pb.PreparationRequest(request=Oneof(field="prepare", value=bad))
    from autospire.encoding_plan import _frame
    with pytest.raises(PreparationPlanError, match="different installed plan"):
        probe._exchange(_frame(request.to_binary()))
    bad.plan_id = probe.plan.plan_id
    bad.tokens[0].components[0].facts[1].kind = pb.PublicFieldFact.Kind.NUMBER
    with pytest.raises(PreparationPlanError, match="payload does not match"):
        probe._exchange(_frame(request.to_binary()))
    tampered = pb.EncodingPlan.from_binary(probe.plan.to_binary())
    tampered.categories.append("tampered")
    with pytest.raises(PreparationPlanError, match="identity mismatch"):
        probe._exchange(_frame(pb.PreparationRequest(request=Oneof(field="install", value=tampered)).to_binary()))
    # A rejected replacement cannot invalidate the installed warm plan.
    actual, _ = probe.prepare(_tokens())
    assert_prepared_equal(EntityTokenPreparation(_vocabulary()).prepare(_tokens()), actual)


def test_warm_plan_replacement_validates_capabilities_and_invalidates_old_input(probe: PreparationProbe) -> None:
    from autospire.encoding_plan import _frame
    unsupported = pb.EncodingPlan.from_binary(probe.plan.to_binary())
    unsupported.rules_id = "unsupported-rules"
    unsupported.plan_id = ""
    unsupported.plan_id = hashlib.sha256(unsupported.to_binary()).hexdigest()
    with pytest.raises(PreparationPlanError, match="Unsupported public schema or encoding rules"):
        probe._exchange(_frame(pb.PreparationRequest(request=Oneof(field="install", value=unsupported)).to_binary()))

    vocabulary = _vocabulary()
    vocabulary.categories["text:new-category"] = len(vocabulary.categories) + 1
    replacement = encoding_plan(vocabulary)
    reply, _ = probe._exchange(_frame(pb.PreparationRequest(request=Oneof(field="install", value=replacement)).to_binary()))
    assert reply.result is not None and reply.result.field == "installed_plan_id"
    assert reply.result.value == replacement.plan_id
    with pytest.raises(PreparationPlanError, match="different installed plan"):
        probe.prepare(_tokens())
    probe._exchange(_frame(pb.PreparationRequest(request=Oneof(field="install", value=probe.plan)).to_binary()))
    actual, _ = probe.prepare(_tokens())
    assert_prepared_equal(EntityTokenPreparation(_vocabulary()).prepare(_tokens()), actual)


def test_packed_columns_reject_dtype_length_and_dangling_routes(probe: PreparationProbe) -> None:
    from autospire.encoding_plan import _frame
    request = pb.PreparationRequest(request=Oneof(field="prepare", value=public_record_input(probe.plan, _tokens())))
    reply, _ = probe._exchange(_frame(request.to_binary()))
    assert reply.result is not None and reply.result.field == "prepared"
    wire = reply.result.value.to_binary()
    output = pb.PreparedPublicRecords.from_binary(wire)
    output.columns[0].dtype = pb.PackedColumn.DType.FLOAT32_LE
    with pytest.raises(PreparationPlanError, match="dtype or byte length"):
        prepared_records(probe.plan, output, expected_token_count=len(_tokens()), expected_record_count=output.record_count)
    output = pb.PreparedPublicRecords.from_binary(wire)
    assert output.field_owners is not None
    output.field_owners.data = np.full(output.record_count, output.token_count, dtype="<i4").tobytes()
    with pytest.raises(PreparationPlanError, match="owner is out of range"):
        prepared_records(probe.plan, output, expected_token_count=len(_tokens()), expected_record_count=output.record_count)
    output = pb.PreparedPublicRecords.from_binary(wire)
    assert output.present is not None
    output.present.data = b"\x02" + output.present.data[1:]
    with pytest.raises(PreparationPlanError, match="non-boolean"):
        prepared_records(probe.plan, output, expected_token_count=len(_tokens()), expected_record_count=output.record_count)


def test_fixed_public_inputs_forward_reverse_comparison(probe: PreparationProbe) -> None:
    result = compare_preparation(probe, EntityTokenPreparation(_vocabulary()), (_tokens(), _tokens()[:1]), rounds=2)
    assert result["bitwise_equal"] is True
    assert result["samples"] == 4
    extra_bytes = result["extra_request_bytes"]
    assert isinstance(extra_bytes, int) and extra_bytes > 0
    assert result["common_publication_cost_included"] is False


def test_resident_publisher_counts_facts_and_incremental_columns(probe: PreparationProbe) -> None:
    result = compare_publication(probe, EntityTokenPreparation(_vocabulary()), (_tokens(), _tokens()[:1]), rounds=2)
    assert result["bitwise_equal"] is True
    assert result["samples"] == 4
    extra_bytes = result["csharp_extra_reply_bytes"]
    assert isinstance(extra_bytes, int) and extra_bytes > 0
    assert result["game_normalization_measured"] is False


def test_public_fact_shape_requires_root_parent_unique_paths_and_complete_arrays(probe: PreparationProbe) -> None:
    from autospire.encoding_plan import _frame
    kind = pb.PublicFieldFact.Kind
    root = pb.PublicFieldFact(kind=kind.RECORD)
    def number(path: list[str]) -> pb.PublicFieldFact:
        return pb.PublicFieldFact(path=path, kind=kind.NUMBER, value=Oneof(field="number", value=1.0))
    cases = (
        ([], "record root"),
        ([root, number(["lost", "child"])], "no parent container"),
        ([root, number(["a"]), number(["a"])], "duplicated or out of order"),
        ([root, pb.PublicFieldFact(path=["damage"], kind=kind.ARRAY, value=Oneof(field="count", value=0)),
          number(["damage", "3"])], "out of range or order"),
        ([root, pb.PublicFieldFact(path=["damage"], kind=kind.ARRAY, value=Oneof(field="count", value=2)),
          number(["damage", "0"])], "do not match its count"),
    )
    for facts, failure in cases:
        component = pb.PublicRecordComponent(kind="card", primary_definition="CARD.STRIKE", facts=facts)
        data = pb.PreparationInput(plan_id=probe.plan.plan_id, tokens=[pb.PublicRecordToken(components=[component])])
        request = pb.PreparationRequest(request=Oneof(field="prepare", value=data))
        with pytest.raises(PreparationPlanError, match=failure):
            probe._exchange(_frame(request.to_binary()))


def test_public_fact_keys_follow_unicode_scalar_order(probe: PreparationProbe) -> None:
    tokens = (ModelToken(EntityRecord("card", {"\ue000": 0, "\U00010000": 1})),)
    expected = EntityTokenPreparation(_vocabulary()).prepare(tokens)
    actual, _ = probe.prepare(tokens)
    assert_prepared_equal(expected, actual)


def test_prepare_rejects_valid_but_unrelated_empty_response(probe: PreparationProbe, monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.encoding_plan import _frame
    request = pb.PreparationRequest(request=Oneof(field="prepare", value=pb.PreparationInput(plan_id=probe.plan.plan_id)))
    reply, length = probe._exchange(_frame(request.to_binary()))
    def unrelated_reply(_request: bytes) -> tuple[pb.PreparationReply, int]:
        return reply, length
    monkeypatch.setattr(probe, "_exchange", unrelated_reply)
    with pytest.raises(PreparationPlanError, match="shape does not match"):
        probe.prepare(_tokens())
