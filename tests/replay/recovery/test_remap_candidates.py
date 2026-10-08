"""Correspondence enumeration is bounded and does not select a physical identity."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

import autospire.replay.recovery.remap_candidates as remap

FIXTURE = Path(__file__).parents[2] / "fixtures/replay/remap-candidates/4ee455089e2ee6e2.json"


def decks(group_sizes):
    old, saved = [], []
    for group, size in enumerate(group_sizes):
        for _ in range(size):
            cid = len(old) + 1
            old.append({"c": cid, "id": f"CARD_{group}", "up": 0})
            saved.append({"c": cid + 100, "id": f"CARD_{group}", "up": 0})
    return old, saved


def test_real_twelve_card_nine_pair_source_has_all_six_correspondences():
    fixture = json.loads(FIXTURE.read_text())
    original = deepcopy(fixture)
    assert fixture["provenance"]["raw_sha256"] == (
        "b76a0114f7551d5009ff295be053ddc19499580c8cb076fd5c8306c999df8060"
    )
    assert fixture["provenance"]["old_deck_sequence"] == 110
    assert fixture["provenance"]["remap_sequence"] == 353
    result = remap.enumerate_remap_candidates(
        fixture["old_deck"], fixture["saved_deck"], fixture["explicit_pairs"]
    )
    assert result.candidate_count == len(result.mappings) == 6
    assert len(set(result.mappings)) == 6
    assert len(result.ambiguous_groups) == 1
    group = result.ambiguous_groups[0]
    assert group.old_cids == (6, 7, 8)
    assert group.saved_cids == (65, 66, 67)
    assert group.candidate_count == 6
    assert json.loads(group.signature_json) == {
        "id": "DEFEND_NECROBINDER", "up": 0, "added_floor": 1
    }
    expected = {
        (65, 66, 67), (65, 67, 66), (66, 65, 67),
        (66, 67, 65), (67, 65, 66), (67, 66, 65),
    }
    assert {tuple(dict(m)[cid] for cid in (6, 7, 8)) for m in result.mappings} == expected
    for candidate in result.mappings:
        mapping = dict(candidate)
        assert len(mapping) == len(set(mapping.values())) == 12
        assert all(mapping[p["from"]] == p["to"] for p in fixture["explicit_pairs"])
    assert fixture == original


def test_four_distinct_duplicate_pairs_produce_sixteen_candidates():
    old, saved = decks([2, 2, 2, 2])
    result = remap.enumerate_remap_candidates(old, saved, [])
    assert result.candidate_count == len(set(result.mappings)) == 16
    assert [g.candidate_count for g in result.ambiguous_groups] == [2, 2, 2, 2]
    assert all(len(m) == 8 and len(set(dict(m).values())) == 8 for m in result.mappings)


def test_fixed_pairs_reduce_ambiguity_without_assuming_deck_positions():
    old, saved = decks([3])
    pairs = [{"from": 1, "to": 103}]
    result = remap.enumerate_remap_candidates(old, saved, pairs)
    assert result.mappings == (
        ((1, 103), (2, 101), (3, 102)),
        ((1, 103), (2, 102), (3, 101)),
    )
    # List order carries no preference; explicit recorded pairs remain fixed.
    reordered = remap.enumerate_remap_candidates(old[::-1], saved[::-1], pairs)
    assert reordered == result
    complete = remap.enumerate_remap_candidates(
        old, saved, [{"from": origin, "to": target} for origin, target in result.mappings[1]]
    )
    assert complete.candidate_count == 1 and complete.ambiguous_groups == ()
    assert complete.mappings == (result.mappings[1],)


def test_two_groups_of_four_are_rejected_before_permutation_materialization(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("over-budget input must not expand any permutations")

    monkeypatch.setattr(remap, "permutations", forbidden)
    monkeypatch.setattr(remap, "product", forbidden)
    old, saved = decks([4, 4])
    with pytest.raises(remap.RemapCandidateBudgetExceeded) as caught:
        remap.enumerate_remap_candidates(old, saved, [])
    # The exact count is 4! * 4! = 576; counting stops once 24 * 3!
    # already proves the budget exceeded, rather than finishing factorials.
    assert caught.value.candidate_count_lower_bound == 144
    assert caught.value.max_candidates == 64


def test_huge_ambiguous_group_stops_counting_at_small_lower_bound():
    old, saved = decks([1000])
    with pytest.raises(remap.RemapCandidateBudgetExceeded) as caught:
        remap.enumerate_remap_candidates(old, saved, [])
    assert caught.value.candidate_count_lower_bound == 120


def test_custom_budget_and_inclusive_boundary():
    old, saved = decks([3])
    assert remap.enumerate_remap_candidates(old, saved, [], max_candidates=6).candidate_count == 6
    with pytest.raises(remap.RemapCandidateBudgetExceeded):
        remap.enumerate_remap_candidates(old, saved, [], max_candidates=5)
    old, saved = decks([2] * 6)
    assert remap.enumerate_remap_candidates(old, saved, []).candidate_count == 64


@pytest.mark.parametrize("budget", [True, False, 0, -1, 1.0, "6", None, 65])
def test_invalid_budget(budget):
    with pytest.raises(ValueError, match="max_candidates"):
        remap.enumerate_remap_candidates([], [], [], max_candidates=budget)


@pytest.mark.parametrize("cid", [True, False, 0, -1, 1.0, "1", None])
@pytest.mark.parametrize("side", ["old", "saved", "from", "to"])
def test_cids_are_strict_positive_integers(cid, side):
    old, saved = decks([1])
    pairs = [{"from": 1, "to": 101}]
    if side in ("old", "saved"):
        (old if side == "old" else saved)[0]["c"] = cid
    else:
        pairs[0][side] = cid
    with pytest.raises(ValueError, match="positive integer"):
        remap.enumerate_remap_candidates(old, saved, pairs)


@pytest.mark.parametrize("side", ["old", "saved"])
def test_duplicate_card_cids_rejected(side):
    old, saved = decks([2])
    target = old if side == "old" else saved
    target[1]["c"] = target[0]["c"]
    with pytest.raises(ValueError, match="duplicate CID"):
        remap.enumerate_remap_candidates(old, saved, [])


@pytest.mark.parametrize("pairs", [
    [{"from": 1, "to": 101}, {"from": 1, "to": 102}],
    [{"from": 1, "to": 101}, {"from": 2, "to": 101}],
    [{"from": 1, "to": 101}, {"from": 1, "to": 101}],
])
def test_pairs_must_be_bijective(pairs):
    old, saved = decks([2])
    with pytest.raises(ValueError, match="not bijective"):
        remap.enumerate_remap_candidates(old, saved, pairs)


@pytest.mark.parametrize("pair", [{"from": 9, "to": 101}, {"from": 1, "to": 999}])
def test_pair_endpoint_must_belong_to_deck(pair):
    old, saved = decks([1])
    with pytest.raises(ValueError, match="outside decks"):
        remap.enumerate_remap_candidates(old, saved, [pair])


def test_pair_cannot_cross_signature_even_when_deck_counts_match():
    old, saved = decks([1, 1])
    with pytest.raises(ValueError, match="explicit pair metadata signature mismatch"):
        remap.enumerate_remap_candidates(old, saved, [{"from": 1, "to": 102}])


@pytest.mark.parametrize("field,value", [
    ("id", "OTHER"), ("up", 1), ("added_floor", 7),
    ("enchantment", {"id": "ENCHANTMENT.X", "amount": 2}),
    ("unknown_future_field", {"nested": [1, {"x": True}]}),
])
def test_every_metadata_field_contributes_to_signature(field, value):
    old, saved = decks([1])
    saved[0][field] = value
    with pytest.raises(ValueError, match="signature counts differ"):
        remap.enumerate_remap_candidates(old, saved, [])


@pytest.mark.parametrize("value", [True, 1.0])
def test_json_numeric_types_do_not_collapse_to_integer_signature(value):
    old, saved = decks([1])
    old[0]["opaque"] = 1
    saved[0]["opaque"] = value
    with pytest.raises(ValueError, match="signature counts differ"):
        remap.enumerate_remap_candidates(old, saved, [])


@pytest.mark.parametrize("value", [
    float("nan"), float("inf"), float("-inf"), (1,), b"bytes", {1: "non-string-key"},
])
def test_non_json_or_nonfinite_metadata_rejected(value):
    old, saved = decks([1])
    old[0]["opaque"] = value
    saved[0]["opaque"] = value
    with pytest.raises(ValueError, match="finite JSON"):
        remap.enumerate_remap_candidates(old, saved, [])


def test_nested_metadata_is_preserved_with_key_order_independent_signature():
    old, saved = decks([1])
    old[0]["opaque"] = {"a": [None, True, 1, 1.5], "b": {"x": "雪", "y": 2}}
    saved[0]["opaque"] = {"b": {"y": 2, "x": "雪"}, "a": [None, True, 1, 1.5]}
    assert remap.enumerate_remap_candidates(old, saved, []).mappings == (((1, 101),),)


def test_cycles_raise_validation_error():
    old, saved = decks([1])
    cycle = []
    cycle.append(cycle)
    old[0]["opaque"] = cycle
    with pytest.raises(ValueError, match="cyclic or excessively nested"):
        remap.enumerate_remap_candidates(old, saved, [])


@pytest.mark.parametrize("pairs", [None, (), [None], [{"from": 1}],
                                      [{"from": 1, "to": 101, "extra": 1}]])
def test_pair_structure_is_strict(pairs):
    old, saved = decks([1])
    with pytest.raises(ValueError, match="pairs must be a list|invalid explicit pair"):
        remap.enumerate_remap_candidates(old, saved, pairs)


def test_deck_length_and_group_multiplicity_must_match():
    old, saved = decks([2, 1])
    with pytest.raises(ValueError, match="deck length"):
        remap.enumerate_remap_candidates(old, saved[:-1], [])
    saved[1]["id"] = "CARD_1"
    with pytest.raises(ValueError, match="signature counts differ"):
        remap.enumerate_remap_candidates(old, saved, [])


def test_empty_bijection_has_one_candidate():
    assert remap.enumerate_remap_candidates([], [], []) == remap.RemapCandidates(1, (), ((),))
