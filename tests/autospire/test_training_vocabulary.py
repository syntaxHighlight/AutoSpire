import json
from pathlib import Path

import numpy as np
import pytest
import torch

from autospire.engine.mechanism_review import reviewed_effects
from autospire.engine.rust_session import _library_filename, _load_rust_library
from autospire.engine.training_vocabulary import InstalledVocabulary, compile_vocabulary, native_catalog
from autospire.recipes import DecisionRecipes, RecipeRelation
from autospire.representation.scene_layout import scene_layout
from autospire.representation.symbols import NATIVE_OPERATIONS
from autospire.torch_model.recipe_embedding import EntityRecipeEncoder
from autospire.torch_model.scene_encoder import SceneEncoder

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor/spire-sim"
LIB = FORK / "target/campaign/release" / _library_filename()
pytestmark = pytest.mark.skipif(not LIB.is_file(), reason="requires Rust campaign build")


@pytest.fixture(scope="module")
def installed() -> InstalledVocabulary:
    return InstalledVocabulary.load(_load_rust_library(str(LIB)), ROOT, FORK)


def test_plan_binds_semantics_not_source_order(monkeypatch: pytest.MonkeyPatch) -> None:
    lib = _load_rust_library(str(LIB))
    catalog = native_catalog(lib, FORK)
    effects = reviewed_effects(ROOT)
    plan = compile_vocabulary(catalog, effects)
    catalog["definitions"].reverse()
    assert plan == compile_vocabulary(catalog, dict(reversed(effects.items())))
    with monkeypatch.context() as patch:
        patch.setitem(NATIVE_OPERATIONS, "CANCEL", "finish_selection")
        assert plan.vocabulary_id != compile_vocabulary(catalog, effects).vocabulary_id
    changed = compile_vocabulary(catalog, effects, transforms={"cost": "linear"})
    assert changed.vocabulary_id != plan.vocabulary_id
    effects["CARD.BASH"][0]["parameter"] = "VulnerablePower"
    assert compile_vocabulary(catalog, effects).vocabulary_id != plan.vocabulary_id
    with pytest.raises(ValueError, match="ruleset"):
        InstalledVocabulary(lib, compile_vocabulary({**catalog, "rules": "different"}, effects))


def test_native_fields_preserve_distinct_public_facts(installed: InstalledVocabulary) -> None:
    ids = json.loads(installed.plan.payload)["ids"]
    card = {"entity_type": "card", "content_id": "CARD.DEFEND_FOOL"}
    for patch, key in (({}, "state:cost:na"), ({"cost": None}, "state:cost:unknown"),
                       ({"cost": 0}, "state:cost:zero"), ({"cost": -1}, "num:cost")):
        rows = installed.inspect({**card, **patch})
        assert {ids["def:CARD.DEFEND_FOOL"], ids[key]} <= set(rows.indices)
    assert ids["cat:source:hand"] != ids["cat:destination:hand"]
    for reward in ("CARD.BASH", "CARD.DEFEND_FOOL"):
        row = installed.inspect({"entity_type": "displayed_variable", "content_id": "Card", "names": reward})
        assert ids["def:" + reward] in row.indices
    with pytest.raises(ValueError, match="MISSING"):
        installed.inspect({**card, "content_id": "CARD.MISSING"})


def test_effect_amounts_fold_into_one_trainable_token(installed: InstalledVocabulary) -> None:
    ids = json.loads(installed.plan.payload)["ids"]
    card = {"entity_type": "card", "content_id": "CARD.BASH", "cost": 2}
    encoder = EntityRecipeEncoder(installed.plan.table_size, 16)
    scene = SceneEncoder(16, {"effect": 0})
    for damage, vulnerable in ((8, 2), (2, 8), (10, 3)):
        rows = installed.inspect({**card, "stats": {"Damage": damage, "VulnerablePower": vulnerable}})
        assert rows.row_count == 3
        assert rows.coefficients is not None
        for i, (op, value) in enumerate((("damage", damage), ("apply_power", vulnerable)), 1):
            segment = slice(*rows.offsets[i:i+2])
            terms = dict(zip(rows.indices[segment], rows.coefficients[segment], strict=True))
            assert ids["effect:operation:" + op] in terms
            assert terms[ids["num:effect.amount"]] == pytest.approx(np.log1p(value))
        edges = (RecipeRelation(0, 1, "effect", 0), RecipeRelation(0, 2, "effect", 1))
        layout = scene_layout(DecisionRecipes("r", rows, (("hand", 1), ("effects", 2)), edges))
        assert layout.token_count == 1
        encoded = encoder.encode_prepared(encoder.prepare_batch([rows]))
        result, _ = scene.encode_raw([layout.actor_encoding()], encoded)
        result[0, 0].backward()
        grad = encoder.embedding.weight.grad
        assert grad is not None
        assert torch.count_nonzero(grad[ids["effect:operation:damage"]])
        assert torch.count_nonzero(grad[ids["effect:operation:apply_power"]])
    assert installed.inspect({**card, "content_id": "CARD.UPROOT"}).row_count == 1


def test_version_extensions_and_shared_operation(installed: InstalledVocabulary) -> None:
    ids = json.loads(installed.plan.payload)["ids"]
    pet = installed.inspect({"entity_type": "summon", "content_id": "MONSTER.WUPPY", "known": True})
    assert ids["def:MONSTER.WUPPY"] in pet.indices
    assert ids["def:RELIC.WUPPY"] not in pet.indices
    for kind, source, trigger in (("card", "CARD.BASH", "on_play"), ("potion", "POTION.FIRE_POTION", "on_use")):
        rows = installed.inspect({"entity_type": kind, "content_id": source, "stats": {"Damage": 9}})
        effect = rows.indices[rows.offsets[1]:rows.offsets[2]]
        assert {ids["effect:operation:damage"], ids["effect:trigger:" + trigger]} <= set(effect)
        assert ids["def:" + source] not in effect
