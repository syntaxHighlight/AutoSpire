import asyncio
import os
from dataclasses import replace
from pathlib import Path

import pytest

from autospire.actions import BoundActions, CompleteAction
from autospire.engine import EngineOptions, EngineSession
from autospire.json_types import JSONObject
from autospire.mlx_model.inputs import SceneRecords
from autospire.observation import project_sections
from autospire.publication import Publication
from autospire.transport import EngineReply
from autospire.typed_publication import TypedDecision

pytestmark = [
    pytest.mark.native_engine,
    pytest.mark.metal,
    pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime"),
]


def _decision(reply: EngineReply) -> Publication:
    if isinstance(reply.body, TypedDecision):
        return Publication.from_typed(reply.body)
    return Publication.from_frame(reply.frame)


async def _combat_boundaries(
    columns: bool, *, action_ir: bool = False, typed: bool = False,
) -> list[tuple[Publication, BoundActions, SceneRecords]]:
    options = EngineOptions(
        Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"),
    )
    flags = tuple(flag for selected, flag in (
        (columns, "--card-parameter-columns"), (action_ir, "--combat-action-ir"),
    ) if selected)
    enter = {"cmd": "enter_room", "type": "combat", "encounter": "NIBBITS_NORMAL"}
    async with await EngineSession.launch(options, legacy_diagnostic=None if typed else flags) as session:
        await session.start_run("card-parameter-columns")
        await session.send({"cmd": "set_player", "deck": ["PURITY", "BASH", "STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "WOUND"]})
        publication = _decision(await session.send_reply(enter))
        boundaries: list[tuple[Publication, BoundActions, SceneRecords]] = []
        for expected in ("combat_play", "card_select", "combat_play"):
            assert publication.phase == expected
            assert ("card_parameter_format" in publication.extensions) is columns
            assert (publication.combat_domain is not None) is action_ir
            assert publication.is_typed is typed
            assert ("legal_actions" in publication.extensions) is not action_ir
            if expected == "card_select":
                prompt = publication.extensions["prompt"]
                assert isinstance(prompt, dict) and ("candidates" in prompt) is not action_ir
            binding = BoundActions.bind(publication)
            sections = project_sections(publication, binding, model_view=True, index_scene=typed)
            scene = sections.scene_records if typed else SceneRecords.from_observation(sections.canonical())
            assert scene is not None
            boundaries.append((publication, binding, scene))
            if len(boundaries) == 3:
                break
            if expected == "combat_play":
                cards = publication.extensions["cards"]
                assert isinstance(cards, list)
                purity = next(row for row in cards if isinstance(row, dict) and row["zone"] == "hand" and row["kind"] == "CARD.PURITY")
                ref = purity["ref"]
                assert isinstance(ref, str)
                action = CompleteAction("use", source=ref)
            else:
                action = CompleteAction("choose", control="submit", selected=())
            command = binding.route(action, publication.revision)
            assert command is not None
            publication = _decision(await session.send_reply(command))
        warm = await session.start_run("card-column-warm", reuse=True)
        assert ("card_parameter_format" in warm.publication.extensions) is columns
        if action_ir:
            warmed_combat = _decision(await session.send_reply(enter))
            assert warmed_combat.combat_domain is not None
            assert "legal_actions" not in warmed_combat.extensions
        return boundaries


def test_native_combat_and_empty_hand_submission_match_frozen_policy() -> None:
    import mlx.core as mx

    from autospire.config import ModelConfig
    from autospire.mlx_model.inputs import EntityVocabulary
    from autospire.mlx_model.policy import ScenePolicy

    mx.random.seed(912)
    vocabulary = EntityVocabulary.from_catalog({"definitions": [], "accepted_tag_vocabulary": []}, "a" * 64)
    model = ScenePolicy(vocabulary, ModelConfig(16, 2, 2, 1, 1, 1, history_architecture="gru"))
    mx.eval(model.parameters())
    reference = asyncio.run(_combat_boundaries(False))
    columns = asyncio.run(_combat_boundaries(True))
    action_ir = asyncio.run(_combat_boundaries(False, action_ir=True))
    typed = asyncio.run(_combat_boundaries(True, action_ir=True, typed=True))
    for left, middle, right, candidate in zip(reference, columns, action_ir, typed, strict=True):
        baseline = left[2]
        # Instance keys are allocated afresh per process. Entity records already
        # resolve all public references to scene-local relation endpoints.
        entities = [replace(entity, native_reference=None) for entity in baseline.entities]
        for records in (middle[2], right[2], candidate[2]):
            assert entities == [replace(entity, native_reference=None) for entity in records.entities]
            assert baseline.attention_relations == records.attention_relations
        scores: list[list[tuple[JSONObject | None, float]]] = []
        for publication, binding, records in (left, middle, right, candidate):
            assert binding.space is not None
            prepared = model.host.action(records, binding.space)
            decision = model.decisions([prepared], [model.history_readout([])])[0]
            side: list[tuple[JSONObject | None, float]] = []
            for seed in (0, 1, 2):
                sample = model.sample_batch([decision], [seed])[0]
                side.append((binding.route(sample.action, publication.revision), sample.log_probability))
            scores.append(side)
        for (command, logp), *others in zip(*scores, strict=True):
            for other_command, other_logp in others:
                assert command is not None and command == other_command
                assert logp == pytest.approx(other_logp, abs=1e-6, rel=0)
