from dataclasses import replace

import mlx.core as mx
import pytest

from autospire.actions import ActionRoot, ActionSpace, CompleteAction
from autospire.history import DecisionRef
from autospire.mlx_model.history_checkpoints import HistoryReadoutCheckpoints
from autospire.mlx_model.inputs import SceneRecords, known
from autospire.mlx_model.transitions import PolicyTrainingStep

pytestmark = pytest.mark.metal


def test_training_step_keeps_the_confirmed_decision_reference() -> None:
    scene = SceneRecords.from_observation({"player": {"hp": known(30)}, "scene": {"type": "map"}})
    action = CompleteAction("leave", scope="room")
    space = ActionSpace((ActionRoot(action=action),))
    ref = DecisionRef("run", 5)
    step = PolicyTrainingStep.from_transition(scene, scene, space, action, decision_ref=ref)
    assert step.decision_ref is ref


def test_checkpoint_budget_causal_position_and_retry_identity() -> None:
    scene = SceneRecords.from_observation({"player": {"hp": known(30)}, "scene": {"type": "map"}})
    action = CompleteAction("leave", scope="room")
    space = ActionSpace((ActionRoot(action=action),))
    refs = [DecisionRef("run", revision) for revision in (0, 4, 7)]
    first, second, third = (PolicyTrainingStep.from_transition(scene, scene, space, action, decision_ref=ref)
                            for ref in refs)
    readout = mx.ones((2, 16))
    store = HistoryReadoutCheckpoints("original", readout.nbytes)
    store.remember(refs[1], 1, readout)
    store.remember(refs[2], 2, readout)
    assert store.metrics()["bytes"] == store.metrics()["peakBytes"] == readout.nbytes
    assert store.metrics()["skipped"] == 1
    retry = replace(second, decision_ref=DecisionRef("run", 4))
    assert store.take_prefix((first, retry), 1) is None
    assert store.take_prefix((first, third, second), 2) is None
    paired = store.take_prefix((first, second), 1)
    assert paired is not None and paired[0] is readout
    assert store.metrics()["bytes"] == 0
    store.remember(refs[1], 1, readout)
    assert store.take_prefix((first, second, third), 2) is None
    assert store.metrics()["bytes"] == 0
    assert store.for_policy("original") is store
    store.remember(refs[1], 1, readout)
    assert store.for_policy("updated") is None
    assert store.metrics()["bytes"] == 0
    disabled = HistoryReadoutCheckpoints("original", 0)
    disabled.remember(refs[1], 1, readout)
    assert disabled.take_prefix((first, second), 1) is None
    assert disabled.metrics()["peakBytes"] == 0
