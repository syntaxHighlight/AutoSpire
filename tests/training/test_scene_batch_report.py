"""Resource reports follow packed Scene grouping instead of rectangular padding."""

from encoding.owner_layout import prepare_owner_layout
from policy.host_scene_inputs import prepare_scene_groups
from policy.trace_input import TraceStep
from tests.policy.test_mlx_policy import decision
from tests.policy.test_mlx_special_actions import crystal_decision, special_model
from training.analysis import _scene_batch_report


def test_report_uses_total_entities_and_distinguishes_allocated_padding() -> None:
    steps = (decision(), crystal_decision())
    model = special_model(steps)
    trajectory = tuple(TraceStep(step.observation, step.space, step.action) for step in steps)
    prepared = model.prepare_trajectories([steps])[0]
    counts = [prepare_owner_layout(step.array_scene, model.vocabulary,
              referenced_refs=step.space.structure.references).interaction_count for step in prepared]
    assert counts[0] != counts[1]
    model.scene_batch_size = 2
    model.scene_entity_slots = sum(counts)
    # The former B*Emax estimator would incorrectly split this pair.
    assert 2 * max(counts) > model.scene_entity_slots
    report = _scene_batch_report(model, trajectory)
    assert report['group_count'] == 1 and report['group_size_max'] == 2
    assert report['packed_entities_max'] == sum(counts)
    groups = prepare_scene_groups([step.array_scene for step in prepared],
        [step.space.structure.references for step in prepared], model.vocabulary,
        max_scenes=2, entity_slots=sum(counts))
    allocated = groups[0].inputs[2].shape[0]
    assert report['allocated_entity_slots_max'] == allocated
    assert report['entity_padding_slots'] == allocated - sum(counts)
    assert report['cross_attention_cells_max'] == (
        sum(counts) * model.policy_config.scene_heads * model.policy_config.summary_queries)

    model.scene_entity_slots = min(counts) - 1
    report = _scene_batch_report(model, trajectory)
    assert report['group_count'] == 2
    assert report['interaction_token_count'] == sum(counts)
    assert report['packed_entities_max'] == max(counts)
