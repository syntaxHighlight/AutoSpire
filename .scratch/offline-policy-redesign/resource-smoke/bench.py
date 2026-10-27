"""Bounded production-shape Flow/IQL benchmark; writes only under /tmp."""
import json
import random
import tempfile
import time
from pathlib import Path

from training.config import parse_args
from training.runtime import apply_mps_environment


def emit(**values: object) -> None:
    print(json.dumps(values, sort_keys=True, default=str), flush=True)

def main() -> None:
    args = parse_args(['--config', 'configs/train/flow-iql.yaml', '--set', 'training.loader.workers=0'])
    args.inference_cache_directory = None
    apply_mps_environment(args)
    import torch

    from policy.flow_policy import decode_flow_actions, flow_layouts
    from policy.scene_trace import ArrayTraceStep
    from tests.training.test_flow_iql_workflow import _fixture
    from training.data.cache import CachedTrajectories
    from training.data.loading import load_microbatches
    from training.data.transitions import load_transition_sidecar
    from training.flow_iql import FlowIQLModel, make_target, update
    from training.model_setup import configure_model_runtime, model_config
    from training.optimizers import build_optimizers
    from training.preprocessing import store
    from training.preprocessing.loading import _read, _vocabulary
    from training.resource_measurement import measure_memory

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed + 1)
    meta, items = _read(args.dataset)
    entries = tuple(store.entry_from_item(item) for item in items if item['state'] == 'succeeded')
    assert entries[0].run_hash == '000bf73ab3f5796c'
    vocabulary = _vocabulary(meta['vocabulary'])
    trajectories = CachedTrajectories(args.dataset, entries)
    with load_microbatches(trajectories, [[0]], workers=0, data_jit=args.data_jit) as stream:
        real = list(stream)[0][0]
    certs = load_transition_sidecar(Path('/tmp/autospire-flow-bench-sidecar.json'), dataset_fingerprint='3f7c2be7315101cb7c05c71062ef4459366d90affdcc3fa604600326d2e5828d')
    cert = certs[entries[0].run_hash]
    decisions = [step for step in real if not step.space.terminal]
    entity_counts = []
    for step in decisions:
        assert isinstance(step, ArrayTraceStep)
        entity_counts.append(len(step.array_scene.references))
    max_index = max(range(len(decisions)), key=entity_counts.__getitem__)
    emit(kind='input', run_hash=entries[0].run_hash, history_decisions=len(decisions), history_truncated=False,
         max_entities=max(entity_counts), max_entity_decision=max_index,
         max_demonstrated_action_tokens=max(len(step.action or ()) for step in decisions),
         max_entity_demonstrated_action_tokens=len(decisions[max_index].action or ()),
         td_valid=sum(t.td_valid for t in cert.transitions), has_mc=cert.mc_returns is not None)
    assert len(decisions) == len(cert.transitions) == 637 and cert.mc_returns is None
    model = FlowIQLModel(model_config(args, vocabulary)).to('mps')
    configure_model_runtime(model.policy, args)
    assert model.policy.flow_head is not None
    optimizers = build_optimizers(model, args, output_heads=(model.policy.action_head.score_query,
        model.policy.action_head.score_key, model.policy.value_head.output, model.policy.flow_head.output,
        model.q_head.q1[-1], model.q_head.q2[-1]))
    ema = make_target(model, args)
    emit(kind='model', parameters=sum(p.numel() for p in model.parameters()),
         target_parameters=sum(p.numel() for p in ema.target.parameters()),
         device=args.device, precision=args.precision, trace_backend=args.trace_backend,
         compile_targets=args.compile_targets, activation_checkpointing=args.activation_checkpointing)
    with tempfile.TemporaryDirectory(prefix='autospire-flow-fixture-', dir='/tmp') as temp:
        fixture_args, fixture = _fixture(Path(temp))
        fixture_certs = load_transition_sidecar(Path(fixture_args.transition_sidecar), dataset_fingerprint=fixture.fingerprint)
        inputs = {'bc': ([real], (cert,)), 'mc': ([fixture.trajectories[0]], (fixture_certs['closed'],)),
                  'joint': ([real], (cert,))}
        for stage in ('bc', 'mc', 'joint'):
            if stage == 'joint':
                ema.synchronize(model)
            model.set_stage(stage)
            details: dict[str, float] = {}
            def run() -> dict[str, float]:
                details.update(update(model, optimizers, [inputs[stage]], stage=stage, args=args,
                                      generator=generator, ema=ema if stage == 'joint' else None))
                return details
            started = time.perf_counter()
            memory = measure_memory(run, device='mps', interval_ms=10)
            elapsed = time.perf_counter() - started
            memory['included_in_timing'] = True
            emit(kind='update', stage=stage, input='fixture_closed_two_decisions' if stage == 'mc' else 'real_637_decisions',
                 elapsed_seconds=elapsed, memory=memory, details=details)
    model.eval()
    with torch.no_grad(), torch.autocast('mps', dtype=torch.bfloat16):
        features = model.features([real])
        layouts = flow_layouts(features.memory, features.scenes)
        max_slots = max(len(layout.domains) for layout in layouts)
        idx = max_index
        started = time.perf_counter()
        decoded = decode_flow_actions(model.policy, features.memory, [features.scenes[idx]], features.states[idx:idx+1],
                                      sample=False, generators=[generator])
        torch.mps.synchronize()
        elapsed = time.perf_counter() - started
        action = decoded.actions[0]
        structure = decisions[idx].structure
        assert structure is not None
        structure.complete_command(structure.cursor(action), revision=structure.revision)
        emit(kind='decode', valid=True, scene_entities=entity_counts[idx], decision_index=idx,
             demonstrated_action_tokens=len(decisions[idx].action or ()), generated_action_tokens=len(action),
             scene_flow_slots=len(layouts[idx].domains), max_flow_slots_in_trajectory=max_slots,
             fallback=decoded.fallbacks[0], elapsed_seconds=elapsed)

if __name__ == '__main__':
    main()
