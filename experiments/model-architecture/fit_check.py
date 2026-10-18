"""Controlled policy-fit and historical-summary checks; not game-quality evaluation."""

import json
from dataclasses import replace
from pathlib import Path

import torch
from samples import card_selection_example, fixture_steps

from encoding.scene_input import SceneInputAdapter
from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from game.observation import integer
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceStep

torch.set_num_threads(2)
torch.manual_seed(11)
steps = fixture_steps()
observations = [step.observation for step in steps]
spaces = [step.space for step in steps]
actions = [step.action for step in steps]
model = SceneTracePolicy(
    SceneTraceConfig(
        Vocabulary.from_observations(observations),
        dimension=32,
        heads=4,
        summary_tokens=2,
        scene_layers=1,
        trace_layers=1,
    )
)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0)
initial = float(model.loss(model.encode([[s] for s in steps])).detach())
for iteration in range(120):
    optimizer.zero_grad()
    loss = model.loss(model.encode([[s] for s in steps]))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
    optimizer.step()
model.eval()
with torch.no_grad():
    memory = model.encode([[s] for s in steps])
    final = float(model.loss(memory))
    decoded = model.act(memory, spaces)
report = dict(
    fixture_fit=dict(
        initial_loss=initial,
        final_loss=final,
        updates=120,
        complete_actions=len(steps),
        exact_actions=sum(a == b for a, b in zip(actions, decoded)),
    )
)

by_scene = {}
for step, actual in zip(steps, decoded, strict=True):
    kind = SceneInputAdapter().encode(step.observation).scene_type
    item = by_scene.setdefault(kind, dict(actions=0, exact_actions=0))
    item["actions"] += 1
    item["exact_actions"] += int(step.action == actual)
report["fixture_fit"]["by_scene"] = by_scene
# Current observations are identical; only a previous scene's visible gold differs.
base = card_selection_example()
cards = list(base.space.selection.candidates)[:2]
forced = ActionSpace("forced", {("end_turn",): dict(cmd="action", action="end_turn", args={})})
traces = []
for gold, card in zip((0, 100), cards):
    previous = replace(
        base.observation,
        entities=tuple(
            replace(e, numbers={**e.numbers, "gold": integer(gold)})
            if e.entity_type == "player"
            else e
            for e in base.observation.entities
        ),
    )
    traces.append(
        (
            TraceStep(previous, forced, ("end_turn",)),
            replace(base, action=("select_cards", card, "finish")),
        )
    )
model = SceneTracePolicy(
    SceneTraceConfig(
        Vocabulary.from_observations(s.observation for t in traces for s in t),
        dimension=32,
        heads=4,
        summary_tokens=2,
        scene_layers=1,
        trace_layers=1,
    )
)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0)
for iteration in range(180):
    optimizer.zero_grad()
    loss = model.loss(model.encode(traces))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
    optimizer.step()
model.eval()
with torch.no_grad():
    memory = model.encode(traces)
    scores = model.score(memory, [("select_cards",)] * 2, [base.space] * 2)
    gold_probs = [
        float(scores.logits[i].softmax(0)[scores.tokens[i].index(card)])
        for i, card in enumerate(cards)
    ]
    ablated = memory.summaries.clone()
    for indices in memory.scene_indices:
        ablated[indices[0]] = 0
    without = model.score(
        replace(memory, summaries=ablated), [("select_cards",)] * 2, [base.space] * 2
    )
    no_history = [
        float(without.logits[i].softmax(0)[without.tokens[i].index(card)])
        for i, card in enumerate(cards)
    ]
report["controlled_history"] = dict(
    updates=180,
    correct_card_probabilities=gold_probs,
    zeroed_history_summary_probabilities=no_history,
)
output = Path(".local/experiments/model-architecture/fit-check.json")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report), flush=True)
