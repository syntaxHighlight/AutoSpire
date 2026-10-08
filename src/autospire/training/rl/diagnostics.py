"""Bounded, persistent observations for critic/representation health checks."""

import random
import time
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import torch

from autospire.game.numbers import Availability
from autospire.game.observation import Entity, Number, Observation, Relation
from autospire.monitoring.metrics import fixed_records, probe
from autospire.training.rl.actor import ActorCritic
from autospire.training.rl.rollout import Transition, write_json


def pack(observation: Observation) -> dict[str, Any]:
    entities = []
    for entity in observation.entities:
        numbers = {name: {"value": str(number.value) if isinstance(number.value, Decimal)
                          else number.value, "decimal": isinstance(number.value, Decimal),
                          "status": int(number.status)} for name, number in entity.numbers.items()}
        entities.append({"ref": entity.ref, "entity_type": entity.entity_type,
                         "categories": entity.categories, "numbers": numbers})
    return {"game_build": observation.game_build, "protocol": observation.protocol,
            "entities": entities, "relations": [asdict(r) for r in observation.relations]}


def unpack(raw: dict[str, Any]) -> Observation:
    entities = []
    for entity in raw["entities"]:
        numbers = {name: Number(Decimal(item["value"]) if item["decimal"] else item["value"],
                                Availability(item["status"]))
                   for name, item in entity["numbers"].items()}
        entities.append(Entity(entity["ref"], entity["entity_type"], entity["categories"], numbers))
    result = Observation(raw["game_build"], raw["protocol"], tuple(entities),
                         tuple(Relation(**r) for r in raw["relations"]))
    result.validate()
    return result


@torch.no_grad()
@torch.compiler.set_stance("force_eager")  # type: ignore[untyped-decorator]
def inspect_fixed(
    actor: ActorCritic, observations: list[Observation], *, batch_size: int = 8,
) -> tuple[list[float], dict[str, float]]:
    """Do not compile diagnostic hooks, consume RNG, change modes, or retain gradients."""
    python_rng, cpu_rng = random.getstate(), torch.get_rng_state()
    device = actor.policy.device.type
    gpu_rng = (torch.mps.get_rng_state() if device == "mps" else
               torch.cuda.get_rng_state_all() if device == "cuda" else None)
    modes = [(module, module.training) for module in actor.modules()]
    try:
        actor.eval()
        values = []
        for offset in range(0, len(observations), batch_size):
            values.extend(actor.value(actor.encode(observations[offset:offset + batch_size])).tolist())
        health, _ = probe(actor.policy, [(obs, None, ()) for obs in observations],
                          batch_size=batch_size, diagnostics=False)
        # The existing probe samples the first distinct-card pair in each observation.
        return values, {k: v for k, v in health.items() if k.startswith("representation/")}
    finally:
        for module, mode in modes:
            module.training = mode
        random.setstate(python_rng)
        torch.set_rng_state(cpu_rng)
        if device == "mps":
            torch.mps.set_rng_state(cast(torch.Tensor, gpu_rng))
        elif device == "cuda":
            torch.cuda.set_rng_state_all(cast(list[torch.Tensor], gpu_rng))


def fixed_diagnostics(
    actor: ActorCritic, batch: list[Transition], *, path: Path, samples: int, seed: int,
    anchor_round: int,
) -> dict[str, float]:
    """Persist the first bounded sample; subsequent rounds/resumes inspect the same states."""
    import json

    started = time.monotonic()
    if path.exists():
        saved = json.loads(path.read_text())
        if (saved["schema"] != actor.policy.policy_config.tensor_schema or
                saved["vocabulary"] != actor.policy.vocabulary.fingerprint()):
            raise ValueError("diagnostic sample schema/vocabulary mismatch")
        observations = [unpack(raw) for raw in saved["observations"][:samples]]
        reference = saved["values"][:samples]
        values, health = inspect_fixed(actor, observations)
        reference_round = saved["anchor_round"]
    else:
        selected = fixed_records(batch, samples, seed)
        observations = [row.observation for row in selected]
        values, health = inspect_fixed(actor, observations)
        reference, reference_round = values, anchor_round
        write_json(path, {"version": 1, "schema": actor.policy.policy_config.tensor_schema,
                          "vocabulary": actor.policy.vocabulary.fingerprint(),
                          "anchor_round": anchor_round, "values": values,
                          "observations": [pack(obs) for obs in observations]})
    predictions = torch.tensor(values)
    reference_values = torch.tensor(reference)
    return {**health, "samples": float(len(values)), "anchor_round": float(reference_round),
            "value_mean": float(predictions.mean()),
            "value_std": float(predictions.std(unbiased=False)),
            "value_drift_rms": float((predictions - reference_values).square().mean().sqrt()),
            "seconds": time.monotonic() - started}
