"""Export a fixed-observation, one-step torch.export graph for inspection in Netron."""

import argparse
import json
from dataclasses import fields
from pathlib import Path

import torch
from torch import nn

from autospire.encoding.tensors import EntityBatch, EntityGroup, collate
from autospire.game.actions import ActionSpace
from autospire.game.observation import ObservationAdapter
from autospire.policy.model import PolicyConfig, PolicyModel


class PolicyGraph(nn.Module):
    """Tensor inputs with the observation layout and legal prefix fixed for tracing."""

    def __init__(self, model, batch, space, prefix):
        super().__init__()
        self.model = model
        self.batch = batch
        self.space = space
        self.prefix = prefix

    def inputs(self):
        tensors = [self.batch.mask, self.batch.relations]
        names = ["entity_mask", "relations"]
        for kind, group in self.batch.groups.items():
            tensors.extend((group.locations, group.categories))
            names.extend((f"{kind}.locations", f"{kind}.categories"))
            for name, number in group.numbers.items():
                for field in fields(number):
                    tensors.append(getattr(number, field.name))
                    names.append(f"{kind}.{name}.{field.name}")
        return tuple(tensors), names

    def forward(self, *tensors):
        values = iter(tensors)
        mask, relations = next(values), next(values)
        groups = {}
        for kind, group in self.batch.groups.items():
            locations, categories = next(values), next(values)
            numbers = {
                name: type(number)(*(next(values) for _ in fields(number)))
                for name, number in group.numbers.items()
            }
            groups[kind] = EntityGroup(locations, categories, numbers)
        batch = EntityBatch(
            groups, mask, relations, self.batch.references, self.batch.vocabulary_fingerprint,
        )
        return self.model.score(
            self.model.encode(batch), [self.prefix], [self.space],
        ).logits


def load_model(source):
    if source.is_dir():
        return PolicyModel.from_pretrained(source).cpu().eval()
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if "policy_config" not in checkpoint:
        raise ValueError(
            "This older training checkpoint has no vocabulary/config payload; "
            "use the final model/ directory or a newly saved checkpoint."
        )
    model = PolicyModel(PolicyConfig(**checkpoint["policy_config"]))
    model.load_state_dict(checkpoint["model"])
    return model.cpu().eval()


def export_graph(model, observation, space, prefix, output):
    if not space.options(prefix):
        raise ValueError("Export requires an incomplete action prefix with legal candidates")
    if output.exists() or output.with_suffix(".json").exists():
        raise ValueError("Graph output already exists; choose a new --output")
    model = model.cpu().eval()
    batch = collate([observation], model.vocabulary)
    wrapper = PolicyGraph(model, batch, space, prefix).eval()
    inputs, names = wrapper.inputs()
    with torch.no_grad():
        # Python layout/legality checks are intentionally specialized to this observation.
        traced = torch.export.export(wrapper, inputs, strict=False)
        expected = wrapper(*inputs)
        torch.testing.assert_close(traced.module()(*inputs), expected)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.export.save(traced, output)
    restored = torch.export.load(output).module()
    with torch.no_grad():
        torch.testing.assert_close(restored(*inputs), expected)
    metadata = {
        "format": "torch.export",
        "scope": "Fixed observation layout and action prefix; one scoring step, not act()",
        "inputs": [{"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype)}
                   for name, tensor in zip(names, inputs, strict=True)],
        "prefix": list(prefix), "candidates": list(space.options(prefix)),
        "entity_types": list(batch.groups),
        "limitations": [
            "Only entity types and branches exercised by this observation are traced",
            "Entity references, candidate mapping, prefix and tensor shapes are fixed",
            "For graph inspection, not general-purpose deployment or training resume",
        ],
        "policy_config": model.policy_config.to_dict(),
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True,
                        help="Final model directory or new-format training checkpoint")
    parser.add_argument("--sample", type=Path, required=True,
                        help="JSON with a before/observation field, or a raw engine response")
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--prefix", nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True,
                        help="torch.export output ending in .pt2")
    args = parser.parse_args()
    if args.output.suffix != ".pt2":
        parser.error("--output must end in .pt2")
    torch.set_num_threads(4)
    raw = json.loads(args.sample.read_text())
    raw = raw.get("before", raw.get("observation", raw))
    observation = ObservationAdapter(game_build="24724944", ascension=args.ascension).encode(raw)
    export_graph(load_model(args.model), observation, ActionSpace.from_response(raw),
                 tuple(args.prefix), args.output)
    print(f"Netron graph: {args.output}; scope and input map: {args.output.with_suffix('.json')}")


if __name__ == "__main__":
    main()
