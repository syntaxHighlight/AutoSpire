"""Fit a small combat behavior-cloning baseline to checked replay segments."""

import argparse
import collections
import gzip
import json
import random
from pathlib import Path

import torch

from autospire.actions import ActionSpace
from autospire.observation import ObservationAdapter
from autospire.policy import PolicyConfig, PolicyModel
from autospire.tensors import Vocabulary, collate


def split_runs(rows):
    """Connected components prevent shared player OR seed crossing the split."""
    groups = []
    for row in rows:
        keys = {("player", row["player_group"]), ("seed", row["seed_hash"])}
        members = [row["run_hash"]]
        separate = []
        for group_keys, group_members in groups:
            if keys & group_keys:
                keys |= group_keys
                members += group_members
            else:
                separate.append((group_keys, group_members))
        # Existing components are disjoint, so one pass suffices.
        groups = separate + [(keys, members)]
    random.Random(42).shuffle(groups)
    if len(groups) < 2:
        raise ValueError("Need at least two independent player/seed groups")
    count = max(1, round(len(groups) * 0.2))
    validation = {run for _, members in groups[:count] for run in members}
    return validation, len(groups)


def eligible_rows(summaries):
    rows = [r for r in summaries if r["samples"] and not r.get("excluded")]
    if any(r.get("replay_eligibility_version") != 1 for r in rows):
        raise ValueError("Reconvert dataset: whole-run console/missing-start screening required")
    return rows


def covered_samples(samples, vocabulary, *, allow_exclusions=False):
    """Unknown categories require an explicit opt-in to exclude whole samples."""
    valid = []
    errors = collections.Counter()
    for sample in samples:
        missing = vocabulary.missing_categories(sample[0])
        if missing:
            errors.update(f"unknown category: {field}:{value}" for field, value in missing)
        else:
            # Malformed observations and other protocol failures are never filtered.
            collate([sample[0]], vocabulary)
            valid.append(sample)
    if errors and not allow_exclusions:
        raise ValueError(
            "Frozen vocabulary does not cover the dataset; fix the catalogue or explicitly "
            "use --allow-vocabulary-exclusions: " + json.dumps(dict(errors), sort_keys=True)
        )
    return valid, dict(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--allow-vocabulary-exclusions",
        action="store_true",
        help="Explicitly exclude samples with unknown categories and report their counts",
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    random.seed(42)
    summaries = json.loads((args.dataset / "conversion-summary.json").read_text())
    rows = eligible_rows(summaries)
    validation, group_count = split_runs(rows)
    partitions = {"train": [], "validation": []}
    for row in rows:
        adapter = ObservationAdapter(game_build="24724944", ascension=row["ascension"])
        path = args.dataset / "converted" / (row["run_hash"] + ".samples.jsonl.gz")
        with gzip.open(path, "rt") as source:
            for line in source:
                sample = json.loads(line)
                observation = adapter.encode(sample["observation"])
                space = ActionSpace.from_response(sample["observation"])
                action = tuple(sample["action"])
                space.command(action, revision=space.revision)
                partition = "validation" if row["run_hash"] in validation else "train"
                partitions[partition].append((observation, space, action))
    vocabulary = Vocabulary.from_observations([s[0] for s in partitions["train"]])
    vocabulary = vocabulary.with_catalog(json.loads(Path("data/catalog-24724944.json").read_text()))
    exclusions = collections.Counter()
    excluded_samples = {}
    for name, samples in partitions.items():
        valid, errors = covered_samples(
            samples, vocabulary, allow_exclusions=args.allow_vocabulary_exclusions
        )
        exclusions.update({name + ": " + error: count for error, count in errors.items()})
        excluded_samples[name] = len(samples) - len(valid)
        partitions[name] = valid
    if any(not samples for samples in partitions.values()):
        raise ValueError(f"Empty partition after frozen-vocabulary filtering: {exclusions}")
    model = PolicyModel(PolicyConfig(vocabulary=vocabulary))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    def batches(samples):
        for start in range(0, len(samples), args.batch_size):
            batch = samples[start : start + args.batch_size]
            yield (
                collate([s[0] for s in batch], vocabulary),
                [s[1] for s in batch],
                [s[2] for s in batch],
            )

    @torch.no_grad()
    def evaluate(samples):
        model.eval()
        loss_sum = token_count = correct = decisions = 0
        random_match = 0.0
        for batch, spaces, actions in batches(samples):
            memory = model.encode(batch)
            tokens = sum(map(len, actions))
            loss_sum += model.loss(memory, spaces, actions).item() * tokens
            token_count += tokens
            predictions = model.act(memory, spaces)
            for action, prediction, space in zip(actions, predictions, spaces, strict=True):
                probability = 1.0
                for step in range(len(action)):
                    probability /= len(space.options(action[:step]))
                if probability < 1:
                    decisions += 1
                    correct += prediction == action
                    random_match += probability
        return {
            "token_ce": loss_sum / token_count,
            "nontrivial_decisions": decisions,
            "exact_action_accuracy": correct / max(1, decisions),
            "uniform_legal_prefix_accuracy": random_match / max(1, decisions),
        }

    report = {
        "method": "mixed-outcome combat behavior cloning; no reward shaping",
        "seed": 42,
        "device": "cpu",
        "parameters": sum(p.numel() for p in model.parameters()),
        "usable_runs": len(rows),
        "independent_groups": group_count,
        "split_runs": {
            name: [
                r["run_hash"]
                for r in rows
                if (r["run_hash"] in validation) == (name == "validation")
            ]
            for name in partitions
        },
        "samples": {name: len(samples) for name, samples in partitions.items()},
        "excluded": dict(exclusions),
        "excluded_samples": excluded_samples,
        "epochs": [],
        "limitations": [
            "Partial replay checks, not full-state equivalence",
            "Offline imitation metrics do not establish win rate",
            "Missing player tokens cannot establish player independence",
        ],
    }
    report["initial_validation"] = evaluate(partitions["validation"])
    print(json.dumps({"initial": report}), flush=True)
    for epoch in range(args.epochs):
        model.train()
        random.shuffle(partitions["train"])
        total = count = 0
        for batch, spaces, actions in batches(partitions["train"]):
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(model.encode(batch), spaces, actions)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tokens = sum(map(len, actions))
            total += loss.item() * tokens
            count += tokens
        metrics = {
            "epoch": epoch + 1,
            "train_token_ce": total / count,
            "validation": evaluate(partitions["validation"]),
        }
        report["epochs"].append(metrics)
        print(json.dumps(metrics), flush=True)
        (args.dataset / "bootstrap-metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    destination = args.dataset / "model"
    model.save_pretrained(destination)
    restored = PolicyModel.from_pretrained(destination)
    batch, spaces, _ = next(batches(partitions["validation"][:2]))
    model.eval()
    restored.eval()
    assert model.act(model.encode(batch), spaces) == restored.act(restored.encode(batch), spaces)
    report["checkpoint_reload_verified"] = True
    (args.dataset / "bootstrap-metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
