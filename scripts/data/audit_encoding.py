"""Check every converted observation against a training-only frozen vocabulary."""

import argparse
import collections
import gzip
import json
from pathlib import Path

from encoding.prepared import PreparedSceneInput
from encoding.scene_input import SceneInputAdapter
from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter, ProtocolError


def observations(dataset, rows):
    """Stream observations so dataset size does not set peak tensor/observation memory."""
    for row in rows:
        adapter = ObservationAdapter(game_build="24724944", ascension=row["ascension"])
        with gzip.open(
            dataset / "converted" / (row["run_hash"] + ".samples.jsonl.gz"), "rt"
        ) as source:
            for line in source:
                sample = json.loads(line)
                yield row["run_hash"], adapter.encode(sample["observation"]), sample


def audit_samples(samples, vocabulary):
    errors = collections.Counter()
    examples = collections.defaultdict(list)
    count = failed = 0
    for run, observation, sample in samples:
        count += 1
        problems = {
            f"unknown category: {field}:{value}"
            for field, value in vocabulary.missing_categories(observation)
        }
        problems.update(
            f"unknown relation: {relation.kind}"
            for relation in observation.relations
            if relation.kind not in vocabulary.relations
        )
        if not problems:
            try:
                PreparedSceneInput.from_scene(SceneInputAdapter().encode(observation), vocabulary)
            except ProtocolError as error:
                problems.add(str(error))
        # Legal-action audit is independent of categorical coverage.
        try:
            space = ActionSpace.from_response(sample["observation"])
            action = tuple(sample["action"])
            command = space.command(action, revision=space.revision)
            if space.tokens(command, revision=space.revision) != action:
                raise ProtocolError("action round trip mismatch")
        except ProtocolError as error:
            problems.add(str(error))
        failed += bool(problems)
        errors.update(problems)
        for problem in sorted(problems):
            if len(examples[problem]) < 5:
                examples[problem].append({"run_hash": run, "sequence": sample["sequence"]})
    return {
        "samples": count,
        "passed": count - failed,
        "failed_samples": failed,
        "errors": dict(sorted(errors.items())),
        "examples": dict(sorted(examples.items())),
        "vocabulary_fingerprint": vocabulary.fingerprint(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    split = json.loads(args.split.read_text())["split_runs"]
    train, validation = set(split["train"]), set(split["validation"])
    rows = [
        r
        for r in json.loads((args.dataset / "conversion-summary.json").read_text())
        if r["samples"] and not r.get("excluded")
    ]
    if any(r.get("replay_eligibility_version") != 1 for r in rows):
        raise ValueError("Reconvert unscreened sources before auditing")
    if (
        not train
        or not validation
        or train & validation
        or train | validation != {r["run_hash"] for r in rows}
    ):
        raise ValueError("Split must cover eligible runs exactly without overlap")
    vocabulary = Vocabulary.from_observations(
        obs for _, obs, _ in observations(args.dataset, [r for r in rows if r["run_hash"] in train])
    )
    vocabulary = vocabulary.with_catalog(json.loads(Path("data/catalog-24724944.json").read_text()))
    report = audit_samples(observations(args.dataset, rows), vocabulary)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if report["failed_samples"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
