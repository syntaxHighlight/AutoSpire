"""Check every converted observation against a training-only frozen vocabulary."""

import argparse
import collections
import gzip
import json
from pathlib import Path

from autospire.actions import ActionSpace
from autospire.observation import ObservationAdapter, ProtocolError
from autospire.tensors import Vocabulary, collate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train = set(json.loads(args.split.read_text())["split_runs"]["train"])
    rows = json.loads((args.dataset / "conversion-summary.json").read_text())
    samples = []
    for row in rows:
        if not row["samples"]:
            continue
        adapter = ObservationAdapter(game_build="24724944", ascension=row["ascension"])
        with gzip.open(
            args.dataset / "converted" / (row["run_hash"] + ".samples.jsonl.gz"), "rt"
        ) as source:
            for line in source:
                sample = json.loads(line)
                samples.append((row["run_hash"], adapter.encode(sample["observation"]), sample))
    vocabulary = Vocabulary.from_observations([obs for run, obs, _ in samples if run in train])
    vocabulary = vocabulary.with_catalog(json.loads(Path("data/catalog-24724944.json").read_text()))
    errors = collections.Counter()
    for _, observation, sample in samples:
        try:
            collate([observation], vocabulary)
            space = ActionSpace.from_response(sample["observation"])
            action = tuple(sample["action"])
            command = space.command(action, revision=space.revision)
            assert space.tokens(command, revision=space.revision) == action
        except ProtocolError as error:
            errors[str(error)] += 1
    report = {
        "samples": len(samples),
        "passed": len(samples) - sum(errors.values()),
        "errors": dict(errors),
        "vocabulary_fingerprint": vocabulary.fingerprint(),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
