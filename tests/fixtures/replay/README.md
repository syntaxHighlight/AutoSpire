# Replay test inputs

`defect-reward-session.json` and `regent-reward-session.json` stop at a local
reward view. They come from the bounded reward-session examples for runs
`54850ea03e29d405` and `56eb049997c0e633`. Only the start command and instruction
fields used by execution are retained; source-position metadata is omitted.
These programs contain no saved game projections or raw source logs.

Tests that compile real source logs need an external input directory. Set
`AUTOSPIRE_REPLAY_SOURCES` to that directory. Missing inputs skip the affected
tests before any local experiment metadata is read.

The directory has these optional inputs:

| Path | Contents |
| --- | --- |
| `manifest.json` | An object with a `runs` list containing complete source admission rows |
| `packages/463829e06db4e8b6.json` | A replay package with the restoration trajectory |
| `fixtures/restart-save-roundtrip.json` | An object with the 17-action checkpoint test's `commands` list |
| `baselines/<name>/` | An optional retained native engine used for evidence regression comparisons |

Source rows retain their hash, version, admission evidence and other metadata
from collection. Each row's `path` points to its `.jsonl.gz` file and may be
absolute or relative to the external directory. Each compilation regression
declares the run hash it needs.

Baseline names match the evidence boundary being compared, for example
`checkpoint-engine`, `turn-end-card-evidence-engine` and
`initialization-evidence-engine`. These directories contain the native engine
layout expected by the corresponding harness. Tests skip unavailable baseline
comparisons; current-engine checks with optional comparisons still run.

Keep these larger inputs outside Git. Copy the needed rows from a collection
manifest into `manifest.json` and update relative paths when moving the inputs.
