# Batched policy inference evidence

## MPS fixture benchmark

Measured on Apple Silicon MPS with PyTorch 2.14.1, the small policy fixture in
`tests.policy.test_policy_session`, one prior decision per session, greedy
decode, two warmups and seven timed calls. The reference is a frozen pre-batch
workspace snapshot executing the original single-session `act()` loop once per
session. The candidate uses the new `act_batch()` API. Both use the same model
fixture, backend, precision and number of decisions per measured row.

The initial comparison used mismatched SDPA weights and different allocator
cache handling; those figures were withdrawn. The corrected scripts initialize
each backend from the same seed, record model/source hashes, use matching
precision, inference mode, history prefix, observations, action spaces, two
warmups, synchronization and allocator policy. All 12 eager old/new pairs have
matching weight hashes, prefix actions, measured actions, action-space sizes
and model configs.

| Batch | Frozen serial median | New eager batch median | Total latency reduction |
| --- | ---: | ---: | ---: |
| 1 | 16.6–21.7 ms | 16.1–20.4 ms | 1.6–12.3% |
| 4 | 64.0–87.6 ms | 27.8–30.5 ms | 56.6–65.1% |
| 8 | 133.7–163.5 ms | 35.2–36.7 ms | 73.6–78.2% |

Ranges cover SDPA/GDN2 and FP32/BF16. The fixture alternates the map and
card-selection observations across sessions, with one committed history
decision before each measured decision. Each measured action has two tokens;
prefix and measured actions match for every old/new pair. This small fixture
does not establish latency for production scale or longer history distributions.

“Amortized ms per decision” is total batch-call latency divided by batch size;
it is not per-request latency. The batch call’s wall time is reported separately
in the JSON. The `post_call_live_allocated_delta_bytes` value is the change in
currently allocated MPS memory after synchronization, not temporary peak memory.

Compiled batch-size-4 medians are 29.1–30.5 ms, close to eager batch size 4 in
this fixture. The first decision after a prefixed history ranged from 28 ms for
GDN2 to 1.7–1.8 s for SDPA. That timing is not a complete cold start: model
construction and loading are excluded, and the untimed prefix may already
compile some targets. A separate bounded run with an empty dedicated Inductor
cache measured 8.38 s from session creation through the first SDPA BF16 batch-1
compiled decision. Model construction/loading and process startup remain
excluded.

Under compiled GDN2 BF16 at batch size 4, the greedy map-node reference differed
from the eager result (`map:0:1:3` versus `map:0:1:6`); both actions had the same
two-token depth. Compiled and eager timings are reported separately.

The corrected benchmark synchronizes after fixture/session setup and before
starting the first-decision timer. It does not clear the MPS allocator between
samples; both old and new loops use the same policy. The seven-sample P95 is the
maximum observed call time.

A separate same-weight single-decision diagnostic measured 19.85 ms for the
frozen serial path and 22.06 ms for the batch path (about 11% higher). It uses
the same SDPA BF16 state hash as the main matrix, but is a one-decision probe;
the main matrix's batch-1 medians were close to parity across backend and
precision, so this is not a general single-call regression estimate.

`mps-memory-results.json` is a separate-process diagnostic, not a latency
measurement. At B1/B8, sampled MPS current-allocation peaks were 2.18/3.27 MiB
for SDPA and 2.95/9.64 MiB for GDN2; sampled driver-allocation peaks were
12.52/13.98 MiB for SDPA and 12.19/21.75 MiB for GDN2. The process RSS peak
delta over the inference window ranged from 7.7 to 51.1 MiB. `ru_maxrss` covers
the full process and is not device-only memory. MPS numbers are maxima from
2-ms bounded sampling and are lower bounds on transient peaks; brief peaks may
be missed.

`supplementary-results.json` adds eager BF16 measurements for zero versus three
history decisions, SDPA/GDN2 and B1/B4. It shows the small fixture's sensitivity
to retained history; it does not represent a game-history distribution. The
same file records a first compiled decision with an empty dedicated cache.

Separate decoder-only measurements (`decoder-change-before.json` and
`decoder-change-after.json`) compare two current-source decoder revisions on
SDPA BF16 with the small fixture. Median batch totals changed 46.29→46.33 ms at
B1, 94.21→91.95 ms at B4, and 100.71→99.47 ms at B8. The B1 result is unchanged
within measurement noise; B4/B8 shifts are small. These component measurements
do not establish a general speedup and are not the withdrawn legacy-vs-batch
comparison.

## Engine-backed checks

`engine-results.json` records paired `PolicySession` batch calls with two real
game engines for combat, nested card selection and Crystal choice flows. The
calls used one MPS BF16 model with the `scene`, `action_encoder` and `query_head`
compile targets enabled. Actions were accepted by the engine, log probabilities
were finite, and both histories advanced.

`evaluate-games-results.json` records the bounded `evaluate_games` run: two
Ironclad games, two workers, configured batch size 2, sample decisions,
`max_actions=4`. Both games exhausted the deliberate action budget and were
reported as `timeout`; there were zero `engine_error` outcomes. The scheduler
invoked the policy eight times with actual batch sizes `[1,1,1,1,1,1,1,1]`.
The independent paired-session smoke covers simultaneous multi-session API
dispatch; this evaluator run confirms the real scheduler-to-engine path but did
not happen to align worker readiness into a size-2 decision batch.

## Reproduction

From the repository root, with the MPS-enabled environment:

```sh
PYTHONPATH=src:. uv run --project . python docs/validation/evidence/batched-policy-inference-2026-10-24/benchmark.py
```

This writes `/tmp/autospire-batched-inference-mps.json`. The measured data is
preserved in [mps-results.json](mps-results.json) and the frozen serial
reference is [legacy-serial-results.json](legacy-serial-results.json).

To recreate the frozen pre-batch source at the benchmark base commit and apply
the recorded BF16 precision-boundary patch without changing the active checkout:

```sh
baseline_root="$(mktemp -d /tmp/autospire-frozen.XXXXXX)"
git archive 84660c7a6dbbd5d903e699df801a3db67314242c | tar -x -C "$baseline_root"
git -C "$baseline_root" apply --unidiff-zero "$PWD/docs/validation/evidence/batched-policy-inference-2026-10-24/baseline-bf16.patch"
PYTHONPATH="$baseline_root/src:$baseline_root" uv run --project . python docs/validation/evidence/batched-policy-inference-2026-10-24/legacy-serial-benchmark.py --baseline-root "$baseline_root"
```

The history probes run one configuration per fresh process with
`supplementary-benchmark.py --backend <sdpa|gdn2> --batch-size <1|4> --history-decisions <0|3>`.
The cold compile run requires an empty cache directory:

```sh
cache_root="$(mktemp -d /tmp/autospire-inductor-cache.XXXXXX)"
TORCHINDUCTOR_CACHE_DIR="$cache_root" PYTHONPATH=src:. uv run --project . python docs/validation/evidence/batched-policy-inference-2026-10-24/supplementary-benchmark.py --backend sdpa --batch-size 1 --history-decisions 0 --compiled
```

The engine smokes require the local `vendor/sts2-cli` engine and configured
.NET runtime. `engine_batch_smoke.py` runs the paired-session check.
`evaluate-games-smoke.py` runs the bounded scheduler check; it writes its
journal under `/tmp/autospire-evaluate-games-batch-smoke` and its compact result
to `/tmp/autospire-evaluate-games-batch-smoke.json`.

The memory diagnostic runs in its own process and performs no latency timing.
After one history-prefix decision it samples current and driver MPS allocations
at a bounded interval while repeatedly serving one fixed batch configuration.
The per-process `ru_maxrss` is a lifetime process peak. MPS peaks are maxima of
bounded samples, so they are lower bounds and may miss short-lived allocations.
Run one configuration per process (at least both backends at batch sizes 1 and
8), for example:

```sh
PYTHONPATH=src:. uv run --project . python docs/validation/evidence/batched-policy-inference-2026-10-24/memory-diagnostic.py --backend sdpa --batch-size 1
```

The script writes a compact result under `/tmp/autospire-batch-memory-*.json`.
