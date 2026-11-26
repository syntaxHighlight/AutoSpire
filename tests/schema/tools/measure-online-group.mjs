// node tests/schema/tools/measure-online-group.mjs <fork> <dotnet> <new-directory> <lanes> [seed] [max_submissions] [additional_seed ...]
import { closeSync, mkdirSync, openSync, renameSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { isDeepStrictEqual } from 'node:util';
import { cliProgressProfile, cliRuntimeHashes } from '../../../src/schema/cli-catalog.mjs';
import { collectOnlineLane, loadOnlinePolicy } from './measure-online.mjs';

function cohortIdentity(identity) {
  return { ...cliRuntimeHashes(identity), profile: cliProgressProfile(identity) };
}

// Every lane starts in the same fork and locale. Only the elected publisher asks
// its engine for the large immutable catalogue. Each follower attests its own process.
export function createGroupCatalog(publish) {
  let pending;
  return { async acquire({ loadCatalog, loadIdentity }) {
    let own;
    for (;;) {
      if (!pending) {
        const attempt = Promise.resolve().then(loadCatalog).then(result => {
          const cohort = cohortIdentity(result.runtimeIdentity);
          publish(result.bound.catalog);
          return { ...result, cohort };
        });
        pending = attempt;
        try {
          const { bound, runtimeIdentity } = await attempt;
          return { bound, runtimeIdentity, isPublisher: true };
        } catch (error) {
          if (pending === attempt) pending = undefined;
          throw error;
        }
      }
      const attempt = pending;
      own ??= await loadIdentity();
      const cohort = cohortIdentity(own);
      let publisher;
      try { publisher = await attempt; }
      catch {
        // A failed process cannot supply a catalogue. Another initialized lane
        // can become publisher without retrying the failed lane or any action.
        if (pending === attempt) pending = undefined;
        continue;
      }
      if (!isDeepStrictEqual(publisher.cohort, cohort)) {
        throw new Error('Lane game, engine or startup profile differs from the catalogue publisher');
      }
      return { bound: publisher.bound, runtimeIdentity: own, isPublisher: false };
    }
  } };
}

function saveJson(directory, name, value) {
  const path = join(directory, name);
  const bytes = Buffer.from(JSON.stringify(value) + '\n');
  writeFileSync(path + '.tmp', bytes);
  renameSync(path + '.tmp', path);
  return bytes.length;
}

// The lane stores have already addressed and validated these blocks. Write every
// new block completely before the lane records a snapshot that references it.
function openGroupAssets(directory) {
  const fd = openSync(join(directory, 'assets.jsonl'), 'wx');
  const lengths = new Map();
  const stats = { unique_blocks: 0, repeated_blocks: 0, written_bytes: 0, repeated_bytes_avoided: 0 };
  let failure;
  return { stats, get failure() { return failure; }, close: () => closeSync(fd), record(assets) {
    if (failure) throw failure;
    try {
      for (const asset of assets) {
        const previous = lengths.get(asset.id);
        if (previous !== undefined) {
          stats.repeated_blocks++;
          stats.repeated_bytes_avoided += previous;
          continue;
        }
        const bytes = Buffer.from(JSON.stringify(asset) + '\n');
        writeFileSync(fd, bytes);
        lengths.set(asset.id, bytes.length);
        stats.unique_blocks++;
        stats.written_bytes += bytes.length;
      }
    } catch (error) { failure = error; throw error; }
  } };
}

const stageReaders = {
  wall: s => s.wall_ms, policy: s => s.policy_ms,
  policy_dispatch_queue: s => s.policy_timing?.score_calls > 0 ? s.policy_timing.dispatch_queue_ms : undefined,
  policy_backend_queue: s => s.policy_timing?.score_calls > 0 ? s.policy_timing.backend_queue_ms : undefined,
  policy_inference: s => s.policy_timing?.score_calls > 0 ? s.policy_timing.inference_ms : undefined,
  action_round_trip: s => s.wire?.round_trip_ms, native_handler: s => s.wire?.native?.handler_including_display_ms,
  native_other_decision_display: s => s.wire?.native?.handler_other_decision_display_ms,
  native_handler_remaining: s => s.wire?.native?.handler_remaining_ms,
  observation_extension: s => s.wire?.native?.observation_extension_ms, consume_and_bind: s => s.consumption_ms,
};
const countFields = ['attempts', 'native_action_writes', 'automatic_advance_writes', 'automatic_steps', 'substantive', 'trusted_successors', 'forced',
  'policy_scored_decisions', 'backend_queue_unreported', 'inference_unreported',
  'rejected', 'interrupted', 'abandoned', 'policy_failures', 'missing_native_timing', 'duplicated_requests'];
const runFields = ['continuous_terminal_runs', 'verified_training_eligible_runs', 'verified_training_eligible_decisions',
  'training_excluded_runs', 'training_excluded_decisions'];

function duration(samples) {
  if (!samples.length) return null;
  samples.sort((a, b) => a - b);
  return { count: samples.length, p50_ms: samples[Math.ceil(samples.length * .50) - 1],
    p95_ms: samples[Math.ceil(samples.length * .95) - 1] };
}

export async function collectOnlineGroup({ forkPath, dotnetPath, output, lanes, seed, additionalSeeds = [], budget,
  maxBatchSize = lanes, maxWaitMs = 0, policyPath }) {
  const seeds = Array.isArray(additionalSeeds) ? [seed, ...additionalSeeds] : null;
  if (!forkPath || !dotnetPath || !output || !seeds || seeds.some(value => typeof value !== 'string' || !value)
      || !Number.isSafeInteger(lanes) || lanes < 1 || !Number.isSafeInteger(budget) || budget < 1
      || !Number.isSafeInteger(maxBatchSize) || maxBatchSize < 1
      || !Number.isInteger(maxWaitMs) || maxWaitMs < 0 || maxWaitMs > 2 ** 31 - 1) {
    throw new Error('Expected paths, nonempty seeds, positive lane, batch and step counts, and a valid integer wait in ms');
  }
  const start = performance.now();
  mkdirSync(output);
  const assets = openGroupAssets(output);
  let catalog = null;
  const sharedCatalog = createGroupCatalog(value => {
    const at = performance.now();
    const bytes = saveJson(output, 'catalog.json', value);
    catalog = { file: 'catalog.json', id: value.id, bytes, encode_and_write_ms: performance.now() - at };
  });
  const counts = Object.fromEntries(countFields.map(key => [key, 0]));
  const qualifications = Object.fromEntries(runFields.map(key => [key, 0]));
  const stages = Object.fromEntries(Object.keys(stageReaders).map(key => [key, []]));
  const advanceStages = { round_trip: [], native_handler: [], native_other_decision_display: [], native_handler_remaining: [],
    native_observation: [], native_snapshot: [], consume_and_bind: [] };
  let loaded;
  let results = [];
  let startupFailure;

  async function collectLaneSeries(lane, maxBatch) {
    const episodes = [];
    let processOwner;
    for (const [index, runSeed] of seeds.entries()) {
      const episode = index + 1;
      if (assets.failure) {
        if (processOwner) await processOwner.close();
        break;
      }
      const file = 'lane-' + lane + (index ? '-run-' + episode : '') + '.jsonl';
      const entry = { lane, episode, seed: runSeed, file, reuse_planned: Boolean(processOwner) };
      try {
        const result = await collectOnlineLane({ forkPath, dotnetPath, output: join(output, file), seed: runSeed, budget,
          ...loaded, laneCount: lanes, maxBatch, sharedCatalog, recordAssets: assets.record,
          processOwner, keepAfterTerminal: episode < seeds.length });
        processOwner = result.processOwner;
        const { identity, summary, failed } = result;
        Object.assign(entry, { run_id: identity.run_id, start_id: identity.start_id, engine: identity.engine, game: identity.game,
          failed, stop: summary.stop, failure: summary.failure, counts: summary.counts, exit: summary.exit,
          cold_process_ready: !entry.reuse_planned && Boolean(summary.bootstrap.ready),
          reuse_started: entry.reuse_planned && summary.bootstrap.start?.response_type === 'decision',
          bootstrap_wall_ms: summary.bootstrap_wall_ms, known_progress_steps: summary.native_progress.known_steps,
          unknown_progress_steps: summary.native_progress.unknown_steps, training_qualification: summary.training_qualification });
        if (summary.terminal_qualification) entry.terminal_qualification = summary.terminal_qualification;
        for (const key of countFields) counts[key] += summary.counts[key];
        for (const key of runFields) qualifications[key] += summary[key];
        // Full steps are already persisted. Keep only latency samples for exact group percentiles.
        for (const [key, read] of Object.entries(stageReaders)) {
          for (const step of summary.steps) {
            const sample = read(step);
            if (Number.isFinite(sample)) stages[key].push(sample);
          }
        }
        for (const batch of summary.automatic_advance_batches ?? []) {
          for (const [key, sample] of [['round_trip', batch.wire?.round_trip_ms],
            ['native_handler', batch.wire?.native?.handler_including_display_ms],
            ['native_other_decision_display', batch.wire?.native?.handler_other_decision_display_ms],
            ['native_handler_remaining', batch.wire?.native?.handler_remaining_ms],
            ['native_observation', batch.wire?.native?.handler_advance_observation_ms],
            ['native_snapshot', batch.wire?.native?.handler_advance_snapshot_ms], ['consume_and_bind', batch.consumption_ms]]) {
            if (Number.isFinite(sample)) advanceStages[key].push(sample);
          }
        }
      } catch (error) {
        // The failed episode stays in the manifest. A later seed always starts fresh.
        Object.assign(entry, { failed: true, summary_missing: true, failure: String(error) });
        if (processOwner) {
          try { await processOwner.close(); }
          catch (closeError) { entry.close_failure = String(closeError); }
          processOwner = null;
        }
      }
      episodes.push(entry);
    }
    return episodes;
  }
  try {
    loaded = await loadOnlinePolicy(policyPath, { maxBatchSize, maxWaitMs });
    const maxBatch = loaded.policy.batchStats().mode === 'batch' ? maxBatchSize : 1;
    results = await Promise.all(Array.from({ length: lanes }, (_, index) => collectLaneSeries(index + 1, maxBatch)));
  } catch (error) {
    startupFailure = error instanceof Error ? error.message : String(error);
  } finally { assets.close(); }
  const wall_ms = performance.now() - start;
  const episodes = results.flat();
  const reported = episodes.filter(row => !row.summary_missing);
  const failed = startupFailure !== undefined || Boolean(assets.failure) || episodes.some(row => row.failed);
  const summary = { type: 'online_group_summary', failed, startup_failure: startupFailure ?? null,
    requested_lanes: lanes, lane_tasks_started: results.length,
    native_ready_lanes: results.filter(rows => rows.some(row => row.cold_process_ready)).length,
    reported_lanes: results.filter(rows => rows.some(row => !row.summary_missing)).length,
    failed_lanes: results.filter(rows => rows.some(row => row.failed)).length, seed, per_lane_submission_cap: budget,
    ...(seeds.length > 1 ? { seeds } : {}),
    planned_episodes: seeds.length * lanes, started_episodes: episodes.length, reported_episodes: reported.length,
    episodes_without_summary: episodes.length - reported.length,
    failed_episodes: episodes.filter(row => row.failed).length,
    cold_processes_ready: reported.filter(row => row.cold_process_ready).length,
    planned_reuses: episodes.filter(row => row.reuse_planned).length,
    reused_starts: reported.filter(row => row.reuse_started).length,
    model: loaded?.policy?.identity ?? null, policy_load_ms: loaded?.policyLoadMs ?? null,
    configured_batch_cap: maxBatchSize, batch_wait_ms: maxWaitMs, batching: loaded?.policy?.batchStats() ?? null,
    counts, wall_ms, trusted_substantive_decisions_per_second: counts.substantive * 1000 / wall_ms,
    verified_training_target: 'victory-binary-v1', ...qualifications, catalog, assets: { file: 'assets.jsonl', ...assets.stats,
      ...(assets.failure ? { write_failure: String(assets.failure) } : {}) },
    per_step: Object.fromEntries(Object.entries(stages).map(([key, samples]) => [key, duration(samples)])),
    per_automatic_advance: Object.fromEntries(Object.entries(advanceStages).map(([key, samples]) => [key, duration(samples)])),
    timing_scope: 'One coordinator wall interval from before policy import and engine launch through all lane exits and archive close. Excludes manifest serialization. Counts include only persisted lane summaries. Per-step durations may overlap across lanes. Round trips include coordinator scheduling and synchronous writes for other lanes.',
    lanes: results.map((rows, i) => seeds.length === 1 ? rows[0] : { lane: i + 1, episodes: rows }) };
  saveJson(output, 'summary.json', summary);
  return summary;
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  const [forkPath, dotnetPath, output, laneText, seed = 'ADVANCE-GROUP', maxText = '64', ...additionalSeeds] = process.argv.slice(2);
  const lanes = Number(laneText);
  const summary = await collectOnlineGroup({ forkPath, dotnetPath, output, lanes, seed, additionalSeeds, budget: Number(maxText),
    maxBatchSize: Number(process.env.AUTOSPIRE_MAX_BATCH ?? laneText),
    maxWaitMs: Number(process.env.AUTOSPIRE_BATCH_WAIT_MS ?? 0), policyPath: process.env.AUTOSPIRE_POLICY_MODULE });
  console.log(JSON.stringify(summary, null, 2));
  if (summary.failed) process.exitCode = 1;
}
