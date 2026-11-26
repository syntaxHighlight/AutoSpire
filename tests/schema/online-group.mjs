import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { rm } from 'node:fs/promises';
import { compileActionCodec } from '../../src/schema/action-codec.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { collectOnlineGroup, createGroupCatalog } from './tools/measure-online-group.mjs';

const engine = 'a'.repeat(64), game = 'b'.repeat(64);
const runtime = { headless: { sha256: engine }, game: { sha256: game }, progress_profile: { source: 'isolated_default' } };
const bound = Object.freeze({ catalog: Object.freeze({ id: 'one' }) });
const publisher = () => ({ bound, runtimeIdentity: runtime });

test('share the catalogue only with independently attested engines from the same cohort', async () => {
  let writes = 0, lookups = 0;
  const shared = createGroupCatalog(value => { assert.equal(value, bound.catalog); writes++; });
  const first = shared.acquire({ loadCatalog: publisher });
  const own = structuredClone(runtime);
  const second = shared.acquire({ loadIdentity: () => { lookups++; return own; } });
  assert.equal((await first).isPublisher, true);
  const result = await second;
  assert.equal(result.bound, bound);
  assert.equal(result.runtimeIdentity, own);
  assert.equal(result.isPublisher, false);
  for (const identity of [{ ...own, game: { sha256: engine } }, { ...own, headless: { sha256: game } },
    { ...own, progress_profile: { source: 'native_progress_copy', sha256: engine } }, {}]) {
    await assert.rejects(shared.acquire({ loadIdentity: () => identity }));
  }
  assert.equal(writes, 1);
  assert.equal(lookups, 1);
});

test('a failed publisher can be replaced by a waiting lane without rerunning either action', async () => {
  const writes = [];
  const shared = createGroupCatalog(value => writes.push(value.id));
  const first = shared.acquire({ loadCatalog: () => { throw new Error('native process closed'); } });
  let followerReads = 0;
  const second = shared.acquire({ loadIdentity: () => runtime, loadCatalog: () => { followerReads++; return publisher(); } });
  await assert.rejects(first, /native process closed/);
  assert.equal((await second).isPublisher, true);
  assert.equal(followerReads, 1);
  assert.deepEqual(writes, ['one']);
});

test('a policy load failure records zero submissions and preserves the output directory', async t => {
  const tmp = mkdtempSync(join(tmpdir(), 'autospire-group-no-model-'));
  t.after(() => rm(tmp, { recursive: true, force: true }));
  const options = { forkPath: tmp, dotnetPath: tmp, output: join(tmp, 'group'), lanes: 2, seed: 'A', budget: 1,
    policyPath: join(tmp, 'absent.mjs') };
  const summary = await collectOnlineGroup(options);
  assert.equal(summary.failed, true);
  assert.match(summary.startup_failure, /ENOENT/);
  assert.equal(summary.lane_tasks_started, 0);
  assert.equal(summary.native_ready_lanes, 0);
  assert.equal(summary.counts.substantive, 0);
  assert.ok(summary.wall_ms > 0);
  await assert.rejects(collectOnlineGroup(options), /EEXIST/);
  assert.deepEqual(JSON.parse(readFileSync(join(options.output, 'summary.json'))), summary);
});

const archive = process.env.AUTOSPIRE_ONLINE_GROUP_FIXTURE;
const readRows = path => readFileSync(path, 'utf8').trimEnd().split('\n').map(JSON.parse);

test('cold read both native trajectories and reproduce every batched uniform diagnostic action probability', {
  skip: !archive || !existsSync(join(archive, 'summary.json')),
}, () => {
  const summary = JSON.parse(readFileSync(join(archive, 'summary.json')));
  assert.equal(summary.failed, false);
  assert.equal(summary.batching.max_width, 2);
  assert.equal(summary.counts.trusted_successors, 4);
  assert.equal(summary.counts.native_action_writes, 4);
  assert.equal(summary.counts.missing_native_timing, 0);
  const catalog = JSON.parse(readFileSync(join(archive, summary.catalog.file)));
  assert.equal(summary.catalog.id, catalog.id);
  const assets = readRows(join(archive, summary.assets.file));
  const shared = new Map(assets.map(asset => [asset.id, asset]));
  assert.equal(shared.size, assets.length);
  assert.equal(summary.assets.unique_blocks, shared.size);
  assert.ok(summary.assets.repeated_blocks > 0);
  assert.equal(summary.assets.written_bytes, statSync(join(archive, summary.assets.file)).size);
  const runIds = new Set();
  let catalogReads = 0, identityReads = 0, decisions = 0;
  for (const lane of summary.lanes) {
    const [identity, reference, initial, ...rest] = readRows(join(archive, lane.file));
    assert.equal(identity.run_id, lane.run_id);
    runIds.add(identity.run_id);
    assert.equal(reference.file, summary.catalog.file);
    assert.equal(reference.catalog_id, catalog.id);
    assert.equal(initial.shared_assets, undefined);
    // Each reader has its own run-specific card reference context.
    const store = createSharedAssetStore({ readAsset: id => shared.get(id) });
    const history = createCliHistory(store.readSnapshot(initial.snapshot));
    const finish = rest.pop();
    if (finish.bootstrap.catalog) catalogReads++;
    if (finish.bootstrap.runtime_identity) identityReads++;
    for (const step of rest) {
      const current = history.current;
      assert.equal(current.decision.run_id, identity.run_id);
      assert.equal(current.catalog_id, catalog.id);
      assert.equal(step.shared_assets, undefined);
      const codec = compileActionCodec(current);
      const { tokens } = codec.encode(step.action);
      const logp = tokens.reduce((total, _, index) => total - Math.log(codec.inspect_prefix(tokens.slice(0, index)).legal_next.length), 0);
      assert.ok(Math.abs(logp - step.behavior.log_probability) < 1e-12);
      assert.equal(step.behavior.policy_id, summary.model.policy_id);
      const receipt = { ...step.receipt, next: store.readSnapshot(step.receipt.next) };
      assert.equal(history.apply({ submission: { before: current.decision, action: step.action, request_id: receipt.request_id },
        receipt, substantive: codec.hasChoice(), automatic: step.automatic_index !== undefined }), 'committed');
      decisions++;
    }
  }
  assert.deepEqual([runIds.size, catalogReads, identityReads, decisions], [2, 1, 1, 4]);
});

const warmArchive = process.env.AUTOSPIRE_WARM_GROUP_FIXTURE;

test('read two native defeats from one process as independent trajectories in the shared archive', {
  skip: !warmArchive || !existsSync(join(warmArchive, 'summary.json')),
}, () => {
  const summary = JSON.parse(readFileSync(join(warmArchive, 'summary.json')));
  assert.equal(summary.failed, false);
  assert.deepEqual([summary.cold_processes_ready, summary.planned_reuses, summary.reused_starts], [1, 1, 1]);
  assert.equal(summary.continuous_terminal_runs, 2);
  assert.equal(summary.verified_training_eligible_runs, 2);
  const episodes = summary.lanes[0].episodes;
  assert.equal(episodes.length, 2);
  assert.notEqual(episodes[0].run_id, episodes[1].run_id);
  assert.notEqual(episodes[0].start_id, episodes[1].start_id);
  const catalog = JSON.parse(readFileSync(join(warmArchive, summary.catalog.file)));
  const assets = new Map(readRows(join(warmArchive, summary.assets.file)).map(asset => [asset.id, asset]));
  let lastNativeSequence = 0, decisions = 0;
  for (const [index, episode] of episodes.entries()) {
    const [identity, reference, initial, ...steps] = readRows(join(warmArchive, episode.file));
    const finish = steps.pop();
    assert.equal(identity.run_id, episode.run_id);
    assert.equal(identity.seed, episode.seed);
    assert.equal(reference.catalog_id, catalog.id);
    assert.equal(episode.engine, episodes[0].engine);
    assert.equal(episode.game, episodes[0].game);
    const { bootstrap } = finish;
    assert.equal(bootstrap.start.sequence, lastNativeSequence + 1);
    if (index === 0) {
      assert.equal(bootstrap.ready.run_reuse_version, 2);
      assert.ok(bootstrap.catalog.response_bytes > 0);
      assert.equal(finish.process_retained, true);
      assert.equal(finish.exit, null);
    } else {
      assert.equal(identity.startup, 'reused_completed_process');
      assert.equal(bootstrap.catalog_source, 'borrowed_from_same_process');
      assert.equal(bootstrap.catalog, undefined);
      assert.equal(bootstrap.runtime_identity, undefined);
      assert.equal(finish.exit.code, 0);
    }
    const store = createSharedAssetStore({ readAsset: id => assets.get(id) });
    const history = createCliHistory(store.readSnapshot(initial.snapshot));
    let policyChoices = 0;
    for (const [revision, step] of steps.entries()) {
      const current = history.current;
      assert.deepEqual(current.decision, { run_id: episode.run_id, revision });
      assert.equal(history.policyInputSource().history.length, policyChoices);
      const codec = compileActionCodec(current);
      assert.ok(codec.encode(step.action).tokens.length);
      if (step.behavior) assert.deepEqual(step.behavior, { policy_id: summary.model.policy_id, log_probability: 0 });
      const receipt = { ...step.receipt, next: store.readSnapshot(step.receipt.next) };
      const automatic = step.automatic_index !== undefined;
      const substantive = !automatic && codec.hasChoice();
      assert.equal(history.apply({ submission: { before: current.decision, action: step.action, request_id: receipt.request_id },
        receipt, automatic, substantive }), 'committed');
      policyChoices += Number(substantive);
    }
    assert.deepEqual(history.end, { kind: 'terminal', result: 'defeat', outcome_source: 'player_death_completed' });
    assert.equal(steps.length, episode.counts.trusted_successors);
    assert.equal(episode.counts.missing_native_timing, 0);
    lastNativeSequence = finish.steps.at(-1).sequence ?? finish.steps.at(-1).wire.native.sequence;
    decisions += steps.length;
  }
  assert.equal(decisions, summary.counts.trusted_successors);
});
