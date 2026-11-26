import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createReadStream, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import {
  cliLiveArchiveSource, cliLivePublicationId, cliLiveStartId, createCliLiveArchiveReader, readCliLiveRun,
  replayCliPolicyDecisions, scoreCliLiveRun,
} from '../../src/schema/cli-live-run.mjs';
import { cliPolicyHistorySchema, createCliHistory } from '../../src/schema/cli-history.mjs';
import { cliObservationSchema } from '../../src/schema/cli-publication.mjs';
import { canonicalJson, createSharedAssetStore } from '../../src/schema/shared-assets.mjs';

const game = '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4';
const groupFixture = process.env.AUTOSPIRE_V5_GROUP_FIXTURE;
const manifestSha256 = process.env.AUTOSPIRE_V5_GROUP_MANIFEST_SHA256;
const target = 'victory-binary-v1';
const known = value => ({ state: 'known', value });
const unknown = { state: 'unknown' };
const hash = value => createHash('sha256').update(canonicalJson(value)).digest('hex');
const prefixHash = rows => {
  const digest = createHash('sha256');
  for (const row of rows) digest.update(JSON.stringify(row) + '\n');
  return digest.digest('hex');
};

// Synthetic archive for validating the reader's contract. The test stands in
// for the external attestation check. No outcome here is native run evidence.
function fixture({ reused = false, result = 'victory', extraLegal = false,
  ascension = 0, acts = [1, 1, 1], rooms = ['Monster', 'Monster'], progress = [unknown, unknown],
  automatic = false } = {}) {
  const catalogValue = { game_build: '24724944', definitions: [], categories: [],
    parameter_sources_id: 'a'.repeat(64), accepted_tag_vocabulary: [] };
  const catalog = { id: hash({ kind: 'definition_catalog', value: catalogValue }), ...catalogValue };
  const identity = {
    type: 'identity', run_id: 'synthetic-archive-run', engine: 'e'.repeat(64), game,
    seed: 'TEST', character: 'Ironclad', ascension, act_pool: 'legacy_default', locale: 'en',
    observation_wire: cliObservationSchema,
    crystal_cache_sha256: null, progress_profile: { source: 'isolated_default' },
    model: null,
    startup: reused ? 'reused_completed_process' : 'new_process_os_cache_uncontrolled',
    catalog_file: 'catalog.json', assets_file: 'assets.jsonl',
  };
  identity.start_id = cliLiveStartId(identity);
  const source = {
    kind: 'attested_native_cli', game_build: '24724944', run_id: identity.run_id, engine: identity.engine, game,
    start_id: identity.start_id, catalog_id: catalog.id, publication_id: cliLivePublicationId(identity, catalog.id),
    initial_process_profile: reused ? 'verified_profile_reset' : 'fresh_process',
  };
  const actions = automatic ? [{ operation: 'leave', scope: 'rewards' }, { operation: 'travel', destination: { row: 1, col: 2 } }]
    : [{ operation: 'end_turn' }, { operation: 'end_turn' }];
  const deck = known({ kind: 'inline', value: { groups: [], display_order: unknown, sequence: unknown } });
  const startSequence = reused ? 21 : 1;
  const writer = createSharedAssetStore();
  const assets = new Map();
  const pack = snapshot => {
    const written = writer.writeSnapshot(snapshot);
    for (const asset of written.assets) assets.set(asset.id, asset);
    return written.snapshot;
  };
  const snapshot = (revision, terminal) => ({
    schema: 'scene-action-v2', decision: { run_id: identity.run_id, revision }, catalog_id: catalog.id,
    publication_id: source.publication_id,
    observation: {
      scene: terminal ? { type: 'terminal', result } : {
        type: automatic ? ['rewards', 'map'][revision] : 'combat', room_type: known(rooms[revision]),
        ...(automatic && revision === 0 ? { entries: known([]) } : {}),
      },
      player: { character: known('CHARACTER.IRONCLAD'), ascension: known(ascension), act: known(acts[revision]), deck },
    },
    actions: terminal ? { kind: 'terminal' } : { kind: 'active',
      rules: [{ kind: 'finite', legal: extraLegal || !automatic && revision === 0
        ? [actions[revision], { operation: 'open_chest' }] : [actions[revision]] }],
    },
  });
  const outcome_source = result === 'victory' ? 'run_ended_victory' : 'player_death_completed';
  const substantive = automatic ? 0 : extraLegal ? 2 : 1;
  const rows = [
    identity,
    { type: 'definition_catalog_ref', file: identity.catalog_file, catalog_id: catalog.id },
    { type: 'initial', snapshot: pack(snapshot(0, false)) },
  ];
  for (const revision of [1, 2]) {
    const terminal = revision === 2;
    const next = pack(snapshot(revision, terminal));
    rows.push({
      type: 'step', sequence: startSequence + (automatic ? 1 : revision), action: actions[revision - 1], behavior: null,
      ...(automatic ? { automatic_index: revision - 1 } : {}),
      receipt: {
        before: { run_id: identity.run_id, revision: revision - 1 }, request_id: 'a' + revision,
        status: terminal ? 'terminal' : 'advanced', next,
        ...(terminal ? { outcome_source } : {}),
        disclosures: [], continuity: { hand: false, play: false, enemies: false }, progress: progress[revision - 1],
      },
      evidence: { producer_id: identity.engine, before_cli_revision: 'native-' + (revision - 1),
        after_cli_revision: 'native-' + revision, disclosures: 'not_provided', ordered_continuity: 'not_provided' },
    });
  }
  const summary = {
    type: 'summary', stop: 'terminal', failure: null, continuous_terminal_runs: 1, terminal: { result, outcome_source },
    exit: { code: 0, signal: null },
    bootstrap: { ...(!reused ? { ready: { type: 'ready' } } : {}),
      start: { sequence: startSequence, command: 'start_run', response_type: 'decision' },
    },
    counts: { attempts: 2, native_action_writes: 2, automatic_advance_writes: 0, automatic_steps: 0,
      trusted_successors: 2, substantive, forced: 2 - substantive,
      rejected: 0, interrupted: 0, abandoned: 0, policy_failures: 0, duplicated_requests: 0, missing_native_timing: 3 },
    steps: rows.slice(3).map((step, index) => ({ status: step.receipt.status, history_result: 'committed',
      substantive: index < substantive, wire: { command: 'action', sequence: step.sequence } })),
    verified_training_eligible_runs: 0,
    training_qualification: 'unassessed: synthetic collector',
  };
  if (automatic) {
    Object.assign(summary.counts, { attempts: 0, native_action_writes: 0, automatic_advance_writes: 1,
      automatic_steps: 2, forced: 2, substantive: 0 });
    const wire = { command: 'advance', response_type: 'advance_result', sequence: startSequence + 1 };
    summary.automatic_advance_batches = [{ revision: 0, stop: 'terminal', steps: 2, wire }];
    summary.steps = rows.slice(3).map(({ sequence, receipt, automatic_index }) => ({
      sequence, automatic_index, history_result: 'committed', status: receipt.status, substantive: false,
    }));
  }
  source.archive_prefix_sha256 = prefixHash(rows);
  summary.archive_prefix_sha256 = source.archive_prefix_sha256;
  const qualification = {
    version: 1, target, producer: 'local_fork_release_v1', game_build: source.game_build,
    engine_sha256: source.engine, game_sha256: game, run_id: source.run_id, start_id: source.start_id,
    catalog_id: source.catalog_id, publication_id: source.publication_id, steps: 2, substantive_decisions: substantive,
    archive_prefix_sha256: source.archive_prefix_sha256,
    end: { kind: 'terminal', revision: 2, result, outcome_source },
  };
  if (reused) summary.terminal_qualification = { ...qualification, run_progress_scope: 'per_run_v1' };
  rows.push(summary);
  return { rows, source, catalog, assets, qualification };
}

function readFixture({ assets, ...options }) {
  return readCliLiveRun({ ...options, readAsset: id => assets.get(id) });
}

test('cold reader restores consecutive automatic successors from one wire command without policy probabilities', async () => {
  const input = fixture({ automatic: true });
  const { rows, source } = input;
  const run = await readFixture(input);
  assert.deepEqual(run.transitions.map(step => [step.automatic, step.substantive, step.behavior, step.receipt.next.decision.revision]),
    [[true, false, null, 1], [true, false, null, 2]]);
  assert.deepEqual([...replayCliPolicyDecisions(run)], []);
  assert.equal(scoreCliLiveRun(run, 'victory-binary-v1'), 1);
  const branched = fixture({ automatic: true, extraLegal: true });
  await assert.rejects(readFixture(branched), /automatic step crosses a policy decision/);

  const variant = (change, pattern) => {
    const changed = structuredClone(rows);
    change(changed);
    const digest = prefixHash(changed.slice(0, -1));
    changed.at(-1).archive_prefix_sha256 = digest;
    return assert.rejects(readFixture({ ...input, rows: changed, source: { ...source, archive_prefix_sha256: digest } }), pattern);
  };
  await variant(changed => { changed[4].automatic_index = 2; }, /native command or revision attribution/);
  await variant(changed => { changed[3].behavior = { policy_id: 'fixed-end-turn-first-v1', log_probability: 0 }; },
    /forced action cannot carry a behavior probability/);
  await variant(changed => { changed.at(-1).automatic_advance_batches[0].steps = 1; }, /completed action stream/);
});

test('an attested group lane expands once and supports outcome scoring without behavior or progress labels', async () => {
  const input = fixture();
  const { rows, source } = input;
  async function* lines() {
    for (const row of rows) yield Buffer.from(JSON.stringify(row) + '\n');
  }
  const run = await readFixture({ ...input, rows: lines() });
  assert.equal(run.schema, 'scene-action-live-run-v1');
  assert.equal(run.id, source.run_id);
  assert.equal(run.catalog_id, source.catalog_id);
  assert.equal(run.start_id, source.start_id);
  assert.equal(run.initial.observation.player.deck.value.kind, 'inline');
  assert.deepEqual(run.assets, []);
  assert.deepEqual(run.end, { kind: 'terminal' });
  assert.equal(run.group_slot, null);
  assert.deepEqual(run.transitions.map(step => step.behavior), [null, null]);
  assert.deepEqual(run.transitions.map(step => step.substantive), [true, false]);
  const [decision, extra] = replayCliPolicyDecisions(run);
  assert.equal(extra, undefined);
  assert.equal(decision.input.observation, run.initial.observation);
  assert.equal(decision.input.history.length, 0);
  assert.deepEqual(decision.action, run.transitions[0].action);
  assert.equal(decision.behavior, null);
  assert.deepEqual(run.transitions.map(step => step.receipt.progress.state), ['unknown', 'unknown']);
  const store = createSharedAssetStore({ readAsset: id => input.assets.get(id) });
  const initial = store.readSnapshot(rows[2].snapshot);
  assert.deepEqual(run.initial.observation, createCliHistory(initial).policyInputSource().observation);
  assert.deepEqual(run.transitions.map(step => step.receipt.next.observation),
    rows.slice(3, -1).map(row => store.readSnapshot(row.receipt.next).observation));
  assert.equal(scoreCliLiveRun(run, target), 1);
  assert.throws(() => scoreCliLiveRun(structuredClone(run), target), /verified archive/);
  assert.equal(scoreCliLiveRun(run, 'remaining-progress-v1'), null);
  assert.throws(() => scoreCliLiveRun(run, 'unrecognized'), /unsupported score target/);
});

test('policy replay starts after forced submissions and returns recorded behavior', async () => {
  const { source, rows, ...archive } = structuredClone(fixture());
  const [identity, , initial, forced, choice, summary] = rows;
  const alternative = initial.snapshot.actions.rules[0].legal.pop();
  forced.receipt.next.actions.rules[0].legal.push(alternative);
  summary.steps[0].substantive = false;
  summary.steps[1].substantive = true;
  const behavior = { policy_id: 'test-policy', log_probability: -1 };
  identity.model = { policy_id: behavior.policy_id, history_schema: cliPolicyHistorySchema };
  choice.behavior = behavior;
  function read() {
    summary.archive_prefix_sha256 = prefixHash(rows.slice(0, -1));
    return readFixture({ ...archive, rows, source: { ...source, archive_prefix_sha256: summary.archive_prefix_sha256 } });
  }

  const current = await read();
  const [decision, extra] = replayCliPolicyDecisions(current);
  assert.equal(extra, undefined);
  assert.equal(decision.input.observation, current.transitions[0].receipt.next.observation);
  assert.equal(decision.input.history.length, 0);
  assert.deepEqual(decision.behavior, behavior);

  summary.steps[0].substantive = true;
  summary.steps[1].substantive = false;
  await assert.rejects(read(), /summary disagrees with the completed action stream/);
});

test('progress scores use the before act for each boss, including a second final boss at A10', async () => {
  const zero = [0, 0, 0];
  const boss = (a, b, c) => known({ floors_by_act: zero, bosses_by_act: [a, b, c] });
  const empty = boss(0, 0, 0);
  const run = options => readFixture(fixture({ rooms: ['Boss', 'Boss'], ...options }));
  assert.equal(scoreCliLiveRun(await run({ progress: [empty, empty] })), 0);
  assert.equal(scoreCliLiveRun(await run({ progress: [empty, unknown] })), null);
  assert.equal(scoreCliLiveRun(await run({ acts: [1, 2, 3], progress: [boss(1, 0, 0), boss(0, 1, 0)] })), 30 / 191);
  const twice = { acts: [3, 3, 3], progress: [boss(0, 0, 1), boss(0, 0, 1)] };
  assert.equal(scoreCliLiveRun(await run({ ...twice, ascension: 10 })), 60 / 191);
  const invalid = await run({ ...twice, ascension: 9 });
  assert.throws(() => scoreCliLiveRun(invalid), /available native boss victories/);
  assert.equal(scoreCliLiveRun(invalid, target), 1);

  for (const step of [boss(2, 0, 0), boss(0, 1, 0), known({ floors_by_act: [1, 0, 0], bosses_by_act: zero })]) {
    await assert.rejects(run({ progress: [step, empty] }), /[Nn]ative (execution progress|milestone)/);
  }
});

test('group reading checks the catalog once and only requests assets referenced by the run', async () => {
  const { rows, source, catalog, assets } = fixture({ result: 'defeat', reused: true });
  const expectedIds = [...assets.keys()];
  assets.set('0'.repeat(64), { unused: true });
  const lookedUp = new Set();
  let catalogReads = 0;
  const trackedCatalog = { ...catalog, get definitions() { catalogReads++; return catalog.definitions; } };
  const reader = createCliLiveArchiveReader({
    catalog: trackedCatalog, readAsset(id) { lookedUp.add(id); return assets.get(id); },
  });
  const verifiedReads = catalogReads;
  const run = await reader.readRun({ rows, source });
  assert.equal(scoreCliLiveRun(run, target), 0);
  await reader.readRun({ rows, source });
  assert.ok(verifiedReads > 0);
  assert.equal(catalogReads, verifiedReads);
  assert.deepEqual([...lookedUp], expectedIds);
  await assert.rejects(readCliLiveRun({ rows, source, catalog }), /group shared asset reader/);
  await assert.rejects(readCliLiveRun({ rows, source, readAsset: id => assets.get(id) }), /catalog binding/);
  await assert.rejects(readCliLiveRun({ rows, source, catalog, readAsset: () => undefined }), /missing|unresolved shared/);
  const damaged = { ...catalog, categories: [{ field: 'incorrect', values: [] }] };
  await assert.rejects(readCliLiveRun({ rows, source, catalog: damaged, readAsset: id => assets.get(id) }),
    /catalog content/);
  const getWrongKind = id => ({ ...assets.get(id), kind: 'public_face' });
  await assert.rejects(readCliLiveRun({ rows, source, catalog, readAsset: getWrongKind }), /shared asset/);
});

test('a structurally complete archive needs an independent and matching attestation', async () => {
  const input = fixture();
  const { rows, source } = input;
  await assert.rejects(readFixture({ ...input, source: undefined }), /independently attested/);
  for (const key of ['game', 'engine', 'start_id', 'catalog_id', 'publication_id', 'run_id', 'archive_prefix_sha256']) {
    await assert.rejects(readFixture({ ...input, source: { ...source, [key]: 'f'.repeat(64) } }),
      /provenance|identity|binding|digest/);
  }
  await assert.rejects(readFixture({ ...input, source: { ...source, kind: 'simulated_fixture' } }), /independently attested/);
  rows[0].seed = 'SWAPPED-SEED';
  await assert.rejects(readFixture(input), /effective start identity/);
});

test('a damaged action, mixed run, failed collection or incorrect terminal is never promoted', async () => {
  const cases = [
    [rows => { rows[0].assets_file = 'other-assets.jsonl'; }, /group catalog and shared asset files/],
    [rows => { rows[1].type = 'definition_catalog'; }, /group catalog reference/],
    [rows => { rows[1].file = 'other-catalog.json'; }, /group catalog reference/],
    [rows => { rows[1].catalog = {}; }, /group catalog reference/],
    [rows => { rows[3].action = { operation: 'discard', source: 'not-in-domain' }; }, /published legal domain/],
    [rows => { rows[3].receipt.next.decision.revision = 2; }, /successor identity/],
    [rows => { rows[4].receipt.before.run_id = 'different'; }, /another run/],
    [rows => { rows[4].receipt.request_id = rows[3].receipt.request_id; }, /request ID repeats/],
    [rows => { rows[4].evidence.before_cli_revision = 'unrelated'; }, /native command or revision/],
    [rows => { rows[4].receipt.outcome_source = 'player_death_completed'; }, /native source/],
    [rows => { rows[4].receipt.status = 'abandoned'; }, /committed action/],
    [rows => { rows[3].receipt.next.observation.player.ascension.value = 1; }, /effective start/],
    [rows => { rows[3].receipt.disclosures = [{ kind: 'notice', content: { kind: 'inline', value: {} } }]; },
      /without native disclosure evidence/],
    [rows => { rows[3].behavior = { policy_id: 'fabricated-policy', log_probability: -5 }; }, /collection policy/],
    [rows => { rows.at(-1).counts.substantive = 2; }, /substantive action counts/],
    [rows => { rows.at(-1).counts.native_action_writes = 3; }, /completed action stream/],
    [rows => { delete rows.at(-1).archive_prefix_sha256; }, /summary archive prefix digest/],
    [rows => { rows.at(-1).stop = 'submission_cap'; }, /confirmed terminal/],
    [rows => { rows.at(-1).terminal.result = 'defeat'; }, /confirmed terminal/],
    [rows => { rows.at(-1).first_unverified_shop_removal_revision = 0; }, /collection exclusion/],
    [rows => { rows[3].evidence.collection_issues = ['rolling_boulder_multi_target_batch_v1']; }, /collection exclusion/],
    [rows => { rows[2].snapshot.observation.card_refs = [{ zone: 'draw' }]; }, /scoped combat references/],
    [rows => { rows.pop(); }, /lacks a committed terminal summary/],
    [rows => { rows.push(rows[4]); }, /extra data after summary/],
  ];
  for (const [edit, error] of cases) {
    const input = structuredClone(fixture());
    edit(input.rows);
    await assert.rejects(readFixture(input), error);
  }
});

test('a different legal action and a rewritten summary hash cannot replace the independently pinned bytes', async () => {
  const input = fixture({ extraLegal: true });
  const { rows } = input;
  rows[3].action = { operation: 'open_chest' };
  rows.at(-1).archive_prefix_sha256 = prefixHash(rows.slice(0, -1));
  await assert.rejects(readFixture(input), /archive prefix digest disagrees with independent source/);
});

test('insignificant JSON spacing cannot replace the independently pinned bytes', async () => {
  const input = fixture();
  const lines = input.rows.map(row => Buffer.from(JSON.stringify(row) + '\n'));
  lines[2] = Buffer.concat([Buffer.from(' '), lines[2]]);
  await assert.rejects(readFixture({ ...input, rows: lines }), /archive prefix digest disagrees with independent source/);
});

function archiveShop({ successor = false, enabled, used, relic = 'RELIC.LORDS_PARASOL' }) {
  const input = structuredClone(fixture());
  const { rows, source } = input;
  const snapshot = successor ? rows[3].receipt.next : rows[2].snapshot;
  const nextStep = successor ? rows[4] : rows[3];
  const summary = rows.at(-1);
  const leave = { operation: 'leave', scope: 'room' };
  snapshot.actions.rules[0].legal = enabled ? [leave, { operation: 'buy', shop_entry: 'removal' }] : [leave];
  nextStep.action = leave;
  snapshot.observation.player.relics = known([{ definition: known(relic) }]);
  snapshot.observation.scene = { type: 'shop', room_type: known('Shop'), entries: known([{
    kind: 'removal_service', key: 'removal', enabled: known(enabled),
    price: used === false ? known(60) : { state: 'not_provided' },
    ...(used !== undefined && { used: known(used) }),
  }]) };
  summary.steps[successor ? 1 : 0].substantive = enabled;
  summary.counts.substantive = summary.steps.filter(step => step.substantive).length;
  summary.counts.forced = summary.steps.length - summary.counts.substantive;
  source.archive_prefix_sha256 = summary.archive_prefix_sha256 = prefixHash(rows.slice(0, -1));
  return input;
}

test('an unverified Parasol removal action cannot certify a terminal archive', async () => {
  for (const successor of [false, true]) {
    const ambiguous = archiveShop({ successor, enabled: true });
    await assert.rejects(readFixture(ambiguous), /shop removal action domain is unverified/);
  }
  for (const input of [archiveShop({ enabled: true, used: false }),
    archiveShop({ enabled: true, relic: 'RELIC.VAJRA' }), archiveShop({ enabled: false }),
    archiveShop({ enabled: false, used: false })]) {
    assert.equal(scoreCliLiveRun(await readFixture(input), target), 1);
  }
});

test('the trusted group qualification must pin the archive digest', async () => {
  const { rows, catalog, assets } = fixture({ reused: true });
  const index = rows.at(-1).terminal_qualification;
  const entry = {
    run_id: index.run_id, start_id: index.start_id, engine: index.engine_sha256, game: index.game_sha256,
    reuse_started: true, terminal_qualification: index,
  };
  const reader = createCliLiveArchiveReader({ catalog, readAsset: id => assets.get(id) });
  const source = cliLiveArchiveSource(entry);
  assert.equal(source.archive_prefix_sha256, index.archive_prefix_sha256);
  assert.equal(scoreCliLiveRun(await reader.readRun({ rows, source }), target), 1);
  delete index.archive_prefix_sha256;
  assert.throws(() => cliLiveArchiveSource(entry), /independently attested/);
});

test('a reused run needs both external reset proof and a matching per-run qualification', async () => {
  const input = fixture({ reused: true });
  const { rows, source } = input;
  await assert.rejects(readFixture({ ...input, source: { ...source, initial_process_profile: 'fresh_process' } }),
    /process profile isolation proof/);
  rows.at(-1).terminal_qualification.end.outcome_source = 'run_ended_defeat';
  await assert.rejects(readFixture(input), /terminal qualification disagrees/);
  rows.at(-1).terminal_qualification.end.outcome_source = 'run_ended_victory';
  delete rows.at(-1).terminal_qualification.run_progress_scope;
  await assert.rejects(readFixture(input), /per-run progress isolation/);
});

async function* rawLines(file) {
  let pending = Buffer.alloc(0);
  for await (const chunk of createReadStream(file)) {
    const bytes = pending.length ? Buffer.concat([pending, chunk]) : chunk;
    let offset = 0;
    for (let newline = bytes.indexOf(0x0a); newline !== -1; newline = bytes.indexOf(0x0a, offset)) {
      yield bytes.subarray(offset, newline + 1);
      offset = newline + 1;
    }
    pending = bytes.subarray(offset);
  }
  if (pending.length) yield pending;
}

function readArchiveStore(directory, { catalog: catalogFile, assets: assetsFile }) {
  assert.equal(catalogFile.file, 'catalog.json');
  assert.equal(assetsFile.file, 'assets.jsonl');
  const catalog = JSON.parse(readFileSync(join(directory, catalogFile.file), 'utf8'));
  assert.equal(catalog.id, catalogFile.id);
  const assets = new Map(readFileSync(join(directory, assetsFile.file), 'utf8').split('\n').filter(Boolean).map(line => {
    const asset = JSON.parse(line);
    return [asset.id, asset];
  }));
  return createCliLiveArchiveReader({ catalog, readAsset: id => assets.get(id) });
}

test('native v5 trajectories agree with their independently attested group manifest', {
  skip: !groupFixture && !manifestSha256,
}, async () => {
  assert.ok(groupFixture && /^[a-f0-9]{64}$/.test(manifestSha256 ?? ''),
    'Set AUTOSPIRE_V5_GROUP_FIXTURE and an independently recorded AUTOSPIRE_V5_GROUP_MANIFEST_SHA256');
  const bytes = readFileSync(join(groupFixture, 'summary.json'));
  assert.equal(createHash('sha256').update(bytes).digest('hex'), manifestSha256);
  const manifest = JSON.parse(bytes);
  assert.equal(manifest.type, 'online_group_summary');
  const reader = readArchiveStore(groupFixture, manifest);
  const episodes = manifest.lanes.flatMap(lane => lane.episodes ?? [lane]);
  let runs = 0, substantive = 0;
  for (const entry of episodes) {
    const index = entry.terminal_qualification;
    if (!index) continue;
    const source = cliLiveArchiveSource(entry);
    const run = await reader.readRun({ rows: rawLines(join(groupFixture, entry.file)), source });
    assert.equal(index.steps, run.transitions.length);
    const final = run.transitions.at(-1).receipt;
    assert.deepEqual(index.end, { kind: 'terminal', revision: final.next.decision.revision,
      result: final.next.observation.scene.result, outcome_source: final.outcome_source });
    assert.equal(scoreCliLiveRun(run, target), Number(index.end.result === 'victory'));
    runs++;
    substantive += index.substantive_decisions;
  }
  assert.ok(runs > 0, 'Expected at least one independently attested terminal run');
  assert.equal(runs, manifest.verified_training_eligible_runs);
  assert.equal(substantive, manifest.verified_training_eligible_decisions);
});
