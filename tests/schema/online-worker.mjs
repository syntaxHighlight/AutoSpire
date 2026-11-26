import assert from 'node:assert/strict';
import fs, { existsSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { rm } from 'node:fs/promises';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { isDeepStrictEqual } from 'node:util';
import { after, before, test } from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { cliPolicyHistorySchema, createCliHistory } from '../../src/schema/cli-history.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { collectOnlineLane } from './tools/measure-online.mjs';
import { collectOnlineGroup, createGroupCatalog } from './tools/measure-online-group.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const root = process.env.AUTOSPIRE_ONLINE_COLLECTOR_FIXTURES ??
  fileURLToPath(new URL('../../.local/bridge-20261118/', import.meta.url));
const archivedPaths = {
  catalog: join(root, 'default-read-only.jsonl'),
  progress: join(root, 'native-observation/execution-progress/transport.json'),
  outcome: join(root, 'native-observation/architect/fixture.json'),
};
const haveArchivedFrames = Object.values(archivedPaths).every(existsSync);
const read = path => parseObservationFixture(readFileSync(path, 'utf8'));
const readRows = path => readFileSync(path, 'utf8').trimEnd().split('\n').filter(Boolean).map(JSON.parse);
let capturedCatalog;
const archivedCatalog = () => capturedCatalog ??=
  readRows(archivedPaths.catalog).find(row => row.frame?.type === 'static_catalog').frame;
const endTurn = { cmd: 'action', action: 'end_turn', args: {} };
const terminalOutcome = 'player_death_completed';

const environment = { AUTOSPIRE_ACT_POOL: 'legacy_default', AUTOSPIRE_CHARACTER: 'Ironclad',
  AUTOSPIRE_ASCENSION: '0', AUTOSPIRE_PROGRESS_FILE: '', AUTOSPIRE_CRYSTAL_APPEARANCE: '' };
let originalEnvironment;
before(() => {
  originalEnvironment = Object.fromEntries(Object.keys(environment).map(key => [key, process.env[key]]));
  Object.assign(process.env, environment);
});
after(() => {
  for (const [key, value] of Object.entries(originalEnvironment)) {
    if (value === undefined) delete process.env[key];
    else process.env[key] = value;
  }
});

function combat(revision, hp) {
  const state = {
    type: 'decision', decision: 'combat_play', context: { ascension: 0, act: 1, floor: 1, room_type: 'Monster' },
    player: { hp, max_hp: 80, deck: [] },
  };
  return { ...state, autospire: {
    schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2', revision,
    character: 'CHARACTER.IRONCLAD', enemies: [], card_ref_scope: 'combat_decision_v1',
    cards: [{ ref: 'hand:0', zone: 'hand', kind: 'CARD.DEFEND_IRONCLAD', index: 0, can_play: true }],
    legal_actions: [{ command: endTurn, parameters: [] }, {
      command: { cmd: 'action', action: 'play_card', args: { card_index: 0 } },
      parameters: [{ role: 'source', ref: 'hand:0' }],
    }],
  } };
}

function defeat(source = terminalOutcome) {
  const { autospire, ...frame } = combat('native-terminal', 0);
  const { enemies, card_ref_scope, ...publication } = autospire;
  return { ...frame, decision: 'game_over', victory: false, outcome_source: source, execution_progress: 0,
    autospire: { ...publication, cards: [], legal_actions: [] } };
}

function episode(openingHp = 73, nextHp = 19) {
  return {
    initial: combat('native-first', openingHp),
    actions: [
      { command: endTurn, reply: { ...combat('native-second', nextHp), execution_progress: 0 } },
      { command: endTurn, reply: defeat() },
    ],
  };
}

function trialAbandonment() {
  const event_id = 'EVENT.TRIAL';
  const page_key = 'ABANDON_RUN_CONFIRMATION.header';
  const { autospire, ...frame } = combat('trial-confirmation', 73);
  const actions = ['confirm', 'cancel'].map((answer, index) => ({
    command: { cmd: 'action', action: 'choose_option', args: { option_index: index } },
    ref: 'trial:' + answer, index, option_key: 'GENERIC_POPUP.' + answer,
  }));
  const initial = { ...frame, decision: 'event_choice', autospire: {
    ...autospire, event_page: { event_id, page_key },
    choices: actions.map(({ ref, index, option_key }) => ({ ref, index, option_key, event_id, page_key,
      kind: option_key, enabled: true, action: 'choose_option', argument: 'option_index' })),
    legal_actions: actions.map(({ ref, command }) => ({
      command, parameters: [{ role: 'choice', ref }],
    })),
  } };
  return { initial, actions: [{ command: actions[0].command, reply: { type: 'abandon_result', outcome: 'abandoned' } }] };
}

// Only the transport is replaced. Each real command and its response passes
// through the collector's standard child-process streams and parser.
function replayCli() {
  const assert = require('node:assert/strict');
  const { appendFileSync, readFileSync } = require('node:fs');
  const { createInterface } = require('node:readline');
  const { setTimeout } = require('node:timers/promises');
  const config = JSON.parse(readFileSync('replay.json', 'utf8'));
  const record = data => appendFileSync('commands.jsonl', JSON.stringify({ pid: process.pid, ...data }) + '\n');
  let sequence = 0, run = -1, action = 0, completed = false;
  record({ kind: 'spawn' });
  process.once('exit', code => record({ kind: 'exit', code }));
  const ready = { type: 'ready', automatic_advance_version: 2,
    ...(config.readyVersion === null ? {} : { run_reuse_version: config.readyVersion }) };
  process.stdout.write(JSON.stringify(ready) + '\n');
  (async () => {
    for await (const line of createInterface({ input: process.stdin })) {
      const command = JSON.parse(line);
      record({ kind: 'command', sequence: ++sequence, command });
      let reply;
      switch (command.cmd) {
        case 'start_run': {
          assert.equal(command.reuse_process, run < 0 ? undefined : true);
          if (run >= 0) assert.equal(completed, true);
          const current = config.episodes[++run];
          assert.ok(current, 'unexpected extra run');
          action = 0;
          completed = false;
          reply = current.startError ?? current.initial;
          break;
        }
        case 'autospire_static_catalog':
          assert.ok(config.catalog, 'unexpected native catalog query');
          reply = config.catalog;
          break;
        case 'action': {
          const step = config.episodes[run].actions[action++];
          assert.ok(step, 'unexpected extra action');
          assert.deepEqual(command, step.command);
          if (step.exit !== undefined) process.exit(step.exit);
          reply = step.reply;
          completed = reply.decision === 'game_over' &&
            ['player_death_completed', 'run_ended_victory'].includes(reply.outcome_source);
          break;
        }
        case 'quit':
          reply = { type: 'quit_result' };
          break;
        default:
          throw new Error('Unexpected command: ' + command.cmd);
      }
      const response = JSON.stringify(reply) + '\n';
      process.stdout.write(response);
      // stderr can lag stdout at a terminal boundary. Use the native sequence
      // to distinguish rows even when two episodes execute identical commands.
      await setTimeout(3);
      process.stderr.write('[AUTOSPIRE_TIMING] ' + JSON.stringify({
        sequence, command: command.cmd, response_type: reply.type,
        response_bytes: Buffer.byteLength(response) + (sequence === config.badTimingSequence ? 1 : 0),
        parse_ms: 0, handler_including_display_ms: 0, handler_monitor_wait_ms: 0,
        handler_monitor_wait_signaled: 0, handler_monitor_wait_timeout: 0, handler_combat_map_display_ms: 0,
        handler_unattributed_ms: 0, observation_extension_ms: 0, response_preparation_ms: 0,
        encoding_and_serialization_ms: 0, stdout_write_ms: 0, input_wait_ms: sequence / 64,
      }) + '\n');
      if (command.cmd === 'quit') break;
    }
  })().catch(error => { console.error(error); process.exit(1); });
}

function harness(t, { episodes, readyVersion = 2, catalog, badTimingSequence } = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'autospire-warm-worker-'));
  const launcher = join(dir, 'transport.cjs');
  const owners = new Set();
  t.after(async () => {
    try { await Promise.allSettled([...owners].map(owner => owner.close())); }
    finally { await rm(dir, { recursive: true, force: true }); }
  });
  writeFileSync(launcher, `#!${process.execPath}\n(${replayCli.toString()})();\n`, { mode: 0o755 });
  writeFileSync(join(dir, 'replay.json'), JSON.stringify({ episodes, readyVersion, catalog, badTimingSequence }));

  const runtimeIdentity = { game: { sha256: 'a'.repeat(64) }, headless: { sha256: 'b'.repeat(64) },
    progress_profile: { source: 'isolated_default' } };
  const bound = { catalog: { id: 'c'.repeat(64) } };
  let catalogAcquisitions = 0;
  const sharedCatalog = { acquire() {
    catalogAcquisitions++;
    return { bound, runtimeIdentity, isPublisher: false };
  } };
  const realCatalog = createGroupCatalog(() => {});
  let launches = 0;
  const output = ordinal => join(dir, 'episode-' + ordinal + '.jsonl');
  const groupDir = join(dir, 'group');
  const paths = { forkPath: dir, dotnetPath: launcher };
  return {
    async collect(options = {}) {
      const ordinal = ++launches;
      const assets = [];
      const result = await collectOnlineLane({
        ...paths, output: output(ordinal), seed: 'WARM-WORKER-' + ordinal,
        budget: 8, keepAfterTerminal: true, sharedCatalog: catalog ? realCatalog : sharedCatalog,
        recordAssets: blocks => assets.push(...blocks), ...options,
      });
      if (result.processOwner) owners.add(result.processOwner);
      return { ...result, records: readRows(output(ordinal)), assets };
    },
    collectGroup: (options = {}) => collectOnlineGroup({
      ...paths, output: groupDir, lanes: 1, seed: 'GROUP-I/O', budget: 8, ...options,
    }),
    archive: (ordinal = 1) => readFileSync(output(ordinal), 'utf8'),
    groupArchive: () => readFileSync(join(groupDir, 'lane-1.jsonl'), 'utf8'),
    trace: () => readRows(join(dir, 'commands.jsonl')),
    catalogAcquisitions: () => catalogAcquisitions,
  };
}

function policyFor(run, seen) {
  const actions = run.actions.map(({ command }, index) => {
    const before = index === 0 ? run.initial : run.actions[index - 1].reply;
    const binding = bindCliActions(readCliDecision(before));
    const action = binding.actions.rules.flatMap(rule => rule.legal ?? [])
      .find(candidate => isDeepStrictEqual(binding.route(candidate, before.autospire.revision), command));
    assert.ok(action, 'replayed command has a canonical action');
    return action;
  });
  return {
    identity: { policy_id: 'warm-worker-replay-policy', history_schema: cliPolicyHistorySchema },
    decide({ snapshot, input }) {
      const revision = snapshot.decision.revision;
      assert.equal(input.history.length, revision);
      seen.push({ before: snapshot.decision, hp: input.observation.player.hp, history: input.history });
      return { action: actions[revision], substantive: true,
        behavior: { policy_id: 'warm-worker-replay-policy', log_probability: -1 / (revision + 1) } };
    },
  };
}

function checkArchive(result, seen, expectedActions) {
  const runId = result.identity.run_id;
  const initial = result.records.find(row => row.type === 'initial');
  const steps = result.records.filter(row => row.type === 'step');
  const store = createSharedAssetStore({ assets: result.assets });
  const history = createCliHistory(store.readSnapshot(initial.snapshot));
  assert.deepEqual(history.current.decision, { run_id: runId, revision: 0 });
  assert.equal(steps.length, expectedActions);
  assert.equal(seen.length, expectedActions);
  for (const [index, step] of steps.entries()) {
    const { before, request_id } = step.receipt;
    assert.deepEqual(before, { run_id: runId, revision: index });
    assert.deepEqual(seen[index].before, before);
    assert.equal(seen[index].history.length, index);
    assert.deepEqual([...seen[index].history], [...history.policyInputSource().history]);
    assert.equal(request_id, 'a' + (index + 1));
    assert.equal(step.behavior.log_probability, -1 / (index + 1));
    assert.deepEqual(history.current.observation.player.hp, seen[index].hp);
    const receipt = { ...step.receipt, next: store.readSnapshot(step.receipt.next) };
    assert.deepEqual(receipt.next.decision, { run_id: runId, revision: index + 1 });
    assert.equal(history.apply({ submission: { before, action: step.action, request_id }, receipt }), 'committed');
  }
  assert.equal(history.view().length, expectedActions);
  assert.equal(steps.at(-1).receipt.status, 'terminal');
}

function checkTiming(result, trace) {
  assert.equal(result.summary.counts.missing_native_timing, 0);
  const commands = new Map(trace.filter(row => row.kind === 'command').map(row => [row.sequence, row.command]));
  for (const step of result.summary.steps) {
    const wire = step.wire;
    assert.equal(commands.get(wire.sequence).cmd, 'action');
    assert.equal(wire.native.sequence, wire.sequence);
    assert.equal(wire.native.input_wait_ms, wire.sequence / 64);
    assert.equal(wire.native.response_bytes, wire.response_bytes);
  }
  assert.equal(result.summary.bootstrap.start.native.sequence, result.summary.bootstrap.start.sequence);
}

async function checkPair(t, run, { catalog, nextRun = run } = {}) {
  const driver = harness(t, { episodes: [run, nextRun], catalog });
  const firstSeen = [], secondSeen = [];
  const first = await driver.collect({ policy: policyFor(run, firstSeen) });
  assert.equal(first.failed, false, JSON.stringify(first.summary.failure));
  assert.ok(first.processOwner, 'a trusted terminal enables retention');
  assert.equal(first.summary.exit, null);
  assert.equal(first.summary.process_retained, true);
  assert.equal(first.summary.terminal.outcome_source, run.actions.at(-1).reply.outcome_source);
  assert.ok(driver.trace().every(event => event.kind !== 'exit' && event.command?.cmd !== 'quit'));
  const second = await driver.collect({
    policy: policyFor(nextRun, secondSeen), processOwner: first.processOwner, keepAfterTerminal: false,
  });
  assert.equal(second.failed, false, JSON.stringify(second.summary.failure));
  assert.equal(second.processOwner, null);
  assert.equal(second.identity.startup, 'reused_completed_process');
  assert.equal(second.summary.bootstrap.catalog_source, 'borrowed_from_same_process');
  assert.notEqual(second.identity.run_id, first.identity.run_id);
  assert.notEqual(second.identity.seed, first.identity.seed);
  assert.deepEqual(second.summary.exit, { code: 0, signal: null });
  const trace = driver.trace();
  const commands = trace.flatMap(row => row.command ? [row.command] : []);
  const actionKinds = run.actions.map(step => step.command.action);
  assert.equal(new Set(trace.map(row => row.pid)).size, 1);
  assert.equal(trace.filter(row => row.kind === 'spawn').length, 1);
  assert.deepEqual(commands.map(command => command.action ?? command.cmd), [
    'start_run', ...(catalog ? ['autospire_static_catalog'] : []), ...actionKinds,
    'start_run', ...actionKinds, 'quit',
  ]);
  assert.equal(driver.catalogAcquisitions(), catalog ? 0 : 1);
  const starts = commands.filter(command => command.cmd === 'start_run');
  assert.deepEqual(starts.map(row => row.reuse_process), [undefined, true]);
  assert.equal(second.summary.bootstrap.start.sequence, first.summary.steps.at(-1).wire.sequence + 1);
  checkTiming(first, trace);
  checkTiming(second, trace);
  checkArchive(first, firstSeen, run.actions.length);
  checkArchive(second, secondSeen, nextRun.actions.length);
  assert.equal(await first.processOwner.close().then(exit => exit.code), 0);
  assert.deepEqual(driver.trace(), trace);
  return { firstSeen, secondSeen };
}

test('one worker reuses a proven terminal process with independent policy history and continuous native timing', async t => {
  const { firstSeen, secondSeen } = await checkPair(t, episode(), { nextRun: episode(47, 5) });
  assert.deepEqual(firstSeen.map(row => row.hp.value), [73, 19]);
  assert.deepEqual(secondSeen.map(row => row.hp.value), [47, 5]);
  assert.deepEqual([...secondSeen[1].history].map(row => row.observation.player.hp.value), [47]);
});

test('the same reuse boundary accepts archived ordinary opening, action and outcome publications',
  { skip: !haveArchivedFrames }, async t => {
    const progress = read(archivedPaths.progress).captures.find(row => row.mode === 'ordinary');
    const { terminal } = read(archivedPaths.outcome).captures.find(row => row.mode === 'ordinary');
    // The opening, gift and travel are one native sample. The independent
    // terminal is spliced in to test receipt attribution without a new run.
    await checkPair(t, { initial: progress.opening, actions: [
      { command: progress.zeroCommand, reply: progress.zero },
      { command: progress.command, reply: progress.after },
      { command: endTurn, reply: terminal },
    ] }, { catalog: archivedCatalog() });
  });

test('caps, lost or rejected receipts, unverified terminals and missing reuse support close the worker', async t => {
  const defaultRun = episode();
  const { execution_progress, ...terminalWithoutExecution } = defeat();
  const rejection = { type: 'error', error_kind: 'rejection', message: 'fixture denied action' };
  const cases = [
    { name: 'submission cap', budget: 1, stop: 'submission_cap', actionCount: 1, failed: false },
    { name: 'lost response', firstAction: { command: endTurn, exit: 7 },
      stop: 'interrupted', actionCount: 1, status: 'interrupted', exitCode: 7, missingTiming: 1, failed: true },
    { name: 'native rejection', firstAction: { command: endTurn, reply: rejection },
      stop: 'rejected', actionCount: 1, status: 'rejected', failed: true },
    { name: 'terminal with mismatched outcome evidence', firstAction: { command: endTurn, reply: defeat('run_ended_victory') },
      stop: 'interrupted', actionCount: 1, status: 'interrupted', failed: true },
    { name: 'terminality before any submission', initial: terminalWithoutExecution, stop: 'collection_error',
      failure: /session must start at an active decision/, actionCount: 0, failed: true },
    { name: 'no reuse advertisement', readyVersion: null, stop: 'terminal', actionCount: 2, failed: false },
    { name: 'mismatched terminal timing', badTimingSequence: 3, actionCount: 2, missingTiming: 1, failed: true },
  ];
  for (const scenario of cases) {
    await t.test(scenario.name, async st => {
      const run = { initial: scenario.initial ?? defaultRun.initial,
        actions: scenario.firstAction ? [scenario.firstAction] : defaultRun.actions };
      const driver = harness(st, {
        episodes: [run], readyVersion: scenario.readyVersion, badTimingSequence: scenario.badTimingSequence,
      });
      const result = await driver.collect(scenario.budget ? { budget: scenario.budget } : {});
      if (scenario.stop) assert.equal(result.summary.stop, scenario.stop, JSON.stringify(result.summary.failure));
      if (scenario.failure) assert.match(result.summary.failure, scenario.failure);
      assert.equal(result.summary.counts.missing_native_timing, scenario.missingTiming ?? 0);
      assert.equal(result.failed, scenario.failed);
      if (scenario.status) assert.equal(result.records.find(row => row.type === 'step')?.receipt.status, scenario.status);
      assert.equal(result.processOwner, null, JSON.stringify(result.summary.failure));
      assert.equal(result.summary.exit.code, scenario.exitCode ?? 0);
      assert.equal(result.summary.counts.native_action_writes, scenario.actionCount);
      const trace = driver.trace();
      assert.deepEqual(trace.flatMap(row => row.command ? [row.command.cmd] : []), [
        'start_run', ...Array(scenario.actionCount).fill('action'), ...(scenario.exitCode ? [] : ['quit']),
      ]);
      assert.equal(trace.at(-1).kind, 'exit');
      assert.equal(trace[1].command.reuse_process, undefined);
    });
  }
});

test('intentional Trial abandonment closes the child and remains a successful collection', async t => {
  const driver = harness(t, { episodes: [trialAbandonment()] });
  const result = await driver.collect({ policy: { decide() {
    return { action: { operation: 'choose', control: 'submit', selected: ['trial:confirm'] }, substantive: true };
  } } });
  assert.equal(result.failed, false, JSON.stringify(result.summary.failure));
  assert.equal(result.summary.stop, 'abandoned');
  assert.equal(result.summary.counts.abandoned, 1);
  assert.equal(result.summary.counts.missing_native_timing, 0);
  assert.equal(result.processOwner, null);
  assert.deepEqual(driver.trace().flatMap(row => row.command ? [row.command.cmd] : []), ['start_run', 'action', 'quit']);
});

test('a rejected reuse start closes the original child without a fresh start or any second episode action', async t => {
  const second = { startError: { type: 'error', error_kind: 'rejection', message: 'fixture refused reuse' } };
  const driver = harness(t, { episodes: [episode(), second] });
  const first = await driver.collect();
  assert.ok(first.processOwner, JSON.stringify(first.summary.failure));
  const result = await driver.collect({ processOwner: first.processOwner });
  assert.equal(result.failed, true);
  assert.equal(result.processOwner, null);
  assert.equal(result.summary.stop, 'reuse_rejected');
  assert.equal(result.summary.failure, second.startError.message);
  assert.equal(result.summary.counts.native_action_writes, 0);
  assert.equal(result.summary.bootstrap.start.response_type, 'error');
  const trace = driver.trace();
  const commands = trace.flatMap(row => row.command ? [row.command] : []);
  assert.deepEqual(commands.map(command => command.cmd), ['start_run', 'action', 'action', 'start_run', 'quit']);
  assert.equal(commands[3].reuse_process, true);
  assert.equal(new Set(trace.map(row => row.pid)).size, 1);
  assert.equal(trace.at(-1).kind, 'exit');
});

test('closing an idle retained child twice sends one quit and keeps the same exit', async t => {
  const driver = harness(t, { episodes: [episode()] });
  const { processOwner, summary } = await driver.collect();
  assert.ok(processOwner, JSON.stringify(summary.failure));
  const expected = { code: 0, signal: null };
  assert.deepEqual(await Promise.all([processOwner.close(), processOwner.close()]), [expected, expected]);
  assert.deepEqual(await processOwner.close(), expected);
  assert.equal(driver.trace().filter(row => row.command?.cmd === 'quit').length, 1);
});

// Intercept only the selected episode row. All surrounding lane, group and
// child writes retain their real file descriptors and native write behavior.
async function withShortWrite(prefix, occurrence, fail, collect) {
  const realWrite = fs.writeSync;
  const marker = Buffer.from(prefix);
  let matchingRows = 0, target, calls = 0;
  fs.writeSync = (fd, buffer, ...args) => {
    if (!target && Buffer.isBuffer(buffer) && buffer.subarray(0, marker.length).equals(marker) &&
        ++matchingRows === occurrence) target = buffer;
    if (buffer !== target) return realWrite(fd, buffer, ...args);
    if (++calls === 1) return realWrite(fd, buffer, 0, marker.length + 1);
    if (fail) throw Object.assign(new Error('fixture device I/O failure'), { code: 'EIO' });
    return realWrite(fd, buffer, ...args);
  };
  syncBuiltinESMExports();
  try { await collect(); }
  finally {
    fs.writeSync = realWrite;
    syncBuiltinESMExports();
  }
  assert.equal(calls, 2, 'the collector must resume at the short write');
}

test('a positive short write completes the same JSON line and does not retry the native action', async t => {
  const driver = harness(t, { episodes: [episode()] });
  await withShortWrite('{"type":"step"', 1, false, async () => {
    const result = await driver.collect({ budget: 1 });
    assert.equal(result.failed, false);
    assert.equal(result.summary.stop, 'submission_cap');
    assert.equal(result.summary.counts.trusted_successors, 1);
    assert.deepEqual(result.records.map(row => row.type), ['identity', 'definition_catalog_ref', 'initial', 'step', 'summary']);
    assert.equal(driver.trace().filter(row => row.command?.cmd === 'action').length, 1);
  });
});

test('I/O failure after a positive short write leaves the complete prefix without appending a summary', async t => {
  for (const type of ['step', 'summary']) {
    await t.test(type, async st => {
      const driver = harness(st, { episodes: [episode()] });
      await withShortWrite('{"type":"' + type + '"', type === 'step' ? 2 : 1, true, async () => {
        await assert.rejects(driver.collect(), error => {
          assert.match(error.message, /with 2 native action writes: fixture device I\/O failure/);
          assert.equal(error.cause.code, 'EIO');
          return true;
        });
      });
      const lines = driver.archive().split('\n');
      const tail = lines.pop();
      assert.equal(tail, '{"type":"' + type + '",');
      const complete = lines.map(JSON.parse);
      assert.equal(complete.filter(row => row.type === 'step').length, type === 'step' ? 1 : 2);
      assert.ok(!complete.some(row => row.type === 'summary'));
      const trace = driver.trace();
      assert.deepEqual(trace.flatMap(row => row.command ? [row.command.cmd] : []),
        ['start_run', 'action', 'action', 'quit']);
      assert.equal(trace.at(-1).kind, 'exit');
    });
  }
});

test('a group marks a failed episode archive summary_missing and excludes it from persisted counts',
  { skip: !haveArchivedFrames }, async t => {
    const driver = harness(t, { episodes: [episode()], catalog: archivedCatalog() });
    await withShortWrite('{"type":"step"', 1, true, async () => {
      const group = await driver.collectGroup();
      assert.equal(group.failed, true);
      assert.equal(group.failed_episodes, 1);
      assert.equal(group.reported_episodes, 0);
      assert.equal(group.counts.trusted_successors, 0);
      assert.equal(group.lanes[0].summary_missing, true);
      assert.match(group.lanes[0].failure, /fixture device I\/O failure/);
    });
    assert.equal(driver.groupArchive().split('\n').at(-1), '{"type":"step",');
    assert.equal(driver.trace().filter(row => row.command?.cmd === 'action').length, 1);
  });

test('a permanent shared asset write error stops the group before the next seed starts',
  { skip: !haveArchivedFrames }, async t => {
    const { opening } = read(archivedPaths.progress).captures.find(row => row.mode === 'ordinary');
    const driver = harness(t, { episodes: [{ initial: opening, actions: [] }], catalog: archivedCatalog() });
    const originalWriteFile = fs.writeFileSync;
    let failedWrites = 0;
    fs.writeFileSync = (path, bytes, ...rest) => {
      if (typeof path === 'number' && Buffer.isBuffer(bytes) && bytes.toString('utf8', 0, 7) === '{"id":"') {
        failedWrites++;
        fs.writeSync(path, bytes, 0, 8);
        throw Object.assign(new Error('fixture device I/O failure'), { code: 'EIO' });
      }
      return originalWriteFile(path, bytes, ...rest);
    };
    syncBuiltinESMExports();
    try {
      const group = await driver.collectGroup({ additionalSeeds: ['NEXT-SEED'] });
      assert.equal(group.failed, true);
      assert.equal(group.planned_episodes, 2);
      assert.equal(group.started_episodes, 1);
      assert.equal(group.assets.written_bytes, 0);
      assert.match(group.assets.write_failure, /fixture device I\/O failure/);
      assert.equal(group.lanes[0].episodes.length, 1);
    } finally {
      fs.writeFileSync = originalWriteFile;
      syncBuiltinESMExports();
    }
    assert.equal(failedWrites, 1);
    assert.deepEqual(driver.trace().flatMap(row => row.command ? [row.command.cmd] : []),
      ['start_run', 'autospire_static_catalog', 'quit']);
  });
