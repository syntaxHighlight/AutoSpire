import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import { compileActionCodec } from '../../src/schema/action-codec.mjs';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { cliPolicyHistorySchema, createCliHistory } from '../../src/schema/cli-history.mjs';
import { cliLivePublicationId } from '../../src/schema/cli-live-run.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createCliSession } from '../../src/schema/cli-session.mjs';
import { createOnlinePolicy } from '../../src/schema/online-policy.mjs';
import { canonicalJson, createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { collectOnlineLane } from './tools/measure-online.mjs';
import { createGroupCatalog } from './tools/measure-online-group.mjs';
import { observationFixture, parseObservationFixture } from './observation-fixture.mjs';

const runner = fileURLToPath(new URL('./tools/measure-online-group.mjs', import.meta.url));
const fixtures = process.env.AUTOSPIRE_ONLINE_COLLECTOR_FIXTURES ??
  fileURLToPath(new URL('../../.local/bridge-20261118/', import.meta.url));
const rawRun = join(fixtures, 'final-default-integrated.jsonl');
const rawCatalog = join(fixtures, 'default-read-only.jsonl');
const haveFixtures = existsSync(rawRun) && existsSync(rawCatalog);
const readJsonl = (path, count) => readFileSync(path, 'utf8').split('\n', count).filter(Boolean).map(JSON.parse);

const dirgeFixture = join(fixtures, 'native-observation/card-previews/combat.json');
test('native hand X payments are preserved through cold storage', {
  skip: !existsSync(dirgeFixture),
}, async () => {
  const { batch } = parseObservationFixture(readFileSync(dirgeFixture, 'utf8'));
  const engine = 'a'.repeat(64);
  for (const [initialFrame, expected] of [[batch.before, 3], [batch.poll, 0]]) {
    const session = createCliSession({ initialFrame, run_id: 'dirge', catalog_id: 'c'.repeat(64),
      publication_id: 'd'.repeat(64), profile: { producer_id: engine }, send: assert.fail });
    assert.ok(session.current, session.interruption?.detail);
    const packed = createSharedAssetStore().writeSnapshot(session.current);
    const { assets, snapshot } = JSON.parse(JSON.stringify(packed));
    const restored = createSharedAssetStore({ assets }).readSnapshot(snapshot);
    const { observation } = createCliHistory(restored).policyInputSource();
    const hand = observation.player.combat.value.hand.value;
    assert.equal(hand.length, expected === 3 ? 5 : 4);
    for (const { description } of hand) {
      assert.equal(description.definition.value, 'CARD.DIRGE');
      assert.deepEqual(description.cost.amount, { state: 'known', value: expected });
    }
    assert.ok(!session.observation_gaps.some(gap => gap.code === 'current_x_payment_not_provided'));
  }
});

function readPersistedArchive(output) {
  const bytes = readFileSync(output);
  assert.equal(bytes.at(-1), 0x0a);
  const summaryStart = bytes.lastIndexOf(0x0a, bytes.length - 2) + 1;
  const rows = bytes.toString('utf8').trimEnd().split('\n').map(JSON.parse);
  const summary = rows.at(-1);
  assert.equal(summary.type, 'summary');
  assert.equal(summary.archive_prefix_sha256,
    createHash('sha256').update(bytes.subarray(0, summaryStart)).digest('hex'));
  return rows;
}

const stardustFixture = join(fixtures, 'native-observation/star-x/ordinary.json');
test('native Stardust payment follows current stars across a legal spend and gain', {
  skip: !existsSync(stardustFixture),
}, async () => {
  const { identity, positive, spend, zero, gain, regained } = parseObservationFixture(readFileSync(stardustFixture, 'utf8'));
  const steps = [[spend, zero], [gain, regained]];
  let sent = 0;
  const session = createCliSession({ initialFrame: positive, run_id: 'stardust', catalog_id: 'c'.repeat(64),
    publication_id: 'd'.repeat(64), profile: { producer_id: identity.headless.sha256 },
    send(command) {
      const [expected, response] = steps[sent++];
      assert.deepEqual(command, expected);
      return response;
    } });
  const writer = createSharedAssetStore();
  const assets = [];
  let history, execution;
  for (const [frame, stars, command] of [[positive, 3, spend], [zero, 0, gain], [regained, 2, null]]) {
    assert.ok(session.current, session.interruption?.detail);
    const packed = writer.writeSnapshot(session.current);
    assets.push(...packed.assets);
    const stored = JSON.parse(JSON.stringify({ snapshot: packed.snapshot, assets }));
    const cold = createSharedAssetStore({ assets: stored.assets }).readSnapshot(stored.snapshot);
    if (execution) {
      assert.equal(history.apply({ ...execution, receipt: { ...execution.receipt, next: cold } }), 'committed');
    } else history = createCliHistory(cold);
    const hand = history.policyInputSource().observation.player.combat.value.hand.value;
    const current = hand.filter(row => row.description.definition.value === 'CARD.STARDUST');
    assert.ok(current.length);
    for (const row of current) assert.deepEqual(row.description.star_cost.amount, { state: 'known', value: stars });
    assert.ok(!session.observation_gaps.some(gap => gap.code === 'current_x_payment_not_provided'));
    if (command) {
      const route = frame.autospire.legal_actions.find(row => row.command.action === 'play_card' &&
        row.command.args.card_index === command.args.card_index);
      execution = await session.submit({ before: session.current.decision, request_id: 'play-' + sent,
        action: { operation: 'use', source: route.parameters[0].ref, target: null } });
      assert.equal(execution.receipt.status, 'advanced', execution.receipt.reason?.detail);
    }
  }
  assert.equal(sent, 2);
});

// Replay transport only. The decision and catalog are real archived CLI frames,
// while the timing rows and policy are isolated test doubles.
const launcherSource = `#!${process.execPath}
const assert = require('node:assert/strict');
const { createInterface } = require('node:readline');
const { appendFileSync, readFileSync } = require('node:fs');
const { join } = require('node:path');
const dir = process.cwd();
const read = name => JSON.parse(readFileSync(join(dir, name + '.json'), 'utf8'));
const { initial, successor, chosen, advance, advanceBudget } = read('frames');
let current = initial;
let sequence = 0;
process.stdout.write(JSON.stringify({ type: 'ready', automatic_advance_version: 2 }) + '\\n');
(async () => {
  for await (const line of createInterface({ input: process.stdin })) {
    const command = JSON.parse(line);
    appendFileSync(process.env.REPLAY_COMMANDS, JSON.stringify(command) + '\\n');
    let frame;
    switch (command.cmd) {
      case 'start_run':
        frame = process.env.REPLAY_CASE === 'profile'
          ? { ...initial, run_start: { act_pool: 'native_profile', seed: 'ADVANCE-PR0BE',
              ascension: 3, character: 'CHARACTER.IRONCLAD' } } : initial;
        break;
      case 'autospire_static_catalog':
        frame = read('catalog');
        if (process.env.REPLAY_CASE === 'profile') frame.runtime_identity.progress_profile = { source: 'isolated_default' };
        break;
      case 'action':
        assert.deepEqual(command, chosen);
        current = successor;
        frame = successor;
        break;
      case 'advance':
        assert.equal(command.revision, current.autospire.revision);
        assert.equal(command.max_steps, advanceBudget);
        frame = advance;
        current = advance.steps.at(-1)?.after ?? current;
        break;
      case 'quit': frame = { type: 'quit_result' }; break;
      default: throw new Error('Unexpected request: ' + command.cmd);
    }
    const reply = JSON.stringify(frame) + '\\n';
    process.stdout.write(reply);
    process.stderr.write('[AUTOSPIRE_TIMING] ' + JSON.stringify({
      sequence: ++sequence, command: command.cmd, response_type: frame.type, response_bytes: Buffer.byteLength(reply),
      parse_ms: 0, handler_including_display_ms: 0, handler_monitor_wait_ms: 0,
      handler_monitor_wait_signaled: 0, handler_monitor_wait_timeout: 0, handler_combat_map_display_ms: 0,
      handler_unattributed_ms: 0, handler_advance_observation_ms: 0, handler_advance_snapshot_ms: 0,
      handler_other_decision_display_ms: 0, handler_remaining_ms: 0,
      observation_extension_ms: 0, response_preparation_ms: 0,
      encoding_and_serialization_ms: 0, stdout_write_ms: 0, input_wait_ms: 0,
    }) + '\\n');
    if (command.cmd === 'quit') break;
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
`;

const adapterSource = `
import assert from 'node:assert/strict';
export const identity = { model_sha256: 'd'.repeat(64), input_version: 'test-scorer-no-checkpoint-v1' };
export function prepare({ observation, history }) {
  if (process.env.REPLAY_CASE === 'policy-error') throw 'test model unavailable';
  assert.equal(Object.hasOwn(observation, 'compendium'), false);
  assert.equal(history.length, 0);
  assert.equal(observation.run_start, undefined);
  return ({ legal_next }) => {
    assert.equal(legal_next.length, 3);
    return { logits: [Math.log(2), 0, 0] };
  };
}
`;

test('online collector replays a normal JSON-line channel with optional policy and shared storage', {
  skip: !haveFixtures,
}, async t => {
  const [, start, , , , , travel] = readJsonl(rawRun, 7);
  const catalog = readJsonl(rawCatalog, 7).at(-1).frame;
  assert.equal(start.label, 'start');
  assert.equal(travel.label, 'neow_choice');
  const initial = observationFixture(start.frame);
  const successor = observationFixture(travel.frame);
  const dir = mkdtempSync(join(tmpdir(), 'autospire-online-collector-'));
  try {
    const launcher = join(dir, 'launcher.cjs');
    const adapter = join(dir, 'policy.mjs');
    const random = join(dir, 'random.mjs');
    writeFileSync(launcher, launcherSource, { mode: 0o755 });
    writeFileSync(adapter, adapterSource);
    writeFileSync(random, 'Math.random = () => 0.25;\n');
    writeFileSync(join(dir, 'frames.json'), JSON.stringify({ initial, successor, chosen: travel.command }));
    writeFileSync(join(dir, 'catalog.json'), JSON.stringify(catalog));

    function collect(scenario) {
      const output = join(dir, scenario);
      const commands = join(dir, scenario + '-commands.jsonl');
      const result = spawnSync(process.execPath, [runner, dir, launcher, output, '1', 'ADVANCE-PROBE', '1'], {
        encoding: 'utf8', timeout: 10_000,
        env: { ...process.env, AUTOSPIRE_POLICY_MODULE: scenario === 'default-policy' ? '' : adapter,
          AUTOSPIRE_CHARACTER: 'Ironclad',
          AUTOSPIRE_ASCENSION: scenario === 'terminal-replay' ? String(initial.context.ascension) : '9',
          AUTOSPIRE_ACT_POOL: scenario.startsWith('profile') ? 'native_profile' : 'legacy_default',
          AUTOSPIRE_PROGRESS_FILE: '', NODE_OPTIONS: '--import=' + random,
          REPLAY_CASE: scenario, REPLAY_COMMANDS: commands },
      });
      assert.ifError(result.error);
      const rows = readPersistedArchive(join(output, 'lane-1.jsonl'));
      return { result, rows, summary: rows.at(-1), commands: readJsonl(commands),
        assets: readJsonl(join(output, 'assets.jsonl')) };
    }

    async function collectFromApi(scenario, options) {
      const output = join(dir, scenario + '.jsonl');
      const assets = [];
      const commands = join(dir, scenario + '-commands.jsonl');
      const env = process.env;
      process.env = { ...env, AUTOSPIRE_ACT_POOL: 'legacy_default', AUTOSPIRE_CHARACTER: 'Ironclad',
        AUTOSPIRE_ASCENSION: '9', AUTOSPIRE_PROGRESS_FILE: '',
        REPLAY_CASE: 'success', REPLAY_COMMANDS: commands };
      try {
        const result = await collectOnlineLane({ forkPath: dir, dotnetPath: launcher, output,
          seed: 'ADVANCE-PROBE', budget: 1, sharedCatalog: createGroupCatalog(() => {}),
          recordAssets: blocks => assets.push(...blocks), ...options });
        return { ...result, rows: readPersistedArchive(output), commands: readJsonl(commands), assets };
      } finally { process.env = env; }
    }

    await t.test('v2 pending reaches a forced action without scoring and a failed batch persists only its confirmed prefix', async () => {
      const capture = readJsonl(rawRun);
      const batchIndex = capture.findIndex(row => row.label === 'automatic_chain');
      const start = observationFixture(capture[batchIndex - 1].frame);
      const original = observationFixture(capture[batchIndex].frame);
      const [confirmed] = original.steps;
      const forbiddenPolicy = createOnlinePolicy({ identity: { implementation_sha256: 'a'.repeat(64),
        model_sha256: 'b'.repeat(64), input_version: 'forced-action' }, prepare: () => assert.fail('forced action scored') });
      try {
        for (const stop of ['pending', 'interrupted']) {
          const interrupted = stop === 'interrupted';
          const budget = interrupted ? 2 : 1;
          const advance = { ...original, stop, steps: interrupted ? [confirmed] : [],
            ...(interrupted ? { failure: { type: 'error', error_kind: 'fault', message: 'Second step failed' } } : {}) };
          writeFileSync(join(dir, 'frames.json'), JSON.stringify({ initial: start, successor: confirmed.after,
            chosen: confirmed.command, advance, advanceBudget: budget }));
          const collected = await collectFromApi('automatic-' + stop, { budget, policy: forbiddenPolicy });
          assert.deepEqual(collected.commands.map(command => command.cmd), ['start_run', 'autospire_static_catalog',
            'advance', ...(interrupted ? [] : ['action']), 'quit']);
          const [row] = collected.rows.filter(row => row.type === 'step');
          assert.equal(row.receipt.status, 'advanced');
          assert.equal(row.receipt.next.observation.scene.type, 'map');
          assert.equal(row.automatic_index, interrupted ? 0 : undefined);
          assert.equal(row.behavior, null);
          assert.equal(collected.summary.counts.trusted_successors, 1);
          assert.equal(collected.summary.counts.substantive, 0);
          assert.equal(collected.summary.counts.interrupted, Number(interrupted));
          assert.deepEqual(collected.summary.stages.native_advance_observation,
            { count: 1, total_ms: 0, p50_ms: 0, p95_ms: 0 });
          assert.equal(collected.summary.failure?.detail, interrupted ? 'Second step failed' : undefined);
          assert.equal(collected.failed, interrupted);
        }
      } finally {
        writeFileSync(join(dir, 'frames.json'), JSON.stringify({ initial, successor, chosen: travel.command }));
      }
    });

    await t.test('valid policy writes its sampled logp and only one actual action, with cold shared reads', () => {
      const { result, rows, summary, commands, assets } = collect('success');
      assert.equal(result.status, 0, result.stderr + '\n' + JSON.stringify(summary.failure));
      assert.deepEqual(commands.map(row => row.cmd),
        ['start_run', 'autospire_static_catalog', 'action', 'quit']);
      assert.deepEqual(commands[2], travel.command);
      assert.deepEqual([summary.counts.native_action_writes, summary.counts.trusted_successors,
        summary.counts.substantive, summary.counts.missing_native_timing], [1, 1, 1, 0]);
      assert.equal(summary.stages.reply_round_trip.count, 1);
      assert.equal(summary.stages.policy_reported_queue, null);
      assert.equal(summary.verified_training_eligible_runs, 0);
      assert.equal(summary.verified_training_eligible_decisions, 0);

      const identity = rows.find(row => row.type === 'identity');
      const opening = rows.find(row => row.type === 'initial');
      const [step] = rows.filter(row => row.type === 'step');
      assert.equal(step.behavior.policy_id, identity.model.policy_id);
      assert.ok(Math.abs(step.behavior.log_probability - Math.log(0.5)) < 1e-12);
      assert.equal(new Set(assets.map(row => row.id)).size, assets.length);
      const reader = createSharedAssetStore({ assets });
      const before = reader.readSnapshot(opening.snapshot);
      const after = reader.readSnapshot(step.receipt.next);
      assert.equal(before.publication_id, cliLivePublicationId(identity, before.catalog_id));
      assert.equal(Object.hasOwn(before.observation, 'compendium'), false);
      assert.equal(Object.hasOwn(after.observation, 'compendium'), false);
      assert.equal(after.decision.revision, before.decision.revision + 1);
      assert.equal(Object.hasOwn(after.observation.scene.map.value, 'history'), false);
      assert.equal(step.sequence, summary.steps[0].wire.native.sequence);
      assert.equal(summary.stages.native_advance_observation, null);
      for (const stage of ['native_handler_other_decision_display', 'native_handler_remaining']) {
        assert.deepEqual(summary.stages[stage], { count: 1, total_ms: 0, p50_ms: 0, p95_ms: 0 });
      }
      for (const field of ['decision_decode_ms', 'action_binding_ms', 'observation_ms', 'action_codec_compile_ms',
        'action_encode_ms', 'native_route_ms']) {
        assert.ok(Number.isFinite(summary.steps[0].schema_timing[field]), field);
      }
      const codec = compileActionCodec(before);
      assert.deepEqual(codec.decode(codec.encode(step.action)), step.action);
      const read = readCliDecision(initial);
      assert.deepEqual(bindCliActions(read).route(step.action, read.revision), travel.command);
    });

    await t.test('native profile identities bind the effective seed and ascension to the attested input', () => {
      const { result, rows, commands } = collect('profile');
      assert.equal(result.status, 0, result.stderr + JSON.stringify(rows.at(-1).failure));
      assert.equal(commands[0].ascension, 9);
      const id = rows[0];
      const { game, engine, seed, character, ascension, act_pool, locale, progress_profile } = id;
      assert.deepEqual([seed, character, ascension, progress_profile],
        ['ADVANCE-PR0BE', 'CHARACTER.IRONCLAD', 3, { source: 'isolated_default' }]);
      const expected = canonicalJson({ kind: 'cli_start', value: {
        game, engine, seed, character, ascension, act_pool, locale, progress_profile,
      } });
      assert.equal(id.start_id, createHash('sha256').update(expected).digest('hex'));
      const missing = collect('profile-missing');
      assert.equal(missing.result.status, 1);
      assert.ok(!missing.commands.some(command => command.cmd === 'action'));
      assert.ok(!missing.rows[0].start_id);
    });

    await t.test('an external policy rejection is a failed attempt without any submitted action', () => {
      const { result, summary, commands, rows } = collect('policy-error');
      assert.ok(!commands.some(command => command.cmd === 'action'));
      assert.ok(!rows.some(row => row.type === 'step'));
      assert.equal(result.status, 1);
      assert.equal(summary.stop, 'policy_error');
      assert.equal(summary.policy_failure.detail, 'test model unavailable');
      assert.equal(summary.counts.policy_failures, 1);
      assert.equal(summary.counts.native_action_writes, 0);
      assert.equal(summary.verified_training_eligible_runs, 0);
    });

    await t.test('the default fixed policy records a single action and its behavior', () => {
      const { result, summary, rows, commands } = collect('default-policy');
      assert.equal(result.status, 0);
      const identity = rows.find(row => row.type === 'identity');
      const opening = rows.find(row => row.type === 'initial').snapshot;
      const step = rows.find(row => row.type === 'step');
      assert.equal(identity.model.input_version, 'diagnostic-legal-prefix-v1');
      assert.deepEqual(commands.map(row => row.cmd), ['start_run', 'autospire_static_catalog', 'action', 'quit']);
      assert.equal(Object.hasOwn(opening.observation, 'compendium'), false);
      assert.equal(Object.hasOwn(step.receipt.next.observation, 'compendium'), false);
      assert.equal(opening.publication_id, cliLivePublicationId(identity, opening.catalog_id));
      assert.deepEqual(step.behavior, { policy_id: identity.model.policy_id, log_probability: 0 });
      assert.equal(summary.counts.policy_scored_decisions, 1);
      assert.equal(summary.verified_training_eligible_runs, 0);
      assert.equal(summary.verified_training_eligible_decisions, 0);
    });

    await t.test('embedded policies preserve missing behavior and reject invalid claims before any action', async () => {
      const read = readCliDecision(initial);
      const binding = bindCliActions(read);
      const action = binding.actions.rules.flatMap(rule => rule.legal ?? [])
        .find(candidate => canonicalJson(binding.route(candidate, read.revision)) === canonicalJson(travel.command));
      assert.ok(action);
      const identity = { policy_id: 'embedded-policy', history_schema: cliPolicyHistorySchema };
      const run = (scenario, selection, inspect = () => {}) => collectFromApi(scenario, {
        policy: { identity, decide(context) { inspect(context); return { action, ...selection }; } },
      });

      // A deliberately ambiguous legacy inspection binds an unresolved display
      // key to an event option. The raw snapshot retains it for diagnosis.
      const openingFrame = structuredClone(initial);
      const event_id = 'EVENT.WELCOME_TO_WONGOS';
      const page_key = 'WELCOME_TO_WONGOS.pages.INITIAL.description';
      Object.assign(openingFrame.autospire.event_page, { event_id, page_key });
      openingFrame.autospire.choices.forEach(row => Object.assign(row, { event_id, page_key }));
      const option = openingFrame.autospire.choices[0];
      option.option_key = 'WELCOME_TO_WONGOS.pages.INITIAL.options.FEATURED_ITEM';
      const echo = 'HIDDEN_RELIC.title';
      option.description = echo;
      openingFrame.options[0].text_key = option.option_key;
      writeFileSync(join(dir, 'frames.json'), JSON.stringify({ initial: openingFrame, successor, chosen: travel.command }));
      try {
        const unrecorded = await run('unknown-behavior', { substantive: true }, ({ snapshot, input }) => {
          assert.strictEqual(snapshot.observation, input.observation);
          assert.ok(!JSON.stringify(snapshot.observation).includes(echo));
        });
        assert.equal(unrecorded.failed, false, unrecorded.summary.policy_failure?.detail);
        const opening = unrecorded.rows.find(row => row.type === 'initial');
        const raw = createSharedAssetStore({ assets: unrecorded.assets }).readSnapshot(opening.snapshot);
        assert.ok(!JSON.stringify(raw.observation).includes(echo));
        assert.equal(unrecorded.rows.find(row => row.type === 'step').behavior, null);
      } finally {
        writeFileSync(join(dir, 'frames.json'), JSON.stringify({ initial, successor, chosen: travel.command }));
      }

      for (const [scenario, selection] of [
        ['foreign-behavior', { substantive: true, behavior: { policy_id: 'another-policy', log_probability: 0 } }],
        ['positive-logp', { substantive: true, behavior: { policy_id: identity.policy_id, log_probability: 0.1 } }],
        ['missing-substantive', {}],
        ['non-boolean-substantive', { substantive: 'true' }],
        ['hidden-choice', { substantive: false }],
      ]) {
        const invalid = await run(scenario, selection);
        assert.equal(invalid.failed, true);
        assert.equal(invalid.summary.stop, 'policy_error');
        assert.equal(invalid.summary.counts.native_action_writes, 0);
        assert.ok(!invalid.commands.some(command => command.cmd === 'action'));
      }
    });

    await t.test('an archive failure keeps the actual action count and only tallies persisted progress', async () => {
      writeFileSync(join(dir, 'frames.json'), JSON.stringify({
        initial, successor: { ...successor, execution_progress: 0 }, chosen: travel.command,
      }));
      let assetWrites = 0;
      const { failed, summary, rows, commands } = await collectFromApi('archive-error', {
        recordAssets() {
          if (++assetWrites === 2) throw new Error('Asset sink failed after the action');
        },
      });
      assert.equal(failed, true);
      assert.equal(summary.failure, 'Asset sink failed after the action');
      assert.deepEqual(commands.filter(row => row.cmd === 'action'), [travel.command]);
      assert.equal(summary.counts.attempts, 1);
      assert.equal(summary.counts.native_action_writes, 1);
      assert.equal(summary.counts.trusted_successors, 0);
      assert.deepEqual([summary.native_progress.known_steps, summary.native_progress.unknown_steps], [0, 0]);
      assert.equal(summary.failed_attempt.wire.native.command, 'action');
      assert.ok(!rows.some(row => row.type === 'step'));
    });

    await t.test('a replay launcher cannot qualify a complete terminal or its self-reported build hashes', () => {
      const fork = fileURLToPath(new URL('../../vendor/sts2-cli/', import.meta.url));
      const release = join(fork, 'src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll');
      const original = join(fork, 'lib/sts2.dll.original');
      const engine = existsSync(release) ? createHash('sha256').update(readFileSync(release)).digest('hex')
        : catalog.runtime_identity.headless.sha256;
      const game = '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4';
      // Even when the deployed files and reported hashes are correct, the
      // child was started through the JavaScript replay executable.
      symlinkSync(join(fork, 'src'), join(dir, 'src'), 'dir');
      symlinkSync(join(fork, 'lib'), join(dir, 'lib'), 'dir');
      writeFileSync(join(dir, 'catalog.json'), JSON.stringify({ ...catalog, runtime_identity: {
        headless: { ...catalog.runtime_identity.headless, path: release, sha256: engine },
        game: { ...catalog.runtime_identity.game, path: original, sha256: game },
        progress_profile: { source: 'isolated_default' },
      } }));
      const end = { decision: 'game_over', victory: false, outcome_source: 'player_death_completed' };
      const terminal = { ...successor, ...end, execution_progress: 0,
        autospire: { ...successor.autospire, legal_actions: [] } };
      writeFileSync(join(dir, 'frames.json'), JSON.stringify({ initial, successor: terminal, chosen: travel.command }));
      const { result, rows, summary } = collect('terminal-replay');
      assert.equal(result.status, 0, JSON.stringify(summary.failure));
      assert.ok(rows[0].start_id);
      assert.equal(rows[0].engine, engine);
      assert.equal(rows[0].game, game);
      assert.equal(summary.continuous_terminal_runs, 1);
      assert.equal(summary.counts.substantive, 1);
      assert.equal(summary.counts.missing_native_timing, 0);
      assert.equal(summary.terminal_qualification, undefined);
      assert.equal(summary.verified_training_eligible_runs, 0);
      assert.equal(summary.verified_training_eligible_decisions, 0);
    });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
