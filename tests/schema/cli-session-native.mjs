// node tests/schema/cli-session-native.mjs <fork> <dotnet> [cards|trial|defeat|rewards|victory|crystal]
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { createCliSession } from '../../src/schema/cli-session.mjs';
import { readCliAdvance, readCliDecision } from '../../src/schema/cli-publication.mjs';

const [forkPath, dotnet, only] = process.argv.slice(2);
if (!forkPath || !dotnet || (only !== undefined && !['cards', 'trial', 'defeat', 'rewards', 'victory', 'crystal'].includes(only))) {
  throw new Error('Expected fork, .NET runtime path, and optional scenario');
}
const fork = resolve(forkPath);
const assembly = join(fork, 'src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll');
const hash = value => createHash('sha256').update(value).digest('hex');
const profile = {
  producer_id: hash(readFileSync(assembly)),
};

async function withCli(scenario, check, {
  seed = 'jester-2nd', ascension = 0,
  crystalCache = process.env.AUTOSPIRE_CRYSTAL_APPEARANCE ?? '',
} = {}) {
  if (only !== undefined && only !== scenario) return;
  const cli = spawn(resolve(dotnet), [assembly], { cwd: fork,
    env: { ...process.env, STS2_LIB: join(fork, 'lib'), AUTOSPIRE_CRYSTAL_APPEARANCE: crystalCache },
    stdio: ['pipe', 'pipe', 'ignore'] });
  const lines = createInterface({ input: cli.stdout, crlfDelay: Infinity });
  const stream = lines[Symbol.asyncIterator]();
  async function read() {
    const reply = await stream.next();
    assert.ok(!reply.done, 'The CLI closed before sending a response');
    return JSON.parse(reply.value);
  }
  async function send(command) {
    cli.stdin.write(JSON.stringify(command) + '\n');
    return read();
  }
  try {
    assert.equal((await read()).type, 'ready');
    const start = await send({ cmd: 'start_run', seed, character: 'Ironclad', ascension });
    assert.equal(start.type, 'decision', JSON.stringify(start));
    return await check(send, (run_id, initialFrame, adapter = send) => {
      const session = createCliSession({
        run_id, initialFrame, send: adapter, profile,
        catalog_id: hash('native-session-test-catalog'),
        publication_id: profile.producer_id,
      });
      assert.ok(session.current, JSON.stringify(session.interruption));
      return session;
    }, start);
  } finally {
    lines.close();
    cli.kill();
  }
}

function finite(session, predicate) {
  const action = session.current.actions.rules.flatMap(rule => rule.legal ?? []).find(predicate);
  assert.ok(action, 'Expected a legal action');
  return action;
}

function submit(session, request_id, action) {
  return session.submit({ before: session.current.decision, request_id, action });
}

async function checkAdvanceRequests(send, start) {
  const published = readCliDecision(start);
  const command = { cmd: 'advance', revision: published.revision, max_steps: 1 };
  let first;
  for (const extra of [{}, { version: 1 }, { version: 'unused' }]) {
    const request = { ...command, ...extra };
    const response = await send(request);
    const receipt = readCliAdvance(published, response, request);
    assert.equal(receipt.stop, 'external');
    assert.equal(receipt.final, published);
    assert.deepEqual(receipt.transitions, []);
    if (first) assert.deepEqual(response, first);
    first = response;
  }
  assert.deepEqual(await send({ cmd: 'get_state' }), start);
}

await withCli('cards', async (send, open) => {
  const deck = ['DISCOVERY', 'STRIKE_IRONCLAD', 'STRIKE_IRONCLAD', 'DEFEND_IRONCLAD', 'DEFEND_IRONCLAD'];
  assert.equal((await send({ cmd: 'set_player', deck })).type, 'decision');
  const initial = await send({ cmd: 'enter_room', type: 'combat', encounter: 'SHRINKER_BEETLE_WEAK' });
  let writes = 0;
  let dropReply = false;
  let discarded;
  const session = open('native-card-chain', initial, async command => {
    writes++;
    const frame = await send(command);
    if (!dropReply) return frame;
    discarded = frame;
    throw new Error('Native response intentionally dropped after write');
  });
  function play(kind) {
    const key = session.current.observation.player.combat.value.hand.value.find(
      card => card.description.definition.value === kind)?.key;
    assert.ok(key, 'Expected card in starting hand: ' + kind);
    return finite(session, action => action.operation === 'use' && action.source === key);
  }
  const first = { before: session.current.decision, request_id: 'strike', action: play('CARD.STRIKE_IRONCLAD') };
  const strike = session.submit(first);
  const retry = session.submit(first);
  const concurrent = session.submit({ ...first, request_id: 'concurrent' });
  const hit = await strike;
  assert.equal(hit.receipt.status, 'advanced', JSON.stringify(hit.receipt.reason));
  assert.equal(hit.receipt.next.observation.scene.type, 'combat');
  assert.equal(await retry, hit);
  assert.equal((await concurrent).receipt.code, 'stale_decision');
  assert.equal((await session.submit({ ...first, action: { operation: 'end_turn' } })).receipt.code, 'request_id_conflict');
  assert.equal(writes, 1);
  const pending = await submit(session, 'discovery', play('CARD.DISCOVERY'));
  assert.equal(pending.receipt.status, 'advanced', JSON.stringify(pending.receipt.reason));
  const selection = pending.receipt.next.observation.scene;
  assert.equal(selection.type, 'card_select');
  assert.equal(selection.selection.candidates.length, 3);
  const candidate = selection.selection.candidates[0];
  const selected = await submit(session, 'pick', {
    operation: 'choose', control: 'submit', selected: [candidate.key ?? candidate.card.key],
  });
  assert.equal(selected.receipt.status, 'advanced', JSON.stringify(selected.receipt.reason));
  assert.equal(selected.receipt.next.observation.scene.type, 'combat');
  assert.equal(selected.receipt.next.decision.revision, 3);
  assert.equal(selected.evidence.disclosures, 'not_provided');
  assert.equal(selected.evidence.ordered_continuity, 'not_provided');
  dropReply = true;
  const lost = await submit(session, 'lost-reply', { operation: 'end_turn' });
  assert.equal(discarded.type, 'decision');
  assert.equal(lost.receipt.reason.code, 'result_unconfirmed');
  assert.equal((await session.submit({ before: selected.receipt.next.decision, request_id: 'new-id',
    action: { operation: 'end_turn' } })).receipt.code, 'stale_decision');
  assert.equal(writes, 4);
});

await withCli('trial', async (send, open) => {
  const frame = await send({ cmd: 'enter_room', type: 'event', event: 'TRIAL' });
  let current = frame;
  const session = open('native-trial', frame, async command => {
    current = await send(command);
    return current;
  });
  async function choose(suffix, id) {
    const choice = current.autospire.choices.find(row => row.option_key?.endsWith(suffix));
    assert.ok(choice, 'Expected Trial choice ' + suffix);
    return submit(session, id, { operation: 'choose', control: 'submit', selected: [choice.ref] });
  }
  assert.equal((await choose('.REJECT', 'reject')).receipt.status, 'advanced');
  assert.equal((await choose('.DOUBLE_DOWN', 'double')).receipt.status, 'advanced');
  assert.equal((await choose('.cancel', 'cancel')).receipt.status, 'advanced');
  assert.equal((await choose('.DOUBLE_DOWN', 'double-again')).receipt.status, 'advanced');
  assert.equal((await choose('.confirm', 'confirm')).receipt.status, 'abandoned');
  assert.equal(session.current, null);
});

await withCli('defeat', async (send, open, start) => {
  await checkAdvanceRequests(send, start);
  assert.equal((await send({ cmd: 'set_player', hp: 1, relics: [] })).type, 'decision');
  const frame = await send({ cmd: 'enter_room', type: 'combat', encounter: 'SHRINKER_BEETLE_WEAK' });
  const session = open('native-defeat', frame);
  let terminal;
  let terminalRevision;
  for (let turn = 0; turn < 3; turn++) {
    const { receipt, evidence } = await submit(session, 'turn-' + turn, { operation: 'end_turn' });
    if (receipt.status === 'terminal') {
      terminal = receipt;
      terminalRevision = evidence.after_cli_revision;
      break;
    }
    assert.equal(receipt.status, 'advanced', JSON.stringify(receipt.reason));
  }
  assert.equal(terminal?.next.observation.scene.result, 'defeat');
  assert.ok(['run_ended_defeat', 'player_death_completed'].includes(terminal.outcome_source));
  const published = readCliDecision(await send({ cmd: 'get_state' }));
  assert.equal(published.revision, terminalRevision);
  assert.equal(published.state.outcome_source, terminal.outcome_source);
  const request = { cmd: 'advance', revision: terminalRevision, max_steps: 1 };
  const result = await send(request);
  const stopped = readCliAdvance(published, result, request);
  assert.equal(stopped.stop, 'terminal');
  assert.deepEqual(stopped.transitions, []);
  assert.equal(stopped.final, published);
  assert.deepEqual(await send({ cmd: 'get_state' }), published.frame);
});

await withCli('rewards', async (send, open, start) => {
  await checkAdvanceRequests(send, start);
  const session = open('native-optional-reward', start);
  const option = start.autospire.choices.find(row => row.option_key?.endsWith('.KALEIDOSCOPE'));
  assert.ok(option, 'The fixed seed must offer Kaleidoscope');
  const reward = await submit(session, 'choose-reward', { operation: 'choose', control: 'submit', selected: [option.ref] });
  assert.equal(reward.receipt.status, 'advanced', JSON.stringify(reward.receipt.reason));
  assert.equal(session.current.observation.scene.type, 'rewards');
  assert.ok(finite(session, action => action.operation === 'take_reward'));
  const leave = await submit(session, 'leave-reward', { operation: 'leave', scope: 'rewards' });
  assert.equal(leave.receipt.status, 'advanced', JSON.stringify(leave.receipt.reason));
  assert.equal(leave.receipt.next.observation.scene.type, 'map');
});

await withCli('victory', async (send, open, start) => {
  const leaveNeow = start.autospire.legal_actions.find(row => row.command.action === 'choose_option'
    && row.command.args.option_index === 0);
  let settled = await send(leaveNeow.command);
  if (settled.decision === 'reward_screen') {
    const leave = settled.autospire.legal_actions.find(row => row.command.action === 'leave_rewards');
    settled = await send(leave.command);
  }
  assert.equal(settled.decision, 'map_select');
  assert.equal((await send({ cmd: 'set_player', hp: 45, max_hp: 105 })).type, 'decision');
  const frame = await send({ cmd: 'enter_room', type: 'event', event: 'THE_ARCHITECT' });
  const session = open('native-victory', frame);
  let terminal;
  for (let page = 0; page < 16; page++) {
    const choice = finite(session, action => action.operation === 'choose');
    const { receipt } = await submit(session, 'dialogue-' + page, choice);
    if (receipt.status === 'terminal') { terminal = receipt; break; }
    assert.equal(receipt.status, 'advanced', JSON.stringify(receipt.reason));
  }
  assert.equal(terminal?.next.observation.scene.result, 'victory');
  assert.equal(terminal.outcome_source, 'run_ended_victory');
  assert.deepEqual(terminal.next.observation.player.hp, { state: 'known', value: 45 });
});

async function crystalFixture(crystalCache) {
  return withCli('crystal', async (send, open) => {
    let frame = await send({ cmd: 'enter_room', type: 'event', event: 'CRYSTAL_SPHERE' });
    let wireCommand;
    const session = open('native-crystal-payment-plan', frame, async command => {
      wireCommand = command;
      frame = await send(command);
      return frame;
    });
    const option = frame.autospire.choices.find(row => row.option_key?.endsWith('.PAYMENT_PLAN'));
    assert.ok(option, 'The fixed event must offer Payment Plan');
    async function advance(id, action, nativeIndex) {
      const { receipt } = await submit(session, id, action);
      assert.equal(receipt.status, 'advanced', JSON.stringify(receipt.reason));
      assert.equal(wireCommand.args.option_index, nativeIndex);
      assert.equal(receipt.next.observation.scene.type, 'crystal');
    }
    function facts(decision, source = frame) {
      const { scene } = decision.observation;
      const { autospire: publication } = source;
      assert.equal(source.crystal_context.cell_visibility_source,
        crystalCache ? 'native_mask_border_clipped' : 'fully_revealed_items');
      assert.equal(Object.hasOwn(publication, 'crystal_appearance'), false);
      assert.equal(Object.hasOwn(source.crystal_context, 'appearance_availability'), false);
      assert.equal(Object.hasOwn(scene, 'appearance'), false);
      return { scene, actions: decision.actions.rules.flatMap(rule => rule.legal ?? []) };
    }
    await advance('pay', { operation: 'choose', control: 'submit', selected: [option.ref] }, option.index);
    const first = facts(session.current);
    assert.deepEqual(first.scene.cells[2].item, crystalCache
      ? { state: 'known', value: { kind: 'empty' } } : { state: 'unknown' });
    assert.deepEqual(first.scene.cells[3], { x: 3, y: 0, visibility: 'hidden' });

    await advance('partial-potion', { operation: 'divine', tool: 'small', x: 4, y: 4 }, 96);
    const partial = facts(session.current);
    assert.deepEqual(partial.scene.cells[4 * 11 + 4].item, { state: 'unknown' });

    await advance('center', { operation: 'divine', tool: 'big', x: 5, y: 5 }, 121);
    const revealed = facts(session.current);
    assert.deepEqual(revealed.scene.divinations_remaining, { state: 'known', value: 4 });
    assert.deepEqual(revealed.scene.cells[4 * 11 + 4].item, {
      state: 'known', value: { kind: 'potion', rarity: { state: 'known', value: 'Common' } },
    });
    assert.ok(!revealed.actions.some(action => action.operation === 'divine' && action.x === 5 && action.y === 5));

    const repeated = await send({ cmd: 'set_player' }); // New publication of the unchanged board.
    assert.notEqual(repeated.autospire.revision, frame.autospire.revision);
    assert.deepEqual(facts(open('native-crystal-repeat', repeated).current, repeated), revealed);
    return [first, partial, revealed];
  }, { seed: 'public-observation-check', ascension: 7, crystalCache });
}

if (only === undefined || only === 'crystal') {
  const cachePath = process.env.AUTOSPIRE_CRYSTAL_APPEARANCE;
  const caches = cachePath ? ['', resolve(cachePath)] : [''];
  for (const cache of caches) {
    await crystalFixture(cache);
  }
}

console.log('Native CLI session checks passed');
