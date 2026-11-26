import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import { compileActionCodec } from '../../src/schema/action-codec.mjs';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createCliSession } from '../../src/schema/cli-session.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const fixtureDir = process.env.AUTOSPIRE_PARASOL_SHOP_FIXTURES;
const game = '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4';
const skip = { skip: !fixtureDir };
const read = name => parseObservationFixture(readFileSync(join(fixtureDir, name), 'utf8'));
const json = value => JSON.parse(JSON.stringify(value));
const phase = reply => reply?.decision;
const gold = reply => reply.player.gold;
const removal = reply => reply.autospire.choices.find(row => row.action === 'remove_card');
const deckCount = reply => reply.autospire.cards.filter(row => row.zone === 'deck').length;
const buy = row => ({ operation: 'buy', shop_entry: row.ref });
const leave = { operation: 'leave', scope: 'room' };
const cancel = { operation: 'choose', control: 'cancel' };
const potionTips = observation => (observation.inspections.value ?? []).filter(row => row.source === 'potion_shop_hover');

test('the native pre-fix capture proves a second removal could be purchased after the free removal', skip, () => {
  // The old capture is a diagnostic counterexample. Only repaired snapshots
  // below go through the policy archive.
  const { frames, report } = read('red-duplicate.json');
  assert.equal(report.identity.runtime_identity.game.sha256, game);
  const secondPurchase = frames.findIndex(row => row.command.action === 'remove_card');
  assert.ok(secondPurchase > 0);
  const free = frames[secondPurchase - 1].reply;
  assert.equal(phase(free), 'shop');
  const pending = frames.find(({ reply }) => phase(reply) === 'card_select').reply;
  assert.equal(deckCount(pending) - deckCount(free), 1);
  assert.equal(gold(pending), gold(free));
  const service = removal(free);
  assert.equal(service.enabled, true);
  const decision = readCliDecision(free);
  const binding = bindCliActions(decision);
  assert.deepEqual(binding.route(buy(service), decision.revision), frames[secondPurchase].command);
  const observation = projectCliObservation(decision, binding);
  const active = observation.scene.entries.value.find(row => row.key === service.ref);
  assert.deepEqual(active.price, { state: 'known', value: 60 });
  assert.deepEqual(active.card_argument.candidates, service.card_argument.candidates);
  const diagnostics = createCliHistory({ schema: 'scene-action-v2', decision: { run_id: 'parasol-red', revision: 0 },
    catalog_id: 'a'.repeat(64), publication_id: 'b'.repeat(64), actions: binding.actions, observation });
  assert.equal(diagnostics.current.observation, observation);
  assert.equal(diagnostics.firstUnverifiedShopRemovalRevision, 0);
  assert.equal(diagnostics.firstUnscopedCombatRevision, null);
  assert.equal(diagnostics.policyInputSource(), null);
  assert.equal(phase(frames[secondPurchase].reply), 'card_select');
  const { reply: paid } = frames[secondPurchase + 1];
  assert.equal(phase(paid), 'shop');
  assert.equal(removal(paid).enabled, false);
  assert.equal(gold(free) - gold(paid), 60);
  assert.equal(deckCount(free) - deckCount(paid), 1);
});

function selectionAction(before, command) {
  if (command.action === 'leave_rewards') return { operation: 'leave', scope: 'rewards' };
  assert.equal(command.action, 'select_cards');
  const chosen = command.args.indices.split(',').map(index => before.autospire.prompt.candidates[Number(index)].ref);
  return { operation: 'choose', control: 'submit', selected: chosen };
}

test('the native success step retires the price and picker while the remaining bottles can be inspected', skip, () => {
  const record = read('green-native.json');
  assert.equal(record.identity.game.sha256, game);
  for (const mode of ['standard', 'compact']) {
    const [{ before, after, command }] = record[mode];
    assert.equal(before.autospire.prompt.cancelable, false);
    assert.equal(command.action, 'select_cards');
    assert.equal(gold(after), gold(before));
    assert.equal(deckCount(before) - deckCount(after), 1);
    const raw = removal(after);
    assert.equal(raw.used, true);
    assert.equal(raw.price, null);
    assert.equal(raw.card_argument, undefined);
    const decision = readCliDecision(after);
    const binding = bindCliActions(decision);
    const observation = projectCliObservation(decision, binding);
    const service = observation.scene.entries.value.find(entry => entry.key === raw.ref);
    assert.deepEqual(service.price, { state: 'not_applicable' });
    assert.equal(service.card_argument, undefined);
    assert.equal(binding.route(buy(raw), decision.revision), null);
    const bottles = after.autospire.choices.filter(choice => choice.action === 'buy_potion');
    assert.ok(bottles.length && bottles.every(choice => !choice.enabled));
    assert.deepEqual(potionTips(observation).map(tip => tip.subject.key), bottles.map(choice => choice.ref));
  }
});

test('the fixed Parasol chain commits one free removal and exposes only the remaining shop actions after cold read', skip, async () => {
  for (const file of ['green-ordinary.json', 'green-compact.json']) {
    const { frames, report } = read(file);
    assert.equal(report.identity.runtime_identity.game.sha256, game);
    const first = frames.findIndex(({ reply }) => phase(reply) === 'card_select');
    const last = frames.findIndex(({ reply }, index) => index > first && phase(reply) === 'shop');
    assert.ok(first >= 0 && last > first);
    const initialFrame = frames[first].reply;
    const finalFrame = frames[last].reply;
    assert.equal(initialFrame.autospire.prompt.min_select, 1);
    assert.equal(initialFrame.autospire.prompt.max_select, 1);
    assert.equal(initialFrame.autospire.prompt.cancelable, false);
    const rawRejection = frames.slice(first + 1, last).find(({ command }) =>
      command.action === 'select_cards' && command.args.indices === '');
    assert.equal(rawRejection.reply.type, 'error');
    assert.equal(rawRejection.reply.error_kind, 'rejection');
    const committed = frames.slice(first + 1, last + 1).filter(({ reply }) => reply.type === 'decision');
    assert.ok(committed.length > 0);
    let sent = 0;
    const session = createCliSession({ initialFrame, run_id: file,
      catalog_id: 'a'.repeat(64), publication_id: 'b'.repeat(64),
      profile: { producer_id: report.identity.runtime_identity.headless.sha256 },
      send(command) {
        const actual = committed[sent++];
        assert.deepEqual(command, actual.command);
        return actual.reply;
      } });
    assert.ok(session.current, session.interruption?.detail);
    const pending = compileActionCodec(session.current);
    assert.equal(pending.encode(cancel), null);
    assert.equal(pending.encode(leave), null);
    assert.equal(pending.encode(buy(removal(finalFrame))), null);
    const blocked = await session.submit({ before: session.current.decision, request_id: 'cannot-cancel', action: cancel });
    assert.equal(blocked.receipt.status, 'rejected');
    assert.equal(sent, 0);

    const assets = new Map();
    const writer = createSharedAssetStore({ writeAsset(asset) { assets.set(asset.id, json(asset)); } });
    const reader = createSharedAssetStore({ readAsset: id => assets.get(id) });
    const store = snapshot => writer.writeSnapshot(snapshot).snapshot;
    const history = createCliHistory(reader.readSnapshot(json(store(session.current))));
    assert.deepEqual(potionTips(history.policyInputSource().observation), []);
    let before = initialFrame;
    for (const [index, { command, reply }] of committed.entries()) {
      const executed = await session.submit({ before: session.current.decision, request_id: 'native-' + index,
        action: selectionAction(before, command) });
      assert.equal(executed.receipt.status, 'advanced', executed.receipt.reason?.detail);
      const archived = json({ submission: executed.submission,
        receipt: { ...executed.receipt, next: store(executed.receipt.next) } });
      archived.receipt.next = reader.readSnapshot(archived.receipt.next);
      assert.equal(history.apply(archived), 'committed');
      before = reply;
    }
    assert.equal(sent, committed.length);
    assert.equal(gold(finalFrame), gold(initialFrame));
    assert.equal(deckCount(initialFrame) - deckCount(finalFrame), 1);

    const raw = readCliDecision(finalFrame);
    const binding = bindCliActions(raw);
    const service = removal(finalFrame);
    assert.equal(service.enabled, false);
    assert.ok(!binding.scene.entries?.value.some(entry => entry.key === service.ref && entry.card_argument));
    assert.equal(binding.route(buy(service), raw.revision), null);
    assert.deepEqual(binding.route(leave, raw.revision), { cmd: 'action', action: 'leave_room', args: {} });
    const codec = compileActionCodec(history.current);
    assert.equal(codec.encode(buy(service)), null);
    assert.ok(codec.encode(leave));
    const { observation } = history.policyInputSource();
    const serviceEntry = observation.scene.entries.value.find(row => row.key === service.ref);
    assert.deepEqual(serviceEntry.enabled, { state: 'known', value: false });
    if (Object.hasOwn(service, 'used')) {
      assert.equal(service.used, true);
      assert.deepEqual(serviceEntry.used, { state: 'known', value: true });
      assert.deepEqual(serviceEntry.price, { state: 'not_applicable' });
      assert.equal(serviceEntry.card_argument, undefined);
    } else {
      assert.equal(serviceEntry.used, undefined);
      assert.ok(service.price > 0 && service.card_argument.candidates.length > 0, 'legacy wire still contains the old terms');
      assert.deepEqual(serviceEntry.price, { state: 'not_provided' });
      assert.equal(serviceEntry.card_argument, undefined);
      const oldCandidates = new Set(service.card_argument.candidates);
      assert.ok(observation.card_refs.every(ref => !oldCandidates.has(ref.key)));

    }
    const offers = raw.publication.choices.filter(row => row.action === 'buy_potion');
    assert.ok(offers.length > 0);
    const displayed = potionTips(observation);
    assert.deepEqual(displayed.map(row => [row.subject.key, row.tips[0].definition.value]),
      offers.map(row => [row.ref, row.definition_id]));
    assert.ok(displayed.every(row => row.complete && row.tips[0].content.value.title.state === 'known' &&
      row.tips[0].content.value.description.state === 'known'));
    for (const row of offers) {
      assert.equal(Boolean(codec.encode(buy(row))), row.enabled);
      assert.deepEqual(binding.route(buy(row), raw.revision), row.enabled
        ? { cmd: 'action', action: 'buy_potion', args: { potion_index: row.index } } : null);
    }
    const cached = frames.slice(last + 1).find(({ command }) => command.cmd === 'get_state');
    const { execution_progress, disclosures, ...decisionFrame } = finalFrame;
    assert.deepEqual(cached.reply, decisionFrame);
    const denied = frames.slice(last + 1).find(({ command }) => command.action === 'remove_card');
    assert.equal(denied.reply.type, 'error');
    assert.equal(denied.reply.error_kind, 'rejection');
    const afterDenied = frames.slice(frames.indexOf(denied) + 1).find(({ command }) => command.cmd === 'get_state');
    assert.deepEqual(afterDenied.reply, decisionFrame);
    const past = [...history.view()];
    assert.equal(past.length, committed.length);
    assert.ok(past.every(entry => potionTips(entry.observation).length === 0));
  }
});
