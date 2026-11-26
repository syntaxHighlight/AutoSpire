import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const definition = 'RELIC.VAJRA';
const offer = 'relic-offer';
const absent = { state: 'not_provided' };
const key = 'a'.repeat(64);
const text = value => value.value?.map(part => part.text).join('');

function fixture(omitShelfText, inspection) {
  const state = {
    type: 'decision', decision: 'shop',
    player: { hp: 70, max_hp: 80, block: 0, gold: 0, max_potion_count: 3, deck: [] },
    context: { act: 1, floor: 1, ascension: 0, room_type: 'Shop' },
  };
  const relics = [
    { index: 0, is_stocked: false },
    { index: 2, is_stocked: true, cost: 150, ...(!omitShelfText && { name: 'Original shelf title' }),
      ...(inspection && { relic_inspection: { offer_ref: offer, model_id: definition, ...inspection } }) },
  ];
  return {
    ...state,
    relics,
    autospire: {
      schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
      revision: 'relic-inspection-test', character: 'CHARACTER.IRONCLAD',
      cards: [], enemies: null, effects: [], relics: [], potions: [],
      choices: [
        { ref: offer, kind: definition, action: 'buy_relic', argument: 'relic_index',
          index: 2, enabled: false, price: 150, offer_kind: 'relic', definition_id: definition },
        { ref: 'leave', kind: 'leave_room', index: 0, action: 'leave_room', argument: null, enabled: true },
      ],
      legal_actions: [{ parameters: [{ role: 'choice', ref: 'leave' }],
        command: { cmd: 'action', action: 'leave_room', args: {} } }],
    },
  };
}

function observe(frame) {
  const decision = readCliDecision(frame);
  const binding = bindCliActions(decision);
  return { decision, binding, observation: projectCliObservation(decision, binding) };
}

function find(observation, ref) {
  const rows = observation.inspections.value?.filter(row => row.subject.kind === 'object' && row.subject.key === ref) ?? [];
  return {
    shelf: rows.find(row => row.kind === 'detail' && !row.shop_relic),
    modal: rows.find(row => row.kind === 'detail' && row.shop_relic),
    tooltip: rows.find(row => row.kind === 'tooltip' && row.source === 'shop_relic_preview'),
  };
}

test('a locked modal preserves its own status and leaves the original ordinary shelf readable', () => {
  const locked = { visibility: 'locked', title: 'Locked', description: 'Unlock in the Timeline' };
  const { decision, binding, observation } = observe(fixture(false, locked));
  assert.equal(binding.route({ operation: 'buy', shop_entry: offer }, decision.revision), null);
  const { modal, shelf, tooltip } = find(observation, offer);
  assert.deepEqual(modal.shop_relic, { visibility: 'locked' });
  assert.equal(text(modal.content.value.title), 'Locked');
  assert.equal(text(modal.content.value.description), 'Unlock in the Timeline');
  assert.equal(tooltip, undefined);
  assert.equal(shelf && text(shelf.content.value.title), 'Original shelf title');
  assert.equal(find(observe(fixture(false)).observation, offer).modal, undefined);
});

test('an admitted technical rarity and visible tips survive incomplete locale files without losing source', () => {
  const inspection = {
    visibility: 'visible', rarity: 'Common',
    tips: [{ title: 'Strength', description: 'Boosts Attack damage.' }],
  };
  {
    const reads = find(observe(fixture(false, inspection)).observation, offer);
    const { modal, tooltip } = reads;
    assert.deepEqual(modal.content.value.title, absent);
    assert.deepEqual(modal.shop_relic, { visibility: 'visible', rarity: 'Common' });
    assert.equal(text(tooltip.tips[0].content.value.title), 'Strength');
    assert.equal(text(tooltip.tips[0].content.value.description), 'Boosts Attack damage.');
  }
  const empty = observe(fixture(true, { visibility: 'visible', rarity: 'Common', tips: [] })).observation;
  assert.deepEqual(find(empty, offer).tooltip.tips, []);
  const unknown = observe(fixture(true, { visibility: 'visible', rarity: 'Common' })).observation;
  assert.equal(find(unknown, offer).tooltip, undefined);
});

test('forged slot bindings, hidden modal data and nonnative surfaces fail before projection', () => {
  for (const invalid of [
    { offer_ref: 'another-live-slot' }, { model_id: 'RELIC.ANCHOR' }, { visibility: 'visible', rarity: 'Gold' },
    { rarity: 'Common' },
    { visibility: 'undiscovered', tips: [] }, { dynamic_vars: [] },
  ]) {
    assert.throws(() => observe(fixture(true, { visibility: 'locked', ...invalid })), /invalid native shop relic inspection/);
  }
  const sold = fixture(true, { visibility: 'locked' });
  sold.relics[0].relic_inspection = sold.relics[1].relic_inspection;
  assert.throws(() => observe(sold), /outside an occupied native merchant slot/);
  const eventRoom = fixture(true, { visibility: 'locked' });
  eventRoom.context.room_type = 'Event';
  assert.throws(() => observe(eventRoom), /outside an occupied native merchant slot/);
});

test('the native fake inventory admits its current offer and no other event shop', () => {
  const frame = fixture(false, { visibility: 'locked', title: 'Locked' });
  frame.context.room_type = 'Event';
  frame.shop_relic_inspection_source = 'fake_merchant_inventory_v1';
  const current = observe(frame);
  assert.equal(find(current.observation, offer).modal.shop_relic.visibility, 'locked');
  assert.equal(current.binding.route({ operation: 'buy', shop_entry: offer }, current.decision.revision), null);
  for (const change of [
    f => { f.shop_relic_inspection_source = 'other_event_inventory'; },
    f => { f.context.room_type = 'Shop'; },
    f => { f.recovered_from = 'event'; },
    f => { f.relics[1].relic_inspection.offer_ref = 'retired-offer'; },
    f => { f.relics[1].relic_inspection.model_id = 'RELIC.FAKE_ANCHOR'; },
  ]) {
    const changed = structuredClone(frame);
    change(changed);
    assert.throws(() => observe(changed), /invalid native shop relic inspection/);
  }
});

const capture = process.env.AUTOSPIRE_SHOP_RELIC_INSPECTION_FIXTURE;
const fakeCapture = process.env.AUTOSPIRE_FAKE_MERCHANT_RELIC_FIXTURE;
test('six native event merchant offers remain inspectable before purchase and a sale retires just its offer', {
  skip: !fakeCapture,
}, () => {
  const frames = parseObservationFixture(readFileSync(fakeCapture, 'utf8'));
  assert.equal(frames.identity.game.sha256, '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4');
  const reads = [];
  for (const mode of ['ordinary', 'compact']) {
    const store = createSharedAssetStore();
    const read = (stage, revision) => {
      const frame = frames[stage][mode];
      assert.equal(frame.shop_relic_inspection_source, 'fake_merchant_inventory_v1');
      const { decision, binding, observation } = observe(frame);
      const snapshot = { schema: 'scene-action-v2', decision: { run_id: mode, revision },
        catalog_id: key, publication_id: key, observation, actions: binding.actions };
      const archived = JSON.parse(JSON.stringify(store.writeSnapshot(snapshot).snapshot));
      const restored = store.readSnapshot(archived);
      assert.deepEqual(restored, snapshot);
      return { binding, decision, observation: restored.observation };
    };
    const poor = read('poor', 1);
    const before = read('before', 2);
    const after = read('after', 3);
    const offers = frames.before[mode].autospire.choices.filter(row => row.offer_kind === 'relic');
    assert.equal(offers.length, 6);
    const poorOffers = frames.poor[mode].autospire.choices.filter(row => row.offer_kind === 'relic');
    assert.ok(poorOffers.every(row => !row.enabled && find(poor.observation, row.ref).modal.shop_relic.visibility === 'visible'));
    reads.push(offers.map(row => {
      const { modal, tooltip } = find(before.observation, row.ref);
      assert.equal(modal.shop_relic.rarity, 'Event');
      const tips = tooltip.tips.map(tip => text(tip.content.value.title));
      const expected = { 'RELIC.FAKE_ANCHOR': ['格挡'], 'RELIC.FAKE_SNECKO_EYE': ['混乱'],
        'RELIC.FAKE_VENERABLE_TEA_SET': ['能量'] };
      assert.deepEqual(tips, expected[row.definition_id] ?? []);
      return [row.definition_id, row.price, modal.content, modal.shop_relic, tips];
    }));
    const bought = offers.find(row => row.index === frames.command.args.relic_index);
    const action = { operation: 'buy', shop_entry: bought.ref };
    assert.deepEqual(before.binding.route(action, before.decision.revision), frames.command);
    assert.equal(after.observation.player.gold.value, before.observation.player.gold.value - bought.price);
    assert.equal(after.binding.route(action, after.decision.revision), null);
    assert.deepEqual(find(after.observation, bought.ref), { shelf: undefined, modal: undefined, tooltip: undefined });
    const slots = after.observation.scene.slots.relics.value;
    assert.equal(slots.filter(row => row.stocked).length, 5);
    for (const slot of slots.filter(row => row.stocked))
      assert.ok(find(after.observation, slot.entry).modal);
  }
  assert.deepEqual(reads[0], reads[1]);
});

test('native offers expose modal facts with or without shelf labels and retire the sold offer on storage', {
  skip: !capture,
}, () => {
  const frames = parseObservationFixture(readFileSync(capture, 'utf8'));
  const visible = [];
  for (const mode of ['ordinary', 'compact']) {
    const { unaffordable, affordable, sold } = frames[mode];
    const refs = new Map(unaffordable.autospire.choices.filter(row => row.offer_kind === 'relic')
      .map(row => [row.definition_id, row.ref]));
    const warPaint = refs.get('RELIC.WAR_PAINT');
    const jossPaper = refs.get('RELIC.JOSS_PAPER');
    assert.ok(warPaint && jossPaper);
    const store = createSharedAssetStore();
    const read = (frame, revision) => {
      const result = observe(frame);
      const snapshot = {
        schema: 'scene-action-v2', decision: { run_id: mode, revision },
        catalog_id: key, publication_id: key, observation: result.observation, actions: result.binding.actions,
      };
      const stored = store.writeSnapshot(snapshot);
      assert.deepEqual(store.readSnapshot(JSON.parse(JSON.stringify(stored.snapshot))), snapshot);
      return result;
    };
    const before = read(unaffordable, 1);
    const locked = find(before.observation, jossPaper);
    assert.deepEqual(locked.modal.shop_relic, { visibility: 'locked' });
    assert.equal(text(locked.modal.content.value.title), 'Locked');
    assert.equal(locked.shelf && text(locked.shelf.content.value.title), mode === 'ordinary' ? 'Joss Paper' : undefined);
    const warPaintReads = find(before.observation, warPaint);
    const { content, shop_relic } = warPaintReads.modal;
    visible.push({ content, shop_relic });
    assert.deepEqual(shop_relic, { visibility: 'visible', rarity: 'Common' });
    assert.match(text(content.value.description), /Upgrade 2 random Skills/);
    assert.deepEqual(warPaintReads.tooltip.tips, []);
    assert.equal(before.binding.route({ operation: 'buy', shop_entry: warPaint }, before.decision.revision), null);
    const ready = read(affordable, 2);
    assert.deepEqual(ready.binding.route({ operation: 'buy', shop_entry: warPaint }, ready.decision.revision),
      { cmd: 'action', action: 'buy_relic', args: { relic_index: 0 } });
    const after = read(sold, 3);
    assert.deepEqual(after.observation.scene.slots.relics.value[0], { ordinal: 0, stocked: false });
    assert.deepEqual(find(after.observation, warPaint), { shelf: undefined, modal: undefined, tooltip: undefined });
    assert.ok(find(after.observation, jossPaper).modal);
  }
  assert.deepEqual(visible[0], visible[1]);
});
