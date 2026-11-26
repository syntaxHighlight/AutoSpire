import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const block = 'POTION.BLOCK_POTION';
const cunning = 'POTION.CUNNING_POTION';
const fire = 'POTION.FIRE_POTION';
const nativeGame = '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4';
const absent = { state: 'not_provided' };
const text = value => value.value?.map(part => part.text).join('');
const detachedShiv = { kind: 'CARD.SHIV', card_type: 'Attack', rarity: 'Token', target_type: 'AnyEnemy',
  upgrade: 1, cost: 0, cost_kind: 'fixed', star_cost: null, star_cost_kind: 'not_applicable',
  keywords: [], replay_count: 0, name: 'Shiv+', description: 'Deal 6 damage.' };

function fixture(omitShelfText, { affordable = false, full = false } = {}) {
  const state = { type: 'decision', decision: 'shop', context: { act: 1, floor: 1, ascension: 0, room_type: 'Shop' },
    player: { hp: 70, max_hp: 80, block: 0, gold: affordable ? 600 : 0, max_potion_count: 3, deck: [] } };
  const enabled = affordable && !full;
  const definitions = [block, block, cunning];
  const names = ['Block Potion', 'Block Potion', 'Cunning Potion'];
  const descriptions = ['Gain 13 Block.', 'Gain 37 Block.', 'Add upgraded Shivs to your Hand.'];
  const choices = definitions.map((definition, index) => ({
    index, ref: `potion-offer-${index}`, kind: definition, action: 'buy_potion', argument: 'potion_index',
    enabled, price: 100, offer_kind: 'potion', definition_id: definition,
  }));
  const legal_actions = choices.filter(row => row.enabled).map(row => ({
    parameters: [{ role: 'shop_entry', ref: row.ref }],
    command: { cmd: 'action', action: 'buy_potion', args: { potion_index: row.index } },
  }));
  choices.push({ ref: 'exit', kind: 'leave_room', index: 0, action: 'leave_room', argument: null, enabled: true });
  legal_actions.push({ parameters: [{ role: 'choice', ref: 'exit' }],
    command: { cmd: 'action', action: 'leave_room', args: {} } });
  const potions = definitions.map((_, index) => ({ index, is_stocked: true, cost: 100,
    ...(!omitShelfText && { name: names[index], description: 'Shelf text' }) }));
  potions.push({ index: 3, is_stocked: false });
  const held = full ? [0, 1, 2].map(index => ({ index, slot: index, ref: `held-${index}`, kind: block })) : [];
  const raw = { ...state, potions,
    autospire: { schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
      revision: 'current-shop', character: 'CHARACTER.IRONCLAD', cards: [], enemies: null, effects: [],
      relics: [], potions: held, choices, legal_actions } };
  const tips = definitions.map((model_id, index) => ({ complete: true,
    items: [{ kind: 'potion', model_id, title: names[index], description: descriptions[index] },
      ...(index === 2 ? [{ kind: 'card', card: structuredClone(detachedShiv) }] : [])] }));
  return { raw, choices, tips };
}

function observe(raw) {
  const decision = readCliDecision(raw);
  const binding = bindCliActions(decision);
  return { decision, binding, observation: projectCliObservation(decision, binding) };
}

function coldHistory({ binding, observation }) {
  const snapshot = { schema: 'scene-action-v2', decision: { run_id: 'shop-potion-inspection', revision: 0 },
    publication_id: 'a'.repeat(64), catalog_id: 'b'.repeat(64), actions: binding.actions, observation };
  const stored = JSON.parse(JSON.stringify(createSharedAssetStore().writeSnapshot(snapshot)));
  const assets = new Map(stored.assets.map(asset => [asset.id, asset]));
  const restored = createSharedAssetStore({ readAsset: id => assets.get(id) }).readSnapshot(stored.snapshot);
  assert.deepEqual(restored, snapshot);
  return createCliHistory(restored);
}

function coldPolicy(result) {
  const input = coldHistory(result).policyInputSource();
  assert.ok(input, 'expected a model-eligible shop observation');
  assert.deepEqual(input.actions, result.binding.actions);
  return input.observation;
}

const potionTips = observation => (observation.inspections.value ?? []).filter(row => row.source === 'potion_shop_hover');
const buy = row => ({ operation: 'buy', shop_entry: row.ref });

function attach({ choices, tips }) {
  tips.forEach((batch, index) => { choices[index].potion_hover_tips = batch; });
}

test('current potion shelf lookups preserve distinct instances and purchase legality after cold storage', () => {
  for (const options of [{}, { affordable: true, full: true }, { affordable: true }]) {
    const setup = fixture(false, options);
    const { raw, choices } = setup;
    const legacy = observe(raw);
    assert.deepEqual(potionTips(legacy.observation), []);
    attach(setup);
    const result = observe(raw);
    assert.deepEqual(result.binding.actions, legacy.binding.actions);
    assert.deepEqual(result.observation.scene.entries, legacy.observation.scene.entries);
    assert.deepEqual(result.observation.card_refs, legacy.observation.card_refs);
    const reads = potionTips(coldPolicy(result));
    assert.deepEqual(reads.map(row => row.subject.key), choices.slice(0, 3).map(row => row.ref));
    assert.ok(reads.every(row => row.complete));
    assert.deepEqual(reads.map(row => text(row.tips[0].content.value.description)),
      ['Gain 13 Block.', 'Gain 37 Block.', 'Add upgraded Shivs to your Hand.']);
    assert.deepEqual(reads[2].tips.map(row => row.kind), ['potion', 'card']);
    assert.equal(reads[2].tips[1].card.definition.value, 'CARD.SHIV');
    assert.equal(reads[2].tips[1].card.upgrade.value, 1);
    for (const row of choices.slice(0, 3)) {
      assert.deepEqual(result.binding.route(buy(row), result.decision.revision), row.enabled
        ? { cmd: 'action', action: 'buy_potion', args: { potion_index: row.index } } : null);
      assert.equal(result.binding.route(buy(row), 'other-shop-revision'), null);
    }
  }
});

test('only available native tooltip fragments survive incomplete localization', () => {
  const setup = fixture(true);
  attach(setup);
  const batch = setup.tips[2];
  batch.complete = false;
  delete batch.items[0].description;
  batch.items.push({ kind: 'text', title: 'Energy' });
  const reads = potionTips(coldPolicy(observe(setup.raw)));
  assert.equal(reads[2].complete, false);
  assert.deepEqual(reads[2].tips[0].content.value.description, absent);
  assert.equal(reads[2].tips[1].card.upgrade.value, 1);
  assert.deepEqual(reads[2].tips[2].content.value.description, absent);
  batch.complete = true;
  assert.throws(() => observe(setup.raw), /native .*tip/);
});

test('selling the bottle retires its public hover and purchase key on the subsequent revision', () => {
  const setup = fixture(false, { affordable: true });
  attach(setup);
  const sold = setup.choices.shift();
  setup.raw.autospire.legal_actions.shift();
  setup.raw.autospire.revision = 'sold-shop';
  setup.raw.potions[0] = { index: 0, is_stocked: false };
  const result = observe(setup.raw);
  assert.deepEqual(result.observation.scene.slots.potions.value[0], { ordinal: 0, stocked: false });
  assert.deepEqual(potionTips(coldPolicy(result)).map(row => row.subject.key), setup.choices.slice(0, 2).map(row => row.ref));
  assert.equal(result.binding.route(buy(sold), result.decision.revision), null);
});

test('a legacy disabled removal withholds unverified terms while explicit usage distinguishes available from spent', () => {
  const { raw, choices } = fixture(false);
  const card_argument = { candidates: [], minimum: 1, maximum: 1, allow_repeated: false, order: 'unordered' };
  const service = { ref: 'remove', kind: 'remove_card', action: 'remove_card', argument: null,
    index: 0, enabled: false, price: 60, offer_kind: 'service', card_argument };
  choices.splice(-1, 0, service);
  raw.card_removal_cost = 60;
  const entry = result => coldPolicy(result).scene.entries.value.find(row => row.key === service.ref);
  const legacy = observe(raw);
  assert.equal(entry(legacy).used, undefined);
  assert.deepEqual(entry(legacy).price, absent);
  assert.equal(entry(legacy).card_argument, undefined);
  assert.equal(service.price, 60);
  assert.equal(service.card_argument, card_argument);

  service.used = false;
  const unspent = observe(raw);
  assert.deepEqual(unspent.binding.actions, legacy.binding.actions);
  assert.deepEqual(entry(unspent).used, { state: 'known', value: false });
  assert.deepEqual(entry(unspent).price, { state: 'known', value: 60 });
  assert.deepEqual(entry(unspent).card_argument, { ...card_argument, previews: { state: 'not_applicable' } });
  assert.equal(unspent.binding.route(buy(service), unspent.decision.revision), null);

  service.used = true;
  service.price = null;
  delete service.card_argument;
  assert.throws(() => observe(raw), /shop removal price disagrees/);
  raw.card_removal_cost = null;
  const spent = observe(raw);
  assert.deepEqual(spent.binding.actions, legacy.binding.actions);
  const removal = entry(spent);
  assert.deepEqual(removal.enabled, { state: 'known', value: false });
  assert.deepEqual(removal.used, { state: 'known', value: true });
  assert.deepEqual(removal.price, { state: 'not_applicable' });
  assert.equal(removal.card_argument, undefined);
  assert.equal(spent.binding.route(buy(service), spent.decision.revision), null);

  service.card_argument = card_argument;
  assert.throws(() => observe(raw), /invalid native shop removal service status/);
  delete service.card_argument;
  service.enabled = true;
  assert.throws(() => observe(raw), /invalid native shop removal service status/);
  service.enabled = false;
  choices[0].used = true;
  assert.throws(() => observe(raw), /invalid native shop removal service status/);
});

test('wrong shop subjects, sale, recovery and presentation mirrors cannot supply potion inspections', () => {
  for (const invalid of [
    ({ choices, tips }) => { choices[0].potion_hover_tips = tips[2]; },
    ({ tips }) => { tips[1].items[0].model_id = cunning; },
    ({ tips }) => { tips[0].items.push(tips[0].items[0]); },
    ({ tips }) => { tips[2].items[1].card.ref = 'private-card'; },
    ({ tips }) => { tips[0].cached_revision = 'another-revision'; },
    ({ tips }) => { tips[0].offer_ref = 'someone-elses-offer'; },
    ({ choices, tips }) => { choices.at(-1).potion_hover_tips = tips[0]; },
    ({ raw }) => { raw.potions[0].is_stocked = false; },
    ({ raw }) => { delete raw.potions; },
    ({ raw }) => { raw.context.room_type = 'Event'; },
    ({ raw }) => { raw.recovered_from = 'buy_potion'; },
  ]) {
    const setup = fixture(false);
    attach(setup);
    invalid(setup);
    assert.throws(() => observe(setup.raw), /native .*tip|potion .*hover|slot stock/);
  }
  for (const mirror of [
    ({ raw, tips }) => { raw.potions[0].potion_hover_tips = tips[0]; },
    ({ raw, choices, tips }) => { raw.choices = [{ ...choices[0], potion_hover_tips: tips[0] }]; },
    ({ raw, choices, tips }) => {
      raw.choices = [{ ...choices[0], potion_hover_tips: tips[0] }];
      raw.choices = raw.choices;
    },
    ({ raw, tips }) => { raw.potion_hover_tips = tips[0]; },
  ]) {
    const setup = fixture(false);
    mirror(setup);
    assert.throws(() => observe(setup.raw), /potion .*hover/);
  }
  const rerouted = fixture(false, { affordable: true });
  attach(rerouted);
  rerouted.choices[0].ref = 'different-potion-offer';
  assert.throws(() => observe(rerouted.raw), /action binding/);
});

const capturePath = process.env.AUTOSPIRE_SHOP_POTION_HOVER_FIXTURE;
test('native shop captures retain the current offered faces until sale',
  { skip: !capturePath }, () => {
    const capture = parseObservationFixture(readFileSync(capturePath, 'utf8'));
    assert.equal(capture.runtime_identity.game.sha256, nativeGame);
    for (const mode of ['ordinary', 'compact']) {
      function read(raw) {
        const legacy = structuredClone(raw);
        for (const row of legacy.autospire.choices ?? []) delete row.potion_hover_tips;
        const result = observe(raw);
        assert.deepEqual(result.binding.actions, observe(legacy).binding.actions);
        return { ...result, reads: potionTips(coldPolicy(result)),
          offers: raw.autospire.choices.filter(row => row.offer_kind === 'potion') };
      }
      const initial = read(capture.initial[mode]);
      assert.equal(initial.offers.length, 3);
      assert.deepEqual(initial.reads.map(row => row.subject.key), initial.offers.map(row => row.ref));
      for (const unavailable of ['poor', 'full']) {
        const { offers, reads, binding, decision } = read(capture[unavailable][mode]);
        assert.deepEqual(offers.map(row => row.definition_id), [fire, fire, cunning]);
        assert.ok(offers.every(row => row.enabled === false && binding.route(buy(row), decision.revision) === null));
        assert.deepEqual(reads.map(row => row.subject.key), offers.map(offer => offer.ref));
        assert.ok(reads.every(row => row.complete));
        assert.deepEqual(reads.slice(0, 2).map(row => text(row.tips[0].content.value.description).match(/\d+/)?.[0]),
          ['13', '37']);
        const shiv = reads[2].tips.find(tip => tip.kind === 'card');
        assert.equal(shiv.card.definition.value, 'CARD.SHIV');
        assert.equal(shiv.card.upgrade.value, 1);
      }
      const firstVisit = read(capture.first_visit[mode]);
      assert.ok(firstVisit.reads.length > 0);
      const partial = read(capture.partial[mode]);
      assert.ok(partial.reads.length > 0);
      const fireTips = partial.reads.filter(row => row.tips[0].definition.value === fire);
      assert.equal(fireTips.length, 2);
      assert.ok(fireTips.every(row => !row.complete && row.tips[0].content.value.title.state === 'not_provided' &&
        row.tips[0].content.value.description.state === 'known'));
      assert.deepEqual(read(capture.recovered[mode]).reads, []);
      // This old Parasol capture still offers removal without proof that it is unused.
      const parasol = coldHistory(observe(capture.parasol[mode]));
      assert.deepEqual(potionTips(parasol.current.observation), []);
      assert.equal(parasol.firstUnverifiedShopRemovalRevision, 0);
      assert.equal(parasol.policyInputSource(), null);
      const { before, command, after } = capture.purchase;
      const previous = read(before[mode]);
      const next = read(after[mode]);
      const sold = previous.offers.find(row => row.index === command.args.potion_index);
      assert.ok(sold && previous.reads.some(row => row.subject.key === sold.ref));
      assert.deepEqual(previous.binding.route(buy(sold), previous.decision.revision), { cmd: 'action', ...command });
      assert.equal(next.binding.route(buy(sold), next.decision.revision), null);
      assert.deepEqual(next.reads.map(row => row.subject.key), previous.reads.map(row => row.subject.key)
        .filter(ref => ref !== sold.ref));
      assert.deepEqual(next.observation.scene.slots.potions.value.find(row => row.ordinal === sold.index),
        { ordinal: sold.index, stocked: false });
      assert.ok(next.observation.player.potions.value.some(row => row.definition.value === fire));
    }
  });

const removalCapturePath = process.env.AUTOSPIRE_SHOP_REMOVAL_USED_FIXTURE;
test('native paid removal retains an unaffordable price and retires the used service after purchase',
  { skip: !removalCapturePath }, () => {
    const capture = parseObservationFixture(readFileSync(removalCapturePath, 'utf8'));
    assert.equal(capture.runtime_identity.game.sha256, nativeGame);
    for (const mode of ['ordinary', 'compact']) {
      const { before, command, after } = capture.removal;
      const read = raw => {
        const result = observe(raw);
        const row = raw.autospire.choices.find(row => row.action === 'remove_card');
        const observation = coldPolicy(result);
        const entry = observation.scene.entries.value.find(item => item.key === row.ref);
        return { row, entry, cardRefs: observation.card_refs, route: result.binding.route(buy(row), result.decision.revision) };
      };
      const unavailable = read(capture.poor[mode]);
      const open = read(before[mode]);
      const spent = read(after[mode]);
      assert.equal(open.row.ref, spent.row.ref);
      for (const { row, entry, cardRefs } of [unavailable, open]) {
        assert.deepEqual(entry.used, { state: 'known', value: false });
        assert.deepEqual(entry.price, { state: 'known', value: 75 });
        assert.ok(entry.card_argument.candidates.length > 0);
        assert.deepEqual(entry.card_argument.candidates, row.card_argument.candidates);
        const exposed = new Set(cardRefs.map(ref => ref.key));
        assert.ok(entry.card_argument.candidates.every(key => exposed.has(key)));
      }
      assert.deepEqual(unavailable.entry.enabled, { state: 'known', value: false });
      assert.equal(unavailable.route, null);
      assert.deepEqual(open.route, { cmd: 'action', action: 'remove_card', args: {} });
      const selected = open.row.card_argument.candidates[Number(command.args.indices)];
      assert.ok(selected && after[mode].autospire.cards.every(card => card.ref !== selected));
      assert.equal(before[mode].player.gold - after[mode].player.gold, 75);
      assert.equal(after[mode].card_removal_cost, null);
      assert.deepEqual(spent.entry.used, { state: 'known', value: true });
      assert.deepEqual(spent.entry.enabled, { state: 'known', value: false });
      assert.deepEqual(spent.entry.price, { state: 'not_applicable' });
      assert.equal(spent.entry.card_argument, undefined);
      assert.equal(spent.route, null);
    }
  });
