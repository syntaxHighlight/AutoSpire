import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const known = value => ({ state: 'known', value });
const absent = { state: 'not_provided' };
const card = { kind: 'CARD.STRIKE_IRONCLAD', card_type: 'Attack', rarity: 'Basic', target_type: 'AnyEnemy',
  upgrade: 1, cost_kind: 'fixed', cost: 1, star_cost_kind: 'not_applicable', star_cost: null,
  keywords: [], replay_count: 0, name: 'Strike+', description: 'Deal [gold]9[/gold] damage.' };

function fixture(batch, enabled = true) {
  const state = { type: 'decision', decision: 'event_choice',
    context: { act: 1, floor: 2, ascension: 0, room_type: 'Event' },
    player: { hp: 80, max_hp: 80, block: 0, gold: 0, max_potion_count: 3, deck: [] } };
  const page = { event_id: 'EVENT.TEST', page_key: 'TEST.pages.INITIAL.description' };
  const choices = ['first', 'second'].map((ref, index) => ({ ref, index, ...page, option_key: 'SAME_OPTION',
    title: 'Select', action: 'choose_option', argument: 'option_index', enabled: index === 1 || enabled,
    ...(index === 0 && batch !== undefined && { hover_tips: batch }) }));
  return { ...state,
    options: choices.map(({ index, option_key }) => ({ index, text_key: option_key })),
    autospire: { schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
      revision: 'focus', character: 'CHARACTER.IRONCLAD', cards: [], enemies: null, effects: [], relics: [],
      potions: [], map: [], event_page: page, choices, legal_actions: choices.filter(row => row.enabled).map(row => ({
        parameters: [{ role: 'choice', ref: row.ref }],
        command: { cmd: 'action', action: 'choose_option', args: { option_index: row.index } },
      })) } };
}

function project(frame) {
  const decision = readCliDecision(frame);
  const binding = bindCliActions(decision);
  return { observation: projectCliObservation(decision, binding), actions: binding.actions };
}

function focus(observation, key = 'first') {
  return observation.inspections.value?.find(detail => detail.source === 'event_option_focus' && detail.subject.key === key);
}

function coldPolicy(projection) {
  const id = 'a'.repeat(64);
  const snapshot = { schema: 'scene-action-v2', decision: { run_id: 'focus', revision: 0 },
    publication_id: id, catalog_id: id, ...projection };
  const saved = JSON.parse(JSON.stringify(createSharedAssetStore().writeSnapshot(snapshot)));
  const restored = createSharedAssetStore({ assets: saved.assets }).readSnapshot(saved.snapshot);
  assert.deepEqual(restored, snapshot);
  return createCliHistory(restored).policyInputSource();
}

test('event focus keeps native item order, visible models and actual card faces on the offering option alone', () => {
  const batch = { complete: true, items: [
    { kind: 'text', description: 'A public note' }, { kind: 'card', card },
    { kind: 'relic', model_id: 'RELIC.VAJRA', title: 'Vajra', description: 'Gain Strength.' },
    { kind: 'potion', model_id: 'POTION.FIRE_POTION', title: 'Fire Potion', description: 'Deal damage.' },
  ] };
  {
    const observed = project(fixture(batch));
    assert.deepEqual(observed.actions, project(fixture()).actions);
    const input = coldPolicy(observed);
    const detail = focus(input.observation);
    assert.equal(detail.complete, true);
    assert.deepEqual(detail.tips.map(tip => tip.kind), ['text', 'card', 'relic', 'potion']);
    assert.deepEqual(detail.tips[0].content.value.title, absent);
    assert.deepEqual(detail.tips[1].card.definition, known(card.kind));
    assert.deepEqual(detail.tips[1].card.upgrade, known(1));
    assert.equal(detail.tips[1].card.face.value.value.description.value[1].text, '9');
    assert.deepEqual(detail.tips[2].definition, known('RELIC.VAJRA'));
    assert.deepEqual(detail.tips[3].definition, known('POTION.FIRE_POTION'));
    assert.equal(focus(input.observation, 'second'), undefined);
    assert.deepEqual(input.actions, observed.actions);
  }
});

test('verified empty focus, incomplete descriptions, locked and legacy options remain distinguishable', () => {
  for (const complete of [true, false]) {
    const tip = focus(project(fixture({ complete, items: [] })).observation);
    assert.deepEqual(tip, { kind: 'tooltip', subject: { kind: 'object', key: 'first' },
      source: 'event_option_focus', complete, tips: [] });
  }
  const partial = coldPolicy(project(fixture({ complete: false, items: [
    { kind: 'potion', model_id: 'POTION.FIRE_POTION' }, { kind: 'text', title: 'Known title' },
  ] })));
  assert.deepEqual(focus(partial.observation).tips[0].content.value.description, absent);
  assert.deepEqual(focus(partial.observation).tips[1].content.value.description, absent);
  assert.equal(focus(project(fixture()).observation), undefined);
  assert.equal(focus(project(fixture(undefined, false)).observation), undefined);
});

test('native focus rejects data on a locked option, private refs and guessed model identities', () => {
  assert.throws(() => project(fixture({ complete: true, items: [] }, false)), /native event option focus/);
  for (const item of [
    { kind: 'text', model_id: 'POWER.STRENGTH', description: 'Gain Strength' },
    { kind: 'potion', model_id: 'RELIC.VAJRA', description: 'Gain Strength' },
    { kind: 'text', title: 'Has no complete description' },
    { kind: 'relic', model_id: 'RELIC.VAJRA', description: '{unresolved}' },
    { kind: 'card', card: { ...card, ref: 'secret' } },
    { kind: 'card', card: { ...card, cost: -1 } },
    { kind: 'card', card: { ...card, description: null } },
  ]) assert.throws(() => project(fixture({ complete: true, items: [item] })), /native event option|public card result/);
  const confirmation = fixture({ complete: true, items: [] });
  const page = { event_id: 'EVENT.TRIAL', page_key: 'ABANDON_RUN_CONFIRMATION.header' };
  Object.assign(confirmation.autospire.event_page, page);
  for (const [i, option] of confirmation.autospire.choices.entries())
    Object.assign(option, page, { option_key: ['GENERIC_POPUP.confirm', 'GENERIC_POPUP.cancel'][i] });
  assert.throws(() => project(confirmation), /invalid native event option focus/);
});

const nativeCaptures = process.env.AUTOSPIRE_EVENT_FOCUS_FIXTURES;
test('native event focus stays bound to the real option across both publication modes, storage and model inputs',
  { skip: !nativeCaptures }, () => {
    for (const mode of ['ordinary', 'compact']) {
      const frames = parseObservationFixture(readFileSync(join(nativeCaptures, mode + '.json'), 'utf8'));
      const from = raw => coldPolicy(project(raw)).observation;
      const refs = raw => raw.autospire.choices.map(row => row.ref);
      const future = from(frames.future);
      const potions = refs(frames.future).map(ref => focus(future, ref).tips[0]);
      assert.deepEqual(potions.map(tip => tip.definition.value), ['POTION.FIRE_POTION', 'POTION.FRUIT_JUICE']);
      for (const [index, amount] of ['20', '5'].entries()) {
        assert.equal(potions[index].kind, 'potion');
        assert.ok(potions[index].content.value.description.value.some(part => part.text === amount));
      }
      assert.deepEqual(from(frames.futureCached), future);
      const shop = from(frames.wongo);
      const featured = frames.wongo.autospire.choices.find(row => row.option_key.endsWith('.FEATURED_ITEM'));
      if (mode === 'ordinary') {
        assert.equal(focus(shop, featured.ref).tips[0].definition.value, 'RELIC.WHITE_BEAST_STATUE');
      } else {
        const locked = frames.wongo.autospire.choices.find(row => row.option_key.endsWith('.FEATURED_ITEM_LOCKED'));
        assert.equal(locked.enabled, false);
        assert.equal(focus(shop, locked.ref), undefined);
      }
      const bug = from(frames.bug);
      const squash = frames.bug.autospire.choices.find(row => row.option_key.endsWith('.SQUASH'));
      const mixed = focus(bug, squash.ref);
      assert.deepEqual(mixed.tips.map(tip => tip.kind), ['card', 'text']);
      assert.deepEqual(mixed.tips[0].card.definition, known('CARD.SQUASH'));
      assert.equal(mixed.tips[1].definition, undefined);
      assert.deepEqual(focus(from(frames.tinker), refs(frames.tinker)[0]).tips, []);
      const types = from(frames.types);
      const cards = refs(frames.types).map(ref => focus(types, ref).tips[0].card);
      assert.ok(cards.length > 1 && cards.every(face => face.definition.value === 'CARD.MAD_SCIENCE'));
      assert.ok(new Set(cards.map(face => face.card_type.value)).size > 1);
      const riders = from(frames.rider);
      const faces = refs(frames.rider).map(ref => focus(riders, ref).tips[0].card);
      assert.ok(faces.every(face => face.definition.value === 'CARD.MAD_SCIENCE'));
      assert.notDeepEqual(faces[0].face.value.value.description, faces[1].face.value.value.description);
      const bridge = from(frames.bridge);
      assert.deepEqual(focus(bridge, refs(frames.bridge)[0]).tips[0].card.definition, known('CARD.STRIKE_IRONCLAD'));
      const stone = from(frames.locked);
      const stoneTips = refs(frames.locked).map(ref => focus(stone, ref));
      assert.deepEqual(stoneTips.map(detail => detail.complete), [true, true]);
      assert.deepEqual(stoneTips.map(detail => detail.tips[0].kind), ['potion', 'text']);
      assert.deepEqual(stoneTips[0].tips[0].definition, known('POTION.FIRE_POTION'));
      for (const [index, amount] of ['20', '8'].entries()) {
        const { title, description } = stoneTips[index].tips[0].content.value;
        assert.equal(title.state, 'known');
        assert.ok(description.value.some(part => part.text === amount));
      }
      const cheese = from(frames.cheese);
      const search = frames.cheese.autospire.choices.find(row => row.option_key.endsWith('.SEARCH'));
      const cheeseTips = focus(cheese, search.ref);
      assert.equal(cheeseTips.complete, true);
      assert.deepEqual(cheeseTips.tips[0].definition, known('RELIC.CHOSEN_CHEESE'));
      assert.ok(cheeseTips.tips[0].content.value.description.value.some(part => part.text === '1'));
    }
  });
