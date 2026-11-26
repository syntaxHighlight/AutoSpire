import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const absent = { state: 'not_provided' };
const known = value => ({ state: 'known', value });

function frame(warning, enabled = true) {
  const state = {
    type: 'decision', decision: 'event_choice',
    player: { hp: 1, max_hp: 80, block: 0, gold: 0, max_potion_count: 3, deck: [] },
    context: { act: 1, floor: 2, ascension: 0, room_type: 'Event' },
  };
  const page = { event_id: 'EVENT.TEST', page_key: 'TEST.pages.INITIAL.description' };
  const flag = warning === undefined ? {} : { lethal_warning: warning };
  const row = { ...page, ...flag, ref: 'option', index: 0, option_key: 'DANGER', enabled,
    action: 'choose_option', argument: 'option_index', title: 'Danger' };
  const choices = [row, { ...page, ref: 'other', index: 1, option_key: 'OTHER', enabled: true,
    action: 'choose_option', argument: 'option_index', title: 'Other' }];
  return {
    ...state,
    options: [{ index: 0, text_key: 'DANGER', is_locked: !enabled, ...flag }, { index: 1, text_key: 'OTHER' }],
    autospire: { schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
      revision: 'event', character: 'CHARACTER.IRONCLAD', cards: [], enemies: null, effects: [],
      relics: [], potions: [], map: [], event_page: page, choices,
      legal_actions: choices.filter(option => option.enabled).map(option => ({
        parameters: [{ role: 'choice', ref: option.ref }],
        command: { cmd: 'action', action: 'choose_option', args: { option_index: option.index } },
      })) },
  };
}

function observe(raw) {
  const decision = readCliDecision(raw);
  const binding = bindCliActions(decision);
  return { observation: projectCliObservation(decision, binding), actions: binding.actions };
}

function atEvent(raw, key) {
  const [event, pages, page] = key.split('.');
  const context = { event_id: 'EVENT.' + event, page_key: [event, pages, page, 'description'].join('.') };
  Object.assign(raw.autospire.event_page, context);
  for (const option of raw.autospire.choices) Object.assign(option, context);
  raw.autospire.choices[0].option_key = key;
  raw.options[0].text_key = key;
  return raw.autospire.choices[0];
}

function stat(field_key, namespace = 'sts2.localization.option', text) {
  return { source_ref: 'option', field_key, namespace, native_type: text ? 'System.String' : 'IntVar',
    scope: text ? 'instance' : 'instance_base', availability: text ? 'not_applicable' : 'known',
    value: text ? null : '3', ...(text && { metadata: { value_kind: 'text', text_value: text } }) };
}

function roundTrip(result) {
  const id = 'a'.repeat(64);
  const snapshot = { schema: 'scene-action-v2', decision: { run_id: 'event', revision: 0 },
    publication_id: id, catalog_id: id, ...result };
  const store = createSharedAssetStore();
  const saved = store.writeSnapshot(snapshot);
  const restored = store.readSnapshot(JSON.parse(JSON.stringify(saved.snapshot)));
  assert.deepEqual(restored, snapshot);
  return restored;
}

test('the current native lethal warning survives storage without changing the legal action', () => {
  const warned = observe(frame(true));
  const safe = observe(frame(false));
  const legacy = observe(frame(undefined));
  assert.deepEqual(warned.observation.scene.options.value[0].lethal_warning, known(true));
  assert.deepEqual(safe.observation.scene.options.value[0].lethal_warning, known(false));
  assert.deepEqual(legacy.observation.scene.options.value[0].lethal_warning, absent);
  assert.deepEqual(warned.actions, safe.actions);
  assert.deepEqual(warned.actions, legacy.actions);
  const locked = observe(frame(false, false)).observation.scene.options.value[0];
  assert.deepEqual(locked.enabled, known(false));
  assert.deepEqual(locked.lethal_warning, known(false));
  roundTrip(warned);
  roundTrip(safe);
  roundTrip(legacy);
});

test('a native event warning cannot be malformed, locked or inconsistent with the displayed option', () => {
  for (const invalid of [null, 1, 'false']) assert.throws(() => observe(frame(invalid)), /button warning/);
  assert.throws(() => observe(frame(true, false)), /button warning/);
  const bad = frame(true);
  bad.options[0].lethal_warning = false;
  assert.throws(() => observe(bad), /conflicting native event button warning/);
  delete bad.autospire.choices[0].lethal_warning;
  assert.throws(() => observe(bad), /conflicting native event button warning/);
});

test('conditional Ancient arguments stay private while independent displayed values survive storage', () => {
  for (const [key, hidden] of [
    ['OROBAS.pages.INITIAL.options.ARCHAIC_TOOTH', ['StarterCard', 'AncientCard']],
    ['OROBAS.pages.INITIAL.options.TOUCH_OF_OROBAS', ['StarterRelic', 'UpgradedRelic']],
    ['DARV.pages.INITIAL.options.DUSTY_TOME', ['AncientCard']],
    ['PAEL.pages.INITIAL.options.PAELS_TOOTH', ['CardTitles']],
  ]) {
    const raw = frame(undefined);
    const option = atEvent(raw, key);
    option.description = 'The actual native outcome on the current button.';
    option.stats = [...hidden.map(field => stat(field)), stat('Cost'), stat(hidden[0], 'sts2.localization.page')];
    const observed = observe(raw);
    const expected = observed.observation.scene.options.value[0].parameters.instance_base.value;
    assert.deepEqual(expected.map(p => p.native_name).sort(), ['Cost', hidden[0]].sort());
    assert.ok(expected.some(p => p.producer === 'sts2.localization.page'));
    roundTrip(observed);
  }
});

test('localized option text keeps public wording and withholds unresolved keys', () => {
  const raw = frame(false);
  const option = atEvent(raw, 'THE_FUTURE_OF_POTIONS.pages.INITIAL.options.POTION');
  option.title = 'Insert a potion';
  option.description = 'Gain a CARD_TYPE.SKILL card.';
  option.stats = [stat('Rarity', 'sts2.localization.option_title', 'Common'),
    stat('Type', 'sts2.localization.option', 'CARD_TYPE.SKILL')];
  const result = observe(raw);
  const find = o => o.inspections.value.find(row => row.subject.key === option.ref);
  const current = result.observation;
  assert.deepEqual(find(current).content.value.description, absent);
  assert.equal(find(current).content.value.title.value[0].text, option.title);
  const params = current.scene.options.value[0].parameters.instance.value;
  assert.equal(params.length, 1);
  assert.equal(params[0].value.value, 'Common');
  option.description = 'Gain a Skill card.';
  option.stats[1].metadata.text_value = 'Skill';
  const corrected = observe(raw);
  assert.equal(find(corrected.observation).content.value.description.value[0].text, option.description);
  assert.deepEqual(corrected.observation.scene.options.value[0].parameters.instance.value.map(row => row.value.value),
    ['Skill', 'Common']);
  roundTrip(corrected);
  roundTrip(result);
});

const captured = process.env.AUTOSPIRE_EVENT_OPTION_FIXTURES;
test('native damage threshold, current potion choices and locked Wongo options survive cold storage',
  { skip: !captured }, () => {
    const read = name => parseObservationFixture(readFileSync(join(captured, name + '.json'), 'utf8'));
    const legacy = read('baseline');
    assert.deepEqual(observe(legacy.threshold).observation.scene.options.value[0].lethal_warning, absent);
    const previous = observe(legacy.future).observation;
    const firstRef = previous.scene.options.value[0].key;
    const oldFace = previous.inspections.value.find(detail => detail.subject.key === firstRef).content.value;
    assert.deepEqual(oldFace.title, absent);
    assert.deepEqual(oldFace.description, absent);
    for (const name of ['corrected-default', 'corrected-policy-zh']) {
      const frames = read(name);
      for (const [phase, lethal] of [['damage', false], ['threshold', true]]) {
        const projected = observe(frames[phase]);
        const first = projected.observation.scene.options.value[0];
        assert.deepEqual(first.lethal_warning, known(lethal));
        assert.deepEqual(first.enabled, known(true));
        assert.ok(frames[phase].autospire.legal_actions.some(route => route.command.action === 'choose_option'
          && route.command.args.option_index === 0 && route.parameters[0].ref === first.key));
        roundTrip(projected);
      }
      const potion = observe(frames.future);
      const opts = potion.observation.scene.options.value;
      assert.equal(opts.length, 2);
      for (const option of opts) {
        const face = potion.observation.inspections.value.find(row => row.subject.key === option.key).content.value;
        assert.equal(face.title.state, 'known');
        assert.equal(face.description.state, 'known');
        assert.deepEqual(option.lethal_warning, known(false));
      }
      assert.deepEqual(observe(frames.futureCached), potion);
      roundTrip(potion);
      const shop = observe(frames.wongo);
      const locked = shop.observation.scene.options.value.filter(option => !option.enabled.value);
      assert.ok(locked.length > 0);
      for (const option of locked) assert.deepEqual(option.lethal_warning, known(false));
      roundTrip(shop);
    }
  });
