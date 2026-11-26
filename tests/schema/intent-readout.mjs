import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const known = value => ({ state: 'known', value });
const notApplicable = { state: 'not_applicable' };
const notProvided = { state: 'not_provided' };

function observation(enemies, { mirror, phase = 'combat_play', recovered = false } = {}) {
  const state = {
    type: 'decision', decision: phase, round: 1, energy: 3, max_energy: 3,
    player: { hp: 80, max_hp: 80, gold: 99, deck: [] },
    context: { act: 1, floor: 1, ascension: 0, room_type: 'Monster' },
    ...(mirror === undefined ? {} : { enemies: mirror }),
  };
  const combat = phase === 'combat_play';
  const decision = readCliDecision({ ...state,
    ...(recovered && { recovered_from: 'diagnostic' }), autospire: {
    schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2', revision: 'intents',
    character: 'CHARACTER.IRONCLAD', cards: [], effects: [], relics: [], potions: [], map: [],
    enemies, choices: combat ? [] : [{ ref: 'heal', enabled: true, action: 'choose_option', argument: 'option_index', kind: 'HEAL', index: 0 }],
    legal_actions: combat ? [{ parameters: [], command: { cmd: 'action', action: 'end_turn', args: {} } }]
      : [{ parameters: [{ role: 'choice', ref: 'heal' }],
          command: { cmd: 'action', action: 'choose_option', args: { option_index: 0 } } }],
  } });
  return projectCliObservation(decision, bindCliActions(decision));
}

function enemy(ref, index, intents) {
  return { ref, index, kind: 'MONSTER.GAS_BOMB', hp_visibility: 'numbers', hp: 7, max_hp: 7, intents };
}

function readIntents(intents) {
  return observation([enemy('enemy', 0, intents)]).scene.battle.value.enemies.value[0].intents.value;
}

test('legacy strong debuff and ordinary debuff have the same public intent', () => {
  const [strong, ordinary] = readIntents([{ type: 'DebuffStrong' }, { type: 'Debuff' }]);
  assert.deepEqual(strong, ordinary);
  assert.deepEqual(ordinary.kind, known('Debuff'));
  assert.deepEqual(ordinary.damage, notApplicable);
});

test('Death Blow keeps its distinct icon semantics and visible damage', () => {
  const [deathBlow, normalRepeat, status, unknown] = readIntents([
    { type: 'DeathBlow', damage: 8 },
    { type: 'Attack', damage: 3, hits: 2, total_damage: 6 },
    { type: 'StatusCard', card_count: 2 },
    { type: 'Unknown' },
  ]);
  assert.deepEqual(deathBlow, {
    kind: known('DeathBlow'), damage: known(8), hits: known(1),
    total_damage: notProvided, status_card_count: notApplicable,
  });
  assert.deepEqual(normalRepeat, {
    kind: known('Attack'), damage: known(3), hits: known(2),
    total_damage: known(6), status_card_count: notApplicable,
  });
  assert.deepEqual(status.status_card_count, known(2));
  assert.deepEqual(unknown.kind, known('Unknown'));
  assert.deepEqual(unknown.damage, notApplicable);
  assert.deepEqual(readIntents([{ type: 'DeathBlow' }])[0].damage, notProvided);
});

const visible = (title, description) => ({ state: 'visible', title, description });
const inspections = observation => (observation.inspections.value ?? []).filter(row => row.source === 'intent_hover');

function cold(observation) {
  const snapshot = { schema: 'scene-action-v2', decision: { run_id: 'intents', revision: 0 }, observation, actions: {} };
  const stored = createSharedAssetStore().writeSnapshot(snapshot);
  return createSharedAssetStore({ assets: structuredClone(stored.assets) }).readSnapshot(structuredClone(stored.snapshot)).observation;
}

test('each native intent icon retains its own hover, including zero, a known empty tip and omitted evidence', () => {
  const first = enemy('first', 0, [
    { type: 'Attack', damage: 0, hover_tip: visible('Attack', 'Deal [red]0[/red] damage.') },
    { type: 'Attack', damage: 4, hits: 3, hover_tip: visible('Multiattack', 'Deal 4 damage three times.') },
    { type: 'Hidden', hover_tip: { state: 'none' } },
    { type: 'Buff' }, { type: 'Hidden' },
  ]);
  const second = enemy('second', 1, [
    { type: 'Unknown', hover_tip: visible('Unknown intent', 'Its next move is unknown.') },
    { type: 'Attack', damage: 9, hover_tip: visible('Attack', 'Deal 9 damage.') },
  ]);
  const enemies = [first, second];
  const mirror = enemies.map(({ index, intents }) => ({ index, intents: structuredClone(intents) }));
  const legacyNumbers = mirror.map(row => ({ ...row, intents: row.intents.map(({ hover_tip, ...numbers }) => numbers) }));
  const standard = observation(enemies, { mirror });
  const current = observation(enemies, { mirror: legacyNumbers });
  for (const seen of [standard, current, cold(standard), cold(current)]) {
    const found = inspections(seen);
    assert.deepEqual(found.map(r => [r.subject.enemy, r.subject.index, r.tips.length]), [
      ['first', 0, 1], ['first', 1, 1], ['first', 2, 0], ['second', 0, 1], ['second', 1, 1],
    ]);
    assert.ok(found.every(r => r.kind === 'tooltip' && r.subject.kind === 'intent'));
    const texts = found.flatMap(r => r.tips.map(t => t.content.value));
    assert.deepEqual(texts.map(f => f.title.value[0].text), ['Attack', 'Multiattack', 'Unknown intent', 'Attack']);
    assert.deepEqual(texts[0].description.value[1], { kind: 'text', text: '0', emphasis: 'negative' });
    assert.equal(texts[3].description.value[0].text, 'Deal 9 damage.');
    assert.deepEqual(seen.scene.battle.value.enemies.value[0].intents.value[0].damage, known(0));
  }
  assert.deepEqual(inspections(observation([enemy('legacy', 0, [{ type: 'Hidden' }, { type: 'Unknown' },
    { type: 'Attack', damage: 9 }])])), []);
});

test('unbound, concealed, malformed and compatibility-only intent text cannot become a public inspection', () => {
  const shown = { type: 'Attack', damage: 1, hover_tip: visible('Attack', 'Deal 1 damage.') };
  const rows = [enemy('one', 0, [shown])];
  for (const changed of [
    { ...shown, type: 'Hidden' }, { type: 'Attack', hover_tip: { state: 'none' } },
    { type: 'Hidden', hover_tip: { state: 'none', title: 'Hidden future' } },
    { ...shown, hover_tip: visible('Attack', '{PrivateDamage}') },
    { ...shown, hover_tip: { ...shown.hover_tip, internal: 9 } },
  ]) assert.throws(() => observation([enemy('one', 0, [changed])]), /native intent hover/);
  assert.throws(() => observation(rows, { phase: 'rest_site' }), /unbound native intent hover/);
  assert.throws(() => observation(rows, { recovered: true }), /unbound native intent hover/);
  assert.throws(() => observation([enemy('one', 0, []), enemy('one', 1, [shown])]), /duplicate native enemy/);
  assert.throws(() => observation([enemy('one', 4, [shown])]), /unbound native intent hover/);
  const stale = observation(rows, { mirror: [{ index: 0, intents: [{ ...shown, hover_tip: visible('Another', 'Wrong enemy.') }] }] });
  assert.equal(inspections(stale)[0].tips[0].content.value.title.value[0].text, 'Attack');
  const mirrorOnly = observation([enemy('one', 0, [{ type: 'Attack', damage: 1 }])], {
    mirror: [{ index: 0, intents: [shown] }],
  });
  assert.deepEqual(inspections(mirrorOnly), []);
  assert.deepEqual(inspections(observation([enemy('one', 0, null)], { mirror: [{ index: 0, intents: [shown] }] })), []);
});

const nativeDirectory = process.env.AUTOSPIRE_INTENT_HOVER_DIR;
test('native English and Chinese combat frames preserve each rendered intent face through cold storage', { skip: !nativeDirectory }, () => {
  for (const mode of ['ordinary', 'compact']) {
    const capture = parseObservationFixture(readFileSync(nativeDirectory + '/' + mode + '.json', 'utf8'));
    for (const name of ['shr', 'merc', 'knight', 'fog', 'gas']) {
      const d = readCliDecision(capture[name]);

      const found = inspections(cold(projectCliObservation(d, bindCliActions(d))));
      const expected = d.publication.enemies.flatMap(enemy => enemy.intents.map((intent, index) => ({ enemy, intent, index })));
      assert.equal(found.length, expected.length);
      for (const [i, { enemy, intent, index }] of expected.entries()) {
        assert.deepEqual(found[i].subject, { kind: 'intent', enemy: enemy.ref, index });
        const face = found[i].tips[0].content.value;
        const plain = text => text.value.map(item => item.text).join('');
        assert.equal(plain(face.title), intent.hover_tip.title.replace(/\[\/?(?:gold|blue)\]/g, ''));
        assert.equal(plain(face.description), intent.hover_tip.description.replace(/\[\/?(?:gold|blue)\]/g, ''));
      }
    }
    const merc = capture.merc.autospire.enemies[0].intents[0];
    const knight = capture.knight.autospire.enemies[0].intents;
    const bomb = capture.gas.autospire.enemies.find(row => row.kind === 'MONSTER.GAS_BOMB').intents[0];
    assert.deepEqual([merc.type, merc.damage, merc.hits], ['Attack', 7, 2]);
    assert.deepEqual(knight.map(row => row.type), ['Attack', 'StatusCard']);
    assert.equal(knight[1].card_count, 4);
    assert.deepEqual([bomb.type, bomb.damage], ['DeathBlow', 8]);
    assert.notEqual(bomb.hover_tip.title, knight[0].hover_tip.title);
    assert.notEqual(merc.hover_tip.description, knight[0].hover_tip.description);
  }
});

const mirroredDirectory = process.env.AUTOSPIRE_MIRRORED_INTENT_HOVER_DIR;
test('authoritative-only frames preserve every intent inspection from the older mirrored publication', {
  skip: !nativeDirectory || !mirroredDirectory,
}, () => {
  function decoded(capture) {
    const d = readCliDecision(capture);
    const positions = new Map(d.publication.enemies.map(row => [row.ref, row.index]));
    return inspections(cold(projectCliObservation(d, bindCliActions(d)))).map(row => ({
      enemy: positions.get(row.subject.enemy), index: row.subject.index, tips: row.tips,
    }));
  }
  for (const mode of ['ordinary', 'compact']) {
    const current = parseObservationFixture(readFileSync(nativeDirectory + '/' + mode + '.json', 'utf8'));
    const old = parseObservationFixture(readFileSync(mirroredDirectory + '/' + mode + '.json', 'utf8'));
    for (const key of ['shr', 'merc', 'knight', 'fog', 'gas']) {
      const hasTip = enemies => enemies?.some(row => row.intents?.some(intent => Object.hasOwn(intent, 'hover_tip')));
      assert.ok(hasTip(current[key].autospire.enemies));
      assert.ok(!hasTip(current[key].enemies));
      assert.ok(!hasTip(current[key].enemies));
      assert.ok(hasTip(old[key].enemies));
      assert.deepEqual(decoded(current[key]), decoded(old[key]));
    }
  }
});
