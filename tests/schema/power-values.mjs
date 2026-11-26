import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createCliSession } from '../../src/schema/cli-session.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const thievery = 'POWER.THIEVERY_POWER';
const panache = 'POWER.PANACHE_POWER';
const smoggy = 'POWER.SMOGGY_POWER';
const closed = 'native_power_tooltip_v2';
const known = value => ({ state: 'known', value });
const absent = { state: 'not_provided' };
const inapplicable = { state: 'not_applicable' };
const producer = 'sts2.power_tooltip';

function stat(ref, field_key, value, namespace = 'sts2.dynamic_vars') {
  return { source_ref: ref, field_key, value: String(value), namespace, availability: 'known',
    native_type: namespace === producer ? 'System.Int32' : 'System.Decimal',
    scope: namespace === producer ? 'instance' : 'instance_base', target_ref: null, preview_kind: 'none' };
}

function frame(source) {
  const state = {
    type: 'decision', decision: 'combat_play', round: 1, energy: 3, max_energy: 3,
    player: { hp: 80, max_hp: 80, gold: 99, deck: [] },
    context: { act: 1, floor: 1, ascension: 0, room_type: 'Monster' },
  };
  const powers = [
    { ref: 'panache', kind: panache, owner: 'player', amount: 3, stack_type: 'Counter', power_type: 'Buff',
      stats: [stat('panache', 'CardsLeft', 3), ...(source ? [stat('panache', 'Amount', 14, producer)] : [])] },
    { ref: 'thief', kind: thievery, owner: 'enemy', amount: 15, stack_type: 'Counter', power_type: 'Buff',
      stats: source ? [] : [stat('thief', 'Gold', 736)] },
    { ref: 'pet-power', kind: smoggy, owner: 'pet', amount: null, stack_type: 'Single', power_type: 'Buff',
      stats: source ? [stat('pet-power', 'Amount', 0, producer)] : [] },
    { ref: 'other-gold', kind: 'POWER.OTHER', owner: 'player', amount: 0, stack_type: 'Counter', power_type: 'Buff',
      stats: [stat('other-gold', 'Gold', 8)] },
    { ref: 'weak', kind: 'POWER.WEAK_POWER', owner: 'pet', amount: 1, stack_type: 'Counter', power_type: 'Debuff',
      stats: [stat('weak', 'DamageDecrease', '0.75')] },
    { ref: 'vulnerable', kind: 'POWER.VULNERABLE_POWER', owner: 'enemy', amount: 1,
      stack_type: 'Counter', power_type: 'Debuff', stats: [stat('vulnerable', 'DamageIncrease', '1.57')] },
  ];
  const autospire = {
    schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2', revision: 'powers',
    character: 'CHARACTER.IRONCLAD', cards: [], effects: powers, relics: [], potions: [], map: [],
    enemies: [{ ref: 'enemy', index: 0, kind: 'MONSTER.GAS_BOMB', hp_visibility: 'numbers', hp: 7, max_hp: 7 }],
    pets: [{ ref: 'pet', kind: 'MONSTER.OSTY', hp_visibility: 'numbers', hp: 7, max_hp: 7, alive: true }],
    legal_actions: [{ parameters: [], command: { cmd: 'action', action: 'end_turn', args: {} } }],
    ...(source ? { power_values_source: source } : {}),
  };
  return { ...state, autospire };
}

function read(frame) {
  const decision = readCliDecision(frame);
  return projectCliObservation(decision, bindCliActions(decision));
}

const held = observation => observation.player.powers.value;
const enemies = observation => observation.scene.battle.value.enemies.value;
const pets = observation => observation.player.combat.value.pets.value;
const tooltip = power => power.parameters.instance.value?.find(row => row.producer === producer);
const gold = power => power.parameters.instance_base.value?.find(row => row.native_name === 'Gold');

test('power badges remain visible when tooltip parameters are unavailable', () => {
  const raw = frame();
  const save = JSON.stringify(raw);
  const observed = read(raw);
  const [playerPower, otherPower] = held(observed);
  const [thief, vulnerable] = enemies(observed)[0].powers.value;
  const [petPower, weak] = pets(observed)[0].powers.value;
  assert.deepEqual(playerPower.amount, known(3));
  assert.deepEqual(otherPower.amount, known(0));
  assert.deepEqual(thief.amount, known(15));
  assert.deepEqual(petPower.amount, inapplicable);
  for (const row of [playerPower, otherPower, thief, vulnerable, petPower, weak]) {
    assert.deepEqual(row.parameters, { instance_base: absent, instance: absent });
  }
  const changed = structuredClone(raw);
  changed.autospire.effects[1].stats[0].value = '999';
  changed.autospire.effects[3].stats[0].value = '111';
  assert.deepEqual(read(changed), observed);
  assert.equal(JSON.stringify(raw), save);
});

test('native Amount stays independent of the Counter badge and requires its source', () => {
  const raw = frame(closed);
  assert.equal(readCliDecision(raw).power_values_source, closed);
  const observed = read(raw);
  assert.deepEqual(held(observed)[0].amount, known(3));
  assert.deepEqual(tooltip(held(observed)[0]).value, known({ kind: 'integer', value: 14 }));
  assert.deepEqual(enemies(observed)[0].powers.value[0].amount, known(15));
  assert.equal(tooltip(enemies(observed)[0].powers.value[0]), undefined);
  assert.deepEqual(pets(observed)[0].powers.value[0].amount, inapplicable);
  assert.deepEqual(tooltip(pets(observed)[0].powers.value[0]).value, known({ kind: 'integer', value: 0 }));
  const recovered = read({ ...raw, recovered_from: 'timeout' });
  assert.equal(tooltip(held(recovered)[0]), undefined);
  assert.deepEqual(pets(recovered)[0].powers.value[0].parameters, { instance: absent, instance_base: absent });
  assert.throws(() => read({ ...raw, power_values_source: closed }), /power values source/);
  for (const [field, value] of [
    ['source_ref', 'other'], ['scope', 'instance_base'], ['target_ref', 'enemy'],
    ['field_key', 'Damage'], ['native_type', 'System.Decimal'], ['value', '1.5'],
  ]) {
    const malformed = structuredClone(raw);
    malformed.autospire.effects[0].stats[1][field] = value;
    assert.throws(() => read(malformed), /power tooltip Amount|nonintegral Int32/);
  }
  const privateStat = structuredClone(raw);
  privateStat.autospire.effects[1].stats.push(stat('thief', 'Gold', 736));
  assert.throws(() => read(privateStat), /private cumulative gold/);
});

test('native attestation binds each published field and instance', () => {
  const raw = frame(closed);
  assert.equal(readCliDecision(raw).power_values_source, closed);
  raw.autospire.effects[2].kind = 'POWER.OTHER';
  const observed = read(raw);
  assert.equal(gold(held(observed)[1]).value.value.value, '8');
  assert.equal(tooltip(pets(observed)[0].powers.value[0]).value.value.value, 0);
  assert.deepEqual(enemies(observed)[0].powers.value[0].parameters.instance_base, known([]));
  const badBinding = structuredClone(raw);
  badBinding.autospire.effects[3].stats[0].source_ref = 'thief';
  assert.throws(() => read(badBinding), /invalid native power tooltip parameter/);
  const wrongScope = structuredClone(raw);
  wrongScope.autospire.effects[3].stats[0].scope = 'instance';
  assert.throws(() => read(wrongScope), /invalid native power tooltip parameter/);
  const unknownSource = structuredClone(raw);
  unknownSource.autospire.power_values_source = 'native_power_tooltip_v3';
  assert.throws(() => read(unknownSource), /power values source/);
});

function checkNativeFixture(path, source, check) {
  const captured = parseObservationFixture(readFileSync(path, 'utf8'));
  for (const mode of ['default', 'policy']) {
    const raw = captured[mode];
    assert.equal(readCliDecision(raw).power_values_source, source);
    const session = createCliSession({ send() { throw new Error('read only'); }, initialFrame: raw,
      run_id: 'public-power-values', publication_id: '2'.repeat(64), catalog_id: '1'.repeat(64) });
    assert.ok(session.current, session.interruption?.detail);
    assert.equal(session.current.power_values_source, source);
    const saved = createSharedAssetStore().writeSnapshot(session.current);
    const cold = createSharedAssetStore({ assets: structuredClone(saved.assets) })
      .readSnapshot(JSON.parse(JSON.stringify(saved.snapshot)));
    const model = createCliHistory(cold).policyInputSource().observation;
    assert.equal(model, cold.observation);
    const instances = held(model).filter(row => row.definition.value === panache);
    const smog = held(model).find(row => row.definition.value === smoggy);
    const thief = enemies(model).flatMap(enemy => enemy.powers.value).find(row => row.definition.value === thievery);
    assert.equal(instances.length, 2);
    assert.deepEqual(instances.map(power => power.amount), [known(5), known(5)]);
    assert.deepEqual(instances.map(power => tooltip(power).value.value.value).sort((a, b) => a - b), [10, 14]);
    assert.ok(smog);
    assert.deepEqual(smog.amount, inapplicable);
    assert.deepEqual(tooltip(smog).value, known({ kind: 'integer', value: 1 }));
    assert.ok(thief);
    assert.equal(gold(thief), undefined);
    assert.deepEqual(thief.amount, known(20));
    assert.equal(tooltip(thief), undefined);
    check(model);
  }
}

const captureV2 = process.env.AUTOSPIRE_POWER_VALUES_V2_FIXTURE;
test('fixed v2 producer preserves the evidenced current labels and numbers', { skip: !captureV2 }, () => {
  checkNativeFixture(captureV2, closed, model => {
    const base = (rows, definition) => rows.find(row => row.definition.value === definition).parameters.instance_base;
    const opponent = enemies(model).flatMap(enemy => enemy.powers.value);
    assert.deepEqual(base(held(model), 'POWER.BARRICADE_POWER'), known([]));
    const block = base(held(model), 'POWER.TORIC_TOUGHNESS_POWER').value[0];
    assert.deepEqual([block.native_name, block.value], ['Block', known({ kind: 'decimal', value: '17' })]);
    const count = base(opponent, 'POWER.WITHERING_PRESENCE_POWER').value[0];
    assert.deepEqual([count.native_name, count.value], ['CardsLeft', known({ kind: 'decimal', value: '4' })]);
    const label = base(held(model), 'POWER.NIGHTMARE_POWER').value[0];
    assert.deepEqual([label.native_name, label.value_kind, label.value], ['Card', 'audit_text', known('Panache+')]);
  });
});
