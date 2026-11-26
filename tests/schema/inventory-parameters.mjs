import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createCliSession } from '../../src/schema/cli-session.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const source = 'native_inventory_tooltip_v1';
const known = value => ({ state: 'known', value });
const absent = { state: 'not_provided' };
const tea = 'RELIC.TEA_OF_DISCOURTESY';
const boots = 'RELIC.WINGED_BOOTS';
const potion = 'POTION.FLEX_POTION';
const stat = (ref, field_key, value) => ({ source_ref: ref, field_key, value,
  namespace: 'sts2.dynamic_vars', native_type: 'System.Decimal', availability: 'known',
  scope: 'instance_base', target_ref: null, preview_kind: 'none' });
function fixture(attest = false) {
  const state = { type: 'decision', decision: 'map_select',
    player: { hp: 70, max_hp: 80, block: 0, gold: 0, deck: [],
      relics: [{ name: 'Tea of Discourtesy', description: 'Shuffle {DazedCount} Dazed.',
        vars: attest ? { DazedCount: 2 } : { DazedCount: 2, Heal: 111, Combats: 222 } }],
      potions: [{ index: 0, slot: 1, name: 'Flex Potion', vars: { StrengthPower: 5 } }] },
    context: { act: 1, floor: 1, ascension: 0, room_type: 'Map' } };
  const relics = [
    { ref: 'tea', kind: tea, stats: [stat('tea', 'DazedCount', '2')] },
    { ref: 'boots', kind: boots, counter: 0, stats: [stat('boots', 'Rooms', '0')] },
    { ref: 'scroll', kind: 'RELIC.ARCANE_SCROLL', stats: [stat('scroll', 'Cards', '1')] },
    { ref: 'other', kind: 'RELIC.UNREVIEWED', stats: [stat('other', 'Heal', '333')] },
    { ref: 'empty', kind: 'RELIC.EMPTY', stats: [] },
  ];
  if (!attest) {
    relics[0].stats.push(stat('tea', 'Heal', '111'), stat('tea', 'Combats', '222'));
    relics[0].stack_count = 9;
  }
  const node = { ref: 'map:next', row: 1, col: 1, kind: 'Monster', children: [], current: false, visited: false };
  const legal_actions = [{ parameters: [{ role: 'map_node', ref: node.ref }],
    command: { cmd: 'action', action: 'select_map_node', args: { row: node.row, col: node.col } } }];
  const autospire = { relics, legal_actions, cards: [], effects: [], map: [node],
    potions: [{ ref: 'potion', kind: potion, index: 0, slot: 1, stats: [stat('potion', 'StrengthPower', '5')] }],
    schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2', revision: 'inventory',
    character: 'CHARACTER.IRONCLAD' };
  if (attest) autospire.inventory_values_source = source;
  return { ...state, autospire };
}

function project(frame) {
  const parsed = readCliDecision(frame);
  return projectCliObservation(parsed, bindCliActions(parsed));
}

const parameters = row => row.parameters.instance_base;
const fields = row => parameters(row).value?.map(item => item.native_name);

test('unattested inventory leaves tooltip values absent while preserving displayed counters', () => {
  const frame = fixture();
  const observed = project(frame);
  const [teaRow, bootsRow] = observed.player.relics.value;
  assert.deepEqual(bootsRow.counter, known(0));
  assert.deepEqual(teaRow.stack_count, absent);
  for (const row of [...observed.player.relics.value, ...observed.player.potions.value]) {
    assert.deepEqual(row.parameters, { instance_base: absent, instance: absent });
  }
  assert.doesNotMatch(JSON.stringify(observed), /"(?:Combats|Heal)"|111|222|333/);
  assert.equal(frame.player.relics[0].vars.Heal, 111);
});

test('native inventory attestation is scoped to typed held instance rows', () => {
  const frame = fixture(true);
  assert.equal(readCliDecision(frame).inventory_values_source, source);
  const current = project(frame).player;
  const [teaRow, bootsRow, scroll, other, empty] = current.relics.value;
  assert.deepEqual(fields(teaRow), ['DazedCount']);
  assert.deepEqual(parameters(bootsRow).value[0].value, known({ kind: 'decimal', value: '0' }));
  assert.deepEqual(fields(scroll), ['Cards']);
  assert.deepEqual(fields(other), ['Heal']);
  assert.deepEqual(parameters(empty), known([]));
  assert.deepEqual(fields(current.potions.value[0]), ['StrengthPower']);
  assert.equal(readCliDecision({ ...frame, recovered_from: 'old' }).inventory_values_source, undefined);
  const recovered = project({ ...frame, recovered_from: 'old' }).player;
  for (const row of [...recovered.relics.value, ...recovered.potions.value]) {
    assert.deepEqual(parameters(row), absent);
  }
  for (const change of [
    row => { row.stats = undefined; },
    row => { row.stats[0].source_ref = 'another'; },
    row => { row.stats[0].scope = 'instance'; },
    row => { row.stats[0].target_ref = 'enemy'; },
  ]) {
    const bad = structuredClone(frame);
    change(bad.autospire.relics[0]);
    assert.throws(() => project(bad), /invalid native held inventory parameters/);
  }
  assert.throws(() => project({ ...frame, inventory_values_source: source }), /inventory values source/);
  frame.autospire.inventory_values_source = 'other';
  assert.throws(() => project(frame), /inventory values source/);
});

const capture = process.env.AUTOSPIRE_INVENTORY_FIXTURE;
test('native tooltip values survive storage without retaining private operands', { skip: !capture }, () => {
  const { first, samePublic, changed, compact } = parseObservationFixture(readFileSync(capture, 'utf8'));
  const get = (observation, family, id) => observation.player[family].value.find(row => row.definition.value === id);
  const run = [first, samePublic, changed, compact].map(frame => {
    assert.equal(readCliDecision(frame).inventory_values_source, source);
    const session = createCliSession({ initialFrame: frame, run_id: 'inventory', catalog_id: 'a'.repeat(64),
      publication_id: 'b'.repeat(64),
      send() { assert.fail('unexpected command while replaying saved frames'); } });
    assert.ok(session.current, session.interruption?.detail);
    const snapshot = JSON.parse(JSON.stringify(session.current));
    assert.equal(snapshot.inventory_values_source, source);
    assert.equal(createCliHistory(snapshot).policyInputSource().observation, snapshot.observation);
    return snapshot.observation;
  });
  const [opening, unchanged, regular, policy] = run;
  assert.deepEqual(get(opening, 'relics', tea), get(unchanged, 'relics', tea));
  for (const observed of run) assert.deepEqual(fields(get(observed, 'relics', tea)), ['DazedCount']);
  for (const observed of [regular, policy]) {
    assert.deepEqual(parameters(get(observed, 'relics', boots)).value[0].value, known({ kind: 'decimal', value: '2' }));
    assert.deepEqual(get(observed, 'relics', boots).counter, known(2));
    assert.deepEqual(parameters(get(observed, 'relics', 'RELIC.BOWLER_HAT')).value[0].value,
      known({ kind: 'decimal', value: '1.25' }));
    assert.deepEqual(fields(get(observed, 'potions', potion)), ['StrengthPower']);
    const tooth = parameters(get(observed, 'relics', 'RELIC.ARCHAIC_TOOTH')).value;
    assert.deepEqual(tooth.map(row => [row.native_name, row.value_kind, row.value.value]),
      [['AncientCard', 'audit_text', 'Ancient Bash'], ['StarterCard', 'audit_text', 'Bash']]);
    assert.deepEqual(parameters(get(observed, 'potions', 'POTION.ENERGY_POTION')), known([]));
  }
});
