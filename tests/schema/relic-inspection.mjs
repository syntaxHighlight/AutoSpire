import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const known = value => ({ state: 'known', value });
const absent = { state: 'not_provided' };

function fixture(appearance) {
  const state = { type: 'decision', decision: 'map_select',
    player: { hp: 70, max_hp: 80, block: 0, gold: 0, max_potion_count: 3, deck: [] },
    context: { act: 1, floor: 1, ascension: 0, room_type: 'Map' } };
  const relic = { ref: 'relic:0', kind: 'RELIC.ANCHOR', counter: null, status: 'Normal', stack_count: 1, stats: [],
    ...appearance };
  const node = { ref: 'map:next', row: 1, col: 1, kind: 'Monster', children: [], current: false, visited: false };
  const legal_actions = [{ parameters: [{ role: 'map_node', ref: node.ref }],
    command: { cmd: 'action', action: 'select_map_node', args: { row: node.row, col: node.col } } }];
  return { ...state, autospire: { schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
    revision: 'relic-review', cards: [], enemies: null, effects: [], relics: [relic], potions: [], map: [node], legal_actions,
    character: 'CHARACTER.IRONCLAD' } };
}

function project(frame) {
  const parsed = readCliDecision(frame);
  return projectCliObservation(parsed, bindCliActions(parsed));
}

const relics = frame => project(frame).player.relics.value;

function title(observation, subject) {
  const detail = observation.inspections.value?.find(row => row.subject.kind === subject.kind &&
    (subject.kind === 'relic' ? row.subject.index === subject.index : row.subject.key === subject.key));
  return detail?.content.value.title.value?.map(part => part.text).join('');
}

function rewardFixture(variant) {
  const frame = fixture({});
  frame.decision = 'reward_screen';
  const row = { ref: 'reward:one', index: 0, kind: 'relic', model_id: 'RELIC.ANCHOR', enabled: true, ...variant };
  frame.autospire.rewards = [row];
  frame.autospire.legal_actions = [{ parameters: [{ role: 'reward', ref: row.ref }],
    command: { cmd: 'action', action: 'take_reward', args: { reward_index: row.index } } }];
  return frame;
}

test('native held relic appearances keep ordinary, wax, melted and legacy states distinct', () => {
  for (const [appearance, wax, melted] of [[{}, absent, absent],
    [{ wax: false, melted: false }, known(false), known(false)],
    [{ wax: true, melted: false }, known(true), known(false)],
    [{ wax: true, melted: true }, known(true), known(true)]]) {
    const [relic] = relics(fixture(appearance));
    assert.deepEqual([relic.wax, relic.melted], [wax, melted]);
  }
  for (const appearance of [{ wax: true }, { melted: true }, { wax: false, melted: null }, { wax: 1, melted: false }]) {
    assert.throws(() => relics(fixture(appearance)), /invalid native relic appearance/);
  }
});

test('variant titles are exact, source-bound inspection details and leave definition IDs alone', () => {
  const definition = 'RELIC.SEA_GLASS';
  const sea = { key: 'SEA_GLASS.DEFECT.title', text: 'Gear Glass' };
  const glass = project(fixture({ kind: definition, inspection_title: sea }));
  const held = { kind: 'relic', index: 0 };
  assert.equal(title(glass, held), 'Gear Glass');
  assert.deepEqual(glass.player.relics.value[0].definition, known(definition));
  assert.equal(title(project(fixture({ kind: definition })), held), undefined);
  for (const bad of [null, { key: 'SEA_GLASS.title', text: 'Sea Glass' }, { ...sea, key: `${sea.key}\n` },
    { ...sea, key: 'SEA_GLASS.POTENTIAL.title' }, { ...sea, text: '{Character}' }, { ...sea, text: sea.key },
    { ...sea, text: ' ' }, { ...sea, unexpected: true }]) {
    assert.throws(() => project(fixture({ kind: definition, inspection_title: bad })), /invalid native relic inspection title/);
  }
  assert.throws(() => project(fixture({ inspection_title: sea })), /inspection title source/);
  const conflicting = fixture({ kind: definition, inspection_title: sea });
  conflicting.player.relics = [{ name: 'Sea Glass' }];
  assert.throws(() => project(conflicting), /conflicting native relic inspection titles/);

  const wax = { key: 'TOY_BOX.waxRelicPrefix', text: 'Wax Anchor' };
  const subject = { kind: 'object', key: 'reward:one' };
  const rewards = project(rewardFixture({ inspection_title: wax }));
  assert.equal(title(rewards, subject), 'Wax Anchor');
  assert.deepEqual(rewards.scene.entries.value[0].definition, known('RELIC.ANCHOR'));
  assert.equal(title(project(rewardFixture({})), subject), undefined);
  assert.throws(() => project(rewardFixture({ inspection_title: sea })), /inspection title source/);
  assert.throws(() => project(rewardFixture({ kind: 'potion', model_id: 'POTION.ENERGY_POTION', inspection_title: wax })),
    /inspection title source/);
});

const capture = process.env.AUTOSPIRE_RELIC_INSPECTION_FIXTURE;
test('the real native map observations preserve wax and melting in both transports', { skip: !capture }, () => {
  const frames = parseObservationFixture(readFileSync(capture, 'utf8'));
  const find = (frame, id) => relics(frame).find(relic => relic.definition.value === id);
  const ordinary = find(frames.ordinary, 'RELIC.BURNING_BLOOD');
  assert.deepEqual([ordinary.wax, ordinary.melted], [known(false), known(false)]);
  for (const [keys, melted] of [[['active', 'activeCompact'], false], [['melted', 'meltedCompact'], true]]) {
    const [regular, compact] = keys.map(key => find(frames[key], 'RELIC.ANCHOR'));
    assert.deepEqual(regular, compact);
    assert.deepEqual([compact.wax, compact.melted], [known(true), known(melted)]);
  }
});

test('real Toy Box reward and held Sea Glass titles survive the compact inspection path', { skip: !capture }, () => {
  const { venom, venomCompact, lichCompact, reward, rewardCompact } = parseObservationFixture(readFileSync(capture, 'utf8'));
  for (const [frame, expected] of [[venom, 'Venom Glass'], [venomCompact, 'Venom Glass'], [lichCompact, 'Lich Glass']]) {
    const index = frame.autospire.relics.findIndex(row => row.kind === 'RELIC.SEA_GLASS');
    const observation = project(frame);
    assert.equal(title(observation, { kind: 'relic', index }), expected);
    assert.deepEqual(observation.player.relics.value[index].definition, known('RELIC.SEA_GLASS'));
  }
  const offered = reward.autospire.rewards;
  assert.ok(offered.length > 0);
  for (const frame of [reward, rewardCompact]) {
    const observed = project(frame);
    for (const row of offered) {
      assert.equal(title(observed, { kind: 'object', key: row.ref }), row.inspection_title.text);
      assert.deepEqual(observed.scene.entries.value.find(offer => offer.key === row.ref).definition, known(row.model_id));
    }
  }
});
