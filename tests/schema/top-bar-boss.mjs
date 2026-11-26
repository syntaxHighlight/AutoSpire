import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { projectCliObservation, projectCliPublicFace } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const testSubject = 'ENCOUNTER.TEST_SUBJECT_BOSS';
const aeonglass = 'ENCOUNTER.AEONGLASS_BOSS';
const known = value => ({ state: 'known', value });
const absent = { state: 'not_provided' };

function fixture(phase = 'map_select') {
  const state = {
    type: 'decision', decision: phase,
    player: { hp: 75, max_hp: 80, deck: [] },
    context: { act: 3, floor: 0, ascension: 10, room_type: phase === 'map_select' ? 'Map' : 'Monster',
      boss: { id: 'TEST_SUBJECT', name: 'An older compatibility name' } },
  };
  const map = [{ ref: 'next', row: 0, col: 2, kind: 'Monster', children: [], visited: false, current: false }];
  const action = phase === 'map_select' ? 'select_map_node' : phase === 'reward_screen' ? 'leave_rewards' : 'end_turn';
  const legal_actions = [{
    parameters: action === 'select_map_node' ? [{ role: 'map_node', ref: 'next' }] : [],
    command: { cmd: 'action', action, args: action === 'select_map_node' ? { row: 0, col: 2 } : {} },
  }];
  const autospire = {
    schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2', revision: 'topbar',
    map, cards: [], legal_actions, enemies: [], rewards: [], character: 'CHARACTER.IRONCLAD',
    top_bar_boss: { icons: [testSubject, aeonglass], title: 'Test Subject & Aeonglass',
      description: 'At the end of the act, you will fight [gold]Test Subject[/gold] and [gold]Aeonglass[/gold].' },
  };
  return { ...state, autospire };
}

function project(raw) {
  const decision = readCliDecision(raw);
  const binding = bindCliActions(decision);
  return { observation: projectCliObservation(decision, binding), actions: binding.actions,
    ...(decision.card_ref_scope ? { card_ref_scope: decision.card_ref_scope } : {}) };
}

function coldPolicy(projected) {
  const snapshot = {
    schema: 'scene-action-v2', decision: { run_id: 'top-bar', revision: 0 },
    publication_id: 'a'.repeat(64), catalog_id: 'b'.repeat(64), ...projected,
  };
  const saved = JSON.parse(JSON.stringify(createSharedAssetStore().writeSnapshot(snapshot)));
  const assets = new Map(saved.assets.map(asset => [asset.id, asset]));
  const restored = createSharedAssetStore({ readAsset: id => assets.get(id) }).readSnapshot(saved.snapshot);
  const input = createCliHistory(restored).policyInputSource();
  assert.deepEqual(input.actions, projected.actions);
  return input.observation;
}

const topBarTips = observation => (observation.inspections.value ?? []).filter(row => row.subject.kind === 'top_bar_boss');

test('the displayed run floor is independent of the act height and survives a policy snapshot', () => {
  const raw = fixture();
  delete raw.autospire.top_bar_boss;
  const old = project(raw);
  assert.deepEqual(old.observation.player.total_floor, absent);
  for (const floor of [0, 34]) {
    raw.autospire.top_bar_floor = floor;
    const result = project(raw);
    const { player } = coldPolicy(result);
    assert.deepEqual(player.floor, known(0));
    assert.deepEqual(player.total_floor, known(floor));
    assert.deepEqual(result.actions, old.actions);
  }
  for (const bad of [null, -1, 1.5, '34', 2147483648]) {
    raw.autospire.top_bar_floor = bad;
    assert.throws(() => project(raw), /floor|Int32/);
  }
  delete raw.autospire.top_bar_floor;
  raw.top_bar_floor = 34;
  raw.top_bar_floor = 34;
  assert.throws(() => project(raw), /authoritative/);
  delete raw.top_bar_floor;
  raw.top_bar_floor = 34;
  assert.throws(() => project(raw), /authoritative/);
  delete raw.top_bar_floor;
  raw.autospire.top_bar_floor = 34;
  raw.context.room_type = 'Event';
  assert.throws(() => project(raw), /top-bar floor/);
});

const floorCapture = process.env.AUTOSPIRE_TOP_BAR_FLOOR_FIXTURES;
test('native cumulative floors remain readable after an act reset and at the last boss', { skip: !floorCapture }, () => {
  for (const [file, last, expected] of [['dual', 'last_boss', 6], ['single', 'first_boss', 4]]) {
    const rows = parseObservationFixture(readFileSync(`${floorCapture}/${file}.json`, 'utf8'));
    for (const mode of ['ordinary', 'compact']) {
      const read = key => coldPolicy(project(rows[key][mode]));
      assert.deepEqual(read('act_one_map').player.total_floor, known(1));
      const nextAct = read('start_map').player;
      assert.deepEqual([nextAct.floor, nextAct.total_floor], [known(0), known(1)]);
      const finalBoss = read(last);
      assert.deepEqual(finalBoss.scene.top_bar_bosses, known([]));
      assert.deepEqual([finalBoss.player.floor, finalBoss.player.total_floor], [known(16), known(expected)]);
      for (const key of ['neow', 'map_without_room', 'recovered_combat']) {
        assert.deepEqual(project(rows[key][mode]).observation.player.total_floor, absent);
      }
      if (file === 'dual') {
        assert.deepEqual(read('after_first_map').player.total_floor, known(5));
        for (const key of ['debug_same_room', 'first_rewards', 'architect', 'game_over']) {
          assert.deepEqual(project(rows[key][mode]).observation.player.total_floor, absent);
        }
      }
    }
  }
});

test('the current top-bar identities and ordered shared hover are independent of map and compatibility names', () => {
  const dual = fixture();
  const result = project(dual);
  const visible = coldPolicy(result);
  assert.deepEqual(visible.scene.top_bar_bosses, known([testSubject, aeonglass]));
  assert.deepEqual(visible.scene.boss, known('TEST_SUBJECT'));
  assert.deepEqual(topBarTips(visible), [{ kind: 'tooltip', subject: { kind: 'top_bar_boss' },
    tips: [{ kind: 'text', content: projectCliPublicFace(dual.autospire.top_bar_boss.title,
      dual.autospire.top_bar_boss.description).value }] }]);

  const legacy = structuredClone(dual);
  delete legacy.autospire.top_bar_boss;
  const archived = project(legacy);
  assert.deepEqual(archived.actions, result.actions);
  assert.deepEqual(archived.observation.scene.top_bar_bosses, absent);
  assert.deepEqual(topBarTips(archived.observation), []);

  const recovered = structuredClone(dual);
  recovered.recovered_from = 'end_turn';
  const unconfirmed = project(recovered).observation;
  assert.deepEqual(unconfirmed.scene.top_bar_bosses, absent);
  assert.deepEqual(topBarTips(unconfirmed), []);

  const first = fixture('combat_play');
  first.context.room_type = 'Boss';
  first.autospire.top_bar_boss = { icons: [aeonglass], title: 'Aeonglass' };
  assert.deepEqual(project(first).observation.scene.top_bar_bosses, known([aeonglass]));
  first.autospire.top_bar_boss = { icons: [] };
  const hidden = coldPolicy(project(first));
  assert.deepEqual(hidden.scene.top_bar_bosses, known([]));
  assert.deepEqual(topBarTips(hidden), []);
});

test('the top-bar block is authoritative, current, and contains only shown icon and tooltip fields', () => {
  const mirror = fixture();
  mirror.top_bar_boss = mirror.autospire.top_bar_boss;
  assert.throws(() => project(mirror), /authoritative publication/);
  assert.throws(() => project(fixture('reward_screen')), /invalid native top-bar boss icons/);
  for (const box of [null, { icons: [] }, { icons: [aeonglass, aeonglass] }, { icons: [aeonglass, 'ENCOUNTER.VANTOM_BOSS'] },
    { icons: ['MONSTER.AEONGLASS'] }, { icons: ['ENCOUNTER.MADE_UP'] }, { icons: [aeonglass], future: 'hidden' },
    { icons: [aeonglass, testSubject, 'ENCOUNTER.QUEEN_BOSS'] }]) {
    const frame = fixture();
    frame.autospire.top_bar_boss = box;
    assert.throws(() => project(frame), /invalid native top-bar boss icons/);
  }
  for (const box of [{ icons: [], title: 'hidden' }, { icons: [aeonglass], title: '  ' },
    { icons: [aeonglass], description: '{BossName}' }]) {
    const frame = fixture('combat_play');
    frame.context.room_type = 'Boss';
    frame.autospire.top_bar_boss = box;
    assert.throws(() => project(frame), /invalid native top-bar boss tooltip/);
  }
});

const dualCapture = process.env.AUTOSPIRE_TOP_BAR_BOSS_DUAL_FIXTURE;
const singleCapture = process.env.AUTOSPIRE_TOP_BAR_BOSS_SINGLE_FIXTURE;
test('native act entry, first boss, first rewards, second boss and Architect retain their actual top-bar icon',
  { skip: !dualCapture || !singleCapture }, () => {
    const dual = parseObservationFixture(readFileSync(dualCapture, 'utf8'));
    const single = parseObservationFixture(readFileSync(singleCapture, 'utf8'));
    for (const [records, boss] of [[dual, [testSubject, aeonglass]], [single, undefined]]) {
      const start = records.start_map.ordinary.autospire.top_bar_boss;
      if (boss) assert.deepEqual(start.icons, boss);
      else assert.equal(start.icons.length, 1);
      assert.deepEqual(records.normal_combat.ordinary.autospire.top_bar_boss, start);
      for (const [label, modes] of Object.entries(records)) {
        for (const frame of Object.values(modes)) {

          const publication = frame.autospire.top_bar_boss;
          const model = coldPolicy(project(frame));
          if (publication === undefined) {
            assert.deepEqual(topBarTips(model), []);
            continue;
          }
          assert.deepEqual(model.scene.top_bar_bosses, known(publication.icons));
          if (publication.icons.length === 0) assert.deepEqual(topBarTips(model), []);
          else assert.deepEqual(topBarTips(model)[0].tips[0].content,
            projectCliPublicFace(publication.title, publication.description).value, label);
        }
      }
    }
    assert.equal(dual.start_map.ordinary.autospire.top_bar_boss.title, 'Test Subject & Aeonglass');
    assert.match(dual.start_map.compact.autospire.top_bar_boss.description, /在这个阶段的终点/);
    assert.deepEqual(dual.first_boss.ordinary.autospire.top_bar_boss.icons, [aeonglass]);
    assert.deepEqual(dual.question_mark_combat.ordinary.autospire.top_bar_boss.icons, [testSubject, aeonglass]);
    assert.equal(dual.debug_same_room.ordinary.autospire.top_bar_boss, undefined);
    assert.deepEqual(dual.after_first_map.ordinary.autospire.top_bar_boss.icons, [aeonglass]);
    assert.deepEqual(dual.last_boss.ordinary.autospire.top_bar_boss.icons, []);
    assert.equal(dual.architect.ordinary.autospire.top_bar_boss, undefined);
    assert.deepEqual(single.first_boss.ordinary.autospire.top_bar_boss.icons, []);
  });
