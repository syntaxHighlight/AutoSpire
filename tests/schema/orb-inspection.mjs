import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const known = value => ({ state: 'known', value });
const absent = { state: 'not_provided' };
const icon = 'res://images/packed/sprite_fonts/defect_energy_icon.png';

function fixture() {
  const state = { type: 'decision', decision: 'combat_play', round: 1, energy: 3, max_energy: 3,
    player: { hp: 60, max_hp: 75, deck: [] }, context: { act: 1, floor: 2, ascension: 0, room_type: 'Monster' } };
  return { ...state, autospire: {
    schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2', revision: 'orb-focus',
    character: 'CHARACTER.DEFECT', cards: [], relics: [], potions: [], map: [], enemies: [],
    card_ref_scope: 'combat_decision_v1', orb_slots: 3,
    orbs: [{ ref: 'held-orb', kind: 'ORB.PLASMA_ORB', position: 0, passive: 1, evoke: 2, numeric_labels: 'none',
      hover_tip: { title: 'Plasma', description: `Gain [img]${icon}[/img] at the start of turn.` } }],
    legal_actions: [{ parameters: [], command: { cmd: 'action', action: 'end_turn', args: {} } }],
  } };
}

function project(raw) {
  const decision = readCliDecision(raw);
  const binding = bindCliActions(decision);
  const observation = projectCliObservation(decision, binding);
  return { observation, actions: binding.actions, decision };
}

const orbs = observation => observation.player.combat.value.orbs.value;
const hover = observation => (observation.inspections.value ?? []).filter(detail => detail.source === 'orb_hover');
const face = inspection => inspection.tips[0].content.value;
const plain = text => text.value.map(run => run.text ?? '').join('');

function cold({ observation, actions, decision }) {
  const snapshot = {
    schema: 'scene-action-v2', decision: { run_id: 'orb-focus', revision: 0 },
    catalog_id: 'a'.repeat(64), publication_id: 'b'.repeat(64), observation, actions,
    ...(decision.card_ref_scope && { card_ref_scope: decision.card_ref_scope }),
  };
  const packed = JSON.parse(JSON.stringify(createSharedAssetStore().writeSnapshot(snapshot)));
  assert.ok(hover(packed.snapshot.observation).every(row => row.tips[0].content.kind === 'reference'));
  const assets = new Map(packed.assets.map(asset => [asset.id, asset]));
  const restored = createSharedAssetStore({ readAsset: id => assets.get(id) }).readSnapshot(packed.snapshot);
  assert.deepEqual(restored, snapshot);
  return createCliHistory(restored).policyInputSource();
}

test('current Orb hover is separate from slot labels and diagnostic fields', () => {
  const raw = fixture();
  const current = cold(project(raw));
  assert.deepEqual(orbs(current.observation)[0], {
    definition: known('ORB.PLASMA_ORB'), position: known(0), passive: known(1), evoke: known(2), numeric_labels: known('none'),
  });
  const [plasma] = hover(current.observation);
  assert.deepEqual(plasma.subject, { kind: 'orb', index: 0 });
  assert.equal(plain(face(plasma).title), 'Plasma');
  assert.deepEqual(face(plasma).description.value.filter(run => run.kind === 'icon').map(run => run.icon), [icon]);

  delete raw.autospire.orbs[0].hover_tip;
  delete raw.autospire.orbs[0].numeric_labels;
  raw.orbs = [{ index: 0, name: 'Old Orb' }];
  const legacy = cold(project(raw));
  assert.deepEqual(orbs(legacy.observation)[0].numeric_labels, absent);
  assert.deepEqual(hover(legacy.observation), []);
  assert.deepEqual(legacy.actions, current.actions);
});

test('Orb tooltip claims cannot leave the current settled slot or arrive in a mirror', () => {
  for (const change of [
    raw => { raw.recovered_from = 'end_turn'; },
    raw => { raw.autospire.orbs[0].position = 1; },
    raw => { raw.autospire.orbs.push({ ...raw.autospire.orbs[0], position: 1 }); },
    raw => { raw.autospire.orbs[0].numeric_labels = 'passive'; },
    raw => { delete raw.autospire.orbs[0].numeric_labels; },
    raw => { raw.autospire.orbs[0].kind = 'ORB.MOCK_COMBAT_CLEANUP_ORB'; },
    raw => { raw.autospire.orbs[0].hover_tip.description = 'Internal {Passive}'; },
    raw => { raw.autospire.orb_slots = 1; raw.autospire.empty_orb_slot_hover_tip = { title: 'Slot', description: 'Empty' }; },
    raw => { raw.orbs = [{ index: 0, hover_tip: raw.autospire.orbs[0].hover_tip }]; },
    raw => { raw.empty_orb_slot_hover_tip = { title: 'Slot', description: 'Empty' }; },
  ]) {
    const raw = fixture();
    change(raw);
    assert.throws(() => project(raw), /native orb|orb presentation belongs/);
  }
});

const nativeFixture = process.env.AUTOSPIRE_ORB_INSPECTION_FIXTURE;
test('real settled Defect slots preserve native focused text, exact instances and Plasma icons on cold read',
  { skip: !nativeFixture }, () => {
    const capture = parseObservationFixture(readFileSync(nativeFixture, 'utf8'));
    assert.equal(capture.runtime_identity.game.sha256, '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4');
    for (const [compact, frames] of [[false, capture.standard], [true, capture.compact]]) {

      const read = name => cold(project(frames[name])).observation;
      const starting = read('starting');
      const full = read('full');
      const focused = read('focused');
      assert.deepEqual(hover(starting).map(row => row.subject), [{ kind: 'orb', index: 0 }, { kind: 'resource', resource: 'orb_slots' }]);
      assert.equal(plain(face(hover(starting)[1]).title), compact ? '充能球栏位' : 'Orb Slot');
      assert.equal(hover(full).length, 5);
      assert.deepEqual(orbs(focused).map(row => row.numeric_labels.value),
        ['passive', 'passive', 'passive_and_evoke', 'passive', 'none', 'passive_and_evoke']);
      assert.deepEqual(orbs(full)[0].passive, known(3));
      assert.deepEqual(orbs(focused)[0].passive, known(5));
      assert.equal(plain(face(hover(focused)[0]).title), compact ? '闪电' : 'Lightning');
      const numbers = index => face(hover(focused)[index]).description.value.filter(run => run.emphasis === 'highlight')
        .map(run => Number(run.text)).filter(Number.isInteger);
      for (const index of [0, 1, 2, 5]) {
        assert.deepEqual(numbers(index), [orbs(focused)[index].passive.value, orbs(focused)[index].evoke.value]);
      }
      assert.deepEqual(numbers(3), [orbs(focused)[3].passive.value, 1, orbs(focused)[3].evoke.value]);
      assert.notDeepEqual(numbers(2), numbers(5));
      const plasma = face(hover(focused)[4]).description.value;
      assert.deepEqual(plasma.filter(run => run.kind === 'icon').map(run => run.icon), Array(3).fill(icon));
      assert.deepEqual(plasma.map(run => run.kind === 'icon' ? '*' : run.text).join('').match(/\*+/g), ['*', '**']);
      assert.deepEqual(orbs(focused).slice(4, 5).map(row => [row.passive.value, row.evoke.value]), [[1, 2]]);
      const hand = read('hand_peek');
      assert.equal(hand.scene.type, 'card_select');
      assert.equal(hand.scene.selection.ui, 'hand');
      assert.deepEqual(hover(hand).slice(0, 6), hover(focused));
      assert.deepEqual(hover(hand).at(-1).subject, { kind: 'resource', resource: 'orb_slots' });
      assert.equal(frames.grid.autospire.prompt.selection_ui, 'grid');
      assert.equal(frames.grid.autospire.combat_pile_inspection, 'available');
      assert.equal(frames.blocked.autospire.combat_pile_inspection, 'blocked');
      for (const name of ['grid', 'blocked', 'recovered']) {
        const { observation } = project(frames[name]);
        assert.deepEqual(hover(observation), []);
        assert.ok(orbs(observation).every(row => row.numeric_labels.state === 'not_provided'));
        const forged = structuredClone(frames[name]);
        forged.autospire.orbs = frames.hand_peek.autospire.orbs;
        assert.throws(() => project(forged), /unbound native orb presentation/);
      }
    }
    const missing = cold(project(capture.standard.missing)).observation;
    assert.deepEqual(orbs(missing)[0].numeric_labels, known('passive'));
    assert.ok(!hover(missing).some(row => row.subject.index === 0));
  });
