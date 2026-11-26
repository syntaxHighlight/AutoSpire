import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const absent = { state: 'not_provided' };
const empty = { state: 'known', value: [] };

function frame(phase = 'combat_play') {
  const state = {
    type: 'decision', decision: phase, round: 1, energy: 3, max_energy: 3,
    player: { hp: 30, max_hp: 40, block: 0, gold: 0, deck: [] },
    context: { act: 1, floor: 2, ascension: 0, room_type: 'Monster' },
  };
  const publication = {
    schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2', revision: 'queue',
    character: 'CHARACTER.IRONCLAD', cards: [], relics: [], potions: [], map: [], enemies: [],
    card_ref_scope: 'combat_decision_v1',
    legal_actions: [{ parameters: [], command: { cmd: 'action', action: 'end_turn', args: {} } }],
  };
  if (phase === 'card_select') {
    publication.cards = [{
      ref: 'candidate', index: null, zone: 'offer', kind: 'CARD.DEFEND_IRONCLAD', card_type: 'Skill', rarity: 'Basic',
      target_type: 'Self', upgrade: 0, cost: 1, cost_kind: 'fixed', star_cost: null, star_cost_kind: 'not_applicable',
      keywords: [], enchantment: null, affliction: null, stats: [],
    }];
    publication.prompt = {
      kind: 'card_select', source: 'CARD.DISCOVERY', candidates: [{ ref: 'candidate', index: 0 }],
      min_select: 0, max_select: 1, selection_order_schema: 'autospire-selection-order-v3', selection_ui: 'grid',
      selection_order: 'unordered', allow_repeated: false, cancelable: false, parameter_role: 'selected',
    };
    publication.combat_pile_inspection = 'available';
    publication.legal_actions = [];
  }
  return { ...state, autospire: publication };
}

function project(raw) {
  const decision = readCliDecision(raw);
  const binding = bindCliActions(decision);
  return { observation: projectCliObservation(decision, binding), actions: binding.actions, decision };
}

const queue = observation => observation.player.combat.value.visible_queue;

function coldPolicy({ observation, actions, decision }) {
  const snapshot = {
    schema: 'scene-action-v2', decision: { run_id: 'visible-queue', revision: 0 },
    publication_id: 'a'.repeat(64), catalog_id: 'b'.repeat(64), observation, actions,
    card_ref_scope: decision.card_ref_scope,
  };
  const saved = JSON.parse(JSON.stringify(createSharedAssetStore().writeSnapshot(snapshot)));
  const records = new Map(saved.assets.map(asset => [asset.id, asset]));
  assert.ok(saved.assets.some(asset => asset.kind === 'deck'));
  const restored = createSharedAssetStore({ readAsset: id => records.get(id) }).readSnapshot(saved.snapshot);
  const input = createCliHistory(restored).policyInputSource();
  assert.deepEqual(input.actions, actions);
  return input.observation;
}

test('only an explicit stable combat publication gives the model a known empty queue', () => {
  const raw = frame();
  const legacy = project(raw);
  assert.deepEqual(queue(coldPolicy(legacy)), absent);
  raw.autospire.visible_queue = [];
  const current = project(raw);
  assert.deepEqual(current.actions, legacy.actions);
  assert.deepEqual(queue(coldPolicy(current)), empty);
  assert.deepEqual(queue(project({ ...raw, recovered_from: 'play_card' }).observation), absent);
});

test('native queue claims reject an unexpected shape, mirror or paused selection', () => {
  for (const value of [null, {}, '[]', ['card-ref']]) {
    const raw = frame();
    raw.autospire.visible_queue = value;
    assert.throws(() => project(raw), /invalid native visible combat queue/);
  }
  const envelope = frame();
  envelope.visible_queue = [];
  assert.throws(() => project(envelope), /authoritative combat publication/);
  const state = frame();
  state.visible_queue = [];
  state.autospire.visible_queue = [];
  assert.throws(() => project(state), /authoritative combat publication/);

  const noCombat = frame();
  delete noCombat.autospire.enemies;
  delete noCombat.autospire.card_ref_scope;
  noCombat.autospire.visible_queue = [];
  assert.throws(() => project(noCombat), /invalid native visible combat queue/);

  const selection = frame('card_select');
  assert.deepEqual(queue(project(selection).observation), absent);
  selection.autospire.visible_queue = [];
  assert.throws(() => project(selection), /invalid native visible combat queue/);
});

const nativeFixture = process.env.AUTOSPIRE_VISIBLE_QUEUE_FIXTURE;

test('native frames report emptiness only at stable combat decisions',
  { skip: !nativeFixture }, () => {
    const capture = parseObservationFixture(readFileSync(nativeFixture, 'utf8'));
    const frames = capture.standard;
    for (const label of ['empty', 'after_play', 'health_hidden']) {
      const raw = frames[label];

      assert.deepEqual(raw.autospire.visible_queue, []);
      assert.equal(Object.hasOwn(raw, 'visible_queue'), false);
      assert.equal(Object.hasOwn(raw, 'visible_queue'), false);
      const current = project(raw);
      assert.equal(current.decision.phase, 'combat_play');
      assert.deepEqual(queue(coldPolicy(current)), empty);

      const legacy = structuredClone(raw);
      delete legacy.autospire.visible_queue;
      const legacyProjection = project(legacy);
      assert.deepEqual(queue(legacyProjection.observation), absent);
      assert.deepEqual(legacyProjection.actions, current.actions);
    }
    assert.equal(frames.health_hidden.autospire.health_bar_cues_source, undefined);
    assert.equal(frames.selection.decision, 'card_select');
    assert.equal(frames.selection.autospire.health_bar_cues_source, 'native_health_bar_v1');
    assert.equal(typeof frames.recovered.recovered_from, 'string');
    for (const label of ['selection', 'busy', 'faulted', 'recovered']) {
      assert.equal(Object.hasOwn(frames[label].autospire, 'visible_queue'), false);
      assert.deepEqual(queue(project(frames[label]).observation), absent);
    }
  });
