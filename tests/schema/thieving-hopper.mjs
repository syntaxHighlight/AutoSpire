import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { compileActionCodec } from '../../src/schema/action-codec.mjs';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createCliSession } from '../../src/schema/cli-session.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const known = value => ({ state: 'known', value });
const endTurn = { cmd: 'action', action: 'end_turn', args: {} };
const cardFace = () => ({
  kind: 'CARD.STRIKE_IRONCLAD', card_type: 'Attack', rarity: 'Basic', target_type: 'AnyEnemy',
  upgrade: 0, cost: 1, cost_kind: 'fixed', star_cost: null, star_cost_kind: 'not_applicable',
  keywords: [], replay_count: 0, name: 'Strike', description: 'Deal [gold]6[/gold] damage.',
});

function frame() {
  const state = { type: 'decision', decision: 'combat_play', player: { hp: 70, max_hp: 80, deck: [] },
    context: { act: 2, floor: 2, ascension: 0, room_type: 'Monster' } };
  return { ...state, autospire: {
    schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2', revision: 'hopper-test',
    character: 'CHARACTER.IRONCLAD', cards: [], potions: [], relics: [], visible_queue: [],
    enemies: [{ ref: 'hopper', index: 0, kind: 'MONSTER.THIEVING_HOPPER', slot: null }],
    effects: [],
    legal_actions: [{ command: endTurn, parameters: [] }],
  } };
}

const battle = observation => observation.scene.battle.value;
const read = raw => {
  const decision = readCliDecision(raw);
  return battle(projectCliObservation(decision, bindCliActions(decision)));
};

test('the current Hopper face requires a stable decision, visible owner and matching Swipe instances', () => {
  const raw = frame();
  const enemy = raw.autospire.enemies[0];
  const face = () => read(raw).enemies.value[0].held_card_faces;
  assert.equal(face(), undefined);
  enemy.held_card_faces = { source: 'native_local_swipe_v1', cards: [] };
  assert.deepEqual(face(), known([]));
  enemy.held_card_faces.cards = [cardFace()];
  assert.throws(face, /lack their current Swipe instance/);
  raw.autospire.effects.push({ kind: 'POWER.SWIPE_POWER', owner: 'different', ref: 'swipe', stats: [] });
  assert.throws(face, /lack their current Swipe instance/);
  raw.autospire.effects[0].owner = 'hopper';
  const healthy = face().value[0];
  assert.deepEqual(healthy.definition, known('CARD.STRIKE_IRONCLAD'));
  const absent = { state: 'not_provided' };
  const card = enemy.held_card_faces.cards[0];
  card.name = null;
  assert.deepEqual(face().value[0].face.value.value, { ...healthy.face.value.value, title: absent });
  card.description = null;
  assert.deepEqual(face().value[0], { ...healthy, face: absent });
  const decision = readCliDecision(raw);
  assert.deepEqual(bindCliActions(decision).route({ operation: 'end_turn' }, decision.revision), endTurn);
  assert.throws(() => read({ ...raw, recovered_from: 'end_turn' }), /Hopper held card scope/);
  delete raw.autospire.visible_queue;
  assert.throws(face, /Hopper held card scope/);
  raw.autospire.visible_queue = [];
  enemy.held_card_faces.cards[0].ref = 'private-address';
  assert.throws(face, /invalid native Hopper held card face/);
  enemy.held_card_faces.cards = [cardFace(), cardFace()];
  assert.throws(face, /lack their current Swipe instance/);
  enemy.held_card_faces.cards = [];
  enemy.kind = 'MONSTER.MAWLER';
  assert.throws(face, /Hopper held card scope/);
});

const capture = process.env.AUTOSPIRE_HOPPER_HELD_FIXTURE;
test('a live native steal becomes a detached face and remains outside the action domain and reward surface', { skip: !capture }, async () => {
  const raw = parseObservationFixture(readFileSync(capture, 'utf8'));
  assert.equal(raw.identity.game.sha256, '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4');
  for (const [mode, expectedName] of [['ordinary', 'Strike'], ['compact', '打击']]) {
    let calls = 0;
    const session = createCliSession({
      run_id: 'actual-hopper-move', initialFrame: raw.before[mode], catalog_id: 'a'.repeat(64),
      publication_id: raw.identity.headless.sha256, profile: { producer_id: raw.identity.headless.sha256 },
      send(command) { calls++; assert.deepEqual(command, endTurn); return raw.held[mode]; },
    });
    assert.ok(session.current, session.interruption?.detail);
    assert.deepEqual(battle(session.current.observation).enemies.value[0].held_card_faces, known([]));
    const turn = await session.submit({ request_id: 'hopper-steal', before: session.current.decision, action: { operation: 'end_turn' } });
    assert.equal(turn.receipt.status, 'advanced', turn.receipt.reason?.detail);
    assert.equal(calls, 1);
    const enemy = battle(session.current.observation).enemies.value[0];
    const held = enemy.held_card_faces;
    assert.equal(held.value.length, 1);
    assert.deepEqual(held.value[0].definition, known('CARD.STRIKE_IRONCLAD'));
    assert.deepEqual(held.value[0].face.value.value.title, known([{ kind: 'text', text: expectedName, emphasis: 'plain' }]));
    assert.deepEqual(held.value[0].upgrade, known(0));
    assert.equal(compileActionCodec(session.current).encode({ operation: 'use', source: held.value[0].definition.value, target: enemy.key }), null);
    assert.equal(raw.held[mode].autospire.rewards, undefined);
    assert.equal(raw[mode].autospire.enemies, null);
    const stored = JSON.parse(JSON.stringify(createSharedAssetStore().writeSnapshot(turn.receipt.next)));
    const restored = createSharedAssetStore({ assets: stored.assets }).readSnapshot(stored.snapshot);
    assert.deepEqual(battle(restored.observation).enemies.value[0].held_card_faces, held);
  }
  const healthy = read(raw.held.ordinary).enemies.value[0].held_card_faces.value[0];
  const absent = { state: 'not_provided' };
  for (const [key, expectedFace] of [
    ['title', { ...healthy.face.value.value, title: absent }],
    ['description', { ...healthy.face.value.value, description: absent }],
    ['missingTable', null],
  ]) {
    const degraded = read(raw.degraded[key]).enemies.value[0].held_card_faces.value[0];
    const face = expectedFace ? { ...healthy.face, value: { ...healthy.face.value, value: expectedFace } } : absent;
    assert.deepEqual(degraded, { ...healthy, face });
  }
});
