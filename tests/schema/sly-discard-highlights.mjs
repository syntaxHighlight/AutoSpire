import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import { compileActionCodec } from '../../src/schema/action-codec.mjs';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const known = value => ({ state: 'known', value });
const absent = { state: 'not_provided' };
const select = (...selected) => ({ operation: 'choose', control: 'submit', selected });

function fixture() {
  const state = { type: 'decision', decision: 'card_select', player: { hp: 70, max_hp: 80, deck: [] },
    energy: 2, max_energy: 3, context: { act: 1, floor: 2, ascension: 0, room_type: 'Monster' } };
  const cards = ['first', 'second', 'ordinary', 'noncandidate'].map((ref, index) => ({
    ref, index, zone: 'hand', kind: index === 2 ? 'CARD.DEFEND_SILENT' : 'CARD.TACTICIAN',
    card_type: 'Skill', rarity: index === 2 ? 'Basic' : 'Uncommon', target_type: 'Self',
    upgrade: 0, cost: [2, 3, 1, 3][index], cost_kind: 'fixed',
    star_cost_kind: 'not_applicable', keywords: index === 2 ? [] : ['Sly'],
    sly_this_turn: index !== 2, can_play: false, stats: [],
  }));
  return { ...state, autospire: {
    revision: 'sly-discard', schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
    character: 'CHARACTER.SILENT', card_ref_scope: 'combat_decision_v1', combat_pile_inspection: 'available',
    cards, enemies: [], effects: [], relics: [], potions: [], map: [], legal_actions: [],
    prompt: {
      kind: 'card_select', source: 'POTION.GAMBLERS_BREW', min_select: 0, max_select: 3, cancelable: false,
      allow_repeated: false, parameter_role: 'selected', selection_order_schema: 'autospire-selection-order-v3',
      selection_ui: 'hand', selection_order: 'ordered',
      candidates: cards.slice(0, 3).map(({ ref }, index) => ({ ref, index })),
      sly_gold_candidates: ['second'],
    },
  } };
}

function project(frame) {
  const decision = readCliDecision(frame);
  const binding = bindCliActions(decision);
  const observation = projectCliObservation(decision, binding);
  return { observation, binding, decision };
}

function coldPolicy({ observation, binding, decision }) {
  const snapshot = { schema: 'scene-action-v2', decision: { run_id: 'sly-discard', revision: 0 },
    publication_id: 'a'.repeat(64), catalog_id: 'b'.repeat(64), observation, actions: binding.actions,
    ...(decision.card_ref_scope && { card_ref_scope: decision.card_ref_scope }) };
  const saved = JSON.parse(JSON.stringify(createSharedAssetStore().writeSnapshot(snapshot)));
  const reader = createSharedAssetStore({ assets: saved.assets });
  return createCliHistory(reader.readSnapshot(saved.snapshot)).policyInputSource();
}

test('Sly gold identifies individual hand candidates without altering routes or card facts', () => {
  const frame = fixture();
  const current = project(frame);
  const { observation, actions } = coldPolicy(current);
  const selection = observation.scene.selection;
  assert.deepEqual(selection.sly_gold_candidates, known(['second']));
  assert.deepEqual(selection.instruction, absent);
  const [first, second] = observation.player.combat.value.hand.value;
  assert.deepEqual(first.description.definition, second.description.definition);
  assert.deepEqual(first.description.can_play, known(false));
  assert.deepEqual(second.description.can_play, known(false));
  assert.deepEqual(first.description.sly_this_turn, known(true));
  assert.deepEqual(second.description.sly_this_turn, known(true));

  const gold = frame.autospire.prompt.sly_gold_candidates;
  const bothGold = structuredClone(frame);
  bothGold.autospire.cards[0].cost = 3;
  bothGold.autospire.prompt.sly_gold_candidates = ['first', 'second'];
  const both = project(bothGold);
  assert.deepEqual(both.observation.scene.selection.sly_gold_candidates, known(['first', 'second']));
  assert.deepEqual(both.binding.actions, actions);
  frame.autospire.prompt.sly_gold_candidates = [];
  const empty = coldPolicy(project(frame));
  assert.deepEqual(empty.observation.scene.selection.sly_gold_candidates, known([]));
  delete frame.autospire.prompt.sly_gold_candidates;
  const legacy = project(frame);
  assert.deepEqual(coldPolicy(legacy).observation.scene.selection.sly_gold_candidates, absent);
  assert.deepEqual(current.observation.player, legacy.observation.player);
  assert.deepEqual(current.observation.scene.selection.candidates, legacy.observation.scene.selection.candidates);
  assert.deepEqual(actions, legacy.binding.actions);
  assert.deepEqual(empty.actions, actions);
  const codec = compileActionCodec({ schema: 'scene-action-v2', decision: { run_id: 'sly', revision: 0 },
    catalog_id: 'catalog', publication_id: 'publication', observation, actions });
  for (const keys of [[], ['first'], gold, ['second', 'first']]) {
    const action = select(...keys);
    assert.deepEqual(codec.decode(codec.encode(action)), action);
    assert.deepEqual(current.binding.route(action, current.decision.revision),
      legacy.binding.route(action, legacy.decision.revision));
  }
  assert.deepEqual(current.binding.route(select('second', 'first'), current.decision.revision),
    { cmd: 'action', action: 'select_cards', args: { indices: '1,0' } });
});

test('Sly gold rejects malformed lists and references outside the current Sly hand candidates', () => {
  for (const malformed of [null, 'first', {}, [0], ['missing'], ['ordinary'], ['noncandidate'],
    ['first', 'first'], ['second', 'first']]) {
    const frame = fixture();
    frame.autospire.prompt.sly_gold_candidates = malformed;
    assert.throws(() => project(frame), /Sly gold/);
  }
  for (const change of [
    ({ prompt }) => { prompt.selection_ui = 'grid'; },
    ({ cards }) => { cards[0].zone = 'offer'; },
    ({ cards }) => { delete cards[1].sly_this_turn; },
  ]) {
    const frame = fixture();
    change(frame.autospire);
    assert.throws(() => project(frame), /Sly gold/);
  }
  const reward = fixture();
  const publication = reward.autospire;
  reward.decision = 'card_reward';
  publication.prompt = { kind: 'card_reward', min_select: 1, max_select: 1, alternatives: [],
    candidates: [{ ref: 'first', index: 0 }], sly_gold_candidates: ['first'] };
  publication.cards[0].zone = 'offer';
  publication.legal_actions = [{
    command: { cmd: 'action', action: 'select_card_reward', args: { card_index: 0 } },
    parameters: [{ role: 'reward_card', ref: 'first' }],
  }];
  assert.throws(() => project(reward), /Sly gold highlights outside a card selection/);
});

const nativeFixture = process.env.AUTOSPIRE_SLY_GOLD_FIXTURE;
test('native discard gold and its absence survive cold policy reads', { skip: !nativeFixture }, () => {
  const frames = parseObservationFixture(readFileSync(join(nativeFixture, 'ordinary' + '.json'), 'utf8'));
  assert.equal(frames.identity.game.sha256, '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4');
  for (const [name, indices] of Object.entries({ setup: [1, 2], survivor: [0, 1, 4], hook: [], mixed: [0], generic: undefined })) {
    const frame = frames[name];

    const { prompt } = frame.autospire;
    const gold = prompt.sly_gold_candidates;
    assert.deepEqual(gold, indices?.map(index => prompt.candidates[index].ref));
    const projected = project(frame);
    const policy = coldPolicy(projected);
    assert.deepEqual(policy.observation.scene.selection.sly_gold_candidates, gold === undefined ? absent : known(gold));
    const baseline = structuredClone(frame);
    delete baseline.autospire.prompt.sly_gold_candidates;
    const unmarked = project(baseline);
    assert.deepEqual(unmarked.observation.player, policy.observation.player);
    assert.deepEqual(unmarked.binding.actions, policy.actions);
    if (gold?.length) {
      const ref = gold[0];
      const index = prompt.candidates.find(row => row.ref === ref).index;
      const action = select(ref);
      assert.deepEqual(projected.binding.route(action, projected.decision.revision),
        { cmd: 'action', action: 'select_cards', args: { indices: String(index) } });
      assert.deepEqual(projected.binding.route(action, projected.decision.revision),
        unmarked.binding.route(action, unmarked.decision.revision));
    }
  }
});
