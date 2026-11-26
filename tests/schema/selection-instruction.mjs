import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const absent = { state: 'not_provided' };
const known = value => ({ state: 'known', value });
const activeGame = '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4';
const modes = ['ordinary', 'compact'];
const text = field => field.value.map(run => run.text ?? '').join('');
const highlighted = field => field.value.filter(run => run.emphasis === 'highlight').map(run => run.text);

function fixture({ ui = 'hand', zone = 'hand', evidence = {} } = {}) {
  const state = { type: 'decision', decision: 'card_select', energy: 2, max_energy: 3,
    player: { hp: 70, max_hp: 80, block: 0, gold: 0, max_potion_count: 3, deck: [] },
    context: { act: 1, floor: 2, ascension: 0, room_type: 'Monster' } };
  const cards = ['first', 'second'].map((ref, index) => ({
    ref, index, zone, kind: 'CARD.STRIKE_IRONCLAD', card_type: 'Attack', rarity: 'Basic',
    target_type: 'AnyEnemy', upgrade: 0, cost: 1, cost_kind: 'fixed',
    star_cost: null, star_cost_kind: 'not_applicable', keywords: [], enchantment: null, affliction: null, stats: [],
  }));
  return { ...state, autospire: {
    revision: 'selection-instruction', schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
    character: 'CHARACTER.IRONCLAD', card_ref_scope: 'combat_decision_v1', combat_pile_inspection: 'blocked',
    cards, enemies: [], effects: [], relics: [], potions: [], map: [], legal_actions: [],
    prompt: {
      kind: 'card_select', source: 'CARD.DECISIONS_DECISIONS', min_select: 0, max_select: 2, cancelable: false,
      allow_repeated: false, parameter_role: 'selected', selection_order_schema: 'autospire-selection-order-v3',
      selection_ui: ui, selection_order: 'unordered', candidates: cards.map(({ ref }, index) => ({ ref, index })), ...evidence,
    },
  } };
}

function project(frame) {
  const decision = readCliDecision(frame);
  const binding = bindCliActions(decision);
  return { observation: projectCliObservation(decision, binding), actions: binding.actions, binding, decision };
}

function coldPolicy({ observation, actions, decision }) {
  const snapshot = { schema: 'scene-action-v2', decision: { run_id: 'native-selection-instruction', revision: 0 },
    publication_id: 'a'.repeat(64), catalog_id: 'b'.repeat(64), observation, actions,
    ...(decision.card_ref_scope && { card_ref_scope: decision.card_ref_scope }),
  };
  const saved = JSON.parse(JSON.stringify(createSharedAssetStore().writeSnapshot(snapshot)));
  const records = new Map(saved.assets.map(asset => [asset.id, asset]));
  assert.ok(saved.assets.some(asset => asset.kind === 'deck'));
  const restored = createSharedAssetStore({ readAsset: id => records.get(id) }).readSnapshot(saved.snapshot);
  assert.deepEqual(restored, snapshot);
  const policy = createCliHistory(restored).policyInputSource();
  assert.ok(policy, 'the policy input must retain the projected selection');
  return policy;
}

function route(projected, selected) {
  return projected.binding.route({ operation: 'choose', control: 'submit', selected }, projected.decision.revision);
}

test('the current picker exposes its formatted instruction without changing the source or route', () => {
  const hand_instruction = 'Choose up to [blue]2[/blue] cards to [gold]Exhaust[/gold].';
  const combat_pile_instruction = 'Choose up to [blue]2[/blue] cards to put into [gold]Hand[/gold].';
  for (const [ui, zone, evidence, emphasis] of [
  ['hand', 'hand', { hand_instruction }, 'Exhaust'],
  ['grid', 'offer', { combat_pile_instruction }, 'Hand'],
  ]) {
  const current = project(fixture({ ui, zone, evidence }));
  const legacy = project(fixture({ ui, zone }));
  const input = coldPolicy(current);
  const selection = input.observation.scene.selection;
  assert.equal(selection.ui, ui);
  assert.deepEqual(selection.source, known('CARD.DECISIONS_DECISIONS'));
  assert.deepEqual(highlighted(selection.instruction), ['2', emphasis]);
  assert.deepEqual(legacy.observation.scene.selection.instruction, absent);
  assert.deepEqual(input.actions, legacy.actions);
  assert.deepEqual(route(current, ['second']), route(legacy, ['second']));
  assert.deepEqual(route(current, []), { cmd: 'action', action: 'select_cards', args: { indices: '' } });
  if (ui === 'grid') {
    assert.ok(selection.candidates.every(card => card.kind === 'inline'));
    assert.deepEqual(input.observation.player.combat.value.discard, { state: 'unknown' });
  }
  }
});

test('partial, conflicting and wrongly scoped native instructions are rejected', () => {
  const hand_instruction = 'Choose a card.';
  const combat_pile_instruction = 'Choose a card from the pile.';
  for (const evidence of [
    { hand_instruction, combat_pile_instruction },
    { combat_pile_instruction },
    { hand_instruction: null },
    { hand_instruction: '' },
    { hand_instruction: 1 },
    { hand_instruction: 'Choose {Cards} cards.' },
    { hand_instruction, enchantment_selection: {} },
    { hand_instruction, transform_previews: {} },
  ]) assert.throws(() => project(fixture({ evidence })), /native selection instruction/);
  assert.throws(() => project(fixture({ ui: 'grid', zone: 'deck', evidence: { combat_pile_instruction } })),
    /native selection instruction/);
  assert.throws(() => project(fixture({ ui: 'grid', zone: 'offer', evidence: { hand_instruction } })),
    /native selection instruction/);
  const mixed = fixture({ ui: 'grid', zone: 'offer', evidence: { combat_pile_instruction } });
  mixed.autospire.cards[1].zone = 'play';
  assert.throws(() => project(mixed), /native selection instruction/);
});

function concealedDrawGrid({ inspection, displayOrder } = {}) {
  const frame = fixture({ ui: 'grid', zone: 'offer', evidence: {
    combat_pile_instruction: 'Choose a card to [gold]Exhaust[/gold].',
    candidate_display_order_known: displayOrder,
  } });
  const { autospire } = frame;
  autospire.combat_pile_inspection = inspection;
  for (const card of autospire.cards) card.index = null;
  autospire.prompt.candidates = [{ ref: 'second', index: 0 }, { ref: 'first', index: 1 }];
  return frame;
}

test('scoped detached pile candidates keep their own display order without granting full pile visibility', () => {
  for (const [inspection, displayOrder] of [
  ['unknown', true], ['unknown', false], ['blocked', true],
  ]) {
  const frame = concealedDrawGrid({ inspection, displayOrder });
  const result = project(frame);
  const { observation } = coldPolicy(result);
  const { selection } = observation.scene;
  const combat = observation.player.combat.value;
  const unavailable = { state: inspection === 'unknown' ? 'not_provided' : 'unknown' };
  assert.deepEqual([combat.draw, combat.discard, combat.exhaust], [unavailable, unavailable, unavailable]);
  assert.deepEqual(combat.pile_inspection, inspection === 'unknown' ? { state: 'unknown' } : known('blocked'));
  assert.deepEqual(observation.card_refs, []);
  assert.equal(selection.candidate_display_order, displayOrder ? 'native' : 'unverified');
  assert.deepEqual(highlighted(selection.instruction), ['Exhaust']);
  assert.deepEqual(selection.candidates.map(use => [use.kind, use.card.zone, use.card.key]),
    [['inline', 'offer', 'second'], ['inline', 'offer', 'first']]);
  assert.ok(selection.candidates.every(use => use.card.description.position.state === 'not_applicable'));
  assert.deepEqual(route(result, ['first']), { cmd: 'action', action: 'select_cards', args: { indices: '1' } });

  delete frame.autospire.prompt.combat_pile_instruction;
  const untranslated = project(frame).observation.scene.selection;
  assert.deepEqual(untranslated.instruction, absent);
  assert.equal(untranslated.candidate_display_order, selection.candidate_display_order);
  frame.autospire.prompt.combat_pile_instruction = 'Choose a card.';
  delete frame.autospire.prompt.candidate_display_order_known;
  assert.equal(project(frame).observation.scene.selection.candidate_display_order, undefined);
  }
});

test('detached grid claims require a current scoped combat and a matching inspection boundary', () => {
  for (const change of [
    frame => { delete frame.autospire.card_ref_scope; },
    frame => { frame.recovered_from = 'diagnostic'; },
    frame => { frame.autospire.combat_pile_inspection = 'available'; },
    frame => { delete frame.autospire.combat_pile_inspection; },
    frame => { frame.autospire.prompt.selection_ui = 'hand'; },
    frame => { frame.autospire.cards[1].zone = 'draw'; },
  ]) {
    const frame = concealedDrawGrid({ inspection: 'unknown', displayOrder: true });
    change(frame);
    assert.throws(() => project(frame), /invalid draw selection display-order evidence/);
    delete frame.autospire.prompt.candidate_display_order_known;
    assert.throws(() => project(frame), /native selection instruction|unpublished card candidate/);
  }
  for (const zone of ['hand', 'play']) {
    const frame = fixture({ ui: 'grid', zone, evidence: { combat_pile_instruction: 'Choose a card.' } });
    assert.equal(text(coldPolicy(project(frame)).observation.scene.selection.instruction), 'Choose a card.');
  }
});

function nativeCase(directory, mode) {
  const saved = parseObservationFixture(readFileSync(join(directory, mode + '.json'), 'utf8'));
  assert.equal(saved.identity.game.sha256, activeGame);
  return saved;
}

function candidateDefinitions(frame) {
  const cards = new Map(frame.autospire.cards.map(({ ref, kind }) => [ref, kind]));
  return frame.autospire.prompt.candidates.map(row => cards.get(row.ref)).sort();
}

function checkedNative(frame, field, ui) {

  const current = project(frame);
  const selection = coldPolicy(current).observation.scene.selection;
  assert.equal(selection.ui, ui);
  assert.deepEqual(selection.source, known(frame.autospire.prompt.source));
  const unmarked = structuredClone(frame);
  delete unmarked.autospire.prompt[field];
  const older = project(unmarked);
  assert.deepEqual(older.observation.scene.selection.instruction, absent);
  assert.deepEqual(current.actions, older.actions);
  assert.deepEqual(current.observation.scene.selection.candidates, older.observation.scene.selection.candidates);
  return { current, selection };
}

const pileFixture = process.env.AUTOSPIRE_COMBAT_PILE_INSTRUCTION_FIXTURE;
test('real combat pile instructions distinguish identical candidates and retain their rendered limits',
  { skip: !pileFixture }, () => {
    for (const mode of modes) {
      const frames = nativeCase(pileFixture, mode);
      const selection = key => checkedNative(frames[key], 'combat_pile_instruction', 'grid').selection;
      const compact = mode === 'compact';
      const cleanse = selection('cleanse');
      const seance = selection('seance');
      assert.equal(cleanse.candidates.length, 4);
      assert.equal(seance.candidates.length, 4);
      assert.deepEqual(candidateDefinitions(frames.cleanse), candidateDefinitions(frames.seance));
      assert.ok(highlighted(cleanse.instruction).includes(compact ? '消耗' : 'Exhaust'));
      assert.ok(highlighted(seance.instruction).includes(compact ? '变化' : 'Transform'));
      assert.match(text(selection('dredge').instruction), /3/);
      assert.match(text(selection('fury').instruction), compact ? /至多2/ : /up to 2/);
      for (const key of ['missing', 'other_grid']) {
        const current = selection(key);
        assert.equal(current.candidates.length, 4);
        assert.deepEqual(current.instruction, absent);
      }
    }
  });

const handFixture = process.env.AUTOSPIRE_HAND_INSTRUCTION_FIXTURE;
test('real hand instructions follow their current nested owner, including optional and automatic selections',
  { skip: !handFixture }, () => {
    for (const mode of modes) {
      const frames = nativeCase(handFixture, mode);
      const read = key => checkedNative(frames[key], 'hand_instruction', 'hand');
      const compact = mode === 'compact';
      assert.ok(highlighted(read('transfigure').selection.instruction).includes(compact ? '重放' : 'Replay'));
      assert.ok(highlighted(read('begone').selection.instruction).includes(compact ? '变化' : 'Transform'));
      assert.ok(highlighted(read('discard').selection.instruction).includes(compact ? '丢弃' : 'Discard'));
      const purity = read('purity');
      assert.equal(purity.selection.candidates.length, 1);
      assert.equal(purity.selection.minimum, 0);
      assert.equal(purity.selection.maximum, 1);
      assert.match(text(purity.selection.instruction), compact ? /最多3/ : /up to 3/);
      assert.deepEqual(route(purity.current, []), { cmd: 'action', action: 'select_cards', args: { indices: '' } });
      const outer = read('nested_outer').selection;
      const inner = read('nested_inner');
      assert.deepEqual(outer.source, known('CARD.DECISIONS_DECISIONS'));
      assert.deepEqual(inner.selection.source, outer.source);
      assert.match(text(outer.instruction), compact ? /技能/ : /Skill/);
      assert.match(text(inner.selection.instruction), compact ? /最多3.*消耗/ : /up to 3.*Exhaust/);
      assert.deepEqual(route(inner.current, []), { cmd: 'action', action: 'select_cards', args: { indices: '' } });
      assert.equal(text(read('upgrade').selection.instruction), compact ? '确认要升级的牌' : 'Confirm Card to Upgrade');
      assert.deepEqual(read('missing').selection.instruction, absent);
      for (const key of ['automatic', 'upgrade_zero', 'upgrade_one']) {
        assert.equal(frames[key].autospire.prompt, undefined);
        assert.equal(project(frames[key]).observation.scene.selection, undefined);
      }
    }
  });
