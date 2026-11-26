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
const unknown = { state: 'unknown' };
const inapplicable = { state: 'not_applicable' };
const source = 'native_health_bar_v1';

function fixture() {
  const state = {
    type: 'decision', decision: 'combat_play', round: 1, energy: 3, max_energy: 3,
    player: { hp: 9, max_hp: 30, block: 0, gold: 40, deck: [] },
    context: { act: 1, floor: 2, ascension: 0, room_type: 'Monster' },
  };
  const enemy = (ref, index, hp_visibility, hp, max_hp) => ({
    ref, index, kind: 'MONSTER.TEST', hp_visibility, hp, max_hp, block: 0,
  });
  const enemies = [
    enemy('visible', 0, 'numbers', 9, 20),
    enemy('empty', 1, 'numbers', 15, 20),
    enemy('hidden', 2, 'hidden', null, null),
    enemy('infinite', 3, 'infinite_with_numbers', 16, 20),
    enemy('infinite-unlabelled', 4, 'infinite_without_numbers', null, null),
    enemy('legacy', 5, undefined, 1, 5),
  ];
  const pets = [
    { ref: 'pet', kind: 'MONSTER.OSTY', alive: true, hp_visibility: 'numbers', hp: 3, max_hp: 6, block: 0 },
    { ref: 'dead-pet', kind: 'MONSTER.OSTY', alive: false, hp_visibility: 'dead', hp: null, max_hp: null, block: 0 },
  ];
  const effects = [{ ref: 'poison', kind: 'POWER.POISON_POWER', owner: 'visible', amount: 100,
    stack_type: 'Counter', power_type: 'Debuff', stats: [] }];
  const autospire = {
    schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
    revision: 'health-bar', character: 'CHARACTER.NECROBINDER', card_ref_scope: 'combat_decision_v1',
    cards: [], relics: [], potions: [], map: [], enemies, pets, effects,
    legal_actions: [{ parameters: [], command: { cmd: 'action', action: 'end_turn', args: {} } }],
  };
  return { ...state, autospire };
}

function project(frame) {
  const decision = readCliDecision(frame);
  const binding = bindCliActions(decision);
  return { observation: projectCliObservation(decision, binding), actions: binding.actions, decision };
}

function coldPolicy({ observation, actions, decision }) {
  const snapshot = { schema: 'scene-action-v2', decision: { run_id: 'health-bar', revision: 0 },
    publication_id: 'a'.repeat(64), catalog_id: 'b'.repeat(64), observation, actions,
    ...(decision.card_ref_scope && { card_ref_scope: decision.card_ref_scope }),
  };
  const saved = JSON.parse(JSON.stringify(createSharedAssetStore().writeSnapshot(snapshot)));
  const records = new Map(saved.assets.map(asset => [asset.id, asset]));
  assert.ok(saved.assets.some(asset => asset.kind === 'deck'));
  const restored = createSharedAssetStore({ readAsset: id => records.get(id) }).readSnapshot(saved.snapshot);
  assert.deepEqual(restored, snapshot);
  return createCliHistory(restored).policyInputSource().observation;
}

const enemies = observation => observation.scene.battle.value.enemies.value;
const pets = observation => observation.player.combat.value.pets.value;

function certified() {
  const result = fixture();
  const { autospire } = result;
  autospire.health_bar_cues_source = source;
  autospire.player_health = { hp_visibility: 'numbers', lethal_cues: ['poison'] };
  autospire.enemies[0].lethal_cues = ['doom'];
  autospire.enemies[1].lethal_cues = [];
  autospire.pets[0].lethal_cues = ['poison'];
  return result;
}

function selectionFrame(frame, ui = 'grid') {
  const { autospire } = frame;
  frame.decision = 'card_select';
  autospire.combat_pile_inspection = 'available';
  autospire.cards = [{
    ref: 'candidate', index: ui === 'hand' ? 0 : null, zone: ui === 'hand' ? 'hand' : 'offer',
    kind: 'CARD.DEFEND_NECROBINDER', card_type: 'Skill', rarity: 'Basic', target_type: 'Self', upgrade: 0,
    cost: 1, cost_kind: 'fixed', star_cost: null, star_cost_kind: 'not_applicable',
    keywords: [], enchantment: null, affliction: null, stats: [],
  }];
  autospire.prompt = {
    kind: 'card_select', source: 'initiating_action', candidates: [{ ref: 'candidate', index: 0 }],
    min_select: 0, max_select: 1, selection_order_schema: 'autospire-selection-order-v3',
    selection_ui: ui, selection_order: 'unordered', allow_repeated: false, cancelable: false, parameter_role: 'selected',
  };
  autospire.legal_actions = [];
  return frame;
}

test('older observations never infer a warning from a visible Power badge or hidden health', () => {
  const legacy = fixture();
  legacy.player.lethal_cues = ['doom'];
  legacy.enemies = [{ index: 0, lethal_cues: ['poison'] }];
  const observation = coldPolicy(project(legacy));
  assert.deepEqual(observation.player.lethal_cues, absent);
  assert.deepEqual(enemies(observation).map(row => row.lethal_cues), Array(6).fill(absent));
  assert.deepEqual(pets(observation).map(row => row.lethal_cues), [absent, inapplicable]);
  assert.deepEqual(enemies(observation)[2].hp, unknown);
  assert.deepEqual(enemies(observation)[3].hp, known(16));
  assert.deepEqual(enemies(observation)[4].hp, unknown);
  assert.deepEqual(enemies(observation)[5].hp, absent);
  assert.equal(enemies(observation)[0].powers.value[0].amount.value, 100);
});

test('attested health colors stay on their own entities and known-empty remains distinct', () => {
  const result = certified();
  const projected = project(result);
  result.autospire.player_health.lethal_cues[0] = 'doom';
  result.autospire.enemies[0].lethal_cues.length = 0;
  const observation = coldPolicy(projected);
  assert.equal(observation.scene.type, 'combat');
  assert.deepEqual(observation.player.hp_display, known('normal'));
  assert.deepEqual(observation.player.hp, known(9));
  assert.deepEqual(observation.player.lethal_cues, known(['poison']));
  assert.deepEqual(enemies(observation).map(row => row.lethal_cues),
    [known(['doom']), known([]), absent, absent, absent, absent]);
  assert.deepEqual(pets(observation).map(row => row.lethal_cues), [known(['poison']), inapplicable]);
  assert.deepEqual(pets(observation)[0].hp, known(3));
});

test('the scope marker alone cannot turn unsupported or recovered rows into known empty warnings', () => {
  const result = fixture();
  result.autospire.health_bar_cues_source = source;
  const unsupported = project(result).observation;
  assert.deepEqual(unsupported.player.lethal_cues, absent);
  assert.deepEqual(enemies(unsupported)[0].lethal_cues, absent);
  const recovered = project({ ...certified(), recovered_from: 'diagnostic' }).observation;
  assert.deepEqual(recovered.player.hp_display, absent);
  assert.deepEqual(recovered.player.lethal_cues, absent);
  assert.deepEqual(enemies(recovered)[0].lethal_cues, absent);
  assert.deepEqual(pets(recovered)[0].lethal_cues, absent);
});

test('a certified hand or grid Peek retains same-decision health bars through the model input', () => {
  for (const ui of ['hand', 'grid']) {
    const result = selectionFrame(certified(), ui);
    const current = project(result);
    const observation = coldPolicy(current);
    assert.equal(observation.scene.type, 'card_select');
    assert.equal(observation.scene.selection.ui, ui);
    assert.deepEqual(observation.scene.selection.source, known('initiating_action'));
    assert.deepEqual(observation.player.lethal_cues, known(['poison']));
    assert.deepEqual(enemies(observation)[0].lethal_cues, known(['doom']));
    assert.deepEqual(enemies(observation)[1].lethal_cues, known([]));
    assert.deepEqual(pets(observation)[0].lethal_cues, known(['poison']));
    const older = project(selectionFrame(fixture(), ui));
    assert.deepEqual(enemies(older.observation)[0].lethal_cues, absent);
    assert.deepEqual(current.actions, older.actions);
    const recovered = project({ ...result, recovered_from: 'diagnostic' }).observation;
    assert.deepEqual(recovered.player.lethal_cues, absent);
    assert.deepEqual(enemies(recovered)[0].lethal_cues, absent);
  }
});

test('the health source does not attest a blocked Peek or a reward selection', () => {
  for (const inspection of [undefined, 'blocked', 'unknown']) {
    const result = selectionFrame(certified());
    result.autospire.combat_pile_inspection = inspection;
    assert.throws(() => project(result), /invalid native health bar warning source/);
  }
  const reward = selectionFrame(certified());
  reward.decision = 'card_reward';
  reward.autospire.prompt = { kind: 'card_reward', source: 'take_reward',
    candidates: [{ ref: 'candidate', index: 0 }], alternatives: [], min_select: 1, max_select: 1 };
  reward.autospire.legal_actions = [{ parameters: [{ role: 'reward_card', ref: 'candidate' }],
    command: { cmd: 'action', action: 'select_card_reward', args: { card_index: 0 } },
  }];
  assert.throws(() => project(reward), /invalid native health bar warning source/);
});

test('native warnings reject detached, malformed or obscured label claims', () => {
  for (const change of [
    frame => { delete frame.autospire.health_bar_cues_source; },
    frame => { frame.autospire.health_bar_cues_source = 'unknown'; },
    frame => { frame.autospire.player_health = null; },
    frame => { delete frame.autospire.player_health.lethal_cues; },
    frame => { frame.autospire.player_health.forecast = 32; },
    frame => { frame.player.hp = 0; },
    frame => { frame.autospire.enemies[2].lethal_cues = []; },
    frame => { frame.autospire.enemies[3].lethal_cues = ['doom']; },
    frame => { frame.autospire.enemies[4].lethal_cues = []; },
    frame => { frame.autospire.enemies[5].lethal_cues = ['poison']; },
    frame => { frame.autospire.pets[1].lethal_cues = []; },
  ]) {
    const result = certified();
    change(result);
    assert.throws(() => project(result), /native .*health bar/);
  }
  for (const cues of [null, {}, 'doom', ['lethal'], ['poison', 'doom'], ['poison', 'poison']]) {
    const result = certified();
    result.autospire.enemies[0].lethal_cues = cues;
    assert.throws(() => project(result), /native health bar warning/);
  }
  const terminal = certified();
  terminal.decision = 'game_over';
  terminal.victory = true;
  terminal.autospire.legal_actions = [];
  assert.throws(() => project(terminal), /invalid native health bar warning source/);
});

const nativeFixture = process.env.AUTOSPIRE_HEALTH_BAR_CUES_FIXTURE;
const gameSha = '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4';
test('actual health bar colors survive cold model input',
  { skip: !nativeFixture }, () => {
    const capture = parseObservationFixture(readFileSync(nativeFixture, 'utf8'));
    assert.equal(capture.runtime_identity.game.sha256, gameSha);
    const cases = {
      empty: [known([]), known([]), known([])],
      doom_after_poison: [known(['poison']), known(['doom']), known(['doom'])],
      accelerant_poison_priority: [known(['poison']), known(['poison']), known(['doom'])],
      intangible: [known(['poison']), known([]), known(['doom'])],
      unsupported_poison: [absent, absent, known(['doom'])],
      infinite_with_numbers: [known(['poison']), absent, known(['doom'])],
      infinite_without_numbers: [known(['poison']), absent, known(['doom'])],
      dead_pet: [known(['poison']), known(['poison']), inapplicable],
      overlay: [absent, absent, inapplicable],
    };
    for (const [name, expected] of Object.entries(cases)) {
      const raw = capture['standard'][name];

      const observation = coldPolicy(project(raw));
      const [foe] = enemies(observation);
      const owner = observation.player;
      const osty = pets(observation).find(pet => pet.definition.value === 'MONSTER.OSTY');
      const byrdpip = pets(observation).find(pet => pet.definition.value === 'MONSTER.BYRDPIP');
      assert.equal(observation.scene.type, name === 'overlay' ? 'card_select' : 'combat');
      assert.deepEqual([owner.lethal_cues, foe.lethal_cues, osty.lethal_cues], expected, name);
      assert.deepEqual(byrdpip.lethal_cues, absent);
      assert.deepEqual(byrdpip.hp, unknown);
      if (name === 'doom_after_poison') {
        assert.deepEqual(foe.hp, known(5));
        assert.deepEqual(foe.powers.value.find(power => power.definition.value === 'POWER.DOOM_POWER').amount, known(2));
      }
      if (name === 'infinite_with_numbers') {
        assert.deepEqual(foe.hp_display, known(name));
        assert.deepEqual(foe.hp, known(5));
      }
      if (name === 'infinite_without_numbers') {
        assert.deepEqual(foe.hp_display, known(name));
        assert.deepEqual(foe.hp, unknown);
      }
    }
  });

const peekFixture = process.env.AUTOSPIRE_HEALTH_BAR_PEEK_CUES_FIXTURE;
test('real Discovery, hand and grid Peek retain the current combat health labels',
  { skip: !peekFixture }, () => {
    const capture = parseObservationFixture(readFileSync(peekFixture, 'utf8'));
    assert.equal(capture.runtime_identity.game.sha256, gameSha);
    const cases = {
      simple_grid_overlay: ['grid', 'available', known([]), known([])],
      overlay: ['grid', 'available', known(['poison']), inapplicable],
      hand_overlay: ['hand', 'available', known(['poison']), inapplicable],
      combat_pile_overlay: ['grid', 'available', known(['poison']), inapplicable],
      blocked_overlay: ['grid', 'blocked', absent, inapplicable],
    };
    for (const [name, [ui, peek, verdict, ostyVerdict]] of Object.entries(cases)) {
      const raw = capture['standard'][name];

      assert.equal(raw.autospire.health_bar_cues_source, peek === 'available' ? source : undefined);
      if (name === 'overlay') assert.equal(raw.autospire.prompt.source, 'CARD.DISCOVERY');
      const current = project(raw);
      const observation = coldPolicy(current);
      assert.equal(observation.scene.type, 'card_select');
      assert.equal(observation.scene.selection.ui, ui);
      assert.deepEqual(observation.player.combat.value.pile_inspection, known(peek));
      assert.deepEqual(observation.player.lethal_cues, verdict, name);
      assert.deepEqual(enemies(observation)[0].lethal_cues, verdict, name);
      const osty = pets(observation).find(pet => pet.definition.value === 'MONSTER.OSTY');
      const byrdpip = pets(observation).find(pet => pet.definition.value === 'MONSTER.BYRDPIP');
      assert.deepEqual(osty.lethal_cues, ostyVerdict);
      assert.deepEqual(byrdpip.lethal_cues, absent);
      if (peek === 'available') {
        const unmarked = structuredClone(raw);
        delete unmarked.autospire.health_bar_cues_source;
        delete unmarked.autospire.player_health;
        for (const row of [...unmarked.autospire.enemies, ...unmarked.autospire.pets]) delete row.lethal_cues;
        const legacy = project(unmarked);
        assert.deepEqual(legacy.actions, current.actions);
        assert.deepEqual(legacy.observation.player.lethal_cues, absent);
      }
    }
  });
