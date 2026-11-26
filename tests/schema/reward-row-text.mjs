import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { projectCliObservation, projectCliPublicFace } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const known = value => ({ state: 'known', value });
const absent = { state: 'not_provided' };
const plain = text => known([{ kind: 'text', text, emphasis: 'plain' }]);

function fixture() {
  const state = {
    type: 'decision', decision: 'reward_screen',
    player: { hp: 30, max_hp: 80, block: 0, gold: 0, deck: [] },
    context: { act: 1, floor: 2, ascension: 0, room_type: 'Monster' },
  };
  const rewards = [
    { ref: 'gold', kind: 'gold', enabled: true, amount: 17, display_text: '[gold]17[/gold] Gold' },
    { ref: 'potion', kind: 'potion', enabled: false, model_id: 'POTION.ENERGY_POTION', display_text: 'Energy Potion' },
    { ref: 'relic', kind: 'relic', enabled: true, model_id: 'RELIC.VAJRA', display_text: 'Vajra' },
    { ref: 'card', kind: 'card', enabled: true, display_text: 'Add a Card to your Deck' },
    { ref: 'card:a', kind: 'special_card', enabled: true, card: 'bash:a', display_text: 'Add Bash to your Deck' },
    { ref: 'card:b', kind: 'special_card', enabled: true, card: 'bash:b', display_text: '取回痛击' },
    { ref: 'remove', kind: 'card_removal', enabled: true, display_text: 'Remove a Card from your Deck' },
  ].map((row, index) => ({ ...row, index }));
  const cards = ['bash:a', 'bash:b'].map(ref => ({
    ref, zone: 'offer', index: null, kind: 'CARD.BASH', card_type: 'Attack', rarity: 'Basic', target_type: 'AnyEnemy',
    upgrade: 0, cost: 2, cost_kind: 'fixed', star_cost: null, star_cost_kind: 'not_applicable',
    keywords: [], enchantment: null, affliction: null, stats: [],
  }));
  const legal_actions = rewards.filter(reward => reward.enabled).map(row => ({
    parameters: [{ role: 'reward', ref: row.ref }],
    command: { cmd: 'action', action: 'take_reward', args: { reward_index: row.index } },
  }));
  legal_actions.push({ parameters: [], command: { cmd: 'action', action: 'leave_rewards', args: {} } });
  const autospire = {
    schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2', revision: 'reward-row-text',
    cards, rewards, legal_actions, character: 'CHARACTER.IRONCLAD', relics: [], potions: [], map: [],
  };
  return { ...state, autospire };
}

function project(raw) {
  const decision = readCliDecision(raw);
  const binding = bindCliActions(decision);
  const observation = projectCliObservation(decision, binding);
  return { observation, actions: binding.actions };
}

function coldPolicy(projected) {
  const snapshot = {
    schema: 'scene-action-v2', decision: { run_id: 'reward-row-text', revision: 0 },
    publication_id: 'a'.repeat(64), catalog_id: 'b'.repeat(64), ...projected,
  };
  const saved = JSON.parse(JSON.stringify(createSharedAssetStore().writeSnapshot(snapshot)));
  const records = new Map(saved.assets.map(asset => [asset.id, asset]));
  const restored = createSharedAssetStore({ readAsset: id => records.get(id) }).readSnapshot(saved.snapshot);
  const input = createCliHistory(restored).policyInputSource();
  assert.deepEqual(input.actions, projected.actions);
  return input.observation;
}

const rewardTips = observation => (observation.inspections.value ?? []).filter(tip => tip.source === 'potion_reward_hover');

test('only the displayed potion reward owns its primary tooltip and ordered extras', () => {
  const raw = fixture();
  const potion = raw.autospire.rewards.find(row => row.kind === 'potion');
  const legacy = project(raw);
  const primary = { kind: 'potion', model_id: potion.model_id, title: 'Energy Potion', description: 'Gain Energy.' };
  potion.potion_hover_tips = { complete: true, items: [primary] };
  assert.deepEqual(project(raw).actions, legacy.actions);
  assert.deepEqual(rewardTips(project(raw).observation)[0].subject, { kind: 'object', key: potion.ref });
  primary.model_id = 'POTION.BLOCK_POTION';
  assert.throws(() => project(raw), /unbound native potion reward hover/);
  primary.model_id = potion.model_id;
  potion.potion_hover_tips.items.push(primary);
  assert.throws(() => project(raw), /invalid native potion reward extra tip/);
  potion.potion_hover_tips.items.pop();
  raw.autospire.rewards[0].potion_hover_tips = potion.potion_hover_tips;
  assert.throws(() => project(raw), /displayed potion offer/);
});

const potionRewardFile = process.env.AUTOSPIRE_POTION_REWARD_HOVER_FIXTURE;
test('a full holder can inspect distinct offered bottles before claiming, including partial native localization',
  { skip: !potionRewardFile }, () => {
    const frames = parseObservationFixture(readFileSync(potionRewardFile, 'utf8'));
    for (const mode of ['ordinary', 'compact']) {
      const raw = frames[mode];
      const baseline = structuredClone(raw);
      for (const row of baseline.autospire.rewards) delete row.potion_hover_tips;
      const result = project(raw);
      assert.deepEqual(result.actions, project(baseline).actions);
      const offered = raw.autospire.rewards.filter(row => row.kind === 'potion');
      assert.ok(offered.every(row => row.enabled === false));
      const tips = rewardTips(coldPolicy(result));
      assert.deepEqual(tips.map(tip => tip.subject.key), offered.map(row => row.ref));
      assert.ok(tips.every(tip => tip.complete));
      assert.deepEqual(tips.slice(0, 2).map(tip => tip.tips[0].content.value.description.value.map(run => run.text).join('').match(/\d+/)[0]), ['13', '37']);
      assert.equal(tips[2].tips[1].card.definition.value, 'CARD.SHIV');
      assert.equal(tips[2].tips[1].card.upgrade.value, 1);
      const partial = rewardTips(coldPolicy(project(frames.partial[mode])));
      assert.ok(partial.every(tip => !tip.complete));
      assert.equal(partial[0].tips[0].content.value.title.state, 'not_provided');
      assert.deepEqual(partial[0].tips[0].content.value.description, tips[0].tips[0].content.value.description);
      assert.equal(partial[2].tips[0].content.value.description.state, 'not_provided');
      assert.deepEqual(partial[2].tips[1], tips[2].tips[1]);
      assert.equal(partial[3].tips[1].content.value.description.state, 'not_provided');
      const recovered = project(frames.recovered[mode]);
      assert.deepEqual(rewardTips(recovered.observation), []);
      assert.deepEqual(recovered.actions, result.actions);
      assert.deepEqual(rewardTips(project(frames.after[mode]).observation), []);
    }
  });


function rows(observation) {
  assert.equal(observation.scene.type, 'rewards');
  assert.equal(observation.scene.entries.state, 'known');
  return observation.scene.entries.value;
}

test('reward rows retain only their own rendered label in cold model input', () => {
  const raw = fixture();
  const projected = project(raw);
  const entries = rows(coldPolicy(projected));
  assert.deepEqual(entries.map(row => [row.key, row.display_text]), [
    ['gold', known([{ kind: 'text', text: '17', emphasis: 'highlight' }, { kind: 'text', text: ' Gold', emphasis: 'plain' }])],
    ['potion', plain('Energy Potion')], ['relic', plain('Vajra')], ['card', plain('Add a Card to your Deck')],
    ['card:a', plain('Add Bash to your Deck')], ['card:b', plain('取回痛击')], ['remove', plain('Remove a Card from your Deck')],
  ]);
  assert.deepEqual(entries[1].enabled, known(false));
  assert.deepEqual(entries[0].amount, known(17));
  assert.deepEqual(entries[3], { key: 'card', kind: 'card', enabled: known(true),
    display_text: plain('Add a Card to your Deck'), icon_variant: absent });
  assert.deepEqual(entries[4].card.card.description.definition, known('CARD.BASH'));
  assert.deepEqual(entries[5].card.card.description.definition, known('CARD.BASH'));
  assert.ok(!JSON.stringify(projected.observation.inspections).includes('取回痛击'));
});

const nativeFixture = process.env.AUTOSPIRE_REWARD_ROW_TEXT_FIXTURE;

test('native English and Chinese reward labels survive cold model input', { skip: !nativeFixture }, () => {
  const { ordinary, compact } = parseObservationFixture(readFileSync(nativeFixture, 'utf8'));
  for (const [raw, policy, expectedSpecialLabels] of [
    [ordinary, false, ['Add Strike+ to your deck.', 'Take your stolen card back.']],
    [compact, true, ['将打击+加入你的牌组。', '取回你被偷走的牌。']],
  ]) {

    const offered = raw.autospire.rewards;
    const entries = rows(coldPolicy(project(raw)));
    assert.ok(offered.some(row => typeof row.display_text === 'string'));
    assert.deepEqual(entries.map(row => row.key), offered.map(row => row.ref));
    for (const [index, row] of offered.entries()) {
      const title = projectCliPublicFace(row.display_text);
      const expected = title.state === 'known' ? title.value.value.title : absent;
      assert.deepEqual(entries[index].display_text, expected);
    }
    const special = offered.filter(row => row.kind === 'special_card');
    assert.ok(special.some((row, index) => special.slice(index + 1)
      .some(other => row.model_id === other.model_id && row.display_text !== other.display_text)));
    assert.deepEqual(entries.filter(row => row.kind === 'special_card').map(row => row.display_text.value[0].text).sort(),
      expectedSpecialLabels.sort());
  }
});

test('legacy frames keep absent labels and malformed reward labels fail at the authoritative row', () => {
  const raw = fixture();
  const current = project(raw);
  for (const row of raw.autospire.rewards) delete row.display_text;
  raw.rewards = [{ ref: 'gold', display_text: 'Non-authoritative label' }];
  raw.rewards = raw.rewards;
  const legacy = project(raw);
  assert.deepEqual(legacy.actions, current.actions);
  assert.ok(rows(coldPolicy(legacy)).every(row => row.display_text.state === absent.state));
  for (const value of [null, 17, {}, '', '   ']) {
    raw.autospire.rewards[0].display_text = value;
    assert.throws(() => project(raw), /invalid native reward display text/);
  }
});
