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

function fixture() {
  const state = { type: 'decision', decision: 'reward_screen', player: { hp: 30, max_hp: 80, deck: [] },
    context: { act: 1, floor: 2, ascension: 0, room_type: 'Monster' } };
  const rewards = [
    { ref: 'a', kind: 'card', enabled: true, icon_variant: 'rare' },
    { ref: 'b', kind: 'card', enabled: true },
    { ref: 'c', kind: 'gold', enabled: true, amount: 18 },
  ].map((row, index) => ({ ...row, index }));
  return { ...state, autospire: {
    schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2', revision: 'icon',
    character: 'CHARACTER.IRONCLAD', cards: [], relics: [], potions: [], map: [], rewards,
    legal_actions: rewards.map(row => ({ parameters: [{ role: 'reward', ref: row.ref }],
      command: { cmd: 'action', action: 'take_reward', args: { reward_index: row.index } } })),
  } };
}

function project(raw) {
  const decision = readCliDecision(raw);
  const binding = bindCliActions(decision);
  return { observation: projectCliObservation(decision, binding), actions: binding.actions,
    ...(decision.card_ref_scope && { card_ref_scope: decision.card_ref_scope }) };
}

function cold(projected) {
  const snapshot = { schema: 'scene-action-v2', decision: { run_id: 'card-reward-icons', revision: 0 },
    publication_id: 'a'.repeat(64), catalog_id: 'b'.repeat(64), ...projected };
  const packed = JSON.parse(JSON.stringify(createSharedAssetStore().writeSnapshot(snapshot)));
  const assets = new Map(packed.assets.map(asset => [asset.id, asset]));
  const restored = createSharedAssetStore({ readAsset: id => assets.get(id) }).readSnapshot(packed.snapshot);
  assert.deepEqual(restored, snapshot);
  return createCliHistory(restored).policyInputSource();
}

const entries = observation => observation.scene.entries.value;

test('card reward icons are row-local public appearance, independent of legal actions and compatibility mirrors', () => {
  const raw = fixture();
  raw.rewards = [{ index: 1, icon_variant: 'uncommon' }];
  const current = cold(project(raw));
  const [rare, legacy, gold] = entries(current.observation);
  assert.deepEqual(rare.icon_variant, known('rare'));
  assert.deepEqual(legacy.icon_variant, absent);
  assert.equal(rare.card, undefined);
  assert.equal(rare.rarity, undefined);
  assert.equal(gold.icon_variant, undefined);
  delete raw.autospire.rewards[0].icon_variant;
  assert.deepEqual(cold(project(raw)).actions, current.actions);
});

test('unknown icon assets and icon data attached to another reward kind are rejected', () => {
  for (const invalid of ['common', 'CARD.FEED', {}, null]) {
    const raw = fixture();
    raw.autospire.rewards[0].icon_variant = invalid;
    assert.throws(() => project(raw), /native card reward icon/);
  }
  const wrongRow = fixture();
  wrongRow.autospire.rewards[2].icon_variant = 'rare';
  assert.throws(() => project(wrongRow), /native card reward icon/);
});

const nativeFixture = process.env.AUTOSPIRE_CARD_REWARD_ICON_FIXTURE;
test('native Glass Eye and BossEncounter parent textures survive sibling claims, reroll, skip and cold read',
  { skip: !nativeFixture }, () => {
    const capture = parseObservationFixture(readFileSync(nativeFixture, 'utf8'));
    assert.equal(capture.runtime_identity.game.sha256, '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4');
    const frames = capture.ordinary;

    const list = name => entries(cold(project(frames[name])).observation);
    const parent = list('parent');
    assert.deepEqual(parent.map(row => row.icon_variant), ['standard', 'standard', 'uncommon', 'uncommon', 'rare'].map(known));
    assert.ok(parent.every(row => row.card === undefined && row.rarity === undefined));
    for (const name of ['parent', 'skipped', 'sibling', 'additional']) {
      assert.ok(frames[name].autospire.cards.every(row => row.zone !== 'offer'));
    }
    for (const name of ['grid', 'rerolled']) {
      assert.equal(frames[name].decision, 'card_reward');
      assert.equal(frames[name].autospire.rewards, undefined);
      assert.ok(frames[name].autospire.cards.some(row => row.zone === 'offer'));
    }
    const skipped = list('skipped');
    assert.deepEqual(skipped, parent);
    assert.deepEqual(list('sibling'), parent.slice(1));
    assert.deepEqual(list('additional').map(row => row.icon_variant), [...['standard', 'rare', 'standard'].map(known), absent]);

    const older = structuredClone(frames.parent);
    for (const row of older.autospire.rewards) delete row.icon_variant;
    assert.deepEqual(project(older).actions, project(frames.parent).actions);
    assert.ok(entries(cold(project(older)).observation).every(row => row.icon_variant.state === 'not_provided'));
  });
