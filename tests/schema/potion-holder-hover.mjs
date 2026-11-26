import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const shiv = { kind: 'CARD.SHIV', card_type: 'Attack', rarity: 'Token', target_type: 'AnyEnemy',
  upgrade: 1, cost_kind: 'fixed', cost: 0, star_cost_kind: 'not_applicable', star_cost: null,
  keywords: ['Exhaust'], replay_count: 0, name: 'Shiv+', description: 'Deal [blue]6[/blue] damage.' };
const tips = { complete: true, items: [{ kind: 'card', card: shiv }] };

function fixture() {
  const state = {
    type: 'decision', decision: 'combat_play', round: 1, energy: 3,
    player: { hp: 70, max_hp: 70, block: 0, gold: 30, max_potion_count: 3, deck: [],
      potions: [{ index: 0, slot: 1 }] },
    context: { act: 1, floor: 2, ascension: 0, room_type: 'Monster' },
  };
  return {
    ...state,
    autospire: {
      schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
      revision: 'holder-hover', character: 'CHARACTER.SILENT', combat_pile_inspection: 'available',
      cards: [], relics: [], effects: [], pets: [], enemies: [], map: [],
      potions: [{ index: 0, slot: 1, kind: 'POTION.CUNNING_POTION', ref: 'vial' }],
      legal_actions: [{ parameters: [],
        command: { cmd: 'action', action: 'end_turn', args: {} } }],
    },
  };
}

function project(frame, revision = 0) {
  const decision = readCliDecision(frame);
  const binding = bindCliActions(decision);
  return {
    schema: 'scene-action-v2', decision: { run_id: 'holder-hover', revision },
    publication_id: 'a'.repeat(64), catalog_id: 'b'.repeat(64), actions: binding.actions,
    observation: projectCliObservation(decision, binding),
  };
}

function coldRead(snapshot) {
  const packed = JSON.parse(JSON.stringify(createSharedAssetStore().writeSnapshot(snapshot)));
  const assets = new Map(packed.assets.map(asset => [asset.id, asset]));
  return createSharedAssetStore({ readAsset: id => assets.get(id) }).readSnapshot(packed.snapshot);
}

const holderTips = snapshot => (snapshot.observation.inspections.value ?? []).filter(row => row.source === 'potion_holder_hover');

const mapHolderDir = process.env.AUTOSPIRE_MAP_HOLDER_FIXTURES;
test('a normal selectable map preserves held tooltips within their actual teaching and visibility conditions',
  { skip: !mapHolderDir }, () => {
    for (const mode of ['ordinary', 'compact', 'disabled', 'unknown', 'unconfirmed-potion']) {
      const frames = parseObservationFixture(readFileSync(join(mapHolderDir, mode + '.json'), 'utf8'));
      const visible = frames.seenMapBefore && frames.seenPotionBefore;
      const snapshot = project(frames.map);
      const tips = holderTips(coldRead(snapshot));
      if (visible) {
        assert.deepEqual(tips.map(tip => tip.subject.key), frames.map.autospire.potions.map(row => row.ref));
        assert.equal(tips[0].tips[0].card.definition.value, 'CARD.SHIV');
        assert.equal(tips[1].tips[0].kind, 'text');
        assert.deepEqual(tips[2].tips, []);
      } else assert.deepEqual(tips, []);
      for (const raw of [frames.outside, frames.recovery, frames.debugMap, ...(!visible ? [frames.mapWithFlagsMarkedLive] : [])])
        if (raw) assert.deepEqual(holderTips(project(raw)), []);
      assert.deepEqual(frames.map.autospire.legal_actions.filter(row => row.command.action === 'use_potion')
        .map(row => row.command.args.potion_index), [2]);
    }
  });


test('held potion auxiliary faces are public slot facts and keep the action and card-reference domains unchanged', () => {
  const frame = fixture();
  const legacy = project(frame);
  assert.deepEqual(holderTips(legacy), []);
  frame.autospire.potions[0].holder_hover_tips = tips;
  const snapshot = project(frame);
  const [visible] = holderTips(coldRead(snapshot));
  assert.deepEqual(visible.subject, { kind: 'object', key: 'vial' });
  assert.equal(visible.complete, true);
  assert.equal(visible.tips[0].card.definition.value, 'CARD.SHIV');
  assert.equal(visible.tips[0].card.upgrade.value, 1);
  assert.equal(visible.tips[0].card.face.value.value.description.value[1].text, '6');
  assert.deepEqual(snapshot.actions, legacy.actions);
  assert.deepEqual(snapshot.observation.card_refs, legacy.observation.card_refs);
  frame.autospire.potions[0].holder_hover_tips = { complete: true, items: [] };
  assert.deepEqual(holderTips(project(frame))[0].tips, []);
  frame.autospire.potions[0].holder_hover_tips = { complete: false, items: [] };
  assert.equal(holderTips(project(frame))[0].complete, false);
});

test('holder tips cannot claim an uninspected slot, mistyped tip, card candidate or mirror', () => {
  const frame = fixture();
  const raw = frame.autospire.potions[0];
  raw.holder_hover_tips = tips;
  frame.autospire.combat_pile_inspection = 'blocked';
  assert.throws(() => project(frame), /unbound native potion holder/);
  frame.autospire.combat_pile_inspection = 'available';
  frame.recovered_from = 'end_turn';
  assert.throws(() => project(frame), /unbound native potion holder/);
  delete frame.recovered_from;
  frame.player.potions[0].holder_hover_tips = tips;
  assert.throws(() => project(frame), /authoritative holder row/);
  delete frame.player.potions[0].holder_hover_tips;
  frame.autospire.potions.push({ ...raw, ref: 'other-vial', holder_hover_tips: undefined });
  assert.throws(() => project(frame), /unbound native potion holder/);
  frame.autospire.potions.pop();
  raw.holder_hover_tips = { complete: true, items: [{ kind: 'card', card: { ...shiv, ref: 'candidate' } }] };
  assert.throws(() => project(frame), /native event option card tip/);
  raw.holder_hover_tips = { complete: true, items: [{ kind: 'potion', model_id: 'POTION.POT_OF_GHOULS', description: 'Unbound' }] };
  assert.throws(() => project(frame), /invalid native potion holder tip type/);
});

const nativeDir = process.env.AUTOSPIRE_POTION_HOLDER_HOVER_FIXTURES;
test('native English ordinary and Chinese compact holder faces survive cold archive reuse',
  { skip: !nativeDir }, () => {
    for (const mode of ['ordinary', 'compact']) {
      const { outside, combat, afterUse, textAndForge, identity } = parseObservationFixture(readFileSync(join(nativeDir, mode + '.json'), 'utf8'));
      assert.equal(identity.game.sha256, '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4');
      assert.deepEqual(holderTips(project(outside)), []);
      const before = project(combat, 1);
      const after = project(afterUse, 2);
      assert.deepEqual(coldRead(before), before);
      assert.deepEqual(holderTips(before).map(row => row.tips.map(tip => tip.card.definition.value)),
        [['CARD.SHIV'], ['CARD.SOUL'], []]);
      assert.equal(holderTips(after)[0].subject.key, holderTips(before)[1].subject.key);
      const later = holderTips(coldRead(project(textAndForge, 3)));
      assert.equal(later[1].tips.find(tip => tip.kind === 'card').card.definition.value, 'CARD.SOVEREIGN_BLADE');
      assert.equal(later[2].tips[0].content.value.title.value[0].text, mode === 'compact' ? '能量' : 'Energy');
    }
  });
