import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import { compileActionCodec } from '../../src/schema/action-codec.mjs';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createCliSession } from '../../src/schema/cli-session.mjs';
import { createSharedAssetStore, packCliReceipt, unpackCliReceipt } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const known = value => ({ state: 'known', value });
const absent = { state: 'not_provided' };
const inapplicable = { state: 'not_applicable' };
const publicText = value => value.value?.map(run => run.text ?? '').join('');
const clone = {
  source: 'native_deck_enchant_v1', kind: 'ENCHANTMENT.CLONE',
  title: 'Clone', description: 'Apply [gold]Clone[/gold] to this card.',
  instruction: 'Select a card to enchant', confirmation: 'enchanted_card',
};
const adroit = {
  source: 'native_deck_enchant_v1', kind: 'ENCHANTMENT.ADROIT',
  title: 'Adroit', description: 'Gain [gold]3[/gold] additional Dexterity.', confirmation: 'selected_cards',
};
const clonedStrike = {
  kind: 'CARD.STRIKE_IRONCLAD', card_type: 'Attack', rarity: 'Basic', target_type: 'AnyEnemy',
  upgrade: 0, cost_kind: 'fixed', cost: 1, star_cost_kind: 'not_applicable', star_cost: null,
  keywords: [], replay_count: 0, name: 'Strike', description: 'Deal [gold]6[/gold] damage.',
  enchantment: { kind: 'ENCHANTMENT.CLONE', amount: null, status: 'Enabled', name: 'Clone',
    description_key: 'CLONE.description' },
};

function fixture({ enchantment = clone, maximum = 1 } = {}) {
  const state = {
    type: 'decision', decision: 'card_select',
    player: { hp: 70, max_hp: 80, block: 0, gold: 0, max_potion_count: 3, deck: [] },
    context: { act: 2, floor: 18, ascension: 0, room_type: 'Event' },
  };
  const cards = ['first', 'same-definition'].map(ref => ({
    ref, zone: 'deck', kind: 'CARD.STRIKE_IRONCLAD', card_type: 'Attack', rarity: 'Basic',
    target_type: 'AnyEnemy', upgrade: 0, cost: 1, cost_kind: 'fixed',
    star_cost: null, star_cost_kind: 'not_applicable', keywords: [], enchantment: null, affliction: null, stats: [],
  }));
  const prompt = {
    kind: 'card_select', source: 'RELIC.PAELS_GROWTH', min_select: 1, max_select: maximum,
    cancelable: false, allow_repeated: false, parameter_role: 'selected',
    selection_order_schema: 'autospire-selection-order-v3', selection_ui: 'grid', selection_order: 'unordered',
    candidates: cards.map(({ ref }, index) => ({ ref, index })),
    ...(enchantment !== undefined && { enchantment_selection: structuredClone(enchantment) }),
  };
  return { ...state, autospire: {
    revision: 'enchantment', schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
    character: 'CHARACTER.IRONCLAD', cards, prompt, enemies: null, effects: [], relics: [], potions: [], map: [], legal_actions: [],
  } };
}

function project(frame) {
  const decision = readCliDecision(frame);
  const binding = bindCliActions(decision);
  return { observation: projectCliObservation(decision, binding), actions: binding.actions, binding, decision };
}

const choose = key => ({ operation: 'choose', control: 'submit', selected: [key] });

function deckDescription(observation, key) {
  const ref = observation.card_refs.find(row => row.key === key);
  assert.equal(ref?.zone, 'deck');
  return observation.player.deck.value.value.groups[ref.group].description;
}

function coldPolicy({ observation, actions }) {
  const snapshot = { schema: 'scene-action-v2', decision: { run_id: 'enchant-inspection', revision: 0 },
    publication_id: 'a'.repeat(64), catalog_id: 'b'.repeat(64), observation, actions };
  const saved = JSON.parse(JSON.stringify(createSharedAssetStore().writeSnapshot(snapshot)));
  const source = observation.scene.selection.enchantment.value;
  if (source?.face.state === 'known') {
    const ref = saved.snapshot.observation.scene.selection.enchantment.value.face.value;
    assert.equal(ref.kind, 'reference');
    assert.ok(saved.assets.some(asset => asset.kind === 'public_face' && asset.id === ref.id));
  }
  for (const [index, preview] of (source?.previews.value ?? []).entries()) {
    if (preview.before.face.state !== 'known') continue;
    const ref = saved.snapshot.observation.scene.selection.enchantment.value.previews.value[index].before.face.value;
    assert.equal(ref.kind, 'reference');
    assert.ok(saved.assets.some(asset => asset.kind === 'public_face' && asset.id === ref.id));
  }
  const records = new Map(saved.assets.map(asset => [asset.id, asset]));
  const restored = createSharedAssetStore({ readAsset: id => records.get(id) }).readSnapshot(saved.snapshot);
  assert.deepEqual(restored, snapshot);
  return createCliHistory(restored).policyInputSource();
}

test('current candidates keep their own unmodified face, level and legal action when comparisons are missing', () => {
  for (const [character, kind, name] of [
    ['CHARACTER.IRONCLAD', 'CARD.HEADBUTT', 'Headbutt'],
    ['CHARACTER.SILENT', 'CARD.DAGGER_THROW', 'Dagger Throw'],
    ['CHARACTER.DEFECT', 'CARD.BALL_LIGHTNING', 'Ball Lightning'],
  ]) {
    const first = { ...clonedStrike, kind, rarity: 'Common', name,
      description: 'Deal [gold]9[/gold] damage.' };
    const upgraded = { ...first, upgrade: 1, name: null, description: 'Deal [gold]12[/gold] damage.' };
    const frame = fixture({ enchantment: { ...clone, previews: [
      { ref: 'same-definition', card: upgraded, before: { name: name + '+', description: 'Original upgraded face.' } },
      { ref: 'first', card: first, before: { description: 'Original face without a localized title.' } },
    ] } });
    frame.autospire.character = character;
    frame.autospire.cards.forEach((row, level) => Object.assign(row, { kind: first.kind, rarity: first.rarity, upgrade: level }));
    frame.player.deck = [first, upgraded].map((row, level) => ({
      id: row.kind, name: level ? name + '+' : name, description: row.description,
    }));

    const result = project(frame);
    const policy = coldPolicy(result);
    const { observation } = policy;
    assert.deepEqual(observation.player.character, known(character));
    const keys = observation.scene.selection.candidates.map(row => row.key);
    const previews = observation.scene.selection.enchantment.value.previews.value;
    assert.deepEqual(previews.map(row => row.card), keys);
    for (const [level, key] of keys.entries()) {
      const current = deckDescription(observation, key);
      assert.deepEqual(current.definition, known(first.kind));
      assert.deepEqual(current.upgrade, known(level));
      assert.deepEqual(current.enchantment, known(null));
      assert.deepEqual(previews[level].description.upgrade, known(level));
      assert.deepEqual(previews[level].description.enchantment.value.definition, known(clone.kind));
    }
    assert.deepEqual(previews[1].description.face.value.value.title, absent);
    assert.equal(previews[1].description.face.value.value.description.state, 'known');
    assert.deepEqual(previews[0].before.face.value.value.title, absent);
    assert.equal(publicText(previews[0].before.face.value.value.description), 'Original face without a localized title.');
    assert.equal(publicText(previews[1].before.face.value.value.title), name + '+');
    assert.equal(publicText(previews[1].before.face.value.value.description), 'Original upgraded face.');
    assert.equal(deckDescription(observation, keys[1]).face.value.value.title.value[0].text, name + '+');

    delete frame.autospire.prompt.enchantment_selection.previews;
    const masked = project(frame);
    assert.deepEqual(coldPolicy(masked).observation.scene.selection.enchantment.value.previews, absent);
    delete frame.autospire.prompt.enchantment_selection;
    const legacy = project(frame);
    assert.deepEqual(coldPolicy(legacy).observation.scene.selection.enchantment, absent);
    const codec = ({ actions, observation }) => compileActionCodec({ schema: 'scene-action-v2',
      decision: { run_id: 'enchantment', revision: 0 }, catalog_id: 'catalog', publication_id: 'publication', actions, observation });
    const withPreviews = codec(result);
    for (const variant of [masked, legacy]) {
      assert.deepEqual(variant.actions, result.actions);
      assert.deepEqual(variant.observation.card_refs, observation.card_refs);
      assert.deepEqual(variant.observation.scene.selection.candidates, observation.scene.selection.candidates);
      const withoutPreviews = codec(variant);
      for (const [index, key] of keys.entries()) {
        const action = choose(key);
        const expected = { cmd: 'action', action: 'select_cards', args: { indices: String(index) } };
        assert.deepEqual(variant.binding.route(action, variant.decision.revision), expected);
        const encoded = withPreviews.encode(action);
        assert.ok(encoded);
        assert.deepEqual(withoutPreviews.encode(action), encoded);
        assert.deepEqual(withoutPreviews.decode(encoded), action);
      }
    }
  }
});

async function replaySubmission({ before, command, after }, identity) {
  assert.equal(command.action, 'select_cards');
  const prompt = before.autospire.prompt;
  const picked = prompt.candidates.find(row => String(row.index) === command.args.indices);
  assert.ok(picked);
  const { execution_progress, ...initialFrame } = before;
  const sent = [];
  const producer_id = identity.headless.sha256;
  const session = createCliSession({ initialFrame, run_id: 'enchant-submission', catalog_id: 'b'.repeat(64),
    publication_id: producer_id, profile: { producer_id },
    send(actual) {
      sent.push(actual);
      assert.deepEqual(actual, command);
      return after;
    } });
  assert.ok(session.current, session.interruption?.detail);
  const initial = session.current;
  const stored = new Map();
  const writer = createSharedAssetStore({ writeAsset(asset) { stored.set(asset.id, JSON.parse(JSON.stringify(asset))); } });
  const reader = createSharedAssetStore({ readAsset: id => stored.get(id) });
  const cold = live => reader.readSnapshot(JSON.parse(JSON.stringify(writer.writeSnapshot(live).snapshot)));
  const coldBefore = cold(initial);
  const history = createCliHistory(coldBefore);
  const prior = history.policyInputSource();
  const source = prior.observation.scene.selection.enchantment.value;

  const action = choose(picked.ref);
  const invalid = await session.submit({ before: initial.decision, request_id: 'private-address', action: choose('not-a-candidate') });
  assert.equal(invalid.receipt.status, 'rejected');
  assert.equal(history.apply(invalid), 'rejected');
  assert.deepEqual(sent, []);
  assert.equal(prior.history.length, 0);

  const request = { before: initial.decision, request_id: 'confirm-enchantment', action };
  const execution = await session.submit(request);
  assert.equal(execution.receipt.status, 'advanced', execution.receipt.reason?.detail);
  const packed = packCliReceipt(execution.receipt, initial);
  const { next, ...fields } = packed;
  const receipt = unpackCliReceipt({ ...JSON.parse(JSON.stringify(fields)), next: cold(next) }, coldBefore);
  assert.deepEqual(receipt.disclosures, []);
  assert.equal(execution.evidence.disclosures, 'not_provided');
  assert.equal(history.apply({ submission: execution.submission, receipt }), 'committed');
  assert.equal(history.apply({ submission: execution.submission, receipt }), 'duplicate');
  assert.strictEqual(await session.submit(request), execution);
  assert.deepEqual(sent, [command]);

  const current = history.policyInputSource();
  assert.equal(current.history.length, 1);
  const [entry] = current.history;
  assert.deepEqual(entry.action, action);
  assert.deepEqual(entry.disclosures, []);
  assert.equal(prior.history.length, 0);
  assert.equal(prior.observation.scene.type, 'card_select');
  assert.deepEqual(entry.observation.scene.selection.enchantment.value, source);
  assert.deepEqual(deckDescription(entry.observation, picked.ref).enchantment, known(null));
  assert.equal(current.observation.scene.selection, undefined);

  const applied = after.autospire.cards.find(row => row.ref === picked.ref);
  assert.equal(applied.enchantment.kind, source.definition.value);
  const final = current.observation.player.deck.value.value.groups.find(row =>
    row.description.definition.value === applied.kind && row.description.upgrade.value === applied.upgrade &&
    row.description.enchantment.value?.definition.value === applied.enchantment.kind);
  assert.ok(final);
  assert.equal(final.count, 1);
  assert.deepEqual(final.description.enchantment.value.amount,
    applied.enchantment.amount === null ? inapplicable : known(applied.enchantment.amount));
  return { before: prior.observation, after: current.observation };
}

test('native enchantment text and confirmation are readable without changing current card addresses', () => {
  const frame = fixture({  });
  const result = project(frame);
  const policy = coldPolicy(result);
  const selection = policy.observation.scene.selection;
  const enchantment = selection.enchantment.value;
  assert.deepEqual(enchantment.definition, known('ENCHANTMENT.CLONE'));
  assert.equal(enchantment.confirmation, 'enchanted_card');
  assert.deepEqual(enchantment.face.value.value.title.value, [{ kind: 'text', text: 'Clone', emphasis: 'plain' }]);
  assert.deepEqual(enchantment.face.value.value.description.value[1], { kind: 'text', text: 'Clone', emphasis: 'highlight' });
  assert.equal(enchantment.instruction.value[0].text, clone.instruction);
  assert.equal(Object.hasOwn(enchantment, 'amount'), false);
  assert.deepEqual(selection.candidates.map(row => row.key), ['first', 'same-definition']);
  assert.equal(enchantment.previews.state, 'not_provided');
  assert.ok(policy.observation.card_refs.every(row => row.zone === 'deck'));
  assert.ok(policy.observation.player.deck.value.value.groups.every(group => group.description.enchantment.value === null));
  assert.deepEqual(result.binding.route({ operation: 'choose', control: 'submit', selected: ['same-definition'] },
    result.decision.revision), { cmd: 'action', action: 'select_cards', args: { indices: '1' } });
  delete frame.autospire.prompt.enchantment_selection;
  const legacy = coldPolicy(project(frame));
  assert.deepEqual(legacy.observation.scene.selection.enchantment, absent);
  assert.deepEqual(legacy.actions, policy.actions);
});

test('multi-card confirmation keeps only the current rendered amount and no speculative applied faces', () => {
  const ordinary = fixture({ enchantment: adroit, maximum: 2 });
  const compact = fixture({ enchantment: adroit, maximum: 2 });
  const first = coldPolicy(project(ordinary));
  const second = coldPolicy(project(compact));
  assert.deepEqual(first.observation, second.observation);
  const { value } = second.observation.scene.selection.enchantment;
  assert.equal(value.confirmation, 'selected_cards');
  assert.deepEqual(value.instruction, absent);
  assert.deepEqual(value.face.value.value.description.value[1], { kind: 'text', text: '3', emphasis: 'highlight' });
  assert.deepEqual(value.previews, inapplicable);
  const iconOnly = fixture({ enchantment: { source: clone.source, kind: clone.kind, confirmation: clone.confirmation } });
  assert.deepEqual(coldPolicy(project(iconOnly)).observation.scene.selection.enchantment.value.face, absent);
});

test('the exact confirmation face stays bound to one current candidate even for identical deck copies', () => {
  const frame = fixture({ enchantment: { ...clone, previews: [{ ref: 'same-definition', card: clonedStrike }] } });
  const result = project(frame);
  const policy = coldPolicy(result);
  const previews = policy.observation.scene.selection.enchantment.value.previews.value;
  assert.deepEqual(previews.map(row => row.card), ['same-definition']);
  assert.deepEqual(previews[0].description.definition, known(clonedStrike.kind));
  assert.deepEqual(previews[0].description.enchantment.value.amount, inapplicable);
  assert.deepEqual(previews[0].description.enchantment.value.definition, known(clone.kind));
  assert.deepEqual(previews[0].before.face, absent);
  assert.ok(policy.observation.player.deck.value.value.groups.every(group => group.description.enchantment.value === null));
  assert.equal(policy.observation.card_refs.length, 2);

  const badge = fixture({ enchantment: { ...clone, kind: 'ENCHANTMENT.VIGOROUS', previews: [{
    ref: 'first', card: { ...clonedStrike, enchantment: {
      kind: 'ENCHANTMENT.VIGOROUS', amount: 0, status: 'Enabled', name: 'Vigorous', description_key: 'VIGOROUS.description',
    } },
  }] } });
  assert.deepEqual(coldPolicy(project(badge)).observation.scene.selection.enchantment.value.previews.value[0]
    .description.enchantment.value.amount, known(0));
});

test('malformed or conflicting enchantment claims fail at the current picker', () => {
  for (const enchantment of [
    null,
    { ...clone, source: 'unknown' },
    { ...clone, kind: 'CARD.BASH' },
    { ...clone, confirmation: 'selected_cards' },
    { ...clone, title: null },
    { ...clone, description: '{Amount}' },
    { ...clone, instruction: '' },
    { ...clone, amount: 1 },
    { ...clone, amount: 4 },
  ]) assert.throws(() => project(fixture({ enchantment })), /native deck enchantment/);
  const missing = fixture();
  delete missing.autospire.prompt.enchantment_selection.confirmation;
  assert.throws(() => project(missing), /native deck enchantment/);
  const notDeck = fixture();
  notDeck.autospire.cards[0].zone = 'offer';
  assert.throws(() => project(notDeck), /native deck enchantment/);
  const conflicting = fixture();
  conflicting.autospire.prompt.transform_previews = { source: 'claws_confirm_preview_v1', candidates: [] };
  assert.throws(() => project(conflicting), /native deck enchantment/);

  const render = { ref: 'first', card: clonedStrike };
  for (const previews of [
    null, [], [render, render], [{ ...render, ref: 'absent' }], [{ ref: 'first' }],
    [{ ...render, card: { ...clonedStrike, kind: 'CARD.BASH' } }],
    [{ ...render, card: { ...clonedStrike, upgrade: 1 } }],
    [{ ...render, card: { ...clonedStrike, ref: 'private-instance' } }],
    [{ ...render, card: { ...clonedStrike, enchantment: null } }],
    [{ ...render, card: { ...clonedStrike, enchantment: { ...clonedStrike.enchantment, kind: 'ENCHANTMENT.OTHER' } } }],
    [{ ...render, card: { ...clonedStrike, enchantment: { ...clonedStrike.enchantment, amount: undefined } } }],
    [{ ...render, before: null }], [{ ...render, before: {} }], [{ ...render, before: { name: null } }],
    [{ ...render, before: { description: '{Damage:diff()}' } }],
    [{ ...render, before: { name: 'Other card', ref: 'same-definition' } }],
    [{ ...render, before: { name: 'Other card', kind: 'CARD.BASH' } }],
  ]) assert.throws(() => project(fixture({ enchantment: { ...clone, previews } })), /deck enchantment/);
  assert.throws(() => project(fixture({ enchantment: { ...adroit, previews: [render] }, maximum: 2 })),
    /native deck enchantment previews/);
});

const nativeFixtures = process.env.AUTOSPIRE_ENCHANTMENT_SELECTION_FIXTURE;
test('native English and Chinese enchantment selections keep their rendered text and exact confirmation instances',
  { skip: !nativeFixtures }, () => {
    const text = value => value.value.map(run => run.text ?? '').join('');
    const enchantmentOf = frame => coldPolicy(project(frame)).observation.scene.selection.enchantment.value;
    for (const mode of ['ordinary', 'compact']) {
      const frames = parseObservationFixture(readFileSync(join(nativeFixtures, mode + '.json'), 'utf8'));
      assert.equal(frames.identity.game.sha256, '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4');

      const pael = enchantmentOf(frames.pael);
      assert.equal(text(pael.face.value.value.title), mode === 'ordinary' ? 'Clone' : '克隆');
      assert.match(text(pael.face.value.value.description), mode === 'ordinary' ? /Rest Sites/ : /休息处/);
      assert.doesNotMatch(text(pael.face.value.value.description), /[0-9]/);
      if (mode === 'compact') assert.match(text(pael.instruction), /1张牌/);
      assert.equal(pael.confirmation, 'enchanted_card');
      assert.equal(pael.previews.value.length, 3);
      assert.ok(pael.previews.value.every(row => row.description.enchantment.value.amount.state === 'not_applicable'));
      assert.deepEqual(enchantmentOf(frames.paelCached), pael);

      const sharp = enchantmentOf(frames.sharp);
      assert.match(text(sharp.face.value.value.description), /2/);
      assert.deepEqual(enchantmentOf(frames.sharpCached), sharp);
      assert.deepEqual(sharp.previews.value.map(row => row.card),
        frames.sharp.autospire.prompt.enchantment_selection.previews.map(row => row.ref));
      assert.deepEqual(sharp.previews.value.map(row => [row.description.definition.value, row.description.enchantment.value.amount]),
        [['CARD.BASH', known(2)], ['CARD.STRIKE_IRONCLAD', known(2)]]);
      assert.match(text(sharp.previews.value[0].description.face.value.value.description), /10/);
      assert.match(text(sharp.previews.value[1].description.face.value.value.description), /8/);
      const unsupported = frames.sharp.autospire.cards.find(row => row.kind === 'CARD.HEADBUTT');
      assert.ok(frames.sharp.autospire.prompt.candidates.some(row => row.ref === unsupported?.ref));
      assert.ok(sharp.previews.value.every(row => row.card !== unsupported.ref));
      const { binding, decision } = project(frames.sharp);
      const address = frames.sharp.autospire.prompt.candidates.find(row => row.ref === unsupported.ref);
      assert.deepEqual(binding.route({ operation: 'choose', control: 'submit', selected: [unsupported.ref] },
        decision.revision), { cmd: 'action', action: 'select_cards', args: { indices: String(address.index) } });

      assert.equal(frames.hammer.autospire.prompt.candidates.length, 1);
      for (const current of [frames.hammer, frames.kifuda]) {
        const multi = enchantmentOf(current);
        assert.equal(multi.confirmation, 'selected_cards');
        assert.match(text(multi.face.value.value.description), /3/);
        assert.deepEqual(multi.previews, inapplicable);
      }
      for (const [after, amount] of [[frames.paelAfter, inapplicable], [frames.sharpAfter, known(2)]]) {
        const { observation } = project(after);
        assert.equal(observation.scene.selection, undefined);
        const bash = observation.player.deck.value.value.groups.find(row => row.description.definition.value === 'CARD.BASH');
        assert.deepEqual(bash.description.enchantment.value.amount, amount);
      }
    }
  });

const wideFixture = process.env.AUTOSPIRE_ENCHANTMENT_WIDE_FIXTURE;
test('native Punch Dagger keeps its exact candidate previews and commits only the chosen upgraded card',
  { skip: !wideFixture }, async () => {
    const { identity, standard } = parseObservationFixture(readFileSync(wideFixture, 'utf8'));
    assert.equal(identity.game.sha256, '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4');
    {
      const pair = standard;

      const { before, after } = await replaySubmission(pair, identity);
      const selection = before.scene.selection;
      const { value: enchantment } = selection.enchantment;
      assert.deepEqual(enchantment.definition, known('ENCHANTMENT.MOMENTUM'));
      assert.equal(enchantment.confirmation, 'enchanted_card');
      const addresses = selection.candidates.map(row => row.key);
      assert.deepEqual(addresses, pair.before.autospire.prompt.candidates.map(row => row.ref));
      assert.deepEqual(enchantment.previews.value.map(row => row.card), addresses);
      for (const { card, before: original, description } of enchantment.previews.value) {
        const current = deckDescription(before, card);
        assert.deepEqual(description.definition, current.definition);
        assert.deepEqual(description.upgrade, current.upgrade);
        assert.deepEqual(current.enchantment, known(null));
        assert.deepEqual(description.enchantment.value.definition, enchantment.definition);
        assert.deepEqual(description.enchantment.value.amount, known(5));
        assert.deepEqual(description.enchantment.value.status, known('Normal'));
        assert.match(publicText(description.face.value.value.description), /Increase this card's damage by 5 this combat/);
        assert.equal(original.face.state, 'known');
        assert.doesNotMatch(publicText(original.face.value.value.description), /Increase this card's damage by 5 this combat/);
        assert.deepEqual(current.face.value.value.description, absent);
      }
      const headbutts = enchantment.previews.value.filter(row => row.description.definition.value === 'CARD.HEADBUTT');
      assert.deepEqual(headbutts.map(row => row.description.upgrade.value).sort(), [0, 1]);
      for (const row of headbutts) {
        const upgraded = row.description.upgrade.value === 1;
        const caption = upgraded ? 'Headbutt+' : 'Headbutt';
        const damage = upgraded ? /Deal 12 damage/ : /Deal 9 damage/;
        assert.equal(publicText(row.before.face.value.value.title), caption);
        assert.equal(publicText(row.description.face.value.value.title), caption);
        assert.match(publicText(row.before.face.value.value.description), damage);
        assert.match(publicText(row.description.face.value.value.description), damage);
      }
      const currentHeadbutts = after.player.deck.value.value.groups.filter(row => row.description.definition.value === 'CARD.HEADBUTT');
      assert.deepEqual(currentHeadbutts.map(row => [
        row.description.upgrade.value, row.description.enchantment.value?.definition.value ?? null,
      ]).sort(([a], [b]) => a - b), [[0, null], [1, 'ENCHANTMENT.MOMENTUM']]);
    }
  });
