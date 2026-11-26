import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import { compileActionCodec } from '../../src/schema/action-codec.mjs';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision, readCliDisclosures } from '../../src/schema/cli-publication.mjs';
import { createCliSession } from '../../src/schema/cli-session.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const submit = (...selected) => ({ operation: 'choose', control: 'submit', selected });
const cancel = { operation: 'choose', control: 'cancel' };
const native = (action, args) => ({ cmd: 'action', action, args });
const route = (action, argument, index, role, ref) => ({
  command: native(action, { [argument]: index }), parameters: [{ role, ref }],
});
const candidateRefs = ['offer-first', 'offer-second'];
const skipRef = 'offer-skip';
const sameCard = 'CARD.BASH';

function chooseFrame(phase, { minimum = 1, cancelable = false, canSkip = true } = {}) {
  const reward = phase === 'card_reward';
  const candidates = candidateRefs.map((ref, index) => ({ ref, index }));
  const alternatives = canSkip ? [{ ref: skipRef, index: 0, kind: 'Skip',
    after_selected: 'EndSelectionAndDoNotCompleteReward' }] : [];
  const state = { type: 'decision', decision: phase,
    context: { ascension: 0, act: 1, floor: 3, room_type: 'Monster' }, player: { hp: 80, max_hp: 80 },
    cards: candidates.map(({ index }) => ({ index, id: sameCard })),
    ...(reward ? { can_skip: canSkip } : { min_select: minimum, max_select: 1 }) };
  const prompt = { kind: phase, min_select: minimum, max_select: 1, candidates,
    ...(reward ? { alternatives } : { cancelable, parameter_role: 'selected', selection_ui: 'grid',
      selection_order: 'unordered', allow_repeated: false, selection_order_schema: 'autospire-selection-order-v3' }) };
  const legal_actions = reward ? [
    ...candidates.map(({ ref, index }) => route('select_card_reward', 'card_index', index, 'reward_card', ref)),
    ...alternatives.map(({ ref, index }) => route('select_reward_alternative', 'alternative_index', index, 'reward_alternative', ref)),
  ] : [];
  return { ...state, autospire: {
    schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2', revision: 'picker',
    prompt, legal_actions, character: 'CHARACTER.IRONCLAD',
    cards: candidateRefs.map(ref => ({ ref, kind: sameCard, zone: 'offer', stats: [] })),
  } };
}

function compile(frame) {
  const decision = readCliDecision(frame);
  const binding = bindCliActions(decision);
  assert.equal(binding.kind, 'active');
  const observation = projectCliObservation(decision, binding);
  const codec = compileActionCodec({ schema: 'scene-action-v2', decision: { run_id: 'choose-run', revision: 0 },
    catalog_id: 'catalog', publication_id: 'publication', observation, actions: binding.actions });
  return { decision, scene: observation.scene, cardRefs: observation.card_refs, binding, codec };
}

function checkRoutes(frame, expected, illegal) {
  const { scene, binding, codec } = compile(frame);
  for (const [action, command] of expected) {
    const encoded = codec.encode(action);
    assert.ok(encoded);
    const decoded = codec.decode(encoded);
    assert.deepEqual(decoded, action);
    assert.deepEqual(binding.route(decoded, binding.revision), command);
    assert.equal(binding.route(decoded, 'stale-picker'), null);
  }
  for (const action of illegal) {
    assert.equal(codec.encode(action), null);
    assert.equal(binding.route(action, binding.revision), null);
  }
  return scene;
}

test('choose-one routes equal faces to their own indices and keeps empty, skip and cancel distinct', () => {
  const picks = candidateRefs.map((ref, i) => [submit(ref), native('select_cards', { indices: String(i) })]);
  const many = submit(...candidateRefs);
  const required = checkRoutes(chooseFrame('card_select'), picks, [submit(), cancel, many]);
  assert.deepEqual(required.selection.candidates.map(row => row.card.key), candidateRefs);
  assert.deepEqual(required.selection.candidates.map(row => row.card.description.definition.value), [sameCard, sameCard]);
  const empty = native('select_cards', { indices: '' });
  checkRoutes(chooseFrame('card_select', { minimum: 0 }), [...picks, [submit(), empty]], [cancel, many]);
  checkRoutes(chooseFrame('card_select', { cancelable: true }), [...picks, [cancel, empty]], [submit(), many]);
  const rewards = candidateRefs.map((ref, i) => [submit(ref), native('select_card_reward', { card_index: i })]);
  checkRoutes(chooseFrame('card_reward'),
    [...rewards, [submit(skipRef), native('select_reward_alternative', { alternative_index: 0 })]], [submit(), cancel, many]);
  checkRoutes(chooseFrame('card_reward', { canSkip: false }), rewards, [submit(), cancel, many, submit(skipRef)]);
});

test('card reward route completeness cannot be forged through missing skip or conflicting card/alternative positions', () => {
  for (const mutate of [
    ({ prompt, legal_actions }) => { prompt.alternatives = []; legal_actions.pop(); },
    (_, frame) => { frame.can_skip = false; },
    ({ prompt, legal_actions }) => { prompt.candidates[0].index = legal_actions[0].command.args.card_index = 999; },
    ({ prompt, legal_actions }) => { prompt.alternatives[0].index = legal_actions[2].command.args.alternative_index = 999; },
    ({ prompt, legal_actions }) => { prompt.alternatives[0].ref = prompt.candidates[0].ref; legal_actions.pop(); },
    ({ prompt }) => { prompt.min_select = 0; },
    ({ prompt }) => { prompt.max_select = 2; },
    ({ prompt, legal_actions }) => { prompt.candidates = []; legal_actions.splice(0, 2); },
  ]) {
    const frame = chooseFrame('card_reward', {});
    mutate(frame.autospire, frame);
    assert.throws(() => bindCliActions(readCliDecision(frame)), /Invalid sts2-cli action binding/);
  }
  const missingRoute = chooseFrame('card_reward', {});
  missingRoute.autospire.legal_actions.pop();
  const incomplete = bindCliActions(readCliDecision(missingRoute));
  assert.equal(incomplete.kind, 'incomplete');
  assert.deepEqual(incomplete.gaps, [{ code: 'unrouted_cli_choice_candidate', ref: skipRef }]);
});

test('pending selection checks published bounds and rejects an empty picker', () => {
  {
    const mismatched = chooseFrame('card_select', {});
    mismatched.autospire.prompt.min_select = 0;
    assert.throws(() => bindCliActions(readCliDecision(mismatched)), /selection.*bounds/);
    const empty = chooseFrame('card_select', { minimum: 0 });
    empty.autospire.prompt.candidates = [];
    assert.throws(() => bindCliActions(readCliDecision(empty)), /pending card selection contract/);
  }
  const legacy = chooseFrame('card_select', { minimum: 0 });
  delete legacy.min_select;
  delete legacy.max_select;
  assert.ok(compile(legacy).codec.encode(submit()));
  legacy.min_select = 1;
  assert.throws(() => bindCliActions(readCliDecision(legacy)), /selection.*bounds/);
});

test('permanent deck upgrades keep both orders of distinct instances and honor older unordered prompts', () => {
  const refs = ['deck-z', 'deck-m', 'deck-b', 'deck-k', 'deck-a'];
  const kinds = ['CARD.STRIKE_IRONCLAD', 'CARD.DEFEND_IRONCLAD', 'CARD.STRIKE_IRONCLAD',
    'CARD.BASH', 'CARD.DEFEND_IRONCLAD'];
  for (const [count, source] of [
    [2, 'TRIAL.pages.MERCHANT.options.INNOCENT'],
    [4, 'RELIC.YUMMY_COOKIE'],
  ]) {
    const frame = chooseFrame('card_select', { minimum: count });
    const { prompt } = frame.autospire;
    Object.assign(prompt, { min_select: count, max_select: count, source, selection_order: 'ordered',
      candidates: refs.map((ref, index) => ({ ref, index })) });
    Object.assign(frame, { max_select: count, cards: kinds.map((id, index) => ({ id, index })) });
    frame.autospire.cards = refs.map((ref, index) => ({ ref, kind: kinds[index], zone: 'deck', stats: [] }));
    const positions = count === 2 ? [0, 2] : [0, 1, 2, 4];
    const picks = positions.map(index => refs[index]);
    const forwards = [submit(...picks), native('select_cards', { indices: positions.join(',') })];
    const backwards = [submit(...picks.toReversed()), native('select_cards', { indices: positions.toReversed().join(',') })];
    const illegal = [submit(), cancel, submit(...picks.slice(1)), submit(picks[1], ...picks.slice(1))];
    const view = checkRoutes(frame, [forwards, backwards], illegal);
    assert.equal(view.selection.order, 'ordered');
    assert.deepEqual(view.selection.candidates.map(row => row.key), refs);
    const groups = new Map(compile(frame).cardRefs.map(({ key, group }) => [key, group]));
    assert.equal(groups.get(refs[0]), groups.get(refs[2]));

    prompt.selection_order = 'unordered';
    const unordered = checkRoutes(frame, [forwards], [...illegal, backwards[0]]);
    assert.equal(unordered.selection.order, 'unordered');
  }
});

const selectFixture = process.env.AUTOSPIRE_CHOOSE_ONE_CARD_SELECT_FRAME;
const rewardFixtures = process.env.AUTOSPIRE_CHOOSE_ONE_CARD_REWARD_FIXTURES;
test('saved Abundance and reward frames agree with the offer instances and their complete routes', {
  skip: !selectFixture || !rewardFixtures,
}, () => {
  const required = parseObservationFixture(readFileSync(selectFixture, 'utf8'));
  assert.equal(required.autospire.prompt.source, 'CARD.ABUNDANCE');
  const picks = required.autospire.prompt.candidates.map(({ ref, index }) => [submit(ref), native('select_cards', { indices: String(index) })]);
  checkRoutes(required, picks, [submit(), cancel, submit(...required.autospire.prompt.candidates.slice(0, 2).map(row => row.ref))]);
  const saved = readFileSync(rewardFixtures, 'utf8').trim().split('\n').map(parseObservationFixture);
  const { before: reward } = saved.find(row => row.before?.autospire?.prompt?.kind === 'card_reward');
  const { legal_actions } = reward.autospire;
  assert.equal(reward.can_skip, true);
  const choices = legal_actions.filter(row => ['select_card_reward', 'select_reward_alternative'].includes(row.command.action));
  checkRoutes(reward, choices.map(row => [submit(row.parameters[0].ref), row.command]), [submit(), cancel]);
});

const upgradeFixtures = process.env.AUTOSPIRE_DECK_UPGRADE_ORDER_FIXTURES;
test('real Trial and Yummy Cookie upgrades preserve the submitted order and causal history on cold read', {
  skip: !upgradeFixtures,
}, async () => {
  const captures = ['trial.json', 'cookie.json'].map(file => parseObservationFixture(readFileSync(join(upgradeFixtures, file), 'utf8')));
  assert.deepEqual(captures.map(({ before }) => before.autospire.prompt.min_select).sort((a, b) => a - b), [2, 4]);
  for (const { parent, parentCommand, before, command, after, continuations, archive, expected } of captures) {
    assert.equal(parent.decision, 'event_choice');
    assert.ok(parent.autospire.choices.every(row => row.card_argument === undefined));
    const parentChoice = parent.autospire.choices.find(row => row.index === parentCommand.args.option_index);
    assert.ok(parentChoice);
    const enterPicker = submit(parentChoice.ref);
    checkRoutes(parent, [[enterPicker, parentCommand]], [{ ...enterPicker, cards: ['not-a-parent-argument'] }]);
    const prompt = before.autospire.prompt;
    assert.equal(prompt.selection_order, 'ordered');
    assert.equal(prompt.selection_order_schema, 'autospire-selection-order-v3');
    const indices = command.args.indices.split(',').map(Number);
    const selected = indices.map(index => prompt.candidates[index].ref);
    const nativeDeck = frame => new Map(frame.autospire.cards.filter(row => row.zone === 'deck').map(row => [row.ref, row]));
    const originalDeck = nativeDeck(before);
    const upgradedDeck = nativeDeck(after);
    assert.deepEqual(selected.map(ref => originalDeck.get(ref).kind), expected);
    for (const ref of selected) assert.equal(upgradedDeck.get(ref).upgrade, originalDeck.get(ref).upgrade + 1);
    const order = submit(...selected);
    const backwards = submit(...selected.toReversed());
    const reverseCommand = native('select_cards', { indices: indices.toReversed().join(',') });
    checkRoutes(before, [[order, command], [backwards, reverseCommand]],
      [submit(), cancel, submit(selected[1], ...selected.slice(1))]);

    const { disclosures: openingDisclosures, execution_progress: openingProgress, ...initialFrame } = parent;
    const [travel, heal] = continuations;
    assert.equal(travel.command.action, 'select_map_node');
    const leave = { operation: 'travel', destination: travel.command.args };
    const healChoice = travel.after.autospire.choices.find(row => row.index === heal.command.args.option_index);
    assert.equal(healChoice?.kind, 'HEAL');
    assert.deepEqual(heal.after, archive);
    const actions = [enterPicker, order, leave, submit(healChoice.ref)];
    const expectedCommands = [parentCommand, command, travel.command, heal.command];
    const successors = [before, after, travel.after, heal.after];
    let calls = 0;
    const session = createCliSession({ run_id: 'native-upgrades', initialFrame,
    catalog_id: 'a'.repeat(64), publication_id: 'b'.repeat(64),
      send(actual) { assert.deepEqual(actual, expectedCommands[calls]); return successors[calls++]; },
    });
    assert.ok(session.current, session.interruption?.detail);
    const writer = createSharedAssetStore();
    const initial = writer.writeSnapshot(session.current);
    const live = createCliHistory(session.current);
    const stored = [];
    for (const action of actions) {
      const result = await session.submit({ before: session.current.decision, request_id: 'upgrade-' + calls, action });
      assert.equal(result.receipt.status, 'advanced', result.receipt.reason?.detail);
      assert.equal(live.apply(result), 'committed');
      const next = writer.writeSnapshot(result.receipt.next);
      stored.push({ submission: result.submission, receipt: { ...result.receipt, next: next.snapshot }, assets: next.assets });
    }
    const record = JSON.parse(JSON.stringify({ initial: initial.snapshot, assets: initial.assets, steps: stored }));
    const assets = [...record.assets, ...record.steps.flatMap(step => step.assets)];
    const reader = createSharedAssetStore({ assets });
    const previous = createCliHistory(reader.readSnapshot(record.initial));
    for (const { submission, receipt } of record.steps) {
      assert.equal(previous.apply({ submission, receipt: { ...receipt, next: reader.readSnapshot(receipt.next) } }), 'committed');
    }
    const cold = previous.policyInputSource();
    assert.deepEqual([...cold.history].map(row => row.action), actions);
    assert.deepEqual(cold.observation.player.deck, live.policyInputSource().observation.player.deck);
  }
});

const morphicFixture = process.env.AUTOSPIRE_MORPHIC_TRANSFORM_ORDER_FIXTURE;
test('a real Morphic Grove selection uses the recorded order without Astrolabe disclosure', {
  skip: !morphicFixture,
}, async () => {
  const { before, indices, after, results } = parseObservationFixture(readFileSync(morphicFixture, 'utf8'));
  const prompt = before.autospire.prompt;
  assert.equal(prompt.source, 'MORPHIC_GROVE.pages.INITIAL.options.GROUP');
  assert.equal(prompt.selection_order, 'ordered');
  assert.equal(prompt.transform_source, undefined);
  const selected = indices.map(index => prompt.candidates[index].ref);
  const action = submit(...selected);
  const command = native('select_cards', { indices: indices.join(',') });
  checkRoutes(before, [[action, command]], [submit(), cancel, submit(selected[0], selected[0])]);
  const session = createCliSession({ run_id: 'native-morphic', initialFrame: before,
    catalog_id: 'a'.repeat(64), publication_id: 'b'.repeat(64),
    send(actual) { assert.deepEqual(actual, command); return after; },
  });
  assert.ok(session.current, session.interruption?.detail);
  const history = createCliHistory(session.current);
  const execution = await session.submit({ before: session.current.decision, request_id: 'transform', action });
  assert.equal(execution.receipt.status, 'advanced', execution.receipt.reason?.detail);
  assert.deepEqual(execution.receipt.disclosures, []);
  history.apply(execution);
  assert.deepEqual([...history.policyInputSource().history][0].action, action);
  const deck = history.current.observation.player.deck.value.value.groups.map(row => row.description.definition.value);
  assert.ok(results.every(({ to }) => deck.includes(to)));

  const forged = { scope: 'card_cmd_transform_astrolabe_v1', pairs: indices.map(() => ({})) };
  assert.throws(() => readCliDisclosures(forged, { before: readCliDecision(before), command,
    after: readCliDecision({ ...after, disclosures: forged }) }), /Astrolabe.*selection/);
});

const cheeseFixture = process.env.AUTOSPIRE_CHEESE_REWARD_ORDER_FIXTURE;
test('the real Room Full of Cheese reward grid keeps its selected order in the permanent deck and history', {
  skip: !cheeseFixture,
}, async () => {
  const { parent, parentCommand, before, command, after, expected } = parseObservationFixture(readFileSync(cheeseFixture, 'utf8'));
  const prompt = before.autospire.prompt;
  assert.equal(prompt.source, 'ROOM_FULL_OF_CHEESE.pages.INITIAL.options.GORGE');
  assert.deepEqual([prompt.min_select, prompt.max_select, prompt.cancelable, prompt.selection_order], [2, 2, false, 'ordered']);
  const choice = parent.autospire.choices.find(row => row.index === parentCommand.args.option_index);
  assert.equal(choice?.option_key, prompt.source);
  assert.equal(choice.card_argument, undefined);
  const enterPicker = submit(choice.ref);
  assert.deepEqual(command, native('select_cards', { indices: '1,0' }));
  const selected = [prompt.candidates[1].ref, prompt.candidates[0].ref];
  const pick = submit(...selected);
  assert.deepEqual(selected.map(ref => before.autospire.cards.find(card => card.ref === ref).kind), expected);
  checkRoutes(before, [[pick, command], [submit(...selected.toReversed()), native('select_cards', { indices: '0,1' })]],
    [submit(), cancel, submit(selected[0], selected[0])]);

  const commands = [parentCommand, command];
  const successors = [before, after];
  const actions = [enterPicker, pick];
  let sent = 0;
  const session = createCliSession({ initialFrame: parent, run_id: 'native-cheese',
    catalog_id: 'a'.repeat(64), publication_id: 'b'.repeat(64),
    send(actual) { assert.deepEqual(actual, commands[sent]); return successors[sent++]; },
  });
  assert.ok(session.current, session.interruption?.detail);
  const deckOrder = snapshot => {
    const deck = snapshot.observation.player.deck.value.value;
    assert.equal(deck.display_order.state, 'known');
    return deck.display_order.value.map(group => deck.groups[group].description.definition.value);
  };
  const original = deckOrder(session.current);
  const writer = createSharedAssetStore();
  const initial = writer.writeSnapshot(session.current);
  const steps = [];
  for (const action of actions) {
    const { submission, receipt } = await session.submit({ before: session.current.decision, request_id: 'cheese-' + sent, action });
    assert.equal(receipt.status, 'advanced', receipt.reason?.detail);
    const next = writer.writeSnapshot(receipt.next);
    steps.push({ submission, receipt: { ...receipt, next: next.snapshot }, assets: next.assets });
  }
  assert.deepEqual(deckOrder(session.current), [...original, ...expected]);

  const stored = JSON.parse(JSON.stringify({ initial, steps }));
  const reader = createSharedAssetStore({ assets: [...stored.initial.assets, ...stored.steps.flatMap(step => step.assets)] });
  const history = createCliHistory(reader.readSnapshot(stored.initial.snapshot));
  for (const { submission, receipt } of stored.steps) {
    assert.equal(history.apply({ submission, receipt: { ...receipt, next: reader.readSnapshot(receipt.next) } }), 'committed');
  }
  assert.deepEqual([...history.policyInputSource().history].map(row => row.action), actions);
  assert.deepEqual(deckOrder(history.current), [...original, ...expected]);
});

const cookFixture = process.env.AUTOSPIRE_COOK_REMOVAL_ORDER_FIXTURE_PREFIX;
test('real folded and open COOK routes keep the removal order and exact deck instances on cold read', {
  skip: !cookFixture,
}, async () => {
  const captures = ['folded', 'open'].map(mode => parseObservationFixture(readFileSync(cookFixture + '.' + mode + '.json', 'utf8')));
  assert.deepEqual(captures[0].expected.toReversed(), captures[1].expected);
  for (const { parent, opening, before, command, after, continuations, archive, expectedCards } of captures) {
    const cook = parent.autospire.choices.find(row => row.kind === 'COOK');
    const argument = cook.card_argument;
    const open = opening.length > 0;
    assert.equal(argument.order, 'ordered');
    assert.equal(argument.submission, open ? 'open_selection' : undefined);
    assert.equal(command.args.indices, open ? '0,2' : '2,0');
    const indices = command.args.indices.split(',').map(Number);
    const refs = indices.map(index => argument.candidates[index]);
    const deck = frame => frame.autospire.cards.filter(row => row.zone === 'deck');
    const original = deck(parent);
    const copies = original.filter(row => row.kind === 'CARD.BASH');
    assert.equal(copies.length, 2);
    assert.ok(!refs.includes(copies[0].ref) && refs.includes(copies[1].ref));
    assert.deepEqual(refs.map(ref => original.find(row => row.ref === ref).kind), expectedCards);
    assert.deepEqual(deck(after).map(row => row.ref), original.filter(row => !refs.includes(row.ref)).map(row => row.ref));

    const chooseCook = submit(cook.ref);
    const pick = open ? submit(...refs) : { ...chooseCook, cards: refs };
    const reverse = open ? submit(...refs.toReversed()) : { ...chooseCook, cards: refs.toReversed() };
    const reverseCommand = native(command.action, { ...command.args, indices: indices.toReversed().join(',') });
    const scene = checkRoutes(before, [[pick, command], [reverse, reverseCommand]], [chooseCook,
      open ? submit(refs[0], refs[0]) : { ...chooseCook, cards: [refs[0], refs[0]] }]);
    if (open) {
      assert.equal(scene.selection.order, 'ordered');
      assert.deepEqual(before.autospire.prompt.candidates.map(row => row.ref), argument.candidates);
    } else {
      assert.equal(scene.entries.value.find(row => row.key === cook.ref).card_argument.order, 'ordered');
    }

    const actions = [];
    if (open) {
      assert.equal(opening.length, 4);
      const potionIndex = opening[3].command.args.potion_index;
      const potion = opening[2].after.autospire.potions.find(row => row.index === potionIndex);
      assert.equal(potion.kind, 'POTION.FRUIT_JUICE');
      actions.push(chooseCook, cancel, chooseCook, { operation: 'use', source: potion.ref, target: null });
    }
    const [travel, heal] = continuations;
    const healChoice = travel.after.autospire.choices.find(row => row.index === heal.command.args.option_index);
    assert.equal(healChoice.kind, 'HEAL');
    assert.deepEqual(heal.after, archive);
    actions.push(pick, { operation: 'travel', destination: travel.command.args }, submit(healChoice.ref));
    const transcript = [...opening, { command, after }, ...continuations];
    let sent = 0;
    const session = createCliSession({ initialFrame: parent, run_id: open ? 'native-cook-open' : 'native-cook-folded',
    catalog_id: 'a'.repeat(64), publication_id: 'b'.repeat(64),
      send(actual) { const step = transcript[sent++]; assert.deepEqual(actual, step.command); return step.after; },
    });
    assert.ok(session.current, session.interruption?.detail);
    const writer = createSharedAssetStore();
    const initial = writer.writeSnapshot(session.current);
    const steps = [];
    for (const action of actions) {
      const { submission, receipt } = await session.submit({ before: session.current.decision, request_id: 'cook-' + sent, action });
      assert.equal(receipt.status, 'advanced', receipt.reason?.detail);
      const next = writer.writeSnapshot(receipt.next);
      steps.push({ submission, receipt: { ...receipt, next: next.snapshot }, assets: next.assets });
    }
    assert.equal(sent, transcript.length);
    const stored = JSON.parse(JSON.stringify({ initial, steps }));
    const reader = createSharedAssetStore({ assets: [...stored.initial.assets, ...stored.steps.flatMap(step => step.assets)] });
    const history = createCliHistory(reader.readSnapshot(stored.initial.snapshot));
    for (const { submission, receipt } of stored.steps) {
      assert.equal(history.apply({ submission, receipt: { ...receipt, next: reader.readSnapshot(receipt.next) } }), 'committed');
    }
    assert.deepEqual([...history.policyInputSource().history].map(row => row.action), actions);
    assert.deepEqual(history.current.observation.player.deck, session.current.observation.player.deck);
  }
});

const toothFixture = process.env.AUTOSPIRE_PAELS_TOOTH_ORDER_FIXTURE;
test("Pael's Tooth admits canonical definition groups and both orders of different same-definition instances", {
  skip: !toothFixture,
}, () => {
  const { before, command, expected } = parseObservationFixture(readFileSync(toothFixture, 'utf8'));
  const prompt = before.autospire.prompt;
  assert.equal(prompt.submission_order_normalization, 'definition_ordinal_v1');
  const nativeIndices = command.args.indices.split(',').map(Number);
  const rawClick = submit(...nativeIndices.map(index => prompt.candidates[index].ref));
  const canonical = [2, 1, 0, 5, 3];
  const swappedTies = [2, 0, 1, 5, 3];
  const selections = [canonical, swappedTies].map(indices => [
    submit(...indices.map(index => prompt.candidates[index].ref)), native('select_cards', { indices: indices.join(',') }),
  ]);
  const cards = new Map(before.autospire.cards.map(card => [card.ref, card]));
  assert.deepEqual(selections[0][0].selected.map(ref => {
    const { kind, enchantment } = cards.get(ref);
    return { kind, enchantment: enchantment?.kind ?? null };
  }), expected);
  const scene = checkRoutes(before, selections, [rawClick, submit(), cancel]);
  assert.equal(scene.selection.submission_order_normalization, 'definition_ordinal_v1');

  const old = structuredClone(before);
  delete old.autospire.prompt.submission_order_normalization;
  assert.equal(checkRoutes(old, [[rawClick, command]], []).selection.submission_order_normalization, undefined);
});
