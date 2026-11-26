import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { readCliAdvance, readCliDecision, readCliDisclosures } from '../../src/schema/cli-publication.mjs';
import { createCliSession } from '../../src/schema/cli-session.mjs';
import { createSharedAssetStore, packCliReceipt, unpackCliReceipt } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const model = 'EVENT.THIS_OR_THAT';
const opening = 'THIS_OR_THAT.pages.INITIAL.description';
const ending = 'THIS_OR_THAT.pages.PLAIN.description';
const selected = 'THIS_OR_THAT.pages.INITIAL.options.PLAIN';
const wongoEvent = 'EVENT.WELCOME_TO_WONGOS';
const wongoOpening = 'WELCOME_TO_WONGOS.pages.INITIAL.description';
const wongoLeave = 'WELCOME_TO_WONGOS.pages.INITIAL.options.LEAVE';
const wongoEnding = 'WELCOME_TO_WONGOS.pages.LEAVE.description';
const pick = { cmd: 'action', action: 'choose_option', args: { option_index: 0 } };
const target = { ref: 'map:1:2:3', kind: 'Monster', row: 2, col: 3, current: false, visited: false, children: [] };
const travel = { cmd: 'action', action: 'select_map_node', args: { row: target.row, col: target.col } };
const mapRoute = { command: travel, parameters: [{ role: 'map_node', ref: target.ref }] };
const notice = { kind: 'notice',
  event_page: { event_id: model, page_key: ending, language: 'en' },
  content: { kind: 'inline', value: {
    title: { state: 'known', value: [{ kind: 'text', emphasis: 'plain', text: 'This or That?' }] },
    description: { state: 'known', value: [{ kind: 'text', emphasis: 'negative', text: 'The arms are gone.' }] },
    notes: { state: 'not_provided' },
  } },
};

function decision(phase, room_type, revision, details = {}) {
  const state = { type: 'decision', decision: phase,
    context: { act: 1, floor: 1, room_type, ascension: 0 },
    player: { hp: 50, max_hp: 80, gold: 99, deck: [] } };
  const autospire = { schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
    revision, character: 'CHARACTER.IRONCLAD', map: [target], legal_actions: [], cards: [], ...details };
  return { ...state, autospire };
}

function fixture({ forced = false } = {}) {
  const event_id = forced ? 'EVENT.RELIC_TRADER' : model;
  const page_key = forced ? 'RELIC_TRADER.pages.INITIAL.description' : opening;
  const option_key = forced ? 'PROCEED' : selected;
  const title = forced ? 'Relic Trader' : 'This or That?';
  const option = { ref: 'event:own', kind: option_key, index: 0, enabled: true, action: 'choose_option',
    argument: 'option_index', event_id, page_key, option_key, context: event_id + ':' + page_key };
  const event_page = { event_id, page_key, language: 'en', title, description: 'The decision is still open.' };
  const before = decision('event_choice', 'Event', 'r-before', { event_page, choices: [option],
    legal_actions: [{ command: structuredClone(pick), parameters: [{ role: 'choice', ref: option.ref }] }] });
  const next = decision('map_select', 'Map', 'r-after', { legal_actions: [structuredClone(mapRoute)] });
  const batch = { scope: 'event_completion_page_v2',
    before_revision: before.autospire.revision, after_revision: next.autospire.revision,
    source: { event_id, page_key, option_key, option_ref: option.ref, option_index: option.index },
    pages: [{ event_id, page_key: forced ? 'RELIC_TRADER.pages.DONE.description' : ending,
      language: 'en', title, description: '[red]The arms are gone.[/red]' }] };
  return { before, next, command: structuredClone(pick), batch, reply: { ...next, disclosures: batch }, option };
}

function session(initialFrame, send, producer_id = 'c'.repeat(64)) {
  return createCliSession({ initialFrame, send, run_id: 'completion', catalog_id: 'a'.repeat(64), publication_id: 'b'.repeat(64),
    profile: { producer_id } });
}

function read({ before, command, reply, batch }) {
  return readCliDisclosures(batch, { before: readCliDecision(before), command, after: readCliDecision(reply) });
}

function nativeRoute(input, event_id, page_key, option_key, completion, title) {
  const { before, option, batch } = input;
  Object.assign(before.autospire.event_page, { event_id, page_key, title });
  Object.assign(option, { event_id, page_key, option_key, kind: option_key, context: event_id + ':' + page_key });
  Object.assign(batch.source, { event_id, page_key, option_key });
  Object.assign(batch.pages[0], { event_id, page_key: completion, title });
  return input;
}

function wongoFixture() {
  const input = nativeRoute(fixture({  }), wongoEvent, wongoOpening, wongoLeave, wongoEnding, 'Welcome to Wongo’s');
  const node = { ref: 'map:2:1:3', kind: 'Unknown', row: 1, col: 3, current: true, visited: true, children: [target.ref] };
  for (const frame of [input.before, input.reply]) {
    Object.assign(frame.context, { act: 2, act_id: 'ACT.HIVE', floor: 16 });
    frame.autospire.map = [{ ...node }, { ...target }];
  }
  input.batch.scope = 'wongo_downgrade_page_v1';
  input.batch.card = { kind: 'CARD.BASH', card_type: 'Attack', rarity: 'Basic', target_type: 'AnyEnemy', upgrade: 0,
    cost_kind: 'fixed', cost: 2, star_cost_kind: 'not_applicable', star_cost: null, keywords: [], replay_count: 0,
    name: 'Bash', description: 'Deal 8 damage.' };
  return input;
}

async function replayWongo({ before, command, reply, batch }, producer) {
  const { execution_progress, ...initialFrame } = before;
  let sent = 0;
  const run = session(initialFrame, actual => { sent++; assert.deepEqual(actual, command); return reply; }, producer);
  assert.ok(run.current, run.interruption?.detail);
  const initial = run.current;
  const assets = new Map();
  const json = value => JSON.parse(JSON.stringify(value));
  const writer = createSharedAssetStore({ writeAsset(asset) { assets.set(asset.id, json(asset)); } });
  const reader = createSharedAssetStore({ readAsset: id => assets.get(id) });
  const cold = snapshot => reader.readSnapshot(json(writer.writeSnapshot(snapshot).snapshot));
  const opening = cold(initial);
  const history = createCliHistory(opening);
  const prefix = history.view();
  const action = { operation: 'choose', control: 'submit', selected: [batch.source.option_ref] };
  const request = { before: initial.decision, request_id: 'leave-wongos', action };
  const execution = await run.submit(request);
  const { receipt } = execution;
  assert.equal(receipt.status, 'advanced', receipt.reason?.detail);
  assert.equal(execution.evidence.disclosures, 'partial');
  assert.equal(prefix.length, 0);
  const { next, ...fields } = packCliReceipt(receipt, initial);
  const archived = unpackCliReceipt({ ...json(fields), next: cold(next) }, opening);
  assert.equal(history.apply({ ...execution, receipt: archived }), 'committed');
  assert.equal(history.apply(await run.submit(request)), 'duplicate');
  assert.equal(sent, 1);
  const [entry] = history.view();
  assert.equal(history.view().length, 1);
  assert.deepEqual(entry.action, action);
  assert.equal(entry.observation.scene.page.value, wongoOpening);
  assert.equal(history.current.observation.scene.type, 'map');
  assert.equal(Object.hasOwn(history.policyInputSource().observation, 'disclosures'), false);
  assert.deepEqual(entry.disclosures, read({ before, command, reply, batch }).disclosures);
  return entry.disclosures;
}

test('Wongo’s downgrade face is first in the single committed receipt and is a detached result', async () => {
  const input = wongoFixture();
  const disclosures = await replayWongo(input);
  assert.deepEqual(disclosures.map(value => value.kind), ['card_result', 'notice']);
  const [card, page] = disclosures;
  assert.deepEqual(card.before, { state: 'not_provided' });
  assert.equal(card.after.value.definition.value, 'CARD.BASH');
  assert.equal(card.after.value.upgrade.value, 0);
  assert.equal(card.after.value.face.value.value.description.value[0].text, 'Deal 8 damage.');
  assert.equal(Object.hasOwn(card, 'original_ref'), false);
  assert.equal(Object.hasOwn(card.after.value, 'ref'), false);
  assert.equal(page.event_page.page_key, wongoEnding);

  delete input.batch.card;
  input.batch.scope = 'event_completion_page_v2';
  assert.deepEqual(await replayWongo(input), [page]);
});

test('Wongo rejects a non-Leave route, foreign map or unconfirmed card in the combined receipt', () => {
  for (const change of [
    input => { input.command.args.option_index = 1; },
    ({ before }) => { before.autospire.legal_actions[0].parameters[0].ref = 'other-choice'; },
    input => nativeRoute(input, wongoEvent, wongoOpening, 'WELCOME_TO_WONGOS.pages.INITIAL.options.FEATURED_ITEM',
      wongoEnding, 'Welcome to Wongo’s'),
    ({ batch }) => { batch.pages[0].page_key = 'WELCOME_TO_WONGOS.pages.FEATURED_ITEM.description'; },
    ({ batch }) => { batch.before_revision = 'other-revision'; },
    ({ batch }) => { batch.after_revision = 'other-revision'; },
    ({ batch }) => { batch.scope = 'event_completion_page_v2'; },
    ({ batch }) => { delete batch.card; },
    ({ batch }) => { batch.card = null; },
    ({ batch }) => { batch.card.upgrade = 1; },
    ({ batch }) => { batch.card.ref = 'private-object'; },
    ({ batch }) => { batch.card.original_ref = 'prior-object'; },
    ({ batch }) => { batch.card.enchantment = { kind: 'ENCHANTMENT.CLONE' }; },
    ({ before, reply }) => { before.context.act = reply.context.act = 1; },
    ({ reply }) => { reply.context.act_id = 'ACT.OVERGROWTH'; },
    ({ reply }) => { reply.player.hp = 0; },
    ({ reply }) => { reply.autospire.map[0].col++; },
    ({ reply }) => { delete reply.autospire.map[0].current; },
    ({ reply }) => { reply.recovered_from = 'choose_option'; },
    ({ reply }) => { reply.autospire.prompt = { kind: 'card_select' }; },
    input => { input.batch = structuredClone(input.batch); },
  ]) {
    const input = wongoFixture();
    change(input);
    assert.throws(() => read(input), /Wongo|Event completion|event completion|disclosed card|not attached/);
  }

  const input = wongoFixture();
  const { disclosures, ...after } = input.reply;
  const start = readCliDecision(input.before);
  assert.throws(() => readCliAdvance(start, {
    type: 'advance_result', version: 2, start_revision: start.revision, stop: 'external',
    steps: [{ command: input.command, after, completed: true, disclosures }],
  }), /disconnected CLI advance step/);
});

function bookFixture() {
  const event_id = 'EVENT.SELF_HELP_BOOK';
  const page_key = 'SELF_HELP_BOOK.pages.INITIAL.description';
  const option_key = 'SELF_HELP_BOOK.pages.INITIAL.options.READ_THE_BACK';
  const title = 'Self-Help Book';
  const event = nativeRoute(fixture({  }), event_id, page_key, option_key, 'SELF_HELP_BOOK.pages.READ_THE_BACK.description', title);
  const map = [{ ...target, ref: 'map:0:0:3', row: 0, current: true, visited: true }, target];
  const card = (ref, kind) => ({ zone: 'deck', ref, kind, index: null, upgrade: 0, cost_kind: 'fixed', cost: 1,
    rarity: 'Basic', card_type: 'Attack', target_type: 'AnyEnemy', stats: [], enchantment: null, keywords: [] });
  const deck = [card('first', 'CARD.STRIKE_IRONCLAD'), card('second', 'CARD.BASH')];
  const prompt = { kind: 'card_select', source: option_key,
    event_origin: { event_id, page_key, option_key, title, language: 'en' },
    selection_order_schema: 'autospire-selection-order-v3', selection_order: 'unordered', selection_ui: 'grid',
    parameter_role: 'selected', allow_repeated: false, cancelable: false, min_select: 1, max_select: 1,
    candidates: deck.map(({ ref }, index) => ({ ref, index })),
  };
  const before = decision('card_select', 'Event', 'r-select', { map, prompt, cards: deck });
  const next = decision('map_select', 'Map', 'r-map', { map: structuredClone(map), legal_actions: [structuredClone(mapRoute)],
    cards: [deck[0], { ...deck[1], enchantment: { kind: 'ENCHANTMENT.SHARP', amount: 2, ref: 'sharp', stats: [] } }],
  });
  const selected_ref = deck[1].ref;
  const command = { cmd: 'action', action: 'select_cards', args: { indices: '1' } };
  const batch = { scope: 'self_help_book_selection_completion_v1', before_revision: 'r-select', after_revision: 'r-map',
    source: { event_id, page_key, option_key, selected_ref }, pages: [{ ...event.batch.pages[0] }] };
  return { before, next, command, batch, reply: { ...next, disclosures: batch }, event, selected_ref };
}

test('Self Help Book completion binds the checked card instance and exact visible enchantment', async () => {
  const fit = bookFixture();
  assert.equal(read(fit).disclosures[0].event_page.page_key, 'SELF_HELP_BOOK.pages.READ_THE_BACK.description');
  const { before, reply, command, event, selected_ref } = fit;
  const run = session(event.before, actual => {
    if (actual.action === 'choose_option') { assert.deepEqual(actual, event.command); return before; }
    assert.deepEqual(actual, command);
    return reply;
  });
  assert.ok(run.current, run.interruption?.detail);
  const history = createCliHistory(run.current);
  const open = await run.submit({ before: run.current.decision, request_id: 'read',
    action: { operation: 'choose', control: 'submit', selected: [event.option.ref] } });
  assert.equal(open.receipt.status, 'advanced', open.receipt.reason?.detail);
  assert.deepEqual(open.receipt.disclosures, []);
  history.apply(open);
  const prior = run.current;
  const answer = { before: prior.decision, request_id: 'enchant',
    action: { operation: 'choose', control: 'submit', selected: [selected_ref] } };
  const result = await run.submit(answer);
  assert.equal(result.receipt.status, 'advanced', result.receipt.reason?.detail);
  const restored = unpackCliReceipt(JSON.parse(JSON.stringify(packCliReceipt(result.receipt, prior))), prior);
  assert.equal(history.apply({ submission: answer, receipt: restored }), 'committed');
  assert.equal(history.current.observation.scene.type, 'map');
  const [entry, completion] = [...history.view()];
  assert.equal(entry.observation.scene.type, 'event');
  assert.deepEqual(entry.disclosures, []);
  assert.equal(completion.observation.scene.type, 'card_select');
  assert.deepEqual(completion.before, prior.decision);
  assert.deepEqual(completion.disclosures, read(fit).disclosures);

  const cold = session(before, () => reply);
  const fromPicker = await cold.submit({ ...answer, before: cold.current.decision });
  assert.equal(fromPicker.receipt.status, 'advanced', fromPicker.receipt.reason?.detail);
  assert.deepEqual(fromPicker.receipt.disclosures, result.receipt.disclosures);
});

test('Self Help Book rejects legacy or conflicting picker state and a different settlement', () => {
  for (const mutate of [
    ({ before }) => { delete before.autospire.prompt.event_origin; },
    ({ before }) => { before.autospire.prompt.event_origin.title = 'Other book'; },
    ({ before }) => { before.autospire.prompt.source = 'other option'; },
    ({ before }) => { before.autospire.prompt.cancelable = true; },
    ({ before }) => { before.autospire.prompt.min_select = 0; },
    ({ before }) => { before.autospire.prompt.candidates[0].ref = 'second'; },
    ({ before }) => { before.autospire.cards[1].enchantment = { kind: 'ENCHANTMENT.SHARP', amount: 1 }; },
    ({ batch }) => { batch.before_revision = 'r-before'; },
    ({ batch }) => { batch.source.selected_ref = 'first'; },
    ({ batch }) => { batch.pages[0].page_key = 'SELF_HELP_BOOK.pages.READ_PASSAGE.description'; },
    ({ reply }) => { reply.autospire.cards[1].enchantment = { kind: 'ENCHANTMENT.SHARP', amount: 3 }; },
    ({ reply }) => { reply.autospire.cards[1].enchantment = { kind: 'ENCHANTMENT.NIMBLE', amount: 2 }; },
    ({ reply }) => { reply.autospire.cards[1].ref = 'replacement'; },
    ({ reply }) => { reply.autospire.cards[1].kind = 'CARD.STRIKE_IRONCLAD'; },
    ({ reply }) => { reply.autospire.map[0].current = false; reply.autospire.map[1] = { ...target, current: true }; },
    ({ command }) => { command.action = 'skip_select'; },
    ({ command }) => { command.args.indices = '01'; },
    ({ command }) => { command.args.indices = ''; },
    ({ command }) => { command.args.indices = '0,1'; },
  ]) {
    const fit = bookFixture();
    mutate(fit);
    assert.throws(() => read(fit), /Self Help Book/);
  }
});

test('completion belongs to the submitted option and remains in the true before history entry', async () => {
  const { before, next, command, reply, option } = fixture({  });
  let sent = 0;
  const run = session(before, cmd => { sent++; assert.deepEqual(cmd, command); return reply; });
  const initial = run.current;
  const history = createCliHistory(initial);
  const prefix = history.view();
  const action = { operation: 'choose', control: 'submit', selected: [option.ref] };
  const request = { before: initial.decision, request_id: 'choose-plain', action };
  const result = await run.submit(request);
  assert.equal(result.receipt.status, 'advanced', result.receipt.reason?.detail);
  assert.equal(result.evidence.disclosures, 'partial');
  assert.deepEqual(result.receipt.disclosures, [notice]);
  assert.equal(Object.hasOwn(next, 'disclosures'), false);
  assert.equal(run.current.observation.scene.type, 'map');
  assert.equal(JSON.stringify(run.current.observation).includes('The arms are gone.'), false);
  const serialized = JSON.parse(JSON.stringify(packCliReceipt(result.receipt, initial)));
  const restored = unpackCliReceipt(serialized, initial);
  assert.deepEqual(restored, result.receipt);
  assert.equal(history.apply({ ...result, receipt: restored }), 'committed');
  assert.equal(history.apply(await run.submit(request)), 'duplicate');
  assert.equal(sent, 1);
  assert.equal(prefix.length, 0);
  const [entry] = [...history.view()];
  assert.equal(entry.observation.scene.type, 'event');
  assert.deepEqual(entry.observation.scene.page, { state: 'known', value: opening });
  assert.deepEqual(entry.before, initial.decision);
  assert.deepEqual(entry.action, action);
  assert.deepEqual(entry.disclosures, [notice]);
  assert.equal(history.policyInputSource().history.length, 0);
});

test('a map successor without a receipt does not disclose a completion', async () => {
  const { before, next, option } = fixture({  });
  const run = session(before, () => next);
  const result = await run.submit({ before: run.current.decision, request_id: 'without-receipt',
    action: { operation: 'choose', control: 'submit', selected: [option.ref] } });
  assert.equal(result.receipt.status, 'advanced', result.receipt.reason?.detail);
  assert.deepEqual(result.receipt.disclosures, []);
  assert.equal(result.evidence.disclosures, 'not_provided');
});

test('Slippery Bridge completion is bound to exact pages and the original Overcome option', () => {
  const finish = 'SLIPPERY_BRIDGE.pages.OVERCOME.description';
  const bridge = source => nativeRoute(fixture(), 'EVENT.SLIPPERY_BRIDGE',
    `SLIPPERY_BRIDGE.pages.${source}.description`, 'SLIPPERY_BRIDGE.pages.INITIAL.options.OVERCOME', finish, 'Slippery Bridge');
  for (const source of ['INITIAL', 'HOLD_ON_0', 'HOLD_ON_6', 'HOLD_ON_LOOP']) {
    assert.equal(read(bridge(source)).disclosures[0].event_page.page_key, finish);
  }
  for (const source of ['HOLD_ON_7', 'HOLD_ON_OTHER', 'OVERCOME']) {
    assert.throws(() => read(bridge(source)), /native source event/);
  }
});

test('the returned Lantern Key body is titleless; Default pages retain their heading and Trial verdicts use their actual key', () => {
  const lantern = nativeRoute(fixture({  }), 'EVENT.THE_LANTERN_KEY', 'THE_LANTERN_KEY.pages.INITIAL.description',
    'THE_LANTERN_KEY.pages.INITIAL.options.RETURN_THE_KEY', 'THE_LANTERN_KEY.pages.DONE.options.RETURN_THE_KEY.description',
    'The Lantern Key');
  assert.throws(() => read(lantern), /native source event/);
  delete lantern.batch.pages[0].title;
  const [bodyOnly] = read(lantern).disclosures;
  assert.equal(bodyOnly.event_page.event_id, 'EVENT.THE_LANTERN_KEY');
  assert.deepEqual(bodyOnly.content.value.title, { state: 'not_provided' });
  assert.deepEqual(bodyOnly.content.value.description, notice.content.value.description);
  lantern.option.option_key = lantern.option.kind = lantern.batch.source.option_key = 'THE_LANTERN_KEY.pages.INITIAL.options.KEEP_THE_KEY';
  assert.throws(() => read(lantern), /native source event/);

  const trial = nativeRoute(fixture({  }), 'EVENT.TRIAL', 'TRIAL.trialFormat', 'TRIAL.pages.MERCHANT.options.GUILTY',
    'TRIAL.trialResult', 'Trial');
  assert.equal(read(trial).disclosures[0].event_page.page_key, 'TRIAL.trialResult');
  delete trial.batch.pages[0].title;
  assert.throws(() => read(trial), /native source event/);
  trial.batch.pages[0].title = 'Trial';
  trial.option.option_key = trial.option.kind = trial.batch.source.option_key = 'TRIAL.pages.INITIAL.options.REJECT';
  assert.throws(() => read(trial), /native source event/);

  const ancient = nativeRoute(fixture({  }), 'EVENT.DARV', 'DARV.pages.INITIAL.description',
    'DARV.pages.INITIAL.options.ASTROLABE', 'DARV.pages.DONE.description', 'Darv');
  assert.throws(() => read(ancient), /native source event/);
  const genericProceed = nativeRoute(fixture({  }), model, opening, 'PROCEED', ending, 'This or That?');
  assert.throws(() => read(genericProceed), /native source event/);
});

test('each Sunken Treasury chest has its exact native completion page', () => {
  for (const chosen of ['FIRST_CHEST', 'SECOND_CHEST']) {
    const other = chosen === 'FIRST_CHEST' ? 'SECOND_CHEST' : 'FIRST_CHEST';
    const input = nativeRoute(fixture(), 'EVENT.SUNKEN_TREASURY', 'SUNKEN_TREASURY.pages.INITIAL.description',
      `SUNKEN_TREASURY.pages.INITIAL.options.${chosen}`, `SUNKEN_TREASURY.pages.${chosen}.description`, 'Sunken Treasury');
    assert.equal(read(input).disclosures[0].event_page.page_key, `SUNKEN_TREASURY.pages.${chosen}.description`);
    input.batch.pages[0].page_key = `SUNKEN_TREASURY.pages.${other}.description`;
    assert.throws(() => read(input), /native source event/);
  }
});

test('completion requires semantic source, same-room native successor and actual receipt attachment', async () => {
  for (const change of [
    ({ batch }) => { batch.source.event_id = 'EVENT.DOLL_ROOM'; },
    ({ batch }) => { batch.source.page_key = ending; },
    ({ batch }) => { batch.source.option_key = 'THIS_OR_THAT.pages.INITIAL.options.ORNATE'; },
    ({ batch }) => { batch.source.option_ref = 'unselected'; },
    ({ batch }) => { batch.source.option_index = 1; },
    ({ batch }) => { batch.source.before_revision = 'r-before'; },
    ({ batch }) => { delete batch.before_revision; },
    ({ batch }) => { batch.before_revision = 'another-before'; },
    ({ batch }) => { batch.after_revision = 'another-after'; },
    ({ batch }) => { delete batch.source; },
    ({ batch }) => { batch.pages.push(batch.pages[0]); },
    ({ batch }) => { batch.pages[0].page_key = opening; },
    ({ batch }) => { batch.pages[0].page_key = 'DOLL_ROOM.pages.DONE.description'; },
    ({ batch }) => { batch.pages[0].description = '{unresolved}'; },
    ({ batch }) => { batch.pages[0].title = 'Another title'; },
    ({ batch }) => { batch.pages[0].language = 'zh'; },
    ({ before }) => { delete before.autospire.event_page; },
    ({ before }) => {
      before.decision = 'card_select';

    },
    ({ before }) => { before.recovered_from = 'old'; },
    ({ before }) => { before.autospire.prompt = { kind: 'card_select' }; },
    ({ before }) => { before.autospire.choices[0].enabled = false; },
    ({ before }) => { before.autospire.choices.push({ ...before.autospire.choices[0], index: 1 }); },
    ({ before }) => { before.autospire.legal_actions[0].parameters[0].ref = 'different'; },
    ({ before }) => { before.autospire.legal_actions.push(before.autospire.legal_actions[0]); },
    ({ reply }) => { reply.context.floor++; },
    ({ reply }) => { reply.autospire.character = 'CHARACTER.SILENT'; },
    ({ reply }) => { reply.autospire.event_page = { event_id: 'EVENT.DOLL_ROOM' }; },
    ({ reply }) => { reply.autospire.prompt = { kind: 'card_select' }; },
    ({ reply }) => { reply.recovered_from = 'diagnostic'; },
    ({ reply, before }) => { reply.autospire.revision = before.autospire.revision; },
    ({ reply }) => { delete reply.disclosures; },
    input => { input.command = { ...input.command, args: { option_index: 1 } }; },
    input => { input.batch = structuredClone(input.batch); },
  ]) {
    const input = fixture({  });
    change(input);
    assert.throws(() => read(input), /Event completion|event completion|not attached/);
  }

  const { before, reply, option } = fixture({  });
  const bad = session(before, () => ({ type: 'error', error_kind: 'rejection', disclosures: reply.disclosures,
    ...({}) }));
  const outcome = await bad.submit({ before: bad.current.decision, request_id: 'fault', action: {
    operation: 'choose', control: 'submit', selected: [option.ref],
  } });
  assert.equal(outcome.receipt.status, 'interrupted');
  assert.equal(outcome.receipt.disclosures, undefined);
  assert.equal(session(reply, () => assert.fail('initial completion cannot run')).current, null);
});

test('completed advance step alone owns the completion; pending, zero steps and unrelated steps cannot carry it', () => {
  const { before, command, next, batch } = fixture({ forced: true });
  const final = decision('combat_play', 'Monster', 'r-final');
  const step = { command, after: next, completed: true, disclosures: batch };
  const later = { command: travel, after: final, completed: true };
  const payload = { type: 'advance_result', version: 2, start_revision: before.autospire.revision, stop: 'empty',
    steps: [step, later] };
  const start = readCliDecision(before);
  const request = { cmd: 'advance', revision: start.revision, max_steps: 2 };
  const result = readCliAdvance(start, payload, request);
  const [completed] = result.transitions[0].disclosures;
  assert.equal(completed.event_page.page_key, 'RELIC_TRADER.pages.DONE.description');
  assert.equal(completed.content.value.title.value[0].text, 'Relic Trader');
  assert.strictEqual(result.transitions[0].before, start);
  assert.deepEqual(result.transitions[1].disclosures, []);
  assert.equal(result.final.frame.disclosures, undefined);
  const zero = { ...payload, stop: 'pending', steps: [] };
  assert.deepEqual(readCliAdvance(start, zero, request).transitions, []);
  assert.throws(() => readCliAdvance(start, { ...zero, disclosures: batch }, request), /advance receipt/);
  const pending = { ...payload, stop: 'pending', steps: [{ ...step, completed: false }] };
  assert.throws(() => readCliAdvance(start, pending, request), /requires a completed step/);
  const { disclosures, ...withoutDisclosure } = step;
  assert.throws(() => readCliAdvance(start, { ...payload, steps: [withoutDisclosure, { ...later, disclosures }] }, request),
    /direct map successor/);
  assert.throws(() => readCliAdvance(start, { ...payload, steps: [
    { ...withoutDisclosure, after: { ...next, disclosures } }, later,
  ] }, request), /must be on their step/);
  assert.throws(() => readCliAdvance(start, { ...payload, steps: [{ ...step, after: { type: 'error' } }] }, request));
});

const native = process.env.AUTOSPIRE_EVENT_COMPLETION_V2_FIXTURES;
test('native completion receipts round trip through storage', { skip: !native }, async () => {
  const capture = parseObservationFixture(readFileSync(join(native, 'fixture.json'), 'utf8'));
  for (const mode of ['standard', 'compact']) {
    const fixtures = capture[mode];
    const producer = fixtures.identity.runtime_identity.headless.sha256;
    assert.equal(fixtures.identity.runtime_identity.game.sha256, '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4');
    for (const name of ['bridge', 'treasury', 'lantern']) {
      const { before, after, command, poll, source } = fixtures[name];
      const { disclosures, execution_progress, ...successor } = after;
      assert.deepEqual(poll, successor);
      assert.equal(disclosures.scope, 'event_completion_page_v2');
      assert.deepEqual(disclosures.source, source);
      const predecessor = name === 'bridge' ? fixtures.negatives.hold : null;
      const steps = predecessor ? [predecessor, { command, after }] : [{ command, after }];
      const run = session(predecessor?.before ?? before, actual => {
        const step = steps.shift();
        assert.deepEqual(actual, step.command);
        return step.after;
      }, producer);
      assert.ok(run.current, run.interruption?.detail);
      const history = createCliHistory(run.current);
      if (predecessor) {
        assert.deepEqual(predecessor.after, before);
        const hold = predecessor.before.autospire.legal_actions.find(row =>
          row.command.args.option_index === predecessor.command.args.option_index);
        const advanced = await run.submit({ before: run.current.decision, request_id: 'hold-first',
          action: { operation: 'choose', control: 'submit', selected: [hold.parameters.find(({ role }) => role === 'choice').ref] } });
        assert.equal(advanced.receipt.status, 'advanced', advanced.receipt.reason?.detail);
        assert.deepEqual(advanced.receipt.disclosures, []);
        history.apply(advanced);
      }
      const initial = run.current;
      const request = { before: initial.decision, request_id: 'native-complete', action: {
        operation: 'choose', control: 'submit', selected: [source.option_ref],
      } };
      const result = await run.submit(request);
      assert.equal(result.receipt.status, 'advanced', result.receipt.reason?.detail);
      const [observed] = result.receipt.disclosures;
      const { event_id, page_key, language } = disclosures.pages[0];
      assert.deepEqual(observed.event_page, { event_id, page_key, language });
      assert.equal(observed.content.value.title.state, name === 'lantern' ? 'not_provided' : 'known');
      assert.equal(observed.content.value.description.state, 'known');
      assert.equal(result.receipt.next.observation.scene.type, 'map');
      const restored = unpackCliReceipt(JSON.parse(JSON.stringify(packCliReceipt(result.receipt, initial))), initial);
      history.apply({ submission: request, receipt: restored });
      const entry = [...history.view()].at(-1);
      assert.equal(entry.observation.scene.page.value, source.page_key);
      assert.equal(entry.action.selected[0], source.option_ref);
      assert.deepEqual(entry.disclosures, [observed]);
    }

    const { before, advance, poll } = fixtures.forced;
    const start = readCliDecision(before);
    const result = readCliAdvance(start, advance, { cmd: 'advance', revision: start.revision, max_steps: 1 });
    assert.equal(result.transitions.length, 1);
    assert.strictEqual(result.transitions[0].before, start);
    assert.equal(result.transitions[0].disclosures[0].event_page.page_key, 'RELIC_TRADER.pages.DONE.description');
    assert.deepEqual(result.final.frame, poll);

    const { opening: openBook, selection } = fixtures.book;
    assert.deepEqual(openBook.after, selection.before);
    const { execution_progress, ...bookPicker } = selection.before;
    assert.equal(openBook.after.disclosures, undefined);
    const { disclosures: bookResult, execution_progress: bookProgress, ...bookMap } = selection.after;
    assert.deepEqual(selection.poll, bookMap);
    const bookRun = session(openBook.before, actual => {
      if (actual.action === 'choose_option') { assert.deepEqual(actual, openBook.command); return openBook.after; }
      assert.deepEqual(actual, selection.command);
      return selection.after;
    }, producer);
    const bookHistory = createCliHistory(bookRun.current);
    const picked = bookResult.source.selected_ref;
    const opened = await bookRun.submit({ before: bookRun.current.decision, request_id: 'book-open',
      action: { operation: 'choose', control: 'submit', selected: [openBook.source.option_ref] } });
    assert.equal(opened.receipt.status, 'advanced', opened.receipt.reason?.detail);
    assert.deepEqual(opened.receipt.disclosures, []);
    bookHistory.apply(opened);
    const pickedFrom = bookRun.current;
    const answer = { before: pickedFrom.decision, request_id: 'book-select',
      action: { operation: 'choose', control: 'submit', selected: [picked] } };
    const completion = await bookRun.submit(answer);
    assert.equal(completion.receipt.status, 'advanced', completion.receipt.reason?.detail);
    const stored = unpackCliReceipt(JSON.parse(JSON.stringify(packCliReceipt(completion.receipt, pickedFrom))), pickedFrom);
    assert.equal(bookHistory.apply({ receipt: stored, submission: answer }), 'committed');
    const [entry] = stored.disclosures;
    assert.equal(entry.event_page.page_key, 'SELF_HELP_BOOK.pages.READ_THE_BACK.description');
    assert.deepEqual([...bookHistory.view()].map(entry => entry.observation.scene.type), ['event', 'card_select']);
    assert.deepEqual([...bookHistory.view()][1].disclosures, [entry]);
    const cold = session(bookPicker, () => selection.after, producer);
    const coldReply = await cold.submit({ ...answer, before: cold.current.decision });
    assert.equal(coldReply.receipt.status, 'advanced', coldReply.receipt.reason?.detail);
    assert.deepEqual(coldReply.receipt.disclosures, [entry]);

    const { ancient, hold } = fixtures.negatives;
    for (const attempted of [ancient, hold, openBook]) {
      const { before, after, command } = attempted;
      assert.equal(after.disclosures, undefined);
      assert.deepEqual(readCliDisclosures(after.disclosures, {
        before: readCliDecision(before), after: readCliDecision(after), command,
      }).disclosures, []);
      const moved = { ...after, disclosures: fixtures.treasury.after.disclosures };
      assert.throws(() => readCliDisclosures(moved.disclosures, {
        before: readCliDecision(before), after: readCliDecision(moved), command,
      }), /Event completion/);
    }
    const treasury = fixtures.treasury;
    const treasuryReceipt = treasury.after.disclosures;
    const transplanted = { ...fixtures.bridge.poll, disclosures: treasuryReceipt };
    assert.throws(() => read({ before: treasury.before, command: treasury.command, reply: transplanted, batch: treasuryReceipt }),
      /direct map successor/);
    const wrongChest = { ...treasuryReceipt, pages: [
      { ...treasuryReceipt.pages[0], page_key: 'SUNKEN_TREASURY.pages.FIRST_CHEST.description' },
    ] };
    assert.throws(() => read({ before: treasury.before, command: treasury.command,
      reply: { ...treasury.after, disclosures: wrongChest }, batch: wrongChest }), /native source event/);
    const misplacedBook = { ...fixtures.bridge.poll, disclosures: bookResult };
    assert.throws(() => read({ before: selection.before, command: selection.command, reply: misplacedBook, batch: bookResult }),
      /direct map successor/);
  }
});

const stale = process.env.AUTOSPIRE_EVENT_COMPLETION_UNBOUND_FIXTURES;
test('unbound v2 notices and legacy native Book windows cannot claim an execution', { skip: !stale || !native }, () => {
  const old = parseObservationFixture(readFileSync(join(stale, 'fixture.json'), 'utf8'));
  const current = parseObservationFixture(readFileSync(join(native, 'fixture.json'), 'utf8'));
  for (const mode of ['standard', 'compact']) {
    const { treasury, negatives } = old[mode];
    const { before, command, after } = treasury;
    assert.equal(after.disclosures.before_revision, undefined);
    assert.throws(() => read({ before, command, reply: after, batch: after.disclosures }), /event completion disclosure/);

    const oldPicker = negatives.book.after;
    const oldAfter = negatives.bookResult;
    assert.equal(oldPicker.autospire.prompt.event_origin, undefined);
    assert.equal(oldAfter.disclosures, undefined);
    const batch = { ...current[mode].book.selection.after.disclosures,
      before_revision: oldPicker.autospire.revision, after_revision: oldAfter.autospire.revision };
    assert.throws(() => read({ before: oldPicker, command: negatives.bookCommand,
      reply: { ...oldAfter, disclosures: batch }, batch }), /native selection origin/);
    assert.equal(negatives.fight.after.disclosures, undefined);
  }
});

const nativeWongo = process.env.AUTOSPIRE_WONGO_LEAVE_FIXTURE;
test('native Wongo Leave holds an ordered preview only where the display was certified',
  { skip: !nativeWongo }, async () => {
    const { identity, captures } = parseObservationFixture(readFileSync(nativeWongo, 'utf8'));
    assert.equal(identity.game.sha256, '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4');
    assert.deepEqual(captures.map(row => row.scenario).sort(), ['empty', 'occupied', 'preview', 'saturated']);
    for (const { scenario, standard, compact } of captures) {
      const observed = [];
      const pair = standard;
      const { before, command, after, poll } = pair;


      const { disclosures: batch, execution_progress, ...map } = after;
      assert.deepEqual(poll, map);
      assert.equal(batch.scope, scenario === 'preview' ? 'wongo_downgrade_page_v1' : 'event_completion_page_v2');
      assert.equal(batch.source.option_key, wongoLeave);
      const disclosures = await replayWongo({ before, command, reply: after, batch }, identity.headless.sha256);
      assert.deepEqual(disclosures.map(row => row.kind), scenario === 'preview' ? ['card_result', 'notice'] : ['notice']);
      assert.equal(disclosures.at(-1).event_page.page_key, wongoEnding);
      if (scenario === 'preview') {
        const [display] = disclosures;
        assert.deepEqual(display.before, { state: 'not_provided' });
        assert.equal(display.after.value.definition.value, batch.card.kind);
        assert.equal(display.after.value.upgrade.value, 0);
        assert.equal(display.after.value.face.value.value.title.state, 'known');
        assert.equal(display.after.value.face.value.value.description.state, 'known');
        assert.equal(Object.hasOwn(display, 'original_ref'), false);
        assert.equal(Object.hasOwn(display.after.value, 'ref'), false);
      } else {
        assert.equal(batch.card, undefined);
      }
      observed.push(disclosures);
      assert.deepEqual(observed[0], observed[1]);
    }
  });
