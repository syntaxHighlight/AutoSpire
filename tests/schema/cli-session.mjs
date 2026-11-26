import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import { createCliSession } from '../../src/schema/cli-session.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { scoreCliLiveRun } from '../../src/schema/cli-live-run.mjs';
import { readCliAdvance, readCliDecision, readCliDisclosures } from '../../src/schema/cli-publication.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const run_id = 'run';
const profile = { producer_id: '0'.repeat(64) };
const endTurn = { operation: 'end_turn' };

function decision(revision, phase = 'combat_play', { outcome, source, choices = [] } = {}) {
  const state = {
    type: 'decision', decision: phase,
    context: { ascension: 0, act: 1, floor: 1, room_type: 'Monster' },
    player: { hp: 50, max_hp: 80, deck: [] },
    ...(phase === 'game_over' ? { victory: outcome, ...(source ? { outcome_source: source } : {}) } : {}),
  };
  const legal_actions = phase === 'combat_play'
    ? [{ command: { cmd: 'action', action: 'end_turn', args: {} }, parameters: [] }]
    : choices.map(choice => ({
      command: { cmd: 'action', action: 'choose_option', args: { option_index: choice.index } },
      parameters: [{ role: 'choice', ref: choice.ref }],
    }));
  return {
    ...state,
    autospire: {
      schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
      revision, legal_actions, cards: [], choices,
      character: 'CHARACTER.IRONCLAD',
      ...(phase === 'combat_play' ? { enemies: [], combat_pile_inspection: 'available' } : {}),
      ...(choices.length === 0 ? {} : { event_page: {
        event_id: 'EVENT.TRIAL', page_key: 'ABANDON_RUN_CONFIRMATION.header',
      } }),
    },
  };
}

function session(send, extra = {}) {
  return createCliSession({
    send, run_id, catalog_id: '1'.repeat(64), publication_id: '2'.repeat(64),
    initialFrame: decision('cli-0'), ...extra,
  });
}

test('merchant feedback requires the submitted slot, the failed purchase and its actual shop successor', () => {
  const command = { cmd: 'action', action: 'buy_potion', args: { potion_index: 2 } };
  const entry = { ref: 'vial', index: 2, enabled: true, action: 'buy_potion', argument: 'potion_index',
    offer_kind: 'potion', definition_id: 'POTION.FRUIT_JUICE' };
  const route = { command, parameters: [{ role: 'shop_entry', ref: 'vial' }] };
  const first = decision('at-shop', 'shop');
  first.autospire.choices = [entry];
  first.autospire.legal_actions = [route];
  const before = readCliDecision(first);
  for (const status of ['FailureForbidden', 'FailureSpace']) {
    const next = decision('still-shopping', 'shop');
    const batch = { scope: 'merchant_purchase_failure_v1', shop_entry: 'vial', status };
    next.disclosures = batch;
    next.autospire.choices = [{ ...entry, enabled: false }];
    const after = readCliDecision(next);
    const execution = { before, command, after };
    assert.deepEqual(readCliDisclosures(batch, execution).disclosures,
      [{ kind: 'merchant_purchase_failure', shop_entry: 'vial', status }]);
    assert.throws(() => readCliDisclosures(batch, { ...execution, command: { ...command, args: { potion_index: 1 } } }));
    assert.throws(() => readCliDisclosures({ ...batch, shop_entry: 'different' }, execution));
    assert.throws(() => readCliDisclosures({ ...batch, status: 'Success' }, execution));
    assert.throws(() => readCliDisclosures({ ...batch }, execution), /direct execution response/);
    next.autospire.choices = [];
    assert.throws(() => readCliDisclosures(batch, execution), /shelf/);
  }
  const missing = { ...entry };
  delete missing.definition_id;
  first.autospire.choices = [missing];
  const next = decision('unidentified-shelf', 'shop');
  next.autospire.choices = [missing];
  next.disclosures = { scope: 'merchant_purchase_failure_v1', shop_entry: 'vial', status: 'FailureForbidden' };
  assert.throws(() => readCliDisclosures(next.disclosures, { before, command, after: readCliDecision(next) }), /shelf/);
});

const merchantFixture = process.env.AUTOSPIRE_SHOP_FAILURE_FIXTURE;
test('Sozu shop feedback survives the real session and enters only the next policy history', { skip: !merchantFixture }, async () => {
  const { captures } = parseObservationFixture(readFileSync(merchantFixture, 'utf8'));
  assert.equal(captures.length, 2);
  for (const { before, command, after, cached } of captures) {
    const run = session(actual => { assert.deepEqual(actual, command); return after; },
      { initialFrame: before });
    const history = createCliHistory(run.current);
    const previousView = history.view();
    const key = after.disclosures.shop_entry;
    const result = await run.submit({ request_id: 'attempt', before: run.current.decision,
      action: { operation: 'buy', shop_entry: key } });
    assert.equal(result.receipt.status, 'advanced');
    assert.deepEqual(result.receipt.disclosures, [{ kind: 'merchant_purchase_failure', shop_entry: key, status: 'FailureForbidden' }]);
    assert.equal(result.receipt.next.observation.scene.type, 'shop');
    history.apply(result);
    assert.equal(previousView.length, 0);
    assert.equal(history.view().length, 1);
    assert.equal(cached.disclosures, undefined);
  }
});

test('session binds card parameters to the full catalog identity independently of the raw capture', () => {
  const catalog_id = '3'.repeat(64);
  const index = { catalog_id, source_id: '4'.repeat(64), id: '5'.repeat(64), verify() {} };
  const current = session(() => {}, { catalog_id, canonicalCardParameters: index });
  assert.equal(current.current?.catalog_id, catalog_id);
  assert.throws(() => session(() => {}, { catalog_id: index.source_id, canonicalCardParameters: index }), /different catalog/);
});

const submission = (request_id, before = { run_id, revision: 0 }, action = endTurn) =>
  ({ request_id, before, action });

test('only the direct confirmed successor of a submitted action can report its progress', async () => {
  const initial = { ...decision('cli-0'), execution_progress: 0 };
  assert.equal(session(() => null, { initialFrame: initial }).interruption.code, 'invalid_observation');
  for (const reply of [
    { ...decision('cli-0'), execution_progress: 0 },
    { ...decision('cli-1'), recovered_from: 'end_turn', execution_progress: 0 },
    { type: 'error', error_kind: 'rejection', message: 'unchanged', execution_progress: 0 },
    { ...decision('cli-1'), execution_progress: { floors_by_act: [1, 0, 0], bosses_by_act: [0, 0, 0] } },
  ]) {
    const play = session(() => reply);
    const { receipt } = await play.submit(submission('end'));
    assert.equal(receipt.status, 'interrupted');
    assert.equal(receipt.progress, undefined);
  }
});

const boulderFixtures = process.env.AUTOSPIRE_ROLLING_BOULDER_FIXTURES;
test('native multi-target Rolling Boulder is recognized without changing policy inputs',
  { skip: !boulderFixtures }, async () => {
    const issue = ['rolling_boulder_multi_target_batch_v1'];
    const captures = parseObservationFixture(readFileSync(join(boulderFixtures, 'transport.json'), 'utf8')).captures;
    assert.deepEqual(captures.map(row => row.mode), ['ordinary', 'policy']);
    for (const { before, command, after, cached } of captures) {
      const config = { initialFrame: before, profile };
      const active = session(actual => { assert.deepEqual(actual, command); return after; }, config);
      assert.equal(active.collection_issues, undefined);
      const action = submission('end-turn', active.current.decision);
      const result = await active.submit(action);
      assert.equal(result.receipt.status, 'advanced');
      assert.deepEqual(result.evidence.collection_issues, issue);
      assert.deepEqual(readCliDecision(cached).collection_issues, issue);
      const clean = structuredClone(after);
      delete clean.autospire.collection_issues;
      assert.deepEqual(result.receipt, (await session(() => clean, config).submit(action)).receipt);
    }
    const native = parseObservationFixture(readFileSync(join(boulderFixtures, 'fixture.json'), 'utf8'));
    for (const frame of [native.before, native.single_after, native.new_run]) {
      assert.equal(readCliDecision(frame).collection_issues, undefined);
    }
    for (const frame of [native.after, native.later, native.compact, native.terminal]) {
      assert.deepEqual(readCliDecision(frame).collection_issues, issue);
    }
    assert.equal(native.terminal.outcome_source, 'player_death_completed');
  });

test('confirmed collection issues persist through terminal evidence and stay outside the policy history', async () => {
  const issue = 'rolling_boulder_multi_target_batch_v1';
  {
    const first = decision('c0', 'combat_play', {  });
    const next = decision('c1', 'combat_play', {  });
    const terminal = decision('c2', 'game_over', { outcome: false, source: 'player_death_completed' });
    const clean = structuredClone(next);
    next.autospire.collection_issues = [issue];
    const replies = [next, terminal];
    const config = { initialFrame: first, profile };
    const live = session(() => replies.shift(), config);
    const shadow = session(() => clean, config);
    const history = createCliHistory(live.current);
    assert.equal(live.collection_issues, undefined);
    const action = submission('advance', live.current.decision);
    const result = await live.submit(action);
    const unmarked = await shadow.submit(action);
    assert.equal(result.receipt.status, 'advanced');
    assert.deepEqual(result.receipt, unmarked.receipt);
    assert.deepEqual(result.evidence.collection_issues, [issue]);
    assert.equal(unmarked.evidence.collection_issues, undefined);
    history.apply(result);
    const end = await live.submit(submission('terminal', live.current.decision));
    assert.equal(end.receipt.status, 'terminal');
    assert.deepEqual(end.evidence.collection_issues, [issue]);
    assert.ok(Object.isFrozen(live.collection_issues));
    history.apply(end);
    assert.doesNotMatch(JSON.stringify([live.current, [...history.view()]]), /collection_issues|rolling_boulder_multi/);
    assert.deepEqual((await live.submit(action)).evidence.collection_issues, [issue]);
    const resumed = session(() => terminal, { ...config, initialFrame: next });
    assert.deepEqual(resumed.collection_issues, [issue]);
    assert.equal(session(() => null, config).collection_issues, undefined);
  }
});

test('a recovered response, repeated revision, or unsupported terminal cannot establish a collection issue', async () => {
  const issue = 'rolling_boulder_multi_target_batch_v1';
  for (const frame of [
    { ...decision('next'), recovered_from: 'play_card' }, decision('cli-0'),
    decision('terminal', 'game_over', { outcome: false }),
  ]) {
    frame.autospire.collection_issues = [issue];
    const live = session(() => frame, { profile });
    const outcome = await live.submit(submission('untrusted'));
    assert.equal(outcome.receipt.status, 'interrupted');
    assert.equal(outcome.evidence.collection_issues, undefined);
    assert.equal(live.collection_issues, undefined);
  }
});

const cardFace = (kind, name, replay_count) => ({
  kind: `CARD.${kind}`, card_type: 'Skill', rarity: 'Common', target_type: 'Self', upgrade: 1,
  cost_kind: 'fixed', cost: 1, star_cost_kind: 'not_applicable', star_cost: null, keywords: [],
  replay_count, name, description: 'Gain 5 Block.',
});
const disclosure = (...cards) => ({ scope: 'card_cmd_preview_single_combat_v1', cards });
const playCard = { cmd: 'action', action: 'play_card', args: { card_index: 0 } };
const useCard = { operation: 'use', source: 'hand:0', target: null };

function cardDecision() {
  const frame = decision('cli-0');
  frame.autospire.cards.push({
    ref: useCard.source, index: 0, zone: 'hand', kind: 'CARD.HIDDEN_GEM', can_play: true, stats: [],
  });
  frame.autospire.legal_actions.unshift({
    command: playCard, parameters: [{ role: 'source', ref: useCard.source }],
  });
  return frame;
}

test('deduplicates before and after completion, refuses conflicts and serializes stale requests', async () => {
  const transmitted = [];
  let publish;
  const response = new Promise(resolve => { publish = resolve; });
  const current = session(command => { transmitted.push(command); return response; });
  const request = submission('same');
  const first = current.submit(request);
  const duplicate = current.submit({ action: endTurn, ...request });
  assert.equal(duplicate, first);
  const stale = current.submit(submission('concurrent'));
  const conflict = current.submit(submission('same', { run_id, revision: 12 }));
  const crossRun = await current.submit(submission('same', { run_id: 'other', revision: 0 }));
  assert.equal(crossRun.receipt.code, 'stale_decision');
  assert.equal((await conflict).receipt.code, 'request_id_conflict');
  assert.deepEqual(transmitted, [{ cmd: 'action', action: 'end_turn', args: {} }]);
  request.action = { operation: 'open_chest' };
  publish(decision('cli-1'));
  const completed = await first;
  assert.equal(completed.receipt.status, 'advanced');
  assert.equal(completed.receipt.next, current.current);
  assert.deepEqual(completed.receipt.next.decision, { run_id, revision: 1 });
  assert.deepEqual(completed.receipt.continuity, { hand: false, play: false, enemies: false });
  assert.deepEqual(completed.receipt.progress, { state: 'unknown' });
  assert.deepEqual(completed.evidence, {
    producer_id: null, before_cli_revision: 'cli-0', after_cli_revision: 'cli-1',
    before_observation_gaps: [], after_observation_gaps: [],
    disclosures: 'not_provided', ordered_continuity: 'not_provided',
  });
  assert.equal((await stale).receipt.code, 'stale_decision');
  assert.equal(await current.submit(submission('same')), completed);
  assert.equal(transmitted.length, 1);
  assert.throws(() => { completed.receipt.next.decision.revision = 5; }, TypeError);
});

test('local illegality and native pre-submit rejection leave the current decision actionable', async () => {
  const responses = [{ type: 'error', error_kind: 'rejection', message: 'action was rejected' }, decision('cli-1')];
  let sends = 0;
  const current = session(() => responses[sends++]);
  const before = current.current;
  const illegal = await current.submit(submission('illegal', before.decision, { ...endTurn, target: 'other' }));
  assert.equal(illegal.receipt.code, 'illegal_action');
  assert.equal(sends, 0);
  assert.equal((await current.submit(submission('native-rejection'))).receipt.status, 'rejected');
  assert.equal(current.current, before);
  assert.equal(current.interruption, null);
  assert.equal((await current.submit(submission('apply'))).receipt.status, 'advanced');
  assert.equal(sends, 2);
});

test('v2 publishes each automatic successor once and preserves the confirmed prefix on a later fault', async () => {
  const leave = { cmd: 'action', action: 'leave_rewards', args: {} };
  const travel = { cmd: 'action', action: 'select_map_node', args: { row: 1, col: 2 } };
  for (const stop of ['external', 'terminal', 'unconfirmed_terminal', 'interrupted']) {
    const reward = decision('reward', 'reward_screen', {  });
    reward.autospire.rewards = [];
    reward.autospire.legal_actions = [{ command: leave, parameters: [] }];
    const map = decision('map', 'map_select', {  });
    map.autospire.map = [
      { ref: 'node', kind: 'Monster', row: 1, col: 2, visited: false, current: false, children: [] },
    ];
    map.autospire.legal_actions = [
      { command: travel, parameters: [{ role: 'map_node', ref: 'node' }] },
    ];
    const after = stop === 'external' ? decision('combat', 'combat_play', {  }) :
      decision('terminal', 'game_over', { outcome: false,
        source: stop === 'terminal' ? 'player_death_completed' : undefined });
    const confirmed = { command: leave, after: map, completed: true };
    const response = {
      type: 'advance_result', version: 2, start_revision: 'reward',
      stop: stop === 'unconfirmed_terminal' ? 'terminal' : stop,
      steps: stop === 'interrupted' ? [confirmed] : [confirmed, { command: travel, after, completed: true }],
      ...(stop === 'interrupted' ? { failure: { type: 'error', error_kind: 'fault', message: 'Native travel failed' } } : {}),
      };
    const writes = [];
    const run = session(command => { writes.push(command); return response; },
      { initialFrame: reward, profile });
    assert.ok(run.current, JSON.stringify(run.interruption));
    const history = createCliHistory(run.current);
    const before = run.current.decision;
    assert.equal(run.canAdvance, true);
    const execution = run.advance({ before, max_steps: 2 });
    const retry = run.advance({ before, max_steps: 2 });
    const batch = await execution;
    assert.equal((await retry).stop, 'stale');
    assert.deepEqual(writes, [{ cmd: 'advance', revision: 'reward', max_steps: 2 }]);
    assert.equal(batch.steps[0].receipt.next.observation.scene.type, 'map');
    for (const step of batch.steps) {
      assert.equal(step.submission.before, history.current.decision);
      assert.equal(step.substantive, false);
      assert.equal(history.apply(step), 'committed');
    }
    assert.ok([...history.view()].every(entry => entry.automatic));
    assert.equal(await run.submit(batch.steps[0].submission), batch.steps[0]);
    const conflict = await run.submit({
      before: run.current?.decision ?? before, request_id: batch.steps[0].submission.request_id, action: endTurn,
    });
    assert.equal(conflict.receipt.code, 'request_id_conflict');
    assert.equal(writes.length, 1);
    if (stop === 'interrupted' || stop === 'unconfirmed_terminal') {
      assert.equal(batch.stop, 'interrupted');
      assert.equal(batch.steps.length, 1);
      assert.equal(run.current, null);
      assert.equal(batch.interruption.code, stop === 'interrupted' ? 'engine_failure' : 'result_unconfirmed');
      assert.equal(history.end, null);
    } else {
      assert.equal(batch.stop, stop);
      assert.equal(batch.steps.length, 2);
      assert.equal(history.current, run.current);
      assert.equal(history.end?.result, stop === 'terminal' ? 'defeat' : undefined);
      if (stop === 'external') assert.equal(history.policyInputSource().history.length, 0);
    }
  }
});

test('only the owning execution records ordered public card results and partial coverage', async () => {
  const first = decision('cli-1');
  first.disclosures = disclosure(cardFace('Z', 'Transient Z', 2), cardFace('A', 'Transient A', 0));
  const replies = [first, decision('cli-2')];
  const transmitted = [];
  const current = session(command => { transmitted.push(command); return replies.shift(); }, { initialFrame: cardDecision() });
  assert.ok(current.current, current.interruption?.detail);
  assert.equal(current.current.observation.disclosures, undefined);
  const submitted = submission('disclosed', undefined, useCard);
  const applied = await current.submit(submitted);
  const { receipt, evidence } = applied;
  assert.equal(receipt.status, 'advanced');
  assert.equal(receipt.request_id, submitted.request_id);
  assert.deepEqual(receipt.before, submitted.before);
  assert.equal(evidence.before_cli_revision, 'cli-0');
  assert.equal(evidence.after_cli_revision, 'cli-1');
  assert.equal(evidence.disclosures, 'partial');
  assert.ok(receipt.disclosures.every(item => item.kind === 'card_result' && item.before.state === 'not_provided'));
  assert.deepEqual(receipt.disclosures.map(item => item.after.value.definition.value), ['CARD.Z', 'CARD.A']);
  assert.deepEqual(receipt.disclosures[0].after.value.face.value.value.title.value,
    [{ kind: 'text', text: 'Transient Z', emphasis: 'plain' }]);
  assert.equal(receipt.disclosures[0].after.value.parameters.instance.value[0].value.value.value, 2);
  assert.doesNotMatch(JSON.stringify(receipt.next), /Transient [AZ]|disclosures/);
  assert.deepEqual(JSON.parse(JSON.stringify(applied)), applied);
  assert.ok(Object.isFrozen(receipt.disclosures));
  assert.equal(await current.submit(submitted), applied);
  assert.deepEqual(transmitted, [playCard]);

  const next = await current.submit(submission('clean', receipt.next.decision));
  assert.deepEqual(next.receipt.disclosures, []);
  assert.equal(next.evidence.disclosures, 'not_provided');
  assert.deepEqual(transmitted, [playCard, { cmd: 'action', action: 'end_turn', args: {} }]);
});

test('unbound, private, malformed and over-budget disclosures cannot become execution facts', async () => {
  const preview = cardFace('A', null, 0);
  const malformed = [
    { ...decision('cli-1'), disclosures: { ...disclosure(preview), scope: 'unknown' } },
    { ...decision('cli-1'), disclosures: disclosure({ ...preview, index: 8, ref: 'PRIVATE' }) },
    { ...decision('cli-1'), disclosures: disclosure(...Array(52).fill(preview)) },
    { ...decision('cli-1'), disclosures: disclosure() },
    { ...decision('cli-1'), disclosures: { scope: 'event_completion_page_v2', pages: [{
      event_id: 'EVENT.SLIPPERY_BRIDGE', page_key: 'SLIPPERY_BRIDGE.pages.OVERCOME.description',
      language: 'en', title: 'Slippery Bridge', description: 'I hate bridges.',
    }] } },
  ];
  const embedded = decision('cli-1');
  embedded.autospire.disclosures = disclosure(preview);
  for (const frame of [...malformed, embedded]) {
    const current = session(() => frame, { initialFrame: cardDecision() });
    const result = await current.submit(submission('bad-disclosure', undefined, useCard));
    assert.equal(result.receipt.status, 'interrupted');
    assert.equal(result.receipt.reason.code, 'invalid_observation');
    assert.equal(result.evidence.disclosures, 'not_provided');
  }
  const onEndTurn = session(() => ({ ...decision('cli-1'), disclosures: disclosure(preview) }));
  const unbound = await onEndTurn.submit(submission('bad-end-turn'));
  assert.equal(unbound.receipt.reason.code, 'invalid_observation');
  assert.match(unbound.receipt.reason.detail, /not bound to a published combat play_card/);
  const error = session(() => ({ type: 'error', error_kind: 'rejection', disclosures: disclosure(preview) }));
  assert.equal((await error.submit(submission('bad-rejection'))).receipt.reason.code, 'result_unconfirmed');
  const initial = session(() => assert.fail('Incomplete session sent a command'), { initialFrame: malformed[0] });
  assert.equal(initial.current, null);
  assert.equal(initial.interruption.code, 'invalid_observation');
});

test('card disclosure reader verifies the exact joint route and the direct successor', () => {
  const before = cardDecision();
  before.autospire.enemies.push({ ref: 'enemy:2', index: 2 });
  const command = { ...playCard, args: { card_index: 0, target_index: 2 } };
  before.autospire.legal_actions[0] = {
    command, parameters: [{ role: 'source', ref: useCard.source }, { role: 'target', ref: 'enemy:2' }],
  };
  const after = decision('cli-1', 'reward_screen');
  const batch = disclosure(cardFace('A', 'Public A', 1));
  after.disclosures = batch;
  const execution = { before: readCliDecision(before), command, after: readCliDecision(after) };
  assert.equal(readCliDisclosures(batch, execution).disclosure_coverage, 'partial');
  assert.throws(() => readCliDisclosures(batch), /not bound/);
  assert.throws(() => readCliDisclosures(batch, { ...execution, after: undefined }), /not bound/);
  assert.throws(() => readCliDisclosures(batch, { ...execution, after: execution.before }), /not bound/);
  assert.throws(() => readCliDisclosures(batch, {
    ...execution, after: readCliDecision({ ...after, recovered_from: 'fault' }),
  }), /not bound/);
  assert.throws(() => readCliDisclosures(batch, {
    ...execution, after: readCliDecision(decision('cli-1', 'reward_screen')),
  }), /not attached/);
  assert.throws(() => readCliDisclosures(batch, {
    ...execution, command: { ...command, args: { card_index: 0 } },
  }), /not bound/);
  before.autospire.legal_actions.push(before.autospire.legal_actions[0]);
  assert.throws(() => readCliDisclosures(batch, execution), /not bound/);
  before.autospire.legal_actions.pop();
  before.autospire.enemies[0].index = 3;
  assert.throws(() => readCliDisclosures(batch, execution), /not bound/);
  before.autospire.enemies[0].index = 2;
  before.autospire.cards[0].can_play = false;
  assert.throws(() => readCliDisclosures(batch, execution), /not bound/);
  before.autospire.cards[0].can_play = true;
  before.autospire.cards[0].zone = 'draw';
  assert.throws(() => readCliDisclosures(batch, execution), /not bound/);
});

test('advance v2 forced commands cannot claim card previews', () => {
  const leave = { cmd: 'action', action: 'leave_rewards', args: {} };
  const travel = { cmd: 'action', action: 'select_map_node', args: { row: 1, col: 2 } };
  const proceed = { cmd: 'action', action: 'choose_option', args: { option_index: 0 } };
  {
    const reward = decision('reward', 'reward_screen', {  });
    reward.autospire.legal_actions = [{ command: leave, parameters: [] }];
    reward.autospire.rewards = [];
    const map = decision('map', 'map_select', {  });
    map.autospire.legal_actions = [{ command: travel, parameters: [{ role: 'map_node', ref: 'next' }] }];
    const combat = decision('combat', 'combat_play', {  });
    const event = decision('event', 'event_choice', { choices: [
      { enabled: true, kind: 'PROCEED', action: 'choose_option', argument: 'option_index', index: 0, ref: 'choice:0' },
    ] });
    const batch = disclosure(cardFace('Z', 'Transient Z', 2), cardFace('A', 'Transient A', 0));
    const response = {
      type: 'advance_result', version: 2, start_revision: 'reward', stop: 'external',
      steps: [
        { command: leave, after: map, completed: true }, { command: travel, after: event, completed: true },
        { command: proceed, after: combat, completed: true },
      ],
    };
    const start = readCliDecision(reward);
    const read = readCliAdvance(start, response);
    assert.equal(read.transitions.length, 3);
    for (let index = 0; index < response.steps.length; index++) {
      const actual = read.transitions[index];
      assert.deepEqual(actual.disclosures, []);
      assert.equal(actual.disclosure_coverage, 'not_provided');
      assert.equal(actual.after.frame.disclosures, undefined);
      const wrongStep = structuredClone(response);
      wrongStep.steps[index].disclosures = batch;
      assert.throws(() => readCliAdvance(start, wrongStep), /not bound to a published combat play_card/);
    }

    const wrong = structuredClone(response);
    wrong.steps[1].after.disclosures = batch;
    assert.throws(() => readCliAdvance(start, wrong), /must be on their step/);
    assert.throws(() => readCliAdvance(start, { ...response, disclosures: batch }), /advance receipt/);
  }
});

const disclosureFixtures = process.env.AUTOSPIRE_CARD_DISCLOSURE_FIXTURES;
test('captured Hidden Gem executions preserve the public Drain Power face',
  { skip: !disclosureFixtures }, async () => {
    const projected = [];
    for (const name of ['default', 'policy']) {
      const fixture = parseObservationFixture(readFileSync(join(disclosureFixtures, `disclosure-${name}.json`), 'utf8'));
      const { before, command, after } = fixture;
      assert.equal(before.disclosures, undefined);
      const binding = before.autospire.legal_actions.find(row => row.command.action === command.action &&
        row.command.args.card_index === command.args.card_index);
      const source = binding.parameters.find(parameter => parameter.role === 'source').ref;
      assert.equal(before.autospire.cards.find(card => card.ref === source).kind, 'CARD.HIDDEN_GEM');
      let calls = 0;
      const current = session(actual => {
        calls++;
        assert.deepEqual(actual, command);
        return after;
      }, { initialFrame: before,  });
      const request = submission('show-drain-power', current.current.decision, { operation: 'use', source, target: null });
      const { receipt, evidence } = await current.submit(request);
      assert.equal(receipt.status, 'advanced', JSON.stringify(receipt.reason));
      assert.equal(evidence.before_cli_revision, before.autospire.revision);
      assert.equal(evidence.after_cli_revision, after.autospire.revision);
      assert.equal(evidence.disclosures, 'partial');
      assert.equal(receipt.disclosures.length, 1);
      const shown = receipt.disclosures[0].after.value;
      assert.equal(shown.definition.value, 'CARD.DRAIN_POWER');
      assert.equal(shown.parameters.instance.value[0].value.value.value, 2);
      assert.equal(shown.face.state, 'known');
      assert.ok(shown.face.value.value.description.value.some(run => run.text?.includes('Replay')));
      assert.deepEqual(JSON.parse(JSON.stringify(receipt.disclosures)), receipt.disclosures);
      assert.equal(calls, 1);
      projected.push(receipt.disclosures);
    }
    assert.deepEqual(projected[0], projected[1]);
  });

for (const [name, reply, code] of [
  ['native fault', () => ({ type: 'error', error_kind: 'fault', message: 'native fault' }), 'engine_failure'],
  ['native timeout', () => ({ type: 'error', error_kind: 'unconfirmed' }), 'result_unconfirmed'],
  ['lost transport', async () => { throw new Error('EOF after write'); }, 'result_unconfirmed'],
  ['stale raw revision', () => decision('cli-0'), 'result_unconfirmed'],
  ['malformed decision', () => ({ ...decision('cli-1'), decision: null }), 'invalid_observation'],
  ['unrouted successor', () => decision('cli-1', 'unsupported_phase'), 'unsupported_decision'],
  ['unexpected abandonment', () => ({ type: 'abandon_result', outcome: 'abandoned' }), 'result_unconfirmed'],
  ['recovered result outside owned submission', () => ({ ...decision('cli-1'), recovered_from: 'end_turn' }), 'result_unconfirmed'],
]) {
  test(name + ' interrupts and prevents a new native write', async () => {
    let sends = 0;
    const current = session(() => { sends++; return reply(); }, { profile });
    const history = createCliHistory(current.current);
    const request = submission('uncertain');
    const result = await current.submit(request);
    assert.equal(result.receipt.status, 'interrupted');
    assert.equal(result.receipt.reason.code, code);
    assert.equal(result.receipt.outcome_source, undefined);
    assert.equal(history.apply(result), 'interrupted');
    assert.deepEqual(history.end, { kind: 'interrupted', reason: result.receipt.reason });
    assert.equal(current.interruption, result.receipt.reason);
    assert.equal(current.current, null);
    assert.equal(await current.submit(request), result);
    assert.equal((await current.submit(submission('fresh-id'))).receipt.code, 'stale_decision');
    assert.equal(sends, 1);
  });
}

for (const [victory, source] of [
  [true, 'run_ended_victory'], [false, 'run_ended_defeat'], [false, 'player_death_completed'],
]) {
  test('trusts matching pinned terminal evidence ' + source, async () => {
    const current = session(() => decision('cli-1', 'game_over', { outcome: victory, source }), { profile });
    const result = await current.submit(submission('terminal'));
    assert.equal(result.receipt.status, 'terminal');
    assert.equal(result.receipt.outcome_source, source);
    assert.equal(result.receipt.next.observation.scene.result, victory ? 'victory' : 'defeat');
    assert.equal(current.current.actions.kind, 'terminal');
  });
}

test('a CLI terminal boolean without trusted matching evidence never completes a run', async () => {
  for (const extra of [{ profile }, {}]) {
    for (const source of [undefined, 'player_death_completed', 'run_ended_victory']) {
      const current = session(() => decision('cli-1', 'game_over', { outcome: false, source }), extra);
      const { receipt } = await current.submit(submission('terminal'));
      if (extra.profile && source === 'player_death_completed') assert.equal(receipt.status, 'terminal');
      else {
        assert.equal(receipt.status, 'interrupted');
        assert.equal(receipt.reason.code, 'result_unconfirmed');
      }
    }
  }
});

const stonePushFixture = process.env.AUTOSPIRE_STONE_PUSH_FIXTURE;
test('native Stone PUSH remains a confirmed defeat only when death completes', { skip: !stonePushFixture }, async () => {
  const { runtime_identity, standard, compact } = parseObservationFixture(readFileSync(stonePushFixture, 'utf8'));
  assert.equal(runtime_identity.game.sha256, '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4');
  const optionKey = 'STONE_OF_ALL_TIME.pages.INITIAL.options.PUSH';
  const choose = key => ({ operation: 'choose', control: 'submit', selected: [key] });
  function cold(snapshot) {
    const packed = JSON.parse(JSON.stringify(createSharedAssetStore().writeSnapshot(snapshot)));
    assert.ok(packed.assets.some(asset => asset.kind === 'deck'));
    const byId = new Map(packed.assets.map(asset => [asset.id, asset]));
    return createSharedAssetStore({ readAsset: id => byId.get(id) }).readSnapshot(packed.snapshot);
  }
  function applyCold(history, { submission, receipt: { next, ...receipt } }) {
    const saved = JSON.parse(JSON.stringify({ submission, receipt }));
    assert.equal(history.apply({ ...saved, receipt: { ...saved.receipt, next: cold(next) } }), 'committed');
  }
  const hasFairy = observation => observation.player.potions.value.some(row => row.definition.value === 'POTION.FAIRY_IN_A_BOTTLE');
  const warning = (history, before, lethal) => {
    const choice = before.autospire.choices.find(row => row.option_key === optionKey);
    const option = history.policyInputSource().observation.scene.options.value.find(row => row.key === choice.ref);
    assert.deepEqual(option.enabled, { state: 'known', value: true });
    assert.deepEqual(option.lethal_warning, { state: 'known', value: lethal });
    return choice.ref;
  };
  for (const frames of [standard, compact]) {
    const config = { profile: { producer_id: runtime_identity.headless.sha256 } };
    const healthyFrame = frames.revived.healthy;
    const healthy = session(() => assert.fail('healthy PUSH is only observed'), { ...config, initialFrame: healthyFrame });
    assert.ok(healthy.current, healthy.interruption?.detail);
    warning(createCliHistory(cold(healthy.current)), healthyFrame, false);

    for (const name of ['fatal', 'revived']) {
      const { before, command, after, selection_command, selected } = frames[name];
      const replies = [[command, after], ...(name === 'revived' ? [[selection_command, selected]] : [])];
      const live = session(actual => {
        const [expected, reply] = replies.shift();
        assert.deepEqual(actual, expected);
        return reply;
      }, { ...config, initialFrame: before });
      assert.ok(live.current, live.interruption?.detail);
      const history = createCliHistory(cold(live.current));
      assert.deepEqual(history.current.observation.player.hp, { state: 'known', value: 1 });
      assert.equal(hasFairy(history.current.observation), name === 'revived');
      const key = warning(history, before, true);
      const result = await live.submit(submission(name, live.current.decision, choose(key)));
      assert.equal(result.receipt.status, name === 'fatal' ? 'terminal' : 'advanced', result.receipt.reason?.detail);
      assert.equal(result.evidence.producer_id, runtime_identity.headless.sha256);
      assert.equal(result.evidence.before_cli_revision, before.autospire.revision);
      assert.equal(result.evidence.after_cli_revision, after.autospire.revision);
      applyCold(history, result);

      if (name === 'fatal') {
        assert.deepEqual(history.current.observation.player.hp, { state: 'known', value: 0 });
        assert.equal(history.current.observation.scene.result, 'defeat');
        assert.equal(history.current.actions.kind, 'terminal');
        assert.deepEqual(history.end, { kind: 'terminal', result: 'defeat', outcome_source: 'player_death_completed' });
        assert.equal(history.policyInputSource(), null);
        assert.throws(() => scoreCliLiveRun(history, 'victory-binary-v1'), /verified archive run/);
      } else {
        assert.equal(result.receipt.outcome_source, undefined);
        assert.equal(history.end, null);
        const { observation, actions } = history.policyInputSource();
        assert.deepEqual(observation.player.hp, { state: 'known', value: 24 });
        assert.equal(hasFairy(observation), false);
        assert.equal(observation.scene.type, 'card_select');
        assert.equal(actions.kind, 'active');
        const enchantment = observation.scene.selection.enchantment.value;
        assert.equal(enchantment.definition.value, 'ENCHANTMENT.VIGOROUS');
        assert.equal(enchantment.confirmation, 'enchanted_card');
        const selectedCard = after.autospire.prompt.candidates.find(row => String(row.index) === selection_command.args.indices);
        const completed = await live.submit(submission('enchant', live.current.decision, choose(selectedCard.ref)));
        assert.equal(completed.receipt.status, 'advanced', completed.receipt.reason?.detail);
        applyCold(history, completed);
        assert.equal(history.current.observation.scene.type, 'map');
        const deck = history.current.observation.player.deck.value.value.groups;
        const enhanced = deck.filter(row => row.description.enchantment.value?.definition.value === 'ENCHANTMENT.VIGOROUS');
        assert.deepEqual(enhanced.map(({ count, description }) => [count, description.definition.value, description.enchantment.value.amount]),
          [[1, 'CARD.STRIKE_IRONCLAD', { state: 'known', value: 8 }]]);
        assert.equal(history.end, null);
      }
      assert.equal(replies.length, 0);
    }
  }
});

test('only the associated Trial confirmation can yield native abandonment', async () => {
  const choices = ['confirm', 'cancel'].map((answer, index) => ({
    ref: 'trial:' + answer, index, kind: 'GENERIC_POPUP.' + answer, enabled: true,
    action: 'choose_option', argument: 'option_index',
    event_id: 'EVENT.TRIAL', page_key: 'ABANDON_RUN_CONFIRMATION.header', option_key: 'GENERIC_POPUP.' + answer,
  }));
  const initialFrame = decision('trial', 'event_choice', { choices });
  for (const [answer, reply, status] of [
    ['confirm', { type: 'abandon_result', outcome: 'abandoned' }, 'abandoned'],
    ['cancel', { type: 'abandon_result', outcome: 'abandoned' }, 'interrupted'],
    ['confirm', decision('cli-1', 'game_over', { outcome: false, source: 'run_ended_defeat' }), 'interrupted'],
  ]) {
    const current = session(() => reply, { profile, initialFrame });
    assert.ok(current.current, JSON.stringify(current.interruption));
    const history = createCliHistory(current.current);
    const result = await current.submit(submission(answer, current.current.decision,
      { operation: 'choose', control: 'submit', selected: ['trial:' + answer] }));
    const { receipt } = result;
    assert.equal(receipt.status, status);
    assert.equal(receipt.outcome_source, undefined);
    assert.equal(history.apply(result), status);
    assert.equal(history.end.kind, status);
    assert.equal(current.current, null);
  }
});

test('unsupported initial states produce a collection interruption without invoking the channel', async () => {
  const current = session(() => assert.fail('No action should be sent'), { initialFrame: decision('cli-0', 'unknown') });
  assert.equal(current.current, null);
  assert.equal(current.interruption.code, 'unsupported_decision');
  assert.equal((await current.submit(submission('never-sent'))).receipt.code, 'stale_decision');
});
