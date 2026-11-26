import test from 'node:test';
import assert from 'node:assert/strict';
import { readCliAdvance, readCliDecision, readCliDisclosures } from '../../src/schema/cli-publication.mjs';

const leaveRewards = { cmd: 'action', action: 'leave_rewards', args: {} };
const followMap = { cmd: 'action', action: 'select_map_node', args: { col: 2, row: 1 } };
const endTurn = { cmd: 'action', action: 'end_turn', args: {} };

function decision(revision, phase = 'reward_screen') {
  const state = { type: 'decision', decision: phase, options: ['A', 'B'] };
  const command = { reward_screen: leaveRewards, map_select: followMap, combat_play: endTurn }[phase];
  const parameters = command === followMap ? [{ role: 'map_node', ref: 'next' }] : [];
  const autospire = { schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
    revision, rewards: [], legal_actions: command ? [{ command, parameters }] : [] };
  return { ...state, autospire, label: 'published' };
}
function receipt(start, steps, stop = 'external') {
  return { type: 'advance_result', version: 2, start_revision: start.autospire.revision, steps, stop };
}
const step = (before, after, completed = true) => ({
  command: before.autospire.legal_actions[0].command, after, completed,
});

test('forced transitions retain verified collection issues outside public disclosures', () => {
  const issue = 'rolling_boulder_multi_target_batch_v1';
  {
    const first = decision('r0', 'reward_screen');
    const map = decision('r1', 'map_select');
    const battle = decision('r2', 'combat_play');
    map.autospire.collection_issues = [issue];
    const start = readCliDecision(first);
    const chain = receipt(first, [step(first, map), step(map, battle)]);
    const result = readCliAdvance(start, chain);
    for (const transition of result.transitions) {
      assert.deepEqual(transition.evidence.collection_issues, [issue]);
      assert.deepEqual(transition.disclosures, []);
    }
    assert.deepEqual(readCliAdvance(result.final, receipt(battle, [])).final.collection_issues, [issue]);
    assert.equal(battle.autospire.collection_issues, undefined);
    map.recovered_from = 'unknown';
    assert.throws(() => readCliAdvance(start, chain), /direct successor/);
    const recovered = readCliDecision(map);
    assert.equal(recovered.collection_issues, undefined);
    assert.equal(readCliAdvance(recovered, receipt(map, [], 'pending')).final.collection_issues, undefined);
    delete map.recovered_from;
    map.autospire.character = 'OTHER';
    assert.throws(() => readCliAdvance(start, chain), /this run/);
  }
});

test('collection diagnostics accept only the native field and positive finding', () => {
  const issue = 'rolling_boulder_multi_target_batch_v1';
  for (const value of [[], [issue, issue], ['other_issue'], issue, false, null]) {
    const frame = decision('r0');
    frame.autospire.collection_issues = value;
    assert.throws(() => readCliDecision(frame), /collection issues/);
  }
  const frame = decision('r0');
  frame.collection_issues = [issue];
  assert.throws(() => readCliDecision(frame), /collection issues/);
});

function bridgeCompletion() {
  const event_id = 'EVENT.SLIPPERY_BRIDGE';
  const initialPage = 'SLIPPERY_BRIDGE.pages.INITIAL.description';
  const overcome = 'SLIPPERY_BRIDGE.pages.INITIAL.options.OVERCOME';
  const command = { cmd: 'action', action: 'choose_option', args: { option_index: 7 } };
  const frame = decision('bridge-before', 'event_choice');
  frame.context = { room_type: 'Event', floor: 1, act: 1, ascension: 0 };
  frame.autospire.character = 'CHARACTER.IRONCLAD';
  const choice = { event_id, page_key: initialPage, option_key: overcome, kind: overcome, ref: 'choice:bridge',
    index: 7, enabled: true, action: command.action, argument: 'option_index' };
  frame.autospire.event_page = { event_id, page_key: initialPage, title: 'Slippery Bridge', language: 'en' };
  frame.autospire.choices = [choice];
  frame.autospire.legal_actions = [{ command, parameters: [{ role: 'choice', ref: choice.ref }] }];
  const next = decision('bridge-after', 'map_select');
  next.context = { ...frame.context, room_type: 'Map' };
  next.autospire.character = frame.autospire.character;
  const page = { event_id, page_key: 'SLIPPERY_BRIDGE.pages.OVERCOME.description',
    title: 'Slippery Bridge', language: 'en', description: 'I [red]hate[/red] bridges.' };
  const batch = { scope: 'event_completion_page_v2', before_revision: frame.autospire.revision,
    after_revision: next.autospire.revision, pages: [page],
    source: { event_id, page_key: initialPage, option_key: overcome, option_ref: choice.ref, option_index: choice.index } };
  next.disclosures = batch;
  return { frame, next, choice, page, batch,
    execution: { before: readCliDecision(frame), after: readCliDecision(next), command } };
}

test('Darv transform results bind three public faces in submitted deck-instance order', () => {
  const before = decision('select', 'card_select');
  const after = decision('map', 'map_select');
  const row = index => ({ index, ref: 'deck:' + index });
  const face = id => ({ kind: 'CARD.' + id, card_type: 'Skill', rarity: 'Common', target_type: 'Self',
    upgrade: 0, cost: 1, cost_kind: 'fixed', star_cost: null, star_cost_kind: 'not_applicable',
    keywords: [], replay_count: 0, name: null, description: null });
  const candidates = [0, 1, 2, 3].map(row);
  const prompt = before.autospire.prompt = { kind: 'card_select', source: 'DARV.pages.INITIAL.options.ASTROLABE',
    transform_source: 'RELIC.ASTROLABE', selection_order_schema: 'autospire-selection-order-v3',
    selection_order: 'ordered', selection_ui: 'grid', allow_repeated: false, parameter_role: 'selected',
    min_select: 3, max_select: 3, cancelable: false, candidates };
  const cards = before.autospire.cards = candidates.map(({ ref }, i) =>
    ({ ref, zone: 'deck', kind: face(i).kind, card_type: 'Skill', upgrade: 0 }));
  const command = { cmd: 'action', action: 'select_cards', args: { indices: '3,0,2' } };
  const execution = { before: readCliDecision(before), after: readCliDecision(after), command };
  const pairs = [3, 0, 2].map(i => ({ original_ref: cards[i].ref, original: face(i), replacement: face('R' + i) }));
  after.autospire.cards = [cards[1], ...pairs.map((pair, i) =>
    ({ ref: 'new:' + i, zone: 'deck', kind: pair.replacement.kind, card_type: 'Skill', upgrade: pair.replacement.upgrade }))];
  const batch = after.disclosures = { scope: 'card_cmd_transform_astrolabe_v1', pairs };
  const project = () => readCliDisclosures(after.disclosures, execution);
  assert.deepEqual(project().disclosures.map(item => [item.original_ref, item.before.value.definition.value,
    item.after.value.definition.value]), [['deck:3', 'CARD.3', 'CARD.R3'], ['deck:0', 'CARD.0', 'CARD.R0'],
    ['deck:2', 'CARD.2', 'CARD.R2']]);
  const malformed = structuredClone(after);
  delete malformed.disclosures.pairs[0].original.name;
  assert.throws(() => readCliDisclosures(malformed.disclosures, { ...execution, after: readCliDecision(malformed) }), /disclosed card/);
  assert.throws(() => readCliDisclosures(structuredClone(batch), execution), /attached/);
  for (const invalid of [
    pairs.slice(1), pairs.toReversed(), [pairs[0], pairs[0], pairs[2]],
    [{ ...pairs[0], original_ref: 'deck:1' }, ...pairs.slice(1)],
    [{ ...pairs[0], original: face('OTHER') }, ...pairs.slice(1)],
    [{ ...pairs[0], original: { ...pairs[0].original, upgrade: 1 } }, ...pairs.slice(1)],
    [{ ...pairs[0], original: { ...pairs[0].original, card_type: 'Quest' } }, ...pairs.slice(1)],
    [{ ...pairs[0], original: { ...pairs[0].original, keywords: ['Eternal'] } }, ...pairs.slice(1)],
    [{ ...pairs[0], replacement: { ...pairs[0].replacement, card_type: 'Attack' } }, ...pairs.slice(1)],
    [{ ...pairs[0], replacement: face(1) }, ...pairs.slice(1)],
    [{ ...pairs[0], replacement: pairs[1].replacement }, ...pairs.slice(1)],
    [{ ...pairs[0], replacement: pairs[1].replacement }, { ...pairs[1], replacement: pairs[0].replacement }, pairs[2]],
    [{ ...pairs[0], replacement: { ...face('R'), ref: 'future' } }, ...pairs.slice(1)],
  ]) {
    after.disclosures = { ...batch, pairs: invalid };
    assert.throws(project, /Astrolabe|disclosed card/);
  }
  after.disclosures = batch;
  for (const invalid of ['3,3,2', '03,0,2', '3,2,0', '3,0,9']) {
    execution.command = { ...command, args: { indices: invalid } };
    assert.throws(project, /Astrolabe/);
  }
  execution.command = command;
  for (const invalid of [{ source: 'OTHER' }, { transform_source: undefined }, { selection_order: 'unordered' }]) {
    before.autospire.prompt = { ...prompt, ...invalid };
    assert.throws(project, /Astrolabe/);
  }
  before.autospire.prompt = prompt;
  cards[3].zone = 'hand';
  assert.throws(project, /deck card/);

  const offer = decision('darv-offer', 'event_choice');
  const event_id = 'EVENT.DARV', page_key = 'DARV.pages.INITIAL.description';
  const option = 'DARV.pages.INITIAL.options.ASTROLABE';
  offer.autospire.event_page = { event_id, page_key };
  offer.autospire.cards = [
    { ...cards[0], card_type: 'Quest', keywords: [] },
    { ...cards[1], card_type: 'Skill', keywords: ['Eternal'] },
    { ...cards[2], card_type: 'Skill', keywords: [] },
  ];
  const choose = { cmd: 'action', action: 'choose_option', args: { option_index: 1 } };
  offer.autospire.choices = [{ index: 1, ref: 'choice:star', enabled: true, kind: option, option_key: option,
    event_id, page_key, action: 'choose_option', argument: 'option_index' }];
  offer.autospire.legal_actions = [{ command: choose, parameters: [{ role: 'choice', ref: 'choice:star' }] }];
  after.disclosures = { ...batch, pairs: [pairs[2]] };
  after.autospire.cards = [...offer.autospire.cards.slice(0, 2),
    { ref: 'new', zone: 'deck', kind: face('R2').kind, card_type: 'Skill', upgrade: 0 }];
  const auto = { before: readCliDecision(offer), after: execution.after, command: choose };
  const readAuto = () => readCliDisclosures(after.disclosures, auto);
  assert.equal(readAuto().disclosures[0].original_ref, 'deck:2');
  offer.autospire.cards[1].keywords = [];
  assert.throws(readAuto, /number of selected/);
  offer.autospire.cards[1].keywords = ['Eternal'];
  offer.autospire.choices[0].option_key = 'PROCEED';
  assert.throws(readAuto, /Darv/);
});

test('decision decoding borrows the frame and its extensions and validates required fields', () => {
  const frame = decision('a', 'combat_play');
  const decoded = readCliDecision(frame);
  assert.strictEqual(decoded.state, frame);
  assert.strictEqual(decoded.publication, frame.autospire);
  assert.equal(decoded.revision, 'a');
  assert.equal(decoded.phase, 'combat_play');
  assert.deepEqual(decoded.state.options, ['A', 'B']);
  for (const broken of [
    { ...frame, decision: undefined },
    { ...frame, autospire: { ...frame.autospire, revision: null } },
    { ...frame, autospire: { ...frame.autospire, legal_actions: null } },
    { type: 'error' },
  ]) assert.throws(() => readCliDecision(broken), /decision/);
});

test('advance v2 borrows the start and each successor in order', () => {
  const a = decision('a', 'reward_screen'), b = decision('b', 'map_select');
  const c = decision('c', 'combat_play');
  const start = readCliDecision(a);
  const received = readCliAdvance(start, receipt(a, [step(a, b), step(b, c)]));
  const [first, second] = received.transitions;
  assert.equal(first.before, start);
  assert.equal(first.after.frame, b);
  assert.equal(second.before, first.after);
  assert.equal(second.after.frame, c);
  assert.equal(received.final, second.after);
  assert.equal(received.stop, 'external');
  assert.deepEqual(received.transitions.map(s => s.command), [leaveRewards, followMap]);

  const zero = readCliAdvance(received.final, receipt(c, []));
  assert.deepEqual(zero.transitions, []);
  assert.equal(zero.final, received.final);
});

test('each automatic stop is accepted at its matching boundary', () => {
  const a = decision('a'), b = decision('b', 'map_select'), empty = decision('e', 'event_choice');
  const terminal = decision('t', 'game_over');
  const unchanged = decision('u');
  a.autospire.extra = { revision: 'x', value: [1, { amount: 2 }] };
  unchanged.autospire.extra = { value: [1, { amount: 2 }], revision: 'x' };

  for (const [initial, steps, stop] of [
    [a, [step(a, b)], 'budget'],
    [a, [step(a, unchanged)], 'no_progress'],
    [a, [step(a, terminal)], 'terminal'],
    [terminal, [], 'terminal'],
    [a, [step(a, empty)], 'empty'],
    [empty, [], 'empty'],
    [a, [step(a, b, false)], 'pending'],
    [a, [step(a, terminal, false)], 'pending'],
    [a, [step(a, b)], 'pending'],
    [a, [], 'pending'],
  ]) {
    const start = readCliDecision(initial);
    const result = readCliAdvance(start, receipt(initial, steps, stop));
    assert.equal(result.stop, stop);
    assert.equal(result.transitions.length, steps.length);
    if (steps.length) {
      assert.equal(result.final.frame, steps.at(-1).after);
      assert.equal(result.transitions.at(-1).completed, steps.at(-1).completed);
    } else {
      assert.equal(result.final, start);
    }
  }
  unchanged.autospire.extra.revision = 'changed';
  assert.throws(() => readCliAdvance(readCliDecision(a),
    receipt(a, [step(a, unchanged)], 'no_progress')), /advance stop/);
});

test('advance binds the actual request budget and ignores its version', () => {
  const a = decision('a', 'reward_screen'), b = decision('b', 'map_select');
  const c = decision('c', 'combat_play');
  const start = readCliDecision(a);
  const request = { cmd: 'advance', revision: start.revision, max_steps: 2, version: 1 };
  const reached = receipt(a, [step(a, b), step(b, c)], 'external');
  const stopped = receipt(a, [step(a, b)], 'budget');
  assert.equal(readCliAdvance(start, reached, request).stop, 'external');
  assert.equal(readCliAdvance(start, reached, { ...request, max_steps: 3 }).stop, 'external');
  assert.equal(readCliAdvance(start, stopped, { ...request, max_steps: 1 }).stop, 'budget');
  assert.throws(() => readCliAdvance(start, stopped, request), /submitted request/);
  for (const invalid of [{ max_steps: 1 }, { max_steps: 0 }, { max_steps: 33 }, { max_steps: '2' },
    { max_steps: 2.5 }, { revision: 'other' }, { cmd: 'action' }]) {
    assert.throws(() => readCliAdvance(start, reached, { ...request, ...invalid }), /submitted request/);
  }
});

test('automatic receipts cannot relabel a policy choice as a forced transition', () => {
  const combat = decision('combat', 'combat_play'), after = decision('next', 'combat_play');
  const branch = decision('branch', 'map_select');
  branch.autospire.legal_actions.push({
    command: { ...followMap, args: { col: 3, row: 1 } }, parameters: [{ role: 'map_node', ref: 'other' }],
  });
  const rewards = decision('rewards');
  rewards.autospire.rewards = [{ ref: 'reward:0', enabled: false }];
  for (const before of [combat, branch, rewards]) {
    assert.throws(() => readCliAdvance(readCliDecision(before), receipt(before, [step(before, after)])), /advance step/);
  }
  const event = decision('event', 'event_choice');
  event.autospire.choices = [
    { enabled: true, kind: 'PROCEED', action: 'choose_option', argument: 'option_index', index: 0, ref: 'choice:0' },
  ];
  event.autospire.legal_actions = [
    { command: { cmd: 'action', action: 'choose_option', args: { option_index: 0 } },
      parameters: [{ role: 'choice', ref: 'choice:0' }] },
  ];
  assert.equal(readCliAdvance(readCliDecision(event), receipt(event, [step(event, after)])).transitions.length, 1);
  const [route] = event.autospire.legal_actions;
  const parameters = route.parameters;
  for (const malformed of [[], [{ role: 'source', ref: 'choice:0' }], [{ role: 'choice', ref: 'another' }],
    [...parameters, { role: 'choice', ref: 'duplicate' }]]) {
    route.parameters = malformed;
    assert.throws(() => readCliAdvance(readCliDecision(event), receipt(event, [step(event, after)])), /advance step/);
  }
  route.parameters = parameters;
  event.autospire.choices[0].kind = 'PURCHASE';
  assert.throws(() => readCliAdvance(readCliDecision(event), receipt(event, [step(event, after)])), /advance step/);
});

test('event completion notice retains visible text for the bound Overcome command', () => {
  const { batch, execution, page, frame, next } = bridgeCompletion();
  const result = readCliDisclosures(batch, execution);
  const event_page = { event_id: page.event_id, page_key: page.page_key, language: 'en' };
  assert.deepEqual(result, { disclosure_coverage: 'partial', disclosures: [{ kind: 'notice', event_page, content: {
    kind: 'inline', value: {
      title: { state: 'known', value: [{ kind: 'text', text: 'Slippery Bridge', emphasis: 'plain' }] },
      description: { state: 'known', value: [
        { kind: 'text', text: 'I ', emphasis: 'plain' },
        { kind: 'text', text: 'hate', emphasis: 'negative' },
        { kind: 'text', text: ' bridges.', emphasis: 'plain' },
      ] },
      notes: { state: 'not_provided' },
    },
  } }] });
  frame.autospire.event_page.language = 'zh';
  next.disclosures = { ...batch, pages: [{ ...page, language: 'zh' }] };
  assert.equal(readCliDisclosures(next.disclosures, execution).disclosures[0].event_page.language, 'zh');
});

test('event completion rejects wrong scope, source, route, successor and unresolved public text', () => {
  const { batch, execution, page, frame, next } = bridgeCompletion();
  const cardScope = 'card_cmd_preview_single_combat_v1';
  for (const confused of [
    { ...batch, scope: cardScope }, { scope: cardScope, cards: [page] },
    { scope: batch.scope, pages: [{ kind: 'CARD.BASH', description: 'Deal damage.' }] },
    { scope: batch.scope, cards: [page] }, { ...batch, cards: [] },
    { ...batch, pages: [page, page] }, { ...batch, pages: [{ ...page, ref: 'private' }] },
  ]) assert.throws(() => readCliDisclosures(confused, execution), /disclosure|disclosed card/);

  const badPages = [
    { event_id: 'EVENT.OTHER' }, { page_key: frame.autospire.event_page.page_key }, { language: 'zh' },
    { title: 'Unbound Title' }, { description: page.page_key }, { description: 'I hate {hidden}.' },
    { description: ' ' }, { description: 'x\u0000y' },
  ];
  for (const fields of badPages) {
    next.disclosures = { ...batch, pages: [{ ...page, ...fields }] };
    assert.throws(() => readCliDisclosures(next.disclosures, execution), /native source event|visible text/);
  }
  next.disclosures = batch;
  const changedEvent = structuredClone(frame);
  changedEvent.autospire.event_page.event_id = 'EVENT.OTHER';
  const changedOption = structuredClone(frame);
  changedOption.autospire.choices[0].option_key = 'SLIPPERY_BRIDGE.pages.INITIAL.options.HOLD_ON_0';
  const changedRoute = structuredClone(frame);
  changedRoute.autospire.legal_actions[0].parameters[0].ref = 'blended-ref';
  for (const before of [changedEvent, changedOption, changedRoute]) {
    assert.throws(() => readCliDisclosures(batch, { ...execution, before: readCliDecision(before) }));
  }
  assert.throws(() => readCliDisclosures(batch), /not bound/);
  assert.throws(() => readCliDisclosures(batch, {
    ...execution, after: readCliDecision(decision('bridge-before', 'map_select')),
  }), /map successor/);
  assert.throws(() => readCliDisclosures(batch, {
    ...execution, after: readCliDecision(decision('future', 'combat_play')),
  }), /map successor/);
  const { disclosures, ...cached } = next;
  assert.throws(() => readCliDisclosures(disclosures, {
    ...execution, after: readCliDecision(cached),
  }), /not attached/);
  assert.throws(() => readCliDisclosures(batch, {
    ...execution, command: { ...execution.command, args: { option_index: 0 } },
  }), /published source option/);
});

test('advance v2 cannot attach the notice to a different forced step or auto-select Overcome', () => {
  const { batch, execution, frame, next, choice } = bridgeCompletion();
  delete next.disclosures;
  const reward = decision('reward');
  reward.autospire.character = next.autospire.character;
  reward.context = frame.context;
  assert.throws(() => readCliAdvance(readCliDecision(reward), receipt(reward, [
    { ...step(reward, next), disclosures: batch },
  ], 'budget')), /not bound/);
  const markedStep = { command: execution.command, after: next, completed: true, disclosures: batch };
  assert.throws(() => readCliAdvance(execution.before, receipt(frame, [markedStep], 'budget')), /advance step/);
  choice.kind = 'PROCEED';
  assert.throws(() => readCliAdvance(execution.before, receipt(frame, [markedStep], 'budget')), /published source option/);
});

test('malformed receipts cannot provide a trusted successor', () => {
  const a = decision('a'), b = decision('b', 'map_select'), c = decision('c', 'combat_play');
  const same = decision('same');
  const start = readCliDecision(a);
  const cases = [
    receipt(a, [step(a, same)], 'budget'),
    receipt(a, [step(a, same)], 'pending'),
    receipt(a, [step(a, same), step(same, c)]),
    receipt(b, [step(a, c)]),
    receipt(a, [step(a, b), step(a, c)]),
    receipt(a, [step(a, b), step(b, a)]),
    receipt(a, [step(a, b), step(b, decision('b', 'combat_play'))]),
    receipt(a, [{ ...step(a, c), command: { cmd: 'quit' } }]),
    receipt(a, [{ ...step(a, c), executed: true }]),
    receipt(a, [{ ...step(a, c), before: a }]),
    { ...receipt(a, [step(a, c)]), final: c },
    receipt(a, [step(a, b, false), step(b, c)]),
    receipt(a, [step(a, c, false)]),
    receipt(a, [step(a, decision('t', 'game_over'), false)], 'terminal'),
    receipt(a, [step(a, b)], 'external'),
    receipt(a, [step(a, b)], 'empty'),
    receipt(a, [step(a, c)], 'budget'),
    receipt(a, [step(a, b)], 'no_progress'),
    receipt(a, [step(a, b)], 'terminal'),
    receipt(a, [], 'budget'),
    receipt(a, [], 'no_progress'),
    receipt(a, [], 'arbitrary'),
  ];
  for (const frame of cases) assert.throws(() => readCliAdvance(start, frame));
});

