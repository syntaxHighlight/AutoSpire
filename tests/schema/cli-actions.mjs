import assert from 'node:assert/strict';
import { test } from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { compileActionCodec } from '../../src/schema/action-codec.mjs';

const ref = (role, key) => ({ role, ref: key });
const parameter = (role, value) => ({ role, value });
const operation = name => ({ kind: 'operation', operation: name });
const object = (role, key) => ({ kind: 'object', role, key });
const end = { kind: 'list_end' };
const cancel = { kind: 'cancel' };
const submit = (...selected) => ({ operation: 'choose', control: 'submit', selected });
const cancelAction = { operation: 'choose', control: 'cancel' };
const command = (action, args = {}) => ({ cmd: 'action', action, args });

function legal(action, args, ...parameters) {
  return {
    command: command(action, args), parameters,
  };
}

function choice(ref, index, action = 'choose_option', kind = 'OPTION', argument = 'option_index') {
  return { ref, index, action, kind, argument, enabled: true };
}

function read(phase, fields, commands, { state: extraState = {}, frame: extraFrame = {} } = {}) {
  const state = { type: 'decision', decision: phase, ...extraState };
  return readCliDecision({
    ...state, ...extraFrame,
    autospire: {
      ...fields, schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
      revision: 'cli-revision', legal_actions: commands,
    },
  });
}

function compile(binding) {
  assert.equal(binding.kind, 'active');
  return compileActionCodec({
    schema: 'scene-action-v2', decision: { run_id: 'run', revision: 0 },
    catalog_id: 'a'.repeat(64), publication_id: 'b'.repeat(64),
    observation: { scene: binding.scene }, actions: binding.actions,
  });
}

function verifyFinite(decision, expected, profile) {
  const binding = bindCliActions(decision, profile);
  const codec = compile(binding);
  assert.deepEqual(binding.actions.rules, [{ kind: 'finite', legal: expected }]);
  for (const [index, action] of expected.entries()) {
    const decoded = codec.decode(codec.encode(action));
    assert.deepEqual(decoded, action);
    assert.deepEqual(binding.route(decoded, decision.revision), decision.publication.legal_actions[index].command);
    assert.equal(binding.route(decoded, 'stale-revision'), null);
    assert.equal(binding.route({ ...decoded, extra: true }, decision.revision), null);
  }
  return binding;
}

test('combat bindings preserve the joint target and original native index', () => {
  const fields = {
    cards: [{ ref: 'hand:1', index: 1, zone: 'hand' }],
    enemies: [{ ref: 'enemy:2', index: 2 }, { ref: 'enemy:3', index: 3 }],
    potions: [{ ref: 'potion:5', index: 5 }],
  };
  const rows = [
    legal('play_card', { card_index: 1, target_index: 3 }, ref('source', 'hand:1'), ref('target', 'enemy:3')),
    legal('use_potion', { potion_index: 5 }, ref('source', 'potion:5')),
    legal('discard_potion', { potion_index: 5 }, ref('source', 'potion:5')),
    legal('end_turn', {}),
  ];
  const expected = [
    { operation: 'use', source: 'hand:1', target: 'enemy:3' },
    { operation: 'use', source: 'potion:5', target: null },
    { operation: 'discard', source: 'potion:5' },
    { operation: 'end_turn' },
  ];
  {
    const binding = verifyFinite(read('combat_play', fields, rows, {  }), expected);

    assert.equal(binding.route({ operation: 'use', source: 'hand:1', target: 'enemy:2' }, binding.revision), null);
    assert.equal(binding.route({ operation: 'use', source: 'potion:5' }, binding.revision), null);
  }
  const wrong = legal('play_card', { card_index: 1, target_index: 2 }, ref('source', 'hand:1'), ref('target', 'enemy:3'));
  assert.throws(() => bindCliActions(read('combat_play', fields, [wrong])), /target reference and index disagree/);
});

test('map destinations follow legal action rows while topology verifies the full coordinate pair', () => {
  const map = [
    { ref: 'covered', row: 3, col: 6, children: [] },
    { ref: 'adjacent', row: 2, col: 1, children: [] },
  ];
  const binding = verifyFinite(read('map_select', { map }, [legal('select_map_node', { row: 3, col: 6 }, ref('map_node', 'covered'))]),
    [{ operation: 'travel', destination: { row: 3, col: 6 } }]);
  assert.equal(binding.route({ operation: 'travel', destination: { row: 2, col: 1 } }, binding.revision), null);
  assert.throws(() => bindCliActions(read('map_select', { map },
    [legal('select_map_node', { row: 3, col: 1 }, ref('map_node', 'covered'))])), /joint destination/);
});

test('crystal commands bind the tool, native option index, and original cell together', () => {
  const state = {
    crystal_context: { grid_width: 11, grid_height: 11 },
    crystal_cells: [{ ref: 'cell23', x: 2, y: 3, hidden: true }, { ref: 'cell24', x: 2, y: 4, hidden: true }],
  };
  const fields = {
    choices: [
      { ...choice('small23', 70), tool: 'small', cell_ref: 'cell23' },
      { ...choice('big24', 93), tool: 'big', cell_ref: 'cell24' },
    ],
    potions: [{ ref: 'potion', index: 1 }],
  };
  const rows = [
    legal('choose_option', { option_index: 70 }, ref('choice', 'small23'), parameter('tool', 'small'), parameter('x', 2), parameter('y', 3)),
    legal('choose_option', { option_index: 93 }, ref('choice', 'big24'), parameter('tool', 'big'), parameter('x', 2), parameter('y', 4)),
  ];
  const options = { state, frame: { minigame: 'crystal_sphere' } };
  const binding = verifyFinite(read('event_choice', fields, rows, options), [
    { operation: 'divine', tool: 'small', x: 2, y: 3 }, { operation: 'divine', tool: 'big', x: 2, y: 4 },
  ]);
  assert.equal(binding.route({ operation: 'divine', tool: 'small', x: 2, y: 4 }, binding.revision), null);
  const wrong = structuredClone(rows);
  wrong[0].parameters[3].value = 4;
  assert.throws(() => bindCliActions(read('event_choice', fields, wrong, options)), /original cell, and native option disagree/);
  const verified = { producer_id: 'e'.repeat(64) };
  const potionFrame = read('event_choice', fields, [...rows,
    legal('use_potion', { potion_index: 1 }, ref('source', 'potion')),
    legal('discard_potion', { potion_index: 1 }, ref('source', 'potion'))], options);
  const fixed = verifyFinite(potionFrame, [...binding.actions.rules[0].legal,
    { operation: 'use', source: 'potion', target: null }, { operation: 'discard', source: 'potion' }], verified);
  assert.equal(fixed.producer_id, verified.producer_id);
  assert.throws(() => bindCliActions(potionFrame, { ...verified, producer_id: 'unverified' }), /SHA-256 identity/);
});

test('normal shop, rest, event and reward rows keep their distinct operations', () => {
  const choices = [
    choice('card', 3, 'buy_card', 'CARD', 'card_index'),
    choice('relic', 1, 'buy_relic', 'RELIC', 'relic_index'),
    choice('item', 0, 'buy_potion', 'POTION', 'potion_index'),
    choice('leave', 0, 'leave_room', 'EXIT', null),
  ];
  verifyFinite(read('shop', { choices }, [
    legal('buy_card', { card_index: 3 }, ref('shop_entry', 'card')),
    legal('buy_relic', { relic_index: 1 }, ref('shop_entry', 'relic')),
    legal('buy_potion', { potion_index: 0 }, ref('shop_entry', 'item')),
    legal('leave_room', {}, ref('choice', 'leave')),
  ]), ['card', 'relic', 'item'].map(shop_entry => ({ operation: 'buy', shop_entry })).concat({ operation: 'leave', scope: 'room' }));

  for (const phase of ['rest_site', 'event_choice']) {
    const field = { choices: [choice('normal', 0)] };
    verifyFinite(read(phase, field, [legal('choose_option', { option_index: 0 }, ref('choice', 'normal'))]), [submit('normal')]);
  }

  const rewards = [{ ref: 'r', index: 0, enabled: true }];
  const take = legal('take_reward', { reward_index: 0 }, ref('reward', 'r'));
  const skip = legal('skip_reward', { reward_index: 0 }, ref('reward', 'r'));
  const answers = [{ operation: 'take_reward', reward: 'r' }, { operation: 'skip_reward', reward: 'r' }];
  verifyFinite(read('reward_screen', { rewards }, [take, skip, legal('leave_rewards', {})]),
    [...answers, { operation: 'leave', scope: 'rewards' }]);
  verifyFinite(read('treasure', { rewards }, [take, skip], { state: { treasure_stage: 'revealed' } }), answers);
  verifyFinite(read('treasure', {}, [legal('open_chest', {})], { state: { treasure_stage: 'unopened' } }), [{ operation: 'open_chest' }]);
  const missing = bindCliActions(read('treasure', { rewards }, [take], { state: { treasure_stage: 'revealed' } }));
  assert.deepEqual(missing.gaps, [{ code: 'missing_treasure_skip_route', ref: 'r' }]);
});

test('card reward alternatives and bundles are single item choices at their published instance routes', () => {
  const binding = verifyFinite(read('card_reward', {
    prompt: { kind: 'card_reward', candidates: [{ ref: 'gift', index: 0 }], alternatives: [{ ref: 'skip', index: 0, kind: 'Skip' }] },
  }, [
    legal('select_card_reward', { card_index: 0 }, ref('reward_card', 'gift')),
    legal('select_reward_alternative', { alternative_index: 0 }, ref('reward_alternative', 'skip')),
  ]), [submit('gift'), submit('skip')]);
  assert.equal(binding.route(cancelAction, binding.revision), null);
  verifyFinite(read('bundle_select', {
    prompt: { kind: 'bundle_select', candidates: [{ ref: 'pack', index: 0, cards: ['member'] }] },
  }, [legal('select_bundle', { bundle_index: 0 }, ref('bundle', 'pack'))]), [submit('pack')]);
});

function pending(min_select, max_select, selection_ui, selection_order, cancelable) {
  const keys = ['c:z', 'c:a', 'c:m'];
  const cards = keys.map(ref => ({ ref, zone: 'hand' }));
  const candidates = keys.map((ref, index) => ({ ref, index }));
  return read('card_select', { cards, prompt: {
    kind: 'card_select', candidates, min_select, max_select, cancelable, parameter_role: 'selected',
    selection_order_schema: 'autospire-selection-order-v3', selection_ui, selection_order, allow_repeated: false,
  } }, []);
}

test('noncombat reward choices preserve potion slots and combat selectors cannot execute a potion', () => {
  function reward(fields) {
    return read('card_reward', {
      prompt: { kind: 'card_reward', candidates: [{ ref: 'reward', index: 0 }], alternatives: [] },
      potions: [{ ref: 'vial', index: 0, slot: 1 }], ...fields,
    }, [
      legal('select_card_reward', { card_index: 0 }, ref('reward_card', 'reward')),
      legal('discard_potion', { potion_index: 0 }, ref('source', 'vial')),
    ]);
  }
  const binding = bindCliActions(reward({ enemies: null }));
  const discard = { operation: 'discard', source: 'vial' };
  assert.deepEqual(binding.route(discard, binding.revision), command('discard_potion', { potion_index: 0 }));
  assert.deepEqual(compile(binding).decode(compile(binding).encode(discard)), discard);
  for (const combat of [{ enemies: [] }, { combat_pile_inspection: 'blocked' }]) {
    assert.throws(() => bindCliActions(reward(combat)), /pending combat choice/);
  }
});

test('the current selector contract preserves both orders of a grid answer when card movement depends on order', () => {
  const input = pending(2, 2, 'grid', 'ordered', false);
  const prompt = input.publication.prompt;
  const binding = bindCliActions(input);
  const codec = compile(binding);
  for (const [selected, indices] of [[['c:z', 'c:a'], '0,1'], [['c:a', 'c:z'], '1,0']]) {
    const action = submit(...selected);
    assert.deepEqual(codec.decode(codec.encode(action)), action);
    assert.deepEqual(binding.route(action, binding.revision), command('select_cards', { indices }));
  }
  prompt.selection_order = 'unordered';
  const unordered = bindCliActions(input);
  assert.equal(unordered.route(submit('c:a', 'c:z'), unordered.revision), null);
});

test('pending selections keep CLI order, clamp only the upper bound, and canonicalize aliases for the empty answer', () => {
  const hand = bindCliActions(pending(0, 999999999, 'hand', 'ordered', true));
  const handCodec = compile(hand);
  const singleHand = bindCliActions(pending(1, 1, 'hand', 'unordered', false));
  const singleGrid = bindCliActions(pending(1, 1, 'grid', 'unordered', false));
  assert.equal(singleHand.scene.selection.ui, 'hand');
  assert.equal(singleGrid.scene.selection.ui, 'grid');
  assert.equal(singleHand.scene.selection.order, singleGrid.scene.selection.order);
  assert.equal(hand.scene.selection.maximum, 3);
  const reverse = submit('c:m', 'c:z');
  const encoded = handCodec.encode(reverse);
  assert.deepEqual(encoded.tokens, [operation('choose'), object('selected_card', 'c:m'), object('selected_card', 'c:z'), end]);
  assert.deepEqual(hand.route(handCodec.decode(encoded), hand.revision), command('select_cards', { indices: '2,0' }));
  assert.deepEqual(handCodec.encode(submit()).tokens, [operation('choose'), end]);
  assert.deepEqual(hand.route(submit(), hand.revision), command('select_cards', { indices: '' }));
  assert.equal(handCodec.encode(cancelAction), null);
  assert.equal(hand.route(cancelAction, hand.revision), null);

  const grid = bindCliActions(pending(2, 2, 'grid', 'unordered', true));
  const gridCodec = compile(grid);
  assert.deepEqual(gridCodec.inspect_prefix([operation('choose')]).legal_next, [cancel, object('selected_card', 'c:z'), object('selected_card', 'c:a')]);
  assert.deepEqual(gridCodec.encode(cancelAction).tokens, [operation('choose'), cancel]);
  assert.deepEqual(grid.route(cancelAction, grid.revision), command('select_cards', { indices: '' }));
  assert.deepEqual(grid.route(submit('c:z', 'c:m'), grid.revision), command('select_cards', { indices: '0,2' }));
  for (const action of [reverse, submit(), submit('c:a', 'c:a'), submit('unknown', 'c:z'), { ...submit('c:z'), cards: ['c:a'] }]) {
    assert.equal(gridCodec.encode(action), null);
    assert.equal(grid.route(action, grid.revision), null);
  }
  assert.throws(() => bindCliActions(pending(4, 999999999, 'grid', 'unordered', false)), /invalid selection bounds/);
});

test('unpublished parent arguments and other missing action branches prevent a policy decision', () => {
  const rest = bindCliActions(read('rest_site', {
    choices: [choice('heal', 0), choice('smith', 1, 'choose_option', 'SMITH'), choice('cook', 2, 'choose_option', 'COOK')],
  }, ['heal', 'smith', 'cook'].map((key, option_index) => legal('choose_option', { option_index }, ref('choice', key)))));
  assert.equal(rest.kind, 'incomplete');
  assert.deepEqual(rest.gaps.map(gap => [gap.code, gap.option_kind]),
    [['unpublished_card_argument', 'SMITH'], ['unpublished_card_argument', 'COOK']]);
  assert.equal(rest.actions, undefined);
  assert.equal(rest.route, undefined);

  const shop = bindCliActions(read('shop', {
    choices: [choice('remove', 0, 'remove_card', 'remove_card', null)],
  }, [legal('remove_card', {}, ref('shop_entry', 'remove'))]));
  assert.equal(shop.kind, 'incomplete');
  assert.equal(shop.gaps[0].code, 'unpublished_card_argument');

  const missing = bindCliActions(read('rest_site', { choices: [choice('heal', 0)] }, []));
  assert.equal(missing.gaps[0].code, 'missing_enabled_cli_choice');
  const missingPrompt = bindCliActions(read('card_select', {}, []));
  assert.equal(missingPrompt.gaps[0].code, 'missing_cli_selection_prompt');
});

const cardArgument = (candidates, count) => ({
  candidates, minimum: count, maximum: count, allow_repeated: false, order: 'unordered',
});
const deck = (...keys) => keys.map(ref => ({ ref, zone: 'deck' }));
const buyCards = (shop_entry, ...cards) => ({ operation: 'buy', shop_entry, cards });
const optionCards = (key, ...cards) => ({ ...submit(key), cards });

test('published removal arguments use one native command at the candidate ordinal', () => {
  const cards = deck('copy:z', 'copy:a', 'curse');
  const choices = [
    choice('relic', 0, 'buy_relic', 'RELIC', 'relic_index'),
    { ...choice('remove', 0, 'remove_card', 'remove_card', null),
      card_argument: cardArgument(['curse', 'copy:z', 'copy:a'], 1) },
  ];
  const rows = [legal('buy_relic', { relic_index: 0 }, ref('shop_entry', 'relic')),
    legal('remove_card', {}, ref('shop_entry', 'remove'))];
  {
    const binding = bindCliActions(read('shop', { choices, cards }, rows, {  }));
    const codec = compile(binding);
    assert.deepEqual(binding.actions.rules, [
      { kind: 'finite', legal: [{ operation: 'buy', shop_entry: 'relic' }] },
      { kind: 'purchase_cards', shop_entry: 'remove' },
    ]);
    const chosen = buyCards('remove', 'copy:a');
    const encoded = codec.encode(chosen);
    assert.deepEqual(encoded.tokens, [operation('buy'), object('shop_entry', 'remove'), object('argument_card', 'copy:a'), end]);
    assert.deepEqual(binding.route(codec.decode(encoded), binding.revision), command('remove_card', { indices: '2' }));
    for (const naked of [{ operation: 'buy', shop_entry: 'remove' }, buyCards('remove'), buyCards('remove', 'future')]) {
      assert.equal(codec.encode(naked), null);
      assert.equal(binding.route(naked, binding.revision), null);
    }
    assert.equal(binding.route(chosen, 'stale'), null);
  }
  const unknown = structuredClone(choices);
  unknown[1].card_argument.candidates[1] = 'unknown';
  assert.throws(() => bindCliActions(read('shop', { choices: unknown, cards }, rows)), /published deck instances/);
});

test('SMITH and COOK use scoped card argument candidates and keep finite rest choices', () => {
  const cards = deck('a', 'z', 'curse', 'b');
  const choices = [
    choice('heal', 0),
    { ...choice('smith', 1, 'choose_option', 'SMITH'), card_argument: cardArgument(['a', 'z', 'b'], 1) },
    { ...choice('cook', 2, 'choose_option', 'COOK'), card_argument: cardArgument(['curse', 'a', 'z', 'b'], 2) },
  ];
  const rows = choices.map(row => legal('choose_option', { option_index: row.index }, ref('choice', row.ref)));
  const binding = bindCliActions(read('rest_site', { choices, cards }, rows, {  }));
  const codec = compile(binding);
  assert.deepEqual(binding.actions.rules, [
    { kind: 'finite', legal: [submit('heal')] },
    { kind: 'option_cards', option: 'smith' }, { kind: 'option_cards', option: 'cook' },
  ]);
  for (const [action, index, indices] of [[optionCards('smith', 'z'), 1, '1'], [optionCards('cook', 'curse', 'z'), 2, '0,2']]) {
    const encoded = codec.encode(action);
    assert.deepEqual(encoded.tokens, [operation('choose'), object('choice_item', action.selected[0]),
      ...action.cards.map(key => object('argument_card', key)), end]);
    assert.deepEqual(binding.route(codec.decode(encoded), binding.revision), command('choose_option', { option_index: index, indices }));
  }
  for (const bad of [submit('smith'), optionCards('smith', 'curse'), optionCards('cook', 'z', 'curse'),
    optionCards('cook', 'curse', 'curse'), optionCards('cook', 'curse'), cancelAction, { ...optionCards('cook', 'a', 'z'), extra: true }]) {
    assert.equal(codec.encode(bad), null);
    assert.equal(binding.route(bad, binding.revision), null);
  }

  choices[2].enabled = false;
  choices[2].card_argument = cardArgument(['curse'], 2);
  const disabled = bindCliActions(read('rest_site', { choices, cards }, rows.slice(0, 2)));
  assert.deepEqual(disabled.scene.entries.value[1].card_argument.candidates, ['curse']);
  assert.equal(disabled.scene.entries.value[1].enabled.value, false);
  assert.ok(compile(disabled).encode(submit('heal')));
  assert.equal(disabled.route(optionCards('cook', 'curse', 'z'), disabled.revision), null);
  delete choices[2].card_argument;
  assert.equal(bindCliActions(read('rest_site', { choices, cards }, rows.slice(0, 2))).kind, 'active');
});

test('only ordered COOK parents preserve both argument sequences and their legal prefixes', () => {
  const options = ['curse', 'strike', 'bash'];
  const cards = deck(...options);
  const parent = choice('cook', 0, 'choose_option', 'COOK');
  const argument = { ...cardArgument(options, 2), order: 'ordered' };
  const row = legal('choose_option', { option_index: 0 }, ref('choice', parent.ref));
  const prefix = [operation('choose'), object('choice_item', parent.ref)];
  {
    const choices = [{ ...parent, card_argument: argument }];
    const binding = bindCliActions(read('rest_site', { choices, cards }, [row], {  }));
    const codec = compile(binding);
    assert.deepEqual(codec.inspect_prefix(prefix).legal_next, options.map(key => object('argument_card', key)));
    assert.deepEqual(codec.inspect_prefix([...prefix, object('argument_card', 'bash')]).legal_next,
      options.slice(0, 2).map(key => object('argument_card', key)));
    for (const [picked, indices] of [[['curse', 'bash'], '0,2'], [['bash', 'curse'], '2,0']]) {
      const action = optionCards(parent.ref, ...picked);
      const encoded = codec.encode(action);
      assert.deepEqual(encoded.tokens, [...prefix, ...picked.map(key => object('argument_card', key)), end]);
      assert.deepEqual(binding.route(codec.decode(encoded), binding.revision), command('choose_option', { option_index: 0, indices }));
    }
    for (const action of [submit(parent.ref), optionCards(parent.ref, 'bash'), optionCards(parent.ref, 'bash', 'bash'),
      optionCards(parent.ref, ...options), cancelAction]) {
      assert.equal(codec.encode(action), null);
      assert.equal(binding.route(action, binding.revision), null);
    }
    const open = [{ ...parent, card_argument: { ...argument, submission: 'open_selection' } }];
    const picker = bindCliActions(read('rest_site', { choices: open, cards }, [row], {  }));
    assert.deepEqual(picker.route(submit(parent.ref), picker.revision), row.command);
    assert.equal(compile(picker).encode(optionCards(parent.ref, 'bash', 'curse')), null);
    assert.equal(picker.route(optionCards(parent.ref, 'bash', 'curse'), picker.revision), null);
  }
  const smith = [{ ...choice('smith', 0, 'choose_option', 'SMITH'), card_argument: { ...cardArgument(options, 1), order: 'ordered' } }];
  assert.throws(() => bindCliActions(read('rest_site', { choices: smith, cards }, [])), /parent card argument/);
  const remove = [{ ...choice('remove', 0, 'remove_card', 'remove_card', null),
    card_argument: { ...cardArgument(options, 1), order: 'ordered' } }];
  assert.throws(() => bindCliActions(read('shop', { choices: remove, cards }, [])), /parent card argument/);
});

test('a verified definition-order marker keeps both orders for equal card definitions only', () => {
  const refs = ['zeta', 'alpha-first', 'delta', 'alpha-second', 'beta', 'gamma'];
  const kinds = ['CARD.ZETA', 'CARD.ALPHA', 'CARD.DELTA', 'CARD.ALPHA', 'CARD.BETA', 'CARD.GAMMA'];
  const fixture = () => {
    const cards = refs.map((ref, index) => ({ ref, kind: kinds[index], zone: 'deck' }));
    return read('card_select', { cards, prompt: {
      kind: 'card_select', source: 'PAEL.pages.INITIAL.options.PAELS_TOOTH',
      candidates: refs.map((ref, index) => ({ ref, index })), min_select: 5, max_select: 5, cancelable: false,
      parameter_role: 'selected', selection_ui: 'grid', selection_order_schema: 'autospire-selection-order-v3',
      selection_order: 'ordered', allow_repeated: false, submission_order_normalization: 'definition_ordinal_v1',
    } }, []);
  };
  const binding = bindCliActions(fixture());
  assert.equal(binding.scene.selection.submission_order_normalization, 'definition_ordinal_v1');
  const first = submit('alpha-first', 'alpha-second', 'beta', 'delta', 'zeta');
  const second = submit('alpha-second', 'alpha-first', 'beta', 'delta', 'zeta');
  assert.deepEqual(binding.route(first, binding.revision), command('select_cards', { indices: '1,3,4,2,0' }));
  assert.deepEqual(binding.route(second, binding.revision), command('select_cards', { indices: '3,1,4,2,0' }));
  const descending = submit('zeta', 'alpha-first', 'alpha-second', 'beta', 'delta');
  for (const rejected of [descending, submit('alpha-first', 'alpha-first', 'beta', 'delta', 'zeta'),
    submit('alpha-first', 'beta', 'delta', 'zeta'), cancelAction]) {
    assert.equal(binding.route(rejected, binding.revision), null);
  }
  const old = fixture();
  delete old.publication.prompt.submission_order_normalization;
  const legacy = bindCliActions(old);
  assert.equal(legacy.scene.selection.submission_order_normalization, undefined);
  assert.deepEqual(legacy.route(descending, legacy.revision), command('select_cards', { indices: '0,1,3,4,2' }));

  for (const mutate of [
    ({ prompt }) => { prompt.submission_order_normalization = 'future'; },
    ({ prompt }) => { prompt.selection_ui = 'hand'; },
    ({ prompt }) => { prompt.selection_order = 'unordered'; },
    ({ prompt }) => { prompt.min_select = 4; },
    ({ prompt }) => { prompt.candidates.pop(); },
    ({ prompt }) => { prompt.cancelable = true; },
    ({ cards }) => { cards[0].zone = 'offer'; },
    ({ cards }) => { cards[0].kind = 'RELIC.ZETA'; },
  ]) {
    const decision = fixture();
    mutate(decision.publication);
    assert.throws(() => bindCliActions(decision), /selection.*order/);
  }
});

test('a separate potion window makes opening the native picker the single parent action', () => {
  const cards = deck('a', 'b');
  for (const [phase, name, parent, args, open, combined] of [
    ['rest_site', 'choose_option', choice('entry', 0, 'choose_option', 'SMITH'),
      { option_index: 0 }, submit('entry'), optionCards('entry', 'a')],
    ['shop', 'remove_card', choice('entry', 0, 'remove_card', 'remove_card', null),
      {}, { operation: 'buy', shop_entry: 'entry' }, { operation: 'buy', shop_entry: 'entry', cards: ['a'] }],
  ]) {
    const choices = [{ ...parent, card_argument: { ...cardArgument(['a', 'b'], 1), submission: 'open_selection' } }];
    const row = legal(name, args, ref(phase === 'shop' ? 'shop_entry' : 'choice', 'entry'));
    const binding = bindCliActions(read(phase, { cards, choices }, [row]));
    const codec = compile(binding);
    assert.deepEqual(codec.decode(codec.encode(open)), open);
    assert.deepEqual(binding.route(open, binding.revision), command(name, args));
    assert.equal(codec.encode(combined), null);
    assert.equal(binding.route(combined, binding.revision), null);
  }
});

test('Trial enters and binds a real confirmation decision only with the corresponding evidence', () => {
  const doubleDown = read('event_choice', {
    choices: [{ ...choice('double-down', 0), option_key: 'TRIAL.pages.REJECT.options.DOUBLE_DOWN' }],
  }, [legal('choose_option', { option_index: 0 }, ref('choice', 'double-down'))]);
  verifyFinite(doubleDown, [submit('double-down')]);
  const keys = ['GENERIC_POPUP.confirm', 'GENERIC_POPUP.cancel'];
  const choices = keys.map((option_key, index) => ({ ...choice(option_key, index), event_id: 'EVENT.TRIAL',
    page_key: 'ABANDON_RUN_CONFIRMATION.header', option_key }));
  const rows = keys.map((key, option_index) => legal('choose_option', { option_index }, ref('choice', key)));
  verifyFinite(read('event_choice', { choices }, rows), keys.map(key => submit(key)));
  const missing = bindCliActions(read('event_choice', { choices: choices.slice(0, 1) }, rows.slice(0, 1)));
  assert.equal(missing.kind, 'incomplete');
  assert.equal(missing.gaps[0].code, 'incomplete_trial_abandon_confirmation');
});

test('unrecognized actions and invalid duplicate bindings never produce executable routes', () => {
  const endTurn = legal('end_turn', {});
  const unsupported = bindCliActions(read('combat_play', {}, [endTurn, legal('future_operation', {})]));
  assert.equal(unsupported.kind, 'incomplete');
  assert.equal(unsupported.gaps[0].code, 'unsupported_cli_action');
  assert.throws(() => bindCliActions(read('combat_play', {}, [endTurn, endTurn])), /ambiguous normalized action/);
  assert.throws(() => bindCliActions(read('combat_play', {}, [
    { ...endTurn, parameters: [{ role: 'source', ref: 'unexpected' }] },
  ])), /unexpected arguments or roles/);
  assert.deepEqual(bindCliActions(read('game_over', {}, [])), {
    kind: 'terminal', actions: { kind: 'terminal' }, scene: { type: 'terminal' },
    revision: 'cli-revision',
  });
});
