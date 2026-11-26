import assert from 'node:assert/strict';
import { test } from 'node:test';
import { isDeepStrictEqual } from 'node:util';
import { actionCodec, compileActionCodec } from '../../src/schema/action-codec.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';

const known = value => ({ state: 'known', value });
const operation = name => ({ kind: 'operation', operation: name });
const object = (role, key) => ({ kind: 'object', role, key });
const position = (row, col) => ({ kind: 'map_position', destination: { row, col } });
const tool = name => ({ kind: 'divination_tool', tool: name });
const cell = (x, y) => ({ kind: 'crystal_cell', x, y });
const end = { kind: 'list_end' };
const cancel = { kind: 'cancel' };
const invalid = { kind: 'invalid' };
const submit = selected => ({ operation: 'choose', control: 'submit', selected });
const cancelAction = { operation: 'choose', control: 'cancel' };
const buy = (shop_entry, cards) => ({ operation: 'buy', shop_entry, cards });
const option = (key, cards) => ({ ...submit([key]), cards });
const finite = (...legal) => ({ kind: 'finite', legal });

function snapshot(rules, scene = { type: 'combat' }) {
  // Only the action contract and binding fields are needed by the codec.
  return {
    schema: 'scene-action-v2',
    decision: { run_id: 'run', revision: 4 },
    catalog_id: 'a'.repeat(64),
    publication_id: 'b'.repeat(64),
    observation: { scene },
    actions: { kind: 'active', rules },
  };
}

function selection(candidates, minimum, maximum, order = 'unordered') {
  return { candidates, minimum, maximum, order, allow_repeated: false };
}

function pending(keys, minimum, maximum, order, cancelable, ...otherRules) {
  const candidates = keys.map((key, index) => index % 2 === 0
    ? { kind: 'reference', key }
    : { kind: 'inline', card: { key, zone: 'offer' } });
  return snapshot([{ kind: 'pending_cards' }, ...otherRules], {
    type: 'card_select', selection: { ...selection(candidates, minimum, maximum, order), cancelable },
  });
}

function definitionSelection(rows, minimum, maximum, ...otherRules) {
  const current = pending(rows.map(row => row[0]), minimum, maximum, 'ordered', false, ...otherRules);
  const { observation } = current;
  observation.scene.selection.candidates = rows.map(([key]) => ({ kind: 'reference', key }));
  observation.scene.selection.submission_order_normalization = 'definition_ordinal_v1';
  observation.card_refs = rows.map(([key], group) => ({ key, zone: 'deck', group }));
  observation.player = { deck: known({ kind: 'inline', value: {
    // Variants of the same definition can have distinct public deck groups.
    groups: rows.map(([, definition, upgrade = 0]) => ({
      description: { definition: known(definition), upgrade: known(upgrade) },
      count: 1,
    })),
    display_order: { state: 'not_provided' }, sequence: { state: 'not_provided' },
  } }) };
  return current;
}

function removal(card_argument, ...otherRules) {
  return snapshot([...otherRules, { kind: 'purchase_cards', shop_entry: 'remove' }], {
    type: 'shop',
    entries: known([
      { kind: 'relic', key: 'relic', enabled: known(true) },
      { kind: 'removal_service', key: 'remove', enabled: known(true), card_argument },
    ]),
  });
}

function rest(cook, smith, ...otherRules) {
  return snapshot([...otherRules, { kind: 'option_cards', option: 'cook' }, { kind: 'option_cards', option: 'smith' }], {
    type: 'rest',
    entries: known([
      { kind: 'rest_option', key: 'heal', option_kind: 'HEAL', enabled: known(true) },
      { kind: 'rest_option', key: 'cook', option_kind: 'COOK', enabled: known(true), card_argument: cook },
      { kind: 'rest_option', key: 'smith', option_kind: 'SMITH', enabled: known(true), card_argument: smith },
    ]),
  });
}

function checkRoundTrip(codec, action, tokens) {
  const encoded = codec.encode(action);
  assert.ok(encoded);
  assert.deepEqual(encoded.tokens, tokens);
  assert.deepEqual(codec.decode(JSON.parse(JSON.stringify(encoded))), action);
  for (let length = 0; length < tokens.length; length++) {
    const state = codec.inspect_prefix(tokens.slice(0, length));
    assert.equal(state.kind, 'branch');
    assert.ok(state.legal_next.some(next => isDeepStrictEqual(next, tokens[length])));
  }
  assert.deepEqual(codec.inspect_prefix(tokens), { kind: 'complete', action });
  assert.deepEqual(codec.inspect_prefix([...tokens, end]), invalid);
  return encoded;
}

test('finite actions preserve their operation, argument roles, and published joint domains', () => {
  const travel = { operation: 'travel', destination: { row: 1, col: 2 } };
  const actions = [
    [{ operation: 'use', source: 'potion', target: null }, [object('source', 'potion'), { kind: 'implicit_target' }]],
    [{ operation: 'use', source: 'card', target: 'b' }, [object('source', 'card'), object('target', 'b')]],
    [{ operation: 'use', source: 'card', target: 'a' }, [object('source', 'card'), object('target', 'a')]],
    [{ operation: 'discard', source: 'potion' }, [object('source', 'potion')]],
    [{ operation: 'buy', shop_entry: 'relic' }, [object('shop_entry', 'relic')]],
    [submit(['skip']), [object('choice_item', 'skip')]],
    [travel, [position(1, 2)]],
    [{ operation: 'travel', destination: { row: 3, col: 4 } }, [position(3, 4)]],
    [{ operation: 'divine', tool: 'small', x: 2, y: 3 }, [tool('small'), cell(2, 3)]],
    [{ operation: 'divine', tool: 'big', x: 2, y: 4 }, [tool('big'), cell(2, 4)]],
    [{ operation: 'divine', tool: 'small', x: 10, y: 0 }, [tool('small'), cell(10, 0)]],
    [{ operation: 'take_reward', reward: 'r' }, [object('reward', 'r')]],
    [{ operation: 'skip_reward', reward: 'r' }, [object('reward', 'r')]],
    [{ operation: 'leave', scope: 'room' }, [{ kind: 'leave_scope', scope: 'room' }]],
    [{ operation: 'leave', scope: 'rewards' }, [{ kind: 'leave_scope', scope: 'rewards' }]],
    [{ operation: 'open_chest' }, []],
    [{ operation: 'end_turn' }, []],
  ];
  const current = snapshot([finite(...actions.map(([action]) => action))]);
  const codec = compileActionCodec(current);
  for (const [action, args] of actions) checkRoundTrip(codec, action, [operation(action.operation), ...args]);

  assert.deepEqual(codec.inspect_prefix([]).legal_next.map(token => token.operation),
    [...new Set(actions.map(([action]) => action.operation))]);
  assert.deepEqual(codec.inspect_prefix([operation('use'), object('source', 'card')]).legal_next,
    [object('target', 'b'), object('target', 'a')]);

  for (const prefix of [
    [operation('use'), object('source', 'potion'), object('target', 'a')],
    [operation('use'), object('target', 'card')],
    [operation('use'), object('source', 'card'), { kind: 'implicit_target' }],
    [operation('travel'), position(1, 4)],
    [operation('divine'), tool('small'), cell(2, 4)],
    [operation('divine'), tool('big'), { kind: 'crystal_cell', x: 2 }],
    [operation('leave'), { kind: 'leave_scope', scope: 'room', padding: true }],
  ]) assert.deepEqual(codec.inspect_prefix(prefix), invalid);
  for (const action of [
    { operation: 'use', source: 'potion' },
    { operation: 'use', source: 'potion', target: 'a' },
    { operation: 'travel', destination: { row: 1, col: 2, extra: true } },
    { operation: 'open_chest', extra: true },
    buy('relic', []),
    option('skip', []),
    { ...cancelAction, selected: [] },
  ]) assert.equal(codec.encode(action), null);
});

test('version and all publication binding fields must match a complete canonical sequence', () => {
  const action = { operation: 'discard', source: 'potion' };
  const current = snapshot([finite(action)]);
  const codec = compileActionCodec(current);
  const encoded = codec.encode(action);
  assert.deepEqual(encoded, {
    codec: 'action-prefix-v1', decision: current.decision, catalog_id: current.catalog_id,
    publication_id: current.publication_id, tokens: [operation('discard'), object('source', 'potion')],
  });
  assert.deepEqual(actionCodec.encode(current, action), encoded);
  assert.deepEqual(actionCodec.decode(current, encoded), action);
  assert.deepEqual(actionCodec.inspect_prefix(current, encoded.tokens), { kind: 'complete', action });

  for (const change of [
    { codec: 'action-prefix-v2' },
    { decision: { ...encoded.decision, run_id: 'other' } },
    { decision: { ...encoded.decision, revision: encoded.decision.revision + 1 } },
    { catalog_id: 'c'.repeat(64) },
    { publication_id: 'd'.repeat(64) },
    { tokens: [operation('discard')] },
    { tokens: [...encoded.tokens, end] },
    { tokens: [operation('discard'), object('source', 'different')] },
    { tokens: [operation('discard'), { ...object('source', 'potion'), padding: true }] },
    { tokens: null },
  ]) assert.equal(codec.decode({ ...encoded, ...change }), null);

  current.decision.revision++;
  action.source = 'different';
  assert.equal(actionCodec.decode(current, encoded), null);
  const decoded = codec.decode(encoded);
  decoded.source = 'modified output';
  assert.deepEqual(codec.decode(encoded), { operation: 'discard', source: 'potion' });
});

// Enumerate concrete answers independently of the prefix implementation, then
// quotient by candidate order when the submitted list denotes a set.
function cardLists(keys, minimum, maximum, ordered) {
  const answers = new Map();
  function enumerate(chosen, remaining) {
    if (chosen.length >= minimum) {
      const indices = ordered ? chosen : chosen.toSorted((a, b) => a - b);
      answers.set(indices.join(','), indices.map(index => keys[index]));
    }
    if (chosen.length === maximum) return;
    for (const index of remaining) enumerate([...chosen, index], remaining.filter(other => other !== index));
  }
  enumerate([], keys.map((_, index) => index));
  return [...answers.values()];
}

function verifyLanguage(codec, answers, alphabet) {
  let complete = 0;
  let mass = 0;
  function visit(prefix, compatible, probability) {
    const finished = compatible.filter(({ tokens }) => tokens.length === prefix.length);
    const state = codec.inspect_prefix(prefix);
    if (finished.length) {
      assert.equal(finished.length, 1);
      assert.equal(compatible.length, 1);
      assert.deepEqual(state, { kind: 'complete', action: finished[0].action });
      const encoded = codec.encode(finished[0].action);
      assert.deepEqual(encoded?.tokens, prefix);
      assert.deepEqual(codec.decode(encoded), finished[0].action);
      for (const token of alphabet) assert.deepEqual(codec.inspect_prefix([...prefix, token]), invalid);
      complete++;
      mass += probability;
      return;
    }

    assert.equal(state.kind, 'branch');
    assert.ok(state.legal_next.length);
    const groups = new Map();
    for (const answer of compatible) {
      const token = JSON.stringify(answer.tokens[prefix.length]);
      if (!groups.has(token)) groups.set(token, []);
      groups.get(token).push(answer);
    }
    assert.equal(state.legal_next.length, groups.size);
    assert.deepEqual(new Set(state.legal_next.map(token => JSON.stringify(token))), new Set(groups.keys()));
    for (const token of alphabet) {
      if (!groups.has(JSON.stringify(token))) assert.deepEqual(codec.inspect_prefix([...prefix, token]), invalid);
    }

    // Positive, non-uniform weights normalized over the entire legal domain.
    // The sole legal token has probability one, including a mandatory list_end.
    const totalWeight = state.legal_next.length * (state.legal_next.length + 1) / 2;
    for (const [index, token] of state.legal_next.entries()) {
      visit([...prefix, token], groups.get(JSON.stringify(token)), probability * ((index + 1) / totalWeight));
    }
  }
  visit([], answers, 1);
  assert.equal(complete, answers.length);
  assert.ok(Math.abs(1 - mass) < 1e-12, `complete action probability mass was ${mass}`);
}

test('bounded card selection matches all concrete answers and preserves complete action probability', () => {
  const allKeys = ['z:last', '__proto__', 'a:first', 'Ω'];
  const choose = operation('choose');
  for (let count = 0; count <= allKeys.length; count++) {
    const keys = allKeys.slice(0, count);
    const selected = key => object('selected_card', key);
    const alphabet = [choose, end, cancel, selected('unknown'), object('argument_card', allKeys[0]), ...keys.map(selected)];
    for (let minimum = 0; minimum <= count; minimum++) {
      for (let maximum = minimum; maximum <= count; maximum++) {
        for (const order of maximum > 1 ? ['ordered', 'unordered'] : ['unordered']) {
          for (const cancelable of [false, true]) {
            const codec = compileActionCodec(pending(keys, minimum, maximum, order, cancelable));
            const answers = cardLists(keys, minimum, maximum, order === 'ordered').map(cards => ({
              action: submit(cards), tokens: [choose, ...cards.map(selected), end],
            }));
            if (cancelable) answers.push({ action: cancelAction, tokens: [choose, cancel] });
            verifyLanguage(codec, answers, alphabet);
            assert.equal(codec.encode(submit(['unknown'])), null);
            if (order === 'unordered' && maximum >= 2) assert.equal(codec.encode(submit([keys[1], keys[0]])), null);
            if (count > 0) assert.equal(codec.encode(submit([keys[0], keys[0]])), null);
          }
        }
      }
    }
  }
});

test('parameterized purchases and options use separately scoped argument cards', () => {
  const normalBuy = { operation: 'buy', shop_entry: 'relic' };
  const buyOp = operation('buy');
  const shopEntry = key => object('shop_entry', key);
  const card = key => object('argument_card', key);
  const purchased = compileActionCodec(removal(selection(['y', 'x'], 1, 1), finite(normalBuy)));
  assert.deepEqual(purchased.inspect_prefix([buyOp]).legal_next, [shopEntry('relic'), shopEntry('remove')]);
  checkRoundTrip(purchased, normalBuy, [buyOp, shopEntry('relic')]);
  checkRoundTrip(purchased, buy('remove', ['x']), [buyOp, shopEntry('remove'), card('x'), end]);
  assert.equal(purchased.encode({ operation: 'buy', shop_entry: 'remove' }), null);
  assert.equal(purchased.encode(buy('remove', [])), null);
  assert.deepEqual(purchased.inspect_prefix([buyOp, shopEntry('remove')]).legal_next, [card('y'), card('x')]);

  const choose = operation('choose');
  const choice = key => object('choice_item', key);
  const cookCandidates = ['y', 'x', 'z'];
  const smithCandidates = ['x', 'upgrade-only'];
  const rested = compileActionCodec(rest(selection(cookCandidates, 2, 2), selection(smithCandidates, 1, 1),
    finite(submit(['heal']))));
  const answers = [{ action: submit(['heal']), tokens: [choose, choice('heal')] }];
  for (const [key, keys, count] of [['cook', cookCandidates, 2], ['smith', smithCandidates, 1]]) {
    for (const cards of cardLists(keys, count, count, false)) {
      answers.push({ action: option(key, cards), tokens: [choose, choice(key), ...cards.map(card), end] });
    }
  }
  verifyLanguage(rested, answers,
    [choose, end, cancel, choice('heal'), choice('cook'), choice('smith'),
      object('selected_card', 'y'), ...[...new Set([...cookCandidates, ...smithCandidates])].map(card)]);
  assert.deepEqual(rested.inspect_prefix([choose, choice('cook')]).legal_next, [card('y'), card('x')]);
  assert.equal(rested.encode(option('cook', ['x', 'y'])), null);
  assert.equal(rested.encode(option('smith', ['y'])), null);
  assert.equal(rested.encode(submit(['cook'])), null);
});

test('parent card arguments require the published opening or folded action form', () => {
  const openRemoval = { operation: 'buy', shop_entry: 'remove' };
  const openCook = submit(['cook']);
  const removalArgument = selection(['x'], 1, 1);
  const cookArgument = selection(['x', 'y'], 2, 2, 'ordered');
  for (const { build, argument, open, folded, tokens } of [
    { build: removal, argument: removalArgument, open: openRemoval, folded: buy('remove', ['x']),
      tokens: [operation('buy'), object('shop_entry', 'remove')] },
    { build: cards => rest(cards, selection(['x'], 1, 1)), argument: cookArgument,
      open: openCook, folded: option('cook', ['y', 'x']), tokens: [operation('choose'), object('choice_item', 'cook')] },
  ]) {
    const opens = { ...argument, submission: 'open_selection' };
    assert.throws(() => compileActionCodec(build(opens)), /requires a finite opening action/);

    const finiteOnly = current => {
      current.actions.rules[0] = finite(open);
      return current;
    };
    const openCodec = compileActionCodec(finiteOnly(build(opens)));
    checkRoundTrip(openCodec, open, tokens);
    assert.equal(openCodec.encode(folded), null);
    assert.ok(compileActionCodec(build(argument)).encode(folded));
    assert.throws(() => compileActionCodec(finiteOnly(build(argument))), /requires a parameterized action/);
  }
});

test('inconsistent publications fail at construction', () => {
  const endTurn = { operation: 'end_turn' };
  assert.throws(() => compileActionCodec(snapshot([finite(endTurn), finite(endTurn)])), /duplicate complete action/);
  assert.throws(() => compileActionCodec(pending(['x'], 0, 1, 'unordered', true, finite(submit(['x'])))),
    /duplicate complete action/);
  for (const current of [
    removal(selection(['x'], 1, 1), finite({ operation: 'buy', shop_entry: 'remove' })),
    rest(selection(['x', 'y'], 2, 2), selection(['x'], 1, 1), finite(submit(['cook']))),
  ]) {
    assert.throws(() => compileActionCodec(current), /a complete action also has a legal extension/);
    current.actions.rules.reverse();
    assert.throws(() => compileActionCodec(current), /a complete action also has a legal extension/);
  }
  assert.throws(() => compileActionCodec(removal(selection([], 1, 1))), /invalid card selection bounds/);
  assert.throws(() => compileActionCodec(pending(['x'], 0, 2, 'unordered', true)), /invalid card selection bounds/);
  assert.throws(() => compileActionCodec(pending(['x', 'x'], 1, 1, 'unordered', false)), /keys must be valid and unique/);
  assert.throws(() => compileActionCodec(snapshot([finite(buy('remove', ['x']))])), /fixed-length actions/);
  const disabled = removal(selection(['x'], 1, 1));
  disabled.observation.scene.entries.value[1].enabled = known(false);
  assert.throws(() => compileActionCodec(disabled), /requires an enabled removal service/);
});

test('large card domains inspect only candidate prefixes and complete submitted lists', () => {
  const keys = Array.from({ length: 2048 }, (_, index) => `card:${index}`);
  const codec = compileActionCodec(pending(keys, 1024, 1024, 'unordered', false));
  const start = [operation('choose')];
  const candidates = codec.inspect_prefix(start).legal_next;
  assert.equal(candidates.length, 1025);
  assert.deepEqual(candidates.at(-1), object('selected_card', keys[1024]));
  assert.deepEqual(codec.inspect_prefix([...start, object('selected_card', keys[1025])]), invalid);
  const lastSelection = keys.slice(1024);
  checkRoundTrip(codec, submit(lastSelection), [...start, ...lastSelection.map(key => object('selected_card', key)), end]);
});

test('definition-ordinal selection removes cross-definition aliases and retains same-definition order', () => {
  const choices = [
    ['strike-normal', 'CARD.STRIKE'], ['defend', 'CARD.DEFEND'], ['strike-upgraded', 'CARD.STRIKE', 1],
    ['bash', 'CARD.BASH'], ['pain', 'CARD.PAIN'], ['body-slam', 'CARD.BODY_SLAM'],
  ];
  const keys = choices.map(([key]) => key);
  const definitions = new Map(choices);
  const potion = { operation: 'use', source: 'fruit-juice', target: null };
  const encodedPotion = [operation('use'), object('source', 'fruit-juice'), { kind: 'implicit_target' }];
  const choose = operation('choose');
  const selected = key => object('selected_card', key);
  for (const [minimum, maximum] of [[0, 2], [1, 3], [4, 5], [5, 5]]) {
    const codec = compileActionCodec(definitionSelection(choices, minimum, maximum, finite(potion)));
    const unique = new Map();
    for (const cards of cardLists(keys, minimum, maximum, true)) {
      const canonical = cards.toSorted((a, b) =>
        definitions.get(a) < definitions.get(b) ? -1 : definitions.get(a) > definitions.get(b) ? 1 : 0);
      unique.set(JSON.stringify(canonical), { action: submit(canonical), tokens: [choose, ...canonical.map(selected), end] });
      if (!isDeepStrictEqual(canonical, cards)) assert.equal(codec.encode(submit(cards)), null);
    }
    verifyLanguage(codec, [...unique.values(), { action: potion, tokens: encodedPotion }],
      [choose, ...encodedPotion, end, cancel, ...keys.map(selected)]);
    assert.equal(codec.encode(submit(['bash', 'bash'])), null);
  }
  const codec = compileActionCodec(definitionSelection(choices, 5, 5));
  assert.deepEqual(codec.inspect_prefix([choose]).legal_next, [selected('bash'), selected('body-slam')]);
  assert.deepEqual(codec.inspect_prefix([choose, selected('bash'), selected('pain')]), invalid);
  for (const strikes of [['strike-normal', 'strike-upgraded'], ['strike-upgraded', 'strike-normal']]) {
    const answer = ['bash', 'body-slam', 'defend', ...strikes];
    checkRoundTrip(codec, submit(answer), [choose, ...answer.map(selected), end]);
  }
});

test('definition normalization resolves only the current expanded deck and fails closed on inconsistent references', () => {
  const choices = [['second', 'CARD.B'], ['first', 'CARD.A']];
  const current = definitionSelection(choices, 2, 2);
  const writer = createSharedAssetStore();
  const { assets, snapshot: packed } = writer.writeSnapshot(current);
  assert.throws(() => compileActionCodec(packed), /expanded public deck/);
  const restored = createSharedAssetStore({ assets }).readSnapshot(packed);
  const normalized = compileActionCodec(restored);
  const answer = submit(['first', 'second']);
  assert.deepEqual(normalized.decode(normalized.encode(answer)), answer);

  const legacy = structuredClone(current);
  delete legacy.observation.scene.selection.submission_order_normalization;
  delete legacy.observation.player;
  delete legacy.observation.card_refs;
  assert.ok(compileActionCodec(legacy).encode(submit(['second', 'first'])));

  for (const change of [
    snapshot => { snapshot.observation.card_refs.pop(); },
    snapshot => { snapshot.observation.card_refs.push(snapshot.observation.card_refs[0]); },
    snapshot => { snapshot.observation.card_refs[0].zone = 'draw'; },
    snapshot => { snapshot.observation.card_refs[0].group = 70; },
    snapshot => { snapshot.observation.player.deck.value.value.groups[0].description.definition = known('POTION.B'); },
    snapshot => { snapshot.observation.scene.selection.order = 'unordered'; },
    snapshot => { snapshot.observation.scene.selection.submission_order_normalization = 'unknown'; },
  ]) {
    const broken = structuredClone(current);
    change(broken);
    assert.throws(() => compileActionCodec(broken), /definition-normalized|definition order normalization/);
  }
  const argument = { ...selection(['first', 'second'], 2, 2, 'ordered'),
    submission_order_normalization: 'definition_ordinal_v1' };
  assert.throws(() => compileActionCodec(rest(argument, selection(['first'], 1, 1))), /ordered pending deck selection/);
});

test('definition ordering compiles a large domain without expanding combinations', () => {
  const choices = Array.from({ length: 2048 }, (_, index) => [`card:${index}`,
    `CARD.GROUP_${String(index >> 1).padStart(4, '0')}`]);
  const codec = compileActionCodec(definitionSelection(choices, 5, 5));
  const choose = operation('choose');
  assert.equal(codec.inspect_prefix([choose]).legal_next.length, 2044);
  const lastValid = ['card:2043', 'card:2045', 'card:2044', 'card:2047', 'card:2046'];
  checkRoundTrip(codec, submit(lastValid), [choose, ...lastValid.map(key => object('selected_card', key)), end]);
});
