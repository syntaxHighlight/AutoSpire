// Synthetic protocol experiment. Run with node and capture stdout as JSON.
import assert from 'node:assert/strict';
import { isDeepStrictEqual } from 'node:util';

const end = 'list_end';
const cancel = 'cancel';
const invalid = { kind: 'invalid' };

function selectionNext(domain, selected) {
  const { count, minimum, maximum, ordered, cancelable } = domain;
  const length = selected.length;
  const next = [];
  if (length === 0 && cancelable) next.push(cancel);
  if (length >= minimum) next.push(end);
  if (length === maximum) return next;
  const last = selected.at(-1) ?? -1;
  for (let index = 0; index < count; index++) {
    if (selected.includes(index)) continue;
    if (!ordered && (index <= last || length + count - index < minimum)) continue;
    next.push(index);
  }
  return next;
}

function submit(selected) {
  return { operation: 'choose', control: 'submit', selected };
}

const cancelAction = { operation: 'choose', control: 'cancel' };

function inspectSelection(domain, prefix) {
  const selected = [];
  for (const [index, token] of prefix.entries()) {
    if (!selectionNext(domain, selected).includes(token)) return invalid;
    if (token === end || token === cancel) {
      if (index !== prefix.length - 1) return invalid;
      return { kind: 'complete', action: token === end ? submit(selected) : cancelAction };
    }
    selected.push(token);
  }
  return { kind: 'branch', next: selectionNext(domain, selected) };
}

// Independent oracle: enumerate concrete ordered answers, then quotient by
// sorted member indices only for the unordered contract.
function concreteAnswers(domain) {
  const answers = new Map();
  if (domain.cancelable) answers.set(cancel, { sequence: [cancel], action: cancelAction });

  function enumerate(chosen, available) {
    if (chosen.length >= domain.minimum) {
      const canonical = domain.ordered ? chosen : chosen.toSorted((a, b) => a - b);
      const sequence = [...canonical, end];
      answers.set(sequence.join(','), { sequence, action: submit(canonical) });
    }
    if (chosen.length === domain.maximum) return;
    for (const card of available) {
      enumerate([...chosen, card], available.filter(candidate => candidate !== card));
    }
  }

  enumerate([], Array.from({ length: domain.count }, (_, index) => index));
  return answers;
}

function isPrefix(prefix, sequence) {
  return prefix.length <= sequence.length && prefix.every((token, index) => isDeepStrictEqual(token, sequence[index]));
}

function weight(token) {
  if (token === cancel) return 1;
  if (token === end) return 2;
  return token + 1;
}

const selection = {
  maximum_candidates: 5,
  domains: 0,
  valid_branch_prefixes: 0,
  complete_actions: 0,
  invalid_prefixes: 0,
  domains_with_empty_submit_and_cancel: 0,
  maximum_probability_mass_error: 0,
};

function checkSelection(domain) {
  const oracle = concreteAnswers(domain);
  const alphabet = [...Array.from({ length: domain.count }, (_, index) => index), end, cancel, 'unknown'];
  const reached = new Set();
  let probabilityMass = 0;

  function visit(prefix, logProbability) {
    const state = inspectSelection(domain, prefix);
    if (state.kind === 'complete') {
      const key = prefix.join(',');
      assert(!reached.has(key), 'complete action must have one path');
      reached.add(key);
      assert.deepEqual(state.action, oracle.get(key)?.action);
      assert(![...oracle.values()].some(({ sequence }) => sequence.length > prefix.length && isPrefix(prefix, sequence)));
      probabilityMass += Math.exp(logProbability);
      selection.complete_actions++;
      for (const token of alphabet) {
        assert.deepEqual(inspectSelection(domain, [...prefix, token]), invalid);
        selection.invalid_prefixes++;
      }
      return;
    }

    assert.equal(state.kind, 'branch');
    selection.valid_branch_prefixes++;
    const expected = new Set([...oracle.values()]
      .filter(({ sequence }) => sequence.length > prefix.length && isPrefix(prefix, sequence))
      .map(({ sequence }) => sequence[prefix.length]));
    assert(expected.size > 0, 'reachable prefix must admit a legal completion');
    assert.deepEqual(new Set(state.next), expected);
    assert.equal(state.next.length, expected.size, 'legal next tokens must be unique');
    for (const token of alphabet) {
      if (expected.has(token)) continue;
      assert.deepEqual(inspectSelection(domain, [...prefix, token]), invalid);
      selection.invalid_prefixes++;
    }

    // Softmax over log(weight) on the full legal domain; the sole successor has log p = 0.
    const denominator = state.next.reduce((sum, token) => sum + weight(token), 0);
    for (const token of state.next) {
      visit([...prefix, token], logProbability + Math.log(weight(token) / denominator));
    }
  }

  if (domain.minimum === 0 && domain.cancelable) {
    assert.deepEqual(inspectSelection(domain, [end]), { kind: 'complete', action: submit([]) });
    assert.deepEqual(inspectSelection(domain, [cancel]), { kind: 'complete', action: cancelAction });
    selection.domains_with_empty_submit_and_cancel++;
  }

  visit([], 0);
  assert.deepEqual(reached, new Set(oracle.keys()));
  const massError = Math.abs(probabilityMass - 1);
  assert(massError < 1e-12, `complete action probabilities sum to ${probabilityMass}`);
  selection.maximum_probability_mass_error = Math.max(selection.maximum_probability_mass_error, massError);
  selection.domains++;
}

for (let count = 0; count <= selection.maximum_candidates; count++) {
  for (let minimum = 0; minimum <= count; minimum++) {
    for (let maximum = minimum; maximum <= count; maximum++) {
      // A selection of at most one card has no ordered variant.
      for (const ordered of maximum <= 1 ? [false] : [false, true]) {
        for (const cancelable of [false, true]) checkSelection({ count, minimum, maximum, ordered, cancelable });
      }
    }
  }
}

const operation = name => ({ kind: 'operation', operation: name });
const object = (role, key) => ({ kind: 'object', role, key });
const tool = name => ({ kind: 'divination_tool', tool: name });
const cell = (x, y) => ({ kind: 'crystal_cell', x, y });
const map = (row, col) => ({ kind: 'map_position', destination: { row, col } });

function finiteTokens(action) {
  const root = operation(action.operation);
  switch (action.operation) {
    case 'use': {
      const target = action.target === null ? { kind: 'implicit_target' } : object('target', action.target);
      return [root, object('source', action.source), target];
    }
    case 'divine': return [root, tool(action.tool), cell(action.x, action.y)];
    case 'travel': return [root, { kind: 'map_position', destination: action.destination }];
    case 'open_chest': return [root];
    default: throw new Error(`unexpected finite fixture operation ${action.operation}`);
  }
}

function inspectFinite(actions, prefix) {
  const next = [];
  let complete;
  for (const action of actions) {
    const sequence = finiteTokens(action);
    if (!isPrefix(prefix, sequence)) continue;
    if (sequence.length === prefix.length) {
      assert.equal(complete, undefined, 'duplicate complete path');
      complete = action;
      continue;
    }
    const token = sequence[prefix.length];
    if (!next.some(candidate => isDeepStrictEqual(candidate, token))) next.push(token);
  }
  if (complete) {
    assert.equal(next.length, 0, 'complete path cannot also be a branch');
    return { kind: 'complete', action: complete };
  }
  return next.length ? { kind: 'branch', next } : invalid;
}

const fixtures = {
  use_joint_target: {
    actions: [{ operation: 'use', source: 'X', target: null }, { operation: 'use', source: 'Y', target: 'E' }],
    good: [[operation('use'), object('source', 'X'), { kind: 'implicit_target' }],
      [operation('use'), object('source', 'Y'), object('target', 'E')]],
    bad: [[operation('use'), object('source', 'X'), object('target', 'E')],
      [operation('use'), object('source', 'Y'), { kind: 'implicit_target' }],
      [operation('use'), object('target', 'X')]],
  },
  divine_joint_tool_and_cell: {
    actions: [{ operation: 'divine', tool: 'small', x: 2, y: 3 },
      { operation: 'divine', tool: 'small', x: 7, y: 6 }, { operation: 'divine', tool: 'big', x: 2, y: 4 }],
    good: [[operation('divine'), tool('small'), cell(2, 3)], [operation('divine'), tool('small'), cell(7, 6)],
      [operation('divine'), tool('big'), cell(2, 4)]],
    bad: [[operation('divine'), tool('small'), cell(2, 4)], [operation('divine'), tool('small'), cell(2, 6)],
      [operation('divine'), tool('big'), cell(2, 3)], [operation('divine'), tool('small'), { kind: 'crystal_cell', x: 2 }]],
  },
  travel_joint_position: {
    actions: [{ operation: 'travel', destination: { row: 1, col: 2 } },
      { operation: 'travel', destination: { row: 3, col: 4 } }],
    good: [[operation('travel'), map(1, 2)], [operation('travel'), map(3, 4)]],
    bad: [[operation('travel'), map(1, 4)], [operation('travel'), map(3, 2)]],
  },
  open_chest_is_complete: {
    actions: [{ operation: 'open_chest' }, { operation: 'use', source: 'potion', target: null }],
    good: [[operation('open_chest')], [operation('use'), object('source', 'potion'), { kind: 'implicit_target' }]],
    bad: [[operation('open_chest'), object('reward', 'R')], [operation('open_chest'), { kind: end }]],
  },
};

const finite = {};
for (const [name, { actions, good, bad }] of Object.entries(fixtures)) {
  for (const [index, tokens] of good.entries()) {
    for (const [length, token] of tokens.entries()) {
      const prefix = inspectFinite(actions, tokens.slice(0, length));
      assert.equal(prefix.kind, 'branch');
      assert(prefix.next.some(candidate => isDeepStrictEqual(candidate, token)));
    }
    assert.deepEqual(inspectFinite(actions, tokens), { kind: 'complete', action: actions[index] });
  }
  for (const tokens of bad) assert.deepEqual(inspectFinite(actions, tokens), invalid);
  finite[name] = { complete_actions: good.length, invalid_prefixes: bad.length };
}

console.log(JSON.stringify({
  evidence: 'synthetic_contract',
  codec: 'action-prefix-v1',
  specification: 'specs/scene-action-schema-20261117/action-encoding.md',
  node_version: process.versions.node,
  native_game_executed: false,
  selection,
  finite,
}, null, 2));
