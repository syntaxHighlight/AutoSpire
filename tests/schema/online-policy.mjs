import assert from 'node:assert/strict';
import { test } from 'node:test';
import { compileActionCodec } from '../../src/schema/action-codec.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { createOnlinePolicy } from '../../src/schema/online-policy.mjs';

const identity = { implementation_sha256: 'a'.repeat(64), model_sha256: 'b'.repeat(64), input_version: 'fixture-v1' };
const endTurn = { operation: 'end_turn' };
const target = key => ({ operation: 'use', source: 'card', target: key });
const finite = (...legal) => [{ kind: 'finite', legal }];

function snapshot(rules, scene = { type: 'map' }, revision = 0) {
  return {
    schema: 'scene-action-v2', decision: { run_id: 'policy-test', revision },
    catalog_id: '1'.repeat(64), publication_id: '2'.repeat(64),
    observation: { scene }, actions: { kind: 'active', rules },
  };
}

function context(current, history = createCliHistory(current)) {
  return { snapshot: current, input: history.policyInputSource(), codec: compileActionCodec(current) };
}

test('policy identity binds implementation, frozen model, input and sampling contracts', () => {
  const prepare = () => assert.fail('identity construction must not prepare a decision');
  const policy = createOnlinePolicy({ identity, prepare });
  assert.equal(policy.identity.policy_id, createOnlinePolicy({ identity: { ...identity }, prepare }).identity.policy_id);
  assert.match(policy.identity.policy_id, /^[0-9a-f]{64}$/);
  assert.equal(policy.identity.observation_schema, 'scene-action-v2');
  assert.equal(policy.identity.history_schema, 'policy-decisions-v1');
  assert.equal(policy.identity.action_codec, 'action-prefix-v1');
  assert.equal(policy.identity.sampling, 'masked-softmax-v1');
  assert.ok(Object.isFrozen(policy.identity));
  for (const changed of [{ implementation_sha256: 'c'.repeat(64) }, { model_sha256: 'c'.repeat(64) }, { input_version: 'fixture-v2' }]) {
    assert.notEqual(policy.identity.policy_id,
      createOnlinePolicy({ identity: { ...identity, ...changed }, prepare }).identity.policy_id);
  }
  assert.throws(() => createOnlinePolicy({ identity: { ...identity, model_sha256: 'latest' }, prepare }), /frozen implementation and model digests/);
});

test('different loaded entry bytes cannot share a policy ID through the same declared implementation', () => {
  const prepare = () => assert.fail('identity construction must not prepare a decision');
  const policyFor = entry_sha256 => createOnlinePolicy({ identity: { ...identity, entry_sha256 }, prepare }).identity;
  const first = policyFor('c'.repeat(64));
  const second = policyFor('d'.repeat(64));
  assert.equal(first.implementation_sha256, second.implementation_sha256);
  assert.equal(first.entry_sha256, 'c'.repeat(64));
  assert.equal(first.policy_id, policyFor(first.entry_sha256).policy_id);
  assert.notEqual(first.policy_id, second.policy_id);
  assert.ok(!Object.hasOwn(policyFor(undefined), 'entry_sha256'));
  for (const malformed of [null, 10, '', 'x'.repeat(64), 'C'.repeat(64), 'c'.repeat(63), 'c'.repeat(64) + ' ']) {
    assert.throws(() => policyFor(malformed), /lowercase entry SHA-256/);
  }
});

test('one complete route has zero log-probability and consumes no scoring or random work', async () => {
  const policy = createOnlinePolicy({ identity, prepare() { assert.fail('forced decision called the model'); } });
  const result = await policy.decide({
    ...context(snapshot(finite(target('enemy')))),
    random() { assert.fail('forced token consumed randomness'); },
  });
  assert.deepEqual(result.action, target('enemy'));
  assert.deepEqual(result.behavior, { policy_id: policy.identity.policy_id, log_probability: 0 });
  assert.equal(result.substantive, false);
  const { prefix_ms, ...timing } = result.timing;
  assert.ok(Number.isFinite(prefix_ms) && prefix_ms >= 0);
  assert.deepEqual(timing, { prepare_ms: 0, score_calls: 0, score_wall_ms: 0, queue_ms: 0, inference_ms: 0,
    sampling_ms: 0, dispatch_queue_ms: 0, backend_queue_ms: 0 });
});

test('the three unordered selections each receive their canonical complete-action probability', async () => {
  const selection = { minimum: 2, maximum: 2, cancelable: false, allow_repeated: false, order: 'unordered',
    candidates: ['a', 'b', 'c'].map(key => ({ kind: 'reference', key })) };
  const current = snapshot([{ kind: 'pending_cards' }], { type: 'card_select', selection });
  const request = context(current);
  let preparations = 0;
  const policy = createOnlinePolicy({ identity, prepare(view) {
    preparations++;
    assert.equal(view.observation, request.input.observation);
    assert.equal(view.history.length, 0);
    return async ({ prefix, legal_next }) => {
      assert.ok(Object.isFrozen(prefix));
      assert.ok(Object.isFrozen(legal_next));
      assert.equal(prefix[0].operation, 'choose');
      if (prefix.length === 1) {
        assert.deepEqual(legal_next.map(token => token.key), ['a', 'b']);
        return { logits: [Math.log(0.6), Math.log(0.4)], timing: { queue_ms: 1, inference_ms: 2 } };
      }
      assert.equal(prefix[1].key, 'a');
      assert.deepEqual(legal_next.map(token => token.key), ['b', 'c']);
      return { logits: Float64Array.of(Math.log(0.25), Math.log(0.75)), timing: { inference_ms: 3 } };
    };
  } });
  let total = 0;
  for (const [draws, selection, expected] of [
    [[0.3, 0.1], ['a', 'b'], 0.15],
    [[0.3, 0.9], ['a', 'c'], 0.45],
    [[0.9], ['b', 'c'], 0.4],
  ]) {
    const expectedCalls = draws.length;
    const result = await policy.decide({ ...request, random() {
      assert.ok(draws.length, 'unexpected random draw at a single-successor prefix');
      return draws.shift();
    } });
    assert.deepEqual(result.action, { operation: 'choose', control: 'submit', selected: selection });
    assert.ok(Object.isFrozen(result.action.selected));
    assert.ok(Math.abs(result.behavior.log_probability - Math.log(expected)) < 1e-12);
    assert.equal(result.substantive, true);
    assert.equal(result.timing.score_calls, expectedCalls);
    assert.equal(result.timing.queue_ms, expectedCalls === 1 ? 1 : null);
    assert.equal(result.timing.dispatch_queue_ms, 0);
    assert.equal(result.timing.backend_queue_ms, expectedCalls === 1 ? 1 : null);
    assert.equal(result.timing.inference_ms, expectedCalls === 1 ? 2 : 5);
    assert.equal(draws.length, 0);
    total += Math.exp(result.behavior.log_probability);
  }
  assert.equal(preparations, 3);
  assert.ok(Math.abs(total - 1) < 1e-12);
});

test('scored decisions measure prefix traversal and sampling separately from model work', async t => {
  const current = snapshot(finite(endTurn, target('enemy')));
  const request = context(current);
  let elapsed = 0;
  let inspections = 0;
  t.mock.method(performance, 'now', () => elapsed);
  const policy = createOnlinePolicy({ identity, prepare() {
    elapsed += 3;
    return ({ prefix, legal_next }) => {
      assert.equal(prefix.length, 0);
      assert.deepEqual(legal_next.map(token => token.operation), ['end_turn', 'use']);
      elapsed += 5;
      return { logits: Float32Array.of(10_000, 10_001) };
    };
  } });
  const result = await policy.decide({ ...request, codec: {
    ...request.codec,
    inspect_prefix(prefix) {
      inspections++;
      elapsed += 2;
      return request.codec.inspect_prefix(prefix);
    },
  }, random() { elapsed += 7; return 0.5; } });
  assert.deepEqual(result.action, target('enemy'));
  assert.ok(Math.abs(result.behavior.log_probability - Math.log(1 / (1 + Math.exp(-1)))) < 1e-12);
  assert.ok(inspections > 1);
  assert.deepEqual(result.timing, { prepare_ms: 3, score_calls: 1, score_wall_ms: 5, queue_ms: null, inference_ms: null,
    prefix_ms: 2 * inspections, sampling_ms: 7, dispatch_queue_ms: 0, backend_queue_ms: null });
});

test('policy preparation sees only committed choices and rejects a mismatched scope', async () => {
  const open = snapshot(finite(endTurn), { type: 'rewards' });
  const earlier = snapshot(finite(endTurn, target('a')), { type: 'combat' }, 1);
  const forced = snapshot(finite(endTurn), { type: 'map' }, 2);
  const next = { ...earlier, decision: { ...earlier.decision, revision: 3 },
    observation: snapshot(finite(endTurn), { type: 'event' }).observation };
  const history = createCliHistory(open);
  function commit(after, action, { disclosures = [], ...flags } = {}) {
    const before = history.current.decision;
    const request_id = 'committed-' + before.revision;
    const execution = {
      submission: { before, request_id, action },
      receipt: { status: 'advanced', before, request_id, next: after, disclosures },
      ...flags,
    };
    assert.equal(history.apply(execution), 'committed');
    assert.equal(history.apply(execution), 'duplicate');
  }
  commit(earlier, endTurn, { automatic: true });
  const previousInput = history.policyInputSource();
  assert.equal(previousInput.history.length, 0);
  commit(forced, target('a'), { substantive: true });
  const notice = { kind: 'notice', content: { kind: 'inline', value: { description: { state: 'unknown' } } } };
  commit(next, endTurn, { substantive: false, disclosures: [notice] });
  const request = context(next, history);
  const policy = createOnlinePolicy({ identity, prepare(view) {
    assert.equal(view.observation, next.observation);
    assert.equal(view.run_id, next.decision.run_id);
    assert.equal(Object.hasOwn(view, 'decision'), false);
    assert.deepEqual([...view.history], [{ observation: earlier.observation, action: target('a'), disclosures: [] }]);
    return () => ({ logits: [0, 0] });
  } });
  await assert.rejects(policy.decide({ ...request, input: previousInput, random: () => 0 }), /current active snapshot/);
  await assert.rejects(policy.decide({ ...request, input: null, random: () => 0 }), /current active snapshot/);
  await assert.rejects(policy.decide({ ...request,
    codec: compileActionCodec({ ...next, publication_id: '3'.repeat(64) }), random: () => 0 }),
  /codec disagrees with this decision/);
  const result = await policy.decide({ ...request, random: () => 0.8 });
  assert.deepEqual(result.action, target('a'));
  assert.equal(history.current, next);
  assert.equal(history.view().length, 3);
  assert.deepEqual([...history.view()].at(-1).disclosures, [notice]);
  assert.equal(previousInput.history.length, 0);
  assert.equal(Object.hasOwn(result, 'training_qualified'), false);
});

test('unavailable or malformed model outputs fail without inventing behavior probabilities', async () => {
  const request = context(snapshot(finite(endTurn, target('enemy'))));
  const situations = [
    [() => assert.fail('RNG must follow valid logits'), { logits: [0] }, /every legal successor/],
    [() => assert.fail('RNG must follow valid logits'), { logits: [0, NaN] }, /finite logits/],
    [() => assert.fail('RNG must follow valid timing'), { logits: [0, 0], timing: { queue_ms: -1 } }, /nonnegative backend duration/],
    [() => 1, { logits: [0, 0] }, /random draw/],
  ];
  for (const [random, reply, error] of situations) {
    const policy = createOnlinePolicy({ identity, prepare: () => () => reply });
    await assert.rejects(policy.decide({ ...request, random }), error);
  }
  const policy = createOnlinePolicy({ identity, prepare: () => () => { throw new Error('backend unavailable'); } });
  await assert.rejects(policy.decide({ ...request, random: () => assert.fail('no fallback draw') }), /backend unavailable/);
});
