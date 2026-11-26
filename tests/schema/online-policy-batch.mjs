import assert from 'node:assert/strict';
import { test } from 'node:test';
import { compileActionCodec } from '../../src/schema/action-codec.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { createBatchedOnlinePolicy } from '../../src/schema/online-policy-batch.mjs';
import { createOnlinePolicy } from '../../src/schema/online-policy.mjs';

const identity = { implementation_sha256: 'a'.repeat(64), model_sha256: 'b'.repeat(64), input_version: 'fixture-v1' };
const endTurn = { operation: 'end_turn' };
const target = key => ({ operation: 'use', source: 'card', target: key });
const finite = (...legal) => [{ kind: 'finite', legal }];

function input(run_id, rules, scene, values) {
  const snapshot = {
    schema: 'scene-action-v2', decision: { run_id, revision: 0 }, catalog_id: '1'.repeat(64), publication_id: '2'.repeat(64),
    observation: { scene }, actions: { kind: 'active', rules },
  };
  const random = () => {
    assert.ok(values.length, 'only scored prefixes consume randomness');
    return values.shift();
  };
  return { snapshot, input: createCliHistory(snapshot).policyInputSource(), codec: compileActionCodec(snapshot), random };
}

function simple(lane, ...draws) {
  return input(lane, finite(endTurn, target(lane)), { type: 'map' }, draws);
}

function widthCounts(policy) {
  const { mode, calls, rows, max_width, widths } = policy.batchStats();
  return { mode, calls, rows, max_width, widths };
}

test('one batch shares opaque preparation but delivers each prefix to its own decision', async () => {
  const selection = { minimum: 2, maximum: 2, cancelable: false, allow_repeated: false, order: 'unordered',
    candidates: ['a', 'b', 'c'].map(key => ({ kind: 'reference', key })) };
  const scene = { type: 'card_select', selection };
  const laneA = input('A', [{ kind: 'pending_cards' }], scene, [0.1, 0.9]);
  const laneB = input('B', [{ kind: 'pending_cards' }], scene, [0.4]);
  const prepared = new WeakMap();
  const owners = [];
  const dispatches = [];
  function prepare(view) {
    const name = view.run_id;
    const lane = name === 'A' ? laneA : laneB;
    assert.equal(view.observation, lane.input.observation);
    assert.equal(view.history, lane.input.history);
    const scorer = () => assert.fail('batched rows must never invoke the scalar scorer');
    prepared.set(scorer, name);
    owners.push(name);
    return scorer;
  }
  const policy = createBatchedOnlinePolicy({ identity, prepare, maxBatchSize: 2, maxWaitMs: 20, scoreBatch(requests) {
    assert.ok(Object.isFrozen(requests));
    dispatches.push(requests.map(row => [prepared.get(row.scorer), row.prefix.length]));
    return requests.map(row => {
      assert.deepEqual(Object.keys(row), ['scorer', 'prefix', 'legal_next']);
      assert.ok(Object.isFrozen(row) && Object.isFrozen(row.prefix) && Object.isFrozen(row.legal_next));
      const name = prepared.get(row.scorer);
      const onSecondPrefix = row.prefix.length === 2;
      assert.deepEqual(row.legal_next.map(token => token.key), onSecondPrefix ? ['b', 'c'] : ['a', 'b']);
      const weights = name === 'B' ? [0.1, 0.9] : onSecondPrefix ? [0.25, 0.75] : [0.8, 0.2];
      return { logits: Float32Array.from(weights, Math.log), timing: { queue_ms: 2, inference_ms: 3 } };
    });
  } });
  assert.equal(policy.identity.policy_id, createOnlinePolicy({ identity, prepare }).identity.policy_id);

  const [a, b] = await Promise.all([policy.decide(laneA), policy.decide(laneB)]);
  assert.deepEqual(owners, ['A', 'B']);
  assert.deepEqual(dispatches, [[['A', 1], ['B', 1]], [['A', 2]]]);
  assert.deepEqual(a.action.selected, ['a', 'c']);
  assert.deepEqual(b.action.selected, ['b', 'c']);
  assert.ok(Math.abs(a.behavior.log_probability - Math.log(0.6)) < 1e-7);
  assert.ok(Math.abs(b.behavior.log_probability - Math.log(0.9)) < 1e-7);
  assert.equal(a.timing.backend_queue_ms, 4);
  assert.equal(b.timing.backend_queue_ms, 2);
  assert.equal(a.timing.inference_ms, 6);
  assert.equal(b.timing.inference_ms, 3);
  assert.deepEqual(widthCounts(policy), { mode: 'batch', calls: 2, rows: 3, max_width: 2,
    widths: [{ width: 1, calls: 1 }, { width: 2, calls: 1 }] });
  const { dispatch_queue_ms, model_call_wall_ms } = policy.batchStats();
  assert.ok(dispatch_queue_ms >= 0 && model_call_wall_ms >= 0);
  assert.ok(Math.abs(a.timing.dispatch_queue_ms + b.timing.dispatch_queue_ms - dispatch_queue_ms) < 1e-8);
  assert.ok(Math.abs(a.timing.queue_ms + b.timing.queue_ms - dispatch_queue_ms - 6) < 1e-8);
});

test('capacity bounds a single in-flight model call and flushes a short final batch', async () => {
  let active = false;
  let began;
  const starting = new Promise(resolve => { began = resolve; });
  let finish;
  const firstCallGate = new Promise(resolve => { finish = resolve; });
  const owners = new WeakMap();
  const sizes = [];
  const policy = createBatchedOnlinePolicy({ identity, maxBatchSize: 2,
    prepare(view) {
      const scorer = () => assert.fail('unexpected scalar callback');
      owners.set(scorer, view.run_id);
      return scorer;
    },
    async scoreBatch(rows) {
      assert.equal(active, false);
      active = true;
      sizes.push(rows.map(({ scorer }) => owners.get(scorer)));
      if (sizes.length === 1) { began(); await firstCallGate; }
      active = false;
      return rows.map(() => ({ logits: [0, 0] }));
    },
  });
  const start = lane => policy.decide(simple(lane, 0.9));
  const work = [start('a'), start('b')];
  await starting;
  work.push(start('c'), start('d'), start('e'));
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(sizes, [['a', 'b']]);
  finish();
  const done = await Promise.all(work);
  assert.deepEqual(sizes, [['a', 'b'], ['c', 'd'], ['e']]);
  assert.deepEqual(done.map(row => row.action.target), ['a', 'b', 'c', 'd', 'e']);
  assert.ok(done.every(row => row.timing.backend_queue_ms === null &&
    Number.isFinite(row.timing.dispatch_queue_ms) && row.timing.dispatch_queue_ms === row.timing.queue_ms));
  assert.ok(done.every(row => row.timing.inference_ms === null));
  assert.deepEqual(widthCounts(policy), { mode: 'batch', calls: 3, rows: 5, max_width: 2,
    widths: [{ width: 1, calls: 1 }, { width: 2, calls: 2 }] });
});

test('single-scorer adapters report width one and keep the original backend timing', async () => {
  const prepared = [];
  const policy = createBatchedOnlinePolicy({ identity, prepare(view) {
    const lane = view.run_id;
    prepared.push(lane);
    return request => {
      assert.deepEqual(request.legal_next.map(token => token.operation), ['end_turn', 'use']);
      return { logits: [0, 0], timing: { queue_ms: 1, inference_ms: 4 } };
    };
  } });
  const forced = await policy.decide(input('forced', finite(endTurn), { type: 'map' }, []));
  assert.equal(forced.substantive, false);
  assert.equal(policy.batchStats().calls, 0);
  const results = await Promise.all(['a', 'b'].map(lane => policy.decide(simple(lane, 0.9))));
  assert.deepEqual(prepared, ['a', 'b']);
  assert.deepEqual(results.map(result => result.action), [target('a'), target('b')]);
  assert.ok(results.every(result => result.timing.queue_ms === 1 && result.timing.inference_ms === 4));
  assert.ok(results.every(result => result.timing.dispatch_queue_ms === 0 && result.timing.backend_queue_ms === 1));
  assert.equal(policy.batchStats().dispatch_queue_ms, 0);
  assert.deepEqual(widthCounts(policy), { mode: 'single', calls: 2, rows: 2, max_width: 1, widths: [{ width: 1, calls: 2 }] });
});

test('per-row failures and invalid batches settle their own lanes exactly once', async () => {
  const rejected = new Error('adapter could not prepare requested model features');
  const rowError = new Error('individual inference error');
  const envelopeError = new Error('model unavailable for a whole dispatch');
  const observed = [];
  const names = new WeakMap();
  const policy = createBatchedOnlinePolicy({ identity, maxBatchSize: 2, prepare(view) {
    const name = view.run_id;
    if (name === 'prepare-error') throw rejected;
    const score = () => assert.fail('no scalar fallback after errors');
    names.set(score, name);
    return score;
  }, scoreBatch(requests) {
    const lanes = requests.map(row => names.get(row.scorer));
    observed.push(lanes);
    if (lanes.includes('throw')) throw envelopeError;
    if (lanes.includes('bad-shape')) return [];
    return lanes.map(lane => lane === 'row' ? { error: rowError }
      : lane === 'bad-logits' ? { logits: [0] }
        : lane === 'bad-timing' ? { logits: [0, 0], timing: { queue_ms: -0.00001 } }
          : { logits: [0, 0] });
  } });
  const wave = (...lanes) => Promise.allSettled(lanes.map(lane => policy.decide(simple(lane, 0.9))));
  const [prepareError, row, ok] = await wave('prepare-error', 'row', 'ok');
  assert.equal(prepareError.reason, rejected);
  assert.equal(row.reason, rowError);
  assert.deepEqual(ok.value.action, target('ok'));
  const thrown = await wave('throw', 'peer-0');
  assert.ok(thrown.every(value => value.reason === envelopeError));
  const wrongEnvelope = await wave('bad-shape', 'peer-1', 'already-queued');
  assert.ok(wrongEnvelope.slice(0, 2).every(value => /one ordered result/.test(value.reason?.message)));
  assert.deepEqual(wrongEnvelope[2].value.action, target('already-queued'));
  const [wrongLogits, good] = await wave('bad-logits', 'good');
  assert.match(wrongLogits.reason.message, /every legal successor/);
  assert.deepEqual(good.value.action, target('good'));
  const [wrongTime] = await wave('bad-timing');
  assert.match(wrongTime.reason.message, /invalid backend queue duration/);
  assert.deepEqual(observed, [['row', 'ok'], ['throw', 'peer-0'], ['bad-shape', 'peer-1'], ['already-queued'],
    ['bad-logits', 'good'], ['bad-timing']]);
  assert.equal(policy.batchStats().rows, 10);
});

test('batch options fail at construction and an explicit single-capacity adapter still calls scoreBatch', async () => {
  const prepare = () => () => assert.fail('no fallback');
  for (const overrides of [{ maxBatchSize: 0 }, { maxBatchSize: 1.5 }, { maxWaitMs: -1 }, { maxWaitMs: Infinity }, { scoreBatch: null }]) {
    assert.throws(() => createBatchedOnlinePolicy({ identity, prepare, ...overrides }), /Invalid online policy batch/);
  }
  const policy = createBatchedOnlinePolicy({ identity, prepare, maxBatchSize: 1,
    scoreBatch(rows) { assert.equal(rows.length, 1); return [{ logits: [0, 0], timing: { queue_ms: 0 } }]; } });
  const { timing } = await policy.decide(simple('a', 0.9));
  assert.equal(timing.backend_queue_ms, 0);
  assert.deepEqual(widthCounts(policy), { mode: 'batch', calls: 1, rows: 1, max_width: 1, widths: [{ width: 1, calls: 1 }] });
});
