import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { readCliAdvance, readCliDecision, readCliProgress } from '../../src/schema/cli-publication.mjs';
import { createCliSession } from '../../src/schema/cli-session.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const zero = [0, 0, 0];
const counts = (floors_by_act, bosses_by_act = zero) => ({ floors_by_act, bosses_by_act });
const known = value => ({ state: 'known', value });
const travel = { cmd: 'action', action: 'select_map_node', args: { col: 1, row: 2 } };
const end = { cmd: 'action', action: 'end_turn', args: {} };

test('an execution milestone belongs to its act, entered point or actual boss action', () => {
  assert.deepEqual(readCliProgress(undefined, end, 2, 'Monster'), { state: 'unknown' });
  assert.deepEqual(readCliProgress(0, end, 2, 'Monster'), known(counts(zero)));
  assert.throws(() => readCliProgress(0, end, 4, 'Monster'));
  const double = counts([0, 1, 0], [0, 1, 0]);
  assert.deepEqual(readCliProgress(double, travel, 2, 'Map', 2), known(double));
  assert.throws(() => readCliProgress(double, travel, 2, 'Map', 3));
  assert.deepEqual(readCliProgress(counts(zero, [0, 1, 0]), end, 2, 'Boss'), known(counts(zero, [0, 1, 0])));
  for (const bad of [null, 1, counts(zero), counts([0, 2, 0]), counts([0, 0.5, 0]),
    counts([1, 1, 0]), counts([1, 0, 0]), counts([0, -1, 0]), counts([null, 1, 0]),
    counts([0, 1]), counts([0, 1, 0], [0, 0, 1]), { ...double, future: 1 }]) {
    assert.throws(() => readCliProgress(bad, travel, 2, 'Map', 2));
  }
  assert.throws(() => readCliProgress(counts([0, 1, 0]), end, 2, 'Boss'));
  assert.throws(() => readCliProgress(counts(zero, [0, 1, 0]), end, 2, 'Monster'));
});

test('automatic travel puts its measured progress on the individual committed step', () => {
  function frame(revision, decision, command) {
    const state = { type: 'decision', decision, context: { act: 2, room_type: 'Map' } };
    const parameters = command === travel ? [{ role: 'map_node', ref: 'next' }] : [];
    return { ...state, autospire: { schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
      revision, legal_actions: [{ command, parameters }] } };
  }
  const before = readCliDecision(frame('map', 'map_select', travel));
  const after = frame('combat', 'combat_play', end);
  const milestone = counts([0, 1, 0]);
  const step = { command: travel, after, completed: true, execution_progress: milestone };
  const batch = { type: 'advance_result', version: 2, start_revision: 'map', steps: [step], stop: 'external' };
  assert.deepEqual(readCliAdvance(before, batch).transitions[0].progress, known(milestone));
  step.execution_progress = counts([1, 0, 0]);
  assert.throws(() => readCliAdvance(before, batch));
  delete step.execution_progress;
  assert.deepEqual(readCliAdvance(before, batch).transitions[0].progress, { state: 'unknown' });
  for (const owner of [after, after.autospire, batch]) {
    owner.execution_progress = milestone;
    assert.throws(() => readCliAdvance(before, batch));
    delete owner.execution_progress;
  }
});

const directory = process.env.AUTOSPIRE_EXECUTION_PROGRESS_FIXTURES;
test('native travel and zero progress round trip and stay out of the model history',
  { skip: !directory }, async () => {
    const { captures } = parseObservationFixture(readFileSync(join(directory, 'transport.json'), 'utf8'));
    for (const { before, command, after, cached, opening, zeroCommand, zero: zeroFrame } of captures) {
      for (const [initialFrame, sent, reply, expected] of [
        [opening, zeroCommand, zeroFrame, counts(zero)], [before, command, after, counts([1, 0, 0])],
      ]) {
        const session = createCliSession({ run_id: 'progress', catalog_id: 'c'.repeat(64), publication_id: 'a'.repeat(64),
          initialFrame,
          send(actual) { assert.deepEqual(actual, sent); return reply; } });
        const history = createCliHistory(session.current);
        const row = initialFrame.autospire.legal_actions.find(candidate =>
          candidate.command.action === sent.action && Object.keys(sent.args).every(key => candidate.command.args[key] === sent.args[key]));
        const action = sent.action === 'select_map_node' ? { operation: 'travel', destination: sent.args } :
          { operation: 'choose', control: 'submit', selected: [row.parameters[0].ref] };
        const request = { before: session.current.decision, request_id: 'one', action };
        const result = await session.submit(request);
        assert.equal(result.receipt.status, 'advanced', JSON.stringify(result.receipt));
        assert.deepEqual(result.receipt.progress, known(expected));
        history.apply(result);
        assert.equal(history.apply(await session.submit(request)), 'duplicate');
        assert.doesNotMatch(JSON.stringify([result.receipt.next.observation, [...history.view()]]), /floors_by_act|bosses_by_act/);
      }
      assert.equal(cached.execution_progress, undefined);
      assert.equal(opening.execution_progress, undefined);
    }
    const native = parseObservationFixture(readFileSync(join(directory, 'fixture.json'), 'utf8'));
    assert.equal(native.debug_boss_win.execution_progress, 0);
    for (const entry of [native.boss1_entry, native.boss2_entry]) assert.deepEqual(entry.execution_progress, counts([0, 0, 1]));
    for (const win of [native.boss1_win, native.boss2_win]) assert.deepEqual(win.execution_progress, counts(zero, [0, 0, 1]));
  });
