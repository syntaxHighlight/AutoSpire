import assert from 'node:assert/strict';
import { test } from 'node:test';
import { diffKeyedRows, diffValues } from '../../src/structure/diff.mjs';

test('diffs record fields without conflating absent, null, and zero', () => {
  const unchanged = Object.freeze({ value: 42 });
  const before = { 'a.b': { current: null, deleted: 0, unchanged } };
  const after = { 'a.b': { current: 0, inserted: null, unchanged } };
  assert.deepEqual(diffValues(before, after), [
    { kind: 'replace', path: ['a.b', 'current'], before: null, after: 0 },
    { kind: 'remove', path: ['a.b', 'deleted'], before: 0 },
    { kind: 'add', path: ['a.b', 'inserted'], after: null },
  ]);
  assert.deepEqual(diffValues(before, before), []);
});

test('compares arrays by ordered content and borrows replacements at the root', () => {
  const record = Object.assign(Object.create(null), { first: false, second: 1 });
  const before = Object.freeze([record, 2]);
  assert.deepEqual(diffValues(before, [{ second: 1, first: false }, 2]), []);
  const after = Object.freeze([2, record]);
  const edits = diffValues(before, after);
  assert.deepEqual(edits, [{ kind: 'replace', path: [], before, after }]);
  assert.equal(edits[0].before, before);
  assert.equal(edits[0].after, after);
});

test('treats prototype names as ordinary fields', () => {
  const before = JSON.parse('{"__proto__":{"n":0},"constructor":false}');
  const after = Object.assign(Object.create(null), { toString: 0 });
  assert.deepEqual(diffValues(before, after), [
    { kind: 'remove', path: ['__proto__'], before: { n: 0 } },
    { kind: 'remove', path: ['constructor'], before: false },
    { kind: 'add', path: ['toString'], after: 0 },
  ]);
});

test('aligns keyed rows and reports surviving reorders separately', () => {
  const prior = [{ id: 'a' }, { id: 'removed' }, { id: 2, count: 0 }, { id: '2' }];
  const next = [{ id: '__proto__' }, { id: 2, count: 1 }, { id: 'a' }, { id: '2' }];
  const delta = diffKeyedRows(prior, next, row => row.id);
  assert.deepEqual(delta, {
    added: [{ key: '__proto__', index: 0, value: next[0] }],
    removed: [{ key: 'removed', index: 1, value: prior[1] }],
    updated: [{
      key: 2, beforeIndex: 2, afterIndex: 1,
      changes: [{ kind: 'replace', path: ['count'], before: 0, after: 1 }],
    }],
    order: ['__proto__', 2, 'a', '2'],
  });
  assert.equal(delta.added[0].value, next[0]);
  assert.equal(delta.removed[0].value, prior[1]);

  const shifted = diffKeyedRows(prior, [next[0], prior[0], prior[2], prior[3]], row => row.id);
  assert.equal(shifted.order, null);
  assert.deepEqual(shifted.updated, []);
});

test('rejects invalid and duplicate identities at the offending side', () => {
  assert.throws(() => diffKeyedRows([0, 0], [], value => value), /Duplicate key 0 at before\[1\]/);
  assert.throws(() => diffKeyedRows([], ['x', 'x'], value => value), /Duplicate key "x" at after\[1\]/);
  for (const bad of [null, {}, NaN, Infinity, true]) {
    assert.throws(() => diffKeyedRows([], [bad], value => value), /Expected.*after\[0\]/);
  }
});
