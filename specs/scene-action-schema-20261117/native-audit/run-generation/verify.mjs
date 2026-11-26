import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const [extractedMembers] = process.argv.slice(2);
if (!extractedMembers) throw new TypeError('Expected the new RunGeneration TSV');
const saved = readFileSync(new URL('./members.tsv', import.meta.url), 'utf8');
assert.equal(readFileSync(extractedMembers, 'utf8'), saved, 'original assembly membership differs');

const rows = saved.trimEnd().split('\n').slice(1).map(line => line.split('\t'));
const identity = rows.map(([record, root, , model]) => record + ':' + (record === 'act' ? root : model));
assert.equal(new Set(identity).size, rows.length, 'duplicate generation member');
const count = (record, family) =>
  rows.filter(row => row[0] === record && (family === undefined || row[2] === family)).length;
assert.deepEqual([
  count('act'), count('encounter'), count('event'), count('ancient'),
  ...['weak', 'regular', 'elite', 'boss', 'event_combat', 'event_layout'].map(family => count('encounter', family)),
], [4, 88, 58, 8, 15, 41, 12, 12, 7, 1]);

const conditions = readFileSync(new URL('./event-gates.tsv', import.meta.url), 'utf8')
  .trimEnd().split('\n').slice(1).map(line => line.split('\t'));
assert.ok(conditions.every(([model, condition, ...rest]) => model && condition && !rest.length));
const overrides = rows
  .filter(row => row[0] === 'event' && !row[4].endsWith('is_allowed=EventModel'))
  .map(row => row[3]).sort();
assert.deepEqual(conditions.map(row => row[0]).sort(), overrides, 'event override conditions differ from IL members');
console.log(JSON.stringify({ members: rows.length, eventOverrides: overrides.length, difference: 0 }));
