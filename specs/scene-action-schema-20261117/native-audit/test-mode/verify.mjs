import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

function rows(name) {
  const text = readFileSync(new URL(name, import.meta.url), 'utf8');
  const [header, ...data] = text.trimEnd().split('\n').filter(line => !line.startsWith('#'));
  const fields = header.split('\t');
  return data.map(line => {
    const values = line.split('\t');
    assert.equal(values.length, fields.length, name + ': invalid column count');
    return Object.fromEntries(fields.map((field, index) => [field, values[index]]));
  });
}

function keys(records) {
  const result = new Set(records.map(row => row.token + ':' + row.offset));
  assert.equal(result.size, records.length, 'duplicate method and IL offset');
  return result;
}

const sites = rows('sites.tsv');
const direct = sites.filter(row => row.kind === 'site');
const shapes = keys(direct.filter(row => row.entry_guard !== '-'));
const reviewed = keys(['review.tsv', 'remaining-gameplay.tsv', 'combat-models.tsv', 'support.tsv'].flatMap(rows));
const classified = new Set([...shapes, ...reviewed]);
assert.deepEqual(classified, keys(direct), 'direct TestMode calls differ from the reviewed union');
const indirect = keys(rows('noninteractive.tsv'));
assert.deepEqual(indirect, keys(sites.filter(row => row.kind === 'derived')), 'indirect calls differ');
console.log(`${direct.length} direct calls, ${shapes.size} entry guards, ${reviewed.size} manual classifications, ${indirect.size} indirect calls`);
