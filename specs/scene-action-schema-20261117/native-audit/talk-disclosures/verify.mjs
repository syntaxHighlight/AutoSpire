import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const [extractedSites] = process.argv.slice(2);
if (!extractedSites) throw new TypeError('Expected a freshly extracted TalkDisclosures TSV');
const read = path => readFileSync(path, 'utf8');
const saved = read(new URL('./sites.tsv', import.meta.url));
assert.equal(read(extractedSites), saved, 'original assembly call sites differ');

const rows = tsv(saved, 7);
const overloads = rows.filter(([record]) => record === 'overload');
const sites = rows.filter(([record]) => record === 'site');
assert.equal(rows.length, 18);
assert.equal(overloads.length, 1);
assert.equal(sites.length, 17);
assert.equal(new Set(sites.map(([, owner]) => owner)).size, 14);
assert.ok(sites.every(([, , , , opcode, , member]) => opcode === 'call' && member === overloads[0][6]));
assert.deepEqual(sites.filter(([, , , , , next]) => next !== 'pop')
  .map(([, owner, caller, , , next]) => [owner.split('.').at(-1), caller.split('::')[1].split('(')[0], next]),
[['TheArchitect', 'ShowSpeechBubble', 'call']]);

const cases = tsv(read(new URL('./cases.tsv', import.meta.url)), 7);
const identities = sites.map(([, owner, , offset]) => `${owner.split('.').at(-1)} ${offset}`);
assert.equal(new Set(identities).size, sites.length);
assert.deepEqual(cases.map(([owner, offset]) => `${owner} ${offset}`).sort(), identities.sort(),
  'each direct call must have exactly one reviewed case');
const families = Object.fromEntries([...new Set(cases.map(row => row[2]))].sort()
  .map(family => [family, cases.filter(row => row[2] === family).length]));
assert.deepEqual(families, {
  autoplay_outcome: 1, death_reaction: 2, move_banter: 1, move_effect: 10, selection_phase: 2, victory_dialogue: 1,
});
console.log(JSON.stringify({ overloads: overloads.length, sites: sites.length, families, difference: 0 }));

function tsv(data, columns) {
  return data.trimEnd().split('\n').slice(1).map(line => {
    const row = line.split('\t');
    assert.equal(row.length, columns, line);
    assert.ok(row.every(Boolean), line);
    return row;
  });
}
