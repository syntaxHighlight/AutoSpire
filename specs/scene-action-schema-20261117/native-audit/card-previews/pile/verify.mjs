import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const at = name => new URL(name, import.meta.url);
const rows = name => readFileSync(name, 'utf8').trimEnd().split('\n').map(line => line.split('\t'));
const [siteFile = at('./sites.tsv'), helperFile = at('./helpers.tsv')] = process.argv.slice(2);
const [source, , ...sites] = rows(siteFile);
const [helperSource, , ...helpers] = rows(helperFile);
assert.deepEqual(source, helperSource);
assert.equal(sites.length, 70);
assert.equal(new Set(sites.map(site => site[0])).size, 64);
assert.equal(new Set(sites.map(site => site[2])).size, 69);
assert.ok(sites.every(site => site[4] === 'call'));
const batch = sites.filter(site => site[5].includes('IReadOnlyList')).length;
assert.equal(batch, 33);
const counts = new Map();
for (const site of sites) counts.set(site[2], (counts.get(site[2]) ?? 0) + 1);
assert.deepEqual([...counts].filter(([, count]) => count > 1), [['06009bf4', 2]]);

function match(actual, expected, name) {
  assert.equal(new Set(actual).size, actual.length, name);
  const actualSet = new Set(actual);
  const expectedSet = new Set(expected);
  assert.deepEqual({
    extra: actual.filter(value => !expectedSet.has(value)),
    missing: expected.filter(value => !actualSet.has(value)),
  }, { extra: [], missing: [] }, name);
}

const previous = rows(at('../../rule-ledger/members.tsv')).filter(row => row[0] === 'preview-callsite'
  && row[4].startsWith('System.Void Commands.CardCmd::PreviewCardPileAdd('));
match(sites.map(site => `${site[1]}@${site[3]}\t${site[5]}`), previous.map(row => `${row[1]}\t${row[4]}`), 'full native rule ledger');

const [, ...provenance] = rows(at('./provenance.tsv'));
match(provenance.map(row => row[0]), sites.map(site => `${site[2]}:${site[3]}`), 'reviewed provenance');
assert.ok(provenance.every(row => row.length === 4 && row.every(Boolean)));
assert.equal(new Set(helpers.map(site => `${site[2]}:${site[3]}`)).size, helpers.length);
assert.equal(helpers.length, 44);
const scope = Object.fromEntries([...new Set(provenance.map(row => row[1]))]
  .map(key => [key, provenance.filter(row => row[1] === key).length]));
assert.deepEqual(scope, { deck: 37, combat: 25, modifier_deck: 6, multiplayer_deck: 1, deck_after_combat: 1 });
assert.ok(helpers.every(site => site[4] === 'call' || site[4] === 'callvirt'));
const helperKinds = new Map();
for (const site of helpers) {
  const kind = site[5].match(/::(\w+)[<(]/)?.[1];
  helperKinds.set(kind, (helperKinds.get(kind) ?? 0) + 1);
}
assert.deepEqual(Object.fromEntries(helperKinds), {
  AddCursesToDeck: 5, AddToCombatAndPreview: 18, AddCurseToDeck: 17, SelectCardsToAddToDeckFromGrid: 2, AddAndPreview: 2,
});
console.log(JSON.stringify({ direct: 70, single: 70 - batch, batch, bodies: counts.size, owners: 64,
  helper_edges: helpers.length, scope, delta_against_rule_ledger: 0, delta_against_reviewed_sites: 0 }));
