import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const lines = path => readFileSync(new URL(path, import.meta.url), 'utf8').trimEnd().split('\n');
const [fields, ...rows] = lines('./sites.tsv');
assert.equal(fields, lines('../deck-upgrade/sites.tsv')[0]);
const header = fields.split('\t');
const reviewed = new Map();
for (const line of rows) {
  const cells = line.split('\t');
  assert.equal(cells.length, header.length);
  assert.ok(cells.every(Boolean));
  const row = Object.fromEntries(header.map((name, index) => [name, cells[index]]));
  assert.ok(!reviewed.has(row.site), row.site);
  assert.equal(row.scope, 'local_singleplayer');
  assert.ok(row.closure === 'explained' || row.closure === 'unresolved', row.site);
  reviewed.set(row.site, row);
}

const native = new Set();
const references = { deckRemoval: 0, externalDeckGeneric: 0, internalForwarding: 0 };
for (const line of lines('../members.tsv')) {
  const [kind, site, json] = line.split('\t');
  if (kind !== 'site' || !/"rule":"deck-(?:remove|generic)"/.test(json)) continue;
  const { rule, prefs, target, status } = JSON.parse(json);
  const method = rule === 'deck-remove' ? 'FromDeckForRemoval' : 'FromDeckGeneric';
  assert.ok(target.includes(`Commands.CardSelectCmd::${method}(`), site);
  if (status === 'explained-forwarding') {
    assert.equal(method, 'FromDeckGeneric');
    assert.match(site, /Commands\.CardSelectCmd::FromDeckForRemoval\(.*\)@003e$/);
    references.internalForwarding++;
    continue;
  }
  const row = reviewed.get(site);
  assert.ok(row && !native.has(site), site);
  assert.equal(row.method, method, site);
  assert.equal(prefs.length, 1, site);
  const [request] = prefs;
  assert.equal(row.minimum, request.min, site);
  assert.equal(row.maximum, request.max, site);
  if (request.manual === 'ctor') assert.equal(request.min, request.max, site);
  assert.equal(row.require_manual, request.manual === 'ctor' ? 'false' : request.manual, site);
  assert.equal(row.cancelable, request.cancel, site);
  if (rule === 'deck-remove') references.deckRemoval++;
  else references.externalDeckGeneric++;
  native.add(site);
}
assert.deepEqual(references, { deckRemoval: 16, externalDeckGeneric: 3, internalForwarding: 1 });
assert.deepEqual(new Set(reviewed.keys()), native);

const closure = {};
for (const row of reviewed.values()) closure[row.closure] = (closure[row.closure] ?? 0) + 1;
console.log(JSON.stringify({ external: native.size, references, scope: { local_singleplayer: native.size }, closure }, null, 2));
