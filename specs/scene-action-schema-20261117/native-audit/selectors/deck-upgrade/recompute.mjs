import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const lines = path => readFileSync(new URL(path, import.meta.url), 'utf8').trimEnd().split('\n');
const header = lines('./sites.tsv')[0].split('\t');
const reviewed = new Map();
for (const line of lines('./sites.tsv').slice(1)) {
  const cells = line.split('\t');
  assert.equal(cells.length, header.length);
  const row = Object.fromEntries(header.map((name, index) => [name, cells[index]]));
  assert.ok(!reviewed.has(row.site), row.site);
  assert.equal(row.scope, 'local_singleplayer');
  assert.ok(row.closure === 'explained' || row.closure === 'unresolved');
  reviewed.set(row.site, row);
}

const native = new Set();
for (const line of lines('../members.tsv')) {
  const [kind, site, json] = line.split('\t');
  if (kind !== 'site' || !json.includes('"rule":"deck-upgrade"')) continue;
  const { prefs: [prefs], target } = JSON.parse(json);
  const row = reviewed.get(site);
  assert.ok(row && !native.has(site), site);
  assert.equal(row.method, 'FromDeckForUpgrade');
  assert.match(target, /Commands\.CardSelectCmd::FromDeckForUpgrade\(/);
  assert.equal(prefs.prompt, 'CardSelectorPrefs.UpgradeSelectionPrompt');
  assert.equal(row.minimum, prefs.min);
  assert.equal(row.maximum, prefs.max);
  assert.equal(row.require_manual, prefs.manual === 'ctor' ? String(prefs.min !== prefs.max) : prefs.manual);
  assert.equal(row.cancelable, prefs.cancel);
  native.add(site);
}
assert.equal(native.size, 7);
assert.deepEqual(new Set(reviewed.keys()), native);

const counts = {};
for (const row of reviewed.values()) counts[row.closure] = (counts[row.closure] ?? 0) + 1;
console.log(JSON.stringify({ sites: native.size, scope: { local_singleplayer: native.size }, closure: counts }, null, 2));
