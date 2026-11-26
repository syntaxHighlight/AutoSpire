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
let customPreviews = 0;
for (const line of lines('../members.tsv')) {
  const [kind, site, json] = line.split('\t');
  if (kind !== 'site' || !json.includes('"rule":"deck-transform"')) continue;
  const { inputs, owner, prefs: [prefs], target } = JSON.parse(json);
  const row = reviewed.get(site);
  assert.ok(row && !native.has(site), site);
  assert.equal(row.method, 'FromDeckForTransformation', site);
  assert.match(target, /Commands\.CardSelectCmd::FromDeckForTransformation\(Entities\.Players\.Player,CardSelection\.CardSelectorPrefs,System\.Func`2<Models\.CardModel,Entities\.Cards\.CardTransformation>\)$/);
  if (owner === 'Models.Relics.Claws') {
    assert.equal(prefs.prompt, 'SelectionScreenPrompt');
    assert.deepEqual(inputs, {
      cardToTransformation: '(CardModel c) => new CardTransformation(c, CreateMaulFromOriginal(c, forPreview: true))',
    });
    customPreviews++;
  } else {
    assert.equal(prefs.prompt, 'CardSelectorPrefs.TransformSelectionPrompt', site);
    assert.deepEqual(inputs, {}, site);
  }
  assert.equal(row.minimum, prefs.min, site);
  assert.equal(row.maximum, prefs.max, site);
  if (prefs.manual === 'ctor') assert.equal(prefs.min, prefs.max, site);
  assert.equal(row.require_manual, prefs.manual === 'ctor' ? 'false' : prefs.manual, site);
  assert.equal(row.cancelable, prefs.cancel, site);
  native.add(site);
}
assert.equal(native.size, 9);
assert.equal(customPreviews, 1);
assert.deepEqual(new Set(reviewed.keys()), native);

const counts = {};
for (const row of reviewed.values()) counts[row.closure] = (counts[row.closure] ?? 0) + 1;
console.log(JSON.stringify({ sites: native.size, custom_previews: customPreviews, scope: { local_singleplayer: native.size }, closure: counts }, null, 2));
