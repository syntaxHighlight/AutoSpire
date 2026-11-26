import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const identity = '# sha256=9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4 mvid=57785517-0b16-42b9-8b36-bad6fb28384b';
function rows(path) {
  const [source, header, ...body] = readFileSync(new URL(path, import.meta.url), 'utf8').trimEnd().split('\n');
  assert.equal(source, identity, path);
  const columns = header.split('\t');
  return body.map(line => Object.fromEntries(line.split('\t').map((value, index) => [columns[index], value])));
}

const normalPools = { SharedPotionPool: 45, IroncladPotionPool: 3, SilentPotionPool: 3,
  DefectPotionPool: 3, RegentPotionPool: 3, NecrobinderPotionPool: 3 };
const stocked = new Set();
const counts = {};
for (const { type, pools } of rows('../../action-permissions/potions/models.tsv')) {
  if (!Object.hasOwn(normalPools, pools)) continue;
  assert.ok(!stocked.has(type), type);
  stocked.add(type);
  counts[pools] = (counts[pools] ?? 0) + 1;
}
assert.deepEqual(counts, normalPools);

const shapes = rows('../relic-potion-members.tsv').filter(row => row.family === 'potion'
  && stocked.has('Models.' + row.model));
assert.deepEqual(new Set(shapes.map(row => 'Models.' + row.model)), stocked);
assert.equal(shapes.length, 60);
const overrides = new Set(shapes.filter(row => row.ExtraHoverTips !== 'PotionModel@06001b2c')
  .map(row => row.model.slice('Potions.'.length)));
assert.equal(overrides.size, 32);
const calls = rows('../../compendium/inventory/potion-extra-tips.tsv');
const shelfCalls = calls.filter(row => stocked.has('Models.Potions.' + row.model));
assert.deepEqual(new Set(shelfCalls.map(row => row.model)), overrides);
assert.equal(shelfCalls.length, 37);
assert.deepEqual(calls.filter(row => !shelfCalls.includes(row)).map(row => row.model), ['GlowwaterPotion']);
console.log(`${stocked.size} normal shop definitions, ${shapes.length - overrides.size} inherited empty, ${overrides.size} overrides, ${shelfCalls.length} factory sites`);
