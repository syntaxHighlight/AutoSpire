import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

function lines(path) {
  return readFileSync(new URL(path, import.meta.url), 'utf8').trimEnd().split('\n');
}

const classified = new Map();
const scopes = { local_singleplayer: 0, multiplayer_only: 0 };
for (const row of lines('./sites.tsv').slice(1)) {
  const [site, canSkip, , , , , , , scope] = row.split('\t');
  assert.ok(!classified.has(site), `Duplicate site ${site}`);
  assert.equal(scope, site.startsWith('Relics.MassiveScroll/') ? 'multiplayer_only' : 'local_singleplayer');
  classified.set(site, canSkip);
  scopes[scope]++;
}

const native = new Map();
for (const row of lines('../members.tsv')) {
  const [kind, site, data] = row.split('\t');
  if (kind !== 'site' || !data.includes('"rule":"choose-one"')) continue;
  const { inputs, target } = JSON.parse(data);
  assert.match(target, /Commands\.CardSelectCmd::FromChooseACardScreen\(/);
  assert.ok(site.startsWith('System.Void Models.'));
  const key = site.slice('System.Void Models.'.length);
  assert.ok(!native.has(key), `Duplicate native site ${key}`);
  native.set(key, inputs.canSkip ?? 'false');
}
assert.deepEqual(classified, native, 'Reviewed sites differ in both membership and canSkip');
assert.equal(native.size, 13);
assert.equal([...native.values()].filter(value => value === 'true').length, 10);

const poolCounts = {};
const [, headers, ...cardRows] = lines('../../run-generation/card-sources/models.tsv');
const keys = headers.split('\t');
const cards = cardRows.map(row => Object.fromEntries(row.split('\t').map((field, index) => [keys[index], field])));
for (const pool of ['IRONCLAD', 'SILENT', 'REGENT', 'NECROBINDER', 'DEFECT', 'COLORLESS']) {
  const id = `CARD_POOL.${pool}_CARD_POOL`;
  const base = cards.filter(card => card.native_pools.split(',').includes(id)
    && card.players !== 'MultiplayerOnly' && card.unlock_epochs === '-');
  const combat = base.filter(card => card.combat_random_flag === 'true'
    && ['Common', 'Uncommon', 'Rare'].includes(card.rarity));
  const byType = Object.fromEntries(['Attack', 'Skill', 'Power'].map(type => [type,
    combat.filter(card => card.card_type === type).length]));
  const reward = Object.fromEntries(['Common', 'Uncommon', 'Rare'].map(rarity => [rarity,
    base.filter(card => card.rarity === rarity).length]));
  assert.ok(combat.length >= 3, `Full combat pool too small: ${pool}`);
  if (pool !== 'COLORLESS') {
    assert.ok(Object.values(byType).every(count => count >= 3), `Typed combat pool too small: ${pool}`);
    assert.ok(reward.Rare >= 3, `Hefty Tablet pool too small: ${pool}`);
  } else {
    assert.ok(reward.Uncommon >= 2 && reward.Rare >= 2, 'Lead Paperweight pool too small');
  }
  poolCounts[pool] = { combat: combat.length, byType, reward };
}
console.log(JSON.stringify({ sites: native.size, optional: 10, required: 3, scopes, poolCounts }, null, 2));
