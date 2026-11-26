import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const native = JSON.parse(readFileSync(process.argv[2], 'utf8'));
assert.equal(native.mvid, '57785517-0b16-42b9-8b36-bad6fb28384b');
assert.equal(native.registered.length, 1660);

const counts = new Map([
  ['ActModel', 5], ['CharacterModel', 8], ['CardPoolModel', 14], ['PotionPoolModel', 10], ['RelicPoolModel', 9],
]);
const readTsv = file => readFileSync(new URL(file, import.meta.url), 'utf8').trimEnd()
  .split('\n').filter(line => !line.startsWith('#')).map(line => line.split('\t'));
const [header, ...members] = readTsv('members.tsv');
assert.deepEqual(header, ['id', 'full_type', 'status', 'model_kind', 'route', 'native_entry_and_effect', 'public_surface', 'evidence']);
assert(members.every(row => row.length === header.length && row.every(value => value.length > 0)));
const requested = native.registered.filter(row => counts.has(row.kind));
const key = (id, type, kind) => [id, type, kind].join('\t');
assert.deepEqual(members.map(([id, type, , kind]) => key(id, type, kind)).sort(),
  requested.map(row => key(row.id, row.fqcn, row.kind)).sort());
for (const [kind, expected] of counts) assert.equal(members.filter(row => row[3] === kind).length, expected);
assert.deepEqual(members.filter(row => row[2] === 'out_of_scope').map(row => row[0]).sort(),
  ['CARD_POOL.DEPRIVED_CARD_POOL', 'CARD_POOL.MOCK_CARD_POOL', 'CHARACTER.DEPRIVED']);
assert.equal(members.filter(row => row[2] === 'explained').length, 43);

const [, ...cardDefinitions] = readTsv('../../run-generation/card-sources/models.tsv');
const nativeCardPoolIds = new Set(members.filter(row => row[3] === 'CardPoolModel').map(row => row[0]));
const counted = new Map();
for (const row of cardDefinitions) {
  const pool = row[7];
  assert(nativeCardPoolIds.has(pool), pool);
  counted.set(pool, (counted.get(pool) ?? 0) + 1);
}
assert.equal(cardDefinitions.length, 603);
assert.equal(counted.size, 13);
assert(!counted.has('CARD_POOL.MOCK_CARD_POOL'));
assert.equal(counted.get('CARD_POOL.DEPRIVED_CARD_POOL'), 7);
assert.equal(cardDefinitions.filter(row => row[10] === 'yes').length, 596);
const concreteTypes = new Set(requested.map(row => row.fqcn));
const [, ...overrides] = readTsv('../../rule-ledger/activation/overrides.tsv');
for (const [, signature] of overrides) {
  const owner = signature.slice(0, signature.indexOf('::')).split(' ').at(-1);
  assert(!concreteTypes.has(owner), signature);
}
console.log('46 matching native IDs/types; 43 explained, 3 test-only; 603 card definitions; zero combat Hook overrides.');
