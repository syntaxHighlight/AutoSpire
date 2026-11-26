import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const absolute = file => new URL(file, import.meta.url);
const [modelFile = absolute('./models.tsv'), nativeIndex, staticCapture] = process.argv.slice(2);
const rows = file => readFileSync(file, 'utf8').trimEnd().split('\n').map(row => row.split('\t'));
function sameSet(actual, expected, label) {
  const left = new Set(actual);
  const right = new Set(expected);
  const extra = [...left].filter(value => !right.has(value));
  const missing = [...right].filter(value => !left.has(value));
  assert.deepEqual({ extra, missing }, { extra: [], missing: [] }, label);
}

const [header, fields, ...modelRows] = rows(modelFile);
const mvid = header[0].match(/\bmvid=([\da-f-]+)$/)[1];
const models = modelRows.map(record => Object.fromEntries(fields.map((field, i) => [field, record[i]])));
const pairs = models.map(model => [model.id, model.type].join('\t'));
assert.equal(models.length, 603);
assert.equal(new Set(models.map(model => model.id)).size, models.length);
assert.equal(new Set(models.map(model => model.type)).size, models.length);

const prefix = 'MegaCrit.Sts2.Core.';
const targets = rows(absolute('../../action-permissions/card-targets/members.tsv'));
assert.equal(targets[0][2], mvid);
const constructorTypes = targets.filter(row => row[0] === 'constructor' && !row[1].endsWith('.MockCardModel'))
  .map(row => row[1].replace(prefix, ''));
const mockTypes = targets.filter(row => row[0] === 'declaration').flatMap(row => {
  const match = row[2].match(/(Models\.Cards\.Mocks\.\w+)::get_TargetType\(/);
  return match ? [match[1]] : [];
});
sameSet(models.map(model => model.type), [...constructorTypes, ...mockTypes], 'card-targets concrete types');

const registry = rows(absolute('../../rule-ledger/members.tsv')).filter(row => row[0] === 'registered-model' && row[1].startsWith('CARD.'));
sameSet(pairs, registry.map(row => [row[1], row[4].split(' ')[0]].join('\t')), 'registered original id/type pairs');
if (nativeIndex) {
  const source = JSON.parse(readFileSync(nativeIndex, 'utf8'));
  assert.equal(source.mvid, mvid);
  sameSet(pairs, source.registered.filter(row => row.kind === 'CardModel')
    .map(row => [row.id, row.fqcn.replace(prefix, '')].join('\t')), 'original registry capture');
}
if (staticCapture) {
  const output = readFileSync(staticCapture, 'utf8').trimEnd().split('\n').map(JSON.parse);
  const catalog = output.map(row => row.frame ?? row).find(frame => frame.type === 'static_catalog');
  assert.equal(catalog.runtime_identity.game.module_version_id, mvid);
  const cards = new Map(catalog.profiles.filter(profile => profile.kind === 'CARD').map(profile => [profile.model_id, profile.native]));
  sameSet(models.map(model => model.id), cards.keys(), 'catalog card IDs');
  const hasStaticValue = value => value !== 'unresolved' && value !== 'conditional';
  for (const model of models) {
    const data = cards.get(model.id);
    sameSet(model.native_pools === '-' ? [] : model.native_pools.split(','), data.pool_ids.value, model.id);
    if (hasStaticValue(model.rarity)) assert.equal(model.rarity, data.rarity.value, model.id);
    if (hasStaticValue(model.card_type)) assert.equal(model.card_type, data.card_type.value, model.id);
  }
}

const root = model => model.base_shop_reward_candidate;
const count = predicate => models.filter(predicate).length;
assert.equal(count(model => root(model) === 'character_shop_and_reward'), 400);
assert.equal(count(model => root(model) === 'colorless_shop'), 53);
assert.equal(count(model => root(model) !== 'none' && model.combat_random_flag === 'true'), 443);
assert.equal(count(model => model.players === 'MultiplayerOnly'), 37);
assert.equal(count(model => model.modeldb_all_cards === 'yes'), 596);
assert.equal(count(model => model.starting_deck !== '-'), 19);
assert.equal(count(model => model.unlock_epochs !== '-'), 60);
const starterCounts = new Map();
for (const model of models.filter(model => model.starting_deck !== '-')) {
  for (const pair of model.starting_deck.split(',')) {
    const [character, copies] = pair.split(':');
    starterCounts.set(character, (starterCounts.get(character) ?? 0) + Number(copies));
  }
}
assert.deepEqual(Object.fromEntries(starterCounts), { Ironclad: 10, Necrobinder: 10, Defect: 10, Regent: 10, Silent: 12 });

const remaining = models.filter(model => root(model) === 'none' && model.starting_deck === '-' && model.players !== 'MultiplayerOnly');
const [, ...caseRows] = rows(absolute('./witnesses.tsv'));
const byScope = new Map();
const cases = caseRows.flatMap(([members, disposition, method, boundary]) => {
  assert(disposition && method && boundary, members);
  const entries = members.split(',').map(entry => 'CARD.' + entry);
  byScope.set(disposition, (byScope.get(disposition) ?? 0) + entries.length);
  return entries;
});
assert.equal(new Set(cases).size, cases.length);
sameSet(cases, remaining.map(model => model.id), 'nonstandard source disposition');
assert.deepEqual(Object.fromEntries(byScope), {
  deck: 60, combat_pile: 22, combat_choice: 4, legacy_save: 1, test_fixture: 7,
});

const [trashSource, , ...trashSeeds] = rows(absolute('./trash-heap-seeds.tsv'));
assert.deepEqual(trashSource, header);
const trashCases = caseRows.find(row => row[2].startsWith('TrashHeap.Grab'));
assert.equal(trashCases[1], 'deck');
assert.equal(trashSeeds.length, 10);
assert.equal(new Set(trashSeeds.map(row => row[2])).size, trashSeeds.length);
assert.deepEqual(trashSeeds.map(row => Number(row[0])), Array.from({ length: 10 }, (_, i) => i));
assert.deepEqual(trashSeeds.map(row => row[1]), trashCases[0].split(',').map(entry => 'CARD.' + entry));
const [siteSource, , ...sites] = rows(absolute('./sites.tsv'));
assert.deepEqual(siteSource, header);
const trashLookups = sites.filter(row => row[0] === 'lookup' && row[2].includes('TrashHeap::get_Cards()'));
assert.deepEqual(trashLookups.map(row => row[1]), trashSeeds.map(row => row[1]));
const grabCalls = sites.filter(row => row[0] === 'route' && row[2].includes('Events.TrashHeap/<Grab>'));
assert.deepEqual(grabCalls.map(row => row[6].match(/::(\w+)/)?.[1]), ['GainGold', 'get_Cards', 'NextItem', 'CreateCard', 'Add']);
for (const [, id] of trashSeeds) {
  const model = models.find(model => model.id === id);
  assert.equal(model.native_pools, 'CARD_POOL.EVENT_CARD_POOL');
  assert.equal(model.rarity, 'Event');
}
const trash = JSON.parse(readFileSync(absolute('./trash-heap-witness.json'), 'utf8'));
assert.equal(trash.game, header[0].match(/sha256=([\da-f]+)/)[1]);
assert.deepEqual(trash.entry, { cmd: 'enter_room', type: 'event', event: 'TRASH_HEAP' });
assert.equal(trash.act, 'ACT.UNDERDOCKS');
assert.equal(trash.option.key, 'TRASH_HEAP.pages.INITIAL.options.GRAB');
assert.equal(trash.option.definition_id, null);
assert.equal(trash.after.gold - trash.before.gold, 100);
assert.equal(trash.before.copies, 0);
assert.equal(trash.after.copies, 1);
assert.equal(trash.after.zone, 'deck');
assert.equal(trash.after.phase, 'map_select');
assert.equal(trashSeeds.find(row => row[1] === trash.after.card)[2], trash.setup.seed);

console.log(JSON.stringify({
  concrete: models.length, model_db_all_cards: 596, starters: 19, starter_copies: 52,
  ordinary_character_shop_reward: 400, ordinary_colorless_shop: 53, multiplayer_only: 37,
  standard_combat_candidates: 443, other_sources: Object.fromEntries(byScope), trash_heap_indices: trashSeeds.length,
  delta_against_card_targets: 0, delta_against_registry: 0,
}));
