import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { deepStrictEqual, ok } from 'node:assert/strict';

const [workingDir, sitesPath, activationDir, mode, lockPath] = process.argv.slice(2);
if (!workingDir || !sitesPath || !activationDir || !['--emit', '--check', '--summary'].includes(mode) || (mode === '--check' && !lockPath)) {
  throw new Error('Usage: node ledger.mjs <native index working dir> <rule-sites.json> <activation tables dir> --emit|--summary|--check [members.tsv]');
}
const readJson = path => JSON.parse(readFileSync(path, 'utf8'));
const native = readJson(join(workingDir, 'native.json'));
const pool = readJson(join(workingDir, 'native-pool-roots.json'));
const pck = readJson(join(workingDir, 'pck.json'));
const sites = readJson(sitesPath);
const extras = readJson(join(workingDir, 'extras.json'));
const comparison = readJson(join(workingDir, 'comparison.json'));
deepStrictEqual(extras.Mvid, native.mvid);
deepStrictEqual(sites.mvid, native.mvid);
deepStrictEqual(pool.Mvid, native.mvid);
const rows = new Map();
const known = new Map([
  ['NMapPoint', '011-MAP-01'], ['NCrystalSphereScreen', '011-CRYSTAL-01'],
  ['NTreasureRoom', '011-TREASURE-01'], ['NTreasureRoomRelicCollection', '011-TREASURE-01'],
  ['NPlayerHand', '011-QUEUE-01'], ['NCardPlayQueue', '011-QUEUE-01'],
  ['NIntent', '011-INTENT-HOVER'],
  ['NCombatCardPile', '011-INSPECT-PILE'], ['NCardPileScreen', '011-INSPECT-PILE'],
  ['NTopBarPauseButton', '011-COMPENDIUM'], ['NPauseMenu', '011-COMPENDIUM'],
  ['NCompendiumSubmenu', '011-COMPENDIUM'], ['NCardLibrary', '011-COMPENDIUM'],
  ['NCardLibraryGrid', '011-COMPENDIUM'], ['NRelicCollection', '011-COMPENDIUM'],
  ['NPotionLab', '011-COMPENDIUM'], ['NBestiary', '011-COMPENDIUM'],
  ['NTopBarBossIcon', '011-TOP-BAR-BOSS'], ['NPotionHolder', '011-POTION-HOVER'],
  ['NTopBarFloorIcon', '011-TOP-BAR-FLOOR'], ['NTopBarHp', '011-TOP-BAR-RESOURCE'],
  ['NSimpleCardsViewScreen', '011-PANDORA-RESULT'], ['NCardsViewScreen', '011-PANDORA-RESULT'],
  ['NTopBarGold', '011-TOP-BAR-RESOURCE'], ['NTopBarPortrait', '011-TOP-BAR-CHARACTER'],
  ['NTopBarPortraitTip', '011-TOP-BAR-CHARACTER'], ['NTopBarModifier', '011-TOP-BAR-CHARACTER'],
  ['NTopBarRoomIcon', '011-TOP-BAR-ROOM'], ['NMerchantPotion', '011-SHOP-POTION'],
  ['NMerchantCardRemoval', '011-SHOP-REMOVAL'],
  ['NMerchantRelic', '011-SHOP-RELIC-INSPECTION'], ['NFakeMerchant', '011-SHOP-RELIC-INSPECTION'],
  ['NFakeMerchantInventory', '011-SHOP-RELIC-INSPECTION'], ['NEnchantPreview', '011-SELECT-DECK-ENCHANT'],
  ['NRewardButton', '011-REWARD-ROW'], ['NCardUpgradeVfx', '011-DUMMY-UPGRADE'],
]);
const shortName = full => full.split('.').at(-1);
const compact = symbol => symbol.replaceAll('MegaCrit.Sts2.Core.', '').replaceAll('System.Collections.Generic.', 'scg.');
function add(group, member, status, rule, detail = '') {
  const row = [group, member, status, rule, detail];
  ok(row.every(v => typeof v === 'string' && !/[\t\r\n]/.test(v)));
  const key = group + '\t' + member;
  ok(!rows.has(key), 'duplicate member: ' + key);
  rows.set(key, row);
}
function methodName(signature) {
  return signature.slice(signature.lastIndexOf('::') + 2).split('(')[0];
}
const siteKey = s => compact(s.caller) + '@' + s.il.toString(16).padStart(4, '0');
const indexByType = new Map(native.registered.map(r => [r.fqcn, r]));
const modelPolicy = r => r?.kind === 'ModifierModel' ? 'out_of_scope' : 'unresolved';
const sorted = values => [...values].sort();
const readTable = path => readFileSync(path, 'utf8').trimEnd().split('\n').slice(1).map(line => line.split('\t'));
const hookNames = new Set(native.hooks.map(h => h.symbol));
const permissionHooks = readTable(new URL('../action-permissions/callers/hooks.tsv', import.meta.url));
const permissionCalls = readTable(new URL('../action-permissions/callers/sites.tsv', import.meta.url));
const permissionNames = new Set(permissionHooks.map(([hook]) => hook));
deepStrictEqual(permissionNames.size, permissionHooks.length);
const activationHooks = new Map(readTable(join(activationDir, 'hooks.tsv')).map(([hook, , ...counts]) =>
  [hook, counts.map(Number)]));
const dispatch = new Map();
for (const [hook,,,, route, signature] of readTable(join(activationDir, 'sites.tsv'))) {
  ok(hookNames.has(hook), 'unknown Hook ' + hook);
  if (route !== 'model_virtual') continue;
  if (!dispatch.has(hook)) dispatch.set(hook, new Set());
  dispatch.get(hook).add(signature);
}
const overrides = readTable(join(activationDir, 'overrides.tsv')).map(([family, signature, slot, hooks]) => {
  const method = methodName(signature);
  const owner = signature.slice(0, signature.lastIndexOf('::')).split(' ').at(-1);
  const dispatched_by = hooks.split(',');
  ok(dispatched_by.every(hook => dispatch.has(hook)), 'unknown dispatch for ' + signature);
  return { family, signature, slot, owner, method, dispatched_by, same_name: hookNames.has(method) };
});
const legacyOverride = overrides.filter(o => o.same_name).map(o => shortName(o.owner) + '|' + o.method);
deepStrictEqual(sorted(legacyOverride), sorted(native.hookOverrides.map(o => o.owner + '|' + o.method)));
const conditions = new Map();
for (const [hook, owner, condition, result] of readTable(new URL('../action-permissions/conditions.tsv', import.meta.url))) {
  const key = owner + '/' + hook;
  ok(condition && result && !conditions.has(key), 'missing or repeated condition: ' + key);
  conditions.set(key, 0);
}
const permissionOverrides = [];
for (const o of overrides) {
  for (const hook of o.dispatched_by) {
    if (permissionNames.has(hook)) permissionOverrides.push([hook, compact(o.owner) + '/' + hook]);
  }
}
deepStrictEqual(sorted(permissionOverrides.map(([, key]) => key)), sorted(conditions.keys()));
const listenerSources = ['guarded_combat', 'raw_combat', 'run_null_child', 'run_supplied_child'];
for (const [hook, source, scans, slots, count, base, aggregation] of permissionHooks) {
  ok(hookNames.has(hook) && listenerSources.includes(source) && base && aggregation, 'invalid permission Hook ' + hook);
  const expected = listenerSources.map(name => name === source ? Number(scans) : 0);
  // The last three activation columns are contains_model, model_virtual and hook_calls.
  deepStrictEqual(activationHooks.get(hook), [...expected, 0, Number(slots), 0], hook);
  deepStrictEqual(dispatch.get(hook)?.size, Number(slots), hook);
  deepStrictEqual(permissionOverrides.filter(([name]) => name === hook).length, Number(count), hook);
}
const reviewedPermissionCalls = new Map(permissionCalls.map(([hook, member, target, status, condition, successor, boundary]) => {
  ok(permissionNames.has(hook) && target && ['explained', 'unresolved'].includes(status)
    && condition && successor && boundary, 'incomplete permission callsite ' + member);
  return [member, status];
}));
deepStrictEqual(reviewedPermissionCalls.size, permissionCalls.length);
const hookCallIdentity = (hook, member, target) => [hook, member, target].join('\t');
deepStrictEqual(
  sorted(permissionCalls.map(([hook, member, target]) => hookCallIdentity(hook, member, target))),
  sorted(sites.hookCallers.filter(s => permissionNames.has(methodName(s.target)))
    .map(s => hookCallIdentity(methodName(s.target), siteKey(s), compact(s.target)))),
);
function selectorLegacyKey(s) {
  const target = s.target.slice(0, s.target.lastIndexOf('::')).split(' ').at(-1);
  return [s.caller, shortName(target), methodName(s.target)].join('|');
}
deepStrictEqual(sorted(sites.selectors.map(selectorLegacyKey)), sorted(native.direct.map(o => [o.caller,o.target,o.callee].join('|'))));
const candidateNames = {
  act: pool.acts.map(a => a.act), encounter: pool.encounterCandidates,
  event: pool.eventCandidates, ancient: pool.ancientCandidates,
};
for (const [kind, members] of Object.entries(candidateNames)) {
  for (const member of members) add('candidate-' + kind, member, 'explained', '011-POOL-ROOT');
}
for (const act of pool.acts) {
  for (const dimension of ['encounter', 'events', 'ancients']) {
    for (const member of act[dimension]) add('pool-edge', act.act + '/' + dimension + '/' + member, 'explained', '011-POOL-ROOT');
  }
}
for (const dimension of ['sharedEvents', 'sharedAncients','eventEncounterCatalog','finale']) {
  for (const member of pool[dimension]) add('pool-edge', dimension + '/' + member, 'explained', '011-POOL-ROOT');
}
for (const {owner, encounters} of pool.eventCombat) {
  for (const member of encounters) {
    const generic = pool.nonCandidateEventRoots.some(r => r.owner === owner && r.encounters.includes(member));
    add('event-combat-edge', owner + '/' + member, generic ? 'unreachable' : 'explained', generic ? '011-MOCK-ROOT' : '011-POOL-ROOT');
  }
}
const poolTable = readTable(new URL('../run-generation/pool-sites/sites.tsv', import.meta.url));
const poolUses = new Map(poolTable.map(([member, ...columns]) => [member, columns]));
deepStrictEqual(poolUses.size, poolTable.length);
const poolMember = s => siteKey({caller: s.Caller, il: s.Offset});
deepStrictEqual(sorted(poolUses.keys()), sorted(pool.allSites.map(poolMember)));
for (const s of pool.allSites) {
  const member = poolMember(s);
  const [status, rule, , owner, caller, il, opcode, target] = poolUses.get(member);
  deepStrictEqual([owner, caller, Number(il), opcode], [s.Owner, s.Caller, s.Offset, s.OpCode]);
  ok(target.includes(s.Target + '::' + s.Name) && (!s.Generic || target.includes('<' + s.Generic + '>')),
    'changed native pool target: ' + member);
  ok(['explained', 'out_of_scope', 'unresolved'].includes(status) && rule.startsWith('011-POOL-'));
  add('pool-reference-site', member, status, rule, compact(target));
}
const referenceUnknown = new Set(Object.values(comparison.model).flatMap(group => group.unexplained));
const secondaryUses = new Map();
for (const [key, opcode, status, use, regularBoundary, otherUse] of
    readTable(new URL('../pool-roots/mock-operands/sites.tsv', import.meta.url))) {
  ok(!secondaryUses.has(key) && status === 'explained' && opcode && use && regularBoundary && otherUse);
  secondaryUses.set(key, opcode);
}
for (const symbol of referenceUnknown) {
  ok(Object.hasOwn(extras.mocks, symbol), 'missing supplemental type operand scan for ' + symbol);
  for (const s of extras.mocks[symbol]) {
    const registration = s.Owner === 'MegaCrit.Sts2.Core.Models.AbstractModelSubtypes';
    const key = symbol + '/' + siteKey({caller: s.Caller, il: s.Offset});
    if (!registration) {
      deepStrictEqual(secondaryUses.get(key), s.Op);
      secondaryUses.delete(key);
    }
    add('reference-extra-operand', key, 'explained', registration ? '011-REG-TOKEN' : '011-MOCK-OPERAND', s.Op);
  }
}
deepStrictEqual(secondaryUses.size, 0);
const registryConsumers = new Map();
for (const [member, target, status, classification, use, scope] of
    readTable(new URL('../pool-roots/registry-collections/sites.tsv', import.meta.url))) {
  ok(status === 'explained' && classification && use && scope && !registryConsumers.has(member));
  ok(/Models\.ModelDb::get_(?:AllCards|AllCardPools|AllPotions|AllPowers|DebugAfflictions|DebugEnchantments|All)\(\)$/.test(target));
  registryConsumers.set(member, [target, status, '011-REGISTRY-COLLECTION']);
}
for (const [member, target, reach, use, status] of
    readTable(new URL('../pool-roots/registry-identity/sites.tsv', import.meta.url))) {
  ok(reach && use && (status === 'explained' || status === 'unresolved') && !registryConsumers.has(member));
  registryConsumers.set(member, [compact(target), status, status === 'unresolved' ? '011-REGISTRY-OPEN' : '011-REGISTRY-IDENTITY']);
}
for (const s of extras.modelDb) {
  const member = siteKey({caller:s.Caller, il:s.Offset});
  const consumer = registryConsumers.get(member);
  ok(consumer, 'unreviewed registry use: ' + member);
  const [target, status, rule] = consumer;
  deepStrictEqual(target, compact(s.Target));
  add('registry-callsite', member, status, rule, target);
  registryConsumers.delete(member);
}
deepStrictEqual(registryConsumers.size, 0);
const deathPermissionHooks = ['ShouldDie', 'ShouldCreatureBeRemovedFromCombatAfterDeath', 'ShouldPowerBeRemovedOnDeath'];
const deathLifecycleHooks = ['BeforeDeath', 'AfterDeath', 'AfterPreventingDeath', 'AfterDiedToDoom'];
const deathRules = new Map([
  ...deathPermissionHooks.map(hook => [hook, '011-DEATH-PERMISSION']),
  ...deathLifecycleHooks.map(hook => [hook, '011-DEATH-LIFECYCLE']),
]);
const deathReviews = [
  ...readTable(new URL('death/permissions.tsv', import.meta.url)).map(([hook, signature, status, slot]) =>
    ['override', hook, signature, '-', slot, status]),
  ...readTable(new URL('death/callers.tsv', import.meta.url)).map(([hook, caller, offset, target, status]) =>
    ['caller', hook, caller, offset, target, status]),
  ...readTable(new URL('death/lifecycle.tsv', import.meta.url)),
];
const deathOverrides = new Map(), deathCalls = new Map();
for (const [kind, hook, signature, offset, target, status] of deathReviews) {
  const rule = deathRules.get(hook);
  ok(rule && ['explained', 'out_of_scope', 'unresolved'].includes(status));
  if (kind === 'override') {
    ok(offset === '-' && dispatch.get(hook)?.has(target) && !deathOverrides.has(signature));
    deathOverrides.set(signature, { hook, target, status, rule });
  } else {
    const hex = offset.replace(/^IL_/, '').toLowerCase();
    const member = compact(signature) + '@' + hex;
    ok(kind === 'caller' && /^[0-9a-f]{4}$/.test(hex) && methodName(target) === hook && !deathCalls.has(member));
    deathCalls.set(member, { target, status, rule });
  }
}
deepStrictEqual(sorted(deathOverrides.keys()), sorted(overrides.filter(o => o.dispatched_by.some(h => deathRules.has(h)))
  .map(o => o.signature)));
deepStrictEqual(sorted(deathCalls.keys()), sorted(sites.hookCallers.filter(s => deathRules.has(methodName(s.target))).map(siteKey)));
deepStrictEqual(sorted(deathRules.keys()), sorted(native.hooks.filter(h => deathRules.has(h.symbol)).map(h => h.symbol)));
for (const hook of deathRules.keys()) {
  const savedSlots = new Set([...deathOverrides.values()].filter(row => row.hook === hook).map(row => row.target));
  deepStrictEqual(sorted(savedSlots), sorted(dispatch.get(hook)), 'death virtual slots for ' + hook);
}
// Even a virtual method with no override can signal a subscriber in its caller.
// Keep those boundaries distinct from the value returned by the default body.
const defaultRows = readTable(new URL('default-hooks/members.tsv', import.meta.url));
const defaultRoots = new Map(), defaultCalls = new Map();
for (const [kind, hook, signature,, offset,, target,, status, fact] of defaultRows) {
  if (kind !== 'root' && kind !== 'callsite') continue;
  ok(fact && ['local', 'permission_reference', 'boundary_open'].includes(status));
  if (kind === 'root') {
    ok(!defaultRoots.has(hook) && methodName(signature) === hook);
    deepStrictEqual(dispatch.get(hook), new Set([target]), 'default virtual slot for ' + hook);
    defaultRoots.set(hook, { signature, status });
  } else {
    const member = compact(signature) + '@' + offset.slice(3).toLowerCase();
    ok(/^IL_[0-9a-f]{4}$/i.test(offset) && !defaultCalls.has(member) && methodName(target) === hook);
    defaultCalls.set(member, { target, status });
  }
}
const overriddenHooks = new Set(overrides.flatMap(o => o.dispatched_by));
deepStrictEqual(sorted(defaultRoots.keys()), sorted([...hookNames].filter(h => !overriddenHooks.has(h))));
deepStrictEqual(sorted(defaultCalls.keys()), sorted(sites.hookCallers.filter(s => defaultRoots.has(methodName(s.target))).map(siteKey)));
const rewardNames = new Set(['BeforeCombatRewardOffered', 'ModifyRewards', 'AfterModifyingRewards',
  'TryModifyCardRewardOptions', 'AfterModifyingCardRewardOptions', 'AfterRewardTaken']);
const rewardCallers = new Map(), rewardOverrides = new Map();
for (const [kind, hook, signature, offset, target, status, evidence] of readTable(new URL('rewards/members.tsv', import.meta.url))) {
  ok(rewardNames.has(hook) && evidence && ['explained', 'out_of_scope'].includes(status));
  if (kind === 'caller') {
    const key = compact(signature) + '@' + offset;
    ok(/^[0-9a-f]{4}$/.test(offset) && methodName(target) === hook && !rewardCallers.has(key) && status === 'explained');
    rewardCallers.set(key, target);
  } else {
    ok(kind === 'override' && offset === '-' && !rewardOverrides.has(signature));
    rewardOverrides.set(signature, { hook, target, status });
  }
}
deepStrictEqual(sorted(rewardCallers.keys()), sorted(sites.hookCallers.filter(s => rewardNames.has(methodName(s.target))).map(siteKey)));
deepStrictEqual(sorted(rewardOverrides.keys()), sorted(overrides.filter(o => o.dispatched_by.some(h => rewardNames.has(h))).map(o => o.signature)));
for (const s of sites.hookCallers) if (rewardNames.has(methodName(s.target))) deepStrictEqual(rewardCallers.get(siteKey(s)), s.target);
const registeredRules = new Map();
function register(id, fullType, status, rule) {
  ok(indexByType.get(fullType)?.id === id && !registeredRules.has(id), 'invalid registered rule identity ' + id);
  ok(['explained', 'unreachable', 'out_of_scope', 'unresolved'].includes(status));
  registeredRules.set(id, { status, rule });
}
// Obtaining a relic and all subsequent behavior of its model are separate claims.
const ancientOwners = new Set(pool.ancientCandidates.map(name => 'MegaCrit.Sts2.Core.Models.Events.' + name));
const ancientAcquisitions = readTable(new URL('../pool-roots/relic-acquisition/sites.tsv', import.meta.url));
deepStrictEqual(new Set(ancientAcquisitions.map(row => row[2])), ancientOwners);
for (const [id, type, owner, getter, caller, site, target, scope, qualifier] of ancientAcquisitions) {
  ok(indexByType.get(type)?.kind === 'RelicModel' && /^06[\da-f]{6}$/.test(getter) &&
    /^06[\da-f]{6}@[\da-f]{4}$/.test(site) && (caller.includes(owner + '::') || caller.includes(owner + '/')) &&
    target.includes('<' + type + '>') && qualifier &&
    ['local_singleplayer', 'multiplayer_only'].includes(scope), 'incomplete Ancient acquisition: ' + id);
  register(id, type, 'unresolved', '011-ANCIENT-RELIC-ENTRY');
}
const otherAcquisitions = readTable(new URL('../pool-roots/relic-acquisition/non-ancient/sites.tsv', import.meta.url));
const supplyKinds = new Set(['ordinary_roll', 'shop_slot', 'starter', 'replacement', 'fixed_event',
  'fixed_event_set', 'fallback', 'deprecated']);
const ilSite = /^06[\da-f]{6}@[\da-f]{4}$/;
for (const [id, type, rarity, getter, pools, , owner, caller, site, target, grant, scope, kind, qualifier] of otherAcquisitions) {
  ok(indexByType.get(type)?.kind === 'RelicModel' && rarity !== 'Ancient' && /^06[\da-f]{6}$/.test(getter) &&
    pools && owner && caller && ilSite.test(site) && target && ilSite.test(grant) && supplyKinds.has(kind) &&
    scope === (kind === 'deprecated' ? 'legacy_restore_only' : 'local_singleplayer') && qualifier,
    'incomplete non-Ancient acquisition: ' + id);
  register(id, type, 'unresolved', '011-RELIC-ENTRY');
}
deepStrictEqual(sorted(registeredRules.keys()), sorted(native.registered.filter(row => row.kind === 'RelicModel').map(row => row.id)));
const rootKinds = new Set(['ActModel', 'CharacterModel', 'CardPoolModel', 'PotionPoolModel', 'RelicPoolModel']);
const registeredRoots = readTable(new URL('../pool-roots/registered-roots/members.tsv', import.meta.url));
deepStrictEqual(sorted(registeredRoots.map(([id]) => id)), sorted(native.registered.filter(r => rootKinds.has(r.kind)).map(r => r.id)));
for (const [id, type, status, kind, route, entry, surface, evidence] of registeredRoots) {
  ok(indexByType.get(type)?.kind === kind && route && entry && surface && evidence);
  register(id, type, status, '011-REGISTERED-ROOT');
}
const miscKinds = { orb: 'OrbModel', 'test-only': 'OrbModel', singleton: 'SingletonModel',
  'badge-tracker': 'BadgeModel', 'achievement-listener': 'AchievementModel' };
const misc = readTable(new URL('../pool-roots/registered-misc/members.tsv', import.meta.url));
deepStrictEqual(sorted(misc.map(([id]) => id)), sorted(native.registered
  .filter(r => Object.values(miscKinds).includes(r.kind)).map(r => r.id)));
for (const [id, type, status, kind, entry, surface, evidence] of misc) {
  ok(indexByType.get(type)?.kind === miscKinds[kind] && entry && surface && evidence);
  register(id, type, status, '011-REGISTERED-MISC');
}
// This source table has a build-identity comment before the column header.
const [sourceColumns, ...cardSources] = readTable(new URL('../run-generation/card-sources/models.tsv', import.meta.url));
deepStrictEqual([sourceColumns[0], sourceColumns[1], sourceColumns[7], sourceColumns[9], sourceColumns[10]],
  ['id', 'type', 'native_pools', 'starting_deck', 'modeldb_all_cards']);
deepStrictEqual(sorted(cardSources.map(([id, type]) => id + '\tMegaCrit.Sts2.Core.' + type)),
  sorted(native.registered.filter(r => r.kind === 'CardModel').map(r => r.id + '\t' + r.fqcn)));
const byCardType = new Map(cardSources.map(row => ['MegaCrit.Sts2.Core.' + row[1], row]));
const starterBodies = readTable(new URL('../action-permissions/card-targets/starter-effects.tsv', import.meta.url));
const starterSources = cardSources.filter(([id]) => /^CARD\.(STRIKE|DEFEND)_/.test(id));
deepStrictEqual(sorted(starterBodies.map(([type]) => compact(type))), sorted(starterSources.map(row => row[1])));
for (const [type, count, hash] of starterBodies) {
  const [id,,,,,,,pool,,startingDeck,allCards] = byCardType.get(type);
  const defend = id.startsWith('CARD.DEFEND_');
  const character = shortName(type).slice(defend ? 'Defend'.length : 'Strike'.length);
  const copies = character === 'Silent' || character === 'Ironclad' && !defend ? 5 : 4;
  deepStrictEqual([startingDeck, allCards, pool, id.split('_')[1]],
    [character + ':' + copies, 'yes', 'CARD_POOL.' + character.toUpperCase() + '_CARD_POOL', character.toUpperCase()]);
  deepStrictEqual([count, hash], defend ? ['8', '0301af6dbd41655757c6bb23bce767af2c4fcea0a024989a88067edff1928e6a']
    : ['7', '736acaf136976fb9679a5e3b2d8dd99f58091d8fc80c0e82dcbae29e805d2a40']);
  register(id, type, 'explained', '011-STARTER-CARD');
}
for (const [type, row] of byCardType) {
  if (!type.includes('.Cards.Mocks.')) continue;
  deepStrictEqual([row[7], row[9], row[10]], ['CARD_POOL.DEPRIVED_CARD_POOL', '-', 'no']);
  register(row[0], type, 'out_of_scope', '011-MOCK-CARD');
}
for (const [id, type, lifecycle, status, boundary] of readTable(
    new URL('../action-permissions/potions/simple-members.tsv', import.meta.url))) {
  ok(indexByType.get(type)?.kind === 'PotionModel' && boundary &&
    ((lifecycle === 'explained' && status === 'unresolved') || (lifecycle === 'out_of_scope' && status === lifecycle)),
    'invalid reviewed potion lifecycle: ' + id);
  register(id, type, status, '011-POTION-LIFECYCLE');
}
const encounterMembers = readTable(new URL('../run-generation/encounter-members/members.tsv', import.meta.url));
ok(encounterMembers.every(([category]) => category === 'encounter' || category === 'monster'));
for (const [group, kind] of [['encounter', 'EncounterModel'], ['monster', 'MonsterModel']]) {
  const family = encounterMembers.filter(([category]) => category === group);
  deepStrictEqual(sorted(family.map(([,id]) => id)), sorted(native.registered.filter(r => r.kind === kind).map(r => r.id)));
  for (const [,id,type,route] of family) {
    ok(indexByType.get(type)?.kind === kind);
    if (route === 'test_model') register(id, type, 'out_of_scope', '011-ENCOUNTER-MOCK');
    else if (id === 'ENCOUNTER.TUNNELER_NORMAL' && route === 'registered_only')
      register(id, type, 'unreachable', '011-ENCOUNTER-NO-ENTRY');
    else if (id === 'ENCOUNTER.DEPRECATED_ENCOUNTER' && route === 'load_fallback')
      register(id, type, 'explained', '011-ENCOUNTER-FALLBACK');
    else {
      ok(['regular_battle', 'scene_only', 'initial_member', 'declared_noninitial', 'no_initial_entry'].includes(route));
      register(id, type, 'unresolved', '011-ENCOUNTER-ENTRY-OPEN');
    }
  }
}
for (const r of native.registered) {
  const entry = registeredRules.get(r.id);
  const status = entry?.status ?? modelPolicy(r);
  add('registered-model', r.id, status, entry?.rule ?? (status === 'out_of_scope' ? '011-MOD-OUT' : '011-REG-OPEN'), compact(r.fqcn) + ' ' + r.kind);
}
const mockPotion = native.registered.find(r => r.type === 'MockDiscardAndAddShivsPotion');
if (mockPotion) add('normal-potion-factory', mockPotion.id, 'unreachable', '011-POTION-ROOT');
for (const o of overrides) {
  const r = indexByType.get(o.owner);
  let status = modelPolicy(r);
  let rule = status === 'out_of_scope' ? '011-MOD-OUT' : '011-OVERRIDE-OPEN';
  for (const hook of o.dispatched_by) {
    const key = compact(o.owner) + '/' + hook;
    if (!conditions.has(key)) continue;
    conditions.set(key, conditions.get(key) + 1);
    if (status === 'unresolved') { status = 'explained'; rule = '011-PERMISSION-CONDITION'; }
  }
  if (o.family === 'AchievementModel') { status = 'unreachable'; rule = '011-HOOK-ACHIEVEMENT'; }
  if (r?.type === 'WingedBoots' && ['ShouldAllowFreeTravel', 'AfterRoomEntered'].includes(o.method)) {
    status = 'explained'; rule = '011-HOOK-TRAVEL';
  }
  if (['PrayerWheel.TryModifyRewards','Driftwood.TryModifyRewardsLate'].includes(r?.type + '.' + o.method)) {
    status = 'explained'; rule = '011-REWARD-COMBINATION';
  }
  const reward = rewardOverrides.get(o.signature);
  if (reward) {
    deepStrictEqual(o.dispatched_by, [reward.hook]);
    deepStrictEqual(o.slot, reward.target);
    if (status === 'unresolved') { status = reward.status; rule = '011-REWARD-HOOK'; }
    else deepStrictEqual(status, reward.status);
  }
  const death = deathOverrides.get(o.signature);
  if (death) {
    deepStrictEqual(o.dispatched_by, [death.hook]);
    deepStrictEqual(o.slot, death.target);
    status = death.status;
    rule = death.rule;
  }
  add('model-override', compact(o.signature), status, rule, (o.same_name ? 'same=' : 'different=') + sorted(o.dispatched_by).join(','));
}
for (const [key, count] of conditions) ok(count === 1, 'ambiguous or missing audited override: ' + key);
const declaredAnchors = readJson(new URL('rule-entries.json', import.meta.url));
const expectedAnchors = new Set(Object.entries(declaredAnchors).flatMap(([rule, members]) =>
  members.map(member => rule + '\t' + member)));
const extractedAnchors = new Set();
for (const { rule, signature } of sites.anchors) {
  const owner = signature.slice(0, signature.lastIndexOf('::')).split(' ').at(-1);
  extractedAnchors.add(rule + '\t' + shortName(owner) + '.' + methodName(signature));
  add('rule-entry', compact(signature), 'explained', rule);
}
deepStrictEqual(extractedAnchors, expectedAnchors, 'rule-sites.json does not match the current rule-entries.json');
for (const h of native.hooks) {
  let rule = permissionNames.has(h.symbol) ? '011-PERMISSION-DISPATCH' : '011-HOOK-OPEN';
  if (h.symbol === 'ShouldAllowFreeTravel') rule = '011-HOOK-TRAVEL';
  if (h.symbol === 'ShouldAllowSelectingMoreCardRewards') rule = '011-HOOK-CARD-REWARD';
  if (deathRules.has(h.symbol)) rule = deathRules.get(h.symbol);
  if (rewardNames.has(h.symbol)) rule = '011-REWARD-HOOK';
  const defaultRoot = defaultRoots.get(h.symbol);
  if (defaultRoot) {
    deepStrictEqual(defaultRoot.signature, h.signature);
    if (defaultRoot.status === 'permission_reference') ok(permissionNames.has(h.symbol));
    else {
      ok(defaultRoot.status === 'local');
      rule = '011-HOOK-DEFAULT';
    }
  }
  add('hook-entry', compact(h.signature), rule.endsWith('-OPEN') ? 'unresolved' : 'explained', rule);
  for (const signature of dispatch.get(h.symbol) || []) {
    add('hook-virtual-edge', h.symbol + '>' + compact(signature), 'explained', '011-HOOK-EDGE');
  }
}
const damageRoles = {
  'damage-execution': '011-DAMAGE-EXECUTION', 'effect-execution': '011-DAMAGE-EFFECT',
  'health-forecast': '011-DAMAGE-BAR', 'intent-readout': '011-DAMAGE-INTENT', 'card-preview': '011-DAMAGE-PREVIEW',
};
const damageCalls = new Map();
for (const [id, role, token, offset, opcode, caller, target] of
    readTable(new URL('../inspection/health-bar/sites.tsv', import.meta.url))) {
  if (!/^D\d+$/.test(id)) continue;
  ok(Object.hasOwn(damageRoles, role) && /^[0-9a-f]{8}$/.test(token) && /^IL_[0-9a-f]{4}$/.test(offset) && opcode === 'call');
  const member = compact(caller) + '@' + offset.slice(3);
  ok(!damageCalls.has(member));
  damageCalls.set(member, { target, rule: damageRoles[role] });
}
deepStrictEqual(sorted(damageCalls.keys()),
  sorted(sites.hookCallers.filter(call => methodName(call.target) === 'ModifyDamage').map(siteKey)));
for (const s of sites.hookCallers) {
  const member = siteKey(s);
  const status = reviewedPermissionCalls.get(member);
  const defaultCall = defaultCalls.get(member);
  if (defaultCall) {
    deepStrictEqual(defaultCall.target, s.target);
    deepStrictEqual(defaultCall.status === 'permission_reference', Boolean(status));
  }
  if (status) {
    const rule = status === 'explained' ? '011-PERMISSION-CALLER' : '011-PERMISSION-CALLER-OPEN';
    add('hook-callsite', member, status, rule, compact(s.target));
  } else if (defaultCall) {
    const open = defaultCall.status === 'boundary_open';
    add('hook-callsite', member, open ? 'unresolved' : 'explained',
      open ? '011-HOOK-DEFAULT-SIGNAL-OPEN' : '011-HOOK-DEFAULT', compact(s.target));
  } else if (deathCalls.has(member)) {
    const death = deathCalls.get(member);
    deepStrictEqual(death.target, s.target);
    add('hook-callsite', member, death.status, death.rule, compact(s.target));
  } else if (rewardCallers.has(member)) {
    add('hook-callsite', member, 'explained', '011-REWARD-HOOK', compact(s.target));
  } else if (damageCalls.has(member)) {
    const { target, rule } = damageCalls.get(member);
    deepStrictEqual(target, s.target);
    add('hook-callsite', member, 'explained', rule, compact(target));
  } else {
    add('hook-callsite', member, 'unresolved', '011-HOOK-CALL-OPEN', compact(s.target));
  }
}
const selectorRows = readFileSync(new URL('../selectors/members.tsv', import.meta.url), 'utf8')
  .trimEnd().split('\n').map(line => line.split('\t')).filter(([kind]) => kind === 'site');
const selectorSites = new Map(selectorRows.map(([,key,json]) => [key, JSON.parse(json)]));
deepStrictEqual(selectorSites.size, selectorRows.length);
deepStrictEqual(sorted(selectorSites.keys()), sorted(sites.selectors.map(siteKey)));
const reviewedChoices = readTable(new URL('../selectors/choose-one/sites.tsv', import.meta.url));
const choicesBySite = new Map(reviewedChoices.map(([member, canSkip, root, candidates, count, selected, empty, evidence, scope]) => {
  ok(root && candidates && count && selected && empty && evidence, 'incomplete choice rule: ' + member);
  ok(['local_singleplayer', 'multiplayer_only'].includes(scope), 'unknown choice scope: ' + member);
  return ['System.Void Models.' + member, { canSkip, scope }];
}));
deepStrictEqual(choicesBySite.size, reviewedChoices.length);
deepStrictEqual(sorted(choicesBySite.keys()), sorted(sites.selectors
  .filter(site => methodName(site.target) === 'FromChooseACardScreen').map(siteKey)));
const deckSelections = new Map();
for (const [directory, providers, rule] of [
  ['deck-upgrade', ['FromDeckForUpgrade'], '011-SELECT-UPGRADE'],
  ['deck-transform', ['FromDeckForTransformation'], '011-SELECT-TRANSFORM'],
  ['deck-removal', ['FromDeckForRemoval', 'FromDeckGeneric'], '011-SELECT-DECK-REMOVAL'],
]) {
  const table = readTable(new URL(`../selectors/${directory}/sites.tsv`, import.meta.url));
  const external = sites.selectors.filter(site => providers.includes(methodName(site.target))
    && selectorSites.get(siteKey(site)).status !== 'explained-forwarding');
  deepStrictEqual(sorted(table.map(row => row[0])), sorted(external.map(siteKey)));
  for (const [member, method, min, max, manual, cancel, source, candidates, successor, bridge, scope, status] of table) {
    deepStrictEqual(method, methodName(selectorSites.get(member).target));
    deepStrictEqual(scope, 'local_singleplayer');
    ok(source && candidates && successor && bridge && ['explained', 'unresolved'].includes(status)
      && !deckSelections.has(member), 'incomplete or duplicate deck selection rule: ' + member);
    deckSelections.set(member, { min, max, manual, cancel, status, rule });
  }
}
const enchantmentRows = readTable(new URL('../selectors/deck-enchant/calls.tsv', import.meta.url));
deepStrictEqual(sorted(enchantmentRows.map(row => row[0])), sorted(sites.selectors
  .filter(site => methodName(site.target) === 'FromDeckForEnchantment').map(siteKey)));
const enchantmentEffects = new Set();
for (const [member, overload, role, min, max, offer, gate, result] of enchantmentRows) {
  const { status, target } = selectorSites.get(member);
  deepStrictEqual(overload, target.includes('IReadOnlyList') ? 'explicit-list' : target.includes('System.Func') ? 'filtered-player' : 'player');
  deepStrictEqual(role, status === 'explained-forwarding' ? 'forward' : 'effect');
  if (role === 'effect') {
    ok(offer && gate && result && /^\d+$/.test(min) && /^\d+$/.test(max) && +min <= +max);
    enchantmentEffects.add(member);
  }
}
const otherSelectionEffects = new Map();
for (const [directory, providers, rule, includeForward] of [
  ['reward-bundle', ['FromSimpleGridForRewards', 'FromSimpleGrid', 'FromChooseABundleScreen'], '011-SELECT-REWARD-BUNDLE', false],
  ['hand-discard-upgrade', ['FromHandForDiscard', 'FromHandForUpgrade'], '011-SELECT-HAND-SPECIAL', false],
  ['combat-hand', ['FromHand'], '011-SELECT-HAND', false],
  ['combat-pile', ['FromCombatPile'], '011-SELECT-COMBAT-PILE', true],
]) {
  const table = readTable(new URL(`../selectors/${directory}/sites.tsv`, import.meta.url));
  const members = sites.selectors.filter(site => {
    const status = selectorSites.get(siteKey(site)).status;
    return providers.includes(methodName(site.target)) && (status === 'known-parameter-source'
      || includeForward && status === 'explained-forwarding');
  });
  deepStrictEqual(sorted(table.map(row => row[0])), sorted(members.map(siteKey)));
  for (const [member, provider, ...columns] of table) {
    const record = selectorSites.get(member);
    const disposition = columns.pop();
    ok(columns.length === 4 && columns.every(Boolean) && !otherSelectionEffects.has(member), 'incomplete rule: ' + member);
    if (directory !== 'combat-pile') deepStrictEqual(provider, methodName(record.target));
    if (record.status === 'explained-forwarding') {
      deepStrictEqual(disposition, 'explained-forwarding');
      continue;
    }
    let status;
    if (directory === 'reward-bundle' || directory === 'hand-discard-upgrade') {
      const scope = columns.at(-1);
      ok(scope === 'local_singleplayer' || scope === 'test_only' && directory === 'hand-discard-upgrade');
      status = scope === 'test_only' ? 'out_of_scope' : 'explained';
      deepStrictEqual(disposition, status);
    } else {
      ok(disposition === 'explained-single-player' || disposition === 'excluded-multiplayer' && directory === 'combat-pile');
      status = disposition === 'excluded-multiplayer' ? 'out_of_scope' : 'explained';
    }
    otherSelectionEffects.set(member, [status, rule]);
  }
}
const selectorStatuses = {
  'explained-service': ['explained', '011-SELECT-SERVICE'],
  'explained-forwarding': ['explained', '011-SELECT-FORWARD'],
  'out-of-scope-autoslay': ['out_of_scope', '011-SELECT-AUTOSLAY'],
  'out-of-scope-modifier': ['out_of_scope', '011-SELECT-MODIFIER'],
  'known-parameter-source': ['unresolved', '011-SELECT-OPEN'],
};
for (const s of sites.selectors) {
  const key = siteKey(s), target = compact(s.target), record = selectorSites.get(key);
  deepStrictEqual(record.target, target);
  const choice = choicesBySite.get(key);
  if (choice) {
    deepStrictEqual(choice.canSkip, record.inputs.canSkip ?? 'false');
    add('selector-callsite', key, choice.scope === 'multiplayer_only' ? 'out_of_scope' : 'explained',
      '011-SELECT-CHOOSE-ONE', target);
    continue;
  }
  const deck = deckSelections.get(key);
  if (deck) {
    const [prefs] = record.prefs;
    deepStrictEqual([deck.min, deck.max, deck.manual, deck.cancel],
      [prefs.min, prefs.max, prefs.manual === 'ctor' ? String(prefs.min !== prefs.max) : prefs.manual, prefs.cancel]);
    add('selector-callsite', key, deck.status, deck.rule, target);
    continue;
  }
  if (enchantmentEffects.has(key)) {
    add('selector-callsite', key, 'explained', '011-SELECT-DECK-ENCHANT', target);
    continue;
  }
  const [status, rule] = otherSelectionEffects.get(key) ?? selectorStatuses[record.status];
  add('selector-callsite', key, status, rule, target);
}
const pilePreviewCalls = sites.previews.filter(site => methodName(site.target) === 'PreviewCardPileAdd');
const otherPreviewCalls = sites.previews.filter(site => methodName(site.target) !== 'PreviewCardPileAdd');
const [pileIdentity, , ...pileRows] = readFileSync(new URL('../card-previews/pile/sites.tsv', import.meta.url), 'utf8')
  .trimEnd().split('\n');
ok(pileIdentity.endsWith('mvid=' + native.mvid), 'pile preview index is for a different module');
const pileSites = pileRows.map(line => line.split('\t'));
const pileProvenance = readTable(new URL('../card-previews/pile/provenance.tsv', import.meta.url));
const pileScopeByLocation = new Map(pileProvenance.map(([key, scope, subject, condition]) => {
  ok(subject && condition, 'missing pile preview provenance: ' + key);
  return [key, scope];
}));
deepStrictEqual(pileScopeByLocation.size, pileProvenance.length);
deepStrictEqual(sorted(pileScopeByLocation.keys()), sorted(pileSites.map(row => `${row[2]}:${row[3]}`)));
const pileByCaller = new Map(pileSites.map(([, caller, token, offset, opcode, target]) => {
  ok(opcode === 'call', 'unexpected pile preview reference: ' + caller);
  return [`${caller}@${offset}`, { scope: pileScopeByLocation.get(`${token}:${offset}`), target }];
}));
deepStrictEqual(pileByCaller.size, pileSites.length);
deepStrictEqual(sorted(pileByCaller.keys()), sorted(pilePreviewCalls.map(siteKey)));
for (const site of pilePreviewCalls) {
  const key = siteKey(site);
  const { scope, target } = pileByCaller.get(key);
  deepStrictEqual(target, compact(site.target));
  ok(['combat', 'deck', 'deck_after_combat', 'modifier_deck', 'multiplayer_deck'].includes(scope));
  const outside = scope === 'modifier_deck' || scope === 'multiplayer_deck';
  add('preview-callsite', key, outside ? 'out_of_scope' : 'unresolved',
    outside ? '011-PREVIEW-SCOPE-OUT' : '011-PREVIEW-PILE-PARTIAL', target);
}

function directPreviewLabel(site) {
  const owner = shortName(site.owner);
  const name = /\/<([^>]+)>/.exec(site.caller)?.[1];
  if (name) return `${owner}.${name}${name === 'AfflictAndPreview' ? '<T>' : ''}.MoveNext`;
  const method = methodName(site.caller);
  const parameter = site.caller.includes('IReadOnlyList')
    ? `IReadOnlyList<${method === 'Preview' ? 'CardModel' : 'CardPileAddResult'}>`
    : method === 'Preview' ? 'CardModel' : 'CardPileAddResult';
  return `${owner}.${method}(${parameter})`;
}
const directSource = readTable(new URL('../card-previews/direct/preview-sources.tsv', import.meta.url));
const directTargets = new Map(directSource.map(([caller, offset, target, flow, publication]) => {
  ok(flow && publication, 'missing direct preview provenance: ' + caller);
  return [`${caller}@${offset}`, target];
}));
deepStrictEqual(directTargets.size, directSource.length);
const previewLabelKey = site => `${directPreviewLabel(site)}@${site.il.toString(16).padStart(4, '0')}`;
deepStrictEqual(sorted(directTargets.keys()), sorted(otherPreviewCalls.map(previewLabelKey)));
const originalDirectCalls = readFileSync(new URL('../card-previews/direct/native-callers.tsv', import.meta.url), 'utf8')
  .trimEnd().split('\n').map(line => line.split('\t'));
deepStrictEqual(sorted(originalDirectCalls.filter(([target]) => target === 'CardCmd.Preview' || target === 'CardCmd.PreviewInternal')
  .map(row => row.join('\t'))), sorted(otherPreviewCalls.map(site => `CardCmd.${methodName(site.target)}\t${site.caller}`)));
deepStrictEqual(originalDirectCalls.filter(([target]) => target === 'CardCmd.AfflictAndPreview'), [[
  'CardCmd.AfflictAndPreview', 'System.Void MegaCrit.Sts2.Core.Models.Powers.ChainsOfBindingPower/<AfterCardDrawn>d__8::MoveNext()',
]]);
const classifiedDirect = new Map([
  ['DrainPower.OnPlay.MoveNext@014a', ['explained', '011-DISCLOSE-01']],
  ['HiddenGem.OnPlay.MoveNext@0168', ['explained', '011-DISCLOSE-01']],
  ['StoneCracker.AfterRoomEntered.MoveNext@00a9', ['unresolved', '011-PREVIEW-STONE-TIMING']],
  ['WelcomeToWongos.Leave.MoveNext@0069', ['unresolved', '011-WONGO-DOWNGRADE']],
  ['CardCmd.AfflictAndPreview<T>.MoveNext@01ad', ['unreachable', '011-PREVIEW-BOUND-NONE']],
]);
for (const key of classifiedDirect.keys()) ok(directTargets.has(key), 'missing classified direct preview: ' + key);
for (const site of otherPreviewCalls) {
  const method = methodName(site.target);
  const target = method === 'PreviewInternal' ? method : `Preview(${site.target.includes('IReadOnlyList') ? 'list' : 'card'})`;
  const key = previewLabelKey(site);
  deepStrictEqual(directTargets.get(key), target);
  const [status, rule] = classifiedDirect.get(key) ?? ['unresolved', '011-PREVIEW-DIRECT-PARTIAL'];
  add('preview-callsite', siteKey(site), status, rule, compact(site.target));
}
for (const t of native.uiTypes) {
  const found = known.get(t.type);
  add('ui-type', compact(t.fqcn), 'unresolved', found || '011-UI-OPEN');
}
for (const path of pck.sceneNames) {
  const outside = path === 'RiderTestRunner/CiCoreRunner.tscn';
  add('scene-resource', path, outside ? 'out_of_scope' : 'unresolved', outside ? '011-TEST-OUT' : '011-SCENE-OPEN');
}
for (const scene of pck.scenes) {
  ok(pck.sceneNames.includes(scene.path), 'scene missing from PCK directory: ' + scene.path);
  for (const script of scene.scripts) {
    const resource = /\bpath="([^"]+)"/.exec(script);
    ok(resource, 'script resource without path: ' + script);
    add('scene-script', scene.path + '>' + resource[1], 'explained', '011-RESOURCE-BIND');
  }
  ok(Array.isArray(scene.bindings), 'rebuild pck.json with node bindings');
  for (const b of scene.bindings) {
    if (b.kind === 'instance' && b.target.endsWith('.tscn')) ok(pck.sceneNames.includes(b.target.replace(/^res:\/\//, '')), 'instance resource missing from directory');
    add('scene-node-' + b.kind, scene.path + '>' + b.node, 'explained', '011-RESOURCE-BIND', b.target);
  }
  for (const connection of scene.connections) {
    add('scene-signal', scene.path + '>' + connection, 'unresolved', '011-UI-OPEN');
  }
}
add('source', 'object-assembly-MVID', 'explained', '011-IDENTITY', native.mvid);
add('source', 'PCK-directory-SHA256', 'explained', '011-IDENTITY', pck.indexSHA256);

const values = sorted(rows.keys()).map(k => rows.get(k));
if (mode === '--emit') {
  process.stdout.write(values.map(v => v.join('\t')).join('\n') + '\n');
} else if (mode === '--summary') {
  const counts = {};
  for (const [group,,status,rule] of values) {
    counts[group] ??= {};
    counts[group][status] = (counts[group][status] || 0) + 1;
  }
  console.log(JSON.stringify({members: rows.size, groups: counts}, null, 2));
} else {
  const saved = new Map();
  for (const line of readFileSync(lockPath, 'utf8').trimEnd().split('\n')) {
    const [group, member, status, rule, detail = '', ...rest] = line.split('\t');
    ok(group && member && status && rule && !rest.length, 'malformed member: ' + line);
    const key = group + '\t' + member;
    ok(!saved.has(key), 'duplicate checked-in member: ' + key);
    saved.set(key, [group, member, status, rule, detail]);
  }
  const sourceOnly = [...rows.keys()].filter(k => !saved.has(k));
  const ledgerOnly = [...saved.keys()].filter(k => !rows.has(k));
  const changed = [...rows].flatMap(([key,row]) => saved.has(key) && row.join('\t') !== saved.get(key).join('\t') ? [{key, previous:saved.get(key).slice(2), current:row.slice(2)}] : []);
  console.log(JSON.stringify({sourceOnly: sorted(sourceOnly), ledgerOnly: sorted(ledgerOnly), changed}, null, 2));
  if (sourceOnly.length || ledgerOnly.length || changed.length) process.exitCode = 1;
}
