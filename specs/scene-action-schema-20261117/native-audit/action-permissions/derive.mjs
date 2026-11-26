import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

// Permission is decided at input. Guarded outcomes decide immediate
// execution success. Windows determine whether control is offered.
const roots = {
  permission: [
    'ShouldPlay', 'ShouldAllowTargeting', 'ShouldAllowHitting',
    'ModifyEnergyCostInCombat', 'ModifyStarCost', 'ShouldPayExcessEnergyCostWithStars', 'ModifyKeywordsInCombat',
    'ShouldAllowFreeTravel', 'ShouldProceedToNextMapPoint',
    'ShouldAllowMerchantCardRemoval', 'ModifyMerchantPrice',
    'ShouldDisableRemainingRestSiteOptions', 'ModifyRestSiteOptions',
    'ShouldAllowSelectingMoreCardRewards', 'ModifyCardRewardAlternatives',
  ],
  'guarded-outcome': ['ShouldProcurePotion', 'ShouldAddToDeck', 'ShouldRefillMerchantEntry'],
  window: ['ShouldGenerateTreasure', 'ShouldStopCombatFromEnding', 'ShouldTakeExtraTurn'],
};

const selected = new Map(Object.entries(roots).flatMap(([group, names]) => names.map(name => [name, group])));
const includeOutside = process.argv.includes('--all');
const ledger = readFileSync(new URL('../rule-ledger/members.tsv', import.meta.url), 'utf8').trimEnd().split('\n')
  .map(line => line.split('\t'));
const hookName = signature => signature?.match(/\bHooks\.Hook::([\w]+)\(/)?.[1];
const entries = ledger.filter(row => row[0] === 'hook-entry');
const overrides = ledger.filter(row => row[0] === 'model-override');
assert.equal(entries.length, 148);
assert.equal(overrides.length, 949);
assert.equal(selected.size, Object.values(roots).flat().length);
for (const name of selected.keys()) assert.ok(entries.some(row => hookName(row[1]) === name), name);
function memberships(row) {
  return row[4].split('=')[1].split(',').filter(Boolean);
}
const out = [];
function add(kind, bucket, hook, member, link = '', ledgerStatus = '') {
  out.push([kind, bucket, hook, member, link, ledgerStatus].join('\t'));
}
for (const row of entries) {
  const name = hookName(row[1]);
  assert.ok(name, row[1]);
  const bucket = selected.get(name);
  if (bucket || includeOutside) add('hook-entry', bucket ?? 'outside-this-review', name, row[1]);
}
for (const row of ledger) {
  if (row[0] === 'hook-callsite') {
    const name = hookName(row[4]);
    if (selected.has(name)) add(row[0], selected.get(name), name, row[1], row[4], row[2]);
  } else if (row[0] === 'hook-virtual-edge') {
    const [name, signature] = row[1].split('>');
    if (selected.has(name)) add(row[0], selected.get(name), name, signature, '', row[2]);
  } else if (row[0] === 'model-override') {
    const hooks = memberships(row).filter(name => selected.has(name));
    if (hooks.length === 0 && includeOutside) add(row[0], 'outside-this-review', '', row[1], row[4], row[2]);
    for (const name of hooks) add(row[0], selected.get(name), name, row[1], row[4], row[2]);
  }
}
assert.equal(new Set(out).size, out.length);
console.log('kind\tcategory\thook\tmember\tlink\tupstream_status');
console.log(out.sort().join('\n'));
