import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const [nativePath, sitesPath, fork] = process.argv.slice(2);
if (!nativePath || !sitesPath || !fork) {
  throw Error('Usage: node verify.mjs <materialized.json> <sites.tsv> <fork>');
}
const native = JSON.parse(readFileSync(nativePath, 'utf8'));
const fields = readFileSync(new URL('fields.tsv', import.meta.url), 'utf8')
  .trimEnd().split('\n').slice(1).map(row => row.split('\t'));
const sites = readFileSync(sitesPath, 'utf8').trimEnd().split('\n').slice(2).map(row => row.split('\t'));
const locales = [
  ['eng', 'b1a28215670efc6d427f198a0ef4e58df248c37e9c2893fc3ed9cf3c15cc8f5b'],
  ['zhs', '059f3b410e11296b6998532d78049b20e8b0027c68e80f41bb20bcd7ee691b3c'],
].map(([locale, expected]) => {
  const bytes = readFileSync(join(fork, 'localization_' + locale, 'powers.json'));
  assert.equal(createHash('sha256').update(bytes).digest('hex'), expected);
  return JSON.parse(bytes);
});
const typeById = new Map(native.map(power => [power.id, power.type]));
assert.equal(typeById.size, native.length);
assert.equal(native.length, 283);
assert.equal(native.filter(power => power.fields.length).length, 37);
assert.equal(fields.length, 43);
assert.deepEqual(native.flatMap(power => power.fields.map(field => [power.id, field.name].join('\t'))).sort(),
  fields.map(row => row.slice(0, 2).join('\t')).sort(), 'PowerModel materialization and the audit ledger disagree');
const declarations = sites.filter(([kind]) => kind === 'declaration').map(([, type]) => type);
assert.deepEqual(declarations.sort(), fields.map(([id]) => typeById.get(id)).sort(),
  'PowerModel declarations and the audit ledger disagree');
assert.equal(sites.filter(([kind]) => kind === 'value-write').length, 30);
const external = sites.filter(([kind]) => kind === 'external-value-write-candidate');
assert.equal(external.length, 1);
assert.match(external[0][1], /\.Cards\.Monologue$/);
const externalAccess = sites.filter(([kind]) => kind === 'external-power-var-access');
assert.equal(externalAccess.length, 1);
assert.equal(externalAccess[0][2], external[0][2], 'Unexpected cross-type consumer of power variables');
for (const [id, name, source, condition] of fields) {
  const entry = id.slice('POWER.'.length);
  const field = text => text.includes('{' + name + '}') || text.includes('{' + name + ':')
    || text.includes('{' + name + '.');
  for (const table of locales) {
    const smart = table[entry + '.smartDescription'];
    assert.equal(typeof smart, 'string', entry);
    if (source === 'remote') {
      assert.equal(field(smart), false, entry);
      assert.equal(field(table[entry + '.remoteDescription']), true, entry);
    }
    if (source === 'main' && !condition.startsWith('literal_')) assert.equal(field(smart), true, entry);
    if (source === 'withhold' && condition !== 'selector_only') assert.equal(field(smart), false, entry);
  }
  if (source === 'badge' || source === 'extra') {
    const member = source === 'badge' ? 'get_DisplayAmount' : 'get_ExtraHoverTips';
    assert.ok(sites.some(([kind, owner, caller]) => kind === 'tooltip-getter'
      && owner === typeById.get(id) && caller.includes('::' + member + '()')), entry);
  }
}
console.log('283 PowerModel instances, 37 non-empty, 43 fields, 30 native writes and 1 external write site');
