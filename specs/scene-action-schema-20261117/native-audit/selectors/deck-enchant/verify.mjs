import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const lines = (url) => readFileSync(new URL(url, import.meta.url), 'utf8').trimEnd().split('\n');
const targets = new Map();
for (const line of lines('../members.tsv')) {
  const [kind, site, json] = line.split('\t');
  if (kind !== 'site') continue;
  const { target, status } = JSON.parse(json);
  if (!target.includes('Commands.CardSelectCmd::FromDeckForEnchantment(')) continue;
  assert(!targets.has(site), site);
  const overload = target.includes('IReadOnlyList') ? 'explicit-list'
    : target.includes('System.Func') ? 'filtered-player' : 'player';
  targets.set(site, { overload, role: status === 'explained-forwarding' ? 'forward' : 'effect' });
}
assert.equal(targets.size, 19);

const counts = { forward: 0, single: 0, multi: 0 };
for (const line of lines('./calls.tsv').slice(1)) {
  const [site, overload, role, min, max, offer, gate, result, unexpected] = line.split('\t');
  assert.deepEqual(targets.get(site), { overload, role }, site);
  targets.delete(site);
  assert(offer && gate && result && unexpected === undefined, site);
  if (role === 'forward') {
    assert(min === '-' && max === '-', site);
    counts.forward++;
  } else {
    assert(/^[0-3]$/.test(min) && /^[1-3]$/.test(max) && +min <= +max, site);
    counts[+max === 1 ? 'single' : 'multi']++;
  }
}
assert.equal(targets.size, 0);
assert.deepEqual(counts, { forward: 2, single: 13, multi: 4 });
console.log('19 exact native call sites: 2 forwarding, 13 single, 4 multi.');
