import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { closeSync, openSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { readPck, verifyMember } from '../../../../pck-reader.mjs';

const [gamePck, mode = '--check'] = process.argv.slice(2);
assert(gamePck && ['--check', '--emit'].includes(mode), 'Usage: node verify.mjs game.pck [--check|--emit]');
const here = new URL('./', import.meta.url);
const table = file => readFileSync(new URL(file, here), 'utf8').trimEnd().split('\n').slice(1).map(line => line.split('\t'));
const hash = (algorithm, bytes) => createHash(algorithm).update(bytes).digest('hex');
const key = path => path.replace(/^res:\/\//, '');
const field = (line, name) => new RegExp('(?:^|\\s)' + name + '="([^"]+)"').exec(line)?.[1];
const reviewClasses = new Set(['interactive_review_candidate', 'widget_shell_candidate']);
const candidates = new Map(table('../paths.tsv').filter(([, category, source]) => reviewClasses.has(category) && source === 'unresolved'));
assert.equal(candidates.size, 47);
const resources = table('resources.tsv');
const routes = new Set(['scenes/merchant/merchant_relic.tscn', 'scenes/ui/vertical_popup.tscn']);
const selected = new Set([...candidates.keys(), ...routes]);

function bindings(parent, body) {
  const declared = new Map();
  const used = new Set();
  const rows = [];
  let node = null;
  function bind(id, kind) {
    const target = declared.get(id);
    if (!target) return;
    used.add(id);
    rows.push([target, parent, kind, node]);
  }
  for (const line of body.split('\n')) {
    if (line.startsWith('[')) node = null;
    if (line.startsWith('[ext_resource ') && field(line, 'type') === 'PackedScene') {
      const path = field(line, 'path');
      const id = field(line, 'id');
      if (path && id && selected.has(key(path))) declared.set(id, key(path));
    } else if (line.startsWith('[node ')) {
      const parentNode = field(line, 'parent');
      const name = field(line, 'name');
      node = parentNode === undefined ? '.' : parentNode === '.' ? name : `${parentNode}/${name}`;
      const match = /\binstance=ExtResource\("([^"]+)"\)/.exec(line);
      if (match) bind(match[1], 'instance');
    } else if (node !== null) {
      const match = /^(\w+)\s*=\s*ExtResource\("([^"]+)"\)\s*$/.exec(line);
      if (match) bind(match[2], `property:${match[1]}`);
    }
  }
  for (const [id, target] of declared) if (!used.has(id)) rows.push([target, parent, 'declaration', '-']);
  return rows;
}

const pck = openSync(gamePck, 'r');
try {
  const { indexSHA256, rows: entries, readMember } = readPck(pck);
  assert.equal(indexSHA256, '5f3b15c4d01f6574ee4c450053ab29b3f4632f3868b214f321b7fe77dd7bfafe');
  const files = new Map(entries.map(entry => [entry.path, entry]));
  for (const path of candidates.keys()) assert(files.has(path), `Missing candidate ${path}`);
  assert.equal(new Set(resources.map(([path]) => path)).size, resources.length, 'Unique resource reads');
  const total = resources.reduce((sum, [, , length]) => sum + Number(length), 0);
  assert(total <= 320 * 1024, 'Total fixed resource budget');
  const cache = process.env.AUTOSPIRE_INTERACTION_RESOURCE_CACHE;
  const rows = resources.flatMap(([path, kind, readBytes, entryBytes, md5, sha256]) => {
    const entry = files.get(path);
    assert(entry && entry.flags === 0 && entry.size === Number(entryBytes) && entry.md5 === md5, path);
    const count = Number(readBytes);
    assert(count > 0 && (kind === 'prefix' ? count < entry.size && count <= 12288 : count === entry.size), path);
    const payload = cache ? readFileSync(join(cache, path)) : readMember(entry, count);
    assert.equal(payload.length, count, path);
    assert.equal(hash('sha256', payload), sha256, path);
    if (cache && count === entry.size) verifyMember(entry, payload);
    return bindings(path, payload.toString('utf8'));
  }).map(row => row.join('\t')).sort();
  const report = 'target\tparent\tbinding\tnode\n' + rows.join('\n') + '\n';
  if (mode === '--emit') process.stdout.write(report);
  else {
    assert.equal(report, readFileSync(new URL('bindings.tsv', here), 'utf8'), 'Exact scene binding table');
    const reviewed = table('members.tsv');
    assert.deepEqual(new Map(reviewed.map(([path, category]) => [path, category])), candidates, 'Exact candidate membership');
    assert.equal(reviewed.length, candidates.size);
    const direct = new Set(rows.map(row => row.split('\t')).filter(([, , binding]) => binding !== 'declaration').map(([target]) => target));
    const declarations = new Set(rows.map(row => row.split('\t')).filter(([, , binding]) => binding === 'declaration').map(([target]) => target));
    for (const [candidate, , status] of reviewed) {
      const proof = direct.has(candidate) ? 'bound' : declarations.has(candidate) ? 'declared' : 'open';
      assert.equal(status, proof, candidate);
    }
    console.log(`${candidates.size} candidates, ${rows.length} resource evidence rows, ${total} identified bytes`);
  }
} finally {
  closeSync(pck);
}
