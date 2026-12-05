import { closeSync, openSync } from 'node:fs';
import { readPck } from '../../../pck-reader.mjs';

const [path] = process.argv.slice(2);
if (!path) throw Error('Usage: node projectile-resources.mjs fixed-original.pck');
const files = new Set([
  'scenes/vfx/orbs/dark/vfx_dark_orb_evoke_projectile_handler.tscn',
  'scenes/vfx/orbs/plasma/vfx_plasma_orb_projectile_handler.tscn',
]);
const fd = openSync(path, 'r');
try {
  const { indexSHA256, rows, readMember } = readPck(fd);
  const entries = rows.filter(entry => files.has(entry.path));
  if (indexSHA256 !== '5f3b15c4d01f6574ee4c450053ab29b3f4632f3868b214f321b7fe77dd7bfafe'
      || entries.length !== files.size || entries.some(entry => entry.flags !== 0 || entry.size > 8192)) {
    throw Error('Unexpected projectile resources or native PCK identity');
  }
  console.log('path\tmd5\tbytes\timpact_inner_path');
  for (const entry of entries.sort((a, b) => a.path < b.path ? -1 : 1)) {
    const data = readMember(entry);
    const impact = /^_impactParticlesScenePath\s*=\s*"(vfx\/orbs\/[^"]+)"\s*$/gm;
    const matches = [...data.toString('utf8').matchAll(impact)];
    if (matches.length !== 1) throw Error('Expected one native projectile impact path: ' + entry.path);
    console.log([entry.path, entry.md5, entry.size, matches[0][1]].join('\t'));
  }
} finally {
  closeSync(fd);
}
