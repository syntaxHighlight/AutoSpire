import { createHash } from 'node:crypto';
import { closeSync, fstatSync, openSync, readSync } from 'node:fs';

const [path] = process.argv.slice(2);
if (!path) throw Error('Usage: node projectile-resources.mjs fixed-original.pck');
const files = new Set([
  'scenes/vfx/orbs/dark/vfx_dark_orb_evoke_projectile_handler.tscn',
  'scenes/vfx/orbs/plasma/vfx_plasma_orb_projectile_handler.tscn',
]);
const id = (algorithm, bytes) => createHash(algorithm).update(bytes).digest('hex');
const fd = openSync(path, 'r');
try {
  const read = (offset, length) => {
    const buffer = Buffer.alloc(length);
    if (readSync(fd, buffer, 0, length, offset) !== length) throw Error('Short PCK read');
    return buffer;
  };
  const header = read(0, 40);
  const base = Number(header.readBigUInt64LE(24)), index = Number(header.readBigUInt64LE(32));
  const length = fstatSync(fd).size - index;
  if (header.readUInt32LE(0) !== 0x43504447 || header.readUInt32LE(4) !== 3 || header.readUInt32LE(20) & 1
      || length <= 0 || length > 32 * 1024 * 1024) throw Error('Unexpected PCK directory');
  const directory = read(index, length);
  let position = 4;
  const entries = [];
  for (let i = 0; i < directory.readUInt32LE(0); i++) {
    const bytes = directory.readUInt32LE(position);
    const metadata = position + 4 + bytes;
    const name = directory.subarray(position + 4, metadata).toString('utf8').replace(/\0+$/, '').replace(/^res:\/\//, '');
    if (files.has(name)) {
      entries.push({ name, offset: Number(directory.readBigUInt64LE(metadata)), size: Number(directory.readBigUInt64LE(metadata + 8)),
        md5: directory.subarray(metadata + 16, metadata + 32).toString('hex'), flags: directory.readUInt32LE(metadata + 32) });
    }
    position = metadata + 36;
  }
  if (id('sha256', directory.subarray(0, position)) !== '5f3b15c4d01f6574ee4c450053ab29b3f4632f3868b214f321b7fe77dd7bfafe'
      || entries.length !== files.size || entries.some(entry => entry.flags !== 0 || entry.size > 8192)) {
    throw Error('Unexpected projectile resources or native PCK identity');
  }
  console.log('path\tmd5\tbytes\timpact_inner_path');
  for (const entry of entries.sort((a, b) => a.name < b.name ? -1 : 1)) {
    const data = read(base + entry.offset, entry.size);
    if (id('md5', data) !== entry.md5) throw Error('Native projectile checksum mismatch');
    const impact = /^_impactParticlesScenePath\s*=\s*"(vfx\/orbs\/[^"]+)"\s*$/gm;
    const matches = [...data.toString('utf8').matchAll(impact)];
    if (matches.length !== 1) throw Error('Expected one native projectile impact path: ' + entry.name);
    console.log([entry.name, entry.md5, entry.size, matches[0][1]].join('\t'));
  }
} finally {
  closeSync(fd);
}
