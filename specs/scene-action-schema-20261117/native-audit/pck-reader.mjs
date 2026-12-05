import { createHash } from 'node:crypto';
import { fstatSync, readSync } from 'node:fs';

export function verifyMember(entry, bytes) {
  const md5 = createHash('md5').update(bytes).digest('hex');
  if (md5 !== entry.md5) throw Error('PCK payload checksum failed ' + entry.path);
}

export function readPck(fd, maxDirectoryBytes = 32 * 1024 * 1024) {
  const size = fstatSync(fd).size;
  function read(at, length) {
    const bytes = Buffer.alloc(length);
    if (readSync(fd, bytes, 0, length, at) !== length) throw Error('Short PCK read');
    return bytes;
  }

  const header = read(0, 40);
  const version = header.readUInt32LE(4);
  if (header.readUInt32LE(0) !== 0x43504447 || version !== 3 || header.readUInt32LE(20) & 1) {
    throw Error('Unexpected PCK format');
  }
  const base = Number(header.readBigUInt64LE(24));
  const dir = Number(header.readBigUInt64LE(32));
  const tail = size - dir;
  if (dir < header.length || tail < 4 || tail > maxDirectoryBytes) {
    throw Error('Unexpected PCK directory bounds');
  }
  const directory = read(dir, tail);
  const count = directory.readUInt32LE(0);
  const rows = [];
  let cursor = 4;
  for (let i = 0; i < count; i++) {
    const fields = cursor + 4 + directory.readUInt32LE(cursor);
    const path = directory.toString('utf8', cursor + 4, fields).replace(/\0+$/, '').replace(/^res:\/\//, '');
    rows.push({
      path,
      offset: Number(directory.readBigUInt64LE(fields)),
      size: Number(directory.readBigUInt64LE(fields + 8)),
      md5: directory.subarray(fields + 16, fields + 32).toString('hex'),
      flags: directory.readUInt32LE(fields + 32),
    });
    cursor = fields + 36;
  }
  // The fixed-build digest covers the parsed index and excludes any trailing bytes.
  const indexSHA256 = createHash('sha256').update(directory.subarray(0, cursor)).digest('hex');

  // The directory MD5 covers the entire member. Callers verify prefixes separately.
  function readMember(entry, count = entry.size) {
    if (entry.flags !== 0) throw Error('Unsupported PCK member flags ' + entry.path);
    const at = base + entry.offset;
    if (!Number.isSafeInteger(count) || count < 0 || count > entry.size ||
        at < header.length || entry.size > size - at) {
      throw Error('Unexpected PCK member bounds ' + entry.path);
    }
    const bytes = read(at, count);
    if (count === entry.size) verifyMember(entry, bytes);
    return bytes;
  }

  return { version, size, base, dir, directoryBytes: cursor, indexSHA256, count, rows, readMember };
}
