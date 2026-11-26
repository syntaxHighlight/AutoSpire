import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { closeSync, fstatSync, openSync, readSync } from 'node:fs';

const [pack] = process.argv.slice(2);
if (!pack) throw Error('Usage: node layout.mjs <fixed-game.pck>');

const paths = [
  'scenes/encounters/kaiser_crab_boss.tscn',
  'scenes/creature_visuals/crusher.tscn',
  'scenes/creature_visuals/rocket.tscn',
];
const digest = (algorithm, bytes) => createHash(algorithm).update(bytes).digest('hex');

function readLayout(fd) {
  const read = (offset, size) => {
    const bytes = Buffer.alloc(size);
    assert.equal(readSync(fd, bytes, 0, size, offset), size, 'Short PCK read');
    return bytes;
  };
  const header = read(0, 40);
  assert.equal(header.readUInt32LE(0), 0x43504447);
  assert.equal(header.readUInt32LE(4), 3);
  assert.equal(header.readUInt32LE(20) & 1, 0);
  const fileBase = Number(header.readBigUInt64LE(24));
  const directory = Number(header.readBigUInt64LE(32));
  const tail = fstatSync(fd).size - directory;
  assert.ok(tail > 4 && tail <= 32 * 1024 * 1024);
  const index = read(directory, tail);
  const rows = new Map();
  let cursor = 4;
  for (let i = 0; i < index.readUInt32LE(0); i++) {
    const length = index.readUInt32LE(cursor);
    const fields = cursor + 4 + length;
    const path = index.toString('utf8', cursor + 4, fields).replace(/\0+$/, '').replace(/^res:\/\//, '');
    if (paths.includes(path)) {
      assert.ok(!rows.has(path), 'Duplicate selected scene');
      rows.set(path, {
        offset: Number(index.readBigUInt64LE(fields)),
        size: Number(index.readBigUInt64LE(fields + 8)),
        md5: index.subarray(fields + 16, fields + 32).toString('hex'),
        flags: index.readUInt32LE(fields + 32),
      });
    }
    cursor = fields + 36;
  }
  assert.equal(digest('sha256', index.subarray(0, cursor)),
    '5f3b15c4d01f6574ee4c450053ab29b3f4632f3868b214f321b7fe77dd7bfafe');
  const scenes = paths.map(path => {
    const { offset, size, md5, flags } = rows.get(path);
    assert.equal(flags, 0, path);
    const bytes = read(fileBase + offset, size);
    assert.equal(digest('md5', bytes), md5, path);
    return { path, size, md5, body: bytes.toString('utf8') };
  });
  const [encounter, crusher, rocket] = scenes;
  const xAndY = slot => {
    const node = encounter.body.split('\n\n').find(section => section.startsWith(`[node name="${slot}" type="Marker2D" parent="."]`));
    const position = /^position = Vector2\((-?\d+), (-?\d+)\)$/m.exec(node ?? '');
    assert.ok(position, slot);
    return position.slice(1).map(Number);
  };
  const width = body => {
    const node = body.split('\n\n').find(section => section.startsWith('[node name="Bounds" type="Control" parent="."]'));
    assert.ok(node);
    assert.match(node, /^anchors_preset = 0$/m);
    const left = /^offset_left = (-?\d+(?:\.\d+)?)$/m.exec(node);
    const right = /^offset_right = (-?\d+(?:\.\d+)?)$/m.exec(node);
    assert.ok(left && right);
    return Number(right[1]) - Number(left[1]);
  };
  const claws = {
    crusher: { marker: xAndY('crusher'), boundsWidth: width(crusher.body) },
    rocket: { marker: xAndY('rocket'), boundsWidth: width(rocket.body) },
  };
  console.log(JSON.stringify({ scenes: scenes.map(({ path, size, md5 }) => ({ path, size, md5 })), claws }, null, 2));
}

const fd = openSync(pack, 'r');
try {
  readLayout(fd);
} finally {
  closeSync(fd);
}
