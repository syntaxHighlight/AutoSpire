import assert from 'node:assert/strict';
import { closeSync, openSync } from 'node:fs';
import { readPck } from '../../pck-reader.mjs';

const [pack] = process.argv.slice(2);
if (!pack) throw Error('Usage: node layout.mjs <fixed-game.pck>');

const paths = [
  'scenes/encounters/kaiser_crab_boss.tscn',
  'scenes/creature_visuals/crusher.tscn',
  'scenes/creature_visuals/rocket.tscn',
];

function readLayout(fd) {
  const { indexSHA256, rows, readMember } = readPck(fd);
  assert.equal(indexSHA256, '5f3b15c4d01f6574ee4c450053ab29b3f4632f3868b214f321b7fe77dd7bfafe');
  const selected = new Map();
  for (const entry of rows) {
    if (!paths.includes(entry.path)) continue;
    assert.ok(!selected.has(entry.path), 'Duplicate selected scene');
    selected.set(entry.path, entry);
  }
  const scenes = paths.map(path => {
    const entry = selected.get(path);
    return { path, size: entry.size, md5: entry.md5, body: readMember(entry).toString('utf8') };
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
