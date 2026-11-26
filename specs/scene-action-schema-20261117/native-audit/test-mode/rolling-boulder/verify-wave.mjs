import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const file = new URL('./normal-wave.jsonl', import.meta.url);
const rows = readFileSync(file, 'utf8').trimEnd().split('\n').map(line => JSON.parse(line));
const stages = [
  'loaded', 'startup', 'start_wave', 'vfx_node', 'hit', 'hp', 'block',
  'hit', 'block', 'vfx_finished', 'finished_wave',
];
assert.deepEqual(rows.map(row => row.stage), stages);

const [, startup, start, , crusherHit, crusherHp, rocketGain, rocketHit, rocketSpend, vfxFinished, end] = rows;
assert.deepEqual(startup.data, {
  test_mode: false,
  user: '<isolated-home>/Library/Application Support/SlayTheSpire2',
  display: 'headless',
});
assert.equal(start.data.fast_mode, 'Normal');
assert.equal(start.data.value, 1);
assert.deepEqual(start.data.enemies.map(enemy => [enemy.id, enemy.hp, enemy.block, enemy.rage]),
  [['CRUSHER', 1, 0, 1], ['ROCKET', 1, 0, 1]]);
const [left, right] = start.data.nodes.map(node => node.x - node.bounds / 2);
assert.equal(right - left, 1303);

assert.equal(crusherHit.data.target, 'CRUSHER');
assert.deepEqual([crusherHp.data.target, crusherHp.data.previous, crusherHp.data.current], ['CRUSHER', 1, 0]);
assert.deepEqual([rocketGain.data.target, rocketGain.data.previous, rocketGain.data.current], ['ROCKET', 0, 99]);
assert.equal(rocketGain.data.enemies.find(enemy => enemy.id === 'ROCKET').strength, 6);
assert.equal(rocketHit.data.target, 'ROCKET');
assert.equal(rocketHit.data.enemies.find(enemy => enemy.id === 'ROCKET').block, 99);
assert.deepEqual([rocketSpend.data.target, rocketSpend.data.previous, rocketSpend.data.current], ['ROCKET', 99, 98]);
assert.ok(crusherHit.frame === crusherHp.frame && crusherHp.frame < rocketGain.frame
  && rocketGain.frame < rocketHit.frame && rocketHit.frame === rocketSpend.frame
  && rocketSpend.frame < vfxFinished.frame && vfxFinished.frame === end.frame);
assert.ok(rows.every((row, index) => index === 0 || row.ms >= rows[index - 1].ms));

assert.equal(end.data.amount, 6);
assert.deepEqual(vfxFinished.data, end.data.enemies);
assert.deepEqual(end.data.enemies.map(enemy => [enemy.id, enemy.hp, enemy.block, enemy.strength]),
  [['CRUSHER', 0, 0, null], ['ROCKET', 1, 98, 6]]);

console.log(JSON.stringify({
  hit_gap_ms: Number((rocketHit.ms - crusherHit.ms).toFixed(2)),
  block_before_second_hit_ms: Number((rocketHit.ms - rocketGain.ms).toFixed(2)),
  threshold_gap: right - left,
}));
