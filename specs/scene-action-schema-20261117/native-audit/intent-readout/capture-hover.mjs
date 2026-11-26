import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

const [runtime, assembly, output] = process.argv.slice(2);
assert.ok(runtime && assembly && output, 'Usage: node capture-hover.mjs <dotnet> <headless DLL> <output directory>');
const engine = fileURLToPath(new URL('../../../../vendor/sts2-cli/', import.meta.url));
mkdirSync(output, { recursive: true });

async function capture(language) {
  const child = spawn(resolve(runtime), [resolve(assembly)], {
    cwd: engine,
    stdio: ['pipe', 'pipe', 'inherit'],
    env: { ...process.env, STS2_LIB: join(engine, 'lib') },
  });
  const done = once(child, 'exit');
  const lines = createInterface({ input: child.stdout, crlfDelay: Infinity });
  const stream = lines[Symbol.asyncIterator]();
  async function receive(command) {
    if (command) child.stdin.write(JSON.stringify(command) + '\n');
    for (;;) {
      const line = await stream.next();
      assert.ok(!line.done, 'CLI closed before replying to ' + JSON.stringify(command));
      if (line.value.startsWith('{')) return JSON.parse(line.value);
    }
  }
  async function combat(command) {
    const frame = await receive(command);
    assert.equal(frame.decision, 'combat_play', JSON.stringify(command));
    return frame;
  }
  function intents(frame, enemy) {
    const row = frame.autospire.enemies.find(({ kind }) => kind === 'MONSTER.' + enemy);
    assert.ok(row, enemy);
    const mirror = row.intents.map(({ hover_tip, ...intent }) => intent);
    assert.deepEqual(frame.enemies[row.index].intents, mirror);
    for (const intent of row.intents) {
      assert.equal(intent.hover_tip?.state, 'visible', intent.type);
      assert.ok(intent.hover_tip.title);
      assert.ok(intent.hover_tip.description);
    }
    return row.intents;
  }
  const enter = (encounter) => combat({ cmd: 'enter_room', type: 'combat', encounter });
  const endTurn = () => combat({ cmd: 'action', action: 'end_turn' });

  try {
    assert.equal((await receive()).type, 'ready');
    const { runtime_identity: identity } = await receive({ cmd: 'autospire_runtime_identity' });
    assert.equal((await receive({ cmd: 'start_run', character: 'Ironclad', seed: 'intent-readout', lang: language })).type, 'decision');

    const shr = await enter('SHRINKER_BEETLE_WEAK');
    const [debuff] = intents(shr, 'SHRINKER_BEETLE');
    assert.equal(debuff.type, 'Debuff');
    assert.equal(debuff.hover_tip.title, language === 'en' ? 'Strategic' : '策略');
    assert.ok(!/powerful|强大的/.test(debuff.hover_tip.description));

    const merc = await enter('GREMLIN_MERC_NORMAL');
    const [multi] = intents(merc, 'GREMLIN_MERC');
    assert.equal(multi.damage, 7);
    assert.equal(multi.hits, 2);
    assert.match(multi.hover_tip.description, /\[blue\]7\[\/blue\].*\[blue\]2\[\/blue\]/);
    assert.deepEqual(intents(await combat({ cmd: 'get_state' }), 'GREMLIN_MERC'), [multi]);

    await enter('MECHA_KNIGHT_ELITE');
    const knight = await endTurn();
    const dual = intents(knight, 'MECHA_KNIGHT');
    assert.deepEqual(dual.map(({ type }) => type), ['Attack', 'StatusCard']);
    assert.equal(dual[1].card_count, 4);
    assert.match(dual[1].hover_tip.description, /\[blue\]4\[\/blue\]/);

    const fog = await enter('LIVING_FOG_NORMAL');
    const [single] = intents(fog, 'LIVING_FOG');
    assert.equal(single.type, 'Attack');
    assert.match(single.hover_tip.description, /\[blue\]8\[\/blue\]/);
    assert.ok(!/times|次/.test(single.hover_tip.description));
    await endTurn();
    const gas = await endTurn();
    const [death] = intents(gas, 'GAS_BOMB');
    assert.equal(death.type, 'DeathBlow');
    assert.equal(death.hover_tip.title, language === 'en' ? 'Death Blow' : '濒死一击');
    assert.match(death.hover_tip.description, /\[blue\]8\[\/blue\]/);

    writeFileSync(join(output, language + '.json'), JSON.stringify({ identity, shr, merc, knight, fog, gas }));
    child.stdin.end();
    assert.equal((await done)[0], 0);
  } finally {
    lines.close();
    if (child.exitCode == null && child.signalCode == null) child.kill();
  }
}

await capture('en');
await capture('zh');
