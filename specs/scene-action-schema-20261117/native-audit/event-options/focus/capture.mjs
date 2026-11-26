import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

const [runtime, assembly, output] = process.argv.slice(2);
assert.ok(runtime && assembly && output, 'Usage: node capture.mjs <dotnet> <headless dll> <output directory>');
const root = fileURLToPath(new URL('../../../../../', import.meta.url));
const engine = join(root, 'vendor', 'sts2-cli');
mkdirSync(output, { recursive: true });

async function capture(language, gold) {
  const child = spawn(resolve(runtime), [resolve(assembly)], {
    cwd: engine,
    env: { ...process.env, STS2_LIB: join(engine, 'lib') },
    stdio: ['pipe', 'pipe', 'inherit'],
  });
  const done = once(child, 'exit');
  const lines = createInterface({ input: child.stdout, crlfDelay: Infinity });
  const stream = lines[Symbol.asyncIterator]();
  async function receive(command) {
    if (command) child.stdin.write(JSON.stringify(command) + '\n');
    while (true) {
      const line = await stream.next();
      assert.ok(!line.done, 'CLI closed before replying to ' + JSON.stringify(command));
      if (line.value.startsWith('{')) return JSON.parse(line.value);
    }
  }
  async function event(id) {
    const frame = await receive({ cmd: 'enter_room', type: 'event', event: id });
    assert.equal(frame.decision, 'event_choice', id);
    return frame;
  }
  async function chooseFirst() {
    const frame = await receive({ cmd: 'action', action: 'choose_option', args: { option_index: 0 } });
    assert.equal(frame.decision, 'event_choice');
    return frame;
  }
  try {
    assert.equal((await receive()).type, 'ready');
    const { runtime_identity: identity } = await receive({ cmd: 'autospire_runtime_identity' });
    assert.equal((await receive({ cmd: 'start_run', character: 'Ironclad', seed: 'event-hover-native',
      lang: language })).type, 'decision');
    assert.equal((await receive({ cmd: 'set_player',
      potions: ['FIRE_POTION', 'FRUIT_JUICE'], gold })).type, 'decision');
    const future = await event('THE_FUTURE_OF_POTIONS');
    const futureCached = await receive({ cmd: 'get_state' });
    assert.deepEqual(future, futureCached);
    const wongo = await event('WELCOME_TO_WONGOS');
    const bug = await event('BUGSLAYER');
    const tinker = await event('TINKER_TIME');
    const types = await chooseFirst();
    const rider = await chooseFirst();
    const bridge = await event('SLIPPERY_BRIDGE');
    const cheese = await event('ROOM_FULL_OF_CHEESE');
    const locked = await event('STONE_OF_ALL_TIME');
    writeFileSync(join(output, language + '.json'),
      JSON.stringify({ identity, future, futureCached, wongo, bug, tinker, types, rider, bridge, cheese, locked }));
    child.stdin.end();
    assert.equal((await done)[0], 0, 'CLI process did not close cleanly');
  } finally {
    lines.close();
    if (child.exitCode == null && child.signalCode == null) child.kill();
  }
}

await capture('en', 250);
await capture('zh', 150);
