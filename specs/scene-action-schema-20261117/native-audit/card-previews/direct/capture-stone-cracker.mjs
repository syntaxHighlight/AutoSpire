import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

const [runtime, assembly, output] = process.argv.slice(2);
assert.ok(runtime && assembly && output, 'Usage: node capture-stone-cracker.mjs <dotnet> <headless DLL> <output JSON file>');
const engine = fileURLToPath(new URL('../../../../../vendor/sts2-cli/', import.meta.url));
const action = (name, args) => ({ cmd: 'action', action: name, args });
const phase = (frame) => frame.autospire?.state?.decision;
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
    if (!line.value.startsWith('{')) continue;
    const result = JSON.parse(line.value);
    assert.notEqual(result.type, 'error', JSON.stringify(result));
    return result;
  }
}

try {
  assert.equal((await receive()).type, 'ready');
  const { runtime_identity: identity } = await receive({ cmd: 'autospire_runtime_identity' });
  assert.equal(phase(await receive({
    cmd: 'start_run', character: 'Ironclad', seed: 'whisper-native-call-0', lang: 'en',
  })), 'event_choice');
  const map = await receive(action('choose_option', { option_index: 1 }));
  assert.equal(phase(map), 'map_select');
  const before = await receive({
    cmd: 'set_player',
    relics: ['STONE_CRACKER', 'WHISPERING_EARRING'],
    potions: [],
    deck: Array(5).fill('DEFEND_IRONCLAD'),
  });
  assert.equal(phase(before), 'map_select');
  assert.equal(before.disclosures, undefined);
  const command = before.autospire.legal_actions.find(({ command }) => command.action === 'select_map_node'
    && command.args.col === 1 && command.args.row === 1)?.command;
  assert.ok(command);
  const after = await receive(command);
  assert.equal(phase(after), 'combat_play');
  assert.equal(after.round, 1);
  // This checks the live receipt after the unverified Stone source was removed.
  assert.equal(after.disclosures.scope, 'whispering_earring_talk_v1');
  assert.equal(after.disclosures.loc_key, 'WHISPERING_EARRING.approval');
  assert.equal(after.disclosures.cards, undefined);
  assert.equal(after.disclosures.batches, undefined);
  const cached = await receive({ cmd: 'get_state' });
  assert.equal(cached.disclosures, undefined);
  assert.deepEqual(cached.autospire, after.autospire);
  writeFileSync(output, JSON.stringify({ identity, before, command, after, cached }));
  child.stdin.end();
  assert.equal((await done)[0], 0);
} finally {
  lines.close();
  if (child.exitCode == null && child.signalCode == null) child.kill();
}
