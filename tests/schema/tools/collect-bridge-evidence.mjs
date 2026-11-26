// Capture bounded public-CLI decisions, timing and receipts in a single invocation.
// node tests/schema/tools/collect-bridge-evidence.mjs <fork> <dotnet> <new.jsonl>
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { closeSync, openSync, readFileSync, writeSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { cliRuntimeHashes } from '../../../src/schema/cli-catalog.mjs';
import { cliObservationSchema, readCliAdvance, readCliDecision } from '../../../src/schema/cli-publication.mjs';

const [forkPath, runtimePath, output] = process.argv.slice(2);
if (!forkPath || !runtimePath || !output) {
  throw new Error('Expected fork path, dotnet path and new capture path');
}
const fork = resolve(forkPath);
const assembly = join(fork, 'src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll');
const fd = openSync(output, 'wx');
const write = data => writeSync(fd, JSON.stringify(data) + '\n');
const sha256 = file => createHash('sha256').update(readFileSync(file)).digest('hex');
const seed = 'ADVANCE-PROBE';
const crystalCache = process.env.AUTOSPIRE_CRYSTAL_APPEARANCE ? resolve(process.env.AUTOSPIRE_CRYSTAL_APPEARANCE) : '';
const proc = spawn(resolve(runtimePath), [assembly], { cwd: fork, env: {
  ...process.env, STS2_LIB: join(fork,'lib'), AUTOSPIRE_CRYSTAL_APPEARANCE: crystalCache },
  stdio: ['pipe','pipe','ignore'] });
const lines = createInterface({input: proc.stdout, crlfDelay: Infinity})[Symbol.asyncIterator]();
let current;

async function response() {
  const {value,done} = await lines.next();
  if (done) throw new Error('Engine closed before publishing its response');
  return {frame: JSON.parse(value), bytes: Buffer.byteLength(value) + 1};
}
async function send(command, label) {
  const request = JSON.stringify(command) + '\n';
  const start = performance.now();
  proc.stdin.write(request);
  const result = await response();
  const record = {label, command, elapsed_ms: performance.now() - start, request_bytes: Buffer.byteLength(request), ...result};
  let receipt;
  try {
    if (result.frame.type === 'decision') current = readCliDecision(result.frame);
    if (result.frame.type === 'advance_result') {
      receipt = readCliAdvance(current, result.frame, command);
      current = receipt.final;
    }
  } finally {
    write(record);
  }
  return { frame: result.frame, receipt };
}
const act = (name, args = {}) => ({cmd:'action', action:name, args});
const advance = max_steps => ({ cmd:'advance',revision:current.revision,max_steps });
function find(name) {
  return current.publication.legal_actions.find(row => row.command.action === name)?.command;
}
async function good(command, label) {
  assert.ok(command, 'Expected command for ' + label);
  const { frame } = await send(command, label);
  if (frame.type !== 'decision') assert.fail(JSON.stringify(frame).slice(0,500));
  return frame;
}
async function goodAdvance(command, label) {
  const { frame, receipt } = await send(command, label);
  if (frame.type !== 'advance_result') assert.fail(JSON.stringify(frame).slice(0,500));
  assert.equal(frame.version, 2);
  return receipt;
}
async function battle() {
  for (let i=0; i<12 && current.phase === 'combat_play'; i++) {
    await good(find('play_card') ?? find('end_turn'), 'combat');
  }
  assert.equal(current.phase,'reward_screen');
}
try {
  const ready = (await response()).frame;
  assert.equal(ready.type,'ready');
  assert.equal(ready.automatic_advance_version,2);
  proc.stdin.write(JSON.stringify({ cmd: 'autospire_runtime_identity' }) + '\n');
  const { frame: loaded } = await response();
  assert.equal(loaded.type, 'runtime_identity');
  write({ type: 'identity', seed, observation_wire: cliObservationSchema, character: 'Ironclad', ascension: 0, act_pool: 'legacy_default',
    ...cliRuntimeHashes(loaded.runtime_identity), crystal_cache_sha256: crystalCache ? sha256(crystalCache) : null, node: process.version });
  await good({cmd:'start_run',seed,character:'Ironclad',ascension:0},'start');
  const first = current.revision;
  for (const request of [{...advance(1),revision:'expired'},advance(33)]) {
    const { frame } = await send(request,'invalid_advance');
    assert.equal(frame.type,'error');
    assert.equal(frame.error_kind,'rejection');
  }
  await good({cmd:'get_state'},'read_after_rejection');
  assert.equal(first,current.revision);
  const start = current;
  const zero = await goodAdvance(advance(1),'zero_external');
  assert.equal(zero.transitions.length,0);
  assert.equal(zero.stop,'external');
  assert.equal(zero.final,start);
  await good(find('choose_option'),'neow_choice');
  await good({cmd:'set_player',deck:Array(5).fill('BLUDGEON'),potions:[]},'fixture_deck');
  await good(find('select_map_node'),'travel');
  await battle();
  for (let n=0; n<12 && (find('take_reward') || current.phase === 'card_reward' || find('discard_potion')); n++) {
    await good(find('select_card_reward') ?? find('discard_potion') ?? find('take_reward'), 'collect');
  }
  assert.deepEqual(current.publication.legal_actions.map(row => row.command.action),['leave_rewards']);
  const automatic = await goodAdvance(advance(4),'automatic_chain');
  assert.equal(automatic.transitions[0]?.command.action,'leave_rewards');
  assert.equal(automatic.transitions[0].after.phase,'map_select');
  if (automatic.stop === 'budget') {
    const afterBudget = await goodAdvance(advance(1),'automatic_after_budget');
    assert.equal(afterBudget.transitions[0]?.command.action,'select_map_node');
  }
  if (current.phase === 'combat_play') { await battle(); await good(find('leave_rewards'),'leave'); }
  await good({cmd:'set_player',deck:['STRIKE_IRONCLAD','STRIKE_IRONCLAD','DEFEND_IRONCLAD','DEFEND_IRONCLAD','BASH']},'fixture_transform_targets');
  await good({cmd:'enter_room',type:'event',event:'WOOD_CARVINGS'},'wood');
  await good(act('choose_option',{option_index:0}),'wood_parent');
  assert.equal(current.phase,'card_select');
  const selection = current;
  const pending = await goodAdvance(advance(1),'pending');
  assert.equal(pending.stop,'pending');
  assert.equal(pending.transitions.length,0);
  assert.equal(pending.final,selection);
  await good(act('select_cards',{indices:'0'}),'wood_child');
  assert.notEqual(current.phase,'card_select');
  await good({cmd:'enter_room',type:'event',event:'CRYSTAL_SPHERE'},'crystal_event');
  const option = current.frame.options.find(row => row.text_key.endsWith('.PAYMENT_PLAN'));
  await good(act('choose_option',{option_index:option.index}),'crystal');
  assert.equal(current.frame.minigame,'crystal_sphere');
  assert.equal(current.state.crystal_cells.length,121);
  const revealed = current.state.crystal_cells.filter(cell => !cell.hidden).length;
  await good(find('choose_option'),'crystal_reveal');
  assert.ok(current.state.crystal_cells.filter(cell => !cell.hidden).length > revealed);
  write({type:'completed',final_phase:current.phase});
} finally { proc.kill(); closeSync(fd); }
