import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

const original = '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4';
const cwd = fileURLToPath(new URL('../../../../../vendor/sts2-cli/', import.meta.url));
const assembly = resolve(process.argv[2] ?? `${cwd}/src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll`);

function snapshot(frame, decision) {
  assert.equal(frame.type, 'decision', JSON.stringify(frame));
  assert.equal(frame.decision, decision);
  return frame;
}

const action = (name, args = {}) => ({ cmd: 'action', action: name, args });
const potionRows = (frame, name) => frame.autospire.legal_actions.filter(row => row.command.action === name);
const potionArgs = (frame, name) => potionRows(frame, name).map(row => row.command.args);

async function run() {
  const child = spawn('dotnet', [assembly], { cwd, stdio: ['pipe', 'pipe', 'pipe'] });
  const exit = once(child, 'exit');
  let stderr = '';
  child.stderr.setEncoding('utf8').on('data', part => { stderr = (stderr + part).slice(-6000); });
  const lines = createInterface({ input: child.stdout })[Symbol.asyncIterator]();
  const timer = setTimeout(() => child.kill(), 30000);
  async function read() {
    const next = await lines.next();
    assert(!next.done, stderr);
    return JSON.parse(next.value);
  }
  function send(command) {
    child.stdin.write(JSON.stringify(command) + '\n');
    return read();
  }
  async function rejected(command, before) {
    const error = await send(command);
    assert.equal(error.error_kind, 'rejection', JSON.stringify(error));
    assert.equal((await send({ cmd: 'get_state' })).autospire.revision, before.autospire.revision);
  }

  try {
    const ready = await read();
    assert.equal(ready.type, 'ready');
    const identity = (await send({ cmd: 'autospire_runtime_identity' })).runtime_identity;
    assert.equal(identity.game.sha256, original);
    const opened = await send({ cmd: 'start_run', character: 'Ironclad', seed: 'POTION-PERMISSIONS', lang: 'en' });
    snapshot(opened, 'event_choice');

    await send({ cmd: 'set_player', hp: 50, max_hp: 80, gold: 300, potions: ['FRUIT_JUICE', 'FAIRY_IN_A_BOTTLE', 'FOUL_POTION'] });
    const elder = await send({ cmd: 'enter_room', type: 'event', event: 'RANWID_THE_ELDER' });
    const restricted = snapshot(elder, 'event_choice');
    assert.equal(restricted.autospire.potions.length, 3);
    assert.deepEqual(potionArgs(restricted, 'use_potion'), []);
    assert.deepEqual(potionArgs(restricted, 'discard_potion'), []);
    await rejected(action('use_potion', { potion_index: 0 }), restricted);
    const gold = elder.options.find(row => row.text_key.endsWith('.GOLD'));
    assert(gold, 'The elder must offer a gold option');
    const paid = snapshot(await send(action('choose_option', { option_index: gold.index })), 'map_select');
    assert.deepEqual(potionArgs(paid, 'use_potion'), [{ potion_index: 0 }]);
    assert.deepEqual(potionArgs(paid, 'discard_potion'), [0, 1, 2].map(potion_index => ({ potion_index })));

    const merchant = snapshot(await send({ cmd: 'enter_room', type: 'shop' }), 'shop');
    assert.deepEqual(potionArgs(merchant, 'use_potion'), [{ potion_index: 0 }, { potion_index: 2 }]);
    assert.equal(merchant.autospire.potions[2].target_type, 'TargetedNoCreature');
    const foul = potionRows(merchant, 'use_potion').find(row => row.command.args.potion_index === 2).command;
    const offered = snapshot(await send(foul), 'shop');
    assert.equal(offered.player.gold, merchant.player.gold + 100);
    assert.deepEqual(offered.autospire.potions.map(row => row.kind), ['POTION.FRUIT_JUICE', 'POTION.FAIRY_IN_A_BOTTLE']);

    await send({ cmd: 'set_player', deck: Array(8).fill('ARMAMENTS'),
      potions: ['FIRE_POTION', 'ATTACK_POTION', 'FRUIT_JUICE'] });
    const combat = snapshot(await send({ cmd: 'enter_room', type: 'combat', encounter: 'BOWLBUGS_NORMAL' }), 'combat_play');
    const enemies = combat.autospire.enemies;
    assert(enemies.length > 1);
    const fire = potionRows(combat, 'use_potion').filter(row => row.command.args.potion_index === 0);
    assert.deepEqual(fire.map(row => row.command.args.target_index), enemies.map(row => row.index));
    for (const row of fire) {
      const enemy = enemies.find(candidate => candidate.index === row.command.args.target_index);
      assert.deepEqual(row.parameters, [
        { role: 'source', ref: combat.autospire.potions[0].ref }, { role: 'target', ref: enemy.ref },
      ]);
    }
    await rejected(action('use_potion', { potion_index: 0 }), combat);
    await rejected(action('use_potion', { potion_index: 0, target_index: enemies.length }), combat);
    const target = enemies[1];
    const burnt = snapshot(await send(fire[1].command), 'combat_play');
    assert(!burnt.autospire.potions.some(row => row.kind === 'POTION.FIRE_POTION'));
    const remainingTarget = burnt.autospire.enemies.find(row => row.ref === target.ref);
    assert(!remainingTarget || remainingTarget.hp < target.hp);
    for (const { ref, hp } of enemies.filter(row => row.ref !== target.ref))
      assert.equal(burnt.autospire.enemies.find(row => row.ref === ref)?.hp, hp);

    const attack = potionRows(burnt, 'use_potion').find(row => row.command.args.potion_index === 0).command;
    assert.deepEqual(attack.args, { potion_index: 0 });
    const picker = snapshot(await send(attack), 'card_select');
    assert.equal(picker.autospire.prompt.source, 'POTION.ATTACK_POTION');
    assert.deepEqual(picker.autospire.potions.map(row => row.kind), ['POTION.FRUIT_JUICE']);
    assert.deepEqual(potionArgs(picker, 'use_potion'), []);
    assert.deepEqual(potionArgs(picker, 'discard_potion'), []);
    await rejected(action('use_potion', { potion_index: 0 }), picker);
    await rejected(action('discard_potion', { potion_index: 0 }), picker);
    const resumed = snapshot(await send(action('select_cards', { indices: '0' })), 'combat_play');
    const fruit = potionRows(resumed, 'use_potion').find(row => row.command.args.potion_index === 0).command;
    const healed = snapshot(await send(fruit), 'combat_play');
    assert.equal(healed.player.max_hp, resumed.player.max_hp + 5);
    assert.equal(healed.autospire.potions.length, 0);

    const chaosBelt = snapshot(await send({ cmd: 'set_player', potions: ['DISTILLED_CHAOS'] }), 'combat_play');
    const chaos = potionRows(chaosBelt, 'use_potion').find(row => row.command.args.potion_index === 0).command;
    let next = await send(chaos);
    let autoPlayChoices = 0;
    while (next.decision === 'card_select') {
      assert(++autoPlayChoices <= 3);
      assert.deepEqual(potionArgs(next, 'use_potion'), []);
      next = await send(action('select_cards', { indices: '0' }));
    }
    assert.equal(autoPlayChoices, 3);
    snapshot(next, 'combat_play');

    const foulBelt = snapshot(await send({ cmd: 'set_player', potions: ['FOUL_POTION'] }), 'combat_play');
    assert.equal(foulBelt.autospire.potions[0].target_type, 'AllEnemies');
    assert.deepEqual(potionArgs(foulBelt, 'use_potion'), [{ potion_index: 0 }]);
    const aftermath = snapshot(await send(potionRows(foulBelt, 'use_potion')[0].command), 'combat_play');
    const { hp, block } = foulBelt.player;
    assert.equal(aftermath.player.hp, hp - Math.max(0, 12 - block));
    assert.equal(aftermath.player.block, Math.max(0, block - 12));
    assert.equal(aftermath.autospire.potions.length, 0);

    assert.equal((await send({ cmd: 'quit' })).type, 'quit_result');
    child.stdin.end();
    assert.equal((await exit)[0], 0, stderr);
    console.log(JSON.stringify({
      observation_wire: opened.autospire.schema, game_sha256: identity.game.sha256, cli_sha256: identity.headless.sha256,
      enemy_targets: fire.length, event_permission: 'reopened', merchant_gold: 100,
      queued_picker: 'serialized', max_hp_delta: 5, auto_play_choices: autoPlayChoices, foul_player_hit: 12,
    }));
  } finally {
    clearTimeout(timer);
    if (child.exitCode === null && child.signalCode === null) child.kill();
  }
}

await run();
