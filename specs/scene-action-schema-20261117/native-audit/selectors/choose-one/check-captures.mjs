import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

function offeredCards(frame, minimum) {
  assert.equal(frame.decision, 'card_select');
  const { cards, prompt } = frame.autospire;
  assert.equal(prompt.kind, 'card_select');
  assert.equal(prompt.min_select, minimum);
  assert.equal(prompt.max_select, 1);
  assert.equal(prompt.selection_order_schema, 'autospire-selection-order-v3');
  assert.equal(prompt.selection_order, 'unordered');
  assert.equal(prompt.allow_repeated, false);
  assert.equal(prompt.parameter_role, 'selected');
  const { candidates } = prompt;
  assert.equal(new Set(candidates.map(candidate => candidate.ref)).size, candidates.length);
  return candidates.map(({ ref, index }, position) => {
    assert.equal(index, position);
    assert.ok(ref, 'Candidate is missing its published card reference');
    const card = cards.find(card => card.ref === ref);
    assert.equal(card?.zone, 'offer', `Missing offered card for candidate ${ref}`);
    return card;
  });
}

const [path, heftyPath, earringPath] = process.argv.slice(2);
assert.ok(path, 'Usage: node check-captures.mjs <Knowledge Demon JSON> [Hefty Tablet JSON] [Whispering Earring JSON]');
const { identity, before, prompt, reject, cached, response } = JSON.parse(readFileSync(path, 'utf8'));
assert.equal(identity.runtime_identity.game.sha256, '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4');
assert.equal(before.decision, 'combat_play');
assert.equal(before.round, 1);
assert.ok(before.autospire.enemies.some(enemy => enemy.kind === 'MONSTER.KNOWLEDGE_DEMON'));
assert.equal(prompt.autospire.prompt.source, 'end_turn');
assert.equal(reject.type, 'error');
assert.equal(reject.error_kind, 'rejection');
assert.deepEqual(cached.autospire, prompt.autospire);

const revision = prompt.autospire.revision;
assert.equal(prompt.autospire.prompt.cancelable, false);
const offered = offeredCards(prompt, 1);
assert.deepEqual(offered.map(card => card.kind), ['CARD.DISINTEGRATION', 'CARD.MIND_ROT']);
const disintegration = offered[0].stats.find(row => row.scope === 'instance_base' && row.field_key === 'DisintegrationPower');
assert.equal(disintegration.value, '6');
assert.equal(disintegration.source_ref, offered[0].ref);
assert.notEqual(response.autospire.revision, revision);
assert.equal(response.decision, 'combat_play');
assert.equal(response.round, 2);
assert.ok(response.autospire.effects.some(effect => effect.kind === 'POWER.DISINTEGRATION_POWER'
  && effect.owner === 'player' && effect.amount === 6));
assert.ok(response.autospire.cards.every(card => card.kind !== 'CARD.DISINTEGRATION' && card.kind !== 'CARD.MIND_ROT'));
console.log('KNOWLEDGE_DEMON_REQUIRED_OK 2 candidates, skip rejected, same pending revision, Power 6, round 2');

if (heftyPath) {
  const hefty = JSON.parse(readFileSync(heftyPath, 'utf8'));
  assert.deepEqual(hefty.identity.runtime_identity, identity.runtime_identity);
  assert.equal(hefty.before.decision, 'event_choice');
  const option = hefty.before.autospire.choices.find(choice => choice.option_key === 'NEOW.pages.INITIAL.options.HEFTY_TABLET');
  assert.equal(option.enabled, true);
  assert.deepEqual(hefty.command, { cmd: 'action', action: 'choose_option', args: { option_index: option.index } });
  const heftyOffers = offeredCards(hefty.prompt, 0);
  assert.equal(heftyOffers.length, 3);
  assert.equal(hefty.prompt.autospire.prompt.source, option.option_key);
  assert.ok(heftyOffers.every(card => card.rarity === 'Rare' && card.upgrade === 0));
  assert.equal(hefty.response.decision, 'map_select');
  const deck = frame => frame.autospire.cards.filter(card => card.zone === 'deck').map(card => card.kind);
  assert.deepEqual(deck(hefty.response), [...deck(hefty.before), 'CARD.INJURY']);
  assert.ok(hefty.response.autospire.relics.some(relic => relic.kind === 'RELIC.HEFTY_TABLET'));
  console.log('HEFTY_TABLET_OPTIONAL_OK 3 Rare candidates, skip returns to map, only Injury added');
}

if (earringPath) {
  const earring = JSON.parse(readFileSync(earringPath, 'utf8'));
  assert.equal(earring.identity.runtime_identity.game.sha256, identity.runtime_identity.game.sha256);
  assert.match(earring.identity.runtime_identity.headless.sha256, /^[a-f0-9]{64}$/);
  assert.equal(earring.before.decision, 'map_select');
  assert.deepEqual(earring.travel, { cmd: 'action', action: 'select_map_node', args: { col: 1, row: 1 } });
  assert.ok(earring.before.autospire.legal_actions.some(({ command }) => command.action === 'select_map_node'
    && command.args.col === 1 && command.args.row === 1));
  assert.equal(earring.after.decision, 'combat_play');
  assert.equal(earring.after.round, 1);
  assert.equal(earring.after.autospire.prompt, undefined);
  assert.ok(earring.after.autospire.cards.every(card => card.zone !== 'offer'));
  const ids = zone => earring.after.autospire.cards.filter(card => card.zone === zone).map(card => card.kind);
  assert.deepEqual(ids('exhaust'), ['CARD.DISCOVERY', 'CARD.ABUNDANCE']);
  assert.deepEqual(ids('discard'), ['CARD.QUASAR', 'CARD.SPLASH', 'CARD.RESTLESSNESS', 'CARD.DRAIN_POWER']);
  assert.ok(earring.after.autospire.effects.some(effect => effect.owner === 'player' && effect.kind === 'POWER.SEEKING_EDGE_POWER'));
  assert.ok(earring.after.autospire.effects.some(effect => effect.owner === 'player' && effect.kind === 'POWER.ARSENAL_POWER'));
  const loggedChoices = [...earring.log.matchAll(/chose cards \[([^\]]+)\]/g)].map(match => match[1]);
  assert.deepEqual(loggedChoices, ['RESTLESSNESS', 'SEEKING_EDGE', 'ARSENAL', 'DRAIN_POWER']);
  assert.doesNotMatch(earring.log, /Card selection pending/);
  assert.equal(earring.after.disclosures.scope, 'whispering_earring_talk_v1');
  assert.equal(earring.after.disclosures.cards, undefined);
  assert.equal(earring.after.disclosures.batches, undefined);
  assert.deepEqual(earring.after.autospire, earring.cached.autospire);
  assert.equal(earring.cached.disclosures, undefined);
  console.log('VAKUU_SELECTION_PRIORITY_OK four native automatic choices, no player prompt or reported candidates');
}
