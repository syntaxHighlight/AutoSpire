import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { compileActionCodec } from '../../src/schema/action-codec.mjs';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { cliObservationGaps, createCliObservationProjector, projectCliCardResult, projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createCliSession } from '../../src/schema/cli-session.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const known = value => ({ state: 'known', value });
const absent = { state: 'not_provided' };
const unknown = { state: 'unknown' };
const inapplicable = { state: 'not_applicable' };

function decisionFrame(phase, publicationChanges = {}, stateChanges = {}, frameChanges = {}) {
  const state = {
    type: 'decision', decision: phase,
    player: { hp: 70, max_hp: 80, block: 0, gold: 0, max_potion_count: 3, deck: [] },
    context: { act: 1, floor: 1, ascension: 0, room_type: 'Monster' },
    ...stateChanges,
  };
  return { ...state, ...frameChanges, autospire: {
    schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
    revision: 'test-revision', cards: [], enemies: null, effects: [], relics: [],
    potions: [], map: [], legal_actions: [], character: 'CHARACTER.IRONCLAD', ...publicationChanges,
  } };
}

function sendable(action, args = {}, parameters = []) {
  return { parameters, command: { cmd: 'action', action, args } };
}

function project(frame, profile, options) {
  const decision = readCliDecision(frame);
  const binding = bindCliActions(decision, profile);
  const observation = projectCliObservation(decision, binding, options);
  assert.strictEqual(observation.scene, binding.scene);
  return observation;
}

function card(ref, zone, changes = {}) {
  return { ref, zone, kind: 'CARD.STRIKE_IRONCLAD', index: null, cost: 1, cost_kind: 'fixed',
    star_cost: null, star_cost_kind: 'not_applicable', can_play: null,
    card_type: 'Attack', rarity: 'Basic', upgrade: 0, target_type: 'AnyEnemy',
    keywords: [], enchantment: null, affliction: null, stats: [], ...changes };
}

function combatFrame(changes = {}, state = {}) {
  return decisionFrame('combat_play', {
    legal_actions: [sendable('end_turn')], enemies: [], pets: [], orbs: [], combat_pile_inspection: 'available', ...changes,
  }, { round: 1, energy: 3, max_energy: 3, ...state });
}

function replayParameter(facts) {
  return facts.parameters.instance.value?.find(row => row.native_name === 'GetEnchantedReplayCount');
}

test('retained enemy bodies carry only the attested body and do not extend the target domain', () => {
  const corpse = { ref: 'segment-dead', kind: 'MONSTER.DECIMILLIPEDE_SEGMENT_FRONT', slot: 'segment1' };
  const live = { ref: 'segment-live', kind: 'MONSTER.DECIMILLIPEDE_SEGMENT_MIDDLE', slot: 'segment2', index: 0 };
  const frame = combatFrame({ enemies: [live], cards: [card('strike', 'hand', { index: 0 })] });
  const field = () => project(frame).scene.battle.value.retained_enemy_bodies;
  assert.deepEqual(field(), absent);
  const raw = frame.autospire.retained_enemy_bodies = { source: 'native_visible_body_v1', bodies: [] };
  assert.throws(field, /retained enemy body scope/);
  frame.autospire.visible_queue = [];
  assert.deepEqual(field(), known([]));
  raw.bodies = [corpse];
  assert.deepEqual(field(), known([{ key: corpse.ref, definition: known(corpse.kind), slot: known(corpse.slot) }]));
  for (const bodies of [[{ ...corpse, hp: 0 }], [{ ...corpse, index: 1 }], [{ ...corpse, ref: live.ref }], [corpse, corpse]]) {
    raw.bodies = bodies;
    assert.throws(field, /invalid native retained enemy body/);
  }
  raw.bodies = [corpse];
  assert.throws(() => project({ ...frame, recovered_from: 'end_turn' }), /retained enemy body scope/);
  assert.throws(() => project({ ...frame, retained_enemy_bodies: raw }), /authoritative combat publication/);
  frame.autospire.legal_actions.push(sendable('play_card', { card_index: 0, target_index: 0 },
    [{ role: 'source', ref: 'strike' }, { role: 'target', ref: corpse.ref }]));
  assert.throws(field, /target/);
});

const retainedFixture = process.env.AUTOSPIRE_RETAINED_ENEMY_CAPTURE;
test('original Decimillipede body survives loss of target index and keeps one observed identity', { skip: !retainedFixture }, async () => {
  const { identity, command, standard } = parseObservationFixture(readFileSync(retainedFixture, 'utf8'));
  assert.equal(identity.game.sha256, '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4');
  {
    const { before, fallen, next, reattached } = standard;
    const body = fallen.autospire.retained_enemy_bodies.bodies[0];
    const first = before.autospire.enemies[0];
    assert.deepEqual(body, { ref: first.ref, kind: 'MONSTER.DECIMILLIPEDE_SEGMENT_FRONT', slot: 'segment1' });
    const scene = frame => project(frame).scene.battle.value;
    assert.deepEqual(scene(before).retained_enemy_bodies, known([]));
    assert.deepEqual(scene(reattached).retained_enemy_bodies, known([]));
    assert.equal(scene(reattached).enemies.value[0].key, body.ref);
    const live = fallen.autospire.enemies[0];
    assert.equal(live.index, 0);
    assert.equal(live.kind, 'MONSTER.DECIMILLIPEDE_SEGMENT_MIDDLE');
    const source = fallen.autospire.cards.find(card => card.zone === 'hand' && card.index === command.args.card_index).ref;
    let calls = 0;
    const session = createCliSession({
      run_id: 'actual-retained-enemy', initialFrame: fallen, catalog_id: 'a'.repeat(64),
      publication_id: identity.headless.sha256, profile: { producer_id: identity.headless.sha256 },
      send(actual) { calls++; assert.deepEqual(actual, command); return next; },
    });
    assert.ok(session.current, session.interruption?.detail);
    const use = { operation: 'use', source, target: live.ref };
    const codec = compileActionCodec(session.current);
    assert.deepEqual(codec.decode(codec.encode(use)), use);
    assert.equal(codec.encode({ ...use, target: body.ref }), null);
    const bodyFacts = known([{ key: body.ref, definition: known(body.kind), slot: known(body.slot) }]);
    assert.deepEqual(session.current.observation.scene.battle.value.retained_enemy_bodies, bodyFacts);
    const played = await session.submit({ before: session.current.decision, request_id: 'strike-after-body', action: use });
    assert.equal(played.receipt.status, 'advanced', played.receipt.reason?.detail);
    assert.equal(calls, 1);
    const packed = JSON.parse(JSON.stringify(createSharedAssetStore().writeSnapshot(played.receipt.next)));
    assert.deepEqual(createSharedAssetStore({ assets: packed.assets }).readSnapshot(packed.snapshot)
      .observation.scene.battle.value.retained_enemy_bodies, bodyFacts);
  }
});

test('intermediate card result keeps its exact shown face and replay count without hidden instance data', () => {
  const raw = {
    kind: 'CARD.STRIKE_IRONCLAD', card_type: 'Attack', rarity: 'Basic', target_type: 'AnyEnemy',
    upgrade: 1, cost_kind: 'fixed', cost: 1, star_cost_kind: 'not_applicable', star_cost: null,
    keywords: ['Exhaust'], replay_count: 0, name: 'Strike+', description: 'Deal [gold]9[/gold] damage.',
  };
  const disclosure = projectCliCardResult({ ...raw, ref: 'private-key', index: 4,
    enchantment: { kind: 'ENCHANTMENT.HIDDEN' } });
  assert.equal(disclosure.kind, 'card_result');
  assert.deepEqual(disclosure.before, absent);
  assert.deepEqual(disclosure.content, absent);
  const after = disclosure.after.value;
  assert.deepEqual(after.upgrade, known(1));
  assert.deepEqual(after.cost.amount, known(1));
  assert.deepEqual(after.enchantment, absent);
  assert.deepEqual(replayParameter(after).value, inapplicable);
  assert.deepEqual(after.face.value.value.description.value[1], { kind: 'text', text: '9', emphasis: 'highlight' });
  assert.deepEqual(projectCliCardResult({ ...raw, cost_kind: 'x', cost: null }).after.value.cost.amount, unknown);
  assert.throws(() => projectCliCardResult({ ...raw, cost_kind: 'x', cost: 3 }), /card result cost/);
  assert.throws(() => projectCliCardResult({ ...raw, keywords: ['Hidden'] }), /invalid public card result/);
  assert.deepEqual(JSON.parse(JSON.stringify(disclosure)), disclosure);
});

test('public Replay is an instance parameter only on eligible combat faces', () => {
  const cards = [
    card('current', 'hand', { index: 0, replay_count: 2 }),
    card('no-line', 'hand', { index: 1, replay_count: null }),
    card('unavailable', 'hand', { index: 2 }),
    card('show-draw', 'draw', { replay_count: 2 }),
    card('plain-draw', 'draw', { replay_count: null }),
    card('older-draw', 'draw'),
    card('discarded', 'discard', { replay_count: 3 }),
    card('exhausted', 'exhaust', { replay_count: null }),
    card('playing', 'play', { replay_count: 7 }),
    card('permanent', 'deck', { replay_count: 9 }),
  ];
  const frame = combatFrame({ cards });
  const observation = project(frame);
  const combat = observation.player.combat.value;
  const count = card => replayParameter(card.description)?.value ?? absent;
  const two = known({ kind: 'integer', value: 2 });
  assert.deepEqual(combat.hand.value.map(count), [two, inapplicable, absent]);
  assert.deepEqual(combat.discard.value.groups.map(count), [known({ kind: 'integer', value: 3 })]);
  assert.deepEqual(combat.exhaust.value.groups.map(count), [inapplicable]);
  assert.deepEqual(combat.play.value.map(count), [absent]);
  assert.deepEqual(observation.player.deck.value.value.groups.map(count), [absent]);
  const draw = combat.draw.value;
  assert.equal(draw.groups.length, 3);
  assert.deepEqual(draw.groups.map(count).map(field => field.state).sort(), ['known', 'not_applicable', 'not_provided']);
  assert.deepEqual(draw.sequence, unknown);
  assert.deepEqual(draw.display_order, absent);
  assert.deepEqual(observation.card_refs, []);
  const reordered = structuredClone(frame);
  const drawStart = cards.findIndex(row => row.zone === 'draw');
  reordered.autospire.cards.splice(drawStart, 3, ...cards.slice(drawStart, drawStart + 3).reverse());
  assert.deepEqual(project(reordered), observation);

  const overlay = decisionFrame('card_select', {
    cards: [...cards, card('offer-only', 'offer', { replay_count: 5 })], enemies: [],
    prompt: { kind: 'card_select', min_select: 1, max_select: 1, allow_repeated: false,
      selection_ui: 'grid', selection_order_schema: 'autospire-selection-order-v3', selection_order: 'unordered',
      parameter_role: 'selected', cancelable: false, candidates: [{ index: 0, ref: 'offer-only' }] },
  });
  const nested = project(overlay);
  assert.deepEqual(nested.player.combat.value.hand.value.map(count), [absent, absent, absent]);
  assert.deepEqual(nested.scene.selection.candidates.map(candidate => count(candidate.card)), [absent]);
  frame.autospire.cards[0].replay_count = 0;
  assert.throws(() => project(frame), /invalid public Replay count/);
});

test('visibility, applicability and actual zero remain distinct', () => {
  const frame = combatFrame({
    enemies: [
      { ref: 'hidden', index: 0, kind: 'MONSTER.HIDDEN', hp_visibility: 'hidden', hp: null, max_hp: null,
        block: 0, slot: null, intents: [{ type: 'Attack', damage: 4 }] },
      { ref: 'numbers', index: 1, kind: 'MONSTER.VISIBLE', hp_visibility: 'numbers', hp: 4, max_hp: 10,
        block: 1, slot: 'right', intents: [] },
      { ref: 'without-attestation', index: 2, kind: 'MONSTER.LEGACY', hp: 1234, max_hp: 1234, slot: null },
    ],
    pets: [{ ref: 'lost-osty', kind: 'MONSTER.OSTY', alive: false, hp_visibility: 'dead', hp: null, max_hp: null }],
    potions: [{ ref: 'potion', kind: 'POTION.FRUIT_JUICE', index: 0, slot: 2, usage: 'AnyTime', target_type: 'Self' }],
    stars: null, combat_pile_inspection: 'available',
    relics: [{ kind: 'RELIC.DUMMY', counter: 0, status: 'Normal', stack_count: 1 }],
  });
  const observation = project(frame);
  assert.deepEqual(project(frame), observation);
  assert.deepEqual(observation.player.gold, known(0));
  assert.deepEqual(observation.player.relics.value[0].counter, known(0));
  assert.deepEqual(observation.player.potions.value[0].position, known(2));
  assert.deepEqual(observation.player.combat.value.stars, inapplicable);
  const [hidden, numbers, legacy] = observation.scene.battle.value.enemies.value;
  assert.deepEqual(hidden.hp, unknown);
  assert.deepEqual(hidden.block, known(0));
  assert.deepEqual(hidden.intents.value[0].hits, known(1));
  assert.deepEqual(numbers.hp, known(4));
  assert.deepEqual(numbers.hp_display, known('normal'));
  assert.deepEqual(legacy.hp, absent);
  const [osty] = observation.player.combat.value.pets.value;
  assert.deepEqual(osty.alive, known(false));
  assert.deepEqual(osty.hp, inapplicable);

  const invalidFrame = structuredClone(frame);
  invalidFrame.autospire.enemies[0].hp = 100;
  assert.throws(() => project(invalidFrame), /hidden creature health/);
});

test('draw grouping has no hidden positions or unsolicited instance keys', () => {
  const frame = combatFrame({ cards: [card('a', 'draw'), card('b', 'draw'),
    card('x', 'draw', { cost_kind: 'x', cost: 17, enchantment: { kind: 'ENCHANTMENT.X', amount: 1 } })] });
  const observation = project(frame);
  const draw = observation.player.combat.value.draw.value;
  assert.deepEqual(draw.groups.map(x => x.count).sort(), [1, 2]);
  assert.deepEqual(draw.sequence, unknown);
  assert.deepEqual(draw.display_order, absent);
  assert.deepEqual(observation.card_refs, []);
  assert.deepEqual(draw.groups.find(x => x.count === 1).description.cost.amount, unknown);

  frame.autospire.cards.reverse();
  assert.deepEqual(project(frame), observation);
  frame.autospire.cards[0].index = 0;
  assert.throws(() => project(frame), /private placement/);
});

test('combat pile display order preserves visible Discard and Exhaust rows, without opening an overlay', () => {
  const cards = [
    card('first', 'discard'), card('same', 'discard'), card('other', 'discard', { kind: 'CARD.DEFEND_IRONCLAD' }),
    card('discarded', 'exhaust', { kind: 'CARD.DEFEND_IRONCLAD' }), card('exhausted', 'exhaust'),
  ];
  const normal = project(combatFrame({ cards }));
  const reversed = project(combatFrame({ cards: [...cards].reverse() }));
  const pile = (observation, zone) => observation.player.combat.value[zone].value;
  const order = collection => collection.display_order.value.map(index => collection.groups[index].description.definition.value);
  assert.deepEqual(order(pile(normal, 'discard')), ['CARD.STRIKE_IRONCLAD', 'CARD.STRIKE_IRONCLAD', 'CARD.DEFEND_IRONCLAD']);
  assert.deepEqual(order(pile(reversed, 'discard')), ['CARD.DEFEND_IRONCLAD', 'CARD.STRIKE_IRONCLAD', 'CARD.STRIKE_IRONCLAD']);
  assert.deepEqual(order(pile(normal, 'exhaust')), ['CARD.DEFEND_IRONCLAD', 'CARD.STRIKE_IRONCLAD']);
  assert.deepEqual(order(pile(reversed, 'exhaust')), ['CARD.STRIKE_IRONCLAD', 'CARD.DEFEND_IRONCLAD']);
  assert.deepEqual(pile(reversed, 'exhaust').groups, pile(normal, 'exhaust').groups);
  assert.deepEqual(pile(normal, 'exhaust').sequence, absent);
  assert.deepEqual(pile(project(combatFrame()), 'discard').display_order, known([]));
  assert.deepEqual(normal.player.combat.value.pile_inspection, known('available'));
  assert.deepEqual(normal.player.combat.value.pile_counts, { draw: known(0), discard: known(3), exhaust: known(2) });
  assert.deepEqual(normal.card_refs, []);

  const overlay = decisionFrame('card_select', {
    cards, enemies: [], pets: [], orbs: [], combat_pile_inspection: 'available',
    prompt: { kind: 'card_select', source: 'CARD.TEST', min_select: 1, max_select: 1,
      selection_order_schema: 'autospire-selection-order-v3', selection_ui: 'grid', selection_order: 'unordered',
      parameter_role: 'selected', cancelable: true, allow_repeated: false, candidates: [{ ref: 'other', index: 0 }] },
  });
  const selection = project(overlay);
  assert.deepEqual(project(overlay), selection);
  for (const zone of ['discard', 'exhaust']) assert.deepEqual(pile(selection, zone), pile(normal, zone));
  assert.deepEqual(selection.card_refs[0].display_position, known(2));
  assert.deepEqual(selection.card_refs[0].sequence_position, absent);
  assert.deepEqual(pile(selection, 'draw').sequence, unknown);
  assert.ok(!cliObservationGaps(readCliDecision(overlay), selection)
    .some(gap => gap.code === 'combat_pile_inspection_availability_not_provided'));
});

test('an inaccessible combat pile contributes only separately published counts and candidate faces', () => {
  function overlay(permission) {
    return decisionFrame('card_select', {
      cards: [
        card('offered', permission === 'available' ? 'discard' : 'offer', { kind: 'CARD.OFFERED', replay_count: 7 }),
        card('discard-secret', 'discard', { kind: 'CARD.SECRET_DISCARD', upgrade: 31 }),
        card('draw-secret', 'draw', { kind: 'CARD.SECRET_DRAW', index: 88 }),
        card('exhaust-secret', 'exhaust', { kind: 'CARD.SECRET_EXHAUST' }),
      ],
      enemies: [], combat_pile_inspection: permission,
      prompt: { kind: 'card_select', min_select: 1, max_select: 1, selection_order_schema: 'autospire-selection-order-v3',
        selection_ui: 'grid', selection_order: 'unordered', parameter_role: 'selected', cancelable: false,
        allow_repeated: false, candidates: [{ ref: 'offered', index: 0 }] },
    }, {}, { draw_pile_count: 5, discard_pile_count: 2 });
  }

  const warm = createCliObservationProjector();
  const inspectable = overlay('available');
  inspectable.autospire.cards[2].index = null;
  inspectable.draw_pile_count = 1;
  const earlier = readCliDecision(inspectable);
  assert.match(JSON.stringify(warm(earlier, bindCliActions(earlier))), /CARD\.SECRET_DRAW/);

  for (const [permission, availability, members, gap] of [
    ['blocked', known('blocked'), unknown, false], ['unknown', unknown, absent, true], [undefined, absent, absent, true],
  ]) {
    const frame = overlay(permission);
    const decision = readCliDecision(frame);
    const binding = bindCliActions(decision);
    const observation = projectCliObservation(decision, binding);
    assert.deepEqual(warm(decision, bindCliActions(decision)), observation);
    const combat = observation.player.combat.value;
    assert.deepEqual(combat.pile_inspection, availability);
    assert.deepEqual(combat.pile_counts, { draw: known(5), discard: known(2), exhaust: absent });
    for (const zone of ['draw', 'discard', 'exhaust']) assert.deepEqual(combat[zone], members);
    const [candidate] = observation.scene.selection.candidates;
    assert.equal(candidate.kind, 'inline');
    assert.equal(candidate.card.zone, 'offer');
    assert.equal(candidate.card.key, 'offered');
    assert.deepEqual(candidate.card.description.definition, known('CARD.OFFERED'));
    assert.equal(replayParameter(candidate.card.description), undefined);
    assert.deepEqual(observation.card_refs, []);
    assert.equal(cliObservationGaps(decision, observation)
      .some(entry => entry.code === 'combat_pile_inspection_availability_not_provided'), gap);

    const keepOnlyPublic = structuredClone(frame);
    const [rawCandidate] = keepOnlyPublic.autospire.cards;
    keepOnlyPublic.autospire.cards = [rawCandidate];
    assert.deepEqual(project(keepOnlyPublic), observation);
    rawCandidate.zone = 'discard';
    assert.throws(() => project(keepOnlyPublic), /unpublished card candidate/);
    rawCandidate.zone = 'offer';
    delete keepOnlyPublic.draw_pile_count;
    delete keepOnlyPublic.discard_pile_count;
    assert.deepEqual(project(keepOnlyPublic).player.combat.value.pile_counts, {
      draw: absent, discard: absent, exhaust: absent,
    });
    const snapshot = { schema: 'scene-action-v2', decision: { run_id: 'run', revision: 0 }, catalog_id: 'a'.repeat(64),
      publication_id: 'b'.repeat(64), observation, actions: binding.actions };
    const codec = compileActionCodec(snapshot);
    const action = { operation: 'choose', control: 'submit', selected: ['offered'] };
    assert.deepEqual(binding.route(codec.decode(codec.encode(action)), decision.revision).args, { indices: '0' });
    const stored = JSON.parse(JSON.stringify(createSharedAssetStore().writeSnapshot(snapshot)));
    assert.doesNotMatch(JSON.stringify(stored), /CARD\.SECRET|(?:draw|discard|exhaust)-secret/);
    assert.deepEqual(createSharedAssetStore({ assets: stored.assets }).readSnapshot(stored.snapshot), snapshot);
  }
});

test('combat pile availability and independent counts validate their wire boundary', () => {
  const frame = combatFrame({ combat_pile_inspection: 'available', cards: [card('current', 'draw')] });
  frame.draw_pile_count = 1;
  frame.discard_pile_count = 0;
  const combat = project(frame).player.combat.value;
  assert.deepEqual(combat.pile_counts, { draw: known(1), discard: known(0), exhaust: known(0) });
  assert.deepEqual(combat.exhaust.value.groups, []);
  assert.deepEqual(project(frame).player.combat.value, combat);
  assert.throws(() => project({ ...frame, draw_pile_count: 2 }), /inconsistent combat pile count/);
  assert.throws(() => project({ ...frame, discard_pile_count: -1 }), /invalid or inconsistent combat pile count/);
  assert.throws(() => project(combatFrame({ combat_pile_inspection: 'sometimes' })), /invalid combat pile inspection/);
  assert.throws(() => project(decisionFrame('game_over', { combat_pile_inspection: 'blocked' })),
    /invalid combat pile inspection/);
  delete frame.autospire.combat_pile_inspection;
  const unavailable = project(frame).player.combat.value;
  assert.deepEqual(unavailable.pile_inspection, absent);
  assert.deepEqual(unavailable.draw, absent);
  assert.deepEqual(unavailable.pile_counts.draw, known(1));
});

test('the published star counter is independent of pile inspection', () => {
  const frame = decisionFrame('card_select', {
    cards: [card('candidate', 'hand', { index: 0 })],
    enemies: [], stars: null, combat_pile_inspection: 'blocked',
    prompt: { kind: 'card_select', min_select: 1, max_select: 1, selection_order_schema: 'autospire-selection-order-v3',
      selection_ui: 'hand', selection_order: 'unordered', parameter_role: 'selected', cancelable: false,
      allow_repeated: false, candidates: [{ ref: 'candidate', index: 0 }] },
  });
  const combat = () => project(frame).player.combat.value;
  assert.deepEqual(combat().stars, inapplicable);
  delete frame.autospire.stars;
  assert.deepEqual(combat().stars, absent);
  for (const value of [0, 4]) {
    frame.autospire.stars = value;
    assert.deepEqual(combat().stars, known(value));
    assert.deepEqual(combat().draw, unknown);
  }
});

test('the draw panel sorts public groups by native rarity and ordinal definition, without exposing draw sequence', () => {
  const cards = [
    card('secret-a', 'draw', { kind: 'CARD.A', rarity: 'Rare' }),
    card('secret-b', 'draw', { kind: 'CARD.Z', rarity: 'Basic' }),
    card('secret-c', 'draw', { kind: 'CARD.B', rarity: 'Basic' }),
    card('secret-d', 'draw', { kind: 'CARD.B', rarity: 'Basic' }),
  ];
  const panel = rows => project(combatFrame({ cards: rows })).player.combat.value.draw.value;
  const original = panel(cards);
  assert.deepEqual(original.sequence, unknown);
  assert.deepEqual(original.display_order.value.map(i => original.groups[i].description.definition.value),
    ['CARD.B', 'CARD.B', 'CARD.Z', 'CARD.A']);
  assert.deepEqual(panel(cards.toReversed()), original);
  assert.deepEqual(panel([]).display_order, known([]));
  const differentFaces = [...cards.slice(0, 3), { ...cards[3], upgrade: 1 }];
  assert.deepEqual(panel(differentFaces).display_order, absent);
  assert.deepEqual(panel(differentFaces.toReversed()), panel(differentFaces));
  const tied = combatFrame({ cards: differentFaces });
  assert.ok(cliObservationGaps(readCliDecision(tied), project(tied)).some(gap => gap.code === 'draw_panel_order_not_provided'));
});

test('a draw selection keeps native index routing without inferring the candidate display order', () => {
  const make = (keys, evidence) => decisionFrame('card_select', {
    cards: [card('opaque-z', 'draw', { upgrade: 1 }), card('opaque-a', 'draw')],
    enemies: [], pets: [], orbs: [], combat_pile_inspection: 'available',
    prompt: { kind: 'card_select', min_select: 1, max_select: 2, selection_order_schema: 'autospire-selection-order-v3',
      selection_ui: 'grid', selection_order: 'unordered', parameter_role: 'selected', cancelable: false,
      allow_repeated: false, candidates: keys.map((ref, index) => ({ ref, index })),
      ...(evidence === undefined ? {} : { candidate_display_order_known: evidence }) },
  });
  const keys = ['opaque-z', 'opaque-a'];
  const before = readCliDecision(make(keys));
  const binding = bindCliActions(before);
  const snapshot = projectCliObservation(before, binding);
  assert.deepEqual(snapshot, project(make(keys.toReversed())));
  assert.deepEqual(snapshot.scene.selection.candidates.map(c => c.key), keys.toReversed());
  assert.deepEqual(snapshot.card_refs.map(c => c.key), keys.toReversed());
  assert.deepEqual(snapshot.player.combat.value.draw.value.sequence, unknown);
  assert.equal(snapshot.scene.selection.candidate_display_order, 'unverified');
  const choose = selected => ({ operation: 'choose', control: 'submit', selected });
  assert.deepEqual(binding.route(choose(['opaque-a']), binding.revision).args, { indices: '1' });
  assert.deepEqual(binding.route(choose(keys.toReversed()), binding.revision).args, { indices: '0,1' });
  const trusted = make(keys, true);
  const native = project(trusted);
  assert.equal(native.scene.selection.candidate_display_order, 'native');
  assert.deepEqual(native.scene.selection.candidates.map(c => c.key), keys);
  assert.ok(!cliObservationGaps(readCliDecision(trusted), native).some(gap => gap.code === 'draw_selection_display_order_not_provided'));
  trusted.autospire.cards[0].replay_count = 2;
  const inspected = project(trusted);
  assert.deepEqual(inspected.scene.selection.candidates.map(c => c.key), keys);
  assert.deepEqual(inspected.card_refs.map(c => c.key), keys);
  assert.ok(inspected.player.combat.value.draw.value.groups.some(group => replayParameter(group.description)?.value.value.value === 2));
  assert.deepEqual(inspected.player.combat.value.draw.value.sequence, unknown);
  const unverified = make(keys, false);
  assert.ok(cliObservationGaps(readCliDecision(unverified), project(unverified))
    .some(gap => gap.code === 'draw_selection_display_order_not_provided'));
});

test('deck groups use canonical UTF-8 order while the panel keeps its original order', () => {
  const bmp = 'CARD.TEST_\uE000';
  const supplementary = 'CARD.TEST_\u{10000}';
  const definitions = [supplementary, bmp, supplementary];
  const frame = combatFrame({
    cards: definitions.map((kind, index) => card('deck-' + index, 'deck', { kind })),
  }, { player: { deck: definitions.map(id => ({ id })) } });
  const deck = project(frame).player.deck.value.value;
  assert.deepEqual(deck.groups.map(({ description, count }) => [description.definition.value, count]),
    [[bmp, 1], [supplementary, 2]]);
  assert.deepEqual(deck.display_order, known([1, 0, 1]));
});

test('only grouped selectable instances get published references', () => {
  const frame = decisionFrame('card_select', {
    cards: [card('selectable', 'deck'), card('unclickable', 'deck')],
    prompt: { kind: 'card_select', source: 'CARD.TEST', min_select: 1, max_select: 1,
      selection_order_schema: 'autospire-selection-order-v3', selection_ui: 'grid', selection_order: 'unordered',
      parameter_role: 'selected', cancelable: true, allow_repeated: false,
      candidates: [{ ref: 'selectable', index: 0 }] },
  }, { player: { deck: [{ id: 'CARD.STRIKE_IRONCLAD' }, { id: 'CARD.STRIKE_IRONCLAD' }] } });
  const observation = project(frame);
  assert.deepEqual(observation.scene.selection.candidates, [{ kind: 'reference', key: 'selectable' }]);
  assert.deepEqual(observation.scene.selection.source, known('CARD.TEST'));
  assert.equal(observation.card_refs.length, 1);
  assert.equal(observation.card_refs[0].key, 'selectable');
  assert.deepEqual(observation.player.deck.value.value.display_order, known([0, 0]));
  assert.equal(observation.player.deck.value.value.groups[0].count, 2);
});

test('current highlights, status-card intent and enchantment state remain separate', () => {
  const enchantment = { ref: 'enchantment', kind: 'ENCHANTMENT.VIGOROUS', amount: 0, status: 'Enabled',
    description_key: 'VIGOROUS.description', stats_availability: 'known', stats: [{
      scope: 'instance', source_ref: 'enchantment', field_key: 'Amount', namespace: 'sts2.enchantment_description',
      native_type: 'System.Decimal', availability: 'known', value: '0', target_ref: null, preview_kind: 'none',
    }] };
  const frame = combatFrame({
    enemies: [{ ref: 'berserker', index: 0, kind: 'MONSTER.BERSERKER', hp_visibility: 'numbers', hp: 8,
      max_hp: 8, intents: [{ type: 'StatusCard', card_count: 3 }] }],
    pets: [{ ref: 'osty', kind: 'MONSTER.OSTY', alive: true, hp_visibility: 'numbers', hp: 4, max_hp: 6 }],
    cards: [card('a', 'hand', { index: 0, target_type: 'Self', target_highlights: ['player'], enchantment }),
      card('b', 'hand', { index: 1, target_type: 'Osty', target_highlights: ['osty'],
        enchantment: { ...enchantment, ref: 'other-enchantment', status: 'Disabled', stats: [] } })],
  });
  const observation = project(frame);
  const [self, pet] = observation.player.combat.value.hand.value.map(card => card.description);
  assert.deepEqual(self.target_highlights, known([{ kind: 'player' }]));
  assert.deepEqual(pet.target_highlights, known([{ kind: 'creature', key: 'osty' }]));
  assert.deepEqual(pet.previews, absent);
  assert.deepEqual(self.enchantment.value.status, known('Enabled'));
  assert.deepEqual(pet.enchantment.value.status, known('Disabled'));
  assert.deepEqual(self.enchantment.value.description_parameters.value[0].value, known({ kind: 'decimal', value: '0' }));
  assert.deepEqual(observation.scene.battle.value.enemies.value[0].intents.value[0].status_card_count, known(3));
  frame.autospire.cards[1].target_highlights[0] = 'private';
  assert.throws(() => project(frame), /highlight references a nonpublic creature/);
});

test('native hand cost publishes X payment and exact upgrade parameters', () => {
  const frame = combatFrame({ cards: [card('x', 'hand', { index: 0, cost: 2, cost_kind: 'x',
    stats: [{ field_key: 'Damage', namespace: 'sts2.dynamic_vars', source_ref: 'x', native_type: 'DamageVar',
      scope: 'instance_base', availability: 'known', target_ref: null, value: '6' }],
  })] }, { hand: [{ index: 0, id: 'CARD.STRIKE_IRONCLAD',
    after_upgrade: { stats_encoding: 'decimal_number_with_overrides_v1', stats: { damage: 8 } } }] });
  const observation = project(frame);
  const visible = observation.player.combat.value.hand.value[0].description;
  assert.deepEqual(visible.cost.amount, known(2));
  assert.equal(visible.views.value[0].certainty, 'canonical_preview');
  assert.deepEqual(visible.views.value[0].card.parameters.instance_base.value[0].value,
    known({ kind: 'decimal', value: '8' }));
  assert.ok(!cliObservationGaps(readCliDecision(frame), observation).some(gap => gap.code === 'current_x_payment_not_provided'));
  frame.autospire.cards[0].after_upgrade = frame.hand[0].after_upgrade;
  const exact = project(frame);
  assert.equal(exact.player.combat.value.hand.value[0].description.views.value[0].certainty, 'exact_preview');
});

test('unknown hand star-X payment is diagnosed even when energy cost is fixed', () => {
  const frame = combatFrame({ cards: [card('star-x', 'hand', { index: 0, star_cost_kind: 'x', star_cost: null })] });
  const hidden = project(frame);
  assert.deepEqual(hidden.player.combat.value.hand.value[0].description.star_cost.amount, unknown);
  assert.ok(cliObservationGaps(readCliDecision(frame), hidden).some(gap => gap.code === 'current_x_payment_not_provided'));
  frame.autospire.cards[0].star_cost = 0;
  const current = project(frame);
  assert.deepEqual(current.player.combat.value.hand.value[0].description.star_cost.amount, known(0));
  assert.ok(!cliObservationGaps(readCliDecision(frame), current).some(gap => gap.code === 'current_x_payment_not_provided'));
});

test('ordinary offer and inventory details use the published object or slot and omit sold stock', () => {
  const source = decisionFrame('shop', {
    relics: [{ ref: 'owned-relic', kind: 'RELIC.ANCHOR' }],
    potions: [{ ref: 'owned-potion', kind: 'POTION.FRUIT_JUICE', index: 1, slot: 1 }],
    choices: [
      { ref: 'relic-offer', kind: 'RELIC.BAG_OF_MARBLES', offer_kind: 'relic', definition_id: 'RELIC.BAG_OF_MARBLES',
        index: 2, action: 'buy_relic', argument: 'relic_index', enabled: false, price: 150 },
      { ref: 'leave', kind: 'leave_room', index: 0, action: 'leave_room', argument: null, enabled: true },
    ],
    legal_actions: [sendable('leave_room', {}, [{ role: 'choice', ref: 'leave' }])],
  }, { player: { deck: [], relics: [{ name: 'Anchor', description: 'Start with [gold]Block[/gold].' }],
    potions: [{ index: 1, slot: 1, name: 'Fruit Juice' }] } }, { relics: [
    { index: 1, is_stocked: false, name: 'Sold' }, { index: 2, is_stocked: true, name: 'Bag of Marbles' },
  ] });
  const observation = project(source);
  const details = observation.inspections.value;
  assert.deepEqual(details.map(row => row.subject), [
    { kind: 'relic', index: 0 }, { kind: 'object', key: 'owned-potion' }, { kind: 'object', key: 'relic-offer' },
  ]);
  assert.deepEqual(details.map(row => row.content.value.title.value[0].text), ['Anchor', 'Fruit Juice', 'Bag of Marbles']);
  assert.equal(details[0].content.value.description.value[1].emphasis, 'highlight');
  const policy = structuredClone(source);
  for (const row of [...policy.player.relics, ...policy.player.potions, ...policy.relics]) {
    delete row.name;
    delete row.description;
  }
  assert.deepEqual(project(policy).inspections, absent);
  source.player.potions[0].slot = 0;
  assert.throws(() => project(source), /different slot/);
});

function shopStockFixture(cheapIndex = 4) {
  const soldIndex = cheapIndex === 4 ? 0 : 4;
  const choice = (ref, kind, id, index, price, enabled, card) => ({
    ref, kind: id, definition_id: id, offer_kind: kind, index, price, enabled,
    action: 'buy_' + kind, argument: kind + '_index', ...(card && { card }),
  });
  const choices = [
    choice('card-entry', 'card', 'CARD.STRIKE_IRONCLAD', 2, 18, true, 'card-figure'),
    choice('expensive', 'potion', 'POTION.FIRE_POTION', 1, 50, false),
    choice('cheap', 'potion', 'POTION.FIRE_POTION', cheapIndex, 20, true),
    { ref: 'leave', kind: 'leave_room', index: 0, action: 'leave_room', argument: null, enabled: true },
  ];
  return decisionFrame('shop', {
    choices, cards: [card('card-figure', 'offer')],
    legal_actions: [
      sendable('buy_card', { card_index: 2 }, [{ role: 'shop_entry', ref: 'card-entry' }]),
      sendable('buy_potion', { potion_index: cheapIndex }, [{ role: 'shop_entry', ref: 'cheap' }]),
      sendable('leave_room', {}, [{ role: 'choice', ref: 'leave' }]),
    ],
  }, { player: { deck: [], gold: 30 } }, {
    cards: [{ index: 2, is_stocked: true, on_sale: true, cost: 18, name: 'Strike' }],
    relics: [{ index: 0, is_stocked: false, cost: 777, name: 'sold relic marker' }],
    potions: [
      { index: cheapIndex, is_stocked: true, cost: 20, name: 'Fire Potion' },
      { index: soldIndex, is_stocked: false, cost: 888, name: 'sold potion marker' },
      { index: 1, is_stocked: true, cost: 50, name: 'Fire Potion' },
    ],
  });
}

function withoutShopLabels(frame) {
  frame = structuredClone(frame);
  for (const row of [...(frame.cards ?? []), ...(frame.relics ?? []), ...(frame.potions ?? [])]) {
    delete row.name;
    delete row.description;
  }
  return frame;
}

test('shop ordinals distinguish identical offers and sold slots in frames with and without display labels', () => {
  function read(frame) {
    const decision = readCliDecision(frame), binding = bindCliActions(decision);
    return { observation: projectCliObservation(decision, binding), binding, decision };
  }
  for (const wire of [value => value, withoutShopLabels]) {
    const { observation, binding, decision } = read(wire(shopStockFixture()));
    assert.deepEqual(observation.scene.slots, {
      cards: known([{ ordinal: 2, stocked: true, entry: 'card-entry' }]),
      relics: known([{ ordinal: 0, stocked: false }]),
      potions: known([{ ordinal: 0, stocked: false },
        { ordinal: 1, stocked: true, entry: 'expensive' }, { ordinal: 4, stocked: true, entry: 'cheap' }]),
    });
    const entries = new Map(observation.scene.entries.value.map(entry => [entry.key, entry]));
    assert.deepEqual(entries.get('card-entry').on_sale, known(true));
    assert.deepEqual(entries.get('expensive').enabled, known(false));
    assert.deepEqual(entries.get('expensive').price, known(50));
    assert.deepEqual(entries.get('cheap').enabled, known(true));
    assert.deepEqual(entries.get('cheap').price, known(20));
    assert.deepEqual(binding.route({ operation: 'buy', shop_entry: 'cheap' }, decision.revision),
      { cmd: 'action', action: 'buy_potion', args: { potion_index: 4 } });
    assert.equal(binding.route({ operation: 'buy', shop_entry: 'expensive' }, decision.revision), null);
    const moved = read(wire(shopStockFixture(0)));
    assert.notDeepEqual(moved.observation.scene.slots, observation.scene.slots);
    assert.deepEqual(moved.observation.scene.entries, observation.scene.entries);
    assert.deepEqual(moved.binding.actions, binding.actions);
    assert.deepEqual(moved.binding.route({ operation: 'buy', shop_entry: 'cheap' }, moved.decision.revision),
      { cmd: 'action', action: 'buy_potion', args: { potion_index: 0 } });
    assert.doesNotMatch(JSON.stringify(observation), /sold relic marker|sold potion marker|\b777\b|\b888\b/);
  }
});

test('shop distinguishes sold stock, explicitly empty shelves and unavailable shelves', () => {
  const frame = shopStockFixture();
  frame.autospire.cards = [];
  frame.autospire.choices = frame.autospire.choices.slice(-1);
  frame.autospire.legal_actions = frame.autospire.legal_actions.slice(-1);
  frame.cards = [{ index: 2, is_stocked: false, on_sale: true }];
  frame.potions = [{ index: 4, is_stocked: false }];
  frame.relics = [];
  for (const wire of [value => value, withoutShopLabels]) {
    const scene = project(wire(frame)).scene;
    assert.deepEqual(scene.slots, { cards: known([{ ordinal: 2, stocked: false }]),
      relics: known([]), potions: known([{ ordinal: 4, stocked: false }]) });
    assert.deepEqual(scene.entries, known([{ kind: 'exit', key: 'leave', enabled: known(true) }]));
  }
  delete frame.cards;
  delete frame.potions;
  assert.deepEqual(project(frame).scene.slots, { cards: absent, potions: absent, relics: known([]) });
});

test('shop refuses stocked and sold contradictions, mismatched definitions and impossible price pairing', () => {
  const withChange = change => {
    const frame = shopStockFixture();
    change(frame);
    return project(frame);
  };
  assert.throws(() => withChange(frame => { frame.potions[0].is_stocked = false; }), /stock disagrees/);
  assert.throws(() => withChange(frame => { frame.potions[1].is_stocked = true; }), /stock disagrees/);
  assert.throws(() => withChange(frame => { frame.potions.shift(); }), /offer has no published slot/);
  assert.throws(() => withChange(frame => { frame.potions[0].cost++; }), /price disagrees/);
  assert.throws(() => withChange(frame => { frame.autospire.choices[1].kind = 'POTION.BLOCK_POTION'; }), /identity/);
  assert.throws(() => withChange(frame => { frame.autospire.cards[0].kind = 'CARD.BASH'; }), /offer definition/);
  assert.throws(() => withChange(frame => { frame.potions[1].index = frame.potions[0].index; }), /duplicate index/);
});

const nativeShopSlots = process.env.AUTOSPIRE_SHOP_SLOTS_FIXTURE;
test('native shop purchases clear exactly the purchased slots in ordinary and policy observations', {
  skip: !nativeShopSlots && 'Set AUTOSPIRE_SHOP_SLOTS_FIXTURE to a native shop-purchase capture',
}, () => {
  const { captures } = parseObservationFixture(readFileSync(nativeShopSlots, 'utf8'));
  assert.deepEqual(captures.map(capture => capture.mode), ['ordinary', 'policy']);
  for (const { before, after, purchased, mode } of captures) {
    const assets = createSharedAssetStore();
    function read(frame, revision) {
      const decision = readCliDecision(frame), binding = bindCliActions(decision);
      assert.equal(binding.kind, 'active');
      const observation = projectCliObservation(decision, binding);
      const snapshot = { schema: 'scene-action-v2', decision: { run_id: mode, revision },
        catalog_id: 'a'.repeat(64), publication_id: 'b'.repeat(64), observation, actions: binding.actions };
      const compacted = assets.writeSnapshot(snapshot);
      assert.deepEqual(assets.readSnapshot(JSON.parse(JSON.stringify(compacted.snapshot))), snapshot);
      return { observation, binding, revision: decision.revision };
    }
    const start = read(before, 1), finish = read(after, 2);
    assert.deepEqual(purchased.map(([kind]) => kind), ['card', 'relic', 'potion']);
    for (const [kind, ordinal, entry] of purchased) {
      const shelf = kind + 's';
      assert.deepEqual(start.observation.scene.slots[shelf].value.find(slot => slot.ordinal === ordinal),
        { ordinal, stocked: true, entry });
      assert.deepEqual(finish.observation.scene.slots[shelf].value.find(slot => slot.ordinal === ordinal),
        { ordinal, stocked: false });
      assert.deepEqual(start.binding.route({ operation: 'buy', shop_entry: entry }, start.revision),
        { cmd: 'action', action: 'buy_' + kind, args: { [kind + '_index']: ordinal } });
      assert.equal(finish.binding.route({ operation: 'buy', shop_entry: entry }, finish.revision), null);
    }
    const remaining = finish.observation.scene.entries.value.filter(row => ['card', 'relic', 'potion'].includes(row.kind));
    assert.ok(remaining.length > 0 && remaining.every(row => row.enabled.value === false));
  }
});

test('ordinary combat text attaches to the visible enemy, powers and orb', () => {
  const frame = combatFrame({
    enemies: [{ ref: 'foe', index: 0, kind: 'MONSTER.TEST', hp_visibility: 'numbers', hp: 8, max_hp: 8 }],
    effects: [{ ref: 'my-effect', owner: 'player', kind: 'POWER.FIRST' },
      { ref: 'their-effect', owner: 'foe', kind: 'POWER.SECOND' }],
    orbs: [{ ref: 'orb', kind: 'ORB.FROST', position: 0, passive: 2, evoke: 5 }],
  }, { enemies: [{ index: 0, name: 'Foe', powers: [{ name: 'Enemy effect' }] }] });
  frame.player_powers = [{ name: 'Player effect' }];
  frame.orbs = [{ index: 0, name: 'Frost' }];
  const details = project(frame).inspections.value;
  assert.deepEqual(details.map(row => row.subject), [
    { kind: 'object', key: 'foe' }, { kind: 'power', owner: { kind: 'player' }, index: 0 },
    { kind: 'power', owner: { kind: 'creature', key: 'foe' }, index: 0 }, { kind: 'orb', index: 0 },
  ]);
  assert.deepEqual(details.map(row => row.content.value.title.value[0].text), ['Foe', 'Player effect', 'Enemy effect', 'Frost']);
});

test('Osty text and normal previews bind to public combat targets by reference', () => {
  const stat = (target_ref, value) => ({
    namespace: 'sts2.dynamic_vars', field_key: 'Amount', native_type: 'System.Int32',
    source_ref: 'preview-card', scope: 'targeted_preview', preview_kind: 'normal',
    availability: 'known', value: String(value), target_ref,
  });
  const frame = combatFrame({
    cards: [card('preview-card', 'hand', { index: 0, stats: [
      stat('player', 1), stat('osty', 2), stat('enemy', 3), stat('dead-pet', 4), stat('unpublished', 5),
    ], damage_by_target: [{ target_index: 0, target_ref: 'enemy', damage: 3 }] })],
    enemies: [{ ref: 'enemy', index: 0 }],
    pets: [{ ref: 'osty', kind: 'MONSTER.OSTY', alive: true },
      { ref: 'dead-pet', kind: 'MONSTER.OTHER', alive: false }],
  }, { osty: { ref: 'osty', name: 'Osty' } });
  const current = project(frame);
  assert.deepEqual(current.inspections.value[0].subject, { kind: 'object', key: 'osty' });
  assert.equal(current.inspections.value[0].content.value.title.value[0].text, 'Osty');
  const previews = current.player.combat.value.hand.value[0].description.previews.value;
  assert.deepEqual(previews.map(row => row.target), [
    { kind: 'player' }, { kind: 'creature', key: 'osty' }, { kind: 'creature', key: 'enemy' },
    { kind: 'creature', key: 'enemy' },
  ]);
  assert.deepEqual(previews.slice(0, 3).map(row => row.parameters.value[0].value.value.value), [1, 2, 3]);
  assert.deepEqual(previews.at(-1).attack_summary.value.per_hit, known(3));
  const policy = structuredClone(frame);
  delete policy.osty.name;
  assert.deepEqual(project(policy).inspections, absent);
  frame.osty.ref = 'stale';
  assert.deepEqual(project(frame).inspections, absent);
  frame.autospire.cards[0].stats = [stat('unpublished', 5)];
  delete frame.autospire.cards[0].damage_by_target;
  assert.deepEqual(project(frame).player.combat.value.hand.value[0].description.previews, absent);
});

test('a same-decision map query supplies a second Boss label without creating a route', () => {
  const previous = { ref: 'past', row: 0, col: 3, kind: 'Ancient', current: false, visited: true,
    children: ['first'] };
  const bosses = [
    { ref: 'first', row: 16, col: 3, kind: 'Boss', current: false, visited: false,
      children: [], encounter_id: 'ENCOUNTER.FIRST_BOSS' },
    { ref: 'second', row: 17, col: 3, kind: 'Boss', current: false, visited: false,
      children: [], encounter_id: 'ENCOUNTER.SECOND_BOSS' },
  ];
  const frame = combatFrame({
    map: [previous, ...bosses],
  }, { context: { act: 3, act_id: 'ACT.EXAMPLE', floor: 1, room_type: 'Monster',
    boss: { id: 'FIRST_BOSS', name: 'First Boss' } } });
  const query = { type: 'map', rows: [[{ row: 0, col: 3, type: 'Ancient', current: false, visited: true,
    children: [{ row: 16, col: 3 }] }]], current_coord: null, context: frame.context,
    boss: { row: 16, col: 3, type: 'Boss', id: 'FIRST_BOSS', name: 'First Boss' },
    second_boss: { row: 17, col: 3, type: 'Boss', id: 'SECOND_BOSS', name: 'Second Boss' } };
  const decision = readCliDecision(frame);
  const binding = bindCliActions(decision);
  const withMap = projectCliObservation(decision, binding, { mapQuery: query });
  const unqueried = project(frame);
  assert.deepEqual(withMap.scene.map.value.layout, unqueried.scene.map.value.layout);
  assert.equal(binding.scene.type, 'combat');
  assert.ok(binding.route({ operation: 'end_turn' }, decision.revision));
  assert.equal(binding.route({ operation: 'travel', destination: { row: 17, col: 3 } }, decision.revision), null);
  assert.equal(Object.hasOwn(withMap.scene.map.value, 'history'), false);
  const extra = withMap.inspections.value.at(-1);
  assert.deepEqual(extra.subject, { kind: 'map_node', position: { row: 17, col: 3 } });
  assert.equal(extra.content.value.title.value[0].text, 'Second Boss');
  assert.ok(!unqueried.inspections.value.some(row => row.subject?.position?.row === 17));
  assert.deepEqual(JSON.parse(JSON.stringify(withMap)), withMap);
  assert.throws(() => project(frame, undefined, { mapQuery: { ...query, context: { ...query.context, floor: 2 } } }),
    /map query disagrees/);
  assert.throws(() => project(frame, undefined, { mapQuery: {
    ...query, second_boss: { ...query.second_boss, id: 'FUTURE_BOSS' },
  } }), /map query boss disagrees/);
  const unlabelledFrame = structuredClone(frame);
  unlabelledFrame.context.boss.name = null;
  const unlabelledQuery = { ...query,
    boss: { ...query.boss, name: null }, second_boss: { ...query.second_boss, name: null } };
  const unlabelledView = project(unlabelledFrame, undefined, { mapQuery: unlabelledQuery });
  assert.deepEqual(unlabelledView.scene.map, withMap.scene.map);
  assert.equal(unlabelledView.inspections.state, 'not_provided');
});

test('map quest icons are a current overlay with an independent, reusable layout and travel domain', () => {
  const map = [
    { ref: 'start', row: 0, col: 3, kind: 'Ancient', visited: true, current: true,
      children: ['marked', 'clear'], quest_marker_visible: false },
    { ref: 'marked', row: 1, col: 2, kind: 'Monster', visited: false, current: false,
      children: ['boss'], quest_marker_visible: true },
    { ref: 'clear', row: 1, col: 4, kind: 'Treasure', visited: false, current: false,
      children: ['boss'], quest_marker_visible: false },
    { ref: 'boss', row: 2, col: 3, kind: 'Boss', visited: false, current: false,
      children: [], quest_marker_visible: false, encounter_id: 'ENCOUNTER.EXAMPLE' },
  ];
  const position = ({ row, col }) => ({ row, col });
  const travel = { operation: 'travel', destination: position(map[1]) };
  const frame = decisionFrame('map_select', { map, legal_actions: [
    sendable('select_map_node', travel.destination, [{ role: 'map_node', ref: 'marked' }]),
  ] });
  function queryNode(row) {
    return { ...position(row), type: row.kind, quest_marker_visible: row.quest_marker_visible };
  }
  const query = { type: 'map', rows: [map.slice(1, 3).map(row => ({
    ...queryNode(row), visited: row.visited, current: row.current, children: [position(map[3])],
  }))], current_coord: position(map[0]), context: frame.context, map_history: [],
  start: queryNode(map[0]), boss: { ...queryNode(map[3]), id: 'EXAMPLE' } };
  const old = structuredClone(frame);
  for (const node of old.autospire.map) delete node.quest_marker_visible;
  assert.deepEqual(project(old).scene.map.value.quest_markers, absent);
  assert.throws(() => project(old, undefined, { mapQuery: query }), /map query node disagrees/);
  const cleared = structuredClone(frame);
  cleared.autospire.revision = 'cleared';
  cleared.autospire.map[1].quest_marker_visible = false;
  assert.deepEqual(project(cleared).scene.map.value.quest_markers, known([]));

  const privateData = structuredClone(frame);
  Object.assign(privateData.autospire.map[1], { quest_ids: ['PRIVATE_QUEST'], quest_count: 53 });
  assert.deepEqual(project(privateData), project(frame));
  const malformed = structuredClone(frame);
  malformed.autospire.map[1].quest_marker_visible = 1;
  assert.throws(() => project(malformed), /invalid map quest marker visibility/);
  delete malformed.autospire.map[1].quest_marker_visible;
  assert.throws(() => project(malformed), /incomplete map quest marker publication/);

  let layoutId;
  const raw = frame, mapQuery = query;
  const decision = readCliDecision(raw);
  const binding = bindCliActions(decision);
  const observation = projectCliObservation(decision, binding, { mapQuery });
  assert.deepEqual(observation.scene.map.value.quest_markers, known([{ row: 1, col: 2 }]));
  assert.deepEqual(observation.scene.map.value.layout, project(raw).scene.map.value.layout);
  assert.throws(() => project(raw, undefined, { mapQuery: { ...mapQuery, rows: [[
    { ...mapQuery.rows[0][0], quest_marker_visible: false }, mapQuery.rows[0][1],
  ]] } }), /map query node disagrees/);
  assert.throws(() => project(raw, undefined, { mapQuery: { ...mapQuery, rows: [[mapQuery.rows[0][0]]] } }),
    /map query quest marker coverage/);
  assert.throws(() => project(raw, undefined, { mapQuery: { ...mapQuery, start: undefined } }), /map query start/);
  assert.throws(() => project(raw, undefined, { mapQuery: {
    ...mapQuery, boss: { ...mapQuery.boss, quest_marker_visible: true },
  } }), /map query boss disagrees/);

  const coldStore = createSharedAssetStore();
  const snapshot = { schema: 'scene-action-v2', decision: { run_id: 'map-quest', revision: 0 },
    catalog_id: '7'.repeat(64), publication_id: '8'.repeat(64), observation, actions: binding.actions };
  const packed = coldStore.writeSnapshot(snapshot);
  const stored = JSON.parse(JSON.stringify(packed));
  const restored = createSharedAssetStore({ assets: stored.assets }).readSnapshot(stored.snapshot);
  assert.deepEqual(restored, snapshot);
  const codec = compileActionCodec(restored);
  assert.deepEqual(binding.route(codec.decode(codec.encode(travel)), decision.revision).args, travel.destination);
  assert.equal(codec.encode({ operation: 'travel', destination: position(map[2]) }), null);
  const clearedDecision = readCliDecision(cleared);
  const clearedBinding = bindCliActions(clearedDecision);
  const clearedSnapshot = { ...snapshot, decision: { ...snapshot.decision, revision: 1 },
    observation: projectCliObservation(clearedDecision, clearedBinding), actions: clearedBinding.actions };
  assert.deepEqual(clearedSnapshot.actions, snapshot.actions);
  layoutId ??= stored.snapshot.observation.scene.map.value.layout.id;
  assert.equal(coldStore.writeSnapshot(clearedSnapshot).snapshot.observation.scene.map.value.layout.id, layoutId);
});

test('the Ancient start widget publishes a verified icon identity as part of the reusable map layout', () => {
  const frame = decisionFrame('map_select', { map: [
    { ref: 'start', row: 0, col: 3, kind: 'Ancient', visited: false, current: false,
      children: ['next'], quest_marker_visible: false, ancient_icon_id: 'EVENT.PAEL' },
    { ref: 'next', row: 1, col: 3, kind: 'Monster', visited: false, current: false, children: [],
      quest_marker_visible: false },
  ], legal_actions: [sendable('select_map_node', { row: 0, col: 3 }, [{ role: 'map_node', ref: 'start' }])],
  }, { context: { act: 2, floor: 0, ascension: 0, room_type: 'Map' } });
  const query = {
    type: 'map', context: frame.context, current_coord: null, map_history: [],
    start: { row: 0, col: 3, type: 'Ancient', quest_marker_visible: false, ancient_icon_id: 'EVENT.PAEL' },
    rows: [[{ row: 1, col: 3, type: 'Monster', visited: false, current: false, children: [], quest_marker_visible: false }]],
  };
  const legacy = structuredClone(frame);
  delete legacy.autospire.map[0].ancient_icon_id;
  legacy.autospire.selected_ancient = 'EVENT.PAEL';
  const nodes = observation => observation.scene.map.value.layout.value.nodes;
  const old = project(legacy);
  assert.deepEqual(nodes(old)[0].ancient_icon_id, absent);
  assert.equal(nodes(old)[1].ancient_icon_id, undefined);
  assert.throws(() => project(frame, undefined, { mapQuery: { ...query, start: {
    ...query.start, ancient_icon_id: 'EVENT.VAKUU',
  } } }), /map query start disagrees/);
  assert.throws(() => project(legacy, undefined, { mapQuery: query }), /map query start disagrees/);
  for (const id of [null, 'PAEL', 'EVENT.TRIAL']) {
    const bad = structuredClone(frame);
    bad.autospire.map[0].ancient_icon_id = id;
    assert.throws(() => project(bad), /invalid Ancient starting map icon/);
  }
  const nonStart = structuredClone(legacy);
  Object.assign(nonStart.autospire.map[1], { kind: 'Ancient', ancient_icon_id: 'EVENT.PAEL' });
  assert.throws(() => project(nonStart), /invalid Ancient starting map icon/);
  const duplicate = structuredClone(frame);
  duplicate.autospire.map.push({ ...duplicate.autospire.map[0], ref: 'duplicate', col: 4 });
  assert.throws(() => project(duplicate), /invalid Ancient starting map icon/);
  const wrongKind = structuredClone(frame);
  wrongKind.autospire.map[0].kind = 'Monster';
  assert.throws(() => project(wrongKind), /invalid Ancient starting map icon/);
  delete wrongKind.autospire.map[0].ancient_icon_id;
  assert.equal(nodes(project(wrongKind))[0].ancient_icon_id, undefined);

  const raw = frame, mapQuery = query;
  const decision = readCliDecision(raw);
  const binding = bindCliActions(decision);
  const observation = projectCliObservation(decision, binding, { mapQuery });
  assert.deepEqual(nodes(observation)[0].ancient_icon_id, known('EVENT.PAEL'));
  assert.deepEqual(nodes(observation)[0].encounter, inapplicable);
  assert.deepEqual(observation.inspections, old.inspections);
  const snapshot = { schema: 'scene-action-v2', decision: { run_id: 'map-icon', revision: 0 },
    catalog_id: '7'.repeat(64), publication_id: '8'.repeat(64), observation, actions: binding.actions };
  const store = createSharedAssetStore();
  const saved = JSON.parse(JSON.stringify(store.writeSnapshot(snapshot)));
  assert.deepEqual(createSharedAssetStore({ assets: saved.assets }).readSnapshot(saved.snapshot), snapshot);
  const layoutId = packed => packed.snapshot.observation.scene.map.value.layout.id;
  const changed = structuredClone(raw);
  changed.autospire.map[0].visited = true;
  changed.autospire.map[0].current = true;
  changed.autospire.map[1].quest_marker_visible = true;
  const dynamic = store.writeSnapshot({ ...snapshot, observation: project(changed) });
  assert.equal(layoutId(dynamic), layoutId(saved));
  changed.autospire.map[0].ancient_icon_id = 'EVENT.VAKUU';
  assert.notEqual(layoutId(store.writeSnapshot({ ...snapshot, observation: project(changed) })), layoutId(saved));
  const codec = compileActionCodec(snapshot);
  const travel = { operation: 'travel', destination: { row: 0, col: 3 } };
  assert.deepEqual(binding.route(codec.decode(codec.encode(travel)), decision.revision),
    decision.publication.legal_actions[0].command);
});

const nativeAncientIcon = process.env.AUTOSPIRE_OBSERVATION_ANCIENT_ICON_FIXTURE;
test('native Neow start icon agrees with the same-decision query',
  { skip: !nativeAncientIcon }, () => {
    const { captures } = parseObservationFixture(readFileSync(nativeAncientIcon, 'utf8'));
    const start = { row: 0, col: 3 };
    for (const { frame, query, cached } of captures) {
      assert.deepEqual(cached, frame);
      assert.equal(query.start.ancient_icon_id, 'EVENT.NEOW');
      const decision = readCliDecision(frame);
      const binding = bindCliActions(decision);

      const observation = projectCliObservation(decision, binding, { mapQuery: query });
      const layout = observation.scene.map.value.layout;
      assert.deepEqual(layout, project(cached).scene.map.value.layout);
      const iconNodes = layout.value.nodes.filter(node => node.ancient_icon_id?.state === 'known');
      assert.equal(iconNodes.length, 1);
      assert.deepEqual(iconNodes[0].position, start);
      assert.deepEqual(iconNodes[0].ancient_icon_id, known('EVENT.NEOW'));
      assert.deepEqual(iconNodes[0].encounter, inapplicable);
      assert.ok(!(observation.inspections.value ?? []).some(({ subject }) =>
        subject?.kind === 'map_node' && subject.position.row === start.row && subject.position.col === start.col));

      const snapshot = { schema: 'scene-action-v2', decision: { run_id: 'native-map-icon', revision: 0 },
        catalog_id: '7'.repeat(64), publication_id: '8'.repeat(64), observation, actions: binding.actions };
      const stored = JSON.parse(JSON.stringify(createSharedAssetStore().writeSnapshot(snapshot)));
      const restored = createSharedAssetStore({ assets: stored.assets }).readSnapshot(stored.snapshot);
      assert.deepEqual(restored, snapshot);
      const codec = compileActionCodec(restored);
      for (const { command } of decision.publication.legal_actions) {
        const action = { operation: 'travel', destination: { row: command.args.row, col: command.args.col } };
        assert.deepEqual(binding.route(codec.decode(codec.encode(action)), decision.revision), command);
      }
    }
  });

const nativeMapMarkers = process.env.AUTOSPIRE_OBSERVATION_MAP_QUEST_FIXTURE;
test('native Fur Coat markers agree across both map reads and preserve the shared layout and travel routes',
  { skip: !nativeMapMarkers }, () => {
    const { captures } = parseObservationFixture(readFileSync(nativeMapMarkers, 'utf8'));
    for (const { before, beforeQuery, beforeCached, after, afterQuery, afterCached } of captures) {
      assert.deepEqual(beforeCached, before);
      assert.deepEqual(afterCached, after);
      assert.deepEqual(after.autospire.legal_actions, before.autospire.legal_actions);
      const store = createSharedAssetStore();
      const assets = [];
      const layouts = [];
      for (const [revision, [frame, mapQuery, count]] of [[before, beforeQuery, 0], [after, afterQuery, 8]].entries()) {
        const decision = readCliDecision(frame);
        const binding = bindCliActions(decision);

        const observation = projectCliObservation(decision, binding, { mapQuery });
        const map = observation.scene.map.value;
        assert.equal(map.layout.value.nodes.length, 62);
        assert.equal(map.quest_markers.state, 'known');
        assert.equal(map.quest_markers.value.length, count);
        assert.deepEqual(project(frame).scene.map.value.quest_markers, map.quest_markers);
        for (const { row, col } of map.quest_markers.value) {
          assert.ok(frame.autospire.map.some(node => node.row === row && node.col === col && node.quest_marker_visible === true));
        }
        const snapshot = { schema: 'scene-action-v2', decision: { run_id: 'native-map-quest', revision },
          catalog_id: '7'.repeat(64), publication_id: '8'.repeat(64), observation, actions: binding.actions };
        const stored = JSON.parse(JSON.stringify(store.writeSnapshot(snapshot)));
        assets.push(...stored.assets);
        layouts.push(stored.snapshot.observation.scene.map.value.layout.id);
        const restored = createSharedAssetStore({ assets }).readSnapshot(stored.snapshot);
        assert.deepEqual(restored, snapshot);
        const codec = compileActionCodec(restored);
        for (const { command } of decision.publication.legal_actions) {
          const action = { operation: 'travel', destination: { row: command.args.row, col: command.args.col } };
          assert.deepEqual(binding.route(codec.decode(codec.encode(action)), decision.revision), command);
        }
      }
      assert.equal(layouts[0], layouts[1]);
      assert.equal(assets.filter(asset => asset.kind === 'map_layout').length, 1);
    }
  });

test('disabled parameterized entries remain visible without inventing their card domains', () => {
  const leave = { ref: 'leave', kind: 'leave_room', index: 0, argument: null, action: 'leave_room', enabled: true };
  for (const [phase, choice] of [
    ['shop', { ref: 'disabled', kind: 'remove_card', offer_kind: 'service', index: 0,
      argument: null, action: 'remove_card', enabled: false, price: 75 }],
    ['rest_site', { ref: 'disabled', kind: 'SMITH', index: 0, argument: 'option_index',
      action: 'choose_option', enabled: false, price: null }],
  ]) {
    const frame = decisionFrame(phase, {
      choices: [choice, leave], legal_actions: [sendable('leave_room', {}, [{ role: 'choice', ref: 'leave' }])],
    });
    const observation = project(frame);
    const disabled = observation.scene.entries.value.find(row => row.key === 'disabled');
    assert.deepEqual(disabled.enabled, known(false));
    assert.equal(disabled.card_argument, undefined);
    choice.enabled = true;
    assert.throws(() => project(frame), /unsupported public action domain/);
  }
});

test('bound SMITH preserves candidate identities and exact upgrade preview', () => {
  const argument = { candidates: ['target'], minimum: 1, maximum: 1, allow_repeated: false, order: 'unordered' };
  const frame = decisionFrame('rest_site', {
    choices: [{ ref: 'smith', action: 'choose_option', index: 0, kind: 'SMITH', enabled: true,
      argument: 'option_index', card_argument: argument }],
    cards: [card('target', 'deck', { after_upgrade: { cost: 0, cost_kind: 'fixed' } }), card('other', 'deck')],
    legal_actions: [sendable('choose_option', { option_index: 0 }, [{ role: 'choice', ref: 'smith' }])],
  }, { player: { deck: [{ id: 'CARD.STRIKE_IRONCLAD' }, { id: 'CARD.STRIKE_IRONCLAD' }] } });
  const decision = readCliDecision(frame);
  const binding = bindCliActions(decision);
  const observation = projectCliObservation(decision, binding);
  const actual = observation.scene.entries.value[0].card_argument;
  assert.deepEqual(actual.candidates, ['target']);
  assert.deepEqual(observation.card_refs.map(ref => ref.key), ['target']);
  assert.equal(actual.previews.value[0].card, 'target');
  assert.deepEqual(actual.previews.value[0].description.cost.amount, known(0));
  assert.deepEqual(binding.route({ operation: 'choose', control: 'submit', selected: ['smith'], cards: ['target'] },
    decision.revision), { cmd: 'action', action: 'choose_option', args: { option_index: 0, indices: '0' } });
  assert.strictEqual(observation.scene, binding.scene);
});

test('revealed treasure retains reward identities and unopened chest cannot contain relic data', () => {
  const reveal = decisionFrame('treasure', {
    rewards: [{ ref: 'r', index: 0, kind: 'relic', model_id: 'RELIC.ANCHOR', enabled: true }],
    legal_actions: ['take_reward', 'skip_reward'].map(action => sendable(action,
      { reward_index: 0 }, [{ role: 'reward', ref: 'r' }])),
  }, { treasure_stage: 'revealed' });
  assert.deepEqual(project(reveal).scene.relics[0].definition, known('RELIC.ANCHOR'));
  const closed = decisionFrame('treasure', {
    rewards: [],
    legal_actions: [sendable('open_chest')],
  }, { treasure_stage: 'unopened' });
  assert.equal(project(closed).scene.stage, 'unopened');
  closed.autospire.rewards = reveal.autospire.rewards;
  assert.throws(() => project(closed), /unopened chest exposes relics/);
});

test('crystal cells preserve confirmed emptiness, unknown contents and hidden coordinates', () => {
  const cells = Array.from({ length: 121 }, (_, index) => ({
    ref: 'cell-' + index, x: index % 11, y: Math.floor(index / 11), hidden: index !== 0,
    visible_item_kind: index === 0 ? 'empty' : null, visible_rarity: null, visible_big_gold: null,
  }));
  const tool = { ref: 'tool-1', argument: 'option_index', index: 2, action: 'choose_option',
    kind: 'DIVINE_SMALL', enabled: true, tool: 'small', cell_ref: 'cell-1' };
  const context = { grid_width: 11, grid_height: 11, divinations_remaining: 3,
    cell_visibility_source: 'fully_revealed_items' };
  const frame = decisionFrame('event_choice', {
    choices: [tool],
    legal_actions: [sendable('choose_option', { option_index: 2 }, [
      { role: 'choice', ref: 'tool-1' }, { role: 'tool', value: 'small' },
      { role: 'x', value: 1 }, { role: 'y', value: 0 },
    ])],
  }, { crystal_context: context, crystal_cells: cells }, { minigame: 'crystal_sphere' });

  assert.deepEqual(project(frame).scene.cells.slice(0, 2), [
    { x: 0, y: 0, visibility: 'revealed', item: unknown },
    { x: 1, y: 0, visibility: 'hidden' },
  ]);
  cells[0].visible_item_kind = 'potion';
  cells[0].visible_rarity = 'Rare';
  assert.deepEqual(project(frame).scene.cells[0].item, known({ kind: 'potion', rarity: known('Rare') }));
  cells[0].visible_item_kind = 'empty';
  cells[0].visible_rarity = null;
  context.cell_visibility_source = 'native_mask_border_clipped';
  const current = project(frame);
  assert.deepEqual(current.scene.cells[0].item, known({ kind: 'empty' }));
  assert.equal(Object.hasOwn(current.scene, 'appearance'), false);
  context.cell_visibility_source = 'unverified';
  assert.throws(() => project(frame), /cell visibility source/);
  context.cell_visibility_source = 'native_mask_border_clipped';
  cells[1].visible_item_kind = 'curse';
  assert.throws(() => project(frame), /hidden crystal cell/);
  cells[1].visible_item_kind = null;
  cells[2].x = 0;
  assert.throws(() => project(frame), /invalid or duplicate crystal coordinate/);
});

test('confirmed terminal is an observation, a failure or abandon is not', () => {
  const frame = decisionFrame('game_over', {}, { victory: true });
  assert.equal(project(frame).scene.result, 'victory');
  assert.throws(() => readCliDecision({ type: 'abandon_result', outcome: 'abandoned' }), /expected an sts2-cli/i);
});

test('card reward event ownership comes from the structured prompt', () => {
  const frame = decisionFrame('card_reward', {
    cards: [card('offered', 'offer')],
    prompt: { kind: 'card_reward', source: 'take_reward', min_select: 1, max_select: 1,
      candidates: [{ ref: 'offered', index: 0 }], alternatives: [] },
    legal_actions: [sendable('select_card_reward', { card_index: 0 }, [{ role: 'reward_card', ref: 'offered' }])],
  }, {}, { from_event: true });
  assert.deepEqual(project(frame).scene.from_event, absent);
  frame.autospire.prompt.from_event = 'false';
  assert.throws(() => project(frame), /invalid event reward source/);
  for (const value of [false, true]) {
    frame.from_event = frame.autospire.prompt.from_event = value;
    const scene = JSON.parse(JSON.stringify(project(frame))).scene;
    assert.deepEqual(scene.from_event, known(value));
    assert.deepEqual(scene.source, known('take_reward'));
  }
  frame.from_event = false;
  assert.throws(() => project(frame), /event reward source disagrees/);
});

test('Claws after-faces are read-only and follow the exact permanent candidate references', () => {
  const maul = {
    kind: 'CARD.MAUL', card_type: 'Attack', rarity: 'Ancient', target_type: 'AnyEnemy',
    upgrade: 0, cost_kind: 'fixed', cost: 1, star_cost_kind: 'not_applicable', star_cost: null,
    keywords: [], replay_count: 0, name: 'Maul', description: 'Deal 5 damage twice.', enchantment: null,
  };
  const candidates = [{ ref: 'plain', index: 0 }, { ref: 'enchanted', index: 1 }];
  const transform_previews = { source: 'claws_confirm_preview_v1', candidates: [
    { ref: 'plain', card: maul }, { ref: 'enchanted', card: { ...maul, enchantment: {
      kind: 'ENCHANTMENT.VIGOROUS', amount: 4, status: 'Enabled', name: 'Vigorous',
      description_key: 'VIGOROUS.description',
    } } },
  ] };
  const frame = decisionFrame('card_select', {
    cards: [card('plain', 'deck'), card('enchanted', 'deck', { kind: 'CARD.BASH' })],
    prompt: { kind: 'card_select', source: 'RELIC.CLAWS', min_select: 0, max_select: 2,
      selection_order_schema: 'autospire-selection-order-v3', selection_ui: 'grid', selection_order: 'unordered',
      parameter_role: 'selected', cancelable: false, allow_repeated: false, candidates, transform_previews },
  });
  const decision = readCliDecision(frame);
  const binding = bindCliActions(decision);
  const observation = projectCliObservation(decision, binding);
  const selection = observation.scene.selection;
  const [plain, enchanted] = selection.transform_previews.value;
  assert.deepEqual(selection.candidates.map(row => row.key), ['plain', 'enchanted']);
  assert.deepEqual([plain.card, enchanted.card], ['plain', 'enchanted']);
  assert.deepEqual(plain.description.definition, known('CARD.MAUL'));
  assert.deepEqual(plain.description.enchantment, known(null));
  const effect = enchanted.description.enchantment.value;
  assert.deepEqual(effect.definition, known('ENCHANTMENT.VIGOROUS'));
  assert.deepEqual(effect.amount, known(4));
  assert.deepEqual(effect.status, known('Enabled'));
  assert.equal(effect.title.value[0].text, 'Vigorous');
  assert.deepEqual(effect.description_key, known('VIGOROUS.description'));
  assert.deepEqual(effect.description_parameters, absent);
  assert.deepEqual(observation.card_refs.map(candidate => candidate.key), ['plain', 'enchanted']);
  assert.ok(observation.player.deck.value.value.groups.every(row => row.description.definition.value !== 'CARD.MAUL'));
  assert.deepEqual(binding.route({ operation: 'choose', control: 'submit', selected: ['enchanted'] }, decision.revision),
    { cmd: 'action', action: 'select_cards', args: { indices: '1' } });
  const snapshot = { schema: 'scene-action-v2', decision: { run_id: 'claws', revision: 0 },
    observation, actions: binding.actions };
  const store = createSharedAssetStore();
  const stored = JSON.parse(JSON.stringify(store.writeSnapshot(snapshot)));
  assert.deepEqual(createSharedAssetStore({ assets: stored.assets }).readSnapshot(stored.snapshot), snapshot);
  const saved = structuredClone(frame);
  const prompt = saved.autospire.prompt;
  prompt.transform_previews.candidates.reverse();
  assert.throws(() => project(saved), /Claws preview does not match/);
  prompt.transform_previews.candidates = [transform_previews.candidates[0], transform_previews.candidates[0]];
  assert.throws(() => project(saved), /Claws preview does not match/);
  prompt.transform_previews.candidates = [transform_previews.candidates[0]];
  assert.throws(() => project(saved), /Claws previews do not cover/);
  prompt.transform_previews = transform_previews;
  saved.autospire.cards[0].zone = 'offer';
  assert.throws(() => project(saved), /permanent deck candidate/);
  saved.autospire.cards[0].zone = 'deck';
  prompt.transform_previews = { ...transform_previews, source: 'random_transform_v1' };
  assert.ok(!Object.hasOwn(project(saved).scene.selection, 'transform_previews'));
  delete prompt.transform_previews;
  assert.ok(!Object.hasOwn(project(saved).scene.selection, 'transform_previews'));
});

test('one-based act and the published act identity are separate facts', () => {
  const room = { act: 1, floor: 1, room_type: 'Monster' };
  const first = project(combatFrame({}, { context: { ...room, act_id: 'ACT.OVERGROWTH' } }));
  const second = project(combatFrame({}, { context: { ...room, act_id: 'ACT.UNDERDOCKS' } }));
  assert.deepEqual(first.player.act, second.player.act);
  assert.notDeepEqual(first.player.act_definition, second.player.act_definition);
  const oldDefault = project(combatFrame({}, { context: { ...room, act_name: 'Underdocks' } }));
  assert.deepEqual(oldDefault.player.act_definition, absent);
  assert.equal(oldDefault.inspections.value.find(entry => entry.subject.kind === 'map').content.value.title.value[0].text, 'Underdocks');
  const oldCompact = project(combatFrame({}, { context: room }));
  assert.deepEqual(oldCompact.player.act_definition, absent);
  assert.deepEqual(oldCompact.inspections, absent);
});

test('rendered markup retains words, emphasis and icons, unresolved templates are flagged', () => {
  const frame = decisionFrame('event_choice', {
    event_page: { event_id: 'EVENT.TEST', page_key: 'PAGE', title: 'Page' },
    choices: [{ ref: 'event-option', index: 0, event_id: 'EVENT.TEST', page_key: 'PAGE', option_key: 'OPTION',
      argument: 'option_index', action: 'choose_option', enabled: true,
      description: 'Gain [blue]2[/blue] [img=18]energy_icon[/img]. [sine]Now[/sine].' }],
    legal_actions: [sendable('choose_option', { option_index: 0 }, [{ role: 'choice', ref: 'event-option' }])],
  });
  const result = project(frame);
  assert.deepEqual(result.scene.language, absent);
  assert.deepEqual(result.inspections.value[1].content.value.description.value, [
    { kind: 'text', text: 'Gain ', emphasis: 'plain' }, { kind: 'text', text: '2', emphasis: 'highlight' },
    { kind: 'text', text: ' ', emphasis: 'plain' }, { kind: 'icon', icon: 'energy_icon', label: absent },
    { kind: 'text', text: '. Now.', emphasis: 'plain' },
  ]);
  for (const language of ['en', 'zh', 'unsupported', '']) {
    frame.autospire.event_page.language = language;
    assert.deepEqual(project(frame).scene.language, known(language));
  }
  frame.autospire.choices[0].description = 'Gain {Unresolved}';
  assert.ok(cliObservationGaps(readCliDecision(frame), project(frame))
    .some(gap => gap.code === 'public_text_template_unresolved'));
});

const realFrameDirectory = process.env.AUTOSPIRE_OBSERVATION_FIXTURES;
test('native decisions preserve scene type, map and deck size in round-trip storage',
  { skip: !realFrameDirectory }, () => {
    const expected = { start: 'event', reward: 'rewards', map: 'map', combat: 'combat' };
    for (const [fixture, scene] of Object.entries(expected)) {
      const frame = parseObservationFixture(readFileSync(join(realFrameDirectory, fixture + '.json')));
      const observation = project(frame);
      assert.equal(observation.scene.type, scene);
      assert.equal(observation.scene.map.state, 'known');
      assert.equal(observation.player.deck.value.value.groups.reduce((total, group) => total + group.count, 0),
        frame.player.deck_size);
      assert.deepEqual(JSON.parse(JSON.stringify(observation)), observation);
    }
  });

const currentTrace = process.env.AUTOSPIRE_OBSERVATION_CURRENT_TRACE;
test('preserve decision-relevant wording from native frames', { skip: !currentTrace }, () => {
  const rows = readFileSync(currentTrace, 'utf8').trim().split('\n').map(parseObservationFixture);
  const event = rows.find(row => row.frame?.autospire?.event_page?.event_id === 'EVENT.NEOW').frame;
  const eventObservation = project(event);
  assert.deepEqual(eventObservation.scene.language, known('en'));
  const text = eventObservation.inspections.value.filter(row => row.content)
    .flatMap(row => row.content.value.description.value ?? []);
  assert.ok(text.some(run => run.kind === 'text' && run.text === 'Rare Card' && run.emphasis === 'highlight'));
  const relic = eventObservation.inspections.value.find(row => row.subject.kind === 'relic');
  assert.equal(relic.content.value.title.value[0].text, 'Burning Blood');
  for (const [eventId, fragment] of [['EVENT.WOOD_CARVINGS', 'Peck'], ['EVENT.CRYSTAL_SPHERE', '3']]) {
    const frame = rows.find(row => row.frame?.autospire?.event_page?.event_id === eventId).frame;
    const detail = project(frame).inspections.value.filter(row => row.content)
      .flatMap(row => row.content.value.description.value ?? []);
    assert.ok(detail.some(run => run.kind === 'text' && run.text.includes(fragment)));
  }
  const provenRewardProducer = 'e251c53d189f4c83a71b1638710520bc62546aa8e39a5abb059f5ffd92eefcf9';
  if (rows[0].engine === provenRewardProducer) {
    const reward = rows.find(row => row.frame?.decision === 'card_reward').frame;
    assert.equal(reward.from_event, false);
    assert.deepEqual(project(reward).scene.from_event, absent);
    assert.equal(reward.autospire.prompt.from_event, undefined);
  }
});

const queryTrace = process.env.AUTOSPIRE_OBSERVATION_QUERY_TRACE;
test('same-revision map and static catalog join a stored DecisionSnapshot without granting routes',
  { skip: !queryTrace }, () => {
    const rows = readFileSync(queryTrace, 'utf8').trimEnd().split('\n').map(parseObservationFixture);
    const identity = rows[0];
    const [before, after] = rows.filter(row => row.command?.cmd === 'get_state');
    assert.equal(after.frame.autospire.revision, before.frame.autospire.revision);
    assert.deepEqual(after.frame.context, before.frame.context);
    assert.deepEqual(after.frame.autospire.map, before.frame.autospire.map);
    assert.deepEqual(after.frame.autospire.legal_actions, before.frame.autospire.legal_actions);
    const decision = readCliDecision(before.frame);
    assert.equal(rows.at(-1).revision, decision.revision);
    const mapQuery = rows.find(row => row.command?.cmd === 'get_map').frame;
    const catalog = rows.find(row => row.command?.cmd === 'autospire_catalog').frame;
    const staticCatalog = rows.find(row => row.command?.cmd === 'autospire_static_catalog').frame;
    assert.equal(catalog.game_build, staticCatalog.game_build);
    assert.deepEqual(staticCatalog.profiles.map(row => row.model_id).sort(), [...catalog.model_ids].sort());

    const digest = value => createHash('sha256').update(value).digest('hex');
    const archive = JSON.stringify(staticCatalog);
    const catalog_id = digest(archive);
    const gameIdentity = identity.game ? [identity.game] : [identity.original, identity.patched];
    const publication_id = digest(JSON.stringify([identity.engine, ...gameIdentity, decision.publication.schema, catalog_id]));
    const binding = bindCliActions(decision);
    const snapshot = {
      schema: 'scene-action-v2', decision: { run_id: 'query-trace', revision: 0 }, catalog_id, publication_id,
      observation: projectCliObservation(decision, binding, { mapQuery }), actions: binding.actions,
    };
    const directory = mkdtempSync(join(tmpdir(), 'autospire-query-roundtrip-'));
    try {
      const snapshotPath = join(directory, 'decision.json');
      const catalogPath = join(directory, catalog_id + '.json');
      writeFileSync(snapshotPath, JSON.stringify(snapshot));
      writeFileSync(catalogPath, archive);
      const restored = JSON.parse(readFileSync(snapshotPath, 'utf8'));
      assert.deepEqual(restored, snapshot);
      assert.equal(digest(readFileSync(catalogPath)), restored.catalog_id);
      const boss = restored.observation.inspections.value.find(row => row.subject?.kind === 'map_node');
      assert.deepEqual(boss.subject.position, { row: mapQuery.boss.row, col: mapQuery.boss.col });
      assert.equal(boss.content.value.title.value[0].text, mapQuery.boss.name);
      assert.equal(Object.hasOwn(restored.observation.scene.map.value, 'history'), false);
      assert.equal(Object.hasOwn(restored.observation, 'compendium'), false);
      const expected = compileActionCodec({ ...snapshot, actions: bindCliActions(decision).actions }).inspect_prefix([]);
      assert.deepEqual(compileActionCodec(restored).inspect_prefix([]), expected);
    } finally {
      rmSync(directory, { recursive: true, force: true });
    }
  });

const replayFixtures = process.env.AUTOSPIRE_OBSERVATION_REPLAY_FIXTURES;
test('native default and policy frames retain acquired Replay on the draw panel and disclosure',
  { skip: !replayFixtures }, () => {
    for (const mode of ['default', 'policy']) {
      const { before, after, cached } = parseObservationFixture(readFileSync(join(replayFixtures, 'visible-replay-' + mode + '.json'), 'utf8'));
      const drawRows = frame => frame.autospire.cards.filter(row => row.zone === 'draw');
      const gained = drawRows(after).filter(row => row.replay_count > 0);
      assert.equal(gained.length, 1);
      const [changed] = gained;
      assert.equal(changed.kind, 'CARD.DRAIN_POWER');
      assert.equal(changed.replay_count, 2);
      assert.deepEqual(drawRows(after).map(row => row.ref), drawRows(before).map(row => row.ref));
      assert.equal(drawRows(before).find(row => row.ref === changed.ref).replay_count, null);
      assert.equal(cached.disclosures, undefined);
      // The capture comes from the fixed, open combat draw panel before the
      // producer published the inspection field. Exercise those rows with a v5
      // inspection claim as well as checking what the archived wire attested.
      assert.deepEqual(project(before).player.combat.value.draw, absent);
      const observed = frame => project({
        ...frame, autospire: { ...frame.autospire, combat_pile_inspection: 'available' },
      }).player.combat.value;
      const base = observed(before);
      const next = observed(after);
      const restored = observed(cached);
      const find = (combat, state) => combat.draw.value.groups
        .find(group => group.description.definition.value === changed.kind && replayParameter(group.description)?.value.state === state);
      assert.ok(find(base, 'not_applicable'));
      const live = replayParameter(find(next, 'known').description);
      assert.deepEqual(live, replayParameter(find(restored, 'known').description));
      const shown = projectCliCardResult(after.disclosures.cards[0]).after.value;
      assert.deepEqual(live, replayParameter(shown));
      assert.deepEqual(live.value, known({ kind: 'integer', value: 2 }));
      for (const [frame, projection] of [[before, base], [after, next], [cached, restored]]) {
        for (const card of projection.hand.value) {
          const row = frame.autospire.cards.find(row => row.zone === 'hand' && row.ref === card.key);
          assert.equal(row.replay_count, null);
          assert.deepEqual(replayParameter(card.description).value, inapplicable);
        }
        assert.deepEqual(projection.draw.value.sequence, unknown);
      }
    }
  });

const pileFixtures = process.env.AUTOSPIRE_OBSERVATION_PILE_INSPECTION_FIXTURES;
test('native combat and Peek controls preserve permitted piles in default and policy frames',
  { skip: !pileFixtures }, () => {
    const scenes = [
      ['combat', [1, 4, 4], 'discard'], ['peek-known-en', [4, 2, 0], 'discard'],
      ['peek-tie-en', [5, 1, 2], 'draw'], ['blocked', null, null],
    ];
    const zones = ['draw', 'discard', 'exhaust'];
    for (const mode of ['default', 'policy']) {
      for (const [scene, counts, replayZone] of scenes) {
        const frame = parseObservationFixture(readFileSync(join(pileFixtures, scene + '-' + mode + '.json'), 'utf8'));
        const decision = readCliDecision(frame);
        const binding = bindCliActions(decision);
        const observation = projectCliObservation(decision, binding);
        const combat = observation.player.combat.value;
        assert.deepEqual(combat.pile_inspection, known(counts ? 'available' : 'blocked'));
        assert.deepEqual(zones.map(zone => combat.pile_counts[zone]), counts ? counts.map(known) : [absent, absent, absent]);
        if (counts) {
          assert.deepEqual(combat.draw.value.sequence, unknown);
          const replayGroup = combat[replayZone].value.groups.find(group =>
            group.description.definition.value === 'CARD.DOUBT' &&
            replayParameter(group.description)?.value.value?.value === 2);
          assert.ok(replayGroup);
        } else {
          assert.deepEqual(zones.map(zone => combat[zone]), [unknown, unknown, unknown]);
          assert.ok(observation.card_refs.every(row => row.zone === 'deck'));
        }
        const panel = zone => combat[zone].value.display_order.value?.map(index =>
          combat[zone].value.groups[index].description.definition.value);
        if (scene === 'peek-known-en') {
          assert.equal(observation.scene.selection.candidate_display_order, 'native');
          assert.deepEqual(panel('draw'), ['CARD.DEFEND_IRONCLAD', 'CARD.STRIKE_IRONCLAD', 'CARD.DISTRACTION', 'CARD.DOUBT']);
          assert.deepEqual(panel('discard'), ['CARD.DOUBT', 'CARD.BASH']);
          assert.deepEqual(panel('exhaust'), []);
          assert.ok(observation.card_refs.every(row => row.zone === 'draw' &&
            row.display_position.state === 'not_provided' && row.sequence_position.state === 'unknown'));
        } else if (scene === 'peek-tie-en') {
          assert.equal(observation.scene.selection.candidate_display_order, 'unverified');
          assert.equal(combat.draw.value.display_order.state, 'not_provided');
          assert.deepEqual(panel('exhaust'), ['CARD.BASH', 'CARD.IRON_WAVE']);
        }
        const snapshot = { schema: 'scene-action-v2', decision: { run_id: 'pile-fixture', revision: 0 },
          catalog_id: '5'.repeat(64), publication_id: '6'.repeat(64), observation, actions: binding.actions };
        const saved = JSON.parse(JSON.stringify(createSharedAssetStore().writeSnapshot(snapshot)));
        const restored = createSharedAssetStore({ assets: saved.assets }).readSnapshot(saved.snapshot);
        assert.deepEqual(restored, snapshot);
        const codec = compileActionCodec(restored);
        if (decision.phase === 'card_select') {
          const candidate = decision.publication.prompt.candidates.at(-1);
          const action = { operation: 'choose', control: 'submit', selected: [candidate.ref] };
          assert.deepEqual(binding.route(codec.decode(codec.encode(action)), decision.revision).args,
            { indices: String(candidate.index) });
        }
      }
    }
  });

const clawsFixture = process.env.AUTOSPIRE_OBSERVATION_CLAWS_FIXTURE;
test('native Claws frame preserves detached Maul faces at all its clickable references', { skip: !clawsFixture }, () => {
  const frame = parseObservationFixture(readFileSync(clawsFixture, 'utf8'));
  const published = frame.autospire.prompt.transform_previews.candidates;
  const observation = project(frame);
  const selection = observation.scene.selection;
  assert.deepEqual(selection.transform_previews.value.map(row => row.card), selection.candidates.map(row => row.key));
  assert.deepEqual(selection.transform_previews.value.map(row => row.card), published.map(row => row.ref));
  for (const [index, preview] of selection.transform_previews.value.entries()) {
    assert.deepEqual(preview.description.definition, known(published[index].card.kind));
    assert.deepEqual(preview.description.upgrade, known(published[index].card.upgrade));
    assert.equal(preview.description.face.value.value.title.value[0].text, published[index].card.name);
    const enchantment = published[index].card.enchantment;
    if (enchantment === null) assert.deepEqual(preview.description.enchantment, known(null));
    else assert.deepEqual(preview.description.enchantment.value.definition, known(enchantment.kind));
  }
  assert.ok(observation.card_refs.every(card => card.zone === 'deck'));
  assert.deepEqual(JSON.parse(JSON.stringify(observation)), observation);
});

