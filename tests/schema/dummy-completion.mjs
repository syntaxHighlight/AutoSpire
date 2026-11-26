import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { readCliAdvance, readCliDecision, readCliDisclosures } from '../../src/schema/cli-publication.mjs';
import { createCliSession } from '../../src/schema/cli-session.mjs';
import { createSharedAssetStore, packCliReceipt, unpackCliReceipt } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const event_id = 'EVENT.BATTLEWORN_DUMMY';
const encounter_id = 'ENCOUNTER.BATTLEWORN_DUMMY_EVENT_V2_ENCOUNTER';
const scope = 'event_combat_completion_page_v1';
const combined = 'card_preview_and_event_combat_completion_v1';
const upgradeScope = 'event_combat_upgrade_previews_v1';
const upgradeCombined = 'event_combat_disclosures_v2';
const play = index => ({ cmd: 'action', action: 'play_card', args: { card_index: index } });
const leave = { cmd: 'action', action: 'leave_rewards', args: {} };
const victory = 'BATTLEWORN_DUMMY.pages.VICTORY.description';
const timeout = 'BATTLEWORN_DUMMY.pages.DEFEAT.description';
const face = (description, upgrade = 1, kind = 'CARD.DEFEND_IRONCLAD') => ({
  kind, card_type: 'Skill', rarity: 'Basic', target_type: 'Self', upgrade,
  cost_kind: 'fixed', cost: 1, star_cost_kind: 'not_applicable', star_cost: null, keywords: [],
  replay_count: 0, name: upgrade ? 'Defend+' : 'Defend', description,
});

function decode({ before, command, after }) {
  return readCliDisclosures(after.disclosures, { before: readCliDecision(before), command, after: readCliDecision(after) });
}

function example(rewards = false) {
  const command = rewards ? leave : play(0);
  const phase = rewards ? 'reward_screen' : 'combat_play';
  const node = { ref: 'map:2:3:0', row: 3, col: 0, current: true };
  function frame(decision, room_type, revision) {
    const state = { type: 'decision', decision, context: { act: 3, floor: 3, room_type, ascension: 0 },
      player: { hp: 70, max_hp: 80 } };
    return { ...state,
      autospire: { schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
        revision, map: [node], character: 'CHARACTER.IRONCLAD', legal_actions: [] } };
  }
  const before = frame(phase, rewards ? 'Event' : 'Monster', 'before-dummy');
  before.autospire.event_combat_origin = { event_id, encounter_id };
  if (rewards) {
    before.autospire.rewards = [];
    before.autospire.legal_actions = [{ command, parameters: [] }];
  } else {
    before.autospire.cards = ['first', 'second'].map((ref, index) => ({ ref, index, zone: 'hand', can_play: true }));
    before.autospire.legal_actions = before.autospire.cards.map(({ ref, index }) => ({
      command: play(index), parameters: [{ role: 'source', ref }],
    }));
  }
  const after = frame('map_select', 'Map', 'after-dummy');
  after.disclosures = { scope, command, before_revision: 'before-dummy', after_revision: 'after-dummy',
    source: { event_id, encounter_id, result: 'victory' },
    pages: [{ event_id, page_key: victory, language: 'en', title: 'Battleworn Dummy', description: 'The dummy powers down.' }] };
  return structuredClone({ before, command, after });
}

test('Dummy result owns the exact originating action and same-floor successor', () => {
  assert.equal(decode(example()).disclosures[0].event_page.page_key, victory);
  for (const change of [
    fixture => { fixture.command = play(1); },
    fixture => { delete fixture.before.autospire.event_combat_origin; },
    fixture => { fixture.before.autospire.event_combat_origin.encounter_id = encounter_id.replace('V2', 'V1'); },
    fixture => { fixture.after.disclosures.pages[0].page_key = 'BATTLEWORN_DUMMY.pages.DEFEAT.description'; },
    fixture => { fixture.after.disclosures.before_revision = 'different'; },
    fixture => { fixture.after.recovered_from = 'end_turn'; },
    fixture => { fixture.after.autospire.map = [{ ref: 'foreign', row: 4, col: 0, current: true }]; },
  ]) {
    const fixture = example();
    change(fixture);
    assert.throws(() => decode(fixture), /Battleworn Dummy/);
  }
});

test('a card result precedes the Dummy notice, and an unfinished or zero-step advance carries no claim', () => {
  const pair = example();
  const card = {
    kind: 'CARD.DEFEND_IRONCLAD', card_type: 'Skill', rarity: 'Basic', target_type: 'Self', upgrade: 0,
    cost_kind: 'fixed', cost: 1, star_cost_kind: 'not_applicable', star_cost: null, keywords: [],
    replay_count: 0, name: 'Defend', description: 'Gain 5 Block.',
  };
  const cardBatch = { scope: 'card_cmd_preview_combat_v2', args: pair.command.args,
    before_revision: 'before-dummy', after_revision: 'after-dummy', reveals: [{ source: 'pile_add', card }] };
  const notice = pair.after.disclosures;
  pair.after.disclosures = { scope: combined, batches: [cardBatch, notice] };
  const result = decode(pair);
  assert.deepEqual(result.disclosures.map(row => row.kind), ['card_result', 'notice']);
  assert.deepEqual(result.evidence.disclosure_sources, ['pile_add']);
  pair.after.disclosures.batches.reverse();
  assert.throws(() => decode(pair), /Invalid combined/);

  // The step decoder uses the same proof if a reward leave is ever forced.
  // The native fixture below exercises the actual pending-overlay stop.
  const forced = example(true);
  const { disclosures, ...after } = forced.after;
  const start = readCliDecision(forced.before);
  const advance = { type: 'advance_result', version: 2, start_revision: start.revision, stop: 'empty',
    steps: [{ command: forced.command, completed: true, after, disclosures }] };
  assert.equal(readCliAdvance(start, advance).transitions[0].disclosures[0].event_page.page_key, victory);
  advance.steps[0].completed = false;
  assert.throws(() => readCliAdvance(start, advance), /requires a completed step/);
  assert.deepEqual(readCliAdvance(start, { ...advance, stop: 'pending', steps: [] }).transitions, []);
});

function upgradeExample(rewards = false) {
  const fixture = example();
  const { before, command, after } = fixture;
  const completion = after.disclosures;
  const upgrade = { scope: upgradeScope, command, source: { event_id, encounter_id },
    cards: [face('Gain 8 Block.'), face('Gain 9 Block.')],
    before_revision: before.autospire.revision, after_revision: after.autospire.revision };
  after.disclosures = upgrade;
  if (rewards) {
    setPhase(after, 'reward_screen', 'Event');
    after.autospire.event_combat_origin = { event_id, encounter_id };
    after.autospire.rewards = [{ kind: 'card_removal' }];
  }
  return { ...fixture, completion, upgrade };
}

function setPhase(frame, phase, room) {
  frame.decision = phase;
  frame.context.room_type = room;

}

const disclosedDescriptions = rows => rows.map(row =>
  row.after.value.face.value.value.description.value.map(run => run.text).join(''));

test('second-setting upgrades preserve native card order and identical definitions in direct and combined receipts', () => {
  const fixture = upgradeExample();
  let result = decode(fixture);
  assert.deepEqual(result.disclosures.map(row => row.after.value.definition.value), Array(2).fill('CARD.DEFEND_IRONCLAD'));
  assert.deepEqual(disclosedDescriptions(result.disclosures), ['Gain 8 Block.', 'Gain 9 Block.']);
  assert.ok(result.disclosures.every(row => row.kind === 'card_result' && row.before.state === 'not_provided' &&
    !Object.hasOwn(row, 'original_ref')));
  fixture.upgrade.cards.splice(0, 2, face('Gain 8 Block.'), face('Gain 8 Block.'));
  assert.deepEqual(disclosedDescriptions(decode(fixture).disclosures), ['Gain 8 Block.', 'Gain 8 Block.']);

  fixture.after.disclosures = { scope: upgradeCombined, batches: [fixture.upgrade, fixture.completion] };
  assert.deepEqual(decode(fixture).disclosures.map(row => row.kind), ['card_result', 'card_result', 'notice']);
  const card = { scope: 'card_cmd_preview_combat_v2', args: fixture.command.args,
    before_revision: fixture.upgrade.before_revision, after_revision: fixture.upgrade.after_revision,
    reveals: [{ source: 'pile_add', card: face('Gain 5 Block.', 0) }] };
  fixture.after.disclosures.batches.unshift(card);
  result = decode(fixture);
  assert.deepEqual(disclosedDescriptions(result.disclosures.slice(0, -1)),
    ['Gain 5 Block.', 'Gain 8 Block.', 'Gain 8 Block.']);
  assert.deepEqual(result.evidence.disclosure_sources, ['pile_add']);

  const pending = upgradeExample(true);
  assert.deepEqual(decode(pending).disclosures.map(row => row.kind), ['card_result', 'card_result']);
  pending.after.disclosures = { scope: upgradeCombined, batches: [card, pending.upgrade] };
  assert.deepEqual(decode(pending).disclosures.map(row => row.kind), ['card_result', 'card_result', 'card_result']);
  pending.after.disclosures.batches.push(pending.completion);
  assert.throws(() => decode(pending), /Battleworn Dummy completion/);
});

test('upgrades bind to the active native child action, never the parent reward exit or a terminal', () => {
  const selected = upgradeExample();
  setPhase(selected.before, 'card_select', 'Monster');
  selected.before.autospire.legal_actions = [];
  selected.before.autospire.prompt = { kind: 'card_select', candidates: [{ index: 0, ref: 'source' }],
    min_select: 1, max_select: 1, selection_order: 'unordered', allow_repeated: false };
  selected.upgrade.command = selected.command = { cmd: 'action', action: 'select_cards', args: { indices: '0' } };
  assert.equal(decode(selected).disclosures.length, 2);
  selected.upgrade.command = selected.command = { cmd: 'action', action: 'select_cards', args: { indices: '1' } };
  selected.before.autospire.legal_actions = [{ command: selected.command, parameters: [] }];
  assert.throws(() => decode(selected), /Battleworn Dummy upgrades/);
  selected.upgrade.command = selected.command = { cmd: 'action', action: 'select_cards', args: { indices: '0' } };
  setPhase(selected.before, 'card_select', 'Event');
  assert.throws(() => decode(selected), /second-setting combat action/);

  for (const change of [
    ({ before, upgrade }) => { before.autospire.event_combat_origin = upgrade.source =
      { event_id, encounter_id: encounter_id.replace('V2', 'V1') }; },
    ({ before }) => { delete before.autospire.event_combat_origin; },
    ({ before }) => { before.recovered_from = 'play_card'; },
    ({ before }) => { before.autospire.event_page = { event_id }; },
    ({ after }) => { after.recovered_from = 'play_card'; },
    ({ after }) => { setPhase(after, 'game_over', 'Monster'); },
    ({ after }) => { setPhase(after, 'combat_play', 'Monster'); },
    ({ after }) => { setPhase(after, 'card_select', 'Event'); },
    ({ after }) => { after.autospire.map = [{ ref: 'elsewhere', row: 4, col: 0, current: true }]; },
    ({ after }) => { after.context.ascension = 1; },
    ({ before }) => { before.autospire.legal_actions[0].parameters[0].ref = 'another-card'; },
    ({ upgrade }) => { upgrade.before_revision = 'stale'; },
    ({ upgrade }) => { upgrade.after_revision = 'stale'; },
    ({ upgrade }) => { upgrade.command = play(1); },
    ({ upgrade }) => { upgrade.cards = []; },
    ({ upgrade }) => { upgrade.cards.push(face('Gain 11 Block.')); },
    ({ upgrade }) => { upgrade.cards[0].upgrade = 0; },
  ]) {
    const fixture = upgradeExample();
    change(fixture);
    assert.throws(() => decode(fixture), /Battleworn Dummy/);
  }
  const withRef = upgradeExample();
  withRef.upgrade.cards[0].ref = 'hidden-original';
  assert.throws(() => decode(withRef), /disclosed card face/);
  const wrongReward = upgradeExample(true);
  delete wrongReward.after.autospire.event_combat_origin;
  assert.throws(() => decode(wrongReward), /parent reward successor/);
  const late = example(true);
  late.after.disclosures = { ...upgradeExample().upgrade, command: late.command };
  assert.throws(() => decode(late), /second-setting combat action/);
});

test('the native Dummy upgrade scope does not infer a result from card zone rows', () => {
  const fixture = upgradeExample();
  const { before, after } = fixture;
  const unrelatedUpgrade = () => { throw new Error('Dummy upgrades read a card face outside the disclosure'); };
  for (const row of before.autospire.cards) {
    Object.defineProperty(row, 'upgrade', {
      get: unrelatedUpgrade,
    });
  }
  Object.defineProperty(after.autospire, 'cards', { get: unrelatedUpgrade });
  assert.deepEqual(disclosedDescriptions(decode(fixture).disclosures), ['Gain 8 Block.', 'Gain 9 Block.']);
  after.disclosures = { scope: upgradeCombined, batches: [fixture.upgrade, fixture.completion] };
  assert.deepEqual(decode(fixture).disclosures.map(row => row.kind), ['card_result', 'card_result', 'notice']);
});

test('combined upgrade receipts enforce each batch exactly once and in presentation order', () => {
  const fixture = upgradeExample();
  const { upgrade, completion, after } = fixture;
  const card = { scope: 'card_cmd_preview_single_combat_v1', cards: [face('Gain 5 Block.', 0)] };
  const timeout = { ...completion, source: { ...completion.source, result: 'timeout' },
    pages: [{ ...completion.pages[0], page_key: 'BATTLEWORN_DUMMY.pages.DEFEAT.description' }] };
  for (const batches of [[upgrade], [completion, upgrade], [upgrade, upgrade], [card, completion],
    [card, upgrade, card], [upgrade, completion, card], [upgrade, timeout], [card, upgrade, undefined]]) {
    after.disclosures = { scope: upgradeCombined, batches };
    assert.throws(() => decode(fixture), /Invalid combined Battleworn Dummy/);
  }
});

const fixtures = process.env.AUTOSPIRE_DUMMY_COMBAT_FIXTURES;
function capturedAction({ before, command }, profile) {
  const raw = readCliDecision(before);
  const binding = bindCliActions(raw, profile);
  const indices = command.args.indices;
  const action = command.action === 'select_cards'
    ? { operation: 'choose', control: 'submit', selected: (indices === '' ? [] : indices.split(',')).map(index =>
      raw.publication.prompt.candidates[Number(index)].ref) }
    : binding.actions.rules.flatMap(rule => rule.legal ?? [])
      .find(candidate => JSON.stringify(binding.route(candidate, raw.revision)) === JSON.stringify(command));
  assert.ok(action, 'the actually submitted command belongs to the public domain');
  return action;
}

test('all three native settings preserve completion on the action that makes the page readable', { skip: !fixtures }, async () => {
  for (const scenario of ['1_victory', '2_victory', '3_victory', '1_timeout', '2_timeout', '3_timeout', '1_terminal', '2_nested']) {
    const capture = parseObservationFixture(readFileSync(join(fixtures, scenario + '.json'), 'utf8'));
    const profile = { producer_id: capture.identity.headless.sha256 };
    if (capture.blockedAdvance) {
      const { before, reply, request } = capture.blockedAdvance;
      assert.equal(reply.stop, 'pending');
      assert.deepEqual(readCliAdvance(readCliDecision(before), reply, request).transitions, []);
    }
    const steps = capture['standard'];
    for (const step of steps.slice(0, -1)) assert.equal(step.after.disclosures, undefined);
    const final = steps.at(-1);
    const terminal = scenario.endsWith('_terminal');
    const expected = terminal ? [] : [scenario.endsWith('_timeout') ? timeout : victory];
    assert.deepEqual(decode(final).disclosures.map(row => row.event_page.page_key), expected);

    const run = createCliSession({ initialFrame: final.before, run_id: 'dummy-' + scenario,
      catalog_id: 'a'.repeat(64), publication_id: 'b'.repeat(64), profile,
      send(actual) { assert.deepEqual(actual, final.command); return final.after; } });
    assert.ok(run.current, run.interruption?.detail);
    const initial = run.current;
    const action = capturedAction(final, profile);
    const submission = { before: initial.decision, request_id: 'finish', action };
    const execution = await run.submit(submission);
    assert.equal(execution.receipt.status, terminal ? 'terminal' : 'advanced', execution.receipt.reason?.detail);
    assert.deepEqual(execution.receipt.disclosures.map(row => row.event_page.page_key), expected);
    const archived = JSON.parse(JSON.stringify(packCliReceipt(execution.receipt, initial)));
    const history = createCliHistory(initial);
    history.apply({ submission, receipt: unpackCliReceipt(archived, initial) });
    assert.deepEqual([...history.view()].at(-1).disclosures.map(row => row.event_page.page_key), expected);
  }
});

const upgradeFixtures = process.env.AUTOSPIRE_DUMMY_UPGRADE_FIXTURES;
test('captured second-setting upgrades survive session, cold storage and model history',
  { skip: !upgradeFixtures }, async () => {
    const distinct = ['CARD.BASH', 'CARD.STRIKE_IRONCLAD'];
    const identical = ['CARD.STRIKE_IRONCLAD', 'CARD.STRIKE_IRONCLAD'];
    for (const [scenario, expected] of [
      ['2_victory', [[...distinct, victory]]],
      ['2_duplicates', [[...identical, victory]]],
      ['2_potion', [[...distinct, victory]]],
      ['2_one', [['CARD.STRIKE_IRONCLAD', victory]]],
      ['2_zero', [[victory]]],
      ['2_occupied', [[victory]]],
      ['2_timeout', [[timeout]]],
      ['2_terminal', [[]]],
      ['2_nested', [distinct, [], [victory]]],
    ]) {
      const capture = parseObservationFixture(readFileSync(join(upgradeFixtures, scenario + '.json'), 'utf8'));
      const profile = { producer_id: capture.identity.headless.sha256 };
      const terminal = scenario === '2_terminal';
      if (capture.blockedAdvance) {
        const { before, reply, request } = capture.blockedAdvance;
        assert.equal(reply.stop, 'pending');
        assert.deepEqual(readCliAdvance(readCliDecision(before), reply, request).transitions, []);
      }
      const chain = capture['standard'].slice(-expected.length);
      assert.ok(capture['standard'].slice(0, -expected.length).every(step => step.after.disclosures === undefined));
      for (let i = 1; i < chain.length; i++) {
        assert.equal(chain[i].before.autospire.revision, chain[i - 1].after.autospire.revision);
      }
      let sent = 0;
      const session = createCliSession({ initialFrame: chain[0].before, run_id: 'dummy-upgrades-' + scenario,
        catalog_id: 'a'.repeat(64), publication_id: 'b'.repeat(64), profile,
        send(actual) {
          const step = chain[sent++];
          assert.deepEqual(actual, step.command);
          return step.after;
        } });
      assert.ok(session.current, session.interruption?.detail);
      const json = value => JSON.parse(JSON.stringify(value));
      const assets = new Map();
      const writer = createSharedAssetStore({ writeAsset(asset) { assets.set(asset.id, json(asset)); } });
      const reader = createSharedAssetStore({ readAsset: id => assets.get(id) });
      const store = snapshot => json(writer.writeSnapshot(snapshot).snapshot);
      const initial = reader.readSnapshot(store(session.current));
      const history = createCliHistory(initial);
      const keyOf = row => row.kind === 'card_result' ? row.after.value.definition.value : row.event_page.page_key;
      for (const [index, rawStep] of chain.entries()) {
        const submission = { before: session.current.decision, request_id: `request-${index}`,
          action: capturedAction(rawStep, profile) };
        const liveBefore = session.current;
        const historyBefore = history.current;
        const prefix = history.view();
        const execution = await session.submit(submission);
        const { receipt } = execution;
        assert.equal(receipt.status, terminal ? 'terminal' : 'advanced', receipt.reason?.detail);
        assert.deepEqual(receipt.disclosures.map(keyOf), expected[index]);
        assert.deepEqual([...prefix].map(entry => entry.disclosures.map(keyOf)), expected.slice(0, index));
        if (index === 0) {
          const upgrades = receipt.disclosures.filter(row => row.kind === 'card_result');
          assert.ok(upgrades.every(row => row.after.value.upgrade.value === 1 && row.before.state === 'not_provided' &&
            !Object.hasOwn(row, 'original_ref')));
          if (scenario === '2_duplicates') {
            assert.deepEqual(disclosedDescriptions(upgrades), ['Deal 17 damage.', 'Deal 9 damage.']);
          }
          const upgradedKinds = frame => (readCliDecision(frame).publication.cards ?? [])
            .filter(card => card.zone === 'deck' && card.upgrade === 1).map(card => card.kind);
          const { cards, occupied } = capture.nativeUpgradeEvidence;
          assert.deepEqual(upgrades.map(keyOf), occupied ? [] : cards.map(card => card.id));
          if (!terminal) {
            const previous = upgradedKinds(rawStep.before);
            const added = upgradedKinds(rawStep.after).filter(kind => {
              const index = previous.indexOf(kind);
              if (index < 0) return true;
              previous.splice(index, 1);
              return false;
            });
            assert.deepEqual(added.sort(), cards.map(card => card.id).sort());
          }
        }
        const stored = json({ ...packCliReceipt(receipt, liveBefore), next: store(receipt.next) });
        const restored = unpackCliReceipt({ ...stored, next: reader.readSnapshot(stored.next) }, historyBefore);
        const archived = { submission: json(execution.submission), receipt: restored };
        assert.equal(history.apply(archived), 'committed');
        assert.deepEqual([...history.view()].map(entry => entry.disclosures.map(keyOf)), expected.slice(0, index + 1));
        assert.deepEqual([...history.view()].at(-1).disclosures, receipt.disclosures);
        assert.equal(history.apply(archived), 'duplicate');
        assert.equal((await session.submit(submission)).receipt, receipt);
        assert.equal(sent, index + 1);
      }
      assert.ok([...assets.values()].some(asset => asset.kind === 'deck'));
      assert.equal(history.current.observation.scene.type, terminal ? 'terminal' : 'map');
    }
  });
