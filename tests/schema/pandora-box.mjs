import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { readCliAdvance, readCliDecision, readCliDisclosures } from '../../src/schema/cli-publication.mjs';
import { createCliSession } from '../../src/schema/cli-session.mjs';
import { createSharedAssetStore, packCliReceipt, unpackCliReceipt } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const event_id = 'EVENT.DARV';
const relic_id = 'RELIC.PANDORAS_BOX';
const page_key = 'DARV.pages.INITIAL.description';
const option_key = 'DARV.pages.INITIAL.options.PANDORAS_BOX';
const scope = 'pandoras_box_cards_view_v1';
const choiceRef = 'pandora-choice';
const choose = option_index => ({ cmd: 'action', action: 'choose_option', args: { option_index } });
const notProvided = { state: 'not_provided' };
const json = value => JSON.parse(JSON.stringify(value));
const text = value => value.value?.map(run => run.text).join('');
const bash = (upgrade, description) => ({ kind: 'CARD.BASH', card_type: 'Attack', rarity: 'Basic', target_type: 'AnyEnemy',
  upgrade, cost_kind: 'fixed', cost: 2, star_cost_kind: 'not_applicable', star_cost: null, keywords: [],
  replay_count: 0, name: upgrade ? 'Bash+' : 'Bash', description });
const nimble = amount => ({ kind: 'ENCHANTMENT.NIMBLE', amount, status: 'Normal', description_key: 'NIMBLE.description', name: 'Nimble' });

function example(language = 'en') {
  function frame(decision, room_type, revision) {
    const state = { type: 'decision', decision, player: { hp: 71, max_hp: 80, deck: [] },
      context: { act: 2, act_id: 'ACT.HIVE', floor: 1, ascension: 0, room_type } };
    return { ...state,
      autospire: { schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2', revision,
        character: 'CHARACTER.IRONCLAD', cards: [], relics: [], potions: [], legal_actions: [], map: [
          { ref: 'map-start', row: 0, col: 3, kind: 'Ancient', visited: true, current: true, children: ['destination'] },
          { ref: 'destination', row: 1, col: 3, kind: 'Monster', visited: false, current: false, children: [] },
        ] } };
  }
  const command = choose(0);
  const before = frame('event_choice', 'Event', 'before-pandora');
  before.autospire.event_page = { event_id, page_key, language, title: 'Darv' };
  const other = 'DARV.pages.INITIAL.options.ASTROLABE';
  before.autospire.choices = [[choiceRef, option_key], ['another-gift', other]].map(([ref, key], index) => ({
    ref, index, kind: key, option_key: key, event_id, page_key, action: 'choose_option', argument: 'option_index', enabled: true,
  }));
  before.autospire.legal_actions = before.autospire.choices.map(({ ref, index }) => ({
    parameters: [{ role: 'choice', ref }], command: choose(index),
  }));
  const after = frame('map_select', 'Map', 'after-pandora');
  after.autospire.relics.push({ ref: 'offered-box-now-owned', kind: relic_id, status: 'Normal', stats: [] });
  after.autospire.legal_actions = [{ parameters: [{ role: 'map_node', ref: 'destination' }],
    command: { cmd: 'action', action: 'select_map_node', args: { col: 3, row: 1 } } }];
  after.disclosures = { scope, command, source: { event_id, option_key, relic_id },
    cards: [bash(1, 'Deal 10 damage.'), { ...bash(0, 'Deal 8 damage.'), enchantment: nimble(2),
      upgrade_preview: { ...bash(1, 'Preview 10 damage.'), enchantment: nimble(2) } },
    bash(1, 'Deal 10 damage.'), { ...bash(0, 'Deal 8 damage.'), enchantment: nimble(4) }],
    before_revision: before.autospire.revision, after_revision: after.autospire.revision };
  return structuredClone({ before, command, after });
}

function decode({ before, command, after }) {
  return readCliDisclosures(after.disclosures, { before: readCliDecision(before), command, after: readCliDecision(after) });
}

const publicCardIdentity = card => [card.definition.value, card.upgrade.value, card.enchantment.value?.amount.value];
const publicCards = page => page.cards.map(publicCardIdentity);

test('Pandora’s Box projects one result page, retaining duplicate faces and public instance modifiers', () => {
  const pair = example();
  const { disclosures, disclosure_coverage } = decode(pair);
  assert.equal(disclosure_coverage, 'partial');
  const [page] = disclosures;
  assert.equal(disclosures.length, 1);
  assert.equal(page.kind, 'card_result_batch');
  assert.equal(page.source, relic_id);
  assert.equal(Object.hasOwn(page, 'info_text'), false);
  assert.deepEqual(publicCards(page), [['CARD.BASH', 1, undefined], ['CARD.BASH', 0, 2],
    ['CARD.BASH', 1, undefined], ['CARD.BASH', 0, 4]]);
  assert.deepEqual(page.cards[0], page.cards[2]);
  assert.notDeepEqual(page.cards[1], page.cards[3]);
  assert.deepEqual(page.cards[0].enchantment, { state: 'known', value: null });
  assert.deepEqual(page.cards[0].views, notProvided);
  assert.deepEqual(page.cards[3].views, notProvided);
  const [upgrade] = page.cards[1].views.value;
  assert.equal(upgrade.variant, 'upgrade');
  assert.equal(upgrade.certainty, 'exact_preview');
  assert.equal(upgrade.card.enchantment.value.amount.value, 2);
  assert.equal(text(upgrade.card.face.value.value.description), 'Preview 10 damage.');
  assert.ok(page.cards.every(card => !Object.hasOwn(card, 'ref') && !Object.hasOwn(card, 'original_ref')));

  pair.after.disclosures.cards[0].unupgraded_preview = bash(0, 'Actual unupgraded comparison.');
  const [base] = decode(pair).disclosures[0].cards[0].views.value;
  assert.equal(base.variant, 'base');
  assert.equal(base.certainty, 'exact_preview');
  assert.equal(text(base.card.face.value.value.description), 'Actual unupgraded comparison.');
  delete pair.after.disclosures.cards[0].unupgraded_preview;

  delete pair.after.disclosures;
  assert.deepEqual(decode(pair), { disclosures: [], disclosure_coverage: 'not_provided' });
});

test('only the exact Darv choice and authoritative successor can own a nonempty result page', () => {
  for (const change of [
  row => { row.command = choose(1); },
  row => { row.after.disclosures.command = choose(1); },
  row => { row.after.disclosures.source.option_key = 'DARV.pages.INITIAL.options.ASTROLABE'; },
  row => { row.after.disclosures.source.relic_id = 'RELIC.ASTROLABE'; },
  row => { row.before.autospire.choices[0].enabled = false; },
  row => { row.before.autospire.legal_actions.shift(); },
  row => { row.before.autospire.relics = row.after.autospire.relics; },
  row => { row.after.autospire.relics.length = 0; },
  row => { row.before.recovered_from = 'choose_option'; },
  row => { row.after.recovered_from = 'choose_option'; },
  row => { row.after.disclosures.before_revision = 'stale'; },
  row => { row.after.disclosures.after_revision = 'stale'; },
  row => { row.after.context.floor++; },
  row => { row.after.context.act_id = 'ACT.OVERGROWTH'; },
  row => { row.before.context.act = row.after.context.act = 1; },
  row => { row.after.autospire.map[0].current = false; row.after.autospire.map[1].current = true; },
  row => { row.after.disclosures.extra = null; },
  row => { row.after.disclosures.cards.length = 0; },
  row => { row.after.disclosures.cards[0].original_ref = 'old-card'; },
  row => { row.after.disclosures.cards[1].enchantment.owner = 'private-player'; },
  row => { row.after.disclosures.cards[1].upgrade_preview.kind = 'CARD.DEFEND_IRONCLAD'; },
  row => { row.after.disclosures.cards[1].upgrade_preview.upgrade = 0; },
  row => { row.after.disclosures.cards[1].upgrade_preview = null; },
  row => { row.after.disclosures.cards[0].unupgraded_preview = bash(1, 'Still upgraded.'); },
  row => { row.after.disclosures.cards[1].unupgraded_preview = bash(0, 'Same level.'); },
  ]) {
  const row = example();
  change(row);
  assert.throws(() => decode(row), /Pandora|disclosed card/);
  }

  const { before, command, after: original } = example();
  const { disclosures, ...after } = original;
  const start = readCliDecision(before);
  assert.throws(() => readCliDisclosures(disclosures, { before: start, command, after: readCliDecision(after) }), /direct execution response/);
  assert.throws(() => readCliAdvance(start, { type: 'advance_result', version: 2, start_revision: start.revision, stop: 'external',
    steps: [{ after, command, completed: true, disclosures }] }), /disconnected CLI advance step/);
});

async function replay({ before, command, after, poll }, profile) {
  const raw = readCliDecision(before);
  const choice = raw.publication.choices.find(row => row.index === command.args.option_index);
  assert.equal(choice.option_key, option_key);
  const { execution_progress, ...initialFrame } = before;
  let sent = 0;

  const session = createCliSession({ initialFrame, run_id: 'pandora-box', catalog_id: 'a'.repeat(64), publication_id: 'b'.repeat(64),
    profile,
    send(actual) {
      assert.deepEqual(actual, command);
      sent++;
      return after;
    } });
  assert.ok(session.current, session.interruption?.detail);
  const initial = session.current;
  const assets = new Map();
  const writer = createSharedAssetStore({ writeAsset(asset) { assets.set(asset.id, json(asset)); } });
  const reader = createSharedAssetStore({ readAsset: id => assets.get(id) });
  const store = snapshot => writer.writeSnapshot(snapshot).snapshot;
  const coldBefore = reader.readSnapshot(json(store(initial)));
  const history = createCliHistory(coldBefore);
  const earlier = history.policyInputSource().history;
  const request = { before: initial.decision, request_id: 'take-the-box',
    action: { operation: 'choose', control: 'submit', selected: [choice.ref] } };
  const execution = await session.submit(request);
  const { receipt } = execution;
  assert.equal(receipt.status, 'advanced', receipt.reason?.detail);
  assert.equal(receipt.next.observation.scene.type, 'map');
  assert.equal(execution.evidence.disclosures, after.disclosures ? 'partial' : 'not_provided');
  assert.deepEqual([...earlier], []);

  const archived = json({ submission: execution.submission, receipt: { ...packCliReceipt(receipt, initial), next: store(receipt.next) } });
  archived.receipt = unpackCliReceipt({ ...archived.receipt, next: reader.readSnapshot(archived.receipt.next) }, coldBefore);
  assert.equal(history.apply(archived), 'committed');
  assert.equal(history.apply(archived), 'duplicate');
  assert.equal(await session.submit(request), execution);
  assert.equal(sent, 1);
  assert.equal(history.policyInputSource().history.length, 1);
  const [entry] = history.policyInputSource().history;
  assert.deepEqual(entry.disclosures, receipt.disclosures);
  assert.equal(entry.observation.scene.type, 'event');
  assert.equal(Object.hasOwn(history.current.observation, 'disclosures'), false);
  if (poll) {
    const { disclosures, execution_progress, ...decisionFrame } = after;
    assert.deepEqual(poll, decisionFrame);
  }
  return entry.disclosures[0];
}

test('Pandora’s Box is first visible after the owning action and survives cold receipt storage', async () => {
  const pair = example();
  assert.deepEqual(await replay(pair), decode(pair).disclosures[0]);
  delete pair.after.disclosures;
  assert.equal(await replay(pair), undefined);
});

const nativePandora = process.env.AUTOSPIRE_PANDORA_BOX_FIXTURES;
test('actual Pandora’s Box screen faces and comparisons survive cold replay',
  { skip: !nativePandora }, async () => {
    for (const [scenario, count] of [
      ['zero', 0], ['one', 1], ['large', 34], ['normal', 9], ['bing_known', 34], ['bing_uncertain', 34],
    ]) {
      const { identity, evidence, standard, compact } = parseObservationFixture(readFileSync(`${nativePandora}/${scenario}.json`, 'utf8'));
      assert.match(identity.headless.sha256, /^[a-f0-9]{64}$/);
      assert.equal(identity.game.sha256, '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4');
      assert.equal(evidence.count, count);
      assert.equal(evidence.initialHolders, Math.min(count, 25));
      const profile = { producer_id: identity.headless.sha256 };
      const pages = [];
      for (const pair of [standard, compact]) {
        assert.ok(!pair.before.autospire.relics.some(relic => relic.kind === relic_id));
        assert.ok(pair.after.autospire.relics.some(relic => relic.kind === relic_id));
        // These captures predate the removal of the fixed result footer.
        if (pair.after.disclosures) {
          const { info_text, ...disclosures } = pair.after.disclosures;
          pair.after.disclosures = disclosures;
        }
        const page = await replay(pair, profile);
        const batch = pair.after.disclosures;
        if (count === 0) {
          assert.equal(page, undefined);
          assert.equal(batch, undefined);
          continue;
        }
        assert.equal(page.kind, 'card_result_batch');
        assert.equal(page.source, relic_id);
        assert.equal(page.cards.length, count);
        assert.equal(Object.hasOwn(page, 'info_text'), false);
        const faceIdentity = face => [face.kind, face.upgrade, face.enchantment?.amount ?? undefined];
        assert.deepEqual(publicCards(page), batch.cards.map(faceIdentity));
        for (const [index, card] of page.cards.entries()) {
          const actual = batch.cards[index];
          const expectedViews = [];
          if (actual.unupgraded_preview) expectedViews.push(['base', ...faceIdentity(actual.unupgraded_preview)]);
          if (actual.upgrade_preview) expectedViews.push(['upgrade', ...faceIdentity(actual.upgrade_preview)]);
          assert.deepEqual(card.views.value?.map(view => [view.variant, ...publicCardIdentity(view.card)]) ?? [], expectedViews);
        }
        if (scenario === 'large') assert.ok(new Set(batch.cards.map(card => card.kind)).size < count);
        if (scenario === 'normal') {
          assert.ok(page.cards.some(card => card.enchantment.value?.definition.value === 'ENCHANTMENT.NIMBLE'));
          assert.ok(page.cards.some(card => card.views.value?.some(view => view.variant === 'base')));
          assert.ok(page.cards.some(card => card.views.value?.some(view => view.variant === 'upgrade')));
        }
        pages.push(page);
      }
      assert.deepEqual(pages[0], pages[1]);
    }
  });
