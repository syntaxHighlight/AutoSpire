import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { compileActionCodec } from '../../src/schema/action-codec.mjs';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { readCliDecision, readCliDisclosures } from '../../src/schema/cli-publication.mjs';
import { createCliSession } from '../../src/schema/cli-session.mjs';
import { createSharedAssetStore, packCliReceipt, unpackCliReceipt } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const jsonLines = path => readFileSync(path, 'utf8').trim().split('\n').map(parseObservationFixture);

for (const [env, parentCommand, destination] of [
  ['AUTOSPIRE_SHOP_POTION_CHAIN', 'remove_card', 'shop'],
  ['AUTOSPIRE_SMITH_POTION_CHAIN', 'choose_option', 'map'],
]) {
  test(parentCommand + ' opens one parent action, resolves two potions and submits the original picker', {
    skip: !process.env[env] && 'Set ' + env + ' to the recorded native session chain',
  }, async () => {
    const [identity, initial, ...steps] = jsonLines(process.env[env]);

    assert.deepEqual(steps.map(step => step.command.action), [parentCommand, 'use_potion', 'discard_potion', 'select_cards']);
    let calls = 0;
    const session = createCliSession({
      send(command) {
        const expected = steps[calls++];
        assert.deepEqual(command, expected.command);
        return expected.after;
      },
      initialFrame: initial.frame, profile: { producer_id: identity.cli_sha256 },
      run_id: 'recorded-window', publication_id: identity.cli_sha256, catalog_id: '1'.repeat(64),
    });
    const first = steps[0].policy_action;
    const entry = initial.frame.autospire.choices.find(row => row.action === parentCommand && row.card_argument?.submission === 'open_selection');
    assert.ok(entry);
    assert.equal(first.shop_entry ?? first.selected[0], entry.ref);
    assert.equal(initial.frame.autospire.legal_actions.filter(row => row.parameters[0]?.ref === entry.ref).length, 1);
    const combined = { ...first, cards: [entry.card_argument.candidates[0]] };
    assert.equal(compileActionCodec(session.current).encode(combined), null);
    const refused = await session.submit({ request_id: 'combined', before: session.current.decision, action: combined });
    assert.equal(refused.receipt.status, 'rejected');
    assert.equal(calls, 0);
    let before = initial.frame;
    for (const [index, step] of steps.entries()) {
      const codec = compileActionCodec(session.current);
      const encoded = codec.encode(step.policy_action);
      assert.ok(encoded);
      assert.deepEqual(codec.decode(encoded), step.policy_action);
      if (index === 1 || index === 2) {
        const potion = before.autospire.potions.find(row => row.ref === step.policy_action.source);
        assert.equal(potion.index, step.command.args.potion_index);
        assert.deepEqual(encoded.tokens, [
          { kind: 'operation', operation: step.policy_action.operation }, { kind: 'object', role: 'source', key: potion.ref },
          ...(index === 1 ? [{ kind: 'implicit_target' }] : []),
        ]);
        if (index === 2) {
          assert.equal(potion.slot, 1);
          assert.equal(potion.index, 0);
          assert.equal(codec.encode(steps[1].policy_action), null, 'the consumed instance has no route');
          assert.equal(codec.encode({ operation: 'use', source: potion.ref, target: null }), null);
        }
      }
      const request = { request_id: step.label, before: session.current.decision, action: step.policy_action };
      const result = await session.submit(request);
      assert.equal(result.receipt.status, 'advanced');
      assert.equal(result.evidence.before_cli_revision, before.autospire.revision);
      assert.equal(result.evidence.after_cli_revision, step.after.autospire.revision);
      if (index === 1 || index === 2) {
        assert.deepEqual(step.after.autospire.prompt, before.autospire.prompt);
        assert.equal(step.after.autospire.potions.length + 1, before.autospire.potions.length);
      }
      assert.strictEqual(await session.submit(request), result);
      assert.equal(calls, index + 1);
      before = step.after;
    }
    assert.equal(session.current.observation.scene.type, destination);
    const start = initial.frame.player;
    const finish = before.player;
    assert.equal(finish.max_hp, start.max_hp + 5);
    if (parentCommand === 'remove_card') {
      assert.equal(finish.deck_size, start.deck_size - 1);
      assert.equal(finish.gold, start.gold - entry.price);
    } else assert.ok(finish.deck.some(card => card.upgraded));
  });
}

const potionFixture = process.env.AUTOSPIRE_POTION_SELECTION_FIXTURE;
test('ordinary native picker routes survive for all five published noncombat windows', {
  skip: !potionFixture && 'Set AUTOSPIRE_POTION_SELECTION_FIXTURE to the native selector JSONL',
}, () => {
  const records = jsonLines(potionFixture);
  const scenarios = new Map();
  for (const { scenario, label, before, command, after } of records) {
    const decision = readCliDecision(before);
    const binding = bindCliActions(decision);

    assert.equal(binding.kind, 'active');
    const row = before.autospire.legal_actions.find(row => row.command.action === command.action && row.command.args.potion_index === command.args.potion_index);
    const source = row.parameters[0].ref;
    const action = label === 'use' ? { operation: 'use', source, target: null } : { operation: 'discard', source };
    assert.deepEqual(binding.route(action, decision.revision), command);
    assert.deepEqual(after.autospire.prompt, before.autospire.prompt);
    assert.ok(!after.autospire.potions.some(potion => potion.ref === source));
    if (!scenarios.has(scenario)) scenarios.set(scenario, []);
    scenarios.get(scenario).push(label);
  }
  assert.deepEqual([...scenarios.keys()].sort(), ['card_reward', 'scroll_boxes_with_debug_potions', 'shop_removal', 'smith', 'wood_carvings']);
  for (const labels of scenarios.values()) assert.deepEqual(labels, ['use', 'discard']);
  for (const signal of ['enemies', 'combat_pile_inspection']) {
    const inconsistent = structuredClone(records[0].before);
    assert.equal(inconsistent.autospire.enemies, null);
    assert.equal(inconsistent.autospire.combat_pile_inspection, undefined);
    if (signal === 'enemies') inconsistent.autospire.enemies = [];
    else inconsistent.autospire.combat_pile_inspection = 'blocked';
    assert.throws(() => bindCliActions(readCliDecision(inconsistent)), /pending combat choice/, signal);
  }
});

const merchantFixture = process.env.AUTOSPIRE_SHOP_FAILURE_FIXTURE;
test('Sozu decline cannot be attached to a replacement potion offer of the same definition and slot', {
  skip: !merchantFixture && 'Set AUTOSPIRE_SHOP_FAILURE_FIXTURE to the native capture',
}, () => {
  const { captures } = parseObservationFixture(readFileSync(merchantFixture, 'utf8'));
  for (const capture of captures) {
    const { before, after, command } = structuredClone(capture);
    const batch = after.disclosures;
    const source = readCliDecision(before);
    const offer = after.autospire.choices.find(choice => choice.action === 'buy_potion' && choice.index === command.args.potion_index);
    assert.equal(offer.ref, batch.shop_entry);
    assert.equal(readCliDisclosures(batch, { before: source, command, after: readCliDecision(after) }).disclosures[0].status, 'FailureForbidden');
    offer.ref = 'otherwise-legal-replacement';
    for (const row of after.autospire.legal_actions.filter(row => row.parameters[0]?.ref === batch.shop_entry)) {
      row.parameters[0].ref = offer.ref;
    }
    assert.throws(() => readCliDisclosures(batch, { before: source, command, after: readCliDecision(after) }), /shelf/);
  }
});

const potionCapacityFixture = process.env.AUTOSPIRE_POTION_REWARD_CAPACITY_FIXTURE;
test('required potion reward reaches the action tree and history according to the native result', {
  skip: !potionCapacityFixture && 'Set AUTOSPIRE_POTION_REWARD_CAPACITY_FIXTURE to the native capacity capture',
}, async () => {
  const [full, spare, granted, sozu, consumed] = parseObservationFixture(readFileSync(potionCapacityFixture, 'utf8'));
  const take = frame => ({ operation: 'take_reward', reward: frame.autospire.rewards[0].ref });
  const potions = frame => frame.autospire.potions.map(({ ref, slot, kind }) => [ref, slot, kind]);
  const start = (run_id, initialFrame, send) => {
    const session = createCliSession({ run_id, initialFrame, send,
      catalog_id: '1'.repeat(64), publication_id: '2'.repeat(64) });
    assert.ok(session.current, session.interruption?.detail);
    return session;
  };
  function checkOffer(session, original, enabled) {
    const { scene } = session.current.observation;
    assert.equal(scene.type, 'rewards');
    assert.deepEqual(scene.entries.value.map(({ key, kind, enabled }) => [key, kind, enabled]), [
      [take(original).reward, 'potion', { state: 'known', value: enabled }],
    ]);
    assert.equal(Boolean(session.actionCodec.encode(take(original))), enabled);
    assert.equal(session.actionCodec.encode({ operation: 'leave', scope: 'rewards' }), null);
    assert.equal(session.actionCodec.encode({ operation: 'skip_reward', reward: take(original).reward }), null);
  }

  const released = full.frame.autospire.potions.find(potion => !spare.frame.autospire.potions.some(row => row.ref === potion.ref));
  assert.ok(released);
  const release = { operation: 'discard', source: released.ref };
  assert.deepEqual(full.frame.autospire.legal_actions.find(row => row.command.action === 'discard_potion' &&
    row.parameters[0]?.ref === released.ref).command.args, { potion_index: 0 });
  assert.equal(take(full.frame).reward, take(spare.frame).reward);
  let calls = 0;
  const ordinary = start('ordinary-capacity', full.frame, actual => {
    if (++calls === 1) {
      assert.deepEqual(actual, { cmd: 'action', action: 'discard_potion', args: { potion_index: 0 } });
      return spare.frame;
    }
    assert.deepEqual(actual, granted.action);
    return granted.frame;
  });
  const history = createCliHistory(ordinary.current);
  checkOffer(ordinary, full.frame, false);
  const refused = await ordinary.submit({ before: ordinary.current.decision, request_id: 'full', action: take(full.frame) });
  assert.equal(refused.receipt.code, 'illegal_action');
  assert.equal(history.apply(refused), 'rejected');
  assert.equal(calls, 0);
  assert.equal(history.view().length, 0);
  const discard = await ordinary.submit({ before: ordinary.current.decision, request_id: 'free-slot', action: release });
  assert.equal(history.apply(discard), 'committed');
  checkOffer(ordinary, spare.frame, true);
  const gain = await ordinary.submit({ before: ordinary.current.decision, request_id: 'grant', action: take(spare.frame) });
  assert.equal(history.apply(gain), 'committed');
  assert.equal(calls, 2);
  assert.equal(granted.granted, true);
  assert.equal(potions(granted.frame).length, potions(spare.frame).length + 1);
  assert.ok(!granted.frame.autospire.rewards?.some(row => row.ref === take(spare.frame).reward));

  assert.ok(sozu.frame.autospire.relics.some(row => row.kind === 'RELIC.SOZU'));
  assert.equal(potions(sozu.frame).length, sozu.frame.player.max_potion_count);
  assert.equal(consumed.granted, false);
  assert.deepEqual(potions(consumed.frame), potions(sozu.frame));
  assert.ok(!consumed.frame.autospire.rewards?.some(row => row.ref === take(sozu.frame).reward));
  const blocked = start('sozu-capacity', sozu.frame, actual => {
    assert.deepEqual(actual, consumed.action);
    return consumed.frame;
  });
  checkOffer(blocked, sozu.frame, true);
  const first = blocked.current;
  const request = { before: first.decision, request_id: 'consume', action: take(sozu.frame) };
  assert.deepEqual(blocked.actionCodec.decode(blocked.actionCodec.encode(request.action)), request.action);
  const execution = await blocked.submit(request);
  assert.equal(execution.receipt.status, 'advanced');
  assert.deepEqual(execution.receipt.disclosures, []);
  assert.deepEqual(execution.receipt.next.observation.player.potions, first.observation.player.potions);
  assert.equal(execution.receipt.next.observation.scene.type, 'event');
  const writer = createSharedAssetStore();
  const initial = writer.writeSnapshot(first);
  const next = writer.writeSnapshot(execution.receipt.next);
  const archived = JSON.parse(JSON.stringify({ initial: initial.snapshot, assets: [...initial.assets, ...next.assets],
    action: execution.submission.action, receipt: { ...packCliReceipt(execution.receipt, first), next: next.snapshot } }));
  const reader = createSharedAssetStore({ assets: archived.assets });
  const before = reader.readSnapshot(archived.initial);
  const replay = createCliHistory(before);
  const restored = unpackCliReceipt({ ...archived.receipt, next: reader.readSnapshot(archived.receipt.next) }, before);
  assert.equal(replay.apply({ submission: { ...execution.submission, action: archived.action }, receipt: restored }), 'committed');
  const prefix = replay.policyInputSource().history;
  assert.equal(prefix.length, 1);
  assert.deepEqual([...prefix][0].action, request.action);
  assert.deepEqual(replay.current.observation.player.potions, before.observation.player.potions);
});
