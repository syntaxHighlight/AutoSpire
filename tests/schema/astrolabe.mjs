import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import { compileActionCodec } from '../../src/schema/action-codec.mjs';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { createCliSession } from '../../src/schema/cli-session.mjs';
import { createSharedAssetStore } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const directory = process.env.AUTOSPIRE_ASTROLABE_FIXTURES;
for (const mode of ['default', 'policy']) {
  test(mode + ' Darv publishes the ordered Astrolabe results only after the real selection', {
    skip: !directory && 'Set AUTOSPIRE_ASTROLABE_FIXTURES to the native Darv capture',
  }, async () => {
    const { rows, identity, prompt, pollPrompt, after, pollAfter } = parseObservationFixture(readFileSync(join(directory, mode + '.json')));
    const command = rows.find(row => row.action === 'select_cards');
    const indices = command.args.indices.split(',').map(Number);
    const selected = indices.map(i => prompt.autospire.prompt.candidates[i].ref);
    const action = { operation: 'choose', control: 'submit', selected };
    const session = createCliSession({ run_id: 'darv', catalog_id: '1'.repeat(64),
      publication_id: identity.runtime_identity.headless.sha256,
      initialFrame: prompt,
      send(sent) { assert.deepEqual(sent, command); return after; },
    });
    const start = session.current;
    const codec = compileActionCodec(start);
    assert.deepEqual(codec.decode(codec.encode(action)), action);
    assert.notDeepEqual(codec.encode(action), codec.encode({ ...action, selected: selected.toReversed() }));
    assert.equal(start.observation.scene.selection.transform_source, 'RELIC.ASTROLABE');
    assert.equal(start.observation.scene.selection.transform_previews, undefined);
    const history = createCliHistory(start);
    const initialView = history.view();
    assert.equal(pollPrompt.disclosures, undefined);
    const result = await session.submit({ request_id: 'actual-ordered-picks', before: start.decision, action });
    assert.equal(result.receipt.status, 'advanced', result.receipt.reason?.detail);
    assert.equal(result.receipt.next.observation.scene.type, 'map');
    assert.equal(result.evidence.disclosures, 'partial');
    assert.equal(history.apply(result), 'committed');
    assert.equal(initialView.length, 0);
    assert.equal(pollAfter.disclosures, undefined);
    const [entry] = history.view();
    assert.deepEqual(entry.disclosures.map(item => [item.original_ref, item.before.value.definition.value,
      item.after.value.definition.value]), after.disclosures.pairs.map(pair =>
      [pair.original_ref, pair.original.kind, pair.replacement.kind]));
    assert.deepEqual(entry.disclosures.map(item => item.original_ref), selected);
    assert.ok(entry.disclosures.every(item => item.before.value.face.state === 'known' && item.after.value.face.state === 'known'));
    assert.equal(history.apply(JSON.parse(JSON.stringify(result))), 'duplicate');
    const writer = createSharedAssetStore();
    const packed = writer.writeSnapshot(start);
    const disk = JSON.parse(JSON.stringify(packed));
    const restored = createSharedAssetStore({ assets: disk.assets }).readSnapshot(disk.snapshot);
    const reopened = createCliHistory(restored);
    assert.equal(reopened.apply(JSON.parse(JSON.stringify(result))), 'committed');
    assert.deepEqual([...reopened.view()][0].disclosures, entry.disclosures);
    for (const { replacement } of after.disclosures.pairs) {
      assert.ok(!JSON.stringify(start.observation).includes(replacement.kind));
    }
  });
}

for (const [mode, scenario, count] of [
  ['default', '3', 3], ['policy', '3', 3], ['default', '2', 2], ['default', '1', 1],
  ['default', '0', 0], ['default', '3_unrelated', 0],
]) {
  test(mode + ' Darv option settles its automatic transforms (' + scenario + ')', {
    skip: !directory && 'Set AUTOSPIRE_ASTROLABE_FIXTURES to the native Darv captures',
  }, async () => {
    const { rows, identity, before, pollBefore, after, pollAfter } =
      parseObservationFixture(readFileSync(join(directory, 'auto-' + mode + '-' + scenario + '.json')));
    const published = identity.runtime_identity.headless.sha256;
    const command = rows.find(row => row.action === 'choose_option');
    const option = before.autospire.choices.find(row => row.index === command.args.option_index);
    const action = { operation: 'choose', control: 'submit', selected: [option.ref] };
    const session = createCliSession({ run_id: 'darv-auto', catalog_id: '1'.repeat(64), publication_id: published,
      initialFrame: before,
      send(sent) { assert.deepEqual(sent, command); return after; },
    });
    const start = session.current;
    const history = createCliHistory(start);
    assert.equal(start.observation.scene.type, 'event');
    const result = await session.submit({ request_id: 'darv-relic', before: start.decision, action });
    assert.equal(result.receipt.status, 'advanced', result.receipt.reason?.detail);
    assert.equal(result.receipt.next.observation.scene.type, 'map');
    assert.equal(result.receipt.disclosures.length, count);
    assert.equal(result.evidence.disclosures, count ? 'partial' : 'not_provided');
    assert.equal(history.apply(result), 'committed');
    const [entry] = history.view();
    assert.deepEqual(entry.disclosures.map(item => item.original_ref), after.disclosures?.pairs.map(pair => pair.original_ref) ?? []);
    for (const item of entry.disclosures) {
      assert.equal(item.before.value.face.state, 'known');
      assert.equal(item.after.value.face.state, 'known');
    }
    assert.equal(pollBefore.disclosures, undefined);
    assert.equal(pollAfter.disclosures, undefined);
  });
}
