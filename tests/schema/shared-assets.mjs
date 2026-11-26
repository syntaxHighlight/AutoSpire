import assert from 'node:assert/strict';
import { parseObservationFixture } from './observation-fixture.mjs';
import { createHash } from 'node:crypto';
import { createReadStream, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import test from 'node:test';
import { compileActionCodec } from '../../src/schema/action-codec.mjs';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import {
  canonicalJson, createCardGroupKey, createSharedAssetStore, packCliReceipt, unpackCliReceipt,
} from '../../src/schema/shared-assets.mjs';

const known = value => ({ state: 'known', value });
const inline = value => ({ kind: 'inline', value });
const reference = id => ({ kind: 'reference', id });
const unknown = { state: 'unknown' };
const absent = { state: 'not_provided' };
const face = {
  title: known([{ kind: 'text', emphasis: 'plain', text: 'Ä' }]),
  notes: absent,
  description: unknown,
};
const faceId = createHash('sha256').update(
  '{"kind":"public_face","value":{"description":{"state":"unknown"},"notes":{"state":"not_provided"},"title":{"state":"known","value":[{"emphasis":"plain","kind":"text","text":"Ä"}]}}}',
).digest('hex');
const bytes = value => Buffer.byteLength(JSON.stringify(value));
const jsonCopy = value => JSON.parse(JSON.stringify(value));
const deck = (description = inline(face)) => ({
  groups: [{ description: { face: known(description) }, views: absent, count: 1 }],
  display_order: known([0]), sequence: { state: 'not_applicable' },
});

function fixture(revision = 1, deckBlock = inline(deck())) {
  const key = 'card-' + revision;
  return {
    schema: 'scene-action-v2',
    decision: { run_id: 'assets', revision },
    catalog_id: 'fixture-catalog', publication_id: 'fixture-publication',
    observation: {
      player: { deck: known(deckBlock) },
      scene: { type: 'card_select', candidates: [{ kind: 'reference', key }] },
      card_refs: [{ key, zone: 'deck', group: 0, display_position: known(0), sequence_position: unknown }],
      inspections: absent,
    },
    actions: { kind: 'active', rules: [{ kind: 'finite', legal: [{ operation: 'choose', control: 'submit', selected: [key] }] }] },
  };
}

test('receipt persistence reuses only the original before observation', () => {
  const before = fixture(0);
  const base = { before: before.decision, request_id: 'last', observed: before.observation };
  for (const receipt of [
    { ...base, status: 'abandoned' },
    { ...base, status: 'interrupted', reason: { code: 'result_unconfirmed', detail: 'CLI closed' } },
  ]) {
    const packed = packCliReceipt(receipt, before);
    assert.deepEqual(packed, {
      ...receipt, observed: { kind: 'before_observation', run_id: 'assets', revision: 0 },
    });
    assert.equal(receipt.observed, before.observation);
    const storedBefore = jsonCopy(before);
    const restored = unpackCliReceipt(jsonCopy(packed), storedBefore);
    assert.deepEqual(restored, receipt);
    assert.equal(restored.observed, storedBefore.observation);

    for (const observed of [fixture(1).observation, jsonCopy(before.observation), null]) {
      const independent = { ...receipt, observed };
      assert.equal(packCliReceipt(independent, before), independent);
      assert.equal(unpackCliReceipt(independent, before), independent);
    }
    const mismatched = { ...receipt, before: { ...before.decision, revision: 1 } };
    assert.equal(packCliReceipt(mismatched, before), mismatched);
  }
  for (const status of ['advanced', 'terminal']) {
    const success = { before: before.decision, request_id: 'last', status, next: fixture(1) };
    assert.equal(packCliReceipt(success, before), success);
    assert.equal(unpackCliReceipt(success, before), success);
  }
});

test('receipt persistence rejects damaged and misbound before observation references', () => {
  const before = fixture(1);
  const stored = jsonCopy(packCliReceipt({
    status: 'abandoned', before: before.decision, request_id: 'last', observed: before.observation,
  }, before));
  const fail = (receipt, snapshot) =>
    assert.throws(() => unpackCliReceipt(receipt, snapshot), /Invalid CLI receipt before_observation reference/);
  fail(stored);
  fail(stored, fixture(2));
  fail(stored, { ...before, decision: { ...before.decision, run_id: 'another-run' } });
  fail(stored, { ...before, observation: null });
  fail({ ...stored, status: 'advanced' }, before);
  fail({ ...stored, before: { ...before.decision, revision: 2 } }, fixture(2));
  for (const observed of [
    { kind: 'before_observation', run_id: 'assets' },
    { ...stored.observed, revision: '1' },
    { ...stored.observed, run_id: 'another-run' },
    { ...stored.observed, value: before.observation },
  ]) fail({ ...stored, observed }, before);
});

test('canonical JSON uses JCS number and key ordering and rejects non-JSON values', () => {
  const value = { '\ufb33': null, '😀': false, '€': true, 2: -0, 10: [1e+30, 333333333.33333329, '\n'] };
  assert.equal(canonicalJson(value), '{"10":[1e+30,333333333.3333333,"\\n"],"2":0,"€":true,"😀":false,"\ufb33":null}');
  assert.throws(() => canonicalJson({ value: Infinity }), /JSON value/);
  assert.throws(() => canonicalJson({ value: '\ud800' }), /Unicode/);
  const recursive = [];
  recursive.push(recursive);
  assert.throws(() => canonicalJson(recursive), /cyclic/);
});

test('canonical card group keys use the shared identity of current faces, previews, and tips', () => {
  const group = {
    description: { face: known(inline(face)) },
    views: known([{
      variant: 'upgrade', certainty: 'canonical_preview',
      card: { face: known(inline(jsonCopy(face))) },
      tips: known([{ kind: 'text', content: inline(face) }]),
    }]),
  };
  const cardGroupKey = createCardGroupKey();
  const snapshot = fixture();
  snapshot.observation.player.deck.value.value.groups[0] = { ...group, count: 1 };
  const original = jsonCopy(snapshot);
  const key = cardGroupKey(group);
  const { snapshot: compact, assets } = createSharedAssetStore().writeSnapshot(snapshot);
  const { description, views } = assets.find(asset => asset.kind === 'deck').value.groups[0];
  assert.equal(key, canonicalJson({ description, views }));
  assert.equal(key, cardGroupKey({ views, description }));
  assert.equal(assets.filter(asset => asset.kind === 'public_face').length, 1);
  assert.deepEqual(snapshot, original);
  assert.deepEqual(createSharedAssetStore({ assets }).readSnapshot(compact), original);

  const faceWithDifferentFieldOrder = { description: face.description, notes: face.notes, title: face.title };
  assert.equal(key, cardGroupKey({ ...group, description: { face: known(inline(faceWithDifferentFieldOrder)) } }));
  const changed = jsonCopy(group);
  changed.views.value[0].tips.value[0].content.value.title.value[0].text = '';
  assert.notEqual(key, cardGroupKey(changed));
  assert.notEqual(key, cardGroupKey({ ...group, views: absent }));
});

test('inline and referenced child faces yield the same deck identity across revisions', () => {
  const writes = [];
  const store = createSharedAssetStore({ writeAsset: asset => writes.push(asset) });
  const first = store.writeSnapshot(fixture());
  assert.deepEqual(first.assets.map(asset => asset.kind), ['public_face', 'deck']);
  assert.equal(first.assets[0].id, faceId);
  const deckId = first.assets[1].id;
  assert.deepEqual(first.assets[1].value.groups[0].description.face, known(reference(faceId)));

  const second = store.writeSnapshot(fixture(2, inline(deck(reference(faceId)))));
  assert.deepEqual(writes, first.assets);
  assert.deepEqual(second.assets, []);
  assert.deepEqual(first.snapshot.observation.player.deck, known(reference(deckId)));
  assert.deepEqual(second.snapshot.observation.player.deck, known(reference(deckId)));
  assert.deepEqual(second.snapshot.observation.scene.candidates, [{ kind: 'reference', key: 'card-2' }]);
  assert.deepEqual(second.snapshot.actions, fixture(2).actions);
  const otherRun = { ...fixture(), decision: { run_id: 'another-run', revision: 1 } };
  assert.throws(() => store.writeSnapshot(otherRun), /single run/);
  assert.throws(() => store.readSnapshot(otherRun), /single run/);

  const imported = createSharedAssetStore({ assets: jsonCopy(first.assets) });
  assert.deepEqual(imported.readSnapshot(jsonCopy(first.snapshot)), fixture());
  assert.deepEqual(imported.readSnapshot(jsonCopy(second.snapshot)), fixture(2));
  assert.deepEqual(imported.resolve(reference(deckId), 'deck'), deck());

  const alternate = createSharedAssetStore({ assets: [{ id: deckId, kind: 'deck', value: deck() }] });
  assert.deepEqual(alternate.readSnapshot(first.snapshot), fixture());
  assert.deepEqual(alternate.writeSnapshot(first.snapshot).assets.map(asset => asset.id), [faceId]);
});

test('cold reads share verified leaves without retaining caller-owned snapshot or asset objects', () => {
  const writer = createSharedAssetStore();
  const first = writer.writeSnapshot(fixture());
  const second = writer.writeSnapshot(fixture(2));
  const supplied = jsonCopy(first.assets);
  const packed = jsonCopy(first.snapshot);
  const store = createSharedAssetStore({ assets: supplied });
  const firstRead = store.readSnapshot(packed);
  const secondRead = store.readSnapshot(jsonCopy(second.snapshot));
  const publicFace = snapshot => snapshot.observation.player.deck.value.value.groups[0].description.face.value.value;

  assert.deepEqual(firstRead, fixture());
  assert.deepEqual(secondRead, fixture(2));
  assert.equal(publicFace(firstRead), publicFace(secondRead));
  assert.ok(Object.isFrozen(publicFace(firstRead).title.value[0]));
  assert.ok(Object.isFrozen(firstRead.observation.card_refs[0]));
  packed.observation.card_refs[0].key = 'edited input';
  supplied[0].value.title.value[0].text = 'edited asset';
  assert.deepEqual(firstRead, fixture());
  assert.deepEqual(secondRead, fixture(2));
});

test('rejects missing, mismatched, tampered, and cyclic referenced blocks', () => {
  const first = createSharedAssetStore().writeSnapshot(fixture());
  const [faceAsset, deckAsset] = first.assets;
  const store = createSharedAssetStore({ assets: first.assets });
  assert.throws(() => store.readSnapshot(fixture(1, reference('a'.repeat(64)))), /unresolved shared reference/);
  assert.throws(() => store.readSnapshot(fixture(1, reference(faceAsset.id))), /expected deck.*found public_face/);
  assert.throws(() => store.writeSnapshot(fixture(1, inline(deck(faceAsset.value)))), /public_face wrapper/);

  const tampered = createSharedAssetStore({
    assets: [faceAsset, { ...deckAsset, value: { ...deckAsset.value, display_order: known([]) } }],
  });
  assert.throws(() => tampered.readSnapshot(first.snapshot), /content hash mismatch/);
  const cyclic = createSharedAssetStore({ assets: [{ ...deckAsset, value: deck(reference(deckAsset.id)) }] });
  assert.throws(() => cyclic.readSnapshot(first.snapshot), /cyclic shared reference/);
  const cyclicDeck = deck();
  cyclicDeck.groups[0].description.other = cyclicDeck;
  assert.throws(() => store.writeSnapshot(fixture(1, inline(cyclicDeck))), /cyclic inline value/);
});

test('self-contained snapshots resolve forward inline siblings in either order with the repository offline', () => {
  const input = fixture(1, inline(deck(reference(faceId))));
  const inspection = known([{ kind: 'detail', subject: { kind: 'player' }, content: inline(face) }]);
  input.observation.inspections = inspection;
  const reversed = { ...input, observation: Object.fromEntries(Object.entries(input.observation).reverse()) };
  const expected = fixture();
  expected.observation.inspections = inspection;
  const repositoryError = new Error('repository offline');
  let reads = 0;
  const store = createSharedAssetStore({ readAsset() { reads++; throw repositoryError; } });
  assert.deepEqual(store.readSnapshot(input), expected);
  assert.deepEqual(store.readSnapshot(reversed), expected);
  assert.equal(reads, 0);
  const first = store.writeSnapshot(input);
  const second = store.writeSnapshot(reversed);
  assert.deepEqual(first.assets.map(asset => asset.kind), ['public_face', 'deck']);
  assert.deepEqual(second.snapshot, first.snapshot);
  assert.deepEqual(second.assets, []);
  assert.equal(reads, 0);
  const cold = createSharedAssetStore({ readAsset() { throw repositoryError; } });
  assert.throws(() => cold.readSnapshot(first.snapshot), error => error === repositoryError);
});

test('resolves only used assets and retries an incomplete write without repeating its successful child', () => {
  const repository = new Map(), writes = [], reads = [];
  let fail = true;
  const store = createSharedAssetStore({
    writeAsset(asset) {
      if (asset.kind === 'deck' && fail) throw new Error('write unavailable');
      assert.ok(!repository.has(asset.id));
      writes.push(asset.kind);
      repository.set(asset.id, JSON.stringify(asset));
    },
  });
  assert.throws(() => store.writeSnapshot(fixture()), /write unavailable/);
  assert.deepEqual(writes, ['public_face']);
  fail = false;
  const persisted = store.writeSnapshot(fixture());
  assert.deepEqual(writes, ['public_face', 'deck']);
  assert.deepEqual(persisted.assets.map(asset => asset.kind), ['deck']);

  const cold = createSharedAssetStore({ readAsset(id) {
    reads.push(id);
    return JSON.parse(repository.get(id));
  } });
  assert.deepEqual(reads, []);
  assert.deepEqual(cold.readSnapshot(jsonCopy(persisted.snapshot)), fixture());
  assert.deepEqual(cold.readSnapshot(jsonCopy(persisted.snapshot)), fixture());
  assert.deepEqual(reads, [persisted.assets[0].id, faceId]);
});

test('recovers wx collisions only when the stored asset hash can be verified', t => {
  const directory = mkdtempSync(join(tmpdir(), 'autospire-shared-assets-'));
  t.after(() => rmSync(directory, { recursive: true }));
  const lostReply = new Error('inserted but reply lost');
  let attempts = 0, readable = false;
  const repository = {
    writeAsset(asset) {
      attempts++;
      writeFileSync(join(directory, asset.id), JSON.stringify(asset), { flag: 'wx' });
      if (!readable) throw lostReply;
    },
    readAsset(id) {
      if (!readable) throw new Error('storage unavailable');
      try {
        return JSON.parse(readFileSync(join(directory, id), 'utf8'));
      } catch (error) {
        if (error.code === 'ENOENT') return undefined;
        throw error;
      }
    },
  };
  const writer = createSharedAssetStore(repository);
  assert.throws(() => writer.writeSnapshot(fixture()), error => error === lostReply);
  assert.equal(attempts, 1);
  readable = true;
  const retry = writer.writeSnapshot(fixture());
  assert.deepEqual(retry.assets.map(asset => asset.kind), ['deck']);
  assert.equal(attempts, 3);
  assert.deepEqual(writer.readSnapshot(retry.snapshot), fixture());

  const competing = createSharedAssetStore(repository);
  const recovered = competing.writeSnapshot(fixture());
  assert.deepEqual(recovered.snapshot, retry.snapshot);
  assert.deepEqual(recovered.assets, []);
  assert.equal(attempts, 5);

  const tampered = { id: faceId, kind: 'public_face', value: { ...face, title: known([]) } };
  writeFileSync(join(directory, faceId), JSON.stringify(tampered));
  assert.throws(() => createSharedAssetStore(repository).writeSnapshot(fixture()), /content hash mismatch/);
  assert.equal(attempts, 6);
});

test('a persisted large public face leaves only a deduplication identifier and is verified on cold reads', () => {
  const repository = new Map(), reads = [];
  const store = createSharedAssetStore({
    readAsset(id) {
      reads.push(id);
      return JSON.parse(repository.get(id));
    },
    writeAsset(asset) {
      assert.ok(!repository.has(asset.id));
      repository.set(asset.id, JSON.stringify(asset));
    },
  });
  const longDescription = 'a'.repeat(256 * 1024);
  let first;
  for (let revision = 1; revision <= 12; revision++) {
    const snapshot = fixture(revision);
    snapshot.observation.inspections = known([
      { kind: 'detail', subject: { kind: 'player' }, content: inline({ ...face,
        description: known([{ kind: 'text', emphasis: 'plain', text: revision + longDescription }]) }) },
    ]);
    const packed = store.writeSnapshot(snapshot);
    const content = packed.snapshot.observation.inspections.value[0].content;
    assert.ok(packed.assets.some(asset => asset.kind === 'public_face' && asset.id === content.id));
    if (revision === 1) first = { snapshot, packed: packed.snapshot, id: content.id };
  }
  const before = repository.size;
  assert.deepEqual(store.writeSnapshot(first.snapshot).assets, []);
  assert.equal(repository.size, before);
  assert.deepEqual(reads, []);
  assert.deepEqual(store.readSnapshot(first.packed), first.snapshot);
  assert.deepEqual(store.readSnapshot(first.packed), first.snapshot);
  assert.deepEqual(reads, [first.id, first.id]);
});

test('raw stored parents can still supply embedded children after the first read', () => {
  const source = createSharedAssetStore().writeSnapshot(fixture());
  const deckAsset = source.assets.find(asset => asset.kind === 'deck');
  const raw = { ...deckAsset, value: deck() };
  let reads = 0;
  const store = createSharedAssetStore({ readAsset(id) {
    assert.equal(id, deckAsset.id);
    reads++;
    return raw;
  } });
  assert.deepEqual(store.readSnapshot(source.snapshot), fixture());
  assert.deepEqual(store.readSnapshot(source.snapshot), fixture());
  assert.equal(reads, 2);
});

const captureDirectory = process.env.AUTOSPIRE_SHARED_CAPTURE_DIR;
for (const wire of ['default', 'policy']) {
  test('reads unchanged action domains from existing ' + wire + ' combat captures', {
    skip: !captureDirectory && 'Set AUTOSPIRE_SHARED_CAPTURE_DIR to the directory of saved v2 CLI captures',
  }, async t => {
    const source = createReadStream(join(captureDirectory, wire + '-v2.jsonl'));
    const rows = createInterface({ input: source, crlfDelay: Infinity });
    const repository = new Map();
    const writer = createSharedAssetStore({ writeAsset(asset) {
      assert.ok(!repository.has(asset.id));
      repository.set(asset.id, JSON.stringify(asset));
    } });
    const reader = createSharedAssetStore({ readAsset: id => JSON.parse(repository.get(id)) });
    const revisions = new Set();
    const added = [];
    let previousAction, previousDeck, previousMap, rawBytes = 0, compactBytes = 0;
    try {
      for await (const line of rows) {
        const { frame } = parseObservationFixture(line);
        if (frame?.decision !== 'combat_play') continue;
        const decision = readCliDecision(frame);
        if (revisions.has(decision.revision)) continue;
        revisions.add(decision.revision);
        const binding = bindCliActions(decision);
        assert.equal(binding.kind, 'active');
        const snapshot = {
          schema: 'scene-action-v2',
          decision: { run_id: wire, revision: revisions.size },
          catalog_id: 'capture-catalog', publication_id: wire + '-capture-publication',
          observation: projectCliObservation(decision, binding), actions: binding.actions,
        };
        const packed = writer.writeSnapshot(snapshot);
        added.push(packed.assets.length);
        const recorded = jsonCopy(packed.snapshot);
        const deckReference = recorded.observation.player.deck.value;
        const mapReference = recorded.observation.scene.map.value.layout;
        assert.equal(deckReference.kind, 'reference');
        assert.equal(mapReference.kind, 'reference');
        if (previousDeck) assert.deepEqual(deckReference, previousDeck);
        if (previousMap) assert.deepEqual(mapReference, previousMap);
        previousDeck = deckReference;
        previousMap = mapReference;
        assert.equal(packed.assets.filter(asset => asset.kind === 'deck').length, revisions.size === 1 ? 1 : 0);
        assert.equal(packed.assets.filter(asset => asset.kind === 'map_layout').length, revisions.size === 1 ? 1 : 0);

        const restored = reader.readSnapshot(recorded);
        assert.deepEqual(restored, snapshot);
        const codec = compileActionCodec(restored);
        if (previousAction) assert.equal(codec.decode(previousAction), null);
        const action = snapshot.actions.rules.flatMap(rule => rule.legal).find(Boolean);
        previousAction = codec.encode(action);
        assert.deepEqual(codec.decode(previousAction), action);
        assert.deepEqual(previousAction, compileActionCodec(snapshot).encode(action));
        rawBytes += bytes(snapshot);
        compactBytes += bytes(recorded);
        if (revisions.size === 3) break;
      }
    } finally {
      rows.close();
      source.destroy();
    }
    assert.equal(revisions.size, 3);
    const assetBytes = [...repository.values()].reduce((total, asset) => total + Buffer.byteLength(asset), 0);
    assert.equal(added.reduce((total, value) => total + value, 0), repository.size);
    assert.ok(compactBytes + assetBytes < rawBytes);
    t.diagnostic(JSON.stringify({ revisions: revisions.size, assetsAdded: added, assetCount: repository.size,
      inlineSnapshotBytes: rawBytes, compactSnapshotBytes: compactBytes, assetBytes }));
  });
}
