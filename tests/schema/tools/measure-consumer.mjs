// node tests/schema/tools/measure-consumer.mjs <new scratch directory> <capture> [...]
// Inputs are collector JSONL, a captured decision JSON, or a native {before, command, after} JSON fixture.
// No engine or model is launched. Byte counts distinguish captured wire from JSON re-encoding.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { closeSync, mkdirSync, openSync, readFileSync, writeFileSync, writeSync } from 'node:fs';
import { join } from 'node:path';
import { isDeepStrictEqual } from 'node:util';
import { getHeapStatistics } from 'node:v8';
import { bindCliActions } from '../../../src/schema/cli-actions.mjs';
import { createCliObservationProjector, projectCliObservation } from '../../../src/schema/cli-observation.mjs';
import { cliObservationSchema, readCliAdvance, readCliDecision, readCliDisclosures } from '../../../src/schema/cli-publication.mjs';
import { compileActionCodec } from '../../../src/schema/action-codec.mjs';
import { createCliSession } from '../../../src/schema/cli-session.mjs';
import { createSharedAssetStore } from '../../../src/schema/shared-assets.mjs';

const [directory,...files] = process.argv.slice(2);
if (!directory || !files.length) throw new Error('Expected a new scratch directory and one or more captures');
mkdirSync(directory);
const digest = value => createHash('sha256').update(value).digest('hex');
const catalog_id = digest(readFileSync(new URL('../../../data/catalog-24724944.json', import.meta.url)));
const warmup = 12, iterations = 65;
const report = {
  node: process.version, platform: process.platform, arch: process.arch, warmup, iterations, catalog_id,
  inputs: [], frames: [], receipts: [], advances: [], rejections: [], errors: [],
};
function measure(call) {
  for (let i=0; i<warmup; i++) call();
  const duration = new Float64Array(iterations);
  const allocated = getHeapStatistics().total_allocated_bytes;
  for (let i=0; i<iterations; i++) {
    const start = performance.now();
    call();
    duration[i] = (performance.now()-start)*1000;
  }
  const bytes = getHeapStatistics().total_allocated_bytes - allocated;
  duration.sort();
  return {p50_us:+duration[Math.floor(iterations*.5)].toFixed(2), p95_us:+duration[Math.floor(iterations*.95)].toFixed(2),
    allocated_b_per_op:Number.isFinite(bytes) ? Math.round(bytes/iterations) : null};
}
function firstComplete(codec) {
  const prefix = [];
  for (;;) {
    const next = codec.inspect_prefix(prefix);
    if (next.kind === 'complete') return next.action;
    if (next.kind !== 'branch' || !next.legal_next.length) throw new Error('Incomplete legal prefix');
    prefix.push(next.legal_next[0]);
  }
}
// Deterministic diagnostic policy input selected solely from public values.
function features(observation) {
  const {character, act, floor, hp, max_hp, gold, block, combat} = observation.player;
  return {scene:observation.scene.type, character, act, floor, hp, max_hp, gold, block,
    energy:combat.state === 'known' ? combat.value.energy : {state:combat.state}};
}
function persist(name, value) {
  const path = join(directory, name + '.json');
  const text = JSON.stringify(value);
  const descriptor = openSync(path, 'wx');
  const writeStart = performance.now();
  try { writeSync(descriptor, text); } finally { closeSync(descriptor); }
  const write = performance.now() - writeStart;
  const readStart = performance.now();
  const restored = JSON.parse(readFileSync(path, 'utf8'));
  const read = performance.now() - readStart;
  assert.deepEqual(restored, value);
  return { restored, store_bytes: Buffer.byteLength(text), disk_write_once_us: +(write * 1000).toFixed(2),
    disk_read_parse_once_us: +(read * 1000).toFixed(2) };
}

function verifyPrefixes(codec, restored, tokens) {
  let logProbability = 0;
  const widths = [];
  for (let length = 0; length <= tokens.length; length++) {
    const prefix = tokens.slice(0, length);
    const state = codec.inspect_prefix(prefix);
    assert.deepEqual(restored.inspect_prefix(prefix), state);
    if (length < tokens.length) {
      assert.equal(state.kind, 'branch');
      widths.push(state.legal_next.length);
      logProbability -= Math.log(state.legal_next.length);
    } else assert.equal(state.kind, 'complete');
  }
  return { widths, masked_uniform_log_probability: logProbability };
}

// Each input gets an initially empty repository and a reader independent of the
// writer. The first verification starts with a cold reader; later checks reuse it.
function sharedArchive(fileIndex) {
  const blocks = join(directory, `blocks-${fileIndex}`);
  mkdirSync(blocks);
  let totalBytes = 0;
  let reads = 0;
  let blockReads = 0;
  const filename = id => join(blocks, id + '.json');
  const readBlock = id => JSON.parse(readFileSync(filename(id), 'utf8'));
  const writer = createSharedAssetStore({ readAsset: readBlock, writeAsset(asset) {
    const bytes = Buffer.from(JSON.stringify(asset));
    writeFileSync(filename(asset.id), bytes, { flag: 'wx' });
    totalBytes += bytes.length;
  } });
  const reader = createSharedAssetStore({ readAsset(id) {
    blockReads++;
    return readBlock(id);
  } });
  return (name, snapshot) => {
    const previous = totalBytes;
    const previousBlockReads = blockReads;
    const start = performance.now();
    const packed = writer.writeSnapshot(snapshot);
    const { restored, store_bytes } = persist(name + '-shared', packed.snapshot);
    assert.deepEqual(reader.readSnapshot(restored), snapshot);
    return { reference_bytes: store_bytes, new_blocks: packed.assets.length, new_block_bytes: totalBytes - previous,
      reader_cache: reads++ === 0 ? 'cold_store' : 'reused_store', reader_block_reads: blockReads - previousBlockReads,
      write_and_verified_read_us: +((performance.now() - start) * 1000).toFixed(2) };
  };
}

function frameCheck(fileIndex, index, phase, row, publication_id, archive) {
  const text = JSON.stringify(row.frame);
  const source = () => readCliDecision(JSON.parse(text));
  const d = source(), b = bindCliActions(d);
  if (b.kind === 'incomplete') throw new Error(JSON.stringify(b.gaps));
  const active = b.kind === 'active';
  const header = {schema:'scene-action-v2',decision:{run_id:'diagnostic-'+fileIndex,revision:index},catalog_id,publication_id};
  function project(decision,binding) {
    return {...header, observation:projectCliObservation(decision,binding), actions:binding.actions};
  }
  const snapshot = project(d,b);
  const repeatProjection = createCliObservationProjector();
  assert.deepEqual(repeatProjection(d, b), snapshot.observation);
  const codec = active ? compileActionCodec(snapshot) : null;
  const action = active ? firstComplete(codec) : null;
  function submit(codec, binding, decision) {
    const encoded = codec.encode(action);
    const decoded = codec.decode(encoded);
    const command = binding.route(decoded,decision.revision);
    if (!command) throw new Error('Lost native route');
    return {encoded,command};
  }
  // The reference keeps the observation and action readers independent. Both sides
  // run the same codec and feature projection. Only decoding and binding are shared.
  function pipeline(shared) {
    const observationDecision = source();
    const observationBinding = bindCliActions(observationDecision);
    const output = project(observationDecision,observationBinding);
    const decision = shared ? observationDecision : source();
    const binding = shared ? observationBinding : bindCliActions(decision);
    const compiled = compileActionCodec({...output, actions:binding.actions});
    return {snapshot:output,input:features(output.observation),...submit(compiled,binding,decision)};
  }
  const shared = active ? pipeline(true) : null;
  if (active) assert.deepEqual(shared,pipeline(false));
  const { restored: saved, ...storage } = persist(`${fileIndex}-${index}`, shared?.snapshot ?? snapshot);
  assert.deepEqual(saved,snapshot);
  let witness = null;
  let routes = null;
  if (active) {
    const validated = submit(codec,b,d);
    assert.deepEqual(validated.command, shared.command);
    const readCodec = compileActionCodec(saved);
    assert.deepEqual(readCodec.decode(validated.encoded),action);
    assert.deepEqual(features(saved.observation),shared.input);
    witness = verifyPrefixes(codec, readCodec, validated.encoded.tokens);
    if (snapshot.actions.rules.every(rule => rule.kind === 'finite')) {
      routes = snapshot.actions.rules.flatMap(rule => rule.legal).map(action => {
        const encoded = codec.encode(action);
        assert.deepEqual(readCodec.decode(encoded), action);
        return b.route(action, d.revision);
      });
      assert.deepEqual(routes, d.publication.legal_actions.map(row => row.command));
    }
  }
  report.frames.push({fileIndex,phase,revision:d.revision,
    source_bytes: row.bytes ?? Buffer.byteLength(text), byte_basis: row.bytes === undefined ? 'json_reencoded' : 'captured_wire_line',
    ...storage, shared_archive: archive(`${fileIndex}-${index}`, saved),
    input_bytes: active ? Buffer.byteLength(JSON.stringify(shared.input)) : null,
    terminal: active ? undefined : { result: saved.observation.scene.result, outcome_source: d.state.outcome_source ?? null },
    normal_action_rows:d.publication.legal_actions.length, verified_finite_routes: routes?.length ?? null,
    fixed_prefix: witness,
    parse_validate:measure(source), bind:measure(()=>bindCliActions(d)), observation:measure(()=>project(d,b)),
    same_frame_warm_observation:measure(()=>repeatProjection(d, b)),
    policy_features: active ? measure(()=>features(snapshot.observation)) : null,
    compile: active ? measure(()=>compileActionCodec(snapshot)) : null,
    encode_decode_route: active ? measure(()=>submit(codec,b,d)) : null, serialize:measure(()=>JSON.stringify(snapshot)),
    independent_readers: active ? measure(()=>pipeline(false)) : null,
    shared_reader: active ? measure(()=>pipeline(true)) : null});
}

async function receiptCheck(fileIndex, { before, command, after, cached }, publication_id) {
  const start = readCliDecision(before);
  const next = readCliDecision(after);
  const row = start.publication.legal_actions.find(row => isDeepStrictEqual(row.command, command));
  const source = row?.parameters.find(parameter => parameter.role === 'source')?.ref;
  assert.ok(source, 'Expected a captured card source for the disclosure');
  assert.equal(start.publication.cards.find(card => card.ref === source)?.kind, 'CARD.HIDDEN_GEM');
  let calls = 0;
  const session = createCliSession({ initialFrame: before, catalog_id, publication_id,
    run_id: 'disclosure-' + fileIndex, send: supplied => { calls++; assert.deepEqual(supplied, command); return after; } });
  assert.ok(session.current, session.interruption?.detail);
  const action = { operation: 'use', source, target: null };
  const request = { before: session.current.decision, request_id: 'hidden-gem', action };
  const result = await session.submit(request);
  assert.equal(result.receipt.status, 'advanced', result.receipt.reason?.detail);
  assert.equal(result.evidence.before_cli_revision, start.revision);
  assert.equal(result.evidence.after_cli_revision, next.revision);
  assert.equal(result.evidence.disclosures, 'partial');
  assert.equal(result.receipt.disclosures[0]?.after.value.definition.value, 'CARD.DRAIN_POWER');
  assert.equal(result.receipt.disclosures[0].after.value.parameters.instance.value[0].value.value.value, 2);
  if (cached) {
    const { disclosures, ...decision } = after;
    assert.deepEqual(cached, decision);
  }
  assert.equal(await session.submit(request), result);
  assert.equal(calls, 1);

  const { restored, ...storage } = persist(`${fileIndex}-receipt`, { action, ...result });
  assert.deepEqual(restored.receipt.next, session.current);
  assert.equal(restored.receipt.next.observation.disclosures, undefined);
  report.receipts.push({ fileIndex, ...storage,
    source_bytes: Buffer.byteLength(JSON.stringify(after)), byte_basis: 'json_reencoded',
    raw_disclosure_bytes: Buffer.byteLength(JSON.stringify(after.disclosures)),
    disclosures: restored.receipt.disclosures.length,
    disclosures_sha256: digest(JSON.stringify(restored.receipt.disclosures)),
    project_disclosures: measure(() => readCliDisclosures(after.disclosures, { before: start, command, after: next })),
    serialize_receipt_with_evidence: measure(() => JSON.stringify({ action, ...result })),
  });
}

for (const [fileIndex, path] of files.entries()) {
  const text = readFileSync(path, 'utf8');
  const capture_sha256 = digest(text);
  const fixture = path.endsWith('.json') ? JSON.parse(text) : null;
  const records = fixture ? [{ frame: fixture.after ?? fixture }]
    : text.trimEnd().split('\n').map(line => JSON.parse(line));
  const identity = fixture ? fixture.identity ?? null : records[0];
  if (!fixture) assert.equal(identity.type, 'identity');
  const publication_id = digest(JSON.stringify(identity
    ? [identity.engine, identity.game, cliObservationSchema, identity.act_pool,
      ...(identity.crystal_cache_sha256 ? ['local_crystal_cache'] : [])]
    : [capture_sha256, cliObservationSchema]));
  const selection = new Map();
  let frames = 0;
  let current;
  for (const [index, row] of records.entries()) {
    if (row.frame?.type === 'error') {
      report.rejections.push({ fileIndex, index, label: row.label, kind: row.frame.error_kind, message: row.frame.message });
      continue;
    }
    if (row.frame?.type === 'advance_result') {
      try {
        const start = current;
        assert.equal(row.command?.cmd, 'advance');
        const read = readCliAdvance(start, row.frame, row.command);
        current = read.final;
        const { restored, ...storage } = persist(`${fileIndex}-${index}-advance`, row.frame);
        assert.deepEqual(readCliAdvance(start, restored, row.command), read);
        report.advances.push({ fileIndex, index, ...storage, source_bytes: row.bytes,
          transitions: read.transitions.length, stop: read.stop });
      } catch (error) { report.errors.push({ fileIndex, index, message: error.message }); }
      continue;
    }
    if (row.frame?.type !== 'decision') continue;
    try {
      current = readCliDecision(row.frame);
      frames++;
      const phase = row.frame.minigame ?? current.phase;
      const bytes = row.bytes ?? Buffer.byteLength(JSON.stringify(row.frame));
      if (!selection.has(phase) || bytes > selection.get(phase).bytes) selection.set(phase, { row, index, bytes });
    } catch (error) { report.errors.push({ fileIndex, index, message: error.message }); }
  }
  report.inputs.push({ path, capture_sha256, identity, publication_id, frames, selected: selection.size,
    completed: fixture ? null : records.at(-1)?.type === 'completed' });
  const archive = sharedArchive(fileIndex);
  for (const [phase, { row, index }] of selection) {
    try { frameCheck(fileIndex, index, phase, row, publication_id, archive); }
    catch (error) { report.errors.push({ fileIndex, phase, index, message: error.message.slice(0, 450) }); }
  }
  if (fixture?.before) {
    try { await receiptCheck(fileIndex, fixture, publication_id); }
    catch (error) { report.errors.push({ fileIndex, phase: 'card_disclosure', message: error.message.slice(0, 450) }); }
  }
}
console.log(JSON.stringify(report,null,2));
if (report.errors.length) process.exitCode = 1;
