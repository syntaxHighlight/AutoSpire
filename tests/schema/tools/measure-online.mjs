import { createHash, randomUUID } from 'node:crypto';
import { closeSync, openSync, readFileSync, writeSync } from 'node:fs';
import { arch, cpus, platform, release } from 'node:os';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { cliPolicyHistorySchema, createCliHistory } from '../../../src/schema/cli-history.mjs';
import { buildCliDefinitionCatalog, cliProgressProfile, cliRuntimeHashes } from '../../../src/schema/cli-catalog.mjs';
import { cliLivePublicationId } from '../../../src/schema/cli-live-run.mjs';
import { cliObservationSchema } from '../../../src/schema/cli-publication.mjs';
import { createCliSession } from '../../../src/schema/cli-session.mjs';
import { createBatchedOnlinePolicy } from '../../../src/schema/online-policy-batch.mjs';
import { canonicalJson, createSharedAssetStore, packCliReceipt } from '../../../src/schema/shared-assets.mjs';
import { claimOnlineLaneProcess, createOnlineLaneProcess, onlineEnginePaths } from './online-engine.mjs';

export { createOnlineLaneProcess };

const hash = value => createHash('sha256').update(value).digest('hex');
const checksum = path => hash(readFileSync(path));
const now = () => performance.now();
const detailOf = error => error instanceof Error ? error.message : String(error);
function createDiagnosticPolicy() {
  const adapterEntry = checksum(fileURLToPath(import.meta.url));
  return createBatchedOnlinePolicy({
    identity: { implementation_sha256: adapterEntry, entry_sha256: adapterEntry,
      model_sha256: hash('diagnostic deterministic legal prefix v1'), input_version: 'diagnostic-legal-prefix-v1' },
    prepare: () => ({ legal_next, prefix }) => {
      const endTurn = prefix.length === 0 ? legal_next.findIndex(token => token.operation === 'end_turn') : -1;
      // Only one candidate has probability mass in the deterministic diagnostic policy.
      return { logits: legal_next.map((_, index) => index === Math.max(0, endTurn) ? 0 : -1000) };
    },
    maxBatchSize: 1, maxWaitMs: 0,
  });
}

export async function loadOnlinePolicy(modulePath, { maxBatchSize = 1, maxWaitMs = 0 } = {}) {
  if (!modulePath) return { policy: createDiagnosticPolicy(), policyLoadMs: null };
  const start = now();
  const entry = resolve(modulePath);
  const adapterEntry = checksum(entry);
  const { identity, prepare, scoreBatch } = await import(pathToFileURL(entry).href);
  const policy = createBatchedOnlinePolicy({
    identity: { ...identity, implementation_sha256: identity?.implementation_sha256 ?? adapterEntry, entry_sha256: adapterEntry },
    prepare, scoreBatch, maxBatchSize, maxWaitMs,
  });
  return { policy, policyLoadMs: now() - start };
}

function summarize(values) {
  if (!values.length) return null;
  const sorted = values.toSorted((a, b) => a - b);
  return { count: values.length, total_ms: values.reduce((sum, value) => sum + value, 0),
    p50_ms: sorted[Math.ceil(sorted.length * .50) - 1], p95_ms: sorted[Math.ceil(sorted.length * .95) - 1] };
}

export async function collectOnlineLane(options) {
  if (!Number.isSafeInteger(options.budget) || options.budget < 1)
    throw new RangeError('Submission cap must be a positive safe integer');
  if (typeof options.sharedCatalog?.acquire !== 'function' || typeof options.recordAssets !== 'function')
    throw new TypeError('An online lane requires its group catalog and asset writer');
  const model = options.policy?.identity;
  if (model != null && (!model.policy_id || typeof model.policy_id !== 'string' || model.history_schema !== cliPolicyHistorySchema))
    throw new TypeError('Expected a policy identity bound to the current history schema');
  const paths = onlineEnginePaths(options);
  const fd = openSync(options.output, 'wx');
  let owner = options.processOwner;
  let engine;
  try {
    let result;
    try {
      owner ??= createOnlineLaneProcess(options);
      engine = claimOnlineLaneProcess(owner, paths);
      result = await collectOnlineEpisode(options, paths, fd, engine);
    } finally { closeSync(fd); }
    if (result.retained) engine.retain(result.catalog);
    return { summary: result.summary, identity: result.identity, failed: result.failed,
      processOwner: result.retained ? owner : null };
  } catch (error) {
    if (engine) await engine.shutdown();
    else if (!options.processOwner) await owner?.close();
    throw error;
  }
}

async function collectOnlineEpisode({ seed, budget, policy = createDiagnosticPolicy(), policyLoadMs = null, laneCount = 1,
  maxBatch = 1, sharedCatalog, recordAssets, keepAfterTerminal = false }, { dotnet, crystalCache, progressFile }, fd, engine) {
  const actPool = process.env.AUTOSPIRE_ACT_POOL ?? 'legacy_default';
  const character = process.env.AUTOSPIRE_CHARACTER ?? 'Ironclad';
  const ascension = process.env.AUTOSPIRE_ASCENSION === undefined
    ? (actPool === 'native_profile' ? undefined : 0) : Number(process.env.AUTOSPIRE_ASCENSION);
  if (!['legacy_default', 'standard_unlocked', 'native_profile'].includes(actPool)
      || (ascension !== undefined && (!Number.isInteger(ascension) || ascension < 0 || ascension > 10))) {
    throw new Error('Expected a supported AUTOSPIRE_ACT_POOL and an optional AUTOSPIRE_ASCENSION from 0 to 10');
  }
  const identity = {
    type: 'identity', run_id: randomUUID(), engine: null, game: null, seed, character, ascension,
    crystal_cache_sha256: crystalCache ? engine.crystalSha(() => checksum(crystalCache)) : null,
    act_pool: actPool, locale: 'en', observation_wire: cliObservationSchema, lanes: laneCount, batch: maxBatch, budget,
    startup: engine.reused ? 'reused_completed_process' : 'new_process_os_cache_uncontrolled',
    model: policy?.identity == null ? null : { ...policy.identity },
    adapter_entry_sha256: policy.identity?.entry_sha256, sampling_random_source: 'Math.random',
    storage: 'scene-action-v2-shared-assets-group', catalog_file: 'catalog.json', assets_file: 'assets.jsonl',
    node: process.version, dotnet, os: [platform(), release(), arch()], cpu: cpus()[0]?.model,
  };

  const assetStore = createSharedAssetStore();
  const archivePrefix = createHash('sha256');
  let archiveWriteFailed = false;
  function persist(record) {
    const start = now();
    const bytes = Buffer.from(JSON.stringify(record) + '\n');
    const encoded = now();
    let written = 0;
    try {
      while (written < bytes.length) {
        const count = writeSync(fd, bytes, written, bytes.length - written);
        if (count === 0) throw new Error('Archive write made no progress');
        written += count;
      }
    } catch (error) {
      archiveWriteFailed = true;
      throw new Error(`Online archive ${record.type} write failed after ${written}/${bytes.length} bytes ` +
        `for run ${identity.run_id} with ${actionWires.length} native action writes: ${detailOf(error)}`, { cause: error });
    }
    const writtenAt = now();
    if (record.type !== 'summary') archivePrefix.update(bytes);
    return { bytes: bytes.length, encode_ms: encoded - start, write_ms: writtenAt - encoded };
  }

  function storeRecord(record, snapshot) {
    if (!snapshot) return { ...persist(record), pack_ms: 0, new_assets: 0 };
    const start = now();
    const packed = assetStore.writeSnapshot(snapshot);
    if (record.type === 'initial') record.snapshot = packed.snapshot;
    else record.receipt = { ...record.receipt, next: packed.snapshot };
    const pack_ms = now() - start;
    const assetStart = now();
    if (packed.assets.length) recordAssets(packed.assets);
    const asset_write_ms = now() - assetStart;
    return { ...persist(record), pack_ms, asset_write_ms, new_assets: packed.assets.length };
  }

  const processStart = engine.startedAt;
  const bootstrap = { policy_load_ms: policyLoadMs };
  const commands = [];
  const actionWires = [];
  const advanceBatches = [];
  const steps = [];
  const measuredProgress = { floors_by_act: [0, 0, 0], bosses_by_act: [0, 0, 0] };
  let attempts = 0;
  let knownProgressSteps = 0;
  let session;
  let history;
  let last;
  let active;
  let laneStart;
  let laneFinish;
  let failure;
  let identityWritten = false;
  let policyFailure;
  let automaticFailure;
  let ready;
  let verifiedCatalog;
  let producer;
  let verifiedStart = false;
  let reuseRejected = false;
  function recordExecution(execution, telemetry, behavior, automatic) {
    const before = history.current;
    const { receipt, evidence } = execution;
    telemetry.status = receipt.status;
    telemetry.after_scene = receipt.next?.observation.scene.type;
    const historyStart = now();
    telemetry.history_result = history.apply(execution);
    telemetry.history_ms = now() - historyStart;
    telemetry.storage = storeRecord({ type: 'step',
      ...(automatic ?? { sequence: telemetry.wire?.sequence }),
      action: execution.submission.action, behavior, receipt: packCliReceipt(receipt, before), evidence }, receipt.next);
    if (telemetry.history_result === 'committed' && receipt.progress.state === 'known') {
      for (let act = 0; act < 3; act++) {
        measuredProgress.floors_by_act[act] += receipt.progress.value.floors_by_act[act];
        measuredProgress.bosses_by_act[act] += receipt.progress.value.bosses_by_act[act];
      }
      knownProgressSteps++;
    }
    steps.push(telemetry);
    last = receipt;
  }

  function recordChannelTime(telemetry) {
    const submitWall = now() - telemetry.submitStart;
    if (!telemetry.wire) telemetry.routing_ms = submitWall;
    else telemetry.consumption_ms = submitWall - telemetry.routing_ms - telemetry.wire.channel_wall_ms;
    delete telemetry.submitStart;
  }

  async function send(command, trace = {}) {
    commands.push(trace);
    const actionWritten = active?.wire === trace ? () => actionWires.push(trace) : undefined;
    const text = await engine.exchange(command, trace, actionWritten);
    const parseStart = now();
    trace.response_bytes = Buffer.byteLength(text) + 1;
    if (command.cmd === 'autospire_static_catalog') {
      let bound;
      try {
        bound = buildCliDefinitionCatalog(text);
      } catch (error) {
        // An error envelope still has a native timing row. Read the type only
        // on the failing path so a valid catalogue is parsed once.
        try { trace.response_type = JSON.parse(text)?.type; }
        catch { /* No response type can be attested for malformed JSON. */ }
        throw error;
      } finally {
        trace.response_parse_and_index_ms = now() - parseStart;
      }
      trace.response_type = 'static_catalog';
      trace.response_sha256 = bound.canonicalCardParameters.source_id;
      trace.canonical_parameters_id = bound.canonicalCardParameters.id;
      trace.catalog_id = bound.catalog.id;
      return bound;
    }
    const frame = JSON.parse(text);
    trace.response_parse_ms = now() - parseStart;
    trace.response_type = frame.type;
    return frame;
  }

  async function loadCatalog() {
    const bound = await send({ cmd: 'autospire_static_catalog' }, bootstrap.catalog = {});
    return { bound, runtimeIdentity: bound.runtimeIdentity };
  }

  async function loadIdentity() {
    const reply = await send({ cmd: 'autospire_runtime_identity' }, bootstrap.runtime_identity = {});
    if (reply.type !== 'runtime_identity') throw new Error(reply.message ?? 'Expected CLI runtime identity');
    return reply.runtime_identity;
  }

  try {
    ready = await engine.ready();
    if (!engine.reused) {
      bootstrap.ready = ready;
      bootstrap.ready_ms = now() - processStart;
    }
    if (ready.automatic_advance_version !== 2) throw new Error('Expected native automatic advance v2');
    const initialFrame = await send({ cmd: 'start_run', seed, character: identity.character,
      ascension: identity.ascension, act_pool: identity.act_pool, lang: identity.locale,
      ...(engine.reused ? { reuse_process: true } : {}) }, bootstrap.start = {});
    if (initialFrame.type !== 'decision') {
      reuseRejected = engine.reused && initialFrame.type === 'error' && initialFrame.error_kind === 'rejection';
      throw new Error(initialFrame.message ?? 'Expected initial decision');
    }
    if (actPool === 'native_profile') {
      const actual = initialFrame.run_start;
      if (actual?.act_pool !== actPool || typeof actual.seed !== 'string' || !actual.seed
          || actual.character !== 'CHARACTER.' + character.toUpperCase()
          || !Number.isInteger(actual.ascension) || actual.ascension < 0 || actual.ascension > 10)
        throw new Error('Native profile start is missing its effective run configuration');
      Object.assign(identity, { seed: actual.seed, character: actual.character, ascension: actual.ascension });
    }
    const acquireStart = now();
    verifiedCatalog = engine.catalog ?? await sharedCatalog.acquire({ loadCatalog, loadIdentity });
    const { bound, runtimeIdentity, isPublisher } = verifiedCatalog;
    if (engine.reused) bootstrap.catalog_source = 'borrowed_from_same_process';
    else {
      bootstrap.catalog_acquire_wall_ms = now() - acquireStart;
      bootstrap.catalog_publisher = isPublisher;
    }
    const { catalog, canonicalCardParameters } = bound;
    const catalog_id = catalog.id;
    Object.assign(identity, cliRuntimeHashes(runtimeIdentity));
    if (catalog.game_build === '24724944') {
      const attestStart = now();
      producer = engine.provenance(runtimeIdentity);
      if (producer && !engine.reused) bootstrap.native_provenance_ms = now() - attestStart;
    }
    identity.progress_profile = cliProgressProfile(runtimeIdentity);
    if (actPool === 'native_profile' && !identity.progress_profile)
      throw new Error('The engine did not attest the native profile used to start this run');
    if (progressFile && identity.progress_profile?.source !== 'native_progress_copy')
      throw new Error('The engine did not attest the requested native progress file');
    if (identity.progress_profile) {
      const { game, engine, seed, character, ascension, act_pool, locale, progress_profile } = identity;
      identity.start_id = hash(canonicalJson({ kind: 'cli_start', value: {
        game, engine, seed, character, ascension, act_pool, locale, progress_profile,
      } }));
    }
    persist(identity);
    identityWritten = true;
    bootstrap.catalog_ref_storage = persist({ type: 'definition_catalog_ref', catalog_id, file: 'catalog.json' });
    const publication_id = cliLivePublicationId(identity, catalog_id);
    const initialBind = now();
    session = createCliSession({
      run_id: identity.run_id, catalog_id, publication_id, initialFrame,
      canonicalCardParameters,
      recordTiming(stage, duration) {
        const owner = active ?? bootstrap;
        const trace = owner.schema_timing ??= {};
        trace[stage] = (trace[stage] ?? 0) + duration;
      },
      profile: { producer_id: identity.engine },
      async send(command) {
        if (!active || active.wire) throw new Error('Unexpected additional action command');
        const trace = {};
        const start = now();
        active.routing_ms = start - active.submitStart;
        active.wire = trace;
        try { return await send(command, trace); }
        finally { trace.channel_wall_ms = now() - start; }
      },
    });
    bootstrap.initial_binding_ms = now() - initialBind;
    bootstrap.storage = storeRecord({ type: 'initial', snapshot: session.current,
      ...(session.collection_issues ? { collection_issues: session.collection_issues } : {}),
      observation_gaps: session.observation_gaps, interruption: session.interruption }, session.current);
    if (!session.current) throw new Error(JSON.stringify(session.interruption));
    history = createCliHistory(session.current);
    const { character: visibleCharacter, ascension: visibleAscension } = session.current.observation.player;
    const characterId = actPool === 'native_profile' ? identity.character : 'CHARACTER.' + identity.character.toUpperCase();
    verifiedStart = typeof identity.start_id === 'string' && visibleCharacter?.state === 'known'
      && visibleCharacter.value === characterId && visibleAscension?.state === 'known'
      && visibleAscension.value === identity.ascension;
    laneStart = now();
    while (steps.length < budget && history.current?.actions.kind === 'active') {
      const before = history.current;
      const input = history.policyInputSource();
      let forcedFallback = false;
      if (session.canAdvance && input) {
        active = { revision: before.decision.revision, submitStart: now() };
        const batch = await session.advance({ before: before.decision, max_steps: Math.min(32, budget - steps.length) });
        recordChannelTime(active);
        active.stop = batch.stop;
        active.steps = batch.steps.length;
        advanceBatches.push(active);
        for (const [automatic_index, execution] of batch.steps.entries()) {
          const previous = history.current;
          const origin = { sequence: active.wire.sequence, automatic_index };
          recordExecution(execution, { revision: previous.decision.revision, before_scene: previous.observation.scene.type,
            substantive: false, ...origin }, null, origin);
        }
        active = null;
        if (batch.interruption) {
          automaticFailure = batch.interruption;
          break;
        }
        if (batch.steps.length) continue;
        // A live native operation can require external input even on a
        // publication with only one automatic-shaped legal command.
        if (batch.stop !== 'pending') throw new Error('Unexpected zero-step automatic boundary: ' + batch.stop);
        forcedFallback = true;
      }
      const start = now();
      let selection;
      let substantiveDecision;
      let behavior = null;
      try {
        if (!input) throw new Error(history.firstUnverifiedShopRemovalRevision !== null
          ? 'Shop removal action domain is unverified' : 'Current decision has no trusted public policy input');
        const codec = session.actionCodec;
        selection = await policy.decide({ snapshot: before, input, codec, random: Math.random });
        substantiveDecision = codec.hasChoice();
        if (selection?.substantive !== substantiveDecision)
          throw new Error('Policy reported an invalid substantive decision flag');
        if (substantiveDecision && selection.behavior != null) {
          const { policy_id, log_probability } = selection.behavior;
          if (typeof policy_id !== 'string' || !policy_id || policy_id !== identity.model?.policy_id
              || !Number.isFinite(log_probability) || log_probability > 0) {
            throw new Error('Behavior probability does not match the active policy or is invalid');
          }
          behavior = { policy_id, log_probability };
        }
      } catch (error) {
        policyFailure = { revision: before.decision.revision, wall_ms: now() - start, detail: detailOf(error) };
        throw error;
      }
      active = { revision: before.decision.revision, before_scene: before.observation.scene.type,
        prior_committed_actions: before.decision.revision, policy_source_available: input !== null,
        ...(forcedFallback ? {} : { policy_ms: now() - start, policy_timing: selection.timing ?? null }),
        submitStart: now(), substantive: substantiveDecision };
      const submission = { before: before.decision, request_id: `a${attempts + 1}`, action: selection.action };
      attempts++;
      const execution = await session.submit(submission);
      recordChannelTime(active);
      recordExecution(execution, active, behavior);
      active.wall_ms = now() - start;
      active = null;
      if (last.status !== 'advanced') break;
    }
    laneFinish = now();
  } catch (error) {
    // A failed write may leave an incomplete JSON line. The caller closes the
    // child and reports a missing summary.
    if (archiveWriteFailed) throw error;
    failure = detailOf(error);
    laneFinish = now();
    if (active) delete active.submitStart;
  }

  function matchingTiming(command, native) {
    const timing = native.get(command.sequence);
    return timing && timing.command === command.command && timing.response_type === command.response_type
      && timing.response_bytes === command.response_bytes ? timing : undefined;
  }
  let retained = false;
  if (keepAfterTerminal && ready?.run_reuse_version === 2 && engine.live() && !failure && !policyFailure
      && !automaticFailure && !session?.interruption && last?.status === 'terminal'
      && steps.every(step => step.history_result === 'committed')) {
    await engine.waitForTiming(commands.at(-1).sequence);
    const { native, error } = engine.timing();
    retained = !error && engine.live() && commands.every(command => matchingTiming(command, native));
  }
  let exit = null;
  if (!retained) {
    const quit = engine.canSendQuit() ? (bootstrap.quit = {}) : undefined;
    const closed = await engine.shutdown(quit);
    if (quit?.sequence !== undefined) commands.push(quit);
    exit = closed.exit;
    failure ??= closed.failure;
    if (last?.status !== 'interrupted') failure ??= closed.transportError;
  }
  const { native, logTail: nativeLogTail, error: timingFailure } = engine.timing();
  // Timing is diagnostic. A missing or malformed stderr row cannot erase a
  // verified execution receipt, and cannot establish one.
  let missingNativeTiming = 0;
  for (const command of commands) {
    const timing = matchingTiming(command, native);
    if (!timing) {
      missingNativeTiming++;
      continue;
    }
    command.native = timing;
    command.transport_and_stdout_residual_ms = command.round_trip_ms - timing.parse_ms
      - timing.handler_including_display_ms - timing.observation_extension_ms
      - timing.response_preparation_ms - timing.encoding_and_serialization_ms;
  }
  const endpoints = steps.filter(step => step.history_result === 'committed');
  const substantive = endpoints.filter(step => step.substantive);
  const scored = steps.filter(step => step.policy_timing?.score_calls > 0);
  const collectionIssues = session?.collection_issues;
  const firstUnscopedRevision = history?.firstUnscopedCombatRevision ?? null;
  const firstUnverifiedShopRemoval = history?.firstUnverifiedShopRemovalRevision ?? null;
  const unverifiedWarmStart = engine.reused && ready?.run_progress_scope !== 'per_run_v1';
  const exclusion = collectionIssues ? 'confirmed native collection issue' :
    firstUnscopedRevision !== null ? 'combat card references lack decision-scoped identity' :
    firstUnverifiedShopRemoval !== null ? 'shop removal action domain is unverified' :
    unverifiedWarmStart ? 'reused process has no verified per-run progress profile' : null;
  const end = history?.end;
  const automaticSteps = endpoints.filter(step => step.automatic_index !== undefined).length;
  const advanceWrites = actionWires.filter(wire => wire.command === 'advance').length;
  const actionWrites = actionWires.length - advanceWrites;
  const terminalChain = end?.kind === 'terminal' && last?.status === 'terminal' && steps.length > 0
    && attempts === actionWrites && attempts + automaticSteps === steps.length
    && advanceWrites === advanceBatches.length
    && steps.every(step => step.history_result === 'committed')
    && last.next.decision.revision === steps.length;
  const healthyRun = terminalChain && failure === undefined && !automaticFailure && !session?.interruption
    && (exit === null || (exit.code === 0 && exit.signal === null));
  if (!identityWritten) persist(identity);
  const archive_prefix_sha256 = archivePrefix.digest('hex');
  const qualification = healthyRun && !exclusion && producer && verifiedStart ? {
    version: 1, target: 'victory-binary-v1', ...producer,
    run_id: identity.run_id, start_id: identity.start_id,
    catalog_id: last.next.catalog_id, publication_id: last.next.publication_id,
    steps: steps.length, substantive_decisions: substantive.length, archive_prefix_sha256,
    ...(ready?.run_progress_scope === 'per_run_v1' ? { run_progress_scope: ready.run_progress_scope } : {}),
    end: { kind: 'terminal', revision: last.next.decision.revision, result: end.result, outcome_source: end.outcome_source },
  } : null;
  const lane_ms = laneStart === undefined ? null : laneFinish - laneStart;
  const field = (rows, read) => summarize(rows.map(read).filter(Number.isFinite));
  const exchanges = [...steps.filter(step => step.automatic_index === undefined), ...advanceBatches];
  const handlerTimes = exchanges.map(step => step.wire?.native)
    .filter(timing => Number.isFinite(timing?.handler_monitor_wait_ms));
  const finish = {
    type: 'summary', archive_prefix_sha256, bootstrap, lane_ms,
    bootstrap_wall_ms: laneStart === undefined ? null : laneStart - processStart,
    counts: {
      attempts, native_action_writes: actionWrites, automatic_advance_writes: advanceWrites, automatic_steps: automaticSteps,
      policy_failures: policyFailure ? 1 : 0,
      trusted_successors: endpoints.length, substantive: substantive.length, forced: endpoints.length - substantive.length,
      policy_scored_decisions: scored.length,
      backend_queue_unreported: scored.filter(step => step.policy_timing.backend_queue_ms == null).length,
      inference_unreported: scored.filter(step => step.policy_timing.inference_ms == null).length,
      rejected: steps.filter(step => step.status === 'rejected').length,
      interrupted: steps.filter(step => step.status === 'interrupted').length + Number(Boolean(automaticFailure)),
      abandoned: steps.filter(step => step.status === 'abandoned').length,
      duplicated_requests: steps.filter(step => step.history_result === 'duplicate').length,
      missing_native_timing: missingNativeTiming,
      commands_with_monitor_timing: handlerTimes.length,
      commands_entering_monitor_wait: handlerTimes.length ? handlerTimes.filter(
        row => row.handler_monitor_wait_signaled + row.handler_monitor_wait_timeout > 0).length : null,
      monitor_wait_signaled: handlerTimes.length ? handlerTimes.reduce((sum, row) => sum + row.handler_monitor_wait_signaled, 0) : null,
      monitor_wait_timeout: handlerTimes.length ? handlerTimes.reduce((sum, row) => sum + row.handler_monitor_wait_timeout, 0) : null,
    },
    decisions_per_second: lane_ms > 0 ? substantive.length * 1000 / lane_ms : null,
    native_progress: { known_steps: knownProgressSteps, unknown_steps: endpoints.length - knownProgressSteps,
      measured: measuredProgress },
    action_reply_bytes: actionWires.reduce((sum, wire) => sum + (wire.response_bytes ?? 0), 0),
    action_receipt_bytes: steps.reduce((sum, step) => sum + step.storage.bytes, 0),
    stop: reuseRejected ? 'reuse_rejected' : policyFailure ? 'policy_error' : automaticFailure ? 'interrupted'
      : failure ? 'collection_error'
      : last?.status === 'advanced' ? 'submission_cap' : last?.status ?? 'no_submission',
    failure: automaticFailure ?? failure ?? last?.reason ?? last?.detail ?? null, policy_failure: policyFailure ?? null,
    ...(timingFailure !== undefined ? { timing_failure: timingFailure } : {}),
    terminal: last?.status === 'terminal' ? {
      result: last.next.observation.scene.result, outcome_source: last.outcome_source,
    } : null,
    continuous_terminal_runs: last?.status === 'terminal' && endpoints.length === steps.length ? 1 : 0,
    verified_training_eligible_runs: qualification ? 1 : 0,
    verified_training_eligible_decisions: qualification ? qualification.substantive_decisions : 0,
    training_excluded_runs: exclusion ? 1 : 0, training_excluded_decisions: exclusion ? substantive.length : 0,
    ...(qualification ? { terminal_qualification: qualification } : {}),
    ...(collectionIssues ? { collection_issues: collectionIssues } : {}),
    ...(firstUnscopedRevision !== null ? { first_unscoped_combat_revision: firstUnscopedRevision } : {}),
    ...(firstUnverifiedShopRemoval !== null ? { first_unverified_shop_removal_revision: firstUnverifiedShopRemoval } : {}),
    ...(active ? { failed_attempt: active } : {}),
    training_qualification: qualification ? 'eligible: victory-binary-v1' :
      exclusion ? 'excluded: ' + exclusion :
      !healthyRun ? 'ineligible: no successful continuous terminal archive' :
      !producer ? 'unassessed: native producer is not locally attested' :
      'unassessed: effective start identity is not verified',
    timing_relationships: 'Round trips are per command, including one sample per advance batch. The residual after native pre-write stages includes stdout, IPC and coordinator scheduling. Schema decode, binding, observation and codec stages are contained in routing or consumption. Other decision display, advance observation, advance snapshot and handler remaining partition native handler_unattributed. Native input or Monitor.Wait can overlap work on another thread. Prefix, sampling, prepare and score are inside policy wall. Dispatch and reported backend timings are inside score wall. Storage separates asset packing, JSON encoding and buffered writes.',
    stages: {
      policy: field(steps, step => step.policy_ms), routing: field(exchanges, step => step.routing_ms),
      policy_prepare: field(steps, step => step.policy_timing?.prepare_ms),
      policy_prefix: field(steps, step => step.policy_timing?.prefix_ms),
      policy_sampling: field(steps, step => step.policy_timing?.sampling_ms),
      policy_score_wall: field(steps, step => step.policy_timing?.score_wall_ms),
      policy_dispatch_queue: field(scored, step => step.policy_timing.dispatch_queue_ms),
      policy_backend_queue: field(scored, step => step.policy_timing.backend_queue_ms),
      policy_reported_queue: field(steps, step => step.policy_timing?.queue_ms),
      policy_reported_inference: field(scored, step => step.policy_timing.inference_ms),
      reply_round_trip: field(exchanges, step => step.wire?.round_trip_ms),
      transport_and_stdout_residual: field(exchanges, step => step.wire?.transport_and_stdout_residual_ms),
      response_parse: field(exchanges, step => step.wire?.response_parse_ms),
      consume_bind_and_receipt: field(exchanges, step => step.consumption_ms),
      schema_decision_decode: field(exchanges, step => step.schema_timing?.decision_decode_ms),
      schema_advance_decode: field(exchanges, step => step.schema_timing?.advance_decode_ms),
      schema_observation: field(exchanges, step => step.schema_timing?.observation_ms),
      schema_action_binding: field(exchanges, step => step.schema_timing?.action_binding_ms),
      schema_action_codec_compile: field(exchanges, step => step.schema_timing?.action_codec_compile_ms),
      schema_action_encode: field(exchanges, step => step.schema_timing?.action_encode_ms),
      schema_native_route: field(exchanges, step => step.schema_timing?.native_route_ms),
      commit_public_history: field(steps, step => step.history_ms),
      persist_pack_shared_assets: field(steps, step => step.storage.pack_ms),
      persist_encode: field(steps, step => step.storage.encode_ms), persist_write: field(steps, step => step.storage.write_ms),
      native_handler_including_display: field(exchanges, step => step.wire?.native?.handler_including_display_ms),
      native_handler_monitor_wait: field(handlerTimes, row => row.handler_monitor_wait_ms),
      native_handler_combat_map_display: field(handlerTimes, row => row.handler_combat_map_display_ms),
      native_handler_other_decision_display: field(handlerTimes, row => row.handler_other_decision_display_ms),
      native_handler_unattributed: field(handlerTimes, row => row.handler_unattributed_ms),
      native_handler_remaining: field(handlerTimes, row => row.handler_remaining_ms),
      native_advance_observation: field(advanceBatches, step => step.wire?.native?.handler_advance_observation_ms),
      native_advance_snapshot: field(advanceBatches, step => step.wire?.native?.handler_advance_snapshot_ms),
      native_observation_extension: field(exchanges, step => step.wire?.native?.observation_extension_ms),
      native_encoding_and_serialization: field(exchanges, step => step.wire?.native?.encoding_and_serialization_ms),
      native_stdout_write: field(exchanges, step => step.wire?.native?.stdout_write_ms),
      native_input_wait: field(exchanges, step => step.wire?.native?.input_wait_ms),
    },
    steps, ...(advanceBatches.length ? { automatic_advance_batches: advanceBatches } : {}),
    exit, ...(retained ? { process_retained: true } : {}),
  };
  const rejectedOrInterrupted = last?.status === 'rejected' || last?.status === 'interrupted';
  const failed = Boolean(policyFailure || automaticFailure || failure !== undefined || rejectedOrInterrupted ||
    (exit && exit.code !== 0) || timingFailure !== undefined || missingNativeTiming);
  if (failed) finish.native_log_tail = nativeLogTail;
  persist(finish);
  return { summary: finish, identity, failed, retained, catalog: verifiedCatalog };
}

