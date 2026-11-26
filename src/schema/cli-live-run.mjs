import { createHash } from 'node:crypto';
import { isDeepStrictEqual } from 'node:util';
import { compileActionCodec } from './action-codec.mjs';
import { cliProgressProfile } from './cli-catalog.mjs';
import { cliPolicyHistorySchema, createCliHistory } from './cli-history.mjs';
import { cliObservationSchema, validateCliMilestones } from './cli-publication.mjs';
import { canonicalJson, createSharedAssetStore, unpackCliReceipt } from './shared-assets.mjs';

const gameBuild = '24724944';
const originalGame = '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4';
const sourceKind = 'attested_native_cli';
const scoreKind = 'victory-binary-v1';
const catalogFile = 'catalog.json';
const assetsFile = 'assets.jsonl';
const contentId = /^[a-f0-9]{64}$/;
const actPools = new Set(['legacy_default', 'standard_unlocked', 'native_profile']);
const storedRuns = new WeakMap();
const hash = value => createHash('sha256').update(value).digest('hex');
const isText = value => typeof value === 'string' && value.length > 0;
const isId = value => typeof value === 'string' && contentId.test(value);
const isCount = value => Number.isSafeInteger(value) && value >= 0;
const isObject = value => value !== null && typeof value === 'object' && !Array.isArray(value);

function requireRun(condition, detail) {
  if (!condition) throw new TypeError('Invalid CLI live run: ' + detail);
}

export function cliLiveStartId({ game, engine, seed, character, ascension, act_pool, locale, progress_profile } = {}) {
  if (!isId(game) || !isId(engine) || !isText(seed) || !isText(character) || !isText(locale) ||
      !isCount(ascension) || ascension > 10 || !actPools.has(act_pool) || !progress_profile) return null;
  const profile = cliProgressProfile({ progress_profile });
  return hash(canonicalJson({ kind: 'cli_start',
    value: { game, engine, seed, character, ascension, act_pool, locale, progress_profile: profile },
  }));
}

export function cliLivePublicationId({ engine, game, locale, act_pool, crystal_cache_sha256 }, catalog_id) {
  return hash(JSON.stringify([engine, game, cliObservationSchema, locale, act_pool, catalog_id, crystal_cache_sha256]));
}

/** Check outcome and source consistency. The caller must establish execution provenance. */
export function cliLiveTerminalOutcome(receipt) {
  if (receipt?.status !== 'terminal' || receipt.next?.actions?.kind !== 'terminal' ||
      receipt.next?.observation?.scene?.type !== 'terminal') return null;
  const { result } = receipt.next.observation.scene;
  const { outcome_source } = receipt;
  if (result === 'victory' && outcome_source === 'run_ended_victory') return { result, outcome_source, score: 1 };
  if (result === 'defeat' && (outcome_source === 'run_ended_defeat' || outcome_source === 'player_death_completed')) {
    return { result, outcome_source, score: 0 };
  }
  return null;
}

/** Score an attested complete run. A missing milestone observation leaves the progress score unknown. */
export function scoreCliLiveRun(run, target = 'remaining-progress-v1') {
  requireRun(target === scoreKind || target === 'remaining-progress-v1', 'unsupported score target');
  const outcome = storedRuns.get(run);
  requireRun(outcome, 'scoring requires a verified archive run');
  if (target === scoreKind) return outcome.score;

  let points = 0;
  const victories = [0, 0, 0];
  for (const { receipt } of run.transitions) {
    if (receipt.progress.state === 'unknown') return null;
    const { floors_by_act, bosses_by_act } = receipt.progress.value;
    for (let act = 0; act < 3; act++) {
      victories[act] += bosses_by_act[act];
      points += (act + 1) * (floors_by_act[act] + 10 * bosses_by_act[act]);
    }
  }
  const finalBosses = run.initial.observation.player.ascension.value === 10 ? 2 : 1;
  requireRun(victories[0] <= 1 && victories[1] <= 1 && victories[2] <= finalBosses,
    'progress exceeds the available native boss victories');
  return points / 191;
}

function validateSource(source) {
  requireRun(source?.kind === sourceKind && source.game_build === gameBuild && source.game === originalGame &&
    isText(source.run_id) &&
    [source.engine, source.start_id, source.catalog_id, source.publication_id, source.archive_prefix_sha256].every(isId) &&
    ['fresh_process', 'verified_profile_reset'].includes(source.initial_process_profile),
  'expected independently attested native build, run and start provenance');
}

function validateIdentity(identity, source) {
  const cold = identity.startup === 'new_process_os_cache_uncontrolled';
  requireRun(identity.type === 'identity' && identity.run_id === source.run_id &&
    identity.engine === source.engine && identity.game === source.game, 'assembly or run identity disagrees with the source');
  requireRun(cold ? source.initial_process_profile === 'fresh_process' :
    identity.startup === 'reused_completed_process' && source.initial_process_profile === 'verified_profile_reset',
  'startup lacks the corresponding process profile isolation proof');
  requireRun(identity.observation_wire === cliObservationSchema &&
    (identity.crystal_cache_sha256 === null || isId(identity.crystal_cache_sha256)), 'invalid publication configuration');
  requireRun(identity.catalog_file === catalogFile && identity.assets_file === assetsFile,
    'expected the group catalog and shared asset files');
  requireRun(identity.model === null || (isText(identity.model?.policy_id) &&
    identity.model.history_schema === cliPolicyHistorySchema),
    'invalid collection policy identity');
  requireRun(identity.start_id === source.start_id && cliLiveStartId(identity) === source.start_id,
    'effective start identity disagrees with the source');
  requireRun(cliLivePublicationId(identity, source.catalog_id) === source.publication_id,
    'publication identity disagrees with the source');
}

function verifyCatalog(catalog) {
  requireRun(isId(catalog?.id) && catalog.game_build === gameBuild && Array.isArray(catalog.definitions) &&
    Array.isArray(catalog.categories) && Array.isArray(catalog.accepted_tag_vocabulary) && isId(catalog.parameter_sources_id),
  'invalid definition catalog binding');
  const { id, ...value } = catalog;
  requireRun(hash(canonicalJson({ kind: 'definition_catalog', value })) === id, 'definition catalog content disagrees with its identity');
  return id;
}

function freeze(value) {
  if (value && typeof value === 'object' && !Object.isFrozen(value)) {
    for (const child of Object.values(value)) freeze(child);
    Object.freeze(value);
  }
  return value;
}

function immutable(value) {
  return freeze(structuredClone(value));
}

function validateExclusions(row) {
  requireRun(!Object.hasOwn(row, 'collection_issues') &&
    (row.first_unscoped_combat_revision === undefined || row.first_unscoped_combat_revision === null) &&
    (row.first_unverified_shop_removal_revision === undefined || row.first_unverified_shop_removal_revision === null) &&
    (row.training_excluded_runs === undefined || row.training_excluded_runs === 0) &&
    (row.training_excluded_decisions === undefined || row.training_excluded_decisions === 0) &&
    !(typeof row.training_qualification === 'string' && row.training_qualification.startsWith('excluded:')),
  'archive records a collection exclusion');
}

function validateGaps(gaps) {
  requireRun(gaps === undefined || gaps === null || Array.isArray(gaps), 'invalid archive observation gaps');
}

function validatePlayer(snapshot, identity) {
  const { character, ascension } = snapshot.observation.player ?? {};
  const characterId = identity.character.toUpperCase().replace(/^CHARACTER\./, '');
  requireRun(character?.state === 'known' && character.value === 'CHARACTER.' + characterId &&
    ascension?.state === 'known' && ascension.value === identity.ascension, 'observation disagrees with the effective start');
}

function validateInitial(snapshot, source, row) {
  validateExclusions(row);
  validateGaps(row.observation_gaps);
  requireRun(!row.interruption && snapshot.decision.run_id === source.run_id && snapshot.decision.revision === 0 &&
    snapshot.catalog_id === source.catalog_id && snapshot.publication_id === source.publication_id,
  'expected initial revision zero and fixed run, catalog and publication');
}

function readBehavior(behavior, identity) {
  if (behavior === null) return null;
  requireRun(isText(behavior?.policy_id) && Number.isFinite(behavior.log_probability) && behavior.log_probability <= 0,
    'invalid recorded behavior probability');
  requireRun(behavior.policy_id === identity.model?.policy_id,
  'recorded behavior disagrees with the collection policy');
  return Object.freeze({ policy_id: behavior.policy_id, log_probability: behavior.log_probability });
}

function readExecution(row, current, store, identity, substantive) {
  const { next: packedNext, before, request_id, status, continuity, progress, disclosures, outcome_source } = row.receipt;
  requireRun(status === 'terminal' || !Object.hasOwn(row.receipt, 'outcome_source'),
    'only a terminal receipt carries a native outcome');
  requireRun(isObject(continuity) && ['hand', 'play', 'enemies'].every(key => typeof continuity[key] === 'boolean'),
    'invalid execution continuity');
  requireRun(row.evidence.disclosures !== 'not_provided' || disclosures?.length === 0,
    'receipt contains a disclosure without native disclosure evidence');
  requireRun(row.evidence.ordered_continuity !== 'not_provided' || !continuity.hand && !continuity.play && !continuity.enemies,
    'receipt claims ordered continuity without native continuity evidence');
  requireRun(progress?.state === 'unknown' || progress?.state === 'known', 'invalid execution progress');
  const next = store.readSnapshot(packedNext);
  if (progress.state === 'known') {
    const { player, scene } = current.observation;
    validateCliMilestones(progress.value, player.act?.value, row.action.operation === 'travel', scene.room_type?.value,
      next.observation.player.act?.value);
  }
  const facts = immutable({ before, request_id, status, continuity, progress, disclosures,
    ...(status === 'terminal' ? { outcome_source } : {}) });
  const receipt = unpackCliReceipt(Object.freeze({ ...facts, next }), current);
  return Object.freeze({
    action: immutable(row.action), behavior: readBehavior(row.behavior, identity), receipt, substantive,
    ...(row.automatic_index === undefined ? {} : { automatic: true }),
  });
}

function isAutomaticArchiveStep(current, action) {
  const rules = current.actions.rules;
  if (rules.length !== 1 || rules[0].kind !== 'finite' || rules[0].legal.length !== 1) return false;
  const scene = current.observation.scene;
  if (scene.type === 'map') return action.operation === 'travel';
  if (scene.type === 'rewards')
    return action.operation === 'leave' && action.scope === 'rewards' &&
      scene.entries?.state === 'known' && scene.entries.value.length === 0;
  if (scene.type !== 'event' || action.operation !== 'choose' || action.control !== 'submit' ||
      action.selected?.length !== 1 || scene.options?.state !== 'known') return false;
  const enabled = scene.options.value.filter(option => option.enabled?.value === true);
  return enabled.length === 1 && enabled[0].key === action.selected[0] &&
    enabled[0].option_identity?.value === 'PROCEED';
}

function validateQualification(index, identity, source, outcome, steps, substantive) {
  requireRun(source.terminal_qualification === undefined || isDeepStrictEqual(index, source.terminal_qualification),
    'terminal qualification disagrees with independent source');
  if (index === undefined && source.initial_process_profile === 'fresh_process') return;
  requireRun(index?.version === 1 && index.target === scoreKind && index.producer === 'local_fork_release_v1' &&
    index.game_build === gameBuild && index.game_sha256 === source.game && index.engine_sha256 === source.engine &&
    index.run_id === source.run_id && index.start_id === source.start_id && index.catalog_id === source.catalog_id &&
    index.publication_id === source.publication_id && index.steps === steps && index.substantive_decisions === substantive &&
    index.end?.kind === 'terminal' && index.end.revision === steps && index.end.result === outcome.result &&
    index.end.outcome_source === outcome.outcome_source, 'terminal qualification disagrees with the verified archive');
  requireRun(identity.startup !== 'reused_completed_process' || index.run_progress_scope === 'per_run_v1',
    'reused process lacks attested per-run progress isolation');
}

function validateSummary(summary, identity, source, outcome, sequences, lastStatus, archiveDigest) {
  validateExclusions(summary);
  const archivedHash = summary.archive_prefix_sha256;
  const index = summary.terminal_qualification;
  requireRun(archiveDigest === source.archive_prefix_sha256, 'archive prefix digest disagrees with independent source');
  requireRun(archivedHash === archiveDigest, 'summary archive prefix digest disagrees with persisted rows');
  requireRun(index === undefined || index.archive_prefix_sha256 === archivedHash,
    'published qualification and summary archive digests disagree');
  const count = sequences.length;
  const { counts, steps, bootstrap } = summary;
  const batches = summary.automatic_advance_batches ?? [];
  requireRun(Array.isArray(batches) && counts?.automatic_advance_writes === batches.length,
    'summary disagrees with automatic command count');
  const automatic = new Map();
  for (const batch of batches) {
    const wire = batch?.wire;
    requireRun(wire?.command === 'advance' && wire.response_type === 'advance_result' &&
      isCount(wire.sequence) && wire.sequence > bootstrap?.start?.sequence &&
      wire.sequence <= sequences.at(-1).sequence && !automatic.has(wire.sequence) &&
      isCount(batch.steps) && batch.steps <= 32 &&
      (batch.steps === 0 ? batch.stop === 'pending' : ['terminal', 'pending', 'external', 'budget'].includes(batch.stop)),
    'summary has an invalid automatic advance batch');
    automatic.set(wire.sequence, { batch, seen: 0 });
  }
  requireRun(lastStatus === 'terminal' && outcome && summary.stop === 'terminal' && summary.failure === null &&
    summary.failed !== true && !summary.failed_attempt && !summary.policy_failure &&
    summary.continuous_terminal_runs === 1 && summary.terminal?.result === outcome.result &&
    summary.terminal.outcome_source === outcome.outcome_source, 'expected exactly one confirmed terminal at the end');
  requireRun(summary.exit?.code === 0 && summary.exit.signal === null ||
    summary.exit === null && summary.process_retained === true, 'archive did not close or retain the engine cleanly');
  const automaticSteps = sequences.filter(row => row.automatic_index !== undefined).length;
  requireRun(counts?.trusted_successors === count && counts.automatic_steps === automaticSteps &&
    ['native_action_writes', 'attempts'].every(key => counts[key] === count - automaticSteps) &&
    ['rejected', 'interrupted', 'abandoned', 'policy_failures', 'duplicated_requests']
      .every(key => counts?.[key] === 0) && isCount(counts.substantive) && counts.substantive <= count &&
    Array.isArray(steps) && steps.length === count && steps.every((step, index) => {
      const { sequence, automatic_index, substantive } = sequences[index];
      const terminal = index === count - 1;
      if (step.status !== (terminal ? 'terminal' : 'advanced') || step.history_result !== 'committed' ||
          step.substantive !== substantive || step.automatic_index !== automatic_index) return false;
      if (automatic_index === undefined)
        return step.wire?.command === 'action' && step.wire.sequence === sequence && !automatic.has(sequence);
      const entry = automatic.get(sequence);
      if (!entry || entry.batch.revision + automatic_index !== index || step.sequence !== sequence ||
          (automatic_index + 1 === entry.batch.steps && terminal !== (entry.batch.stop === 'terminal'))) return false;
      entry.seen++;
      return true;
    }) && [...automatic.values()].every(({ batch, seen }) => batch.steps === seen),
  'summary disagrees with the completed action stream');
  requireRun(counts.substantive === steps.filter(step => step.substantive).length &&
    counts.forced === count - counts.substantive, 'summary disagrees with substantive action counts');
  const start = bootstrap?.start;
  requireRun(start?.command === 'start_run' && start.response_type === 'decision' && isCount(start.sequence) &&
    start.sequence > 0 && start.sequence < sequences[0].sequence, 'initial decision lacks a successful native start');
  requireRun(source.initial_process_profile !== 'fresh_process' || bootstrap.ready?.type === 'ready' && start.sequence === 1,
    'fresh process lacks its own initial ready and start');
  validateQualification(summary.terminal_qualification, identity, source, outcome, count, counts.substantive);
}

async function readRun({ rows, source }, catalogId, readAsset) {
  validateSource(source);
  // Borrow the attestation only for this validation. Capture its identity
  // before advancing a caller-supplied asynchronous row stream.
  source = { ...source, ...(source.terminal_qualification === undefined ? {} : {
    terminal_qualification: immutable(source.terminal_qualification),
  }) };
  const store = createSharedAssetStore({ readAsset });
  const transitions = [];
  const nativeRevisions = new Set();
  const sequences = [];
  const prefix = createHash('sha256');
  let beforeRevision, identity, initial, history, summary, catalogBound = false;
  for await (const record of rows) {
    const asBuffer = Buffer.isBuffer(record);
    const asLine = typeof record === 'string';
    const row = asBuffer || asLine ? JSON.parse(record) : record;
    requireRun(isObject(row) && !summary, 'invalid record or extra data after summary');
    if (row.type !== 'summary') {
      const bytes = asLine || asBuffer ? record : JSON.stringify(row);
      prefix.update(bytes);
      if (!(Buffer.isBuffer(bytes) ? bytes.at(-1) === 0x0a : bytes.endsWith('\n'))) prefix.update('\n');
    }
    if (!identity) {
      validateIdentity(row, source);
      identity = immutable(row);
    } else if (!catalogBound) {
      requireRun(row.type === 'definition_catalog_ref' && Object.keys(row).length === 3 && row.file === catalogFile &&
        row.catalog_id === source.catalog_id && row.catalog_id === catalogId, 'missing or mismatched group catalog reference');
      catalogBound = true;
    } else if (!history) {
      requireRun(row.type === 'initial', 'missing initial decision');
      const snapshot = store.readSnapshot(row.snapshot);
      validateInitial(snapshot, source, row);
      validatePlayer(snapshot, identity);
      history = createCliHistory(snapshot);
      requireRun(history.firstUnscopedCombatRevision === null, 'initial observation lacks scoped combat references');
      requireRun(history.firstUnverifiedShopRemovalRevision === null, 'initial shop removal action domain is unverified');
      initial = snapshot;
    } else if (row.type === 'summary') {
      summary = row;
    } else {
      const { receipt, evidence, sequence, automatic_index } = row;
      requireRun(row.type === 'step' && !history.end && ['advanced', 'terminal'].includes(receipt?.status),
        'expected a committed action before the unique final terminal');
      validateExclusions(evidence ?? {});
      validateGaps(evidence?.before_observation_gaps);
      validateGaps(evidence?.after_observation_gaps);
      const { producer_id, before_cli_revision, after_cli_revision } = evidence ?? {};
      const prior = sequences.at(-1);
      const automatic = automatic_index !== undefined;
      const progresses = sequence > (prior?.sequence ?? 0) ? !automatic || automatic_index === 0
        : automatic && sequence === prior?.sequence && prior.automatic_index !== undefined &&
          automatic_index === prior.automatic_index + 1;
      requireRun(producer_id === source.engine && isText(before_cli_revision) && isText(after_cli_revision) &&
        (beforeRevision === undefined || before_cli_revision === beforeRevision) &&
        !nativeRevisions.has(after_cli_revision) && before_cli_revision !== after_cli_revision &&
        isCount(sequence) && progresses && (!automatic || automatic_index < 32),
      'broken native command or revision attribution');
      nativeRevisions.add(before_cli_revision);
      beforeRevision = after_cli_revision;
      const current = history.current;
      const codec = compileActionCodec(current);
      requireRun(codec.encode(row.action), 'action is outside the preceding published legal domain');
      requireRun(!automatic || isAutomaticArchiveStep(current, row.action), 'automatic step crosses a policy decision');
      const substantive = !automatic && codec.hasChoice();
      requireRun(substantive || row.behavior === null, 'a forced action cannot carry a behavior probability');
      sequences.push({ sequence, automatic_index, substantive });
      const transition = readExecution(row, current, store, identity, substantive);
      validatePlayer(transition.receipt.next, identity);
      const { before, request_id } = transition.receipt;
      requireRun(history.apply({ submission: { before, request_id, action: transition.action },
        receipt: transition.receipt, automatic, substantive }) === 'committed',
        'execution chain contains a duplicate or noncommitted request');
      requireRun(history.firstUnscopedCombatRevision === null, 'successor observation lacks scoped combat references');
      requireRun(history.firstUnverifiedShopRemovalRevision === null, 'successor shop removal action domain is unverified');
      transitions.push(transition);
    }
  }
  requireRun(summary && transitions.length > 0, 'archive lacks a committed terminal summary');
  const last = transitions.at(-1).receipt;
  const outcome = cliLiveTerminalOutcome(last);
  validateSummary(summary, identity, source, outcome, sequences, last.status, prefix.digest('hex'));
  const run = Object.freeze({
    schema: 'scene-action-live-run-v1', id: identity.run_id, game_build: gameBuild,
    catalog_id: source.catalog_id, locale: identity.locale, start_id: identity.start_id,
    group_slot: null, initial, assets: Object.freeze([]),
    transitions: Object.freeze(transitions), end: Object.freeze({ kind: 'terminal' }),
  });
  storedRuns.set(run, outcome);
  return run;
}

/**
 * Open a reusable reader for a group archive. The caller binds source
 * to the run from an independent trusted native collection record. Matching
 * JSON fields alone cannot authenticate a file. The group catalog is checked
 * once per reader. Each run resolves only the assets it references.
 * Source must pin archive_prefix_sha256 and may also pin the terminal
 * qualification from a verified manifest.
 *
 * readRun accepts an iterable or async iterable of raw UTF-8 lines (buffers
 * or strings). It hashes each with its writer's LF. Immutable parsed rows
 * also work when JSON.stringify reproduces the writer's original bytes.
 * Snapshots are expanded as they are consumed. The complete view owns the
 * expanded snapshots and contains no additional asset bundle.
 */
export function createCliLiveArchiveReader({ catalog, readAsset } = {}) {
  requireRun(typeof readAsset === 'function', 'expected a synchronous group shared asset reader');
  const catalogId = verifyCatalog(catalog);
  return Object.freeze({ readRun: options => readRun(options, catalogId, readAsset) });
}

export async function readCliLiveRun({ rows, source, catalog, readAsset }) {
  return createCliLiveArchiveReader({ catalog, readAsset }).readRun({ rows, source });
}

/** Replay the encoder inputs and action labels of the verified policy decisions. */
export function* replayCliPolicyDecisions(run) {
  requireRun(storedRuns.has(run), 'policy replay requires a verified archive run');
  const history = createCliHistory(run.initial);
  for (const { action, behavior, receipt, automatic, substantive } of run.transitions) {
    if (substantive) yield Object.freeze({ input: history.policyInputSource(), action, behavior });
    const { before, request_id } = receipt;
    history.apply({ submission: { before, request_id, action }, receipt, automatic, substantive });
  }
}

/** Bind a group episode from an independently trusted collection manifest. */
export function cliLiveArchiveSource(entry) {
  const index = entry?.terminal_qualification;
  const reused = entry?.reuse_started === true;
  requireRun(index?.version === 1 && index.target === scoreKind && index.producer === 'local_fork_release_v1' &&
    entry.run_id === index.run_id && entry.start_id === index.start_id && entry.engine === index.engine_sha256 &&
    entry.game === index.game_sha256 && (entry.cold_process_ready === true) !== reused &&
    (!reused || index.run_progress_scope === 'per_run_v1'), 'trusted episode lacks its native startup qualification');
  const source = {
    kind: sourceKind, game_build: index.game_build, game: index.game_sha256, engine: index.engine_sha256,
    run_id: index.run_id, start_id: index.start_id, catalog_id: index.catalog_id, publication_id: index.publication_id,
    initial_process_profile: reused ? 'verified_profile_reset' : 'fresh_process',
    archive_prefix_sha256: index.archive_prefix_sha256,
    terminal_qualification: immutable(index),
  };
  validateSource(source);
  return Object.freeze(source);
}
