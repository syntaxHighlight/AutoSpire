import { randomUUID } from 'node:crypto';
import { isDeepStrictEqual } from 'node:util';
import { compileActionCodec } from './action-codec.mjs';
import { bindCliActions } from './cli-actions.mjs';
import { cliObservationGaps, createCliObservationProjector } from './cli-observation.mjs';
import {
  hasCliAutomaticCommand, isCliSuccessor, readCliAdvance, readCliDecision, readCliExecutionEvidence,
} from './cli-publication.mjs';

const schema = 'scene-action-v2';
const active = 'active';
const contentId = /^[0-9a-f]{64}$/;
const isKey = value => typeof value === 'string' && value.length > 0;
const isObject = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const detailOf = error => error instanceof Error ? error.message
  : typeof error === 'string' ? error : 'CLI command failed without an error message';
const unobservedContinuity = Object.freeze({ hand: false, play: false, enemies: false });

function freezeProjection(value) {
  if (value && typeof value === 'object' && !Object.isFrozen(value)) {
    Object.freeze(value);
    for (const child of Object.values(value)) freezeProjection(child);
  }
  return value;
}

function readSubmission(submission) {
  const before = submission?.before;
  if (!isObject(submission) || !isObject(before) || !isKey(before.run_id) || !Number.isSafeInteger(before.revision)
      || before.revision < 0 || !isKey(submission.request_id)) {
    throw new TypeError('ActionSubmission requires run_id, nonnegative revision and request_id');
  }
  // Capture the caller's action before entering the serialized queue. Object
  // property order is irrelevant, but the order of submitted choices is part of the payload.
  return structuredClone(submission);
}

function isSubmissionShape(submission) {
  return Object.keys(submission).length === 3 && Object.keys(submission.before).length === 2
    && Object.hasOwn(submission, 'action') && isObject(submission.action);
}

function isTrialConfirmation(current, action) {
  return action.operation === 'choose' && action.control === 'submit' && action.selected.length === 1
    && current.trialConfirmation === action.selected[0];
}

function nativeOutcome(state) {
  const source = state.outcome_source;
  if (state.victory === true && source === 'run_ended_victory') return source;
  if (state.victory === false && (source === 'run_ended_defeat' || source === 'player_death_completed')) return source;
  return null;
}

/**
 * Bind one run to an exclusive JSON-line command channel. initialFrame must be
 * the current publication from that channel, with no intervening mutations.
 * send(command) returns exactly the corresponding response or rejects on lost
 * transport/deadline. It must not retry or share another writer. The launcher
 * supplies catalog/publication identities and any verified producer profile.
 *
 * submit(ActionSubmission) resolves to { submission, receipt: ExecutionReceipt, evidence }.
 * The returned submission is the immutable command intent captured at entry.
 * This in-memory ledger covers retries in this session only. Native CLI has no
 * ordinary-action revision check, request ID, or crash-recovery receipt.
 */
export function createCliSession({ send, initialFrame, run_id, catalog_id, publication_id, profile,
  canonicalCardParameters, recordTiming }) {
  if (typeof send !== 'function' || !isKey(run_id)
      || ![catalog_id, publication_id].every(id => typeof id === 'string' && contentId.test(id))
      || (profile !== undefined && (!isObject(profile) || typeof profile.producer_id !== 'string'
        || !contentId.test(profile.producer_id)))) {
    throw new TypeError('CLI session requires a command channel and valid run, catalog, and publication identities');
  }
  if (canonicalCardParameters !== undefined && canonicalCardParameters?.catalog_id !== catalog_id) {
    throw new TypeError('Canonical card parameters belong to a different catalog');
  }
  if (recordTiming !== undefined && typeof recordTiming !== 'function') throw new TypeError('recordTiming must be a function');
  const bindingProfile = profile === undefined ? undefined : Object.freeze({ ...profile });
  const observationOptions = { canonicalCardParameters };
  const requests = new Map();
  const projectCliObservation = createCliObservationProjector();
  const cliRevisions = new Set();
  let current = null;
  let interruption = null;
  let collectionIssues;
  let tail = Promise.resolve();

  function timed(stage, run) {
    if (!recordTiming) return run();
    const start = performance.now();
    try { return run(); }
    finally { recordTiming(stage, performance.now() - start); }
  }

  function prepare(decision, revision) {
    const binding = timed('action_binding_ms', () => bindCliActions(decision, bindingProfile));
    if (binding.kind === 'incomplete') {
      return { reason: { code: 'unsupported_decision',
        detail: `CLI ${decision.phase}: ${binding.gaps.map(gap => gap.code).join(', ')}` } };
    }
    const observation = timed('observation_ms', () => projectCliObservation(decision, binding, observationOptions));
    const snapshot = freezeProjection({
      schema, decision: { run_id, revision }, catalog_id, publication_id, observation, actions: binding.actions,
      ...(decision.card_ref_scope === undefined ? {} : { card_ref_scope: decision.card_ref_scope }),
      ...(decision.inventory_values_source === undefined ? {} : { inventory_values_source: decision.inventory_values_source }),
      ...(decision.power_values_source === undefined ? {} : { power_values_source: decision.power_values_source }),
    });
    const {
      character, event_page, choices, legal_actions, cards, enemies, prompt, event_combat_origin, map, relics,
    } = decision.publication;
    const combat = decision.phase === 'combat_play';
    const dummy = event_combat_origin?.event_id === 'EVENT.BATTLEWORN_DUMMY';
    const bookSelection = decision.phase === 'card_select' && prompt?.event_origin?.event_id === 'EVENT.SELF_HELP_BOOK';
    const darv = event_page?.event_id === 'EVENT.DARV';
    const wongo = event_page?.event_id === 'EVENT.WELCOME_TO_WONGOS';
    const executionPublication = { character };
    if (dummy) {
      Object.assign(executionPublication, { legal_actions, event_page, event_combat_origin, map },
        combat ? { cards, enemies } : { prompt });
    } else if (combat) {
      Object.assign(executionPublication, { legal_actions, cards, enemies });
    } else if (decision.phase === 'map_select' && relics?.some(row => row.kind === 'RELIC.WHISPERING_EARRING')) {
      Object.assign(executionPublication, { legal_actions, map, relics });
    } else if (bookSelection) {
      Object.assign(executionPublication, { prompt, cards, map });
    } else if (decision.phase === 'card_select' && prompt?.transform_source === 'RELIC.ASTROLABE') {
      Object.assign(executionPublication, { prompt, cards });
    } else if (event_page || decision.phase === 'shop') {
      Object.assign(executionPublication, { legal_actions, choices, event_page });
      if (darv) Object.assign(executionPublication, { cards, relics, map });
      if (wongo) Object.assign(executionPublication, { prompt, map });
    }
    const gaps = cliObservationGaps(decision, observation);
    return {
      snapshot, binding,
      automaticStart: hasCliAutomaticCommand(decision) ? decision : null,
      codec: binding.kind === active ? timed('action_codec_compile_ms', () => compileActionCodec(snapshot)) : null,
      gaps: freezeProjection(gaps),
      executionBefore: {
        phase: decision.phase, revision: decision.revision, publication: executionPublication,
        state: { context: { ...decision.state.context } },
      },
      trialConfirmation: choices?.find(row =>
        row.event_id === 'EVENT.TRIAL' && row.page_key === 'ABANDON_RUN_CONFIRMATION.header'
        && row.option_key === 'GENERIC_POPUP.confirm')?.ref,
    };
  }

  try {
    if (initialFrame?.recovered_from !== undefined) throw new TypeError('Initial publication is a diagnostic recovery frame');
    if (Object.hasOwn(initialFrame ?? {}, 'disclosures')) throw new TypeError('Initial decision carries an execution disclosure');
    if (Object.hasOwn(initialFrame ?? {}, 'execution_progress')) throw new TypeError('Initial decision carries execution progress');
    const decision = timed('decision_decode_ms', () => readCliDecision(initialFrame));
    if (decision.phase === 'game_over')
      throw new TypeError('An online session must start at an active decision');
    const prepared = prepare(decision, 0);
    if (prepared.reason) {
      interruption = Object.freeze(prepared.reason);
    } else {
      current = prepared;
      collectionIssues = decision.collection_issues;
      cliRevisions.add(decision.revision);
    }
  } catch (error) {
    interruption = Object.freeze({ code: 'invalid_observation', detail: detailOf(error) });
  }

  function associate(identity, contents, previous, nextRevision = null, nextGaps = null, disclosure) {
    return freezeProjection({
      receipt: { ...identity, ...contents },
      evidence: {
        producer_id: bindingProfile?.producer_id ?? null,
        before_cli_revision: previous?.binding.revision ?? null,
        after_cli_revision: nextRevision,
        before_observation_gaps: previous?.gaps ?? null,
        after_observation_gaps: nextGaps,
        ...(previous && collectionIssues ? { collection_issues: collectionIssues } : {}),
        // A recorded disclosure only attests the verified producer family.
        disclosures: disclosure?.disclosure_coverage ?? 'not_provided',
        ...disclosure?.evidence,
        ordered_continuity: 'not_provided',
      },
    });
  }

  function rejected(identity, code, detail, previous = null) {
    return associate(identity, { status: 'rejected', code, detail }, previous);
  }

  function seal(reason) {
    interruption = Object.freeze(reason);
    current = null;
  }

  function interrupt(identity, reason, previous, cliRevision = null, next = null) {
    seal(reason);
    const observed = (next ?? previous)?.snapshot.observation ?? null;
    return associate(identity, { status: 'interrupted', reason: interruption, observed }, previous, cliRevision, next?.gaps);
  }

  async function execute(submission, identity) {
    const { before, action } = submission;
    const previous = current;
    if (previous?.binding.kind !== active || before.revision !== previous.snapshot.decision.revision)
      return rejected(identity, 'stale_decision', 'Before does not identify the current active decision');

    if (!isSubmissionShape(submission) || !timed('action_encode_ms', () => previous.codec.encode(action)))
      return rejected(identity, 'illegal_action', 'Action is outside the published domain', previous);
    const command = timed('native_route_ms', () => previous.binding.route(action, previous.binding.revision));
    if (!command) return interrupt(identity, {
      code: 'unsupported_decision', detail: 'A published complete action lacks a native route',
    }, previous);

    let frame;
    try {
      frame = await send(command);
    } catch (error) {
      return interrupt(identity, { code: 'result_unconfirmed', detail: detailOf(error) }, previous);
    }
    if (frame?.type !== 'decision' && Object.hasOwn(frame ?? {}, 'disclosures')) {
      return interrupt(identity, {
        code: 'result_unconfirmed', detail: 'Expected execution disclosures on a direct decision response',
      }, previous);
    }
    if (frame?.type !== 'decision' && Object.hasOwn(frame ?? {}, 'execution_progress')) {
      return interrupt(identity, { code: 'result_unconfirmed', detail: 'Expected progress on a direct execution response' }, previous);
    }
    if (frame?.type === 'error') {
      const detail = isKey(frame.message) ? frame.message : 'CLI action failed';
      if (frame.error_kind === 'rejection')
        return rejected(identity, 'illegal_action', detail, previous);
      const code = frame.error_kind === 'fault' ? 'engine_failure' : 'result_unconfirmed';
      return interrupt(identity, { code, detail }, previous);
    }
    const confirmingAbandonment = isTrialConfirmation(previous, action);
    if (frame?.type === 'abandon_result') {
      if (frame.outcome !== 'abandoned' || frame.victory !== undefined
          || !confirmingAbandonment) {
        return interrupt(identity, { code: 'result_unconfirmed', detail: 'Unverified abandonment response' }, previous);
      }
      current = null;
      return associate(identity, { status: 'abandoned', observed: previous.snapshot.observation }, previous);
    }
    if (frame?.type !== 'decision' || frame.recovered_from !== undefined) {
      return interrupt(identity, { code: 'result_unconfirmed', detail: 'Expected the direct successor of this action' }, previous);
    }
    if (confirmingAbandonment) {
      return interrupt(identity, { code: 'result_unconfirmed', detail: 'Missing native abandonment result' }, previous);
    }

    let decision;
    let evidence;
    try {
      decision = timed('decision_decode_ms', () => readCliDecision(frame));
      if (cliRevisions.has(decision.revision) || !isCliSuccessor(previous.executionBefore, decision)) {
        return interrupt(identity, { code: 'result_unconfirmed', detail: 'Response is repeated or incompatible with this run' }, previous);
      }
      evidence = readCliExecutionEvidence(previous.executionBefore, command, decision);
    } catch (error) {
      return interrupt(identity, { code: 'invalid_observation', detail: detailOf(error) }, previous);
    }
    return settleSuccessor(identity, previous, decision, evidence, true);
  }

  function settleSuccessor(identity, previous, decision, execution, completed) {
    let next;
    try {
      next = prepare(decision, identity.before.revision + 1);
    } catch (error) {
      return interrupt(identity, { code: 'invalid_observation', detail: detailOf(error) }, previous);
    }
    if (next.reason) return interrupt(identity, next.reason, previous, decision.revision);
    const outcome_source = nativeOutcome(decision.state);
    if (next.binding.kind === 'terminal' && (!completed || !bindingProfile || !outcome_source)) {
      return interrupt(identity, {
        code: 'result_unconfirmed', detail: 'Terminal frame lacks matching trusted native outcome evidence',
      }, previous, decision.revision, next);
    }
    const contents = next.binding.kind === active ? { status: 'advanced' } : { status: 'terminal', outcome_source };
    collectionIssues ??= decision.collection_issues;
    const result = associate(identity, {
      ...contents, next: next.snapshot, continuity: unobservedContinuity,
      progress: execution.progress, disclosures: execution.disclosures,
    }, previous, decision.revision, next.gaps, execution);
    const substantive = previous.codec.hasChoice();
    cliRevisions.add(decision.revision);
    current = next;
    return Object.freeze({ ...result, substantive });
  }

  function advance({ before, max_steps }) {
    if (!Number.isInteger(max_steps) || max_steps < 1 || max_steps > 32)
      throw new RangeError('Automatic advance budget must be an integer from 1 to 32');
    const start = { run_id: before?.run_id, revision: before?.revision };
    const result = tail.then(async () => {
      const steps = [];
      const stopped = stop => Object.freeze({ stop, steps: Object.freeze(steps), interruption });
      const failed = (code, detail) => {
        seal({ code, detail });
        return stopped('interrupted');
      };
      if (!current || start.run_id !== run_id || start.revision !== current.snapshot.decision.revision)
        return stopped('stale');
      if (!current.automaticStart) return stopped('external');
      const request = { cmd: 'advance', revision: current.automaticStart.revision, max_steps };
      let frame;
      try {
        frame = await send(request);
      } catch (error) {
        return failed('result_unconfirmed', detailOf(error));
      }
      if (frame?.type === 'error') {
        return failed(frame.error_kind === 'fault' ? 'engine_failure' : 'result_unconfirmed',
          isKey(frame.message) ? frame.message : 'CLI automatic advance failed');
      }
      try {
        const batch = timed('advance_decode_ms', () => readCliAdvance(current.automaticStart, frame, request));
        for (const transition of batch.transitions) {
          const previous = current;
          const { command, after, completed } = transition;
          if (cliRevisions.has(after.revision))
            return failed('result_unconfirmed', 'Automatic advance reused a revision from this run');
          // The three v2 automatic branches each have one finite route.
          const rules = previous.snapshot.actions.rules;
          const action = rules?.length === 1 && rules[0].kind === 'finite' && rules[0].legal.length === 1
            ? rules[0].legal[0] : null;
          if (!action || !isDeepStrictEqual(timed('native_route_ms', () =>
            previous.binding.route(action, previous.binding.revision)), command))
            return failed('unsupported_decision', 'Automatic step does not match the bound finite action');
          const identity = { before: previous.snapshot.decision, request_id: randomUUID() };
          const execution = settleSuccessor(identity, previous, after, transition, completed);
          if (execution.receipt.status === 'interrupted') return stopped('interrupted');
          const submission = Object.freeze({ ...identity, action });
          const step = Object.freeze({ submission, ...execution, automatic: true });
          requests.set(identity.request_id, { submission, result: Promise.resolve(step) });
          steps.push(step);
        }
        if (batch.failure) return failed('engine_failure', batch.failure.message);
        if (batch.stop === 'no_progress') return failed('result_unconfirmed', 'Automatic advance did not change the decision');
        return stopped(batch.stop);
      } catch (error) {
        return failed('invalid_observation', detailOf(error));
      }
    });
    tail = result.then(() => undefined);
    return result;
  }

  function submit(supplied) {
    const submission = freezeProjection(readSubmission(supplied));
    const { before, request_id } = submission;
    const identity = { before: { run_id: before.run_id, revision: before.revision }, request_id };
    const withSubmission = outcome => Object.freeze({ submission, ...outcome });
    if (before.run_id !== run_id)
      return Promise.resolve(withSubmission(rejected(identity, 'stale_decision', 'Request belongs to a different run')));
    const prior = requests.get(request_id);
    if (prior) {
      if (isDeepStrictEqual(prior.submission, submission)) return prior.result;
      return Promise.resolve(withSubmission(rejected(identity, 'request_id_conflict', 'Request ID already has a different payload')));
    }
    const result = tail.then(() => execute(submission, identity)).catch(error =>
      interrupt(identity, { code: 'result_unconfirmed', detail: detailOf(error) }, current)).then(withSubmission);
    requests.set(request_id, { submission, result });
    tail = result.then(() => undefined);
    return result;
  }

  return Object.freeze({
    get current() { return current?.snapshot ?? null; },
    get actionCodec() { return current?.codec ?? null; },
    get canAdvance() { return current?.automaticStart != null; },
    get interruption() { return interruption; },
    get observation_gaps() { return current?.gaps ?? null; },
    get collection_issues() { return collectionIssues; },
    submit, advance,
  });
}
