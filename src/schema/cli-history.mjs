import { isDeepStrictEqual } from 'node:util';
import { hasUnverifiedShopRemovalDomain, needsDecisionScopedCardRefs } from './cli-observation.mjs';

const schema = 'scene-action-v2';
const disclosureKinds = new Set(['card_result', 'card_result_batch', 'dialogue', 'notice', 'merchant_purchase_failure']);
const rejectionCodes = new Set(['stale_decision', 'illegal_action', 'request_id_conflict']);
const interruptionCodes = new Set(['unsupported_decision', 'invalid_observation', 'engine_failure', 'result_unconfirmed']);
const emptyDisclosures = Object.freeze([]);
const unscopedCombat = 'combat_card_ref_scope_not_provided';
const unverifiedShopRemoval = 'shop_removal_domain_unverified';
const isKey = value => typeof value === 'string' && value.length > 0;
const isRevision = value => Number.isSafeInteger(value) && value >= 0;
const policyInputSnapshots = new WeakMap();

export const cliPolicyHistorySchema = 'policy-decisions-v1';

export function isCliPolicyInputFor(input, snapshot) {
  return policyInputSnapshots.get(input) === snapshot;
}

function requireHistory(condition, detail) {
  if (!condition) throw new TypeError(`Invalid CLI history: ${detail}`);
}

function checkDisclosures(disclosures) {
  requireHistory(Array.isArray(disclosures), 'expected ordered public disclosures');
  for (const item of disclosures) requireHistory(disclosureKinds.has(item?.kind), 'invalid public disclosure kind');
}

function freeze(value) {
  if (value && typeof value === 'object' && !Object.isFrozen(value)) {
    Object.freeze(value);
    for (const child of Object.values(value)) freeze(child);
  }
  return value;
}

function deeplyFrozen(value) {
  return value === null || typeof value !== 'object' ||
    (Object.isFrozen(value) && Object.values(value).every(deeplyFrozen));
}

function immutableFact(value) {
  return deeplyFrozen(value) ? value : freeze(structuredClone(value));
}

function immutableDisclosures(disclosures) {
  return disclosures.length ? immutableFact(disclosures) : emptyDisclosures;
}

function checkTerminal(next, source) {
  const result = next.observation.scene.result;
  const victory = result === 'victory' && source === 'run_ended_victory';
  const defeat = result === 'defeat' && (source === 'run_ended_defeat' || source === 'player_death_completed');
  requireHistory(victory || defeat, 'terminal outcome disagrees with its native source');
  return result;
}

function prefixView(tail, length) {
  return Object.freeze({
    length,
    *[Symbol.iterator]() {
      const ordered = new Array(length);
      let node = tail;
      for (let index = length - 1; index >= 0; index--) {
        ordered[index] = node.entry;
        node = node.previous;
      }
      yield* ordered;
    },
  });
}

function policyInputIssue(snapshot) {
  if (snapshot.card_ref_scope !== 'combat_decision_v1' && needsDecisionScopedCardRefs(snapshot.observation)) return unscopedCombat;
  if (hasUnverifiedShopRemovalDomain(snapshot.observation)) return unverifiedShopRemoval;
  return null;
}

export function isCliHistorySnapshotEligible(snapshot) {
  return !!snapshot?.observation?.scene && policyInputIssue(snapshot) === null;
}

/**
 * Apply the complete session result, including its choice classification.
 * Archive replay supplies the same submission, receipt, and classification.
 * Snapshot and execution facts are borrowed read-only. Small public disclosure
 * lists are shared when deeply frozen and copied otherwise.
 *
 * The execution view keeps every trusted commit. The policy view keeps only
 * chosen actions, each paired with its before observation and disclosures.
 * Automatic steps and single-route submissions advance the current snapshot
 * without adding a policy entry. Retained views share published facts and keep
 * their original prefix independently of later decisions.
 */
export function createCliHistory(initial) {
  requireHistory(initial?.schema === schema && initial.actions?.kind === 'active' &&
    isKey(initial.observation?.scene?.type) && initial.observation.scene.type !== 'terminal' &&
    isKey(initial.decision?.run_id) && initial.decision.revision === 0 && isKey(initial.catalog_id) &&
    isKey(initial.publication_id), 'expected an active initial snapshot at revision zero');
  const { catalog_id, publication_id, decision: { run_id } } = initial;
  let issue = policyInputIssue(initial);
  let issueRevision = issue === null ? null : 0;
  const requests = new Map();
  let tail = null;
  let length = 0;
  let policyTail = null;
  let policyLength = 0;
  let current = initial;
  let revision = 0;
  let end = null;

  function view() {
    return prefixView(tail, length);
  }

  function apply({ submission, receipt, automatic, substantive } = {}) {
    const { before, request_id } = submission ?? {};
    requireHistory(before?.run_id === run_id && receipt?.before?.run_id === run_id,
      'submission or receipt belongs to another run');
    requireHistory(isRevision(before.revision) && receipt.before.revision === before.revision,
      'receipt before revision disagrees with submission');
    requireHistory(isKey(request_id) && receipt.request_id === request_id, 'receipt request ID disagrees with submission');

    const { status } = receipt;
    const prior = requests.get(request_id);
    if (status === 'rejected' && receipt.code === 'request_id_conflict') return 'rejected';
    if (prior) {
      requireHistory(prior.revision === before.revision && prior.status === status,
        'request ID repeats with a different revision or outcome');
    }
    if (status === 'rejected') {
      requireHistory(rejectionCodes.has(receipt.code), 'unrecognized rejection');
      if (prior) {
        requireHistory(prior.code === receipt.code, 'request ID repeats with a different rejection');
        return 'duplicate';
      }
      // A stale rejection can legitimately refer to any submitted revision.
      requireHistory(receipt.code === 'stale_decision' || (!end && before.revision === revision),
        'rejected action does not identify the current revision');
      requests.set(request_id, { revision: before.revision, status, code: receipt.code });
      return 'rejected';
    }

    requireHistory(isKey(submission.action?.operation), 'missing complete action');
    const committed = status === 'advanced' || status === 'terminal';
    const chosen = automatic !== true && substantive !== false;
    let result;
    if (committed) {
      const { next } = receipt;
      requireHistory(next?.schema === schema && next.decision?.run_id === run_id &&
        isRevision(next.decision.revision) && next.decision.revision === before.revision + 1 &&
        next.catalog_id === catalog_id && next.publication_id === publication_id, 'successor identity disagrees with the run');
      const terminal = status === 'terminal';
      const scene = next.observation?.scene?.type;
      requireHistory(next.actions?.kind === (terminal ? 'terminal' : 'active') &&
        isKey(scene) && (scene === 'terminal') === terminal, 'successor scene disagrees with receipt status');
      if (!prior) checkDisclosures(receipt.disclosures);
      if (terminal) result = checkTerminal(next, receipt.outcome_source);
    } else if (status === 'interrupted') {
      requireHistory(interruptionCodes.has(receipt.reason?.code) && typeof receipt.reason.detail === 'string',
        'missing interruption reason');
    } else requireHistory(status === 'abandoned', 'unrecognized execution outcome');

    if (prior) {
      if (committed) {
        requireHistory(prior.next === receipt.next || isDeepStrictEqual(prior.next, receipt.next),
          'request ID repeats with a different successor snapshot');
        requireHistory(isDeepStrictEqual(prior.entry.action, submission.action) &&
          (prior.entry.automatic === true) === (automatic === true) && prior.chosen === chosen &&
          isDeepStrictEqual(prior.entry.disclosures, receipt.disclosures) &&
          isDeepStrictEqual(prior.continuity, receipt.continuity) && isDeepStrictEqual(prior.progress, receipt.progress),
          'request ID repeats with different committed facts');
      } else requireHistory(isDeepStrictEqual(prior.action, submission.action), 'request ID repeats with a different action');
      if (status === 'terminal') requireHistory(end?.result === result && end.outcome_source === receipt.outcome_source,
        'request ID repeats with a different terminal result');
      if (status === 'interrupted') requireHistory(isDeepStrictEqual(end?.reason, receipt.reason),
        'request ID repeats with a different interruption');
      return 'duplicate';
    }

    requireHistory(!end && before.revision === revision, 'submission does not identify the current active revision');
    if (!committed) {
      const pendingAction = immutableFact(submission.action);
      end = Object.freeze({ kind: status,
        ...(status === 'interrupted' ? { reason: immutableFact(receipt.reason) } : {}),
      });
      requests.set(request_id, { revision, status, action: pendingAction });
      current = null;
      return status;
    }

    const entry = Object.freeze({
      before: Object.freeze({ run_id, revision }), observation: current.observation,
      action: immutableFact(submission.action), disclosures: immutableDisclosures(receipt.disclosures),
      ...(automatic === true ? { automatic } : {}),
    });
    requests.set(request_id, { revision, status, entry, chosen, next: receipt.next,
      continuity: immutableFact(receipt.continuity), progress: immutableFact(receipt.progress) });
    current = receipt.next;
    revision = current.decision.revision;
    if (issue === null) {
      issue = policyInputIssue(current);
      if (issue === null) {
        tail = { entry, previous: tail };
        length++;
        if (chosen) {
          const { observation, action, disclosures } = entry;
          policyTail = { entry: Object.freeze({ observation, action, disclosures }), previous: policyTail };
          policyLength++;
        }
      } else {
        issueRevision = revision;
      }
    }
    if (status === 'terminal') end = Object.freeze({ kind: 'terminal', result, outcome_source: receipt.outcome_source });
    return 'committed';
  }

  return Object.freeze({
    get current() { return current; },
    get firstUnscopedCombatRevision() { return issue === unscopedCombat ? issueRevision : null; },
    get firstUnverifiedShopRemovalRevision() { return issue === unverifiedShopRemoval ? issueRevision : null; },
    get end() { return end; },
    // The feature encoder consumes this source. Object keys resolve actions
    // and audit_text is retained for CPU inspection.
    policyInputSource() {
      if (issue !== null || current?.actions.kind !== 'active') return null;
      const input = Object.freeze({ observation: current.observation, actions: current.actions,
        history: prefixView(policyTail, policyLength) });
      policyInputSnapshots.set(input, current);
      return input;
    },
    view,
    apply,
  });
}
