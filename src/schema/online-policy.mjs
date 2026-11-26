import { createHash } from 'node:crypto';
import { cliPolicyHistorySchema, isCliPolicyInputFor } from './cli-history.mjs';
import { canonicalJson } from './shared-assets.mjs';

const observationSchema = 'scene-action-v2';
const actionCodec = 'action-prefix-v1';
const sampling = 'masked-softmax-v1';
const digest = /^[0-9a-f]{64}$/;

// The in-process batch scheduler supplies this separately from adapter timing.
export const dispatchQueueDuration = Symbol('dispatch queue duration');

function policyError(reason) {
  throw new TypeError('Invalid online policy: ' + reason);
}

function sampleLegal(logits, count, random) {
  if (!(Array.isArray(logits) || logits instanceof Float32Array || logits instanceof Float64Array) ||
      logits.length !== count) policyError('one logit is required for every legal successor');
  let max = -Infinity;
  for (const logit of logits) {
    if (!Number.isFinite(logit)) policyError('expected finite logits for every legal successor');
    if (logit > max) max = logit;
  }
  const weights = Float64Array.from(logits, value => Math.exp(value - max));
  let total = 0;
  for (const weight of weights) total += weight;
  const draw = random();
  if (!Number.isFinite(draw) || draw < 0 || draw >= 1) policyError('random draw must be in [0, 1)');
  const cutoff = draw * total;
  let cumulative = 0;
  let choice;
  for (let index = 0; index < count; index++) {
    if (weights[index] === 0) continue;
    choice = index;
    cumulative += weights[index];
    if (cutoff < cumulative) break;
  }
  return { choice, log_probability: Math.log(weights[choice]) - Math.log(total) };
}

function accumulateTiming(total, value) {
  if (value == null) return null;
  if (!Number.isFinite(value) || value < 0 || total !== null && !Number.isFinite(total + value)) {
    policyError('expected a finite nonnegative backend duration');
  }
  return total === null ? null : total + value;
}

/**
 * Bind a verified local model adapter. Digests identify the frozen adapter
 * implementation and weights (or a verified immutable serving revision).
 * An entry digest also binds the bytes loaded by the caller when supplied.
 * Preparation is scoped to this decision. The adapter only borrows the public
 * observation and committed history, and must not commit a speculative action.
 * Backend queue and inference durations are optional per score call. Score
 * wall time includes both as well as local dispatch wait when batching.
 */
export function createOnlinePolicy({ identity: source, prepare } = {}) {
  const { implementation_sha256, entry_sha256, model_sha256, input_version } = source ?? {};
  if (typeof implementation_sha256 !== 'string' || !digest.test(implementation_sha256) ||
      typeof model_sha256 !== 'string' || !digest.test(model_sha256) ||
      typeof input_version !== 'string' || !input_version.trim() || typeof prepare !== 'function') {
    policyError('expected frozen implementation and model digests, an input version, and a prepare callback');
  }
  if (entry_sha256 !== undefined && (typeof entry_sha256 !== 'string' || !digest.test(entry_sha256))) {
    policyError('expected a lowercase entry SHA-256 digest');
  }
  const facts = { implementation_sha256, model_sha256, input_version,
    ...(entry_sha256 === undefined ? {} : { entry_sha256 }),
    observation_schema: observationSchema, history_schema: cliPolicyHistorySchema, action_codec: actionCodec, sampling };
  const policy_id = createHash('sha256').update(canonicalJson(facts)).digest('hex');
  const identity = Object.freeze({ ...facts, policy_id });

  async function decide({ snapshot, input, codec, random } = {}) {
    const { decision, catalog_id, publication_id } = snapshot ?? {};
    if (snapshot?.schema !== observationSchema || snapshot.actions?.kind !== 'active' ||
        typeof decision?.run_id !== 'string' || !decision.run_id || !Number.isSafeInteger(decision.revision) ||
        typeof catalog_id !== 'string' || !catalog_id || typeof publication_id !== 'string' || !publication_id ||
        decision.revision < 0 || !isCliPolicyInputFor(input, snapshot) ||
        codec?.version !== actionCodec || typeof random !== 'function') {
      policyError('expected a current active snapshot, its committed policy input and codec, and a random source');
    }
    if (!codec.matchesDecision(snapshot)) policyError('action codec disagrees with this decision');
    const timing = { prepare_ms: 0, score_calls: 0, score_wall_ms: 0, queue_ms: 0, inference_ms: 0,
      prefix_ms: 0, sampling_ms: 0, dispatch_queue_ms: 0, backend_queue_ms: 0 };
    const prefix = [];
    let score;
    let log_probability = 0;
    while (true) {
      const prefixStarted = performance.now();
      const state = codec.inspect_prefix(prefix);
      timing.prefix_ms += performance.now() - prefixStarted;
      if (state.kind === 'complete') {
        const action = state.action;
        for (const value of Object.values(action)) {
          if (value !== null && typeof value === 'object') Object.freeze(value);
        }
        return Object.freeze({ action: Object.freeze(action),
          behavior: Object.freeze({ policy_id, log_probability }), substantive: timing.score_calls > 0,
          timing: Object.freeze(timing) });
      }
      const legal_next = state.legal_next;
      if (state.kind !== 'branch' || !legal_next?.length) policyError('no legal completion for the current prefix');
      if (legal_next.length === 1) {
        prefix.push(legal_next[0]);
        continue;
      }
      if (score === undefined) {
        const started = performance.now();
        const { observation, actions, history } = input;
        score = await prepare(Object.freeze({ run_id: decision.run_id, catalog_id, publication_id, observation, actions, history }));
        timing.prepare_ms = performance.now() - started;
        if (typeof score !== 'function') policyError('prepare must return a prefix scorer');
      }
      const started = performance.now();
      const reply = await score(Object.freeze({ prefix: Object.freeze([...prefix]), legal_next }));
      timing.score_wall_ms += performance.now() - started;
      timing.score_calls++;
      const dispatchQueue = reply?.[dispatchQueueDuration];
      const backendTiming = reply?.timing;
      const backendQueue = backendTiming?.queue_ms;
      timing.dispatch_queue_ms += dispatchQueue ?? 0;
      timing.backend_queue_ms = accumulateTiming(timing.backend_queue_ms, backendQueue);
      timing.queue_ms = dispatchQueue === undefined ? timing.backend_queue_ms
        : accumulateTiming(timing.queue_ms, dispatchQueue + (backendQueue ?? 0));
      timing.inference_ms = accumulateTiming(timing.inference_ms, backendTiming?.inference_ms);
      const samplingStarted = performance.now();
      const selected = sampleLegal(reply?.logits, legal_next.length, random);
      prefix.push(legal_next[selected.choice]);
      log_probability += selected.log_probability;
      timing.sampling_ms += performance.now() - samplingStarted;
    }
  }

  return Object.freeze({ identity, decide });
}
