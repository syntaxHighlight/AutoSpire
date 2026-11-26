import { createOnlinePolicy, dispatchQueueDuration } from './online-policy.mjs';

function invalid(reason) {
  return new TypeError('Invalid online policy batch: ' + reason);
}

/**
 * Share one policy and optional prefix batch adapter across independent lanes.
 * prepare(view) returns the existing per-decision scorer. scoreBatch receives
 * a frozen array of { scorer, prefix, legal_next } rows in dispatch order.
 * A scorer is an opaque reference to that decision's prepared state, which the
 * adapter may identify with a WeakMap. The batch path never invokes it itself.
 * Return one ordered score reply or { error: Error } per row. Throwing or
 * returning an invalid envelope fails that dispatch without retrying a scorer.
 *
 * Full batches are ready immediately. A partial batch waits at most maxWaitMs
 * from its oldest request before it becomes ready, or until the next event
 * loop turn at zero. A busy backend or event loop can delay actual dispatch.
 * Local dispatch wait and backend queue time are tracked separately. Legacy
 * queue time includes both when available. batchStats counts local waits per
 * row and wall time once per model call.
 */
export function createBatchedOnlinePolicy({ identity, prepare, scoreBatch, maxBatchSize = 8, maxWaitMs = 0 } = {}) {
  if (typeof prepare !== 'function' || scoreBatch !== undefined && typeof scoreBatch !== 'function') {
    throw invalid('expected a prepare callback and an optional scoreBatch callback');
  }
  if (!Number.isSafeInteger(maxBatchSize) || maxBatchSize < 1 ||
      !Number.isInteger(maxWaitMs) || maxWaitMs < 0 || maxWaitMs > 2_147_483_647) {
    throw invalid('expected positive batch capacity and a nonnegative timer duration in milliseconds');
  }

  const pending = [];
  const widths = new Map();
  let running = false;
  let timer;
  let immediate = false;
  let calls = 0;
  let rows = 0;
  let maxWidth = 0;
  let queueTime = 0;
  let modelTime = 0;

  function callStart(width) {
    calls++;
    rows += width;
    maxWidth = Math.max(maxWidth, width);
    widths.set(width, (widths.get(width) ?? 0) + 1);
    return performance.now();
  }

  function readyToDispatch() {
    timer = undefined;
    void dispatch();
  }

  function schedule() {
    if (running || !pending.length) return;
    const delay = maxWaitMs - (performance.now() - pending[0].queuedAt);
    const ready = pending.length >= maxBatchSize || delay <= 0;
    if (timer !== undefined) {
      if (immediate || !ready) return;
      clearTimeout(timer);
    }
    immediate = ready;
    timer = ready ? setImmediate(readyToDispatch) : setTimeout(readyToDispatch, delay);
  }

  async function dispatch() {
    running = true;
    const jobs = pending.splice(0, maxBatchSize);
    const requests = Object.freeze(jobs.map(job => job.request));
    const started = callStart(jobs.length);
    let replies;
    try {
      try {
        replies = await scoreBatch(requests);
      } finally {
        modelTime += performance.now() - started;
        for (const job of jobs) queueTime += started - job.queuedAt;
      }
      if (!Array.isArray(replies) || replies.length !== jobs.length) {
        throw invalid('scoreBatch must return one ordered result per request');
      }
      for (const [index, job] of jobs.entries()) {
        try {
          job.resolve(withQueueTiming(replies[index], started - job.queuedAt));
        } catch (error) {
          job.reject(error);
        }
      }
    } catch (error) {
      for (const job of jobs) job.reject(error);
    } finally {
      running = false;
      schedule();
    }
  }

  function enqueue(request) {
    return new Promise((resolve, reject) => {
      pending.push({ request, queuedAt: performance.now(), resolve, reject });
      schedule();
    });
  }

  const policy = createOnlinePolicy({ identity, async prepare(view) {
    const scorer = await prepare(view);
    if (typeof scorer !== 'function') return scorer;
    if (scoreBatch !== undefined) {
      return ({ prefix, legal_next }) => enqueue(Object.freeze({ scorer, prefix, legal_next }));
    }
    return async request => {
      const started = callStart(1);
      try { return await scorer(request); }
      finally { modelTime += performance.now() - started; }
    };
  } });

  function batchStats() {
    return Object.freeze({ mode: scoreBatch === undefined ? 'single' : 'batch',
      calls, rows, max_width: maxWidth,
      widths: Object.freeze([...widths].sort(([a], [b]) => a - b).map(([width, count]) => Object.freeze({ width, calls: count }))),
      dispatch_queue_ms: queueTime, model_call_wall_ms: modelTime,
    });
  }

  return Object.freeze({ ...policy, batchStats });
}

function withQueueTiming(reply, waiting) {
  if (reply != null && Object.hasOwn(reply, 'error')) {
    if (reply.error instanceof Error && !Object.hasOwn(reply, 'logits')) throw reply.error;
    throw invalid('invalid per-request failure');
  }
  const timing = reply?.timing;
  const backend = timing?.queue_ms ?? null;
  if (backend !== null && (!Number.isFinite(backend) || backend < 0)) throw invalid('invalid backend queue duration');
  return { logits: reply?.logits, timing: { queue_ms: backend, inference_ms: timing?.inference_ms },
    [dispatchQueueDuration]: waiting };
}
