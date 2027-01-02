// @ts-check
// Query-time series downsampling contract for the dashboard Worker (including full exports via max_points<=0).

/**
 * @typedef {import("../src/types/api").SeriesPayload} SeriesPayload
 */

/**
 * @param {string | null | undefined} raw
 * @returns {number | null}
 */
export function parseMaxPoints(raw) {
  if (!raw || !/^[+-]?\d+$/.test(raw.trim())) return 1500;
  const count = Number(raw);
  return count <= 0 ? null : Math.max(100, Math.min(count, 10_000));
}

/**
 * @param {number} length
 * @param {number} limit
 * @returns {number[]}
 */
function uniformIndices(length, limit) {
  const step = (length - 1) / (limit - 1);
  /** @type {number[]} */
  const deduped = [];
  let last = -1;
  for (let i = 0; i < limit; i += 1) {
    /** @type {number} */
    let idx;
    if (i === limit - 1) {
      idx = length - 1;
    } else {
      const x = i * step;
      // Python's round() breaks ties toward the even index.
      idx = x % 1 === 0.5 ? Math.round(x / 2) * 2 : Math.round(x);
    }
    if (idx !== last) {
      deduped.push(idx);
      last = idx;
    }
  }
  return deduped;
}

/**
 * Largest-Triangle-Three-Buckets (LTTB) downsampling on finite mean-floor values,
 * using the original row positions for the x axis.
 * @param {number} length
 * @param {number | null} limit
 * @param {Array<number | null> | undefined} floors
 * @returns {number[]}
 */
function baseDownsampleIndices(length, limit, floors) {
  if (limit === null || limit < 2 || length <= limit) {
    return Array.from({ length }, (_, i) => i);
  }
  /** @type {number[]} */
  const finite = [];
  if (floors?.length === length) {
    for (let i = 0; i < length; i += 1) {
      const val = floors[i];
      if (typeof val === "number" && Number.isFinite(val)) finite.push(i);
    }
  }
  if (finite.length <= limit) return uniformIndices(length, limit);
  const floorVals = /** @type {Array<number | null>} */ (floors);
  const lastFinite = finite[finite.length - 1];
  if (limit === 2) return [finite[0], lastFinite];

  const selected = [finite[0]];
  const width = (finite.length - 2) / (limit - 2);
  let a = finite[0];
  for (let b = 0; b < limit - 2; b += 1) {
    const start = Math.floor(b * width) + 1;
    const end = Math.min(Math.floor((b + 1) * width) + 1, finite.length - 1);
    const nextEnd = Math.min(Math.floor((b + 2) * width) + 1, finite.length);
    let avgX = 0;
    let avgY = 0;
    if (end < nextEnd) {
      for (let j = end; j < nextEnd; j += 1) {
        avgX += finite[j];
        avgY += /** @type {number} */ (floorVals[finite[j]]);
      }
      avgX /= nextEnd - end;
      avgY /= nextEnd - end;
    } else {
      avgX = lastFinite;
      avgY = /** @type {number} */ (floorVals[avgX]);
    }

    let best = finite[start];
    let bestArea = -1;
    const floorA = /** @type {number} */ (floorVals[a]);
    for (let j = start; j < end; j += 1) {
      const i = finite[j];
      const floorI = /** @type {number} */ (floorVals[i]);
      const area = Math.abs((a - avgX) * (floorI - floorA) - (a - i) * (avgY - floorA));
      if (area > bestArea) {
        best = i;
        bestArea = area;
      }
    }
    if (best !== selected[selected.length - 1]) selected.push(best);
    a = best;
  }
  if (selected[selected.length - 1] !== lastFinite) selected.push(lastFinite);
  return selected;
}

/**
 * @param {number} length
 * @param {number} limit
 * @param {Array<number | null> | undefined} floors
 * @returns {[number, number]}
 */
function roundBaseEndpoints(length, limit, floors) {
  if (floors?.length === length) {
    let first = -1;
    let last = -1;
    let count = 0;
    for (let i = 0; i < length; i += 1) {
      const val = floors[i];
      if (typeof val === "number" && Number.isFinite(val)) {
        if (first === -1) first = i;
        last = i;
        count += 1;
      }
    }
    if (count > limit && first !== -1) return [first, last];
  }
  return [0, length - 1];
}

/**
 * Reserve budget for sparse series' first/last valid points (sparser series prioritized
 * deterministically) before applying LTTB to the remaining round budget.
 * @param {number} length
 * @param {number | null} limit
 * @param {Record<string, Array<number | null>> | undefined} roundMetrics
 * @param {Record<string, Record<string, Array<number | null>>> | undefined} trainChars
 * @returns {number[]}
 */
function roundIndices(length, limit, roundMetrics, trainChars) {
  if (limit === null || limit < 2 || length <= limit) {
    return Array.from({ length }, (_, i) => i);
  }
  const primary = roundMetrics?.["core/mean_floors"];
  const [baseFirst, baseLast] = roundBaseEndpoints(length, limit, primary);
  const pinned = new Set([baseFirst, baseLast]);
  const pinBudget = limit - pinned.size;

  /** @type {Array<{ count: number; group: number; name: string; first: number; last: number }>} */
  const columns = [];
  /**
   * @param {number} group
   * @param {string} name
   * @param {Array<number | null> | undefined} values
   */
  const scanColumn = (group, name, values) => {
    if (!Array.isArray(values)) return;
    const scanLen = Math.min(values.length, length);
    let first = -1;
    let last = -1;
    let count = 0;
    for (let i = 0; i < scanLen; i += 1) {
      const v = values[i];
      if (typeof v === "number" && Number.isFinite(v)) {
        if (first === -1) first = i;
        last = i;
        count += 1;
      }
    }
    if (count > 0 && first !== -1) {
      columns.push({ count, group, name, first, last });
    }
  };

  if (roundMetrics && typeof roundMetrics === "object") {
    for (const key of Object.keys(roundMetrics).sort()) {
      scanColumn(0, key, roundMetrics[key]);
    }
  }
  if (trainChars && typeof trainChars === "object") {
    for (const field of Object.keys(trainChars).sort()) {
      const bag = trainChars[field];
      if (!bag || typeof bag !== "object") continue;
      for (const charName of Object.keys(bag).sort()) {
        scanColumn(1, `${field}/${charName}`, bag[charName]);
      }
    }
  }

  columns.sort((a, b) => (
    a.count - b.count
    || a.group - b.group
    || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0)
  ));

  /** @type {number[]} */
  const extraPins = [];
  // Tier 1: retain the latest valid point of each series first.
  for (const col of columns) {
    if (extraPins.length >= pinBudget) break;
    if (!pinned.has(col.last)) {
      pinned.add(col.last);
      extraPins.push(col.last);
    }
  }
  // Tier 2: retain the earliest valid point while budget remains.
  for (const col of columns) {
    if (extraPins.length >= pinBudget) break;
    if (!pinned.has(col.first)) {
      pinned.add(col.first);
      extraPins.push(col.first);
    }
  }

  const remaining = limit - extraPins.length;
  const base = baseDownsampleIndices(length, remaining, primary);
  if (extraPins.length === 0) return base;
  return Array.from(new Set([...base, ...extraPins])).sort((a, b) => a - b);
}

/**
 * @template T
 * @param {T[]} values
 * @param {number[]} indices
 * @returns {Array<T | null>}
 */
function pick(values, indices) {
  return indices.map((i) => values[i] ?? null);
}

/**
 * @param {Record<string, Array<number | null> | undefined> | undefined} columns
 * @param {number[]} indices
 */
function sampleColumns(columns, indices) {
  for (const [key, values] of Object.entries(columns ?? {})) {
    if (Array.isArray(values)) {
      /** @type {Record<string, Array<number | null> | undefined>} */ (columns)[key] = pick(values, indices);
    }
  }
}

/**
 * Mutate only the freshly decoded response. Evaluation series have independent axes.
 * @param {SeriesPayload} payload
 * @param {number} limit
 */
export function sampleSeries(payload, limit) {
  if (payload.round_steps && payload.round_steps.length > limit) {
    const indices = roundIndices(
      payload.round_steps.length,
      limit,
      payload.round_metrics,
      payload.train_chars,
    );
    payload.round_steps = /** @type {number[]} */ (pick(payload.round_steps, indices));
    if (payload.round_elapsed) payload.round_elapsed = pick(payload.round_elapsed, indices);
    sampleColumns(payload.round_metrics, indices);
    for (const field of Object.values(payload.train_chars ?? {})) sampleColumns(field, indices);
  }
  if (payload.eval_steps && payload.eval_steps.length > limit) {
    const indices = uniformIndices(payload.eval_steps.length, limit);
    payload.eval_steps = /** @type {number[]} */ (pick(payload.eval_steps, indices));
    sampleColumns(payload.eval_metrics, indices);
  }
  for (const series of Object.values(payload.eval_chars ?? {})) {
    if (series.steps.length > limit) sampleColumns(series, uniformIndices(series.steps.length, limit));
  }
}
