// Keep the query contract in sync with training/dashboard.py, including full exports.
export function parseMaxPoints(raw) {
  if (!raw || !/^[+-]?\d+$/.test(raw.trim())) return 1500;
  const count = Number(raw);
  return count <= 0 ? null : Math.max(100, Math.min(count, 10_000));
}

function uniformIndices(length, limit) {
  const step = (length - 1) / (limit - 1);
  const deduped = [];
  let last = -1;
  for (let i = 0; i < limit; i += 1) {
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

// Match _downsample_indices in training/run_metrics.py with Largest-Triangle-Three-Buckets on
// finite mean-floor values, using the original row positions for the x axis.
function baseDownsampleIndices(length, limit, floors) {
  if (limit === null || limit < 2 || length <= limit) {
    return Array.from({ length }, (_, i) => i);
  }
  const finite = [];
  if (floors?.length === length) {
    for (let i = 0; i < length; i += 1) {
      if (typeof floors[i] === "number" && Number.isFinite(floors[i])) finite.push(i);
    }
  }
  if (finite.length <= limit) return uniformIndices(length, limit);
  if (limit === 2) return [finite[0], finite.at(-1)];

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
        avgY += floors[finite[j]];
      }
      avgX /= nextEnd - end;
      avgY /= nextEnd - end;
    } else {
      avgX = finite.at(-1);
      avgY = floors[avgX];
    }

    let best = finite[start];
    let bestArea = -1;
    for (let j = start; j < end; j += 1) {
      const i = finite[j];
      const area = Math.abs((a - avgX) * (floors[i] - floors[a]) - (a - i) * (avgY - floors[a]));
      if (area > bestArea) {
        best = i;
        bestArea = area;
      }
    }
    if (best !== selected.at(-1)) selected.push(best);
    a = best;
  }
  const lastFinite = finite.at(-1);
  if (selected.at(-1) !== lastFinite) selected.push(lastFinite);
  return selected;
}

function roundBaseEndpoints(length, limit, floors) {
  if (floors?.length === length) {
    let first = -1;
    let last = -1;
    let count = 0;
    for (let i = 0; i < length; i += 1) {
      if (typeof floors[i] === "number" && Number.isFinite(floors[i])) {
        if (first === -1) first = i;
        last = i;
        count += 1;
      }
    }
    if (count > limit && first !== -1) return [first, last];
  }
  return [0, length - 1];
}

// Match _downsample_round_indices in training/run_metrics.py: reserve budget for sparse
// series' first/last valid points (sparser series prioritized deterministically) before LTTB.
function roundIndices(length, limit, roundMetrics, trainChars) {
  if (limit === null || limit < 2 || length <= limit) {
    return Array.from({ length }, (_, i) => i);
  }
  const primary = roundMetrics?.["core/mean_floors"];
  const [baseFirst, baseLast] = roundBaseEndpoints(length, limit, primary);
  const pinned = new Set([baseFirst, baseLast]);
  const pinBudget = limit - pinned.size;

  const columns = [];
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

function pick(values, indices) {
  return indices.map((i) => values[i] ?? null);
}

function sampleColumns(columns, indices) {
  for (const [key, values] of Object.entries(columns ?? {})) {
    columns[key] = pick(values, indices);
  }
}

// Mutate only the freshly decoded response. Evaluation series have independent axes.
export function sampleSeries(payload, limit) {
  if (payload.round_steps?.length > limit) {
    const indices = roundIndices(
      payload.round_steps.length,
      limit,
      payload.round_metrics,
      payload.train_chars,
    );
    payload.round_steps = pick(payload.round_steps, indices);
    if (payload.round_elapsed) payload.round_elapsed = pick(payload.round_elapsed, indices);
    sampleColumns(payload.round_metrics, indices);
    for (const field of Object.values(payload.train_chars ?? {})) sampleColumns(field, indices);
  }
  if (payload.eval_steps?.length > limit) {
    const indices = uniformIndices(payload.eval_steps.length, limit);
    payload.eval_steps = pick(payload.eval_steps, indices);
    sampleColumns(payload.eval_metrics, indices);
  }
  for (const series of Object.values(payload.eval_chars ?? {})) {
    if (series.steps.length > limit) sampleColumns(series, uniformIndices(series.steps.length, limit));
  }
}
