// Keep the query contract in sync with training/dashboard.py, including full exports.
export function parseMaxPoints(raw) {
  if (!raw || !/^[+-]?\d+$/.test(raw.trim())) return 1500;
  const count = Number(raw);
  return count <= 0 ? null : Math.max(100, Math.min(count, 10_000));
}

function uniformIndices(length, limit) {
  const step = (length - 1) / (limit - 1);
  return Array.from({ length: limit }, (_, i) => {
    const x = i * step;
    // Python's round() breaks ties toward the even index.
    return x % 1 === 0.5 ? Math.round(x / 2) * 2 : Math.round(x);
  });
}

// Match _downsample_indices in training/run_metrics.py with Largest-Triangle-Three-Buckets on
// finite mean-floor values, using the original row positions for the x axis.
function roundIndices(length, limit, floors) {
  const finite = [];
  if (floors?.length === length) {
    for (let i = 0; i < length; i += 1) {
      if (Number.isFinite(floors[i])) finite.push(i);
    }
  }
  if (finite.length <= limit) return uniformIndices(length, limit);

  const selected = [finite[0]];
  const width = (finite.length - 2) / (limit - 2);
  for (let b = 0; b < limit - 2; b += 1) {
    const start = Math.floor(b * width) + 1;
    const end = Math.min(Math.floor((b + 1) * width) + 1, finite.length - 1);
    const nextEnd = Math.min(Math.floor((b + 2) * width) + 1, finite.length);
    let avgX = 0;
    let avgY = 0;
    for (let j = end; j < nextEnd; j += 1) {
      avgX += finite[j];
      avgY += floors[finite[j]];
    }
    avgX /= nextEnd - end;
    avgY /= nextEnd - end;

    const a = selected.at(-1);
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
    selected.push(best);
  }
  selected.push(finite.at(-1));
  return selected;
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
    const indices = roundIndices(payload.round_steps.length, limit, payload.round_metrics?.["core/mean_floors"]);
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
