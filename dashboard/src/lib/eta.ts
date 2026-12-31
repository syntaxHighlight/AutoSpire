import type { RunSummary, SeriesPayload } from "../types/api";

export interface EtaForecast {
  seconds: number;
  model: string;
  modelLabel: string;
  error: number | null;
}

interface SegmentPoint {
  r: number;
  t: number;
}

const ETA_MODEL_LABELS: Record<string, string> = {
  linear_global: "全局线性",
  linear_recent: "近期线性",
  log_rate: "对数速率",
  power_law: "幂律拟合",
  damped_trend: "阻尼趋势",
};

function solveLinear3x3(A: number[][], b: number[]): number[] | null {
  const M = A.map((row, i) => [row[0], row[1], row[2], b[i]]);
  for (let col = 0; col < 3; col++) {
    let piv = col;
    for (let r = col + 1; r < 3; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    }
    if (Math.abs(M[piv][col]) < 1e-12) return null;
    if (piv !== col) {
      const tmp = M[col];
      M[col] = M[piv];
      M[piv] = tmp;
    }
    for (let r = col + 1; r < 3; r++) {
      const f = M[r][col] / M[col][col];
      for (let c = col; c < 4; c++) M[r][c] -= f * M[col][c];
    }
  }
  const x = [0, 0, 0];
  for (let i = 2; i >= 0; i--) {
    let s = M[i][3];
    for (let j = i + 1; j < 3; j++) s -= M[i][j] * x[j];
    x[i] = s / M[i][i];
  }
  return x.every(Number.isFinite) ? x : null;
}

function weightedLeastSquares(
  xs: number[],
  ys: number[],
  ws: number[],
  basisFn: (x: number) => number[],
): number[] | null {
  const k = basisFn(xs[0]).length;
  const A = Array.from({ length: k }, () => new Array<number>(k).fill(0));
  const b = new Array<number>(k).fill(0);
  for (let i = 0; i < xs.length; i++) {
    const phi = basisFn(xs[i]);
    const w = ws[i];
    for (let r = 0; r < k; r++) {
      b[r] += w * phi[r] * ys[i];
      for (let c = 0; c < k; c++) A[r][c] += w * phi[r] * phi[c];
    }
  }
  if (k === 2) {
    const det = A[0][0] * A[1][1] - A[0][1] * A[1][0];
    if (Math.abs(det) < 1e-12) return null;
    const x0 = (b[0] * A[1][1] - b[1] * A[0][1]) / det;
    const x1 = (A[0][0] * b[1] - A[1][0] * b[0]) / det;
    return Number.isFinite(x0) && Number.isFinite(x1) ? [x0, x1] : null;
  }
  return solveLinear3x3(A, b);
}

function extractLatestRoundSegment(steps?: number[], elapsed?: (number | null)[]): SegmentPoint[] {
  if (!Array.isArray(steps) || !Array.isArray(elapsed)) return [];
  const len = Math.min(steps.length, elapsed.length);
  let seg: SegmentPoint[] = [];
  for (let i = 0; i < len; i++) {
    const r = steps[i];
    const t = elapsed[i];
    if (typeof r !== "number" || typeof t !== "number" || !Number.isFinite(r) || !Number.isFinite(t)) continue;
    if (seg.length) {
      const prev = seg[seg.length - 1];
      if (r <= prev.r) continue;
      if (t < prev.t) seg = [];
    }
    seg.push({ r, t });
  }
  return seg;
}

function recentRoundRate(seg: SegmentPoint[]): number | null {
  const n = seg.length;
  if (n < 2) return null;
  const span = seg[n - 1].r - seg[0].r;
  const cutR = seg[n - 1].r - Math.max(5, span * 0.25);
  let idx = n - 2;
  while (idx > 0 && seg[idx].r > cutR) idx--;
  const dr = seg[n - 1].r - seg[idx].r;
  const dt = seg[n - 1].t - seg[idx].t;
  return dr > 0 && dt > 0 ? dt / dr : null;
}

const ETA_CANDIDATES: Array<{ name: string; predict: (seg: SegmentPoint[], targetR: number) => number | null }> = [
  {
    name: "linear_global",
    predict(seg, targetR) {
      const rs = seg.map((p) => p.r);
      const ts = seg.map((p) => p.t);
      const ws = seg.map(() => 1);
      const c = weightedLeastSquares(rs, ts, ws, (r) => [1, r]);
      if (!c || c[1] <= 0) return null;
      return c[1] * (targetR - rs[rs.length - 1]);
    },
  },
  {
    name: "linear_recent",
    predict(seg, targetR) {
      const rEnd = seg[seg.length - 1].r;
      const span = Math.max(1, rEnd - seg[0].r);
      const rs = seg.map((p) => p.r);
      const ts = seg.map((p) => p.t);
      const ws = rs.map((r) => Math.exp((-3.0 * (rEnd - r)) / span));
      const c = weightedLeastSquares(rs, ts, ws, (r) => [1, r]);
      if (!c || c[1] <= 0) return null;
      return c[1] * (targetR - rEnd);
    },
  },
  {
    name: "log_rate",
    predict(seg, targetR) {
      const r0 = seg[0].r;
      const rs = seg.map((p) => p.r);
      const ts = seg.map((p) => p.t);
      const rEnd = rs[rs.length - 1];
      const span = Math.max(1, rEnd - r0);
      const ws = rs.map((r) => Math.exp((-1.0 * (rEnd - r)) / span));
      const g = (r: number) => (r + 1) * Math.log(r + 1) - r;
      const c = weightedLeastSquares(rs, ts, ws, (r) => [1, r, g(r)]);
      if (!c) return null;
      const rateNow = c[1] + c[2] * Math.log(rEnd + 1);
      const rateEnd = c[1] + c[2] * Math.log(targetR + 1);
      if (rateNow <= 0 || rateEnd <= 0) return null;
      const dt = c[1] * (targetR - rEnd) + c[2] * (g(targetR) - g(rEnd));
      return Number.isFinite(dt) && dt > 0 ? dt : null;
    },
  },
  {
    name: "power_law",
    predict(seg, targetR) {
      const r0 = Math.max(0, seg[0].r - 1);
      const t0 = Math.max(0, seg[0].t - 1);
      const pts = seg.slice(1).filter((p) => p.r > r0 && p.t > t0);
      if (pts.length < 4) return null;
      const lx = pts.map((p) => Math.log(p.r - r0));
      const ly = pts.map((p) => Math.log(p.t - t0));
      const ws = pts.map((_, i) => 0.3 + 0.7 * (i / pts.length));
      const c = weightedLeastSquares(lx, ly, ws, (x) => [1, x]);
      if (!c || c[1] < 0.3 || c[1] > 2.2) return null;
      const a = Math.exp(c[0]);
      const p = c[1];
      const rEnd = seg[seg.length - 1].r;
      const dt = a * Math.pow(targetR - r0, p) - a * Math.pow(rEnd - r0, p);
      return Number.isFinite(dt) && dt > 0 ? dt : null;
    },
  },
  {
    name: "damped_trend",
    predict(seg, targetR) {
      const rawRates: Array<{ r: number; v: number }> = [];
      for (let i = 1; i < seg.length; i++) {
        const dr = seg[i].r - seg[i - 1].r;
        const dt = seg[i].t - seg[i - 1].t;
        if (dr > 0 && dt > 0) rawRates.push({ r: (seg[i].r + seg[i - 1].r) / 2, v: dt / dr });
      }
      if (rawRates.length < 4) return null;
      const sortedV = rawRates.map((x) => x.v).sort((a, b) => a - b);
      const medV = sortedV[Math.floor(sortedV.length / 2)];
      const loV = medV * 0.35;
      const hiV = medV * 2.5;
      const rates = rawRates.map((x) => ({ r: x.r, v: Math.min(hiV, Math.max(loV, x.v)) }));
      let level = rates[0].v;
      let trend = 0;
      const alpha = 0.35;
      const beta = 0.12;
      const phi = 0.7;
      for (let i = 1; i < rates.length; i++) {
        const stepScale = Math.max(1, rates[i].r - rates[i - 1].r);
        const prevLevel = level;
        const damped = Math.pow(phi, stepScale / 100);
        level = alpha * rates[i].v + (1 - alpha) * (level + trend * stepScale * damped);
        trend = beta * ((level - prevLevel) / stepScale) + (1 - beta) * trend * damped;
      }
      const rem = targetR - seg[seg.length - 1].r;
      if (level <= 0 || rem <= 0) return null;
      const k = -Math.log(phi) / 100;
      const integralTrend = trend * (rem / k - (1 - Math.exp(-k * rem)) / (k * k));
      const pred = level * rem + integralTrend;
      return Number.isFinite(pred) && pred > 0 ? pred : null;
    },
  },
];

export function estimateRemainingTime(
  series: Pick<SeriesPayload, "round_steps" | "round_elapsed"> | null | undefined,
  targetRounds: number | null | undefined,
  latestRound: number | null = null,
): EtaForecast | null {
  if (!series || typeof targetRounds !== "number" || !Number.isFinite(targetRounds) || targetRounds <= 0) return null;
  const seg = extractLatestRoundSegment(series.round_steps, series.round_elapsed);
  if (seg.length < 2) return null;
  const rEnd = seg[seg.length - 1].r;
  const currentR = typeof latestRound === "number" && Number.isFinite(latestRound) ? Math.max(rEnd, latestRound) : rEnd;
  if (targetRounds <= currentR) return null;
  const refRate = recentRoundRate(seg);
  if (!refRate) return null;
  const remFromSeg = targetRounds - rEnd;
  const remFromCurrent = targetRounds - currentR;
  const scaleToCurrent = remFromSeg > 0 ? remFromCurrent / remFromSeg : 1;
  const fallback: EtaForecast = {
    seconds: refRate * remFromCurrent,
    model: "linear_recent",
    modelLabel: ETA_MODEL_LABELS.linear_recent,
    error: null,
  };
  if (seg.length < 8) return fallback;

  const fracs = [0.6, 0.72, 0.84];
  const r0 = seg[0].r;
  const span = rEnd - r0;
  let best: EtaForecast | null = null;
  for (const cand of ETA_CANDIDATES) {
    const fullPred = cand.predict(seg, targetRounds);
    if (fullPred == null || !Number.isFinite(fullPred) || fullPred <= 0) continue;
    const effRate = fullPred / remFromSeg;
    if (effRate < refRate * 0.25 || effRate > refRate * 4.0) continue;
    let errSum = 0;
    let wSum = 0;
    for (let fIdx = 0; fIdx < fracs.length; fIdx++) {
      const cutR = r0 + span * fracs[fIdx];
      const sub = seg.filter((p) => p.r <= cutR);
      if (sub.length < 5) continue;
      const actualDt = seg[seg.length - 1].t - sub[sub.length - 1].t;
      if (actualDt <= 0) continue;
      const predDt = cand.predict(sub, rEnd);
      const w = fIdx + 1;
      if (predDt == null || !Number.isFinite(predDt) || predDt <= 0) {
        errSum += w * 2.0;
      } else {
        errSum += w * (Math.abs(predDt - actualDt) / actualDt);
      }
      wSum += w;
    }
    if (wSum === 0) continue;
    const score = errSum / wSum;
    if (!best || (best.error != null && score < best.error)) {
      best = {
        seconds: fullPred * scaleToCurrent,
        model: cand.name,
        modelLabel: ETA_MODEL_LABELS[cand.name] || cand.name,
        error: score,
      };
    }
  }
  return best || fallback;
}

const etaCache = new Map<string, { series: SeriesPayload; key: string; value: EtaForecast | null }>();

export function getRunEta(run: RunSummary | null | undefined, seriesByRun: Record<string, SeriesPayload>): EtaForecast | null {
  if (!run || !run.active || run.completed || !run.target_rounds) return null;
  const series = seriesByRun[run.id];
  if (!series) return null;
  const steps = series.round_steps;
  const elapsed = series.round_elapsed;
  const n = Array.isArray(steps) && Array.isArray(elapsed) ? Math.min(steps.length, elapsed.length) : 0;
  const key = `${n}|${n ? steps![n - 1] : ""}|${n ? elapsed![n - 1] : ""}|${run.target_rounds}|${run.latest_round ?? ""}`;
  const cached = etaCache.get(run.id);
  if (cached && cached.series === series && cached.key === key) {
    return cached.value;
  }
  const value = estimateRemainingTime(series, run.target_rounds, run.latest_round);
  etaCache.set(run.id, { series, key, value });
  return value;
}
