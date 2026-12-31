const RUN_COLOR_VARS = [
  '--c-run-0', '--c-run-1', '--c-run-2', '--c-run-3',
  '--c-run-4', '--c-run-5', '--c-run-6', '--c-run-7',
];
const CHAR_COLOR_VARS = {
  '铁甲战士': '--c-char-ironclad',
  '静默猎手': '--c-char-silent',
  '故障机器人': '--c-char-defect',
  '储君': '--c-char-regent',
  '亡灵契约师': '--c-char-necrobinder',
  '愚者': '--c-char-fool',
};
function localizeToken(v) {
  if (typeof v !== 'string') return v;
  if (Object.prototype.hasOwnProperty.call(CHARACTER_LABELS, v)) return CHARACTER_LABELS[v];
  if (Object.prototype.hasOwnProperty.call(CONFIG_VALUE_LABELS, v)) return CONFIG_VALUE_LABELS[v];
  return v;
}
const CHAR_ORDER = Object.keys(CHAR_COLOR_VARS);
const _colorCache = new Map();

function resolveCssColor(varOrColor) {
  if (_colorCache.has(varOrColor)) return _colorCache.get(varOrColor);
  const key = varOrColor.replace(/^var\((.+)\)$/, '$1');
  const resolved = key.startsWith('--')
    ? getComputedStyle(document.documentElement).getPropertyValue(key).trim()
    : key;
  _colorCache.set(varOrColor, resolved);
  return resolved;
}

function sortedChars(bag) {
  return CHAR_ORDER.filter(c => bag[c]).concat(Object.keys(bag).filter(c => !CHAR_ORDER.includes(c)));
}

const RUN_COLORS = RUN_COLOR_VARS.map(v => `var(${v})`);
const CHAR_COLORS = Object.fromEntries(Object.entries(CHAR_COLOR_VARS).map(([k, v]) => [k, `var(${v})`]));

const ICON_SUN = '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>';
const ICON_MOON = '<svg viewBox="0 0 24 24"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>';
const ICON_THEME_AUTO = '<svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8 20h8M12 16v4"/></svg>';
const ICON_LOCK = '<svg class="svg-ico" style="width:16px;height:16px;color:var(--muted)" viewBox="0 0 24 24"><rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>';

let CHARACTER_LABELS = {};
let PHASE_LABELS = {};
let MODEL_META_LABELS = {};
let MODEL_META_HIDDEN = new Set();
let MODEL_ATTR_LABELS = {};
let MODEL_ATTR_HIDDEN = new Set();
let MODEL_PORT_LABELS = {};
let MODEL_NODE_LABELS = {};
let MODEL_TYPE_LABELS = {};

function resolveEffectiveTheme(mode) {
  if (mode === 'light') return 'light';
  if (mode === 'dark') return 'dark';
  const prefersLight = Boolean(window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches);
  return prefersLight ? 'light' : 'dark';
}

function syncThemeIcon() {
  const mode = state.themeMode || 'auto';
  const btn = document.getElementById('themeBtn');
  if (btn) {
    btn.innerHTML = mode === 'auto' ? ICON_THEME_AUTO : (mode === 'light' ? ICON_SUN : ICON_MOON);
    const titleMap = {
      auto: '主题：跟随系统（点击切换深色 · T）',
      dark: '主题：深色（点击切换浅色 · T）',
      light: '主题：浅色（点击切换跟随系统 · T）',
    };
    btn.title = titleMap[mode] || '切换主题 (T)';
    btn.setAttribute('aria-label', btn.title);
  }
}

function applyTheme(mode, { persist = true, rerender = true } = {}) {
  const normalized = (mode === 'light' || mode === 'dark' || mode === 'auto') ? mode : 'auto';
  state.themeMode = normalized;
  const effective = resolveEffectiveTheme(normalized);
  document.documentElement.setAttribute('data-theme', effective);
  if (persist) localStorage.setItem('autospire.theme', normalized);
  _colorCache.clear();
  syncThemeIcon();
  if (rerender && state.charts && state.charts.size) renderCharts();
}

function lttbIndices(xs, ys, maxPoints) {
  const n = xs.length;
  if (!maxPoints || maxPoints < 2 || n <= maxPoints) {
    return Array.from({ length: n }, (_, i) => i);
  }
  const finite = [];
  for (let i = 0; i < n; i++) {
    if (ys[i] != null && Number.isFinite(ys[i])) finite.push(i);
  }
  if (finite.length <= maxPoints) {
    return Array.from({ length: n }, (_, i) => i);
  }
  const out = [finite[0]];
  const bucketSize = (finite.length - 2) / (maxPoints - 2);
  let aIdx = finite[0];
  for (let b = 0; b < maxPoints - 2; b++) {
    const start = Math.floor(b * bucketSize) + 1;
    const end = Math.min(Math.floor((b + 1) * bucketSize) + 1, finite.length - 1);
    const nStart = end;
    const nEnd = Math.min(Math.floor((b + 2) * bucketSize) + 1, finite.length);
    let avgX = 0, avgY = 0;
    const count = Math.max(1, nEnd - nStart);
    for (let k = nStart; k < nEnd; k++) {
      avgX += xs[finite[k]];
      avgY += ys[finite[k]];
    }
    avgX /= count;
    avgY /= count;
    const ax = xs[aIdx], ay = ys[aIdx];
    let bestArea = -1, bestIdx = finite[start];
    for (let k = start; k < end; k++) {
      const i = finite[k];
      const area = Math.abs((ax - avgX) * (ys[i] - ay) - (ax - xs[i]) * (avgY - ay));
      if (area > bestArea) { bestArea = area; bestIdx = i; }
    }
    if (bestIdx !== out[out.length - 1]) out.push(bestIdx);
    aIdx = bestIdx;
  }
  const last = finite[finite.length - 1];
  if (out[out.length - 1] !== last) out.push(last);
  return out;
}

let TABS = [{ id: 'overview', label: '总览', group: 'progress' }];
let CHARTS = [];
let CHART_GROUPS = {};
let FORMAT_RULES = [];
let CONFIG_LABELS = {};
let CONFIG_VALUE_LABELS = {};
let CONFIG_HIDDEN = new Set();
let CONFIG_GROUPS = [];
let CONFIG_LAYOUT = [];
let CONFIG_SIDEBAR_EXCLUDE = new Set();
let METRIC_LABELS = {};

function applyDashboardConfig(cfg) {
  if (!cfg || typeof cfg !== 'object') return;
  if (Array.isArray(cfg.tabs) && cfg.tabs.length) TABS = cfg.tabs;
  CHART_GROUPS = (cfg.chart_groups && typeof cfg.chart_groups === 'object') ? cfg.chart_groups : {};
  const charts = Array.isArray(cfg.charts) ? cfg.charts.slice() : [];
  for (const [tab, field, title, fmt = 'num4', overview = false, group = null] of (cfg.credit_charts || [])) {
    charts.push({ id: tab + '_' + field, kind: 'credit', tab, field, title, fmt, overview, ...(group ? { group } : {}) });
  }
  CHARTS = charts;
  FORMAT_RULES = Array.isArray(cfg.format_rules) ? cfg.format_rules : [];
  CHARACTER_LABELS = cfg.character_labels || {};
  PHASE_LABELS = cfg.phase_labels || {};
  CONFIG_LABELS = cfg.config_labels || {};
  CONFIG_VALUE_LABELS = cfg.config_value_labels || {};
  CONFIG_HIDDEN = new Set(Array.isArray(cfg.config_hidden) ? cfg.config_hidden : []);
  CONFIG_GROUPS = Array.isArray(cfg.config_groups) ? cfg.config_groups : [];
  CONFIG_LAYOUT = Array.isArray(cfg.config_layout) ? cfg.config_layout : [];
  CONFIG_SIDEBAR_EXCLUDE = new Set(Array.isArray(cfg.config_sidebar_exclude) ? cfg.config_sidebar_exclude : []);
  METRIC_LABELS = cfg.metric_labels || {};
  const mp = cfg.model_preview || {};
  MODEL_META_LABELS = mp.meta_labels || {};
  MODEL_META_HIDDEN = new Set(Array.isArray(mp.meta_hidden) ? mp.meta_hidden : []);
  MODEL_ATTR_LABELS = mp.attr_labels || {};
  MODEL_ATTR_HIDDEN = new Set(Array.isArray(mp.attr_hidden) ? mp.attr_hidden : []);
  MODEL_PORT_LABELS = mp.port_labels || {};
  MODEL_NODE_LABELS = mp.node_labels || {};
  MODEL_TYPE_LABELS = mp.type_labels || {};
}

async function loadDashboardConfig() {
  try {
    const res = await fetch('/dashboard-config.json', { cache: 'no-store' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    applyDashboardConfig(await res.json());
  } catch (err) {
    console.error('Failed to load dashboard-config.json:', err);
    const statusEl = document.getElementById('statusText');
    if (statusEl) statusEl.textContent = '配置加载失败';
  }
}

function normalizeCols(raw) {
  if (raw === 'auto' || raw === '0' || raw === 0 || raw == null || raw === '') return 'auto';
  const n = parseInt(String(raw), 10);
  if (!Number.isFinite(n) || n < 1) return 'auto';
  return String(Math.min(6, n));
}

function formatColsLabel(cols) {
  const norm = normalizeCols(cols);
  return norm === 'auto' ? '自动' : `${norm} 列`;
}

const state = {
  runs: [],
  selected: [],
  seriesByRun: {},
  tab: 'overview',
  sideTab: 'cfg',
  smoothing: 0.60,
  rawTraceMax: (() => {
    const saved = parseInt(localStorage.getItem('autospire.rawTraceMax') ?? '2', 10);
    return Number.isFinite(saved) ? Math.max(0, Math.min(9, saved)) : 2;
  })(),
  search: '',
  cols: normalizeCols(localStorage.getItem('autospire.cols')),
  chartHeight: parseInt(localStorage.getItem('autospire.chartHeight') || '250', 10),
  themeMode: (() => {
    const saved = localStorage.getItem('autospire.theme');
    return (saved === 'light' || saved === 'dark' || saved === 'auto') ? saved : 'auto';
  })(),
  xScale: localStorage.getItem('autospire.xScale') === 'log' ? 'log' : 'linear',
  yScale: localStorage.getItem('autospire.yScale') === 'log' ? 'log' : 'linear',
  collapsedGroups: (() => {
    try {
      const raw = JSON.parse(localStorage.getItem('autospire.collapsedGroups') || '[]');
      return new Set(Array.isArray(raw) ? raw.filter(x => typeof x === 'string') : []);
    } catch (_) {
      return new Set();
    }
  })(),
  pollMs: 5000,
  pollTimer: null,
  charts: new Map(),
  zoomRange: null,
  refreshing: false,
  seriesSeq: 0,
  seriesCache: new Map(),
  inflightSeriesStamp: '',
  seriesAbortCtrl: null,
  lastSeriesStamp: '',
  lastSidebarSig: '',
  lastCfgSig: '',
  lastKpiHtml: '',
  lastBenchHtml: '',
  lastEvalHtml: '',
  connectedChartIds: '',
};

function getChartInstances() {
  return Array.from(state.charts.values(), entry => entry.chart);
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function fmtVal(v, kind) {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  switch (kind) {
    case 'pct': return (v * 100).toFixed(1) + '%';
    case 'int': return String(Math.round(v));
    case 'num1': return v.toFixed(1);
    case 'num3': return v.toFixed(3);
    case 'num4': return v.toFixed(4);
    case 'gib': return v.toFixed(2) + ' GiB';
    case 'bytes': return fmtBytes(v);
    case 'sec': return v.toFixed(2) + 's';
    case 'sci': return v === 0 ? '0' : v.toExponential(2);
    default: return v.toFixed(2);
  }
}

function fmtDuration(sec) {
  if (!Number.isFinite(sec) || sec <= 0) return '—';
  if (sec < 60) return '<1m';
  const d = Math.floor(sec / 86400);
  const h = Math.floor((sec % 86400) / 3600);
  const m = Math.floor((sec % 3600) / 60);
  if (d > 0) return `${d}d ${h}h`;
  return h > 0 ? `${h}h ${m}m` : `${m}m`;
}

const ETA_MODEL_LABELS = {
  linear_global: '全局线性',
  linear_recent: '近期线性',
  log_rate: '对数速率',
  power_law: '幂律拟合',
  damped_trend: '阻尼趋势',
};

function _solveLinear3x3(A, b) {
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

function _weightedLeastSquares(xs, ys, ws, basisFn) {
  const k = basisFn(xs[0]).length;
  const A = Array.from({ length: k }, () => new Array(k).fill(0));
  const b = new Array(k).fill(0);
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
  return _solveLinear3x3(A, b);
}

function _extractLatestRoundSegment(steps, elapsed) {
  if (!Array.isArray(steps) || !Array.isArray(elapsed)) return [];
  const len = Math.min(steps.length, elapsed.length);
  let seg = [];
  for (let i = 0; i < len; i++) {
    const r = steps[i];
    const t = elapsed[i];
    if (!Number.isFinite(r) || !Number.isFinite(t)) continue;
    if (seg.length) {
      const prev = seg[seg.length - 1];
      if (r <= prev.r) continue;
      // Process timer resets after pause/resume; keep the latest contiguous segment.
      if (t < prev.t) seg = [];
    }
    seg.push({ r, t });
  }
  return seg;
}

function _recentRoundRate(seg) {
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

const _ETA_CANDIDATES = [
  {
    name: 'linear_global',
    predict(seg, targetR) {
      const rs = seg.map(p => p.r);
      const ts = seg.map(p => p.t);
      const ws = seg.map(() => 1);
      const c = _weightedLeastSquares(rs, ts, ws, r => [1, r]);
      if (!c || c[1] <= 0) return null;
      return c[1] * (targetR - rs[rs.length - 1]);
    },
  },
  {
    name: 'linear_recent',
    predict(seg, targetR) {
      const rEnd = seg[seg.length - 1].r;
      const span = Math.max(1, rEnd - seg[0].r);
      const rs = seg.map(p => p.r);
      const ts = seg.map(p => p.t);
      const ws = rs.map(r => Math.exp(-3.0 * (rEnd - r) / span));
      const c = _weightedLeastSquares(rs, ts, ws, r => [1, r]);
      if (!c || c[1] <= 0) return null;
      return c[1] * (targetR - rEnd);
    },
  },
  {
    // t'(r) = a + b*ln(r+1): closed-form concave/asymptotic rate curve for RL/DL ramp-up.
    name: 'log_rate',
    predict(seg, targetR) {
      const r0 = seg[0].r;
      const rs = seg.map(p => p.r);
      const ts = seg.map(p => p.t);
      const rEnd = rs[rs.length - 1];
      const span = Math.max(1, rEnd - r0);
      const ws = rs.map(r => Math.exp(-1.0 * (rEnd - r) / span));
      const g = r => (r + 1) * Math.log(r + 1) - r;
      const c = _weightedLeastSquares(rs, ts, ws, r => [1, r, g(r)]);
      if (!c) return null;
      const rateNow = c[1] + c[2] * Math.log(rEnd + 1);
      const rateEnd = c[1] + c[2] * Math.log(targetR + 1);
      if (rateNow <= 0 || rateEnd <= 0) return null;
      const dt = c[1] * (targetR - rEnd) + c[2] * (g(targetR) - g(rEnd));
      return Number.isFinite(dt) && dt > 0 ? dt : null;
    },
  },
  {
    // t(r) - t0 = a * (r - r0)^p: captures sublinear, linear, and superlinear scaling.
    name: 'power_law',
    predict(seg, targetR) {
      const r0 = Math.max(0, seg[0].r - 1);
      const t0 = Math.max(0, seg[0].t - 1);
      const pts = seg.slice(1).filter(p => p.r > r0 && p.t > t0);
      if (pts.length < 4) return null;
      const lx = pts.map(p => Math.log(p.r - r0));
      const ly = pts.map(p => Math.log(p.t - t0));
      const ws = pts.map((_, i) => 0.3 + 0.7 * (i / pts.length));
      const c = _weightedLeastSquares(lx, ly, ws, x => [1, x]);
      if (!c || c[1] < 0.3 || c[1] > 2.2) return null;
      const a = Math.exp(c[0]);
      const p = c[1];
      const rEnd = seg[seg.length - 1].r;
      const predNow = a * Math.pow(rEnd - r0, p);
      const predTarget = a * Math.pow(targetR - r0, p);
      const dt = predTarget - predNow;
      return Number.isFinite(dt) && dt > 0 ? dt : null;
    },
  },
  {
    // Holt damped local linear trend on robust interval rates: tracks regime drift while damping long-horizon blowup.
    name: 'damped_trend',
    predict(seg, targetR) {
      const rawRates = [];
      for (let i = 1; i < seg.length; i++) {
        const dr = seg[i].r - seg[i - 1].r;
        const dt = seg[i].t - seg[i - 1].t;
        if (dr > 0 && dt > 0) rawRates.push({ r: (seg[i].r + seg[i - 1].r) / 2, v: dt / dr });
      }
      if (rawRates.length < 4) return null;
      const sortedV = rawRates.map(x => x.v).sort((a, b) => a - b);
      const medV = sortedV[Math.floor(sortedV.length / 2)];
      const loV = medV * 0.35;
      const hiV = medV * 2.5;
      const rates = rawRates.map(x => ({ r: x.r, v: Math.min(hiV, Math.max(loV, x.v)) }));
      let level = rates[0].v;
      let trend = 0;
      const alpha = 0.35;
      const beta = 0.12;
      const phi = 0.70;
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

/**
 * Domain-agnostic remaining-time forecast using strictly (round_steps, round_elapsed)
 * and targetRounds. Compares multiple candidate curves via rolling-origin backtesting
 * on the latest contiguous segment and selects the lowest out-of-sample error model.
 */
function estimateRemainingTime(series, targetRounds, latestRound = null) {
  if (!series || !Number.isFinite(targetRounds) || targetRounds <= 0) return null;
  const seg = _extractLatestRoundSegment(series.round_steps, series.round_elapsed);
  if (seg.length < 2) return null;
  const rEnd = seg[seg.length - 1].r;
  const currentR = Number.isFinite(latestRound) ? Math.max(rEnd, latestRound) : rEnd;
  if (targetRounds <= currentR) return null;
  const refRate = _recentRoundRate(seg);
  if (!refRate) return null;
  const remFromSeg = targetRounds - rEnd;
  const remFromCurrent = targetRounds - currentR;
  const scaleToCurrent = remFromSeg > 0 ? (remFromCurrent / remFromSeg) : 1;
  const fallback = {
    seconds: refRate * remFromCurrent,
    model: 'linear_recent',
    modelLabel: ETA_MODEL_LABELS.linear_recent,
    error: null,
  };
  if (seg.length < 8) return fallback;

  const fracs = [0.60, 0.72, 0.84];
  const r0 = seg[0].r;
  const span = rEnd - r0;
  let best = null;
  for (const cand of _ETA_CANDIDATES) {
    const fullPred = cand.predict(seg, targetRounds);
    if (fullPred == null || !Number.isFinite(fullPred) || fullPred <= 0) continue;
    const effRate = fullPred / remFromSeg;
    if (effRate < refRate * 0.25 || effRate > refRate * 4.0) continue;
    let errSum = 0;
    let wSum = 0;
    for (let fIdx = 0; fIdx < fracs.length; fIdx++) {
      const cutR = r0 + span * fracs[fIdx];
      const sub = seg.filter(p => p.r <= cutR);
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
    if (!best || score < best.error) {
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

const _etaCache = new Map();

function getRunEta(run) {
  if (!run || !run.active || run.completed || !run.target_rounds) return null;
  const series = state.seriesByRun[run.id];
  if (!series) return null;
  const steps = series.round_steps;
  const elapsed = series.round_elapsed;
  const n = Array.isArray(steps) && Array.isArray(elapsed) ? Math.min(steps.length, elapsed.length) : 0;
  const key = `${n}|${n ? steps[n - 1] : ''}|${n ? elapsed[n - 1] : ''}|${run.target_rounds}|${run.latest_round ?? ''}`;
  const cached = _etaCache.get(run.id);
  if (cached && cached.series === series && cached.key === key) {
    return cached.value;
  }
  const value = estimateRemainingTime(series, run.target_rounds, run.latest_round);
  _etaCache.set(run.id, { series, key, value });
  return value;
}

function fmtEtaClock(seconds) {
  if (!Number.isFinite(seconds) || seconds <= 0) return '';
  const d = new Date(Date.now() + seconds * 1000);
  if (Number.isNaN(d.getTime())) return '';
  const pad = n => String(n).padStart(2, '0');
  const now = new Date();
  const sameDay = d.getFullYear() === now.getFullYear() && d.getMonth() === now.getMonth() && d.getDate() === now.getDate();
  return sameDay
    ? `${pad(d.getHours())}:${pad(d.getMinutes())}`
    : `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function ema(values, alpha) {
  if (!alpha || alpha <= 0) return values.slice();
  const out = new Array(values.length);
  let last = null;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v === null || v === undefined || !Number.isFinite(v)) {
      out[i] = null;
      continue;
    }
    last = last === null ? v : alpha * last + (1 - alpha) * v;
    out[i] = last;
  }
  return out;
}

function runColor(runId) {
  const s = String(runId ?? '');
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return RUN_COLORS[(h >>> 0) % RUN_COLORS.length];
}

function fmtParams(n) {
  if (n == null || !Number.isFinite(Number(n))) return '';
  const v = Number(n);
  if (v >= 1e6) return (v / 1e6).toFixed(1) + 'M';
  if (v >= 1e3) return (v / 1e3).toFixed(0) + 'K';
  return String(Math.round(v));
}

function formatModelScale(c) {
  if (!c) return { spec: '', active: '', total: '', params: '', short: '', detail: '' };
  const spec = c.model_spec || '';
  const active = c.active_parameter_count != null ? fmtParams(c.active_parameter_count) : '';
  const total = c.parameter_count != null ? fmtParams(c.parameter_count) : '';
  const params = active && total ? `${active} / ${total}` : (total || active);
  const compactSpec = spec ? spec.replace(/·H\d+$/, '') : '';
  const shortParts = [];
  if (compactSpec) shortParts.push(compactSpec);
  if (active || total) shortParts.push(active || total);
  const short = shortParts.join(' · ');
  const detailParts = [];
  if (spec) detailParts.push(spec);
  if (c.model_moe_layers != null) detailParts.push(`角色 MoE ${c.model_moe_layers} 层`);
  if (c.model_scene_moe_layers != null) detailParts.push(`场景 MoE ${c.model_scene_moe_layers} 层`);
  if (c.model_critic_layers != null) detailParts.push(`Critic ${c.model_critic_layers} 层`);
  return { spec, active, total, params, short, detail: detailParts.join(' · ') };
}

function formatConfigValue(v) {
  if (v === undefined || v === null) return '—';
  if (Array.isArray(v)) return v.map(localizeToken).join('、');
  if (typeof v === 'object') {
    return Object.entries(v)
      .map(([k, val]) => `${CONFIG_LABELS[k] || localizeToken(k)} ${formatConfigValue(val)}`)
      .join(' / ');
  }
  if (typeof v === 'boolean') return v ? '是' : '否';
  return String(localizeToken(v));
}

function fmtBytes(n) {
  if (typeof n !== 'number' || !Number.isFinite(n) || n < 0) return '—';
  if (n < 1024) return n + ' B';
  if (n < 1024 * 1024) return (n / 1024).toFixed(1) + ' KB';
  if (n < 1024 * 1024 * 1024) return (n / (1024 * 1024)).toFixed(1) + ' MB';
  return (n / (1024 * 1024 * 1024)).toFixed(2) + ' GB';
}

function formatIsoTime(ts) {
  if (!ts) return '';
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return String(ts);
  const pad = n => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}
