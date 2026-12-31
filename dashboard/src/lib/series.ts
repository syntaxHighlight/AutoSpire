import type { RunSummary, SeriesPayload } from "../types/api";
import type { ChartSpec, NormalizedDashboardConfig, TabSpec } from "../types/config";
import { CHAR_COLORS, RUN_COLORS, runColor, sortedChars } from "./colors";

export interface ChartSeriesItem {
  label: string;
  xs: number[];
  ys: (number | null)[];
  color: string;
  points?: boolean;
  stack?: string;
}

export interface ActiveChartItem {
  spec: ChartSpec;
  series: ChartSeriesItem[];
}

export interface ChartGroupBucket {
  id: string;
  label: string;
  key: string;
  items: ActiveChartItem[];
}

export function ema(values: (number | null)[], alpha: number): (number | null)[] {
  if (!alpha || alpha <= 0) return values.slice();
  const out = new Array<number | null>(values.length);
  let last: number | null = null;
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

export function lttbIndices(xs: number[], ys: (number | null)[], maxPoints: number): number[] {
  const n = xs.length;
  if (!maxPoints || maxPoints < 2 || n <= maxPoints) {
    return Array.from({ length: n }, (_, i) => i);
  }
  const finite: number[] = [];
  for (let i = 0; i < n; i++) {
    const y = ys[i];
    if (y != null && Number.isFinite(y)) finite.push(i);
  }
  if (finite.length <= maxPoints) {
    return Array.from({ length: n }, (_, i) => i);
  }
  const out: number[] = [finite[0]];
  const bucketSize = (finite.length - 2) / (maxPoints - 2);
  let aIdx = finite[0];
  for (let b = 0; b < maxPoints - 2; b++) {
    const start = Math.floor(b * bucketSize) + 1;
    const end = Math.min(Math.floor((b + 1) * bucketSize) + 1, finite.length - 1);
    const nStart = end;
    const nEnd = Math.min(Math.floor((b + 2) * bucketSize) + 1, finite.length);
    let avgX = 0;
    let avgY = 0;
    const count = Math.max(1, nEnd - nStart);
    for (let k = nStart; k < nEnd; k++) {
      avgX += xs[finite[k]];
      avgY += ys[finite[k]] as number;
    }
    avgX /= count;
    avgY /= count;
    const ax = xs[aIdx];
    const ay = ys[aIdx] as number;
    let bestArea = -1;
    let bestIdx = finite[start];
    for (let k = start; k < end; k++) {
      const i = finite[k];
      const area = Math.abs((ax - avgX) * ((ys[i] as number) - ay) - (ax - xs[i]) * (avgY - ay));
      if (area > bestArea) {
        bestArea = area;
        bestIdx = i;
      }
    }
    if (bestIdx !== out[out.length - 1]) out.push(bestIdx);
    aIdx = bestIdx;
  }
  const last = finite[finite.length - 1];
  if (out[out.length - 1] !== last) out.push(last);
  return out;
}

export function buildChartSeries(
  spec: ChartSpec,
  seriesSource: Record<string, SeriesPayload>,
  runIds: string[],
  cfg: NormalizedDashboardConfig,
): ChartSeriesItem[] {
  const series: ChartSeriesItem[] = [];
  const multiRun = runIds.length > 1;
  for (const runId of runIds) {
    const data = seriesSource[runId];
    if (!data) continue;
    const baseColor = runColor(runId);
    if (spec.kind === "credit" && spec.field) {
      const buckets = Array.isArray(spec.buckets) && spec.buckets.length ? spec.buckets : ["combat", "between_combat"];
      const phases = cfg.phaseLabels[spec.tab] || cfg.phaseLabels.default || {};
      for (const bucket of buckets) {
        const ys = data.round_metrics?.[`${spec.kind}/${bucket}/${spec.field}`];
        if (!ys || !ys.some((v) => typeof v === "number" && Number.isFinite(v))) continue;
        const name = phases[bucket] ?? bucket;
        series.push({
          label: multiRun ? `${name} · ${runId}` : name,
          xs: data.round_steps ?? [],
          ys,
          points: true,
          color: RUN_COLORS[series.length % RUN_COLORS.length],
        });
      }
    } else if (spec.kind === "eval_stack" || spec.kind === "round_stack") {
      if (runId !== runIds[0]) continue;
      const isEval = spec.kind === "eval_stack";
      const xs = isEval ? (data.eval_steps || []) : (data.round_steps || []);
      if (!xs.length) continue;
      const metricBag = isEval ? (data.eval_metrics || {}) : (data.round_metrics || {});
      const items = Array.isArray(spec.stack_items) ? spec.stack_items : [];
      const hasDirect = items.length > 0 && items.some(
        (it) => Array.isArray(metricBag[it.key]) && metricBag[it.key].some((v) => typeof v === "number" && Number.isFinite(v)),
      );
      if (hasDirect) {
        for (const it of items) {
          const ys = metricBag[it.key];
          if (!Array.isArray(ys)) continue;
          series.push({
            label: multiRun ? `${it.label} · ${runId}` : it.label,
            xs,
            ys,
            color: it.color || baseColor,
            stack: "outcome",
          });
        }
      }
    } else if (spec.kind === "round" && spec.key) {
      const ys = data.round_metrics?.[spec.key];
      if (!ys || !ys.some((v) => v !== null)) continue;
      series.push({ label: multiRun ? runId : spec.title, xs: data.round_steps ?? [], ys, color: baseColor });
    } else if (spec.kind === "eval" && spec.key) {
      const ys = data.eval_metrics?.[spec.key];
      if (!ys || !ys.some((v) => v !== null)) continue;
      series.push({ label: multiRun ? runId : spec.title, xs: data.eval_steps ?? [], ys, color: baseColor, points: true });
    } else if ((spec.kind === "train_char" || spec.kind === "eval_char") && spec.field) {
      const isEval = spec.kind === "eval_char";
      if (isEval) {
        const bag = data.eval_chars || {};
        for (const ch of sortedChars(bag)) {
          const ys = bag[ch]?.[spec.field];
          if (!ys || !ys.some((v) => v !== null)) continue;
          series.push({
            label: multiRun ? `${ch} · ${runId}` : ch,
            xs: bag[ch].steps,
            ys,
            color: multiRun ? baseColor : (Object.hasOwn(CHAR_COLORS, ch) ? CHAR_COLORS[ch] : baseColor),
            points: true,
          });
        }
      } else {
        const bag = data.train_chars?.[spec.field] || {};
        for (const ch of sortedChars(bag)) {
          const ys = bag[ch];
          if (!ys || !ys.some((v) => v !== null)) continue;
          series.push({
            label: multiRun ? `${ch} · ${runId}` : ch,
            xs: data.round_steps ?? [],
            ys,
            color: multiRun ? baseColor : (Object.hasOwn(CHAR_COLORS, ch) ? CHAR_COLORS[ch] : baseColor),
          });
        }
      }
    }
  }
  return series;
}

export function inferAutoChartGroup(tab: string, key: string): string {
  const low = String(key || "").toLowerCase();
  if (tab === "opt") {
    if (low.includes("bootstrap")) return "bootstrap";
    if (low.includes("grad")) return "grad";
    if (low.includes("lr") || low.includes("learning_rate")) return "lr";
    return "policy";
  }
  if (tab === "critic") {
    if (low.includes("decision") || low.includes("batch") || low.includes("learning_rate")) return "schedule";
    return "overall";
  }
  if (tab === "signal") {
    if (low.includes("entropy") || low.includes("prob")) return "entropy";
    if (low.includes("decision") || low.includes("count")) return "volume";
    return "advantage";
  }
  if (tab === "sys") {
    if (low.includes("seconds") || low.endsWith("_s") || low.includes("throughput")) return "perf";
    if (low.includes("gpu") || low.includes("memory") || low.includes("power") || low.includes("clock") || low.includes("temp") || low.includes("fan")) return "gpu";
    return "cpu_batch";
  }
  return "other";
}

export function resolveChartGroupId(tabId: string, spec: ChartSpec): string {
  if (tabId === "overview") return spec.overview_group || spec.group || "other";
  return spec.group || "other";
}

export function getChartGroupLabel(tabId: string, groupId: string, cfg: NormalizedDashboardConfig): string {
  const defs = Array.isArray(cfg.chartGroups[tabId]) ? cfg.chartGroups[tabId] : [];
  const found = defs.find((g) => g.id === groupId);
  if (found?.label) return found.label;
  if (groupId === "other") return "其他指标";
  return groupId;
}

export function groupChartsForTab(
  tabId: string,
  activeItems: ActiveChartItem[],
  cfg: NormalizedDashboardConfig,
): { grouped: boolean; groups: ChartGroupBucket[] } {
  const defs = Array.isArray(cfg.chartGroups[tabId]) ? cfg.chartGroups[tabId] : [];
  if (!defs.length || activeItems.length <= 1) {
    return {
      grouped: false,
      groups: activeItems.length ? [{ id: "all", label: "", key: `${tabId}:all`, items: activeItems }] : [],
    };
  }
  const buckets = new Map<string, ChartGroupBucket>();
  for (const def of defs) {
    buckets.set(def.id, { id: def.id, label: def.label || def.id, key: `${tabId}:${def.id}`, items: [] });
  }
  for (const item of activeItems) {
    const gid = resolveChartGroupId(tabId, item.spec);
    if (!buckets.has(gid)) {
      buckets.set(gid, { id: gid, label: getChartGroupLabel(tabId, gid, cfg), key: `${tabId}:${gid}`, items: [] });
    }
    buckets.get(gid)!.items.push(item);
  }
  const groups = Array.from(buckets.values()).filter((g) => g.items.length > 0);
  return { grouped: groups.length >= 2, groups };
}

export function getEffectiveCharts(
  cfg: NormalizedDashboardConfig,
  selected: string[],
  seriesByRun: Record<string, SeriesPayload>,
): ChartSpec[] {
  const knownRoundKeys = new Set<string>();
  const knownCreditKeys = new Set<string>();
  for (const c of cfg.charts) {
    if (c.kind === "round" && c.key) knownRoundKeys.add(c.key);
    if (c.kind === "round_stack" && Array.isArray(c.stack_items)) {
      for (const it of c.stack_items) {
        if (it?.key) knownRoundKeys.add(it.key);
      }
    }
    if (Array.isArray(c.subsumed_keys)) {
      for (const k of c.subsumed_keys) knownRoundKeys.add(k);
    }
    if (c.kind === "credit" && c.field) {
      const buckets = Array.isArray(c.buckets) && c.buckets.length ? c.buckets : ["combat", "between_combat"];
      for (const b of buckets) knownCreditKeys.add(`credit/${b}/${c.field}`);
    }
  }
  const extraKeys = new Set<string>();
  for (const runId of selected) {
    const data = seriesByRun[runId];
    if (!data?.round_metrics) continue;
    for (const [key, ys] of Object.entries(data.round_metrics)) {
      if (knownRoundKeys.has(key) || knownCreditKeys.has(key)) continue;
      if (Array.isArray(ys) && ys.some((v) => typeof v === "number" && Number.isFinite(v))) {
        extraKeys.add(key);
      }
    }
  }
  if (!extraKeys.size) return cfg.charts;
  const validTabs = new Set(
    cfg.tabs.map((t) => t.id).filter((id) => !["overview", "eval", "chars", "changelog", "model"].includes(id)),
  );
  const extras = Array.from(extraKeys).sort().map((key): ChartSpec => {
    const slash = key.indexOf("/");
    const prefix = slash > 0 ? key.slice(0, slash) : "";
    const suffix = slash > 0 ? key.slice(slash + 1) : key;
    const tab = validTabs.has(prefix) ? prefix : "sys";
    const title = cfg.metricLabels[key] || cfg.metricLabels[suffix] || suffix;
    const spec: ChartSpec = {
      id: `auto:${key}`,
      tab,
      group: inferAutoChartGroup(tab, key),
      title,
      kind: "round",
      key,
      fmt: "num4",
    };
    for (const rule of cfg.formatRules) {
      const matched = (rule.match_contains && suffix.includes(rule.match_contains))
        || (rule.match_suffix && suffix.endsWith(rule.match_suffix));
      if (matched) {
        if (rule.fmt) spec.fmt = rule.fmt;
        if (typeof rule.smoothable === "boolean") spec.smoothable = rule.smoothable;
        if (typeof rule.y_min === "number") spec.y_min = rule.y_min;
        if (typeof rule.y_max === "number") spec.y_max = rule.y_max;
        if (Array.isArray(rule.y_bounds)) spec.y_bounds = rule.y_bounds;
        break;
      }
    }
    return spec;
  });
  return cfg.charts.concat(extras);
}

export function isBootstrapOnlyRunMeta(run: RunSummary | null | undefined): boolean {
  if (!run) return false;
  const hasBootstrapKpi = run.kpi?.bootstrap_policy_kl != null;
  const hasRlKpi = run.kpi?.mean_floors != null || run.kpi?.win_rate != null;
  const hasEval = Boolean(
    (run.eval_count && run.eval_count > 0)
    || (run.latest_eval_by_char && Object.keys(run.latest_eval_by_char).length),
  );
  return hasBootstrapKpi && !hasRlKpi && !hasEval;
}

export function isBenchmarkRun(run: RunSummary | null | undefined): boolean {
  return Boolean(run?.benchmark && Object.keys(run.benchmark).length > 0);
}

export function findTrainingRunByExperiment(runs: RunSummary[], exp: string): RunSummary | null {
  if (!Array.isArray(runs) || !exp) return null;
  const trainingRuns = runs.filter((r) => !isBenchmarkRun(r));
  const exactExp = trainingRuns.find((r) => r.experiment === exp);
  if (exactExp) return exactExp;
  return trainingRuns.find(
    (r) => !r.experiment && !String(r.id || "").startsWith("bench--") && r.id === exp,
  ) || null;
}

export function evaluationKpi(run: RunSummary): { label: string; rate: number | null | undefined; panel: string } {
  const latest = run.latest_eval;
  const course = latest ? latest.panel === "curriculum" : Boolean(run.config?.curriculum);
  return {
    label: course ? "课程贪心胜率（角色等权）" : "角色等权贪心胜率",
    rate: course ? latest?.curriculum_mean_win_rate : latest?.mean_win_rate,
    panel: course ? "课程评估" : "留出评估",
  };
}

export function getVisibleTabs(
  cfg: NormalizedDashboardConfig,
  runs: RunSummary[],
  selected: string[],
  seriesByRun: Record<string, SeriesPayload>,
): TabSpec[] {
  if (!selected.length) return cfg.tabs;
  const tabsWithCharts = new Set<string>();
  for (const spec of getEffectiveCharts(cfg, selected, seriesByRun)) {
    if (!spec.tab || tabsWithCharts.has(spec.tab)) continue;
    if (buildChartSeries(spec, seriesByRun, selected, cfg).length > 0) tabsWithCharts.add(spec.tab);
  }
  let hasEval = tabsWithCharts.has("eval");
  let hasChangelog = false;
  for (const id of selected) {
    const run = runs.find((r) => r.id === id);
    const data = seriesByRun[id];
    if (
      (run?.latest_eval_by_char && Object.keys(run.latest_eval_by_char).length)
      || (run?.eval_count && run.eval_count > 0)
      || (Array.isArray(data?.eval_steps) && data.eval_steps.length)
    ) {
      hasEval = true;
    }
    if (
      (Array.isArray(data?.adjustments) && data.adjustments.length)
      || (data?.config && Object.keys(data.config).length)
      || (run?.adjustment_count && run.adjustment_count > 0)
      || (run?.config && Object.keys(run.config).length)
    ) {
      hasChangelog = true;
    }
    if (!data) {
      if (!run) return cfg.tabs;
      if (isBootstrapOnlyRunMeta(run)) {
        for (const tabId of ["opt", "sys"]) tabsWithCharts.add(tabId);
      } else if ((run.round_count ?? 0) > 0 || run.kpi?.mean_floors != null || run.kpi?.win_rate != null) {
        for (const tabId of ["core", "chars", "opt", "critic", "signal", "sys"]) tabsWithCharts.add(tabId);
      } else if (!hasEval && !(run.benchmark && Object.keys(run.benchmark).length)) {
        return cfg.tabs;
      }
    }
  }
  const visible = cfg.tabs.filter((t) => {
    if (t.id === "overview" || t.id === "model") return true;
    if (t.id === "eval") return hasEval;
    if (t.id === "changelog") return hasChangelog;
    return tabsWithCharts.has(t.id);
  });
  return visible.length ? visible : cfg.tabs.slice(0, 1);
}
