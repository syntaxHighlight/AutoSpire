import type { SeriesPayload } from "../types/api";
import type { ChartSeriesItem } from "./series";

export function csvCell(v: unknown): string {
  if (v === null || v === undefined) return "";
  const s = String(v);
  return /[",\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
}

export function buildChartCsv(series: ChartSeriesItem[]): string {
  const list = Array.isArray(series) ? series : [];
  const stepSet = new Set<number>();
  const maps = list.map((s) => {
    const m = new Map<number, number | null | string>();
    const xs = Array.isArray(s.xs) ? s.xs : [];
    const ys = Array.isArray(s.ys) ? s.ys : [];
    for (let i = 0; i < xs.length; i++) {
      const x = xs[i];
      if (x === null || x === undefined) continue;
      stepSet.add(x);
      m.set(x, i < ys.length ? ys[i] : "");
    }
    return m;
  });
  const steps = Array.from(stepSet).sort((a, b) => a - b);
  const headers = ["round", ...list.map((s) => s.label)];
  const lines = [headers.map(csvCell).join(",")];
  for (const step of steps) {
    const row = [step, ...maps.map((m) => (m.has(step) ? m.get(step) : ""))];
    lines.push(row.map(csvCell).join(","));
  }
  return `${lines.join("\n")}\n`;
}

export function buildRunCsv(series: SeriesPayload | null | undefined): string {
  const steps = Array.isArray(series?.round_steps) ? series.round_steps : [];
  const elapsed = Array.isArray(series?.round_elapsed) ? series.round_elapsed : [];
  const metrics = series?.round_metrics && typeof series.round_metrics === "object" ? series.round_metrics : {};
  const metricKeys = Object.keys(metrics).sort();
  const trainChars = series?.train_chars && typeof series.train_chars === "object" ? series.train_chars : {};
  const charCols: Array<{ header: string; values: (number | null)[] }> = [];
  for (const field of Object.keys(trainChars).sort()) {
    const byChar = trainChars[field] || {};
    for (const ch of Object.keys(byChar).sort()) {
      charCols.push({ header: `char/${field}/${ch}`, values: byChar[ch] });
    }
  }
  const headers = ["round", "elapsed_s", ...metricKeys, ...charCols.map((c) => c.header)];
  const lines = [headers.map(csvCell).join(",")];
  for (let i = 0; i < steps.length; i++) {
    const row = [
      steps[i],
      i < elapsed.length ? elapsed[i] : "",
      ...metricKeys.map((k) => (Array.isArray(metrics[k]) && i < metrics[k].length ? metrics[k][i] : "")),
      ...charCols.map((c) => (Array.isArray(c.values) && i < c.values.length ? c.values[i] : "")),
    ];
    lines.push(row.map(csvCell).join(","));
  }
  return `${lines.join("\n")}\n`;
}

export function downloadTextFile(filename: string, content: string, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  if (a.parentNode) a.parentNode.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function reportExportFailure(err: unknown): void {
  console.error("Failed to fetch full series:", err);
  if (typeof window !== "undefined" && typeof window.alert === "function") {
    window.alert("未能获取完整数据，已取消导出。请稍后重试。");
  }
}
