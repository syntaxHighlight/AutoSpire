import type { RunSummary, SeriesPayload } from "../types/api";
import type { ChartSpec, NormalizedDashboardConfig, TabSpec } from "../types/config";
import { fmtVal } from "./format";
import { buildChartSeries, getChartGroupLabel, getEffectiveCharts } from "./series";

export interface CommandItem {
  kind: "chart" | "tab" | "run";
  id: string;
  title: string;
  subtitle: string;
  badge: string;
  value: string;
  spec?: ChartSpec;
  tabId?: string;
  runId?: string;
  hasData: boolean;
  searchText: string;
}

export interface PlatformKeys {
  isMac: boolean;
  mod: string;
  alt: string;
  searchKbd: string;
  searchTitle: string;
}

export function detectIsMacPlatform(nav?: { userAgentData?: { platform?: string }; platform?: string; userAgent?: string } | null): boolean {
  const n = nav !== undefined ? nav : (typeof navigator !== "undefined" ? (navigator as unknown as { userAgentData?: { platform?: string }; platform?: string; userAgent?: string }) : null);
  if (!n) return false;
  const plat = String(n.userAgentData?.platform || n.platform || n.userAgent || "");
  return /Mac|iPhone|iPad|iPod/i.test(plat);
}

export function getPlatformKeys(isMac: boolean): PlatformKeys {
  return isMac
    ? { isMac: true, mod: "⌘", alt: "⌥", searchKbd: "⌘K", searchTitle: "⌘K" }
    : { isMac: false, mod: "Ctrl", alt: "Alt", searchKbd: "Ctrl+K", searchTitle: "Ctrl+K" };
}

export function getTabLabel(tabId: string, cfg: NormalizedDashboardConfig): string {
  return cfg.tabs.find((t) => t.id === tabId)?.label || tabId;
}

export function buildCommandCatalog(
  cfg: NormalizedDashboardConfig,
  runs: RunSummary[],
  selected: string[],
  seriesByRun: Record<string, SeriesPayload>,
  visibleTabs: TabSpec[],
): CommandItem[] {
  const items: CommandItem[] = [];
  for (const spec of getEffectiveCharts(cfg, selected, seriesByRun)) {
    const tabLabel = getTabLabel(spec.tab, cfg);
    const groupId = spec.group || "";
    const groupLabel = groupId ? getChartGroupLabel(spec.tab, groupId, cfg) : "";
    const keyPart = spec.key || spec.field || "";
    const series = selected.length ? buildChartSeries(spec, seriesByRun, selected, cfg) : [];
    const hasData = series.length > 0;
    let latestText = "";
    if (series.length === 1) {
      const ys = series[0].ys;
      for (let i = ys.length - 1; i >= 0; i--) {
        const y = ys[i];
        if (y !== null && Number.isFinite(y)) {
          latestText = fmtVal(y, spec.fmt);
          break;
        }
      }
    }
    const subtitle = [tabLabel, groupLabel, keyPart].filter(Boolean).join(" · ");
    items.push({
      kind: "chart",
      id: `chart:${spec.id}`,
      title: spec.title,
      subtitle,
      badge: tabLabel,
      value: latestText,
      spec,
      tabId: spec.tab,
      hasData,
      searchText: `${spec.title} ${keyPart} ${spec.id} ${tabLabel} ${groupLabel} ${spec.tab} 指标 图表`.toLowerCase(),
    });
  }

  visibleTabs.forEach((t, idx) => {
    const shortcut = idx < 9 ? String(idx + 1) : (idx === 9 ? "0" : "");
    items.push({
      kind: "tab",
      id: `tab:${t.id}`,
      title: t.label,
      subtitle: shortcut ? `切换标签页 · 快捷键 ${shortcut}` : "切换标签页",
      badge: "页面",
      value: "",
      tabId: t.id,
      hasData: true,
      searchText: `${t.label} ${t.id} 页面 标签页 tab`.toLowerCase(),
    });
  });

  for (const r of runs) {
    const statusLabel = r.completed ? "已完成" : (r.active ? "运行中" : "已停止");
    items.push({
      kind: "run",
      id: `run:${r.id}`,
      title: r.name,
      subtitle: `R${r.latest_round}${r.target_rounds ? `/${r.target_rounds}` : ""} · ${statusLabel}`,
      badge: "实验",
      value: selected.includes(r.id) ? "已选中" : "",
      runId: r.id,
      hasData: true,
      searchText: `${r.name} ${r.id} ${statusLabel} 实验 run`.toLowerCase(),
    });
  }
  return items;
}

export function searchCommandItems(query: string, catalog: CommandItem[]): CommandItem[] {
  const tokens = String(query || "").trim().toLowerCase().split(/\s+/).filter(Boolean);
  if (!tokens.length) {
    const charts = catalog.filter((it) => it.kind === "chart" && it.hasData).slice(0, 14);
    const tabs = catalog.filter((it) => it.kind === "tab");
    const runs = catalog.filter((it) => it.kind === "run").slice(0, 6);
    return [...charts, ...tabs, ...runs];
  }

  const scored: Array<{ item: CommandItem; score: number }> = [];
  for (const item of catalog) {
    if (!tokens.every((tok) => item.searchText.includes(tok))) continue;
    const titleLow = item.title.toLowerCase();
    const qFull = tokens.join(" ");
    let score = 0;
    if (titleLow === qFull) score += 120;
    else if (titleLow.startsWith(qFull)) score += 80;
    else if (titleLow.includes(qFull)) score += 50;
    else score += 20;
    if (item.kind === "chart") score += 12;
    if (item.hasData) score += 15;
    scored.push({ item, score });
  }
  scored.sort((a, b) => b.score - a.score || a.item.title.localeCompare(b.item.title, "zh-CN"));
  return scored.slice(0, 36).map((x) => x.item);
}
