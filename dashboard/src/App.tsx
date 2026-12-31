import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { BenchTable } from "./components/BenchTable";
import { ChangelogView } from "./components/ChangelogView";
import { ChartsGrid, type ChartsGridHandle } from "./components/ChartsGrid";
import { CommandPalette } from "./components/CommandPalette";
import { EvalTable } from "./components/EvalTable";
import { KpiStrip } from "./components/KpiStrip";
import { ModelGraphView } from "./components/ModelGraphView";
import { ShortcutModal } from "./components/ShortcutModal";
import { Sidebar } from "./components/Sidebar";
import { Topbar } from "./components/Topbar";
import { ViewSettingsBar } from "./components/ViewSettingsBar";
import { fetchDashboardConfig, fetchRuns, fetchSeries } from "./lib/api";
import {
  type EffectiveTheme,
  type ThemeMode,
  clearColorCache,
  resolveEffectiveTheme,
} from "./lib/colors";
import {
  type CommandItem,
  buildCommandCatalog,
  detectIsMacPlatform,
  getPlatformKeys,
} from "./lib/commands";
import { normalizeCols } from "./lib/format";
import {
  findTrainingRunByExperiment,
  getVisibleTabs,
  resolveChartGroupId,
} from "./lib/series";
import { storageGet, storageSet } from "./lib/storage";
import type { RunSummary, SeriesPayload } from "./types/api";
import { type NormalizedDashboardConfig, normalizeDashboardConfig } from "./types/config";

function getSeriesMaxPoints(): number {
  return typeof window !== "undefined" && window.matchMedia?.("(max-width: 900px)").matches ? 480 : 1200;
}

function buildRunStamp(runs: RunSummary[], id: string): string {
  const r = runs.find((item) => item.id === id);
  return r ? `${id}:${r.updated_at ?? ""}:${r.latest_round ?? ""}:${r.file_bytes ?? ""}` : id;
}

function readTabFromHash(cfg: NormalizedDashboardConfig): string | null {
  if (typeof window === "undefined" || !window.location.hash) return null;
  const id = window.location.hash.slice(1).trim();
  return cfg.tabs.some((t) => t.id === id) ? id : null;
}

function syncTabHash(tab: string): void {
  if (typeof window === "undefined" || !window.history?.replaceState) return;
  const targetHash = tab === "overview" ? "" : `#${tab}`;
  if ((window.location.hash || "") !== targetHash) {
    window.history.replaceState(null, "", (window.location.pathname || "/") + (window.location.search || "") + targetHash);
  }
}

function isEditableTarget(target: EventTarget | null): boolean {
  if (!target || !(target instanceof HTMLElement)) return false;
  const tag = target.tagName.toUpperCase();
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || Boolean(target.isContentEditable);
}

export function App() {
  const [cfg, setCfg] = useState<NormalizedDashboardConfig>(() => normalizeDashboardConfig(null));
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [seriesByRun, setSeriesByRun] = useState<Record<string, SeriesPayload>>({});
  const [activeTab, setActiveTab] = useState("overview");
  const [sideTab, setSideTab] = useState<"cfg" | "ckpt">("cfg");
  const [ckptReloadToken, setCkptReloadToken] = useState(0);
  const [statusText, setStatusText] = useState("");
  const [refreshing, setRefreshing] = useState(false);

  const [smoothing, setSmoothing] = useState(0.6);
  const [rawTraceMax, setRawTraceMax] = useState(() => {
    const saved = parseInt(storageGet("autospire.rawTraceMax") ?? "2", 10);
    return Number.isFinite(saved) ? Math.max(0, Math.min(9, saved)) : 2;
  });
  const [cols, setCols] = useState(() => normalizeCols(storageGet("autospire.cols")));
  const [chartHeight, setChartHeight] = useState(() => parseInt(storageGet("autospire.chartHeight") || "250", 10));
  const [pollMs, setPollMs] = useState(5000);
  const [xScale, setXScale] = useState<"linear" | "log">(() => (storageGet("autospire.xScale") === "log" ? "log" : "linear"));
  const [yScale, setYScale] = useState<"linear" | "log">(() => (storageGet("autospire.yScale") === "log" ? "log" : "linear"));
  const [settingsOpen, setSettingsOpen] = useState(() => storageGet("autospire.settingsOpen") === "1");
  const [themeMode, setThemeMode] = useState<ThemeMode>(() => {
    const saved = storageGet("autospire.theme");
    return saved === "light" || saved === "dark" || saved === "auto" ? saved : "auto";
  });
  const [effectiveTheme, setEffectiveTheme] = useState<EffectiveTheme>(() => resolveEffectiveTheme(themeMode));
  const [collapsedGroups, setCollapsedGroups] = useState<Set<string>>(() => {
    try {
      const raw = JSON.parse(storageGet("autospire.collapsedGroups") || "[]");
      return new Set(Array.isArray(raw) ? raw.filter((x): x is string => typeof x === "string") : []);
    } catch {
      return new Set();
    }
  });

  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [hasZoom, setHasZoom] = useState(false);
  const [cmdOpen, setCmdOpen] = useState(false);
  const [shortcutOpen, setShortcutOpen] = useState(false);

  const chartsRef = useRef<ChartsGridHandle>(null);
  const resizerRef = useRef<HTMLDivElement>(null);

  const cfgRef = useRef(cfg);
  cfgRef.current = cfg;
  const runsRef = useRef(runs);
  runsRef.current = runs;
  const selectedRef = useRef(selected);
  selectedRef.current = selected;
  const seriesByRunRef = useRef(seriesByRun);
  seriesByRunRef.current = seriesByRun;
  const activeTabRef = useRef(activeTab);
  activeTabRef.current = activeTab;
  const refreshingRef = useRef(false);
  const seriesSeqRef = useRef(0);
  const seriesCacheRef = useRef<Map<string, { stamp: string; maxPts: number; data: SeriesPayload }>>(new Map());
  const inflightStampRef = useRef("");
  const lastSeriesStampRef = useRef("");
  const abortCtrlRef = useRef<AbortController | null>(null);

  const platformKeys = useMemo(() => getPlatformKeys(detectIsMacPlatform()), []);

  const visibleTabs = useMemo(
    () => getVisibleTabs(cfg, runs, selected, seriesByRun),
    [cfg, runs, selected, seriesByRun],
  );
  const visibleTabsRef = useRef(visibleTabs);
  visibleTabsRef.current = visibleTabs;

  useEffect(() => {
    if (visibleTabs.length && !visibleTabs.some((t) => t.id === activeTab)) {
      const next = visibleTabs[0].id;
      setActiveTab(next);
      syncTabHash(next);
    }
  }, [visibleTabs, activeTab]);

  useEffect(() => {
    const apply = (mode: ThemeMode) => {
      const eff = resolveEffectiveTheme(mode);
      document.documentElement.setAttribute("data-theme", eff);
      clearColorCache();
      setEffectiveTheme(eff);
    };
    apply(themeMode);
    const mql = window.matchMedia?.("(prefers-color-scheme: light)");
    if (!mql || typeof mql.addEventListener !== "function") return;
    const onChange = () => {
      if (themeMode === "auto") apply("auto");
    };
    mql.addEventListener("change", onChange);
    return () => mql.removeEventListener("change", onChange);
  }, [themeMode]);

  useEffect(() => {
    const saved = parseInt(storageGet("autospire.sidebarW") || "288", 10);
    if (saved >= 224 && saved <= 520) {
      document.documentElement.style.setProperty("--sidebar-w", `${saved}px`);
    }
  }, []);

  const getCachedSeries = useCallback((runList: RunSummary[], id: string, maxPts: number): SeriesPayload | null => {
    const entry = seriesCacheRef.current.get(id);
    const stamp = buildRunStamp(runList, id);
    if (entry && entry.stamp === stamp && entry.maxPts === maxPts) return entry.data;
    return null;
  }, []);

  const fetchSeriesForSelection = useCallback(
    async (nextSelected: string[], runList: RunSummary[], { force = false } = {}) => {
      if (!nextSelected.length) {
        setSeriesByRun({});
        lastSeriesStampRef.current = "";
        return;
      }
      const maxPts = getSeriesMaxPoints();
      const targetStamp = nextSelected.map((id) => buildRunStamp(runList, id)).join("|");
      const nextSeries: Record<string, SeriesPayload> = {};
      const missingIds: string[] = [];
      for (const id of nextSelected) {
        const hit = force ? null : getCachedSeries(runList, id, maxPts);
        if (hit) nextSeries[id] = hit;
        else missingIds.push(id);
      }
      if (!missingIds.length) {
        abortCtrlRef.current?.abort();
        abortCtrlRef.current = null;
        seriesSeqRef.current++;
        inflightStampRef.current = "";
        setSeriesByRun(nextSeries);
        lastSeriesStampRef.current = targetStamp;
        return;
      }

      abortCtrlRef.current?.abort();
      const seq = ++seriesSeqRef.current;
      inflightStampRef.current = targetStamp;
      const controller = new AbortController();
      abortCtrlRef.current = controller;

      try {
        const fetched = await fetchSeries(missingIds, maxPts, controller.signal);
        if (seq !== seriesSeqRef.current) return;
        for (const id of missingIds) {
          if (fetched[id]) {
            seriesCacheRef.current.set(id, { stamp: buildRunStamp(runList, id), maxPts, data: fetched[id] });
            nextSeries[id] = fetched[id];
          }
        }
        const merged: Record<string, SeriesPayload> = {};
        for (const id of selectedRef.current) {
          if (nextSeries[id]) merged[id] = nextSeries[id];
          else {
            const hit = getCachedSeries(runsRef.current, id, maxPts);
            if (hit) merged[id] = hit;
          }
        }
        setSeriesByRun(merged);
        const curStamp = selectedRef.current.map((id) => buildRunStamp(runsRef.current, id)).join("|");
        if (curStamp === targetStamp) lastSeriesStampRef.current = targetStamp;
      } finally {
        if (seq === seriesSeqRef.current) {
          inflightStampRef.current = "";
          if (abortCtrlRef.current === controller) abortCtrlRef.current = null;
        }
      }
    },
    [getCachedSeries],
  );

  const refreshAll = useCallback(
    async ({ fromPoll = false } = {}) => {
      if (fromPoll && typeof document !== "undefined" && document.hidden) return;
      if (refreshingRef.current) return;
      refreshingRef.current = true;
      setRefreshing(true);
      try {
        let activeCfg = cfgRef.current;
        if (activeCfg.charts.length === 0) {
          try {
            const rawCfg = await fetchDashboardConfig();
            activeCfg = normalizeDashboardConfig(rawCfg);
            setCfg(activeCfg);
          } catch (err) {
            console.error("Failed to load dashboard-config.json:", err);
            setStatusText("配置加载失败");
          }
        }
        const fetchedRuns = await fetchRuns();
        setRuns(fetchedRuns);
        runsRef.current = fetchedRuns;
        const validIds = new Set(fetchedRuns.map((r) => r.id));
        let nextSel = selectedRef.current.filter((id) => validIds.has(id));
        if (!nextSel.length && fetchedRuns.length) nextSel = [fetchedRuns[0].id];
        setSelected(nextSel);
        selectedRef.current = nextSel;

        const stamp = nextSel.map((id) => buildRunStamp(fetchedRuns, id)).join("|");
        const maxPts = getSeriesMaxPoints();
        const needsSeries = stamp !== lastSeriesStampRef.current
          || nextSel.some((id) => !seriesByRunRef.current[id] && !getCachedSeries(fetchedRuns, id, maxPts));
        if (needsSeries && stamp !== inflightStampRef.current) {
          await fetchSeriesForSelection(nextSel, fetchedRuns);
        }
        setStatusText(new Date().toTimeString().slice(0, 8));
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return;
        console.error("Dashboard refresh failed:", err);
        setStatusText("刷新失败");
      } finally {
        refreshingRef.current = false;
        setRefreshing(false);
      }
    },
    [fetchSeriesForSelection, getCachedSeries],
  );

  const handleSelectRun = useCallback(
    (runId: string, { multi }: { multi: boolean }) => {
      let nextSel = [...selectedRef.current];
      const idx = nextSel.indexOf(runId);
      if (multi) {
        if (idx >= 0) {
          if (nextSel.length > 1) nextSel.splice(idx, 1);
        } else {
          nextSel.push(runId);
        }
      } else {
        nextSel = [runId];
      }
      if (!nextSel.length && runsRef.current.length) nextSel = [runId];
      setSelected(nextSel);
      selectedRef.current = nextSel;

      if (!multi && window.matchMedia?.("(max-width: 900px)").matches) {
        setDrawerOpen(false);
      }

      const maxPts = getSeriesMaxPoints();
      const cached: Record<string, SeriesPayload> = {};
      let allCached = true;
      for (const id of nextSel) {
        const hit = getCachedSeries(runsRef.current, id, maxPts);
        if (hit) cached[id] = hit;
        else allCached = false;
      }
      setSeriesByRun(cached);
      if (allCached) {
        abortCtrlRef.current?.abort();
        abortCtrlRef.current = null;
        seriesSeqRef.current++;
        inflightStampRef.current = "";
        lastSeriesStampRef.current = nextSel.map((id) => buildRunStamp(runsRef.current, id)).join("|");
        return;
      }
      lastSeriesStampRef.current = "";
      fetchSeriesForSelection(nextSel, runsRef.current).catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        console.error("Failed to fetch series:", err);
        setStatusText("加载失败");
      });
    },
    [fetchSeriesForSelection, getCachedSeries],
  );

  const switchTabById = useCallback((tabId: string) => {
    if (!visibleTabsRef.current.some((t) => t.id === tabId)) return;
    setActiveTab(tabId);
    syncTabHash(tabId);
  }, []);

  const cycleThemeMode = useCallback(() => {
    setThemeMode((prev) => {
      const order: ThemeMode[] = ["auto", "dark", "light"];
      const next = order[(order.indexOf(prev) + 1) % order.length];
      storageSet("autospire.theme", next);
      return next;
    });
  }, []);

  const toggleAxisScale = useCallback((axis: "x" | "y") => {
    if (axis === "x") {
      setXScale((prev) => {
        const next = prev === "log" ? "linear" : "log";
        storageSet("autospire.xScale", next);
        return next;
      });
    } else {
      setYScale((prev) => {
        const next = prev === "log" ? "linear" : "log";
        storageSet("autospire.yScale", next);
        return next;
      });
    }
  }, []);

  const toggleSidebarVisibility = useCallback(() => {
    if (window.matchMedia?.("(max-width: 900px)").matches) {
      setDrawerOpen((v) => !v);
    } else {
      setSidebarCollapsed((v) => !v);
      requestAnimationFrame(() => chartsRef.current?.resizeAll());
    }
  }, []);

  const toggleSettings = useCallback(() => {
    setSettingsOpen((prev) => {
      const next = !prev;
      storageSet("autospire.settingsOpen", next ? "1" : "0");
      return next;
    });
  }, []);

  const handleToggleGroupCollapse = useCallback((groupKey: string) => {
    setCollapsedGroups((prev) => {
      const next = new Set(prev);
      if (next.has(groupKey)) next.delete(groupKey);
      else next.add(groupKey);
      storageSet("autospire.collapsedGroups", JSON.stringify(Array.from(next)));
      return next;
    });
  }, []);

  const handleExecuteCommand = useCallback(
    (item: CommandItem, { multi }: { multi: boolean }) => {
      setCmdOpen(false);
      if (item.kind === "chart" && item.spec) {
        const spec = item.spec;
        const stayOnOverview = activeTabRef.current === "overview" && Boolean(spec.overview);
        const targetTab = stayOnOverview ? "overview" : spec.tab;
        if (!stayOnOverview && spec.tab && activeTabRef.current !== spec.tab) {
          switchTabById(spec.tab);
        }
        const gid = resolveChartGroupId(targetTab, spec);
        const groupKey = `${targetTab}:${gid}`;
        setCollapsedGroups((prev) => {
          if (!prev.has(groupKey)) return prev;
          const next = new Set(prev);
          next.delete(groupKey);
          storageSet("autospire.collapsedGroups", JSON.stringify(Array.from(next)));
          return next;
        });
        chartsRef.current?.focusChart(spec.id);
      } else if (item.kind === "tab" && item.tabId) {
        switchTabById(item.tabId);
      } else if (item.kind === "run" && item.runId) {
        handleSelectRun(item.runId, { multi });
      }
    },
    [switchTabById, handleSelectRun],
  );

  // Boot: load config, initial runs/series, and handle ?open_checkpoints=
  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const rawCfg = await fetchDashboardConfig();
        if (!active) return;
        const norm = normalizeDashboardConfig(rawCfg);
        setCfg(norm);
        cfgRef.current = norm;
        const hashTab = readTabFromHash(norm);
        if (hashTab) setActiveTab(hashTab);
      } catch (err) {
        console.error("Failed to load dashboard-config.json:", err);
        setStatusText("配置加载失败");
      }
      await refreshAll();
      if (!active) return;
      const params = window.location.search ? new URLSearchParams(window.location.search) : null;
      const openExp = params?.get("open_checkpoints");
      if (openExp) {
        if (window.history?.replaceState && params) {
          params.delete("open_checkpoints");
          const qs = params.toString();
          window.history.replaceState({}, "", window.location.pathname + (qs ? `?${qs}` : "") + (window.location.hash || ""));
        }
        const match = findTrainingRunByExperiment(runsRef.current, openExp);
        if (match) {
          setSelected([match.id]);
          selectedRef.current = [match.id];
          await fetchSeriesForSelection([match.id], runsRef.current);
        }
        setSideTab("ckpt");
        setCkptReloadToken((n) => n + 1);
      }
    })();
    return () => { active = false; };
    // Boot once on mount.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Poll interval + visibilitychange
  useEffect(() => {
    const onVisibility = () => {
      if (!document.hidden && pollMs > 0) void refreshAll();
    };
    document.addEventListener("visibilitychange", onVisibility);
    const timer = pollMs > 0 ? window.setInterval(() => { void refreshAll({ fromPoll: true }); }, pollMs) : null;
    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      if (timer != null) window.clearInterval(timer);
    };
  }, [pollMs, refreshAll]);

  // Hash navigation
  useEffect(() => {
    const onHashChange = () => {
      const next = readTabFromHash(cfgRef.current) || "overview";
      if (next !== activeTabRef.current) setActiveTab(next);
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  // Global keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const key = e.key || "";
      const low = key.toLowerCase();
      if ((e.metaKey || e.ctrlKey) && !e.altKey && low === "k") {
        e.preventDefault();
        setShortcutOpen(false);
        setCmdOpen((open) => !open);
        return;
      }
      if (key === "Escape") {
        if (cmdOpen) { setCmdOpen(false); return; }
        if (shortcutOpen) { setShortcutOpen(false); return; }
        if (drawerOpen) { setDrawerOpen(false); return; }
        if (!isEditableTarget(e.target) && hasZoom) {
          chartsRef.current?.resetAllZoom();
        }
        return;
      }
      if (cmdOpen) return;
      if (shortcutOpen) {
        if (key === "?") {
          e.preventDefault();
          setShortcutOpen(false);
        }
        return;
      }
      if (isEditableTarget(e.target) || e.metaKey || e.ctrlKey || e.altKey) return;
      if (key === "/") {
        e.preventDefault();
        setShortcutOpen(false);
        setCmdOpen(true);
        return;
      }
      if (key === "?") {
        e.preventDefault();
        setCmdOpen(false);
        setShortcutOpen(true);
        return;
      }
      if (/^[0-9]$/.test(key)) {
        const idx = key === "0" ? 9 : parseInt(key, 10) - 1;
        const target = visibleTabsRef.current[idx];
        if (target) switchTabById(target.id);
        return;
      }
      if (key === "[" || key === "]") {
        const tabs = visibleTabsRef.current;
        if (!tabs.length) return;
        const curIdx = Math.max(0, tabs.findIndex((t) => t.id === activeTabRef.current));
        const nextIdx = (curIdx + (key === "]" ? 1 : -1) + tabs.length) % tabs.length;
        switchTabById(tabs[nextIdx].id);
        return;
      }
      if (low === "r") { void refreshAll(); return; }
      if (low === "t") { cycleThemeMode(); return; }
      if (low === "b") { toggleSidebarVisibility(); return; }
      if (low === "s" || key === ",") { toggleSettings(); return; }
      if (low === "x") { toggleAxisScale("x"); return; }
      if (low === "y") { toggleAxisScale("y"); return; }
      if (low === "z" && hasZoom) { chartsRef.current?.resetAllZoom(); }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [
    cmdOpen,
    shortcutOpen,
    drawerOpen,
    hasZoom,
    switchTabById,
    refreshAll,
    cycleThemeMode,
    toggleSidebarVisibility,
    toggleSettings,
    toggleAxisScale,
  ]);

  const startSidebarResize = (e: React.PointerEvent<HTMLDivElement>) => {
    const resizer = resizerRef.current;
    if (!resizer) return;
    e.preventDefault();
    resizer.classList.add("dragging");
    document.body.style.cursor = "col-resize";

    const onMove = (ev: PointerEvent) => {
      const w = Math.max(224, Math.min(520, ev.clientX));
      document.documentElement.style.setProperty("--sidebar-w", `${w}px`);
    };
    const stop = () => {
      resizer.classList.remove("dragging");
      document.body.style.cursor = "";
      const sidebar = document.getElementById("sidebar");
      const v = Math.round(sidebar?.getBoundingClientRect().width || 0);
      if (v >= 224) storageSet("autospire.sidebarW", String(v));
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", stop);
      window.removeEventListener("pointercancel", stop);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", stop);
    window.addEventListener("pointercancel", stop);
  };

  const primaryRun = useMemo(() => runs.find((r) => r.id === selected[0]), [runs, selected]);

  const commandCatalog = useMemo(
    () => (cmdOpen ? buildCommandCatalog(cfg, runs, selected, seriesByRun, visibleTabs) : []),
    [cmdOpen, cfg, runs, selected, seriesByRun, visibleTabs],
  );

  const pollLabel = pollMs > 0 ? `每 ${pollMs / 1000} 秒` : "已暂停";
  const logParts = [xScale === "log" ? "X 对数" : "", yScale === "log" ? "Y 对数" : ""].filter(Boolean);
  const settingsHasBadge = logParts.length > 0 || cols !== "auto" || pollMs === 0;
  const settingsTitle = `图表显示设置 (S) · ${[`平滑 ${smoothing.toFixed(2)}`, pollLabel, ...logParts].join(" · ")}`;

  return (
    <>
      <div
        className={`app${sidebarCollapsed ? " collapsed" : ""}${drawerOpen ? " drawer-open" : ""}`}
        id="appRoot"
      >
        <div className="drawer-backdrop" id="drawerBackdrop" onClick={() => setDrawerOpen(false)} />

        <Sidebar
          runs={runs}
          selected={selected}
          seriesByRun={seriesByRun}
          cfg={cfg}
          sideTab={sideTab}
          onSideTabChange={setSideTab}
          ckptReloadToken={ckptReloadToken}
          onSelectRun={handleSelectRun}
          onCloseDrawer={() => setDrawerOpen(false)}
        />

        <div className="resizer" id="resizer" ref={resizerRef} onPointerDown={startSidebarResize} />

        <main className="main">
          <Topbar
            visibleTabs={visibleTabs}
            activeTab={activeTab}
            onSelectTab={switchTabById}
            onToggleSidebar={toggleSidebarVisibility}
            hasZoom={hasZoom}
            onResetZoom={() => chartsRef.current?.resetAllZoom()}
            onOpenCommandPalette={() => { setShortcutOpen(false); setCmdOpen(true); }}
            platformKeys={platformKeys}
            statusText={statusText}
            settingsOpen={settingsOpen}
            settingsHasBadge={settingsHasBadge}
            settingsTitle={settingsTitle}
            onToggleSettings={toggleSettings}
            refreshing={refreshing}
            onRefresh={() => { void refreshAll(); }}
            themeMode={themeMode}
            onCycleTheme={cycleThemeMode}
            onToggleShortcuts={() => { setCmdOpen(false); setShortcutOpen((v) => !v); }}
          />

          <ViewSettingsBar
            open={settingsOpen}
            smoothing={smoothing}
            onSmoothingChange={setSmoothing}
            rawTraceMax={rawTraceMax}
            onRawTraceMaxChange={(v) => {
              setRawTraceMax(v);
              storageSet("autospire.rawTraceMax", String(v));
            }}
            cols={cols}
            onColsChange={(v) => {
              setCols(v);
              storageSet("autospire.cols", v);
            }}
            chartHeight={chartHeight}
            onChartHeightChange={(v) => {
              setChartHeight(v);
              storageSet("autospire.chartHeight", String(v));
            }}
            pollMs={pollMs}
            onPollMsChange={setPollMs}
            xScale={xScale}
            onXScaleChange={(v) => {
              setXScale(v);
              storageSet("autospire.xScale", v);
            }}
            yScale={yScale}
            onYScaleChange={(v) => {
              setYScale(v);
              storageSet("autospire.yScale", v);
            }}
          />

          <div className="content" id="content">
            <KpiStrip activeTab={activeTab} primaryRun={primaryRun} seriesByRun={seriesByRun} />
            <BenchTable activeTab={activeTab} runs={runs} selected={selected} />
            <EvalTable activeTab={activeTab} primaryRun={primaryRun} selectedCount={selected.length} cfg={cfg} />

            {activeTab === "changelog" ? (
              <ChangelogView runs={runs} selected={selected} seriesByRun={seriesByRun} cfg={cfg} />
            ) : activeTab === "model" ? (
              <ModelGraphView primaryRun={primaryRun} cfg={cfg} platformKeys={platformKeys} />
            ) : (
              <ChartsGrid
                ref={chartsRef}
                activeTab={activeTab}
                runs={runs}
                selected={selected}
                seriesByRun={seriesByRun}
                cfg={cfg}
                effectiveTheme={effectiveTheme}
                smoothing={smoothing}
                rawTraceMax={rawTraceMax}
                cols={cols}
                chartHeight={chartHeight}
                xScale={xScale}
                yScale={yScale}
                collapsedGroups={collapsedGroups}
                onToggleGroupCollapse={handleToggleGroupCollapse}
                onHasZoomChange={setHasZoom}
              />
            )}
          </div>
        </main>
      </div>

      <CommandPalette
        open={cmdOpen}
        catalog={commandCatalog}
        onClose={() => setCmdOpen(false)}
        onExecute={handleExecuteCommand}
      />

      <ShortcutModal
        open={shortcutOpen}
        platformKeys={platformKeys}
        onClose={() => setShortcutOpen(false)}
      />
    </>
  );
}
