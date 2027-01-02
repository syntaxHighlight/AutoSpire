import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  type CommandItem,
  buildCommandCatalog,
  detectIsMacPlatform,
  getPlatformKeys,
} from "../lib/commands";
import { findTrainingRunByExperiment, resolveChartGroupId } from "../lib/series";
import type { RunSummary, SeriesPayload } from "../types/api";
import type { NormalizedDashboardConfig, TabSpec } from "../types/config";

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

interface UseDashboardNavigationParams {
  cfg: NormalizedDashboardConfig;
  configReady: boolean;
  bootReady: boolean;
  runs: RunSummary[];
  selected: string[];
  seriesByRun: Record<string, SeriesPayload>;
  visibleTabs: TabSpec[];
  drawerOpen: boolean;
  onCloseDrawer: () => void;
  onRefresh: () => void;
  onCycleTheme: () => void;
  onToggleSidebar: () => void;
  onToggleSettings: () => void;
  onToggleAxisScale: (axis: "x" | "y") => void;
  onExpandGroup: (groupKey: string) => void;
  onSelectRun: (runId: string, opts: { multi: boolean }) => void;
  onSelectRunAndFetch: (runId: string) => Promise<void>;
  onResetZoom: () => void;
  onFocusChart: (specId: string) => void;
}

export function useDashboardNavigation({
  cfg,
  configReady,
  bootReady,
  runs,
  selected,
  seriesByRun,
  visibleTabs,
  drawerOpen,
  onCloseDrawer,
  onRefresh,
  onCycleTheme,
  onToggleSidebar,
  onToggleSettings,
  onToggleAxisScale,
  onExpandGroup,
  onSelectRun,
  onSelectRunAndFetch,
  onResetZoom,
  onFocusChart,
}: UseDashboardNavigationParams) {
  const [activeTab, setActiveTab] = useState("overview");
  const [sideTab, setSideTab] = useState<"cfg" | "ckpt">("cfg");
  const [ckptReloadToken, setCkptReloadToken] = useState(0);
  const [hasZoom, setHasZoom] = useState(false);
  const [cmdOpen, setCmdOpen] = useState(false);
  const [shortcutOpen, setShortcutOpen] = useState(false);

  const hashAppliedRef = useRef(false);
  const openCkptHandledRef = useRef(false);

  const platformKeys = useMemo(() => getPlatformKeys(detectIsMacPlatform()), []);

  // Apply initial URL hash once config tabs are loaded.
  useEffect(() => {
    if (!configReady || hashAppliedRef.current) return;
    hashAppliedRef.current = true;
    const hashTab = readTabFromHash(cfg);
    if (hashTab) setActiveTab(hashTab);
  }, [configReady, cfg]);

  // Handle ?open_checkpoints=<exp> once initial runs have loaded.
  useEffect(() => {
    if (!bootReady || openCkptHandledRef.current) return;
    openCkptHandledRef.current = true;
    const params = window.location.search ? new URLSearchParams(window.location.search) : null;
    const openExp = params?.get("open_checkpoints");
    if (!openExp) return;
    if (window.history?.replaceState && params) {
      params.delete("open_checkpoints");
      const qs = params.toString();
      window.history.replaceState({}, "", window.location.pathname + (qs ? `?${qs}` : "") + (window.location.hash || ""));
    }
    const match = findTrainingRunByExperiment(runs, openExp);
    (async () => {
      if (match) {
        await onSelectRunAndFetch(match.id);
      }
      setSideTab("ckpt");
      setCkptReloadToken((n) => n + 1);
    })();
  }, [bootReady, runs, onSelectRunAndFetch]);

  // Keep activeTab within visibleTabs.
  useEffect(() => {
    if (visibleTabs.length && !visibleTabs.some((t) => t.id === activeTab)) {
      const next = visibleTabs[0].id;
      setActiveTab(next);
      syncTabHash(next);
    }
  }, [visibleTabs, activeTab]);

  // Hash navigation
  useEffect(() => {
    const onHashChange = () => {
      const next = readTabFromHash(cfg) || "overview";
      if (next !== activeTab) setActiveTab(next);
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, [cfg, activeTab]);

  const switchTabById = useCallback(
    (tabId: string) => {
      if (!visibleTabs.some((t) => t.id === tabId)) return;
      setActiveTab(tabId);
      syncTabHash(tabId);
    },
    [visibleTabs],
  );

  const openCommandPalette = useCallback(() => {
    setShortcutOpen(false);
    setCmdOpen(true);
  }, []);

  const toggleShortcuts = useCallback(() => {
    setCmdOpen(false);
    setShortcutOpen((v) => !v);
  }, []);

  const handleExecuteCommand = useCallback(
    (item: CommandItem, { multi }: { multi: boolean }) => {
      setCmdOpen(false);
      if (item.kind === "chart" && item.spec) {
        const spec = item.spec;
        const stayOnOverview = activeTab === "overview" && Boolean(spec.overview);
        const targetTab = stayOnOverview ? "overview" : spec.tab;
        if (!stayOnOverview && spec.tab && activeTab !== spec.tab) {
          switchTabById(spec.tab);
        }
        const gid = resolveChartGroupId(targetTab, spec);
        onExpandGroup(`${targetTab}:${gid}`);
        onFocusChart(spec.id);
      } else if (item.kind === "tab" && item.tabId) {
        switchTabById(item.tabId);
      } else if (item.kind === "run" && item.runId) {
        onSelectRun(item.runId, { multi });
      }
    },
    [activeTab, switchTabById, onExpandGroup, onFocusChart, onSelectRun],
  );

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
        if (drawerOpen) { onCloseDrawer(); return; }
        if (!isEditableTarget(e.target) && hasZoom) {
          onResetZoom();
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
        const target = visibleTabs[idx];
        if (target) switchTabById(target.id);
        return;
      }
      if (key === "[" || key === "]") {
        if (!visibleTabs.length) return;
        const curIdx = Math.max(0, visibleTabs.findIndex((t) => t.id === activeTab));
        const nextIdx = (curIdx + (key === "]" ? 1 : -1) + visibleTabs.length) % visibleTabs.length;
        switchTabById(visibleTabs[nextIdx].id);
        return;
      }
      if (low === "r") { onRefresh(); return; }
      if (low === "t") { onCycleTheme(); return; }
      if (low === "b") { onToggleSidebar(); return; }
      if (low === "s" || key === ",") { onToggleSettings(); return; }
      if (low === "x") { onToggleAxisScale("x"); return; }
      if (low === "y") { onToggleAxisScale("y"); return; }
      if (low === "z" && hasZoom) { onResetZoom(); }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [
    cmdOpen,
    shortcutOpen,
    drawerOpen,
    hasZoom,
    visibleTabs,
    activeTab,
    switchTabById,
    onCloseDrawer,
    onRefresh,
    onCycleTheme,
    onToggleSidebar,
    onToggleSettings,
    onToggleAxisScale,
    onResetZoom,
  ]);

  const commandCatalog = useMemo(
    () => (cmdOpen ? buildCommandCatalog(cfg, runs, selected, seriesByRun, visibleTabs) : []),
    [cmdOpen, cfg, runs, selected, seriesByRun, visibleTabs],
  );

  return {
    activeTab,
    sideTab,
    setSideTab,
    ckptReloadToken,
    hasZoom,
    setHasZoom,
    cmdOpen,
    setCmdOpen,
    shortcutOpen,
    setShortcutOpen,
    platformKeys,
    commandCatalog,
    switchTabById,
    openCommandPalette,
    toggleShortcuts,
    handleExecuteCommand,
  };
}
