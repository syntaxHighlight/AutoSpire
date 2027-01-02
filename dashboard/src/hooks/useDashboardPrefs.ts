import { useCallback, useEffect, useRef, useState } from "react";
import {
  type EffectiveTheme,
  type ThemeMode,
  clearColorCache,
  resolveEffectiveTheme,
} from "../lib/colors";
import { normalizeCols } from "../lib/format";
import { storageGet, storageSet } from "../lib/storage";

export function useDashboardPrefs() {
  const [smoothing, setSmoothing] = useState(0.6);
  const [rawTraceMax, setRawTraceMaxState] = useState(() => {
    const saved = parseInt(storageGet("autospire.rawTraceMax") ?? "2", 10);
    return Number.isFinite(saved) ? Math.max(0, Math.min(9, saved)) : 2;
  });
  const [cols, setColsState] = useState(() => normalizeCols(storageGet("autospire.cols")));
  const [chartHeight, setChartHeightState] = useState(() => parseInt(storageGet("autospire.chartHeight") || "250", 10));
  const [pollMs, setPollMs] = useState(5000);
  const [xScale, setXScaleState] = useState<"linear" | "log">(() => (storageGet("autospire.xScale") === "log" ? "log" : "linear"));
  const [yScale, setYScaleState] = useState<"linear" | "log">(() => (storageGet("autospire.yScale") === "log" ? "log" : "linear"));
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

  const sidebarRef = useRef<HTMLElement>(null);
  const resizerRef = useRef<HTMLDivElement>(null);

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

  const setRawTraceMax = useCallback((v: number) => {
    setRawTraceMaxState(v);
    storageSet("autospire.rawTraceMax", String(v));
  }, []);

  const setCols = useCallback((v: string) => {
    setColsState(v);
    storageSet("autospire.cols", v);
  }, []);

  const setChartHeight = useCallback((v: number) => {
    setChartHeightState(v);
    storageSet("autospire.chartHeight", String(v));
  }, []);

  const setXScale = useCallback((v: "linear" | "log") => {
    setXScaleState(v);
    storageSet("autospire.xScale", v);
  }, []);

  const setYScale = useCallback((v: "linear" | "log") => {
    setYScaleState(v);
    storageSet("autospire.yScale", v);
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
      setXScaleState((prev) => {
        const next = prev === "log" ? "linear" : "log";
        storageSet("autospire.xScale", next);
        return next;
      });
    } else {
      setYScaleState((prev) => {
        const next = prev === "log" ? "linear" : "log";
        storageSet("autospire.yScale", next);
        return next;
      });
    }
  }, []);

  const toggleSettings = useCallback(() => {
    setSettingsOpen((prev) => {
      const next = !prev;
      storageSet("autospire.settingsOpen", next ? "1" : "0");
      return next;
    });
  }, []);

  const toggleGroupCollapse = useCallback((groupKey: string) => {
    setCollapsedGroups((prev) => {
      const next = new Set(prev);
      if (next.has(groupKey)) next.delete(groupKey);
      else next.add(groupKey);
      storageSet("autospire.collapsedGroups", JSON.stringify(Array.from(next)));
      return next;
    });
  }, []);

  const expandGroup = useCallback((groupKey: string) => {
    setCollapsedGroups((prev) => {
      if (!prev.has(groupKey)) return prev;
      const next = new Set(prev);
      next.delete(groupKey);
      storageSet("autospire.collapsedGroups", JSON.stringify(Array.from(next)));
      return next;
    });
  }, []);

  const toggleSidebarVisibility = useCallback((onDesktopToggle?: () => void) => {
    if (window.matchMedia?.("(max-width: 900px)").matches) {
      setDrawerOpen((v) => !v);
    } else {
      setSidebarCollapsed((v) => !v);
      if (onDesktopToggle) requestAnimationFrame(onDesktopToggle);
    }
  }, []);

  const startSidebarResize = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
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
      const v = Math.round(sidebarRef.current?.getBoundingClientRect().width || 0);
      if (v >= 224) storageSet("autospire.sidebarW", String(v));
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", stop);
      window.removeEventListener("pointercancel", stop);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", stop);
    window.addEventListener("pointercancel", stop);
  }, []);

  const pollLabel = pollMs > 0 ? `每 ${pollMs / 1000} 秒` : "已暂停";
  const logParts = [xScale === "log" ? "X 对数" : "", yScale === "log" ? "Y 对数" : ""].filter(Boolean);
  const settingsHasBadge = logParts.length > 0 || cols !== "auto" || pollMs === 0;
  const settingsTitle = `图表显示设置 (S) · ${[`平滑 ${smoothing.toFixed(2)}`, pollLabel, ...logParts].join(" · ")}`;

  return {
    smoothing,
    setSmoothing,
    rawTraceMax,
    setRawTraceMax,
    cols,
    setCols,
    chartHeight,
    setChartHeight,
    pollMs,
    setPollMs,
    xScale,
    setXScale,
    yScale,
    setYScale,
    settingsOpen,
    settingsHasBadge,
    settingsTitle,
    themeMode,
    effectiveTheme,
    collapsedGroups,
    sidebarCollapsed,
    drawerOpen,
    setDrawerOpen,
    sidebarRef,
    resizerRef,
    cycleThemeMode,
    toggleAxisScale,
    toggleSettings,
    toggleGroupCollapse,
    expandGroup,
    toggleSidebarVisibility,
    startSidebarResize,
  };
}
