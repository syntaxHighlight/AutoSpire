import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { fetchDashboardConfig, fetchRuns, fetchSeries } from "../lib/api";
import { getVisibleTabs } from "../lib/series";
import type { RunSummary, SeriesPayload } from "../types/api";
import { type NormalizedDashboardConfig, normalizeDashboardConfig } from "../types/config";

function getSeriesMaxPoints(): number {
  return typeof window !== "undefined" && window.matchMedia?.("(max-width: 900px)").matches ? 480 : 1200;
}

function buildRunStamp(runs: RunSummary[], id: string): string {
  const r = runs.find((item) => item.id === id);
  return r ? `${id}:${r.updated_at ?? ""}:${r.latest_round ?? ""}:${r.file_bytes ?? ""}` : id;
}

interface UseDashboardDataParams {
  pollMs: number;
  onSingleSelectMobile?: () => void;
}

export function useDashboardData({ pollMs, onSingleSelectMobile }: UseDashboardDataParams) {
  const [cfg, setCfg] = useState<NormalizedDashboardConfig>(() => normalizeDashboardConfig(null));
  const [configReady, setConfigReady] = useState(false);
  const [bootReady, setBootReady] = useState(false);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [seriesByRun, setSeriesByRun] = useState<Record<string, SeriesPayload>>({});
  const [statusText, setStatusText] = useState("");
  const [refreshing, setRefreshing] = useState(false);

  const refreshingRef = useRef(false);
  const seriesSeqRef = useRef(0);
  const selectionVersionRef = useRef(0);
  const seriesCacheRef = useRef<Map<string, { stamp: string; maxPts: number; data: SeriesPayload }>>(new Map());
  const inflightStampRef = useRef("");
  const lastSeriesStampRef = useRef("");
  const abortCtrlRef = useRef<AbortController | null>(null);

  const visibleTabs = useMemo(
    () => getVisibleTabs(cfg, runs, selected, seriesByRun),
    [cfg, runs, selected, seriesByRun],
  );

  const primaryRun = useMemo(() => runs.find((r) => r.id === selected[0]), [runs, selected]);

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
        setSeriesByRun(nextSeries);
        lastSeriesStampRef.current = targetStamp;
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
      const startSelVer = selectionVersionRef.current;
      try {
        if (cfg.charts.length === 0) {
          try {
            const rawCfg = await fetchDashboardConfig();
            setCfg(normalizeDashboardConfig(rawCfg));
            setConfigReady(true);
          } catch (err) {
            console.error("Failed to load dashboard-config.json:", err);
            setStatusText("配置加载失败");
          }
        }
        const fetchedRuns = await fetchRuns();
        setRuns(fetchedRuns);
        const validIds = new Set(fetchedRuns.map((r) => r.id));

        if (selectionVersionRef.current !== startSelVer) {
          setSelected((prev) => {
            const pruned = prev.filter((id) => validIds.has(id));
            return pruned.length ? pruned : (fetchedRuns.length ? [fetchedRuns[0].id] : []);
          });
          setStatusText(new Date().toTimeString().slice(0, 8));
          return;
        }

        let nextSel = selected.filter((id) => validIds.has(id));
        if (!nextSel.length && fetchedRuns.length) nextSel = [fetchedRuns[0].id];
        setSelected(nextSel);

        const stamp = nextSel.map((id) => buildRunStamp(fetchedRuns, id)).join("|");
        const maxPts = getSeriesMaxPoints();
        const needsSeries = stamp !== lastSeriesStampRef.current
          || nextSel.some((id) => !seriesByRun[id] && !getCachedSeries(fetchedRuns, id, maxPts));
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
    [cfg.charts.length, selected, seriesByRun, fetchSeriesForSelection, getCachedSeries],
  );

  const handleSelectRun = useCallback(
    (runId: string, { multi }: { multi: boolean }) => {
      selectionVersionRef.current++;
      let nextSel = [...selected];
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
      if (!nextSel.length && runs.length) nextSel = [runId];
      setSelected(nextSel);

      if (!multi && window.matchMedia?.("(max-width: 900px)").matches) {
        onSingleSelectMobile?.();
      }

      const maxPts = getSeriesMaxPoints();
      const cached: Record<string, SeriesPayload> = {};
      let allCached = true;
      for (const id of nextSel) {
        const hit = getCachedSeries(runs, id, maxPts);
        if (hit) cached[id] = hit;
        else allCached = false;
      }
      setSeriesByRun(cached);
      if (allCached) {
        abortCtrlRef.current?.abort();
        abortCtrlRef.current = null;
        seriesSeqRef.current++;
        inflightStampRef.current = "";
        lastSeriesStampRef.current = nextSel.map((id) => buildRunStamp(runs, id)).join("|");
        return;
      }
      lastSeriesStampRef.current = "";
      fetchSeriesForSelection(nextSel, runs).catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        console.error("Failed to fetch series:", err);
        setStatusText("加载失败");
      });
    },
    [selected, runs, fetchSeriesForSelection, getCachedSeries, onSingleSelectMobile],
  );

  const selectRunAndFetch = useCallback(
    async (runId: string) => {
      selectionVersionRef.current++;
      setSelected([runId]);
      await fetchSeriesForSelection([runId], runs);
    },
    [runs, fetchSeriesForSelection],
  );

  // Boot once on mount: load config, initial runs, and initial series.
  useEffect(() => {
    let active = true;
    (async () => {
      refreshingRef.current = true;
      setRefreshing(true);
      try {
        try {
          const rawCfg = await fetchDashboardConfig();
          if (!active) return;
          setCfg(normalizeDashboardConfig(rawCfg));
          setConfigReady(true);
        } catch (err) {
          console.error("Failed to load dashboard-config.json:", err);
          if (active) setStatusText("配置加载失败");
        }
        const fetchedRuns = await fetchRuns();
        if (!active) return;
        setRuns(fetchedRuns);
        const nextSel = fetchedRuns.length ? [fetchedRuns[0].id] : [];
        setSelected(nextSel);
        if (nextSel.length) {
          await fetchSeriesForSelection(nextSel, fetchedRuns);
        }
        if (active) setStatusText(new Date().toTimeString().slice(0, 8));
      } catch (err) {
        if (!(err instanceof DOMException && err.name === "AbortError")) {
          console.error("Dashboard refresh failed:", err);
          if (active) setStatusText("刷新失败");
        }
      } finally {
        refreshingRef.current = false;
        if (active) {
          setRefreshing(false);
          setBootReady(true);
        }
      }
    })();
    return () => {
      active = false;
      abortCtrlRef.current?.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Poll interval + visibilitychange
  useEffect(() => {
    if (!bootReady) return;
    const onVisibility = () => {
      if (!document.hidden && pollMs > 0) void refreshAll();
    };
    document.addEventListener("visibilitychange", onVisibility);
    const timer = pollMs > 0 ? window.setInterval(() => { void refreshAll({ fromPoll: true }); }, pollMs) : null;
    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      if (timer != null) window.clearInterval(timer);
    };
  }, [bootReady, pollMs, refreshAll]);

  return {
    cfg,
    configReady,
    bootReady,
    runs,
    selected,
    seriesByRun,
    visibleTabs,
    primaryRun,
    statusText,
    refreshing,
    refreshAll,
    handleSelectRun,
    selectRunAndFetch,
  };
}
