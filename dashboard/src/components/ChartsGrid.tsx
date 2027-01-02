import { useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState, forwardRef } from "react";
import { fetchFullRunSeries } from "../lib/api";
import { type EffectiveTheme, resolveCssColor } from "../lib/colors";
import {
  type ChartDisplayOptions,
  type EChartsInstance,
  computeChartDataSig,
  echarts,
  makeEChartOption,
} from "../lib/echarts";
import { buildChartCsv, downloadTextFile, reportExportFailure } from "../lib/export";
import { fmtVal, normalizeCols } from "../lib/format";
import {
  type ActiveChartItem,
  buildChartSeries,
  getEffectiveCharts,
  groupChartsForTab,
} from "../lib/series";
import {
  type ZoomRange,
  computePanWindow,
  computeWheelZoomFactor,
  computeZoomWindow,
  resolveChartWheelPan,
  resolveWheelZoomDelta,
  resolveWheelZoomIntent,
} from "../lib/zoom";
import type { RunSummary, SeriesPayload } from "../types/api";
import type { ChartSpec, NormalizedDashboardConfig } from "../types/config";

export interface ChartsGridHandle {
  resetAllZoom: () => void;
  resizeAll: () => void;
  focusChart: (specId: string) => void;
}

interface ChartsGridProps {
  activeTab: string;
  runs: RunSummary[];
  selected: string[];
  seriesByRun: Record<string, SeriesPayload>;
  cfg: NormalizedDashboardConfig;
  effectiveTheme: EffectiveTheme;
  smoothing: number;
  rawTraceMax: number;
  cols: string;
  chartHeight: number;
  xScale: "linear" | "log";
  yScale: "linear" | "log";
  collapsedGroups: Set<string>;
  onToggleGroupCollapse: (groupKey: string) => void;
  onHasZoomChange: (hasZoom: boolean) => void;
}

interface ChartEntry {
  spec: ChartSpec;
  chart: EChartsInstance;
  box: HTMLDivElement;
  card: HTMLDivElement;
  cleanup: () => void;
  dataSig: string;
  gridTop: number;
  yZoomRange: ZoomRange | null;
  boxZoomActive: boolean;
  legendSelected: Record<string, boolean> | null;
  lastPointer: { x: number; y: number } | null;
  isPointerInside: boolean;
  isInteracting: boolean;
  pendingUpdate: { option: Record<string, unknown>; dataSig: string } | null;
}

interface PanDragState {
  entry: ChartEntry;
  startX: number;
  startY: number;
  origX: ZoomRange | null;
  origY: ZoomRange | null;
  plotW: number;
  plotH: number;
  moved: boolean;
}

function getPlotRect(entry: ChartEntry) {
  const rect = entry.box.getBoundingClientRect();
  const top = entry.gridTop || 24;
  const left = 56;
  const right = 16;
  const bottom = 24;
  return {
    rect,
    left,
    top,
    width: Math.max(40, rect.width - left - right),
    height: Math.max(40, rect.height - top - bottom),
  };
}

function dispatchSilentZoom(chart: EChartsInstance, batch: Array<Record<string, unknown>>) {
  if (!batch.length) return;
  const payload = batch.length === 1
    ? { type: "dataZoom", ...batch[0], escapeConnect: true }
    : { type: "dataZoom", batch, escapeConnect: true };
  chart.dispatchAction(payload as Parameters<EChartsInstance["dispatchAction"]>[0], { silent: true });
}

interface ChartCardProps {
  item: ActiveChartItem;
  display: ChartDisplayOptions;
  effectiveTheme: EffectiveTheme;
  gridWidthBucket: number;
  onMountEntry: (spec: ChartSpec, card: HTMLDivElement, box: HTMLDivElement) => ChartEntry;
  onUnmountEntry: (specId: string) => void;
  onUpdateEntry: (spec: ChartSpec, series: ActiveChartItem["series"]) => void;
}

function ChartCard({
  item,
  display,
  effectiveTheme,
  gridWidthBucket,
  onMountEntry,
  onUnmountEntry,
  onUpdateEntry,
}: ChartCardProps) {
  const cardRef = useRef<HTMLDivElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const { spec, series } = item;

  let latestText = "";
  if (series.length === 1) {
    const ys = series[0].ys;
    for (let i = ys.length - 1; i >= 0; i--) {
      if (ys[i] !== null) {
        latestText = fmtVal(ys[i], spec.fmt);
        break;
      }
    }
  }

  useEffect(() => {
    const card = cardRef.current;
    const box = boxRef.current;
    if (!card || !box) return;
    onMountEntry(spec, card, box);
    return () => onUnmountEntry(spec.id);
    // Only recreate ECharts instance when chart ID changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [spec.id]);

  useEffect(() => {
    onUpdateEntry(spec, series);
  }, [spec, series, display, effectiveTheme, gridWidthBucket, onUpdateEntry]);

  return (
    <div className="chart-card" data-chart-id={spec.id} ref={cardRef}>
      <div className="chart-head">
        <div className="chart-title">{spec.title}</div>
        <div className="chart-latest">{latestText}</div>
      </div>
      <div className="echart-box" ref={boxRef} />
    </div>
  );
}

export const ChartsGrid = forwardRef<ChartsGridHandle, ChartsGridProps>(function ChartsGrid(
  {
    activeTab,
    runs,
    selected,
    seriesByRun,
    cfg,
    effectiveTheme,
    smoothing,
    rawTraceMax,
    cols,
    chartHeight,
    xScale,
    yScale,
    collapsedGroups,
    onToggleGroupCollapse,
    onHasZoomChange,
  },
  ref,
) {
  const gridRef = useRef<HTMLDivElement>(null);
  const entriesRef = useRef<Map<string, ChartEntry>>(new Map());
  const xZoomRef = useRef<ZoomRange | null>(null);
  const syncingZoomRef = useRef(false);
  const zoomRafRef = useRef(0);
  const offscreenTimerRef = useRef<number | null>(null);
  const pendingZoomRef = useRef<{ entry: ChartEntry | null; syncX: boolean; syncY: boolean } | null>(null);
  const panDragRef = useRef<PanDragState | null>(null);
  const [gridWidthBucket, setGridWidthBucket] = useState(0);

  const selectedRef = useRef(selected);
  selectedRef.current = selected;
  const runsRef = useRef(runs);
  runsRef.current = runs;
  const cfgRef = useRef(cfg);
  cfgRef.current = cfg;

  const displayOptions = useMemo<ChartDisplayOptions>(
    () => ({
      smoothing,
      rawTraceMax,
      xScale,
      yScale,
      zoomRange: xZoomRef.current,
      selected,
      primarySeries: seriesByRun[selected[0]],
    }),
    [smoothing, rawTraceMax, xScale, yScale, selected, seriesByRun],
  );
  const displayRef = useRef(displayOptions);
  displayRef.current = displayOptions;

  const themeRef = useRef(effectiveTheme);
  themeRef.current = effectiveTheme;

  const syncZoomIndicator = useCallback(() => {
    let zoomed = Boolean(xZoomRef.current);
    for (const entry of entriesRef.current.values()) {
      const cardZoomed = !entry.boxZoomActive && (Boolean(xZoomRef.current) || Boolean(entry.yZoomRange));
      entry.box.classList.toggle("zoomed", cardZoomed);
      if (entry.yZoomRange) zoomed = true;
    }
    onHasZoomChange(zoomed);
  }, [onHasZoomChange]);

  const flushAxisZoom = useCallback(
    (entry: ChartEntry | null, syncX: boolean, syncY: boolean, { visibleOnly = false } = {}) => {
      syncingZoomRef.current = true;
      try {
        const sx = xZoomRef.current ? xZoomRef.current.start : 0;
        const ex = xZoomRef.current ? xZoomRef.current.end : 100;
        if (entry && (syncX || syncY)) {
          const batch: Array<Record<string, unknown>> = [];
          if (syncX) batch.push({ dataZoomId: "dzX", start: sx, end: ex });
          if (syncY) {
            const sy = entry.yZoomRange ? entry.yZoomRange.start : 0;
            const ey = entry.yZoomRange ? entry.yZoomRange.end : 100;
            batch.push({ dataZoomId: `dzY_${entry.spec.id}`, start: sy, end: ey });
          }
          dispatchSilentZoom(entry.chart, batch);
        }
        if (syncX) {
          const vh = typeof window !== "undefined" && window.innerHeight ? window.innerHeight : 1200;
          for (const item of entriesRef.current.values()) {
            if (item === entry) continue;
            if (visibleOnly) {
              const rect = item.box.getBoundingClientRect();
              if (rect.bottom < -120 || rect.top > vh + 120) continue;
            }
            dispatchSilentZoom(item.chart, [{ dataZoomId: "dzX", start: sx, end: ex }]);
          }
        }
      } finally {
        syncingZoomRef.current = false;
      }
      syncZoomIndicator();
    },
    [syncZoomIndicator],
  );

  const scheduleAxisZoom = useCallback(
    (entry: ChartEntry | null, nextX: ZoomRange | null | undefined, nextY: ZoomRange | null | undefined) => {
      const hasX = nextX !== undefined;
      const hasY = nextY !== undefined && Boolean(entry);
      if (hasX) xZoomRef.current = nextX;
      if (hasY && entry) entry.yZoomRange = nextY;
      if (!pendingZoomRef.current) {
        pendingZoomRef.current = { entry, syncX: hasX, syncY: hasY };
      } else {
        pendingZoomRef.current.entry = entry || pendingZoomRef.current.entry;
        pendingZoomRef.current.syncX = pendingZoomRef.current.syncX || hasX;
        pendingZoomRef.current.syncY = pendingZoomRef.current.syncY || hasY;
      }
      if (!zoomRafRef.current) {
        zoomRafRef.current = requestAnimationFrame(() => {
          zoomRafRef.current = 0;
          const pending = pendingZoomRef.current;
          pendingZoomRef.current = null;
          if (!pending) return;
          const large = entriesRef.current.size > 6;
          flushAxisZoom(pending.entry, pending.syncX, pending.syncY, { visibleOnly: large });
          if (pending.syncX && large) {
            if (offscreenTimerRef.current != null) window.clearTimeout(offscreenTimerRef.current);
            offscreenTimerRef.current = window.setTimeout(() => {
              offscreenTimerRef.current = null;
              flushAxisZoom(null, true, false, { visibleOnly: false });
            }, 80);
          }
        });
      }
    },
    [flushAxisZoom],
  );

  const resetAllZoom = useCallback(() => {
    if (zoomRafRef.current) {
      cancelAnimationFrame(zoomRafRef.current);
      zoomRafRef.current = 0;
    }
    if (offscreenTimerRef.current != null) {
      window.clearTimeout(offscreenTimerRef.current);
      offscreenTimerRef.current = null;
    }
    pendingZoomRef.current = null;
    syncingZoomRef.current = true;
    try {
      xZoomRef.current = null;
      for (const entry of entriesRef.current.values()) {
        entry.yZoomRange = null;
        entry.box.classList.remove("panning");
        dispatchSilentZoom(entry.chart, [
          { dataZoomId: "dzX", start: 0, end: 100 },
          { dataZoomId: `dzY_${entry.spec.id}`, start: 0, end: 100 },
        ]);
      }
    } finally {
      syncingZoomRef.current = false;
    }
    syncZoomIndicator();
  }, [syncZoomIndicator]);

  const resizeAll = useCallback(() => {
    for (const entry of entriesRef.current.values()) {
      entry.chart.resize();
    }
  }, []);

  const focusChart = useCallback((specId: string) => {
    requestAnimationFrame(() => {
      const card = entriesRef.current.get(specId)?.card;
      if (!card) return;
      card.scrollIntoView?.({ behavior: "smooth", block: "center" });
      card.classList.remove("spotlight");
      void card.offsetWidth;
      card.classList.add("spotlight");
      window.setTimeout(() => card.classList.remove("spotlight"), 1900);
    });
  }, []);

  useImperativeHandle(ref, () => ({ resetAllZoom, resizeAll, focusChart }), [resetAllZoom, resizeAll, focusChart]);

  const applyChartUpdate = useCallback((entry: ChartEntry, update: { option: Record<string, unknown>; dataSig: string }) => {
    entry.chart.setOption(update.option, { notMerge: false, replaceMerge: ["series", "legend", "xAxis", "yAxis"] });
    entry.dataSig = update.dataSig;
    const grid = update.option.grid as { top?: number } | undefined;
    entry.gridTop = grid?.top || 24;
    if (entry.isPointerInside && entry.lastPointer) {
      entry.chart.dispatchAction({ type: "showTip", x: entry.lastPointer.x, y: entry.lastPointer.y });
    }
  }, []);

  useEffect(() => {
    const onPointerMove = (e: PointerEvent) => {
      const drag = panDragRef.current;
      if (!drag) return;
      const dx = e.clientX - drag.startX;
      const dy = e.clientY - drag.startY;
      if (!drag.moved && Math.hypot(dx, dy) > 3) {
        drag.moved = true;
        drag.entry.box.classList.add("panning");
      }
      if (!drag.moved) return;
      const nextX = drag.origX ? computePanWindow(drag.origX, -dx / drag.plotW) : undefined;
      const nextY = drag.origY ? computePanWindow(drag.origY, dy / drag.plotH) : undefined;
      if (nextX !== undefined || nextY !== undefined) {
        scheduleAxisZoom(drag.entry, nextX, nextY);
      }
    };
    const releaseInteractions = () => {
      if (panDragRef.current) {
        panDragRef.current.entry.box.classList.remove("panning");
        panDragRef.current = null;
      }
      for (const entry of entriesRef.current.values()) {
        if (!entry.isInteracting) continue;
        entry.isInteracting = false;
        if (entry.pendingUpdate) {
          const pending = entry.pendingUpdate;
          entry.pendingUpdate = null;
          if (pending.dataSig !== entry.dataSig) {
            applyChartUpdate(entry, pending);
          }
        }
      }
    };
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", releaseInteractions);
    window.addEventListener("pointercancel", releaseInteractions);
    window.addEventListener("blur", releaseInteractions);
    return () => {
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", releaseInteractions);
      window.removeEventListener("pointercancel", releaseInteractions);
      window.removeEventListener("blur", releaseInteractions);
    };
  }, [scheduleAxisZoom, applyChartUpdate]);

  useEffect(() => {
    const norm = normalizeCols(cols);
    if (norm !== "auto") document.documentElement.style.setProperty("--grid-cols", norm);
    else document.documentElement.style.removeProperty("--grid-cols");
    document.documentElement.style.setProperty("--chart-h", `${chartHeight}px`);
    resizeAll();
  }, [cols, chartHeight, resizeAll]);

  useEffect(() => {
    echarts.connect("autospire");
    return () => {
      if (zoomRafRef.current) {
        cancelAnimationFrame(zoomRafRef.current);
        zoomRafRef.current = 0;
      }
      if (offscreenTimerRef.current != null) {
        window.clearTimeout(offscreenTimerRef.current);
        offscreenTimerRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    const grid = gridRef.current;
    if (!grid || typeof ResizeObserver === "undefined") return;
    let raf = 0;
    let lastW = 0;
    let latestBucket = 0;
    const obs = new ResizeObserver(() => {
      const nextW = grid.clientWidth || 0;
      if (nextW <= 0 || Math.abs(nextW - lastW) < 2) return;
      lastW = nextW;
      latestBucket = Math.round(nextW / 40);
      if (!raf) {
        raf = requestAnimationFrame(() => {
          raf = 0;
          resizeAll();
          setGridWidthBucket((prev) => (prev === latestBucket ? prev : latestBucket));
        });
      }
    });
    obs.observe(grid);
    return () => {
      obs.disconnect();
      if (raf) cancelAnimationFrame(raf);
    };
  }, [resizeAll]);

  const exportSingleChartCsv = useCallback(async (spec: ChartSpec) => {
    const sel = [...selectedRef.current];
    const primary = runsRef.current.find((r) => r.id === sel[0]);
    const prefix = sel.length === 1
      ? (primary?.experiment || primary?.id || sel[0])
      : `compare-${sel.length}`;
    const fullByRun: Record<string, SeriesPayload> = {};
    await Promise.all(sel.map(async (runId) => {
      fullByRun[runId] = await fetchFullRunSeries(runId);
    }));
    const s = buildChartSeries(spec, fullByRun, sel, cfgRef.current);
    if (!s.length) return;
    downloadTextFile(`${prefix}-${spec.id}.csv`, buildChartCsv(s), "text/csv;charset=utf-8");
  }, []);

  const exportSingleChartPng = useCallback((spec: ChartSpec) => {
    const entry = entriesRef.current.get(spec.id);
    if (!entry) return;
    const dataUrl = entry.chart.getDataURL({
      type: "png",
      pixelRatio: 2,
      backgroundColor: resolveCssColor("--bg-card"),
    });
    const a = document.createElement("a");
    a.href = dataUrl;
    a.download = `${spec.id}.png`;
    document.body.appendChild(a);
    a.click();
    a.parentNode?.removeChild(a);
  }, []);

  const handleMountEntry = useCallback(
    (spec: ChartSpec, card: HTMLDivElement, box: HTMLDivElement): ChartEntry => {
      const chart = echarts.init(box, undefined, { renderer: "canvas" });
      chart.group = "autospire";
      const entry: ChartEntry = {
        spec,
        chart,
        box,
        card,
        cleanup: () => {},
        dataSig: "",
        gridTop: 24,
        yZoomRange: null,
        boxZoomActive: false,
        legendSelected: null,
        lastPointer: null,
        isPointerInside: false,
        isInteracting: false,
        pendingUpdate: null,
      };
      const onPointerMove = (e: PointerEvent) => {
        const rect = box.getBoundingClientRect();
        entry.isPointerInside = true;
        entry.lastPointer = { x: e.clientX - rect.left, y: e.clientY - rect.top };
      };
      const onPointerLeave = () => {
        entry.isPointerInside = false;
        entry.lastPointer = null;
      };
      const onPointerDown = (e: PointerEvent) => {
        entry.isInteracting = true;
        if ((e.button === 0 || e.button === 1) && !entry.boxZoomActive && (xZoomRef.current || entry.yZoomRange)) {
          const plot = getPlotRect(entry);
          const lx = e.clientX - plot.rect.left;
          const ly = e.clientY - plot.rect.top;
          if (lx >= plot.left && lx <= plot.left + plot.width && ly >= plot.top && ly <= plot.top + plot.height) {
            if (e.button === 1) e.preventDefault();
            panDragRef.current = {
              entry,
              startX: e.clientX,
              startY: e.clientY,
              origX: xZoomRef.current ? { ...xZoomRef.current } : null,
              origY: entry.yZoomRange ? { ...entry.yZoomRange } : null,
              plotW: plot.width,
              plotH: plot.height,
              moved: false,
            };
          }
        }
      };
      const onWheel = (e: WheelEvent) => {
        const plot = getPlotRect(entry);
        const intent = resolveWheelZoomIntent(e);
        if (intent) {
          e.preventDefault();
          const zoomDelta = resolveWheelZoomDelta(e);
          if (Math.abs(zoomDelta) < 1e-6) return;
          const factor = computeWheelZoomFactor(zoomDelta);
          const xFrac = (e.clientX - plot.rect.left - plot.left) / plot.width;
          const yFrac = 1 - (e.clientY - plot.rect.top - plot.top) / plot.height;
          const nextX = intent.zoomX ? computeZoomWindow(xZoomRef.current, factor, xFrac) : undefined;
          const nextY = intent.zoomY ? computeZoomWindow(entry.yZoomRange, factor, yFrac) : undefined;
          scheduleAxisZoom(entry, nextX, nextY);
          return;
        }
        const { dx, dy } = resolveChartWheelPan(e, {
          hasXZoom: Boolean(xZoomRef.current),
          hasYZoom: Boolean(entry.yZoomRange),
        });
        let nextX: ZoomRange | null | undefined;
        let nextY: ZoomRange | null | undefined;
        if (xZoomRef.current && Math.abs(dx) > 0.5) {
          const candX = computePanWindow(xZoomRef.current, dx / plot.width);
          if (candX && Math.abs(candX.start - xZoomRef.current.start) > 1e-4) nextX = candX;
        }
        if (entry.yZoomRange && Math.abs(dy) > 0.5) {
          const candY = computePanWindow(entry.yZoomRange, -dy / plot.height);
          if (candY && Math.abs(candY.start - entry.yZoomRange.start) > 1e-4) nextY = candY;
        }
        if (nextX !== undefined && nextY === undefined && !e.shiftKey && Math.abs(dy) > Math.abs(dx) * 1.5) {
          nextX = undefined;
        }
        if (nextY !== undefined && nextX === undefined && Math.abs(dx) > Math.abs(dy) * 1.5) {
          nextY = undefined;
        }
        if (nextX !== undefined || nextY !== undefined) {
          e.preventDefault();
          scheduleAxisZoom(entry, nextX, nextY);
        }
      };

      let lastGestureScale = 1;
      const onGestureStart = (e: Event) => {
        e.preventDefault();
        lastGestureScale = Number((e as unknown as { scale?: number }).scale) || 1;
      };
      const onGestureChange = (e: Event) => {
        e.preventDefault();
        const ge = e as unknown as { scale?: number; clientX?: number; clientY?: number };
        const scaleNow = Number(ge.scale) || 1;
        const ratio = scaleNow / (lastGestureScale || 1);
        lastGestureScale = scaleNow;
        if (!Number.isFinite(ratio) || ratio <= 0 || Math.abs(ratio - 1) < 1e-4) return;
        const plot = getPlotRect(entry);
        const xFrac = typeof ge.clientX === "number" && Number.isFinite(ge.clientX)
          ? (ge.clientX - plot.rect.left - plot.left) / plot.width
          : 0.5;
        const yFrac = typeof ge.clientY === "number" && Number.isFinite(ge.clientY)
          ? 1 - (ge.clientY - plot.rect.top - plot.top) / plot.height
          : 0.5;
        const factor = 1 / ratio;
        scheduleAxisZoom(
          entry,
          computeZoomWindow(xZoomRef.current, factor, xFrac),
          computeZoomWindow(entry.yZoomRange, factor, yFrac),
        );
      };
      const onGestureEnd = (e: Event) => {
        e.preventDefault();
        lastGestureScale = 1;
      };
      const onDblClick = () => {
        if (xZoomRef.current || Array.from(entriesRef.current.values()).some((en) => Boolean(en.yZoomRange))) {
          resetAllZoom();
        }
      };

      box.addEventListener("pointermove", onPointerMove);
      box.addEventListener("pointerleave", onPointerLeave);
      box.addEventListener("pointerdown", onPointerDown);
      box.addEventListener("wheel", onWheel, { passive: false, capture: true });
      box.addEventListener("gesturestart", onGestureStart, { passive: false });
      box.addEventListener("gesturechange", onGestureChange, { passive: false });
      box.addEventListener("gestureend", onGestureEnd, { passive: false });
      box.addEventListener("dblclick", onDblClick);

      entry.cleanup = () => {
        box.removeEventListener("pointermove", onPointerMove);
        box.removeEventListener("pointerleave", onPointerLeave);
        box.removeEventListener("pointerdown", onPointerDown);
        box.removeEventListener("wheel", onWheel, { capture: true });
        box.removeEventListener("gesturestart", onGestureStart);
        box.removeEventListener("gesturechange", onGestureChange);
        box.removeEventListener("gestureend", onGestureEnd);
        box.removeEventListener("dblclick", onDblClick);
      };

      chart.on("takeGlobalCursor", (ev: unknown) => {
        const e = ev as { key?: string; dataZoomSelectActive?: boolean } | null;
        entry.boxZoomActive = Boolean(e && e.key === "dataZoomSelect" && e.dataZoomSelectActive);
        syncZoomIndicator();
      });
      chart.on("legendselectchanged", (ev: unknown) => {
        const e = ev as { selected?: Record<string, boolean> } | null;
        entry.legendSelected = e?.selected || null;
      });
      chart.on("datazoom", () => {
        if (syncingZoomRef.current) return;
        const opt = chart.getOption() as { dataZoom?: Array<{ id?: string; start?: number; end?: number; xAxisIndex?: unknown; yAxisIndex?: unknown }> };
        const dzList = Array.isArray(opt?.dataZoom) ? opt.dataZoom : [];
        let sawX = false;
        for (const dz of dzList) {
          if (typeof dz.start !== "number" || typeof dz.end !== "number") continue;
          const zoomed = dz.start > 0.25 || dz.end < 99.75;
          const nextRange = zoomed ? { start: dz.start, end: dz.end } : null;
          if (dz.id === "dzX" || dz.xAxisIndex === 0 || (Array.isArray(dz.xAxisIndex) && dz.xAxisIndex.includes(0))) {
            xZoomRef.current = nextRange;
            sawX = true;
          } else if (dz.id === `dzY_${spec.id}` || dz.yAxisIndex === 0 || (Array.isArray(dz.yAxisIndex) && dz.yAxisIndex.includes(0))) {
            entry.yZoomRange = nextRange;
          }
        }
        syncingZoomRef.current = true;
        queueMicrotask(() => {
          try {
            if (sawX) {
              const sx = xZoomRef.current ? xZoomRef.current.start : 0;
              const ex = xZoomRef.current ? xZoomRef.current.end : 100;
              for (const other of entriesRef.current.values()) {
                if (other === entry) continue;
                const oy = other.yZoomRange;
                dispatchSilentZoom(other.chart, [
                  { dataZoomId: "dzX", start: sx, end: ex },
                  { dataZoomId: `dzY_${other.spec.id}`, start: oy ? oy.start : 0, end: oy ? oy.end : 100 },
                ]);
              }
            }
          } finally {
            syncingZoomRef.current = false;
          }
          syncZoomIndicator();
        });
      });

      entriesRef.current.set(spec.id, entry);
      syncZoomIndicator();
      return entry;
    },
    [scheduleAxisZoom, resetAllZoom, syncZoomIndicator],
  );

  const handleUnmountEntry = useCallback((specId: string) => {
    const entry = entriesRef.current.get(specId);
    if (!entry) return;
    entry.cleanup();
    if (panDragRef.current?.entry === entry) {
      panDragRef.current = null;
    }
    if (pendingZoomRef.current?.entry === entry) {
      pendingZoomRef.current.entry = null;
    }
    try { entry.chart.dispose(); } catch { /* ignore */ }
    entriesRef.current.delete(specId);
  }, []);

  const handleUpdateEntry = useCallback(
    (spec: ChartSpec, series: ActiveChartItem["series"]) => {
      const entry = entriesRef.current.get(spec.id);
      if (!entry) return;
      const isMobile = typeof window !== "undefined" && Boolean(window.matchMedia?.("(max-width: 900px)").matches);
      const containerWidth = entry.box.clientWidth || gridRef.current?.clientWidth || 0;
      const widthBucket = Math.round(containerWidth / 40);
      const display = { ...displayRef.current, zoomRange: xZoomRef.current };
      const dataSig = computeChartDataSig(spec, series, themeRef.current, isMobile, widthBucket, display);
      if (entry.dataSig === dataSig) {
        entry.pendingUpdate = null;
        return;
      }
      const isInitial = !entry.dataSig;
      const option = makeEChartOption(spec, series, display, {
        includeDataZoom: isInitial,
        legendSelected: entry.legendSelected,
        containerWidth,
        yZoomRange: entry.yZoomRange,
        isMobile,
        onExportCsv: () => { exportSingleChartCsv(spec).catch(reportExportFailure); },
        onExportPng: () => exportSingleChartPng(spec),
      });
      if (isInitial) {
        entry.chart.setOption(option, true);
        entry.dataSig = dataSig;
        const grid = option.grid as { top?: number } | undefined;
        entry.gridTop = grid?.top || 24;
      } else if (entry.isInteracting) {
        entry.pendingUpdate = { option, dataSig };
      } else {
        entry.pendingUpdate = null;
        applyChartUpdate(entry, { option, dataSig });
      }
    },
    [applyChartUpdate, exportSingleChartCsv, exportSingleChartPng],
  );

  const activeItems = useMemo<ActiveChartItem[]>(() => {
    if (!selected.length) return [];
    const allCharts = getEffectiveCharts(cfg, selected, seriesByRun);
    const specs = activeTab === "overview"
      ? allCharts.filter((c) => c.overview)
      : allCharts.filter((c) => c.tab === activeTab);
    const out: ActiveChartItem[] = [];
    for (const spec of specs) {
      const s = buildChartSeries(spec, seriesByRun, selected, cfg);
      if (s.length) out.push({ spec, series: s });
    }
    return out;
  }, [activeTab, cfg, selected, seriesByRun]);

  const { grouped, groups } = useMemo(
    () => groupChartsForTab(activeTab, activeItems, cfg),
    [activeTab, activeItems, cfg],
  );

  const colsFixed = normalizeCols(cols) !== "auto";

  if (!selected.length) {
    return <div className="charts-grid" id="chartsGrid" ref={gridRef}><div className="empty">请先选择实验</div></div>;
  }
  if (!activeItems.length) {
    return <div className="charts-grid" id="chartsGrid" ref={gridRef}><div className="empty">暂无数据</div></div>;
  }

  return (
    <div
      className={`charts-grid${grouped ? " grouped" : ""}${colsFixed ? " cols-fixed" : ""}`}
      id="chartsGrid"
      ref={gridRef}
    >
      {grouped ? (
        groups.map((group) => {
          const isCollapsed = collapsedGroups.has(group.key);
          return (
            <section
              key={group.key}
              className={`chart-group${isCollapsed ? " collapsed" : ""}`}
              data-group-key={group.key}
            >
              <button
                type="button"
                className="chart-group-head"
                aria-expanded={!isCollapsed}
                onClick={() => {
                  onToggleGroupCollapse(group.key);
                  if (isCollapsed) requestAnimationFrame(resizeAll);
                }}
              >
                <svg className="chart-group-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="m6 9 6 6 6-6" />
                </svg>
                <span className="chart-group-title">{group.label}</span>
                <span className="chart-group-count">{group.items.length}</span>
                <span className="chart-group-rule" aria-hidden="true" />
              </button>
              <div className={`chart-group-grid charts-grid${colsFixed ? " cols-fixed" : ""}`}>
                {group.items.map((item) => (
                  <ChartCard
                    key={item.spec.id}
                    item={item}
                    display={displayOptions}
                    effectiveTheme={effectiveTheme}
                    gridWidthBucket={gridWidthBucket}
                    onMountEntry={handleMountEntry}
                    onUnmountEntry={handleUnmountEntry}
                    onUpdateEntry={handleUpdateEntry}
                  />
                ))}
              </div>
            </section>
          );
        })
      ) : (
        activeItems.map((item) => (
          <ChartCard
            key={item.spec.id}
            item={item}
            display={displayOptions}
            effectiveTheme={effectiveTheme}
            gridWidthBucket={gridWidthBucket}
            onMountEntry={handleMountEntry}
            onUnmountEntry={handleUnmountEntry}
            onUpdateEntry={handleUpdateEntry}
          />
        ))
      )}
    </div>
  );
});
