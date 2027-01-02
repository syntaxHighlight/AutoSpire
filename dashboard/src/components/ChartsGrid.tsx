import { forwardRef, useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";
import { type ChartEntry, getPlotRect, useChartZoomSync } from "../hooks/useChartZoomSync";
import { fetchFullRunSeries } from "../lib/api";
import { type EffectiveTheme, resolveCssColor } from "../lib/colors";
import {
  type ChartDisplayOptions,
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
  attachPinchZoomListeners,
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
  const [gridWidthBucket, setGridWidthBucket] = useState(0);

  const selectedRef = useRef(selected);
  selectedRef.current = selected;
  const runsRef = useRef(runs);
  runsRef.current = runs;
  const cfgRef = useRef(cfg);
  cfgRef.current = cfg;

  const applyChartUpdate = useCallback((entry: ChartEntry, update: { option: Record<string, unknown>; dataSig: string }) => {
    entry.chart.setOption(update.option, { notMerge: false, replaceMerge: ["series", "legend", "xAxis", "yAxis"] });
    entry.dataSig = update.dataSig;
    const grid = update.option.grid as { top?: number } | undefined;
    entry.gridTop = grid?.top || 24;
    if (entry.isPointerInside && entry.lastPointer) {
      entry.chart.dispatchAction({ type: "showTip", x: entry.lastPointer.x, y: entry.lastPointer.y });
    }
  }, []);

  const {
    xZoomRef,
    syncZoomIndicator,
    scheduleAxisZoom,
    resetAllZoom,
    startPanDrag,
    handleDataZoom,
    clearEntryZoom,
  } = useChartZoomSync({ entriesRef, onHasZoomChange, applyChartUpdate });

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
    [smoothing, rawTraceMax, xScale, yScale, selected, seriesByRun, xZoomRef],
  );
  const displayRef = useRef(displayOptions);
  displayRef.current = displayOptions;

  const themeRef = useRef(effectiveTheme);
  themeRef.current = effectiveTheme;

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

  useEffect(() => {
    const norm = normalizeCols(cols);
    if (norm !== "auto") document.documentElement.style.setProperty("--grid-cols", norm);
    else document.documentElement.style.removeProperty("--grid-cols");
    document.documentElement.style.setProperty("--chart-h", `${chartHeight}px`);
    resizeAll();
  }, [cols, chartHeight, resizeAll]);

  useEffect(() => {
    echarts.connect("autospire");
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
        startPanDrag(entry, e);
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

      const detachPinch = attachPinchZoomListeners(box, ({ ratio, clientX, clientY }) => {
        const plot = getPlotRect(entry);
        const xFrac = clientX !== null ? (clientX - plot.rect.left - plot.left) / plot.width : 0.5;
        const yFrac = clientY !== null ? 1 - (clientY - plot.rect.top - plot.top) / plot.height : 0.5;
        const factor = 1 / ratio;
        scheduleAxisZoom(
          entry,
          computeZoomWindow(xZoomRef.current, factor, xFrac),
          computeZoomWindow(entry.yZoomRange, factor, yFrac),
        );
      });

      const onDblClick = () => {
        if (xZoomRef.current || Array.from(entriesRef.current.values()).some((en) => Boolean(en.yZoomRange))) {
          resetAllZoom();
        }
      };

      box.addEventListener("pointermove", onPointerMove);
      box.addEventListener("pointerleave", onPointerLeave);
      box.addEventListener("pointerdown", onPointerDown);
      box.addEventListener("wheel", onWheel, { passive: false, capture: true });
      box.addEventListener("dblclick", onDblClick);

      entry.cleanup = () => {
        detachPinch();
        box.removeEventListener("pointermove", onPointerMove);
        box.removeEventListener("pointerleave", onPointerLeave);
        box.removeEventListener("pointerdown", onPointerDown);
        box.removeEventListener("wheel", onWheel, { capture: true });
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
      chart.on("datazoom", () => handleDataZoom(entry));

      entriesRef.current.set(spec.id, entry);
      syncZoomIndicator();
      return entry;
    },
    [scheduleAxisZoom, resetAllZoom, startPanDrag, handleDataZoom, syncZoomIndicator, xZoomRef],
  );

  const handleUnmountEntry = useCallback((specId: string) => {
    const entry = entriesRef.current.get(specId);
    if (!entry) return;
    entry.cleanup();
    clearEntryZoom(entry);
    try { entry.chart.dispose(); } catch { /* ignore */ }
    entriesRef.current.delete(specId);
  }, [clearEntryZoom]);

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
    [applyChartUpdate, exportSingleChartCsv, exportSingleChartPng, xZoomRef],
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
