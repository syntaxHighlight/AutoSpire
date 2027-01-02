import { type RefObject, useCallback, useEffect, useRef } from "react";
import type { EChartsInstance } from "../lib/echarts";
import { type ZoomRange, computePanWindow } from "../lib/zoom";
import type { ChartSpec } from "../types/config";

export interface ChartEntry {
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

export function getPlotRect(entry: ChartEntry) {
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

interface UseChartZoomSyncParams {
  entriesRef: RefObject<Map<string, ChartEntry>>;
  onHasZoomChange: (hasZoom: boolean) => void;
  applyChartUpdate: (entry: ChartEntry, update: { option: Record<string, unknown>; dataSig: string }) => void;
}

export function useChartZoomSync({
  entriesRef,
  onHasZoomChange,
  applyChartUpdate,
}: UseChartZoomSyncParams) {
  const xZoomRef = useRef<ZoomRange | null>(null);
  const syncingZoomRef = useRef(false);
  const zoomRafRef = useRef(0);
  const offscreenTimerRef = useRef<number | null>(null);
  const pendingZoomRef = useRef<{ entry: ChartEntry | null; syncX: boolean; syncY: boolean } | null>(null);
  const panDragRef = useRef<PanDragState | null>(null);

  const syncZoomIndicator = useCallback(() => {
    let zoomed = Boolean(xZoomRef.current);
    for (const entry of entriesRef.current.values()) {
      const cardZoomed = !entry.boxZoomActive && (Boolean(xZoomRef.current) || Boolean(entry.yZoomRange));
      entry.box.classList.toggle("zoomed", cardZoomed);
      if (entry.yZoomRange) zoomed = true;
    }
    onHasZoomChange(zoomed);
  }, [entriesRef, onHasZoomChange]);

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
    [entriesRef, syncZoomIndicator],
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
    [entriesRef, flushAxisZoom],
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
  }, [entriesRef, syncZoomIndicator]);

  const startPanDrag = useCallback((entry: ChartEntry, e: PointerEvent) => {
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
  }, []);

  const handleDataZoom = useCallback(
    (entry: ChartEntry) => {
      if (syncingZoomRef.current) return;
      const opt = entry.chart.getOption() as {
        dataZoom?: Array<{ id?: string; start?: number; end?: number; xAxisIndex?: unknown; yAxisIndex?: unknown }>;
      };
      const dzList = Array.isArray(opt?.dataZoom) ? opt.dataZoom : [];
      let sawX = false;
      for (const dz of dzList) {
        if (typeof dz.start !== "number" || typeof dz.end !== "number") continue;
        const zoomed = dz.start > 0.25 || dz.end < 99.75;
        const nextRange = zoomed ? { start: dz.start, end: dz.end } : null;
        if (dz.id === "dzX" || dz.xAxisIndex === 0 || (Array.isArray(dz.xAxisIndex) && dz.xAxisIndex.includes(0))) {
          xZoomRef.current = nextRange;
          sawX = true;
        } else if (
          dz.id === `dzY_${entry.spec.id}`
          || dz.yAxisIndex === 0
          || (Array.isArray(dz.yAxisIndex) && dz.yAxisIndex.includes(0))
        ) {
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
    },
    [entriesRef, syncZoomIndicator],
  );

  const clearEntryZoom = useCallback((entry: ChartEntry) => {
    if (panDragRef.current?.entry === entry) {
      panDragRef.current = null;
    }
    if (pendingZoomRef.current?.entry === entry) {
      pendingZoomRef.current.entry = null;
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
  }, [entriesRef, scheduleAxisZoom, applyChartUpdate]);

  useEffect(() => {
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

  return {
    xZoomRef,
    syncZoomIndicator,
    scheduleAxisZoom,
    resetAllZoom,
    startPanDrag,
    handleDataZoom,
    clearEntryZoom,
  };
}
