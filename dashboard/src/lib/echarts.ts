import * as echarts from "echarts/core";
import { BarChart, LineChart } from "echarts/charts";
import {
  DataZoomComponent,
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  ToolboxComponent,
  TooltipComponent,
} from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { SeriesPayload } from "../types/api";
import type { ChartSpec } from "../types/config";
import { resolveCssColor } from "./colors";
import { escHtml, fmtVal } from "./format";
import { type ChartSeriesItem, ema, lttbIndices } from "./series";
import type { ZoomRange } from "./zoom";

echarts.use([
  LineChart,
  BarChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  DataZoomComponent,
  ToolboxComponent,
  MarkLineComponent,
  CanvasRenderer,
]);

export { echarts };
export type EChartsInstance = echarts.ECharts;

export interface ChartDisplayOptions {
  smoothing: number;
  rawTraceMax: number;
  xScale: "linear" | "log";
  yScale: "linear" | "log";
  zoomRange: ZoomRange | null;
  selected: string[];
  primarySeries?: SeriesPayload;
}

export function getChartAdjustmentMarks(
  primarySeries: SeriesPayload | undefined,
  selectedCount: number,
): Array<{ round: number; note: string }> {
  if (!primarySeries || !Array.isArray(primarySeries.adjustments) || selectedCount !== 1) {
    return [];
  }
  return primarySeries.adjustments
    .filter(
      (a): a is typeof a & { round: number } =>
        typeof a.round === "number"
        && Number.isFinite(a.round)
        && a.round > 0
        && ((Array.isArray(a.changes) && a.changes.length > 0) || Boolean(a.note)),
    )
    .map((a) => ({ round: a.round, note: typeof a.note === "string" ? a.note : "" }));
}

export function computeChartDataSig(
  spec: ChartSpec,
  series: ChartSeriesItem[],
  theme: string,
  isMobile: boolean,
  widthBucket: number,
  display: ChartDisplayOptions,
): string {
  const adjMarks = getChartAdjustmentMarks(display.primarySeries, display.selected.length);
  const parts: string[] = [
    JSON.stringify([
      spec.id,
      spec.kind || "",
      spec.title || "",
      spec.fmt || "",
      spec.smoothable === false ? 0 : 1,
      spec.y_min ?? null,
      spec.y_bounds || null,
      theme,
      isMobile ? 1 : 0,
      widthBucket,
      display.smoothing,
      display.rawTraceMax,
      display.xScale,
      display.yScale,
      display.selected,
      adjMarks,
    ]),
  ];
  for (const s of series) {
    const xs = Array.isArray(s.xs) ? s.xs : [];
    const ys = Array.isArray(s.ys) ? s.ys : [];
    const xOut = xs.map((x) => (typeof x === "number" && Number.isFinite(x) ? String(x) : "!"));
    const yOut = ys.map((y) => (typeof y === "number" && Number.isFinite(y) ? String(y) : ""));
    parts.push(
      JSON.stringify([s.label ?? "", s.color ?? "", s.points ? 1 : 0, xs.length, ys.length]),
      xOut.join(","),
      yOut.join(","),
    );
  }
  return parts.join("\x1f");
}

export function estimateLegendRows(names: string[], availableWidth: number): number {
  if (!names || names.length <= 1) return 0;
  const maxW = Math.max(120, availableWidth || 300);
  let rows = 1;
  let curW = 0;
  for (const name of names) {
    let textW = 0;
    for (const ch of String(name)) {
      textW += ch.charCodeAt(0) > 127 ? 11.5 : 6.6;
    }
    const itemW = 12 + 5 + textW + 10;
    if (curW > 0 && curW + itemW > maxW) {
      rows++;
      curW = itemW;
    } else {
      curW += itemW;
    }
  }
  return rows;
}

export interface YAxisConfig {
  type: "value" | "log";
  logBase?: number;
  scale: boolean;
  min: (v: { min: number; max: number }) => number | undefined;
  max: (v: { min: number; max: number }) => number | undefined;
  minInterval?: number;
  axisLine: { show: false };
  axisLabel: { color: string; fontSize: number; formatter: (v: number) => string };
  axisPointer: { label: { formatter: (p: { value: number }) => string } };
  splitLine: { lineStyle: { color: string } };
}

export function buildYAxis(
  spec: Pick<ChartSpec, "fmt" | "y_bounds" | "y_min" | "y_max">,
  mutedCol: string,
  gridCol: string,
  { log = false } = {},
): YAxisConfig {
  if (log) {
    return {
      type: "log",
      logBase: 10,
      scale: true,
      min: (v) => (Number.isFinite(v.min) && v.min > 0 ? v.min * 0.85 : undefined),
      max: (v) => (Number.isFinite(v.max) && v.max > 0 ? v.max * 1.15 : undefined),
      axisLine: { show: false },
      axisLabel: { color: mutedCol, fontSize: 10, formatter: (v) => fmtVal(v, spec.fmt) },
      axisPointer: { label: { formatter: (p) => fmtVal(p.value, spec.fmt) } },
      splitLine: { lineStyle: { color: gridCol } },
    };
  }
  const bounds: [number, number] | null = Array.isArray(spec.y_bounds) && spec.y_bounds.length === 2
    ? spec.y_bounds
    : (spec.fmt === "pct" ? [0, 1] : null);
  const hardMin = typeof spec.y_min === "number" ? spec.y_min : null;
  const hardMax = typeof spec.y_max === "number" ? spec.y_max : null;
  const clampLo = (padded: number, dataMin: number) => {
    let r = padded;
    if (bounds != null && dataMin >= bounds[0] && r < bounds[0]) r = bounds[0];
    if (hardMin != null && dataMin >= hardMin && r < hardMin) r = hardMin;
    return Math.min(r, dataMin);
  };
  const clampHi = (padded: number, dataMax: number) => {
    let r = padded;
    if (bounds != null && dataMax <= bounds[1] && r > bounds[1]) r = bounds[1];
    if (hardMax != null && dataMax <= hardMax && r > hardMax) r = hardMax;
    return Math.max(r, dataMax);
  };
  return {
    type: "value",
    scale: true,
    min: (v) => {
      if (!Number.isFinite(v.min) || !Number.isFinite(v.max)) return hardMin ?? (bounds ? bounds[0] : 0);
      const span = v.max - v.min;
      if (span <= 1e-12) {
        if (hardMin != null && v.min >= hardMin) return hardMin;
        if (v.min === 0) return clampLo(0, 0);
        const pad = Math.max(Math.abs(v.min) * 0.15, 1e-6);
        return clampLo(v.min - pad, v.min);
      }
      return clampLo(v.min - span * 0.1, v.min);
    },
    max: (v) => {
      if (!Number.isFinite(v.min) || !Number.isFinite(v.max)) return hardMax ?? (bounds ? bounds[1] : 1);
      const span = v.max - v.min;
      if (span <= 1e-12) {
        if (v.max === 0) return clampHi(bounds ? Math.min(bounds[1], 0.1) : 1, 0);
        if (hardMin === 0 && v.max > 0) return clampHi(v.max * 1.25, v.max);
        const pad = Math.max(Math.abs(v.max) * 0.15, 1e-6);
        return clampHi(v.max + pad, v.max);
      }
      return clampHi(v.max + span * 0.1, v.max);
    },
    axisLine: { show: false },
    ...(spec.fmt === "int" ? { minInterval: 1 } : {}),
    axisLabel: { color: mutedCol, fontSize: 10, formatter: (v) => fmtVal(v, spec.fmt) },
    axisPointer: { label: { formatter: (p) => fmtVal(p.value, spec.fmt) } },
    splitLine: { lineStyle: { color: gridCol } },
  };
}

export interface MakeEChartParams {
  includeDataZoom?: boolean;
  legendSelected?: Record<string, boolean> | null;
  containerWidth?: number;
  yZoomRange?: ZoomRange | null;
  isMobile?: boolean;
  onExportCsv?: () => void;
  onExportPng?: () => void;
}

interface ChartThemeColors {
  textCol: string;
  mutedCol: string;
  gridCol: string;
  borderCol: string;
  tipBg: string;
  accentCol: string;
}

interface CommonChromeParams {
  colors: ChartThemeColors;
  legendNames: string[];
  legendSelected: Record<string, boolean> | null;
  legendItemHeight: number;
  containerWidth: number;
  isMobile: boolean;
  axisPointer: Record<string, unknown>;
  tooltipFormatter: (params: Array<{ axisValue?: unknown; value?: unknown; marker?: string; seriesName?: string }>) => string;
  includeBoxZoom: boolean;
  onExportCsv?: () => void;
  onExportPng?: () => void;
}

function resolveChartThemeColors(): ChartThemeColors {
  const [textCol, mutedCol, gridCol, borderCol, tipBg, accentCol] = [
    "--text", "--muted", "--grid", "--border", "--tooltip-bg", "--accent",
  ].map(resolveCssColor);
  return { textCol, mutedCol, gridCol, borderCol, tipBg, accentCol };
}

function buildInsideDataZoom(
  id: string,
  axisKey: "xAxisIndex" | "yAxisIndex",
  range: ZoomRange | null,
): Record<string, unknown> {
  return {
    id,
    type: "inside",
    [axisKey]: 0,
    filterMode: "none",
    zoomOnMouseWheel: false,
    moveOnMouseMove: false,
    moveOnMouseWheel: false,
    start: range ? range.start : 0,
    end: range ? range.end : 100,
  };
}

export function buildCommonChrome({
  colors,
  legendNames,
  legendSelected,
  legendItemHeight,
  containerWidth,
  isMobile,
  axisPointer,
  tooltipFormatter,
  includeBoxZoom,
  onExportCsv,
  onExportPng,
}: CommonChromeParams): Record<string, unknown> {
  const { textCol, mutedCol, borderCol, tipBg, accentCol } = colors;
  const showLegend = legendNames.length > 1;
  const availW = Math.max(120, (containerWidth || (isMobile ? 340 : 480)) - 92);
  const legendRows = showLegend ? estimateLegendRows(legendNames, availW) : 0;

  return {
    backgroundColor: "transparent",
    animation: false,
    tooltip: {
      trigger: "axis",
      axisPointer,
      backgroundColor: tipBg,
      borderColor: borderCol,
      borderWidth: 1,
      padding: [8, 10],
      extraCssText: "border-radius:8px;box-shadow:0 8px 24px rgba(0,0,0,0.28);",
      textStyle: { color: textCol, fontSize: 11.5 },
      formatter: tooltipFormatter,
    },
    legend: showLegend
      ? {
          show: true,
          type: "plain",
          top: 0,
          left: 0,
          width: availW,
          itemWidth: 10,
          itemHeight: legendItemHeight,
          itemGap: 8,
          textStyle: { color: mutedCol, fontSize: 11 },
          data: legendNames,
          ...(legendSelected ? { selected: legendSelected } : {}),
        }
      : { show: false },
    toolbox: {
      right: 2,
      top: -4,
      itemSize: 12,
      iconStyle: { borderColor: mutedCol, opacity: 0.65 },
      emphasis: { iconStyle: { borderColor: accentCol || textCol, opacity: 1 } },
      feature: {
        ...(includeBoxZoom
          ? { dataZoom: { xAxisIndex: 0, yAxisIndex: 0, title: { zoom: "框选双轴缩放", back: "还原缩放" } } }
          : {}),
        myExportData: {
          show: true,
          title: "导出指标 CSV",
          icon: "path://M4 4h16v16H4z M4 10h16 M10 4v16",
          onclick: () => onExportCsv?.(),
        },
        mySaveImage: {
          show: true,
          title: "导出图片",
          icon: "path://M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4 M7 10l5 5 5-5 M12 15V3",
          onclick: () => onExportPng?.(),
        },
      },
    },
    grid: { left: 56, right: 16, top: showLegend ? legendRows * 20 + 14 : 20, bottom: 24 },
  };
}

export function buildStackBarOption(
  spec: ChartSpec,
  series: ChartSeriesItem[],
  display: ChartDisplayOptions,
  colors: ChartThemeColors,
  {
    includeDataZoom = true,
    legendSelected = null,
    containerWidth = 0,
    isMobile = false,
    onExportCsv,
    onExportPng,
  }: MakeEChartParams = {},
): Record<string, unknown> {
  const { mutedCol, gridCol, borderCol } = colors;
  const baseXs = series.length && Array.isArray(series[0].xs) ? series[0].xs : [];
  const maxBars = isMobile ? 60 : 140;
  let barIdx: number[];
  if (baseXs.length <= maxBars) {
    barIdx = baseXs.map((_, i) => i);
  } else {
    barIdx = [];
    const stride = (baseXs.length - 1) / (maxBars - 1);
    let prev = -1;
    for (let k = 0; k < maxBars; k++) {
      const idx = k === maxBars - 1 ? baseXs.length - 1 : Math.round(k * stride);
      if (idx !== prev) { barIdx.push(idx); prev = idx; }
    }
  }

  const categories = barIdx.map((i) => `R${baseXs[i]}`);
  const legendNames: string[] = [];
  const ecSeries: Record<string, unknown>[] = [];
  for (const s of series) {
    const color = resolveCssColor(s.color);
    legendNames.push(s.label);
    ecSeries.push({
      name: s.label,
      type: "bar",
      stack: s.stack || "outcome",
      animation: false,
      barMaxWidth: 26,
      itemStyle: { color },
      emphasis: { focus: "series" },
      data: barIdx.map((i) => {
        const v = s.ys[i];
        return v != null && Number.isFinite(v) ? v : null;
      }),
    });
  }

  const chrome = buildCommonChrome({
    colors,
    legendNames,
    legendSelected,
    legendItemHeight: 8,
    containerWidth,
    isMobile,
    axisPointer: { type: "shadow" },
    tooltipFormatter: (params) => {
      if (!Array.isArray(params) || !params.length) return "";
      const lines = [`<div style="font-weight:700;margin-bottom:4px">${escHtml(params[0].axisValue)}</div>`];
      for (const p of params) {
        const v = Array.isArray(p.value) ? p.value[1] : p.value;
        lines.push(`<div style="display:flex;justify-content:space-between;gap:14px"><span>${p.marker ?? ""}${escHtml(p.seriesName)}</span><strong style="font-variant-numeric:tabular-nums">${fmtVal(v, spec.fmt || "pct")}</strong></div>`);
      }
      return lines.join("");
    },
    includeBoxZoom: false,
    onExportCsv,
    onExportPng,
  });

  return {
    ...chrome,
    xAxis: {
      type: "category",
      data: categories,
      axisLine: { lineStyle: { color: borderCol } },
      axisLabel: { color: mutedCol, fontSize: 10 },
      splitLine: { show: false },
    },
    yAxis: {
      type: "value",
      min: 0,
      max: 1,
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: { color: mutedCol, fontSize: 10, formatter: (v: number) => `${Math.round(v * 100)}%` },
      splitLine: { lineStyle: { color: gridCol } },
    },
    ...(includeDataZoom ? { dataZoom: [buildInsideDataZoom("dzX", "xAxisIndex", display.zoomRange)] } : {}),
    series: ecSeries,
  };
}

export function buildLineOption(
  spec: ChartSpec,
  series: ChartSeriesItem[],
  display: ChartDisplayOptions,
  colors: ChartThemeColors,
  {
    includeDataZoom = true,
    legendSelected = null,
    containerWidth = 0,
    yZoomRange = null,
    isMobile = false,
    onExportCsv,
    onExportPng,
  }: MakeEChartParams = {},
): Record<string, unknown> {
  const { mutedCol, gridCol, borderCol } = colors;
  const targetPoints = isMobile ? 280 : 720;
  const alpha = spec.smoothable === false ? 0 : display.smoothing;
  const showRaw = alpha > 0 && (display.rawTraceMax >= 9 || series.length <= display.rawTraceMax);

  const ecSeries: Record<string, unknown>[] = [];
  const legendNames: string[] = [];
  const wantXLog = display.xScale === "log";
  const wantYLog = display.yScale === "log";
  let hasPosX = false;
  let hasPosY = false;
  const prepared: Array<{ s: ChartSeriesItem; fullSm: (number | null)[]; indices: number[] }> = [];

  for (const s of series) {
    const fullSm = alpha > 0 ? ema(s.ys, alpha) : s.ys;
    const indices = lttbIndices(s.xs, fullSm, targetPoints);
    for (const i of indices) {
      const x = s.xs[i];
      const yVal = alpha > 0 ? fullSm[i] : s.ys[i];
      if (Number.isFinite(x) && x > 0) hasPosX = true;
      if (yVal != null && Number.isFinite(yVal) && yVal > 0) hasPosY = true;
    }
    prepared.push({ s, fullSm, indices });
  }
  const useXLog = wantXLog && hasPosX;
  const useYLog = wantYLog && hasPosY;

  const adjMarks = getChartAdjustmentMarks(display.primarySeries, display.selected.length).map((a) => ({
    xAxis: a.round,
    name: a.note ? `R${a.round}: ${a.note}` : `R${a.round} 调整`,
    label: { formatter: `R${a.round}`, color: mutedCol, fontSize: 10, position: "insideEndTop" },
  }));

  const sanitizeY = (v: number | null | undefined) => (
    v != null && Number.isFinite(v) && (!useYLog || v > 0) ? v : null
  );

  for (let sIdx = 0; sIdx < prepared.length; sIdx++) {
    const { s, fullSm, indices } = prepared[sIdx];
    const color = resolveCssColor(s.color);
    const smoothPairs: Array<[number, number | null]> = [];
    const rawPairs: Array<[number, number | null]> = [];
    let validCount = 0;
    let hasIsolatedPoint = false;
    for (let k = 0; k < indices.length; k++) {
      const i = indices[k];
      const x = s.xs[i];
      if (useXLog && (!Number.isFinite(x) || x <= 0)) continue;
      const rawY = sanitizeY(s.ys[i]);
      const smY = sanitizeY(fullSm[i]);
      const plottedY = alpha > 0 ? smY : rawY;
      if (plottedY != null) {
        validCount++;
        const prevY = k > 0 ? sanitizeY(alpha > 0 ? fullSm[indices[k - 1]] : s.ys[indices[k - 1]]) : null;
        const nextY = k < indices.length - 1 ? sanitizeY(alpha > 0 ? fullSm[indices[k + 1]] : s.ys[indices[k + 1]]) : null;
        if (prevY == null && nextY == null) hasIsolatedPoint = true;
      }
      rawPairs.push([x, rawY]);
      smoothPairs.push([x, smY]);
    }
    const sparse = validCount <= 40;
    if (showRaw) {
      ecSeries.push({
        name: `${s.label} (原始)`,
        type: "line",
        data: rawPairs,
        animation: false,
        itemStyle: { color },
        showSymbol: false,
        silent: true,
        lineStyle: { width: 1, color, opacity: 0.2 },
        tooltip: { show: false },
      });
    }
    legendNames.push(s.label);
    ecSeries.push({
      name: s.label,
      type: "line",
      data: alpha > 0 ? smoothPairs : rawPairs,
      animation: false,
      itemStyle: { color },
      showSymbol: (Boolean(s.points) && sparse) || validCount === 1 || (hasIsolatedPoint && sparse),
      symbolSize: sparse ? 5 : 4,
      lineStyle: { width: 1.9, color },
      emphasis: { focus: series.length > 1 ? "series" : "none", lineStyle: { width: 2.5, color } },
      ...(sIdx === 0 && adjMarks.length
        ? {
            markLine: {
              silent: true,
              symbol: "none",
              lineStyle: { color: mutedCol, type: "dashed", width: 1, opacity: 0.5 },
              data: adjMarks,
            },
          }
        : {}),
    });
  }

  const chrome = buildCommonChrome({
    colors,
    legendNames,
    legendSelected,
    legendItemHeight: 6,
    containerWidth,
    isMobile,
    axisPointer: { type: "cross", lineStyle: { color: mutedCol, type: "dashed" }, crossStyle: { color: mutedCol } },
    tooltipFormatter: (params) => {
      if (!Array.isArray(params) || !params.length) return "";
      const lines = [`<div style="font-weight:700;margin-bottom:4px">R${escHtml(params[0].axisValue)}</div>`];
      for (const p of params) {
        if (String(p.seriesName).endsWith(" (原始)")) continue;
        const v = Array.isArray(p.value) ? p.value[1] : p.value;
        lines.push(`<div style="display:flex;justify-content:space-between;gap:14px"><span>${p.marker ?? ""}${escHtml(p.seriesName)}</span><strong style="font-variant-numeric:tabular-nums">${fmtVal(v, spec.fmt)}</strong></div>`);
      }
      return lines.join("");
    },
    includeBoxZoom: true,
    onExportCsv,
    onExportPng,
  });

  return {
    ...chrome,
    xAxis: useXLog
      ? {
          type: "log",
          logBase: 10,
          min: "dataMin",
          max: "dataMax",
          axisLine: { lineStyle: { color: borderCol } },
          axisLabel: { color: mutedCol, fontSize: 10, formatter: (v: number) => `R${v >= 1 ? Math.round(v) : Number(v.toPrecision(2))}` },
          axisPointer: { label: { formatter: (p: { value: number }) => `R${Math.round(p.value)}` } },
          splitLine: { lineStyle: { color: gridCol } },
        }
      : {
          type: "value",
          min: "dataMin",
          max: "dataMax",
          axisLine: { lineStyle: { color: borderCol } },
          axisLabel: { color: mutedCol, fontSize: 10, formatter: (v: number) => `R${Math.round(v)}` },
          axisPointer: { label: { formatter: (p: { value: number }) => `R${Math.round(p.value)}` } },
          splitLine: { lineStyle: { color: gridCol } },
        },
    yAxis: buildYAxis(spec, mutedCol, gridCol, { log: useYLog }),
    ...(includeDataZoom
      ? {
          dataZoom: [
            buildInsideDataZoom("dzX", "xAxisIndex", display.zoomRange),
            buildInsideDataZoom(`dzY_${spec.id}`, "yAxisIndex", yZoomRange),
          ],
        }
      : {}),
    series: ecSeries,
  };
}

export function makeEChartOption(
  spec: ChartSpec,
  series: ChartSeriesItem[],
  display: ChartDisplayOptions,
  params: MakeEChartParams = {},
): Record<string, unknown> {
  const colors = resolveChartThemeColors();
  const resolvedParams: MakeEChartParams = {
    ...params,
    isMobile: params.isMobile ?? (typeof window !== "undefined" && Boolean(window.matchMedia?.("(max-width: 900px)").matches)),
  };
  if (spec.kind === "eval_stack" || spec.kind === "round_stack") {
    return buildStackBarOption(spec, series, display, colors, resolvedParams);
  }
  return buildLineOption(spec, series, display, colors, resolvedParams);
}
