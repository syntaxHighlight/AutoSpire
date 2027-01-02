import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { beforeEach, describe, expect, it } from "vitest";
import { clearColorCache, resolveCssColor } from "../../src/lib/colors";
import {
  buildCommandCatalog,
  detectIsMacPlatform,
  getPlatformKeys,
  searchCommandItems,
} from "../../src/lib/commands";
import { buildYAxis, computeChartDataSig, makeEChartOption } from "../../src/lib/echarts";
import { estimateRemainingTime, getRunEta } from "../../src/lib/eta";
import { buildChartCsv, buildRunCsv } from "../../src/lib/export";
import { fmtVal, formatConfigValue } from "../../src/lib/format";
import {
  buildElkSpec,
  computeLaidOutGraph,
  layoutModelGraph,
  localizeModelValue,
  modelNodeTitle,
  modelPortLabel,
  modelTypeTitle,
  roundedOrthoPath,
} from "../../src/lib/modelGraph";
import {
  buildChartSeries,
  findTrainingRunByExperiment,
  getEffectiveCharts,
  getVisibleTabs,
  groupChartsForTab,
} from "../../src/lib/series";
import {
  attachPinchZoomListeners,
  computePanWindow,
  computeWheelZoomFactor,
  computeZoomWindow,
  resolveChartWheelPan,
  resolveWheelPanDelta,
  resolveWheelZoomDelta,
  resolveWheelZoomIntent,
} from "../../src/lib/zoom";
import type { ModelGraphDoc, RunSummary, SeriesPayload } from "../../src/types/api";
import { type DashboardConfig, normalizeDashboardConfig } from "../../src/types/config";

const REPO_ROOT = resolve(import.meta.dirname, "../../..");
const RAW_CFG = JSON.parse(readFileSync(resolve(REPO_ROOT, "configs/dashboard.json"), "utf-8")) as DashboardConfig;
const CFG = normalizeDashboardConfig(RAW_CFG);
const CSS_FILES = [
  "dashboard.css",
  "tokens.css",
  "layout.css",
  "charts.css",
  "changelog.css",
  "model-graph.css",
];
const CSS_TEXT = CSS_FILES
  .map((name) => readFileSync(resolve(REPO_ROOT, "dashboard/src/styles", name), "utf-8"))
  .join("\n");

const BASE_DISPLAY = {
  smoothing: 0.6,
  rawTraceMax: 2,
  xScale: "linear" as const,
  yScale: "linear" as const,
  zoomRange: null,
  selected: ["run-1"],
};

beforeEach(() => {
  clearColorCache();
  const root = document.documentElement;
  root.style.setProperty("--text", "rgb(230, 234, 239)");
  root.style.setProperty("--muted", "rgb(145, 153, 164)");
  root.style.setProperty("--grid", "rgba(152, 159, 168, 0.13)");
  root.style.setProperty("--border", "rgb(39, 45, 53)");
  root.style.setProperty("--tooltip-bg", "rgba(11, 16, 21, 0.96)");
  root.style.setProperty("--accent", "rgb(56, 189, 248)");
  root.style.setProperty("--c-run-0", "rgb(56, 184, 246)");
  root.style.setProperty("--c-char-ironclad", "rgb(248, 126, 119)");
});

describe("colors & CSS hygiene", () => {
  it("resolves CSS colors cleanly, unifies 900px mobile breakpoint, and contains zero oklch() or shrinkable .run-item", () => {
    expect(CSS_TEXT.includes("oklch(")).toBe(false);
    expect(CSS_TEXT.includes("960px")).toBe(false);
    expect(CSS_TEXT).toContain("@media (max-width: 900px)");
    const runItemBlock = /\.run-item\s*\{[\s\S]*?\}/.exec(CSS_TEXT);
    expect(runItemBlock).not.toBeNull();
    expect(runItemBlock![0]).toMatch(/flex:\s*0\s+0\s+auto|flex-shrink:\s*0/);
    expect(resolveCssColor("--c-run-0")).toMatch(/^rgb\(/);
    expect(resolveCssColor("var(--c-char-ironclad)")).toMatch(/^rgb\(/);
    expect(resolveCssColor("#123456")).toBe("#123456");
  });

  it("does not leak internal strings or hardcoded training keys in UI sources", () => {
    const appText = [
      readFileSync(resolve(REPO_ROOT, "dashboard/src/App.tsx"), "utf-8"),
      readFileSync(resolve(REPO_ROOT, "dashboard/src/components/Sidebar.tsx"), "utf-8"),
      readFileSync(resolve(REPO_ROOT, "dashboard/src/components/RunList.tsx"), "utf-8"),
      readFileSync(resolve(REPO_ROOT, "dashboard/src/components/RunConfigPanel.tsx"), "utf-8"),
      readFileSync(resolve(REPO_ROOT, "dashboard/src/components/CheckpointPanel.tsx"), "utf-8"),
      readFileSync(resolve(REPO_ROOT, "dashboard/src/components/ShortcutModal.tsx"), "utf-8"),
      readFileSync(resolve(REPO_ROOT, "dashboard/src/lib/format.ts"), "utf-8"),
    ].join("\n");
    for (const forbidden of [
      "netron", "Cloudflare Access", "s3://autospire", "妙控鼠标",
      "combat_lambda", "logit_softcap", "combat_entropy_weight", "Public entities", "Ironclad",
    ]) {
      expect(appText.toLowerCase().includes(forbidden.toLowerCase())).toBe(false);
    }
  });
});

describe("ECharts options, axes, and stacked outcome charts", () => {
  it("buildYAxis never clips real data or inverts min > max and sets minInterval=1 for int", () => {
    const axis0 = buildYAxis({ fmt: "num3", y_min: 0 }, "#888", "#333");
    const lo0 = axis0.min({ min: -5, max: -2 })!;
    const hi0 = axis0.max({ min: -5, max: -2 })!;
    expect(lo0).toBeLessThanOrEqual(-5);
    expect(hi0).toBeGreaterThanOrEqual(-2);
    expect(lo0).toBeLessThan(hi0);

    const axisPct = buildYAxis({ fmt: "pct", y_bounds: [0, 1] }, "#888", "#333");
    expect(axisPct.min({ min: 0.2, max: 1.4 })).toBeLessThanOrEqual(0.2);
    expect(axisPct.max({ min: 0.2, max: 1.4 })).toBeGreaterThanOrEqual(1.4);
    expect(axisPct.min({ min: 0.01, max: 0.99 })).toBe(0);
    expect(axisPct.max({ min: 0.01, max: 0.99 })).toBe(1);

    const intAxis = buildYAxis({ fmt: "int", y_min: 0 }, "#888", "#333");
    expect(intAxis.minInterval).toBe(1);
  });

  it("makeEChartOption builds multi-row legend, honors rawTraceMax, and supports 100% stacked outcome bars", () => {
    const six = ["铁甲战士", "静默猎手", "故障机器人", "储君", "亡灵契约师", "愚者"].map((ch, idx) => ({
      label: ch,
      xs: [1, 2, 3, 4, 5],
      ys: [10 + idx, 12 + idx, 11 + idx, 14 + idx, 15 + idx],
      color: "var(--c-char-ironclad)",
      points: true,
    }));
    const opt = makeEChartOption(
      { id: "eval_char_floors", tab: "eval", kind: "eval_char", title: "分角色评估平均楼层", fmt: "num1", smoothable: false },
      six,
      BASE_DISPLAY,
      { containerWidth: 360 },
    );
    expect(JSON.stringify(opt).includes("oklch(")).toBe(false);
    expect((opt.legend as { show: boolean; width: number }).show).toBe(true);
    expect((opt.legend as { width: number }).width).toBe(268);
    expect((opt.grid as { top: number }).top).toBeGreaterThanOrEqual(54);

    const optSix = makeEChartOption(
      { id: "tr_char_win", tab: "chars", kind: "train_char", title: "分角色训练通关率", fmt: "pct" },
      six,
      { ...BASE_DISPLAY, smoothing: 0.6, rawTraceMax: 2 },
      { containerWidth: 500 },
    );
    expect((optSix.series as unknown[]).length).toBe(6);

    const optOne = makeEChartOption(
      { id: "core_win", tab: "core", kind: "round", title: "训练通关率", fmt: "pct" },
      six.slice(0, 1),
      { ...BASE_DISPLAY, smoothing: 0.6, rawTraceMax: 2 },
      { containerWidth: 500 },
    );
    expect((optOne.series as unknown[]).length).toBe(2);

    const optAll = makeEChartOption(
      { id: "tr_char_win", tab: "chars", kind: "train_char", title: "分角色训练通关率", fmt: "pct" },
      six,
      { ...BASE_DISPLAY, smoothing: 0.6, rawTraceMax: 9 },
      { containerWidth: 500 },
    );
    expect((optAll.series as unknown[]).length).toBe(12);

    const evalStackSpec = CFG.charts.find((c) => c.id === "eval_outcome_stack")!;
    const coreStackSpec = CFG.charts.find((c) => c.id === "core_outcome_stack")!;
    const seriesByRun: Record<string, SeriesPayload> = {
      "run-a": {
        round_steps: [1, 2],
        round_metrics: {
          "sys/terminal_runs": [255, 256],
          "core/outcome_win_rate": [0.5, 0.25],
          "core/outcome_defeat_rate": [127 / 256, 0.75],
          "core/outcome_budget_rate": [1 / 256, 0],
          "core/outcome_error_rate": [0, 0],
        },
        eval_steps: [64],
        eval_metrics: {
          "eval/outcome_win_rate": [0.5],
          "eval/outcome_defeat_rate": [0.49],
          "eval/outcome_budget_rate": [0.01],
          "eval/outcome_error_rate": [0],
        },
      },
    };
    const evalStackSeries = buildChartSeries(evalStackSpec, seriesByRun, ["run-a"], CFG);
    expect(evalStackSeries).toHaveLength(4);
    const evalStackOpt = makeEChartOption(evalStackSpec, evalStackSeries, { ...BASE_DISPLAY, selected: ["run-a"] });
    expect((evalStackOpt.xAxis as { type: string; data: string[] }).type).toBe("category");
    expect((evalStackOpt.xAxis as { data: string[] }).data).toEqual(["R64"]);
    expect((evalStackOpt.yAxis as { max: number }).max).toBe(1);
    expect((evalStackOpt.series as Array<{ type: string; stack: string }>).every((s) => s.type === "bar" && s.stack === "outcome")).toBe(true);

    const coreStackSeries = buildChartSeries(coreStackSpec, seriesByRun, ["run-a"], CFG);
    expect(coreStackSeries).toHaveLength(4);
    expect(coreStackSeries[2].ys[0]).toBeCloseTo(1 / 256);
    const effectiveIds = getEffectiveCharts(CFG, ["run-a"], seriesByRun).map((c) => c.id);
    expect(effectiveIds).not.toContain("auto:sys/terminal_runs");
  });

  it("handles log scales safely and detects middle-point / adjustment changes in computeChartDataSig", () => {
    const spec = { id: "loss", tab: "opt", kind: "round" as const, title: "损失", fmt: "num4" };
    const negSeries = [{ label: "loss", xs: [0, 1, 2], ys: [-0.5, -0.2, 0], color: "--c-run-0" }];
    const optNeg = makeEChartOption(spec, negSeries, { ...BASE_DISPLAY, xScale: "log", yScale: "log" });
    expect((optNeg.xAxis as { type: string }).type).toBe("log");
    expect((optNeg.yAxis as { type: string }).type).toBe("value");

    const s1 = [{ label: "a", xs: [1, 2, 3], ys: [10, 20, 30], color: "--c-run-0" }];
    const s2 = [{ label: "a", xs: [1, 2, 3], ys: [10, 25, 30], color: "--c-run-0" }];
    const sig1 = computeChartDataSig(spec, s1, "dark", false, 10, BASE_DISPLAY);
    const sig2 = computeChartDataSig(spec, s2, "dark", false, 10, BASE_DISPLAY);
    expect(sig1).not.toBe(sig2);
  });
});

describe("series discovery, grouping, visibility, and exports", () => {
  it("applies format_rules & metric_labels to unknown metrics and respects per-Act credit buckets", () => {
    const seriesByRun: Record<string, SeriesPayload> = {
      r1: {
        round_steps: [1, 2],
        round_metrics: {
          "opt/custom_learning_rate": [1e-4, 2e-4],
          "signal/custom_win_rate": [0.1, 0.2],
          "sys/custom_peak_bytes": [1024 * 1024 * 512, 1024 * 1024 * 1024],
          "signal/monte_carlo_mix": [0.2, 0.1],
          "signal/max_behavior_log_probability_error": [0.001, 0.002],
          "credit/act1/critic_explained_variance": [0.12, 0.25],
          "credit/act2/critic_explained_variance": [0.3, 0.42],
          "credit/act3/critic_explained_variance": [0.55, 0.61],
        },
      },
    };
    const charts = getEffectiveCharts(CFG, ["r1"], seriesByRun);
    const byKey = Object.fromEntries(charts.filter((c) => c.key).map((c) => [c.key!, c]));
    expect(byKey["opt/custom_learning_rate"].fmt).toBe("sci");
    expect(byKey["opt/custom_learning_rate"].smoothable).toBe(false);
    expect(byKey["signal/custom_win_rate"].fmt).toBe("pct");
    expect(byKey["sys/custom_peak_bytes"].fmt).toBe("bytes");
    expect(byKey["signal/monte_carlo_mix"].title).toBe("蒙特卡洛混合比 η");
    expect(byKey["signal/max_behavior_log_probability_error"].title).toBe("采样/更新最大行为 logP 误差");
    expect(charts.some((c) => c.id.startsWith("auto:credit/"))).toBe(false);
    expect(fmtVal(2 * 1024 * 1024 * 1024, "bytes")).toBe("2.00 GB");

    const actSpec = CFG.charts.find((c) => c.id === "cr_act_ev")!;
    const actSeries = buildChartSeries(actSpec, seriesByRun, ["r1"], CFG);
    expect(actSeries.map((s) => s.label)).toEqual(["第一幕", "第二幕", "第三幕+"]);

    const grouped = groupChartsForTab(
      "opt",
      [
        { spec: CFG.charts.find((c) => c.id === "opt_kl")!, series: [] },
        { spec: CFG.charts.find((c) => c.id === "opt_lr")!, series: [] },
      ],
      CFG,
    );
    expect(grouped.grouped).toBe(true);
    expect(grouped.groups).toHaveLength(2);
  });

  it("getVisibleTabs hides empty tabs for bootstrap runs and restores all tabs for RL runs", () => {
    const runs: RunSummary[] = [
      { id: "bs-1", name: "bs-1", latest_round: 2, active: true, completed: false },
      { id: "rl-1", name: "rl-1", latest_round: 2, active: true, completed: false, latest_eval_by_char: { 铁甲战士: { round: 2, ascension: 0, wins: 1, valid_runs: 2 } } },
    ];
    const bsSeries: Record<string, SeriesPayload> = {
      "bs-1": {
        round_steps: [1, 2],
        round_metrics: { "bootstrap/policy_kl": [0.3, 0.1] },
        eval_steps: [],
        adjustments: [],
      },
    };
    expect(getVisibleTabs(CFG, runs, ["bs-1"], bsSeries).map((t) => t.id)).toEqual(["overview", "opt", "model"]);

    const rlSeries: Record<string, SeriesPayload> = {
      "rl-1": {
        round_steps: [1, 2],
        round_metrics: {
          "core/mean_floors": [30, 35],
          "opt/approx_kl": [0.002, 0.003],
          "critic/value_loss": [0.4, 0.35],
          "signal/combat_entropy": [0.6, 0.55],
          "sys/throughput_dec_s": [12000, 12500],
        },
        eval_steps: [128],
        eval_metrics: { "eval/mean_win_rate": [0.42] },
        train_chars: { floors: { 铁甲战士: [30, 35] } },
        config: { learning_rate: 0.0006 },
      },
    };
    expect(getVisibleTabs(CFG, runs, ["rl-1"], rlSeries).map((t) => t.id)).toEqual(CFG.tabs.map((t) => t.id));
  });

  it("findTrainingRunByExperiment ignores benchmarks and exports aligned CSV", () => {
    const runs: RunSummary[] = [
      { id: "bench--v6", name: "bench/v6", latest_round: 4, experiment: "v6", benchmark: { measured_rounds: 4 } },
      { id: "v6", name: "v6", latest_round: 100, experiment: "v6" },
    ];
    expect(findTrainingRunByExperiment(runs, "v6")?.id).toBe("v6");

    const csv = buildChartCsv([
      { label: "R1", xs: [1, 3], ys: [10, 30], color: "#000" },
      { label: "R2", xs: [2, 3], ys: [20, 40], color: "#000" },
    ]);
    expect(csv).toBe("round,R1,R2\n1,10,\n2,,20\n3,30,40\n");

    const runCsv = buildRunCsv({
      round_steps: [1, 2],
      round_elapsed: [10, 20],
      round_metrics: { "core/win_rate": [0.1, 0.2] },
      train_chars: { floors: { 铁甲战士: [12, 15] } },
    });
    expect(runCsv).toContain("round,elapsed_s,core/win_rate,char/floors/铁甲战士\n");
  });
});

describe("ETA, zoom/pan, commands, and model graph", () => {
  it("estimates remaining time from (round_steps, round_elapsed) and memoizes getRunEta", () => {
    const steps = Array.from({ length: 40 }, (_, i) => i + 1);
    const elapsed = steps.map((r) => r * 10);
    const forecast = estimateRemainingTime({ round_steps: steps, round_elapsed: elapsed }, 100, 40);
    expect(forecast).not.toBeNull();
    expect(forecast!.seconds).toBeGreaterThan(500);
    expect(forecast!.seconds).toBeLessThan(700);

    const run: RunSummary = { id: "r1", name: "r1", latest_round: 40, target_rounds: 100, active: true, completed: false };
    const bag: Record<string, SeriesPayload> = { r1: { round_steps: steps, round_elapsed: elapsed } };
    const first = getRunEta(run, bag);
    const second = getRunEta(run, bag);
    expect(first).toBe(second);
  });

  it("handles wheel zoom, pan, Shift+Wheel, and platform keys", () => {
    expect(computeZoomWindow(null, 0.5, 0.5)).toEqual({ start: 25, end: 75 });
    expect(computePanWindow({ start: 20, end: 40 }, 0.5)).toEqual({ start: 30, end: 50 });
    expect(resolveWheelZoomIntent({ ctrlKey: true })).toEqual({ zoomX: true, zoomY: true });
    expect(resolveWheelZoomIntent({ ctrlKey: true, shiftKey: true })).toEqual({ zoomX: false, zoomY: true });
    expect(resolveWheelZoomIntent({ ctrlKey: true, altKey: true })).toEqual({ zoomX: true, zoomY: false });
    expect(resolveWheelZoomDelta({ deltaY: 12, deltaMode: 0 })).toBe(12);
    expect(computeWheelZoomFactor(10)).toBeGreaterThan(1);
    expect(resolveWheelPanDelta({ deltaX: 0, deltaY: 30, shiftKey: true })).toEqual({ dx: 30, dy: 0 });
    expect(resolveChartWheelPan({ deltaX: 20, deltaY: 2 }, { hasXZoom: true, hasYZoom: false })).toEqual({ dx: 20, dy: 0 });

    expect(detectIsMacPlatform({ platform: "MacIntel" })).toBe(true);
    expect(getPlatformKeys(true).searchKbd).toBe("⌘K");
    expect(getPlatformKeys(false).searchKbd).toBe("Ctrl+K");

    const el = document.createElement("div");
    const deltas: Array<{ ratio: number; clientX: number | null; clientY: number | null }> = [];
    const detach = attachPinchZoomListeners(el, (d) => deltas.push(d));
    const startEv = Object.assign(new Event("gesturestart", { cancelable: true }), { scale: 1 });
    el.dispatchEvent(startEv);
    expect(startEv.defaultPrevented).toBe(true);
    const changeEv = Object.assign(new Event("gesturechange", { cancelable: true }), {
      scale: 1.5,
      clientX: 120,
      clientY: 80,
    });
    el.dispatchEvent(changeEv);
    expect(deltas).toEqual([{ ratio: 1.5, clientX: 120, clientY: 80 }]);
    el.dispatchEvent(Object.assign(new Event("gestureend", { cancelable: true }), { scale: 1.5 }));
    detach();
    el.dispatchEvent(Object.assign(new Event("gesturechange", { cancelable: true }), { scale: 2.0 }));
    expect(deltas).toHaveLength(1);
  });

  it("searches Command+K catalog and parses/translates model graphs with explicit subnodes", () => {
    const runs: RunSummary[] = [{ id: "exp-1", name: "exp-1", latest_round: 64, target_rounds: 256, active: true }];
    const catalog = buildCommandCatalog(CFG, runs, ["exp-1"], {}, CFG.tabs);
    const klHits = searchCommandItems("approx_kl", catalog);
    expect(klHits.some((item) => item.id === "chart:opt_kl")).toBe(true);

    const doc: ModelGraphDoc = {
      format: "autospire-architecture-v1",
      metadata: [{ name: "Trainable parameters", value: "1,000,000" }],
      modules: [{
        inputs: [{ name: "public_entity_recipes" }],
        outputs: [{ name: "action_scores" }],
        nodes: [
          {
            name: "entities",
            type: { name: "EntityRecipeEncoder" },
            inputs: [{ name: "public_entity_recipes" }],
            outputs: [{ name: "entities->scene_encoder:entity_tokens" }],
            attributes: [{ name: "parameter_count", value: "931,072" }, { name: "parameter_share", value: "93.11%" }],
            subnodes: [
              {
                name: "embedding",
                type: { name: "Embedding" },
                inputs: [{ name: "public_entity_recipes" }],
                outputs: [{ name: "entities:embedding->entity_ffn_in" }],
                attributes: [{ name: "shape", value: "Embedding(4799×256)" }],
              },
              {
                name: "entity_ffn_in",
                type: { name: "FrozenLinear" },
                inputs: [{ name: "entities:embedding->entity_ffn_in" }],
                outputs: [{ name: "entities->scene_encoder:entity_tokens" }],
                attributes: [{ name: "shape", value: "FrozenLinear(256→512)" }],
              },
            ],
          },
          {
            name: "action_head",
            type: { name: "ActionHead" },
            inputs: [{ name: "entities->scene_encoder:entity_tokens" }],
            outputs: [{ name: "action_scores" }],
            attributes: [{ name: "readout", value: "SwiGLU MLP: 1 × 768" }],
          },
        ],
      }],
    };
    const collapsed = layoutModelGraph(doc, new Set());
    expect(collapsed.expandableNames).toEqual(["entities"]);
    expect(collapsed.edges).toHaveLength(1);

    const expanded = layoutModelGraph(doc, new Set(["entities"]));
    expect(expanded.groups).toHaveLength(1);
    expect(expanded.groups[0].memberIndices).toHaveLength(2);
    const elkSpec = buildElkSpec(expanded, { nodeW: 196, nodeH: 68, subW: 196, subH: 58 });
    expect(elkSpec.children?.length).toBe(2);
    expect(elkSpec.children?.[0]?.layoutOptions?.["elk.direction"]).toBe("DOWN");
    expect(roundedOrthoPath([{ x: 0, y: 0 }, { x: 0, y: 20 }, { x: 20, y: 20 }], 6)).toContain("Q");

    expect(modelNodeTitle("entities", CFG)).toBe("实体编码器");
    expect(modelTypeTitle("StructuredTokenEncoder", CFG)).toBe("结构化定宽编码器");
    expect(modelPortLabel("entities->scene_encoder:entity_tokens", CFG)).toBe("实体嵌入");
    expect(localizeModelValue("readout", "SwiGLU MLP: 1 × 768", CFG)).toBe("SwiGLU 多层感知机：1 × 768");
    expect(formatConfigValue(["Ironclad", "Silent"], CFG)).toBe("铁甲战士、静默猎手");
  });

  it("wraps wide parallel embedding banks into a compact multi-column grid in ELK", async () => {
    const { loadElk } = await import("../../src/lib/modelGraph");
    const embNames = Array.from({ length: 12 }, (_, i) => `emb_${i}`);
    const doc = {
      modules: [{
        nodes: [{
          name: "critic",
          type: { name: "CriticHead" },
          inputs: [{ name: "actor_residual" }],
          outputs: [{ name: "win_logit" }],
          subnodes: [
            ...embNames.map((n) => ({
              name: n,
              type: { name: "Embedding" },
              inputs: [{ name: "actor_residual" }],
              outputs: [{ name: `critic:${n}->transformer` }],
            })),
            {
              name: "transformer",
              type: { name: "TransformerStack" },
              inputs: embNames.map((n) => ({ name: `critic:${n}->transformer` })),
              outputs: [{ name: "critic:transformer->readout" }, { name: "critic:transformer->win_head" }],
            },
            {
              name: "readout",
              type: { name: "Linear" },
              inputs: [{ name: "critic:transformer->readout" }],
              outputs: [{ name: "win_logit" }],
            },
            {
              name: "win_head",
              type: { name: "Linear" },
              inputs: [{ name: "critic:transformer->win_head" }],
              outputs: [{ name: "win_logit" }],
            },
          ],
        }],
      }],
    };
    const expanded = layoutModelGraph(doc, new Set(["critic"]));
    const spec = buildElkSpec(expanded, { nodeW: 196, nodeH: 68, subW: 196, subH: 58 });
    const grp = spec.children?.[0];
    expect(grp?.layoutOptions?.["elk.direction"]).toBe("DOWN");
    const bank = grp?.children?.find((c) => c.id.includes(":bank:"));
    expect(bank?.children?.length).toBe(12);
    expect(bank?.layoutOptions?.["elk.algorithm"]).toBe("fixed");
    const elk = await loadElk();
    expect(elk).not.toBeNull();
    const laid = await elk!.layout(spec);
    // 12 parallel embeddings wrapped into 4 columns must stay compact (< 1000px wide, not 2600px+).
    expect(laid.width || 0).toBeLessThan(1000);
    expect(laid.width || 0).toBeGreaterThan(600);

    const laidOutGraph = await computeLaidOutGraph(expanded);
    expect(laidOutGraph.canvasW).toBeLessThan(1000);
    expect(laidOutGraph.groupBoxes).toHaveLength(1);
    expect(laidOutGraph.pos.size).toBe(expanded.nodes.length);
  });
});
