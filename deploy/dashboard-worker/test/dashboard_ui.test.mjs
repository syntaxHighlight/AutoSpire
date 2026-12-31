import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import vm from "node:vm";

const REPO_ROOT = resolve(import.meta.dirname, "../../..");
const UI_DIR = resolve(REPO_ROOT, "src/autospire/training/dashboard_ui");
const INDEX_HTML = readFileSync(resolve(UI_DIR, "index.html"), "utf-8");
const CSS_FILES = Array.from(INDEX_HTML.matchAll(/<link[^>]+href="\/assets\/([^"]+\.css)"/g), (m) => m[1]);
const JS_FILES = Array.from(INDEX_HTML.matchAll(/<script[^>]+src="\/assets\/([^"]+\.js)"/g), (m) => m[1]);
const UI_CSS = CSS_FILES.map((name) => readFileSync(resolve(UI_DIR, "assets", name), "utf-8")).join("\n");
const UI_SCRIPT = JS_FILES.map((name) => readFileSync(resolve(UI_DIR, "assets", name), "utf-8")).join("\n;\n");
const UI_HTML = [INDEX_HTML, UI_CSS, UI_SCRIPT].join("\n");
const DASHBOARD_CFG = JSON.parse(readFileSync(resolve(REPO_ROOT, "configs/dashboard.json"), "utf-8"));

function loadUiSandbox() {
  assert.ok(CSS_FILES.length >= 1, "Expected stylesheet link in dashboard_ui/index.html");
  assert.ok(JS_FILES.length >= 1, "Expected script tags in dashboard_ui/index.html");
  const cssVars = {
    "--text": "rgb(230, 234, 239)",
    "--muted": "rgb(145, 153, 164)",
    "--grid": "rgba(152, 159, 168, 0.13)",
    "--border": "rgb(39, 45, 53)",
    "--tooltip-bg": "rgba(11, 16, 21, 0.96)",
    "--c-run-0": "rgb(56, 184, 246)",
    "--c-run-1": "rgb(222, 161, 50)",
    "--c-char-ironclad": "rgb(248, 126, 119)",
    "--c-char-silent": "rgb(103, 195, 119)",
    "--c-char-defect": "rgb(56, 184, 246)",
    "--c-char-regent": "rgb(221, 167, 52)",
    "--c-char-necrobinder": "rgb(187, 148, 244)",
    "--c-char-fool": "rgb(0, 197, 186)",
  };
  const noopEl = () => {
    const classes = new Set();
    return {
      style: {},
      dataset: {},
      classList: {
        add(...xs) { xs.forEach((x) => classes.add(x)); },
        remove(...xs) { xs.forEach((x) => classes.delete(x)); },
        toggle(x, force) {
          const next = force === undefined ? !classes.has(x) : Boolean(force);
          if (next) classes.add(x); else classes.delete(x);
          return next;
        },
        contains(x) { return classes.has(x); },
      },
      addEventListener() {},
      appendChild() {},
      setAttribute() {},
      focus() {},
      select() {},
      querySelector() { return null; },
      querySelectorAll() { return []; },
      getBoundingClientRect() { return { width: 400, height: 300, left: 0, top: 0, bottom: 300 }; },
      contains() { return false; },
    };
  };
  const elements = new Map();
  const document = {
    documentElement: {
      style: { setProperty() {} },
      getAttribute() { return "dark"; },
      setAttribute() {},
    },
    body: { style: {}, appendChild() {} },
    createElement() { return noopEl(); },
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, noopEl());
      return elements.get(id);
    },
    addEventListener() {},
  };
  const windowObj = {
    matchMedia() { return { matches: false }; },
    addEventListener() {},
  };
  const sandbox = {
    window: windowObj,
    document,
    localStorage: { getItem() { return null; }, setItem() {}, removeItem() {} },
    getComputedStyle(el) {
      if (el === document.documentElement) {
        return { getPropertyValue(k) { return cssVars[k] || ""; } };
      }
      return { color: el.style?.color || "" };
    },
    ResizeObserver: class { observe() {} },
    requestAnimationFrame(fn) { return setTimeout(fn, 0); },
    fetch: async (url) => ({
      ok: true,
      json: async () => {
        const u = String(url);
        if (u.includes("/api/runs")) return { root: "", runs: [] };
        if (u.includes("/api/series")) return { series: {} };
        return DASHBOARD_CFG;
      },
    }),
    console,
    setInterval() { return 1; },
    clearInterval() {},
  };
  vm.createContext(sandbox);
  vm.runInContext(
    UI_SCRIPT + "\n;globalThis.__test = { state, setConfig(c) { FORMAT_RULES = c.format_rules; METRIC_LABELS = c.metric_labels || {}; CHARTS = []; } };",
    sandbox,
  );
  return sandbox;
}

test("resolveCssColor emits ZRender-safe rgb/rgba strings and UI contains zero oklch", () => {
  assert.equal(UI_HTML.includes("oklch("), false, "dashboard_ui.html must not contain oklch() colors");
  const ctx = loadUiSandbox();
  const solid = ctx.resolveCssColor("--c-run-0");
  assert.match(solid, /^rgb\(\d+, \d+, \d+\)$/);
  const wrapped = ctx.resolveCssColor("var(--c-char-ironclad)");
  assert.match(wrapped, /^rgb\(\d+, \d+, \d+\)$/);
  const translucent = ctx.resolveCssColor("--grid");
  assert.match(translucent, /^rgba\(\d+, \d+, \d+, 0\.13\)$/);
  assert.equal(ctx.resolveCssColor("#123456"), "#123456");
});

test("buildYAxis never clips real data or inverts min > max", () => {
  const ctx = loadUiSandbox();
  // Negative data on a y_min: 0 chart must not clip or invert
  const axis0 = ctx.buildYAxis({ fmt: "num3", y_min: 0 }, "#888", "#333");
  const lo0 = axis0.min({ min: -5, max: -2 });
  const hi0 = axis0.max({ min: -5, max: -2 });
  assert.ok(lo0 <= -5 && hi0 >= -2 && lo0 < hi0, `Got [${lo0}, ${hi0}]`);

  // Data exceeding y_bounds [0, 1] must not clip
  const axisPct = ctx.buildYAxis({ fmt: "pct", y_bounds: [0, 1] }, "#888", "#333");
  const loP = axisPct.min({ min: 0.2, max: 1.4 });
  const hiP = axisPct.max({ min: 0.2, max: 1.4 });
  assert.ok(loP >= 0 && loP <= 0.2 && hiP >= 1.4, `Got [${loP}, ${hiP}]`);

  // Normal [0, 1] data clamps padding to [0, 1]
  const loN = axisPct.min({ min: 0.01, max: 0.99 });
  const hiN = axisPct.max({ min: 0.01, max: 0.99 });
  assert.equal(loN, 0);
  assert.equal(hiN, 1);
});

test("makeEChartOption outputs zero oklch colors, explicit emphasis color, and multi-row legend on narrow width", () => {
  const ctx = loadUiSandbox();
  const series = ["铁甲战士", "静默猎手", "故障机器人", "储君", "亡灵契约师", "愚者"].map((ch, idx) => ({
    label: ch,
    xs: [1, 2, 3, 4, 5],
    ys: [10 + idx, 12 + idx, 11 + idx, 14 + idx, 15 + idx],
    color: `var(--c-char-ironclad)`,
    points: true,
  }));
  const opt = ctx.makeEChartOption(
    { id: "eval_char_floors", title: "留出评估分角色均层", fmt: "num1", smoothable: false },
    series,
    { containerWidth: 360 },
  );
  const serialized = JSON.stringify(opt);
  assert.equal(serialized.includes("oklch("), false, "Option must not contain raw oklch() colors");
  assert.equal(opt.legend.show, true);
  assert.equal(opt.legend.type, "plain");
  assert.equal(opt.legend.width, 268);
  assert.ok(opt.grid.top >= 54, `Expected multi-row grid.top >= 54 for 360px width, got ${opt.grid.top}`);
  for (const s of opt.series) {
    assert.match(s.lineStyle.color, /^rgb/);
    if (s.emphasis?.lineStyle) {
      assert.match(s.emphasis.lineStyle.color, /^rgb/);
    }
  }
});

test("getEffectiveCharts applies format_rules to unknown metrics", () => {
  const ctx = loadUiSandbox();
  ctx.__test.setConfig(DASHBOARD_CFG);
  ctx.__test.state.selected = ["run1"];
  ctx.__test.state.seriesByRun = {
    run1: {
      round_metrics: {
        "opt/custom_learning_rate": [1e-4, 2e-4],
        "signal/custom_win_rate": [0.1, 0.2],
        "sys/custom_peak_bytes": [1024 * 1024 * 512, 1024 * 1024 * 1024],
        "signal/monte_carlo_mix": [0.2, 0.1],
        "signal/max_behavior_log_probability_error": [0.001, 0.002],
      },
    },
  };
  const charts = ctx.getEffectiveCharts();
  const byKey = Object.fromEntries(charts.map((c) => [c.key, c]));
  assert.equal(byKey["opt/custom_learning_rate"].fmt, "sci");
  assert.equal(byKey["opt/custom_learning_rate"].smoothable, false);
  assert.equal(byKey["signal/custom_win_rate"].fmt, "pct");
  assert.deepEqual(byKey["signal/custom_win_rate"].y_bounds, [0, 1]);
  assert.equal(byKey["sys/custom_peak_bytes"].fmt, "bytes");
  assert.equal(byKey["signal/monte_carlo_mix"].title, "蒙特卡洛混合比 η");
  assert.equal(byKey["signal/max_behavior_log_probability_error"].title, "采样/更新最大行为 logP 误差");
  assert.equal(ctx.fmtVal(2 * 1024 * 1024 * 1024, "bytes"), "2.00 GB");
});

test("rawTraceMax slider controls raw traces by series count, enables series focus, and sets minInterval=1 for int axes", () => {
  const ctx = loadUiSandbox();
  ctx.__test.state.smoothing = 0.6;
  ctx.__test.state.rawTraceMax = 2;
  const six = ["铁甲战士", "静默猎手", "故障机器人", "储君", "亡灵契约师", "愚者"].map((ch, idx) => ({
    label: ch, xs: [1, 2, 3], ys: [0.1 + idx * 0.05, 0.2 + idx * 0.05, 0.3 + idx * 0.05], color: "--c-char-ironclad",
  }));
  const optSix = ctx.makeEChartOption({ id: "tr_char_win", title: "分角色训练通关率", fmt: "pct" }, six, { containerWidth: 500 });
  assert.equal(optSix.series.length, 6, "rawTraceMax=2 must hide raw shadow traces when series.length > 2");
  assert.equal(optSix.series[0].emphasis.focus, "series");

  const optOne = ctx.makeEChartOption({ id: "core_win", title: "训练通关率", fmt: "pct" }, six.slice(0, 1), { containerWidth: 500 });
  assert.equal(optOne.series.length, 2, "rawTraceMax=2 must keep raw shadow trace for single-series chart");

  ctx.__test.state.rawTraceMax = 0;
  const optOff = ctx.makeEChartOption({ id: "core_win", title: "训练通关率", fmt: "pct" }, six.slice(0, 1), { containerWidth: 500 });
  assert.equal(optOff.series.length, 1, "rawTraceMax=0 must hide raw traces even on single-series chart");

  ctx.__test.state.rawTraceMax = 9;
  const optAll = ctx.makeEChartOption({ id: "tr_char_win", title: "分角色训练通关率", fmt: "pct" }, six, { containerWidth: 500 });
  assert.equal(optAll.series.length, 12, "rawTraceMax=9 must show raw traces for all 6 series");

  const intAxis = ctx.buildYAxis({ fmt: "int", y_min: 0 }, "#888", "#333");
  assert.equal(intAxis.minInterval, 1);
  const evalStackSpec = DASHBOARD_CFG.charts.find((c) => c.id === "eval_outcome_stack");
  const coreStackSpec = DASHBOARD_CFG.charts.find((c) => c.id === "core_outcome_stack");
  assert.equal(evalStackSpec.smoothable, false);
  assert.equal(coreStackSpec.smoothable, false);

  // Verify 100% stacked bar option directly reads outcome_* metrics without duplicating subsumed keys.
  ctx.applyDashboardConfig(DASHBOARD_CFG);
  ctx.__test.state.selected = ["run-a"];
  ctx.__test.state.seriesByRun = {
    "run-a": {
      config: { groups_per_round: 256, group_size: 1 },
      round_steps: [1, 2],
      round_metrics: {
        "sys/terminal_runs": [255, 256],
        "core/outcome_win_rate": [128 / 256, 64 / 256],
        "core/outcome_defeat_rate": [127 / 256, 192 / 256],
        "core/outcome_budget_rate": [1 / 256, 0],
        "core/outcome_error_rate": [0, 0],
      },
      eval_steps: [64],
      eval_metrics: {
        "eval/outcome_win_rate": [0.5],
        "eval/outcome_defeat_rate": [0.49],
        "eval/outcome_budget_rate": [0.01],
        "eval/outcome_error_rate": [0.0],
      },
    },
  };
  const evalStackSeries = ctx.buildChartSeries(evalStackSpec);
  assert.equal(evalStackSeries.length, 4);
  const evalStackOpt = ctx.makeEChartOption(evalStackSpec, evalStackSeries, { containerWidth: 500 });
  assert.equal(evalStackOpt.xAxis.type, "category");
  assert.deepEqual(evalStackOpt.xAxis.data, ["R64"]);
  assert.equal(evalStackOpt.yAxis.max, 1);
  assert.equal(evalStackOpt.series.every((s) => s.type === "bar" && s.stack === "outcome"), true);

  const coreStackSeries = ctx.buildChartSeries(coreStackSpec);
  assert.equal(coreStackSeries.length, 4);
  assert.ok(Math.abs(coreStackSeries[2].ys[0] - 1 / 256) < 1e-9);
  const effectiveIds = ctx.getEffectiveCharts().map((c) => c.id);
  assert.equal(effectiveIds.includes("auto:sys/terminal_runs"), false);
});

test("layoutModelGraph parses architecture modules into topological layers and edges with lazy ELKjs and sidebar ckpt tab", () => {
  assert.equal(UI_HTML.toLowerCase().includes("netron"), false, "UI must not reference Netron");
  assert.equal(UI_HTML.includes("elkjs"), true, "UI must lazy-load ELKjs layout library");
  assert.equal(UI_HTML.includes("ckptModal"), false, "Checkpoint download must live in left sidebar tab instead of modal");
  const ctx = loadUiSandbox();
  const sample = {
    metadata: [{ name: "Trainable parameters", value: "71,796,585" }],
    modules: [{
      inputs: [{ name: "public_entity_recipes" }],
      outputs: [{ name: "action_scores" }],
      nodes: [
        {
          name: "Public entities", type: { name: "Entity Embedding" },
          inputs: [{ name: "public_entity_recipes" }], outputs: [{ name: "entity_tokens" }],
          attributes: [{ name: "parameter_count", value: "1,651,968" }, { name: "parameter_share", value: "2.30%" }],
        },
        {
          name: "Public scene", type: { name: "Scene Transformer" },
          inputs: [{ name: "entity_tokens" }], outputs: [{ name: "actor_residual" }],
          attributes: [{ name: "layers", value: 16 }],
        },
        {
          name: "Action route scoring", type: { name: "SwiGLU MLP" },
          inputs: [{ name: "actor_residual" }], outputs: [{ name: "action_scores" }],
          attributes: [],
        },
      ],
    }],
  };
  const graph = ctx.layoutModelGraph(sample);
  assert.equal(graph.layers.length, 3);
  assert.equal(graph.edges.length, 2);
  assert.equal(graph.nodes[0].paramCount, "1,651,968");
  assert.equal(graph.nodes[0].paramShare, "2.30%");

  // Expanding subnodes replaces parent with its sub-pipeline and reconnects edges
  sample.modules[0].nodes[0].subnodes = [
    {
      name: "Entity EmbeddingBag", type: { name: "EmbeddingBag" },
      inputs: [{ name: "public_entity_recipes" }], outputs: [{ name: "raw_entity_rows" }],
      attributes: [{ name: "parameter_count", value: "1,651,584" }],
    },
    {
      name: "Entity normalization", type: { name: "RMSNorm" },
      inputs: [{ name: "raw_entity_rows" }], outputs: [{ name: "entity_tokens" }],
      attributes: [{ name: "parameter_count", value: "384" }],
    },
  ];
  const expanded = ctx.layoutModelGraph(sample, new Set(["Public entities"]));
  assert.equal(expanded.nodes.length, 4);
  assert.equal(expanded.groups.length, 1);
  assert.deepEqual(Array.from(expanded.groups[0].memberIndices), [0, 1]);
  assert.equal(expanded.edges.length, 3);
  assert.equal(expanded.nodes[0].parentName, "Public entities");
});

test("single-chart download uses custom mySaveImage and buildRunCsv exports full columns", () => {
  const ctx = loadUiSandbox();
  const opt = ctx.makeEChartOption(
    { id: "core_win", title: "训练通关率", fmt: "pct" },
    [{ label: "R1", xs: [1, 2], ys: [0.2, 0.5], color: "--c-run-0" }],
    { containerWidth: 480 },
  );
  assert.equal(opt.toolbox.feature.saveAsImage, undefined, "Built-in saveAsImage must be replaced so echarts.connect does not download all charts");
  assert.equal(typeof opt.toolbox.feature.mySaveImage.onclick, "function");

  const csv = ctx.buildRunCsv({
    round_steps: [1, 2],
    round_elapsed: [12.5, 25.0],
    round_metrics: { "core/win_rate": [0.1, 0.25], "core/mean_floors": [18.5, 22.0] },
    train_chars: { win_rate: { 铁甲战士: [0.2, 0.4] } },
  });
  const lines = csv.trim().split("\n");
  assert.equal(lines[0], "round,elapsed_s,core/mean_floors,core/win_rate,char/win_rate/铁甲战士");
  assert.equal(lines[1], "1,12.5,18.5,0.1,0.2");
  assert.equal(lines[2], "2,25,22,0.25,0.4");
});

test("UI avoids internal infra leaks, defaults viewSettingsBar collapsed, and supports single vs multi run selection", () => {
  assert.equal(UI_HTML.includes('id="rootHint"'), false, "Sidebar must not expose internal root storage path");
  assert.equal(UI_HTML.includes("Cloudflare Access"), false, "Auth prompt must not expose internal Cloudflare Access wording");
  assert.equal(UI_HTML.includes("s3://autospire"), false, "Download tab must not hardcode internal bucket CLI command");
  assert.equal(UI_HTML.includes("公开秒下"), false, "Export label must not over-explain access policy");
  assert.equal(UI_HTML.includes("列式 JSON"), false, "Export label must not expose internal columnar format");
  assert.equal(UI_HTML.includes('<div class="view-settings-bar" id="viewSettingsBar"'), true, "viewSettingsBar must default collapsed (without .open)");
  assert.equal(UI_HTML.includes("按角色独立评估"), false, "Eval table must not state obvious per-character subtitle");

  const ctx = loadUiSandbox();
  ctx.__test.state.runs = [{ id: "run-a", name: "run-a" }, { id: "run-b", name: "run-b" }];
  ctx.__test.state.selected = ["run-a"];

  // Plain click switches primary directly to run-b
  ctx.selectRun("run-b", { multi: false });
  assert.deepEqual(Array.from(ctx.__test.state.selected), ["run-b"]);

  // Checkbox / modifier click adds run-a for comparison
  ctx.selectRun("run-a", { multi: true });
  assert.deepEqual(Array.from(ctx.__test.state.selected), ["run-b", "run-a"]);

  // Unchecking removes run-b, keeping run-a
  ctx.selectRun("run-b", { multi: true });
  assert.deepEqual(Array.from(ctx.__test.state.selected), ["run-a"]);

  // Unchecking the last selected run keeps it selected
  ctx.selectRun("run-a", { multi: true });
  assert.deepEqual(Array.from(ctx.__test.state.selected), ["run-a"]);
});

test("per-chart CSV export aligns steps across series and toolbox exposes myExportData", () => {
  const ctx = loadUiSandbox();
  const opt = ctx.makeEChartOption(
    { id: "core_win", title: "训练通关率", fmt: "pct" },
    [{ label: "R1", xs: [1, 2], ys: [0.2, 0.5], color: "--c-run-0" }],
    { containerWidth: 480 },
  );
  assert.equal(typeof opt.toolbox.feature.myExportData.onclick, "function");
  assert.equal(typeof opt.toolbox.feature.mySaveImage.onclick, "function");

  const csv = ctx.buildChartCsv([
    { label: "铁甲战士", xs: [1, 3], ys: [12.5, 18.0] },
    { label: "静默猎手", xs: [1, 2, 3], ys: [10.0, null, 15.5] },
  ]);
  const lines = csv.trim().split("\n");
  assert.equal(lines[0], "round,铁甲战士,静默猎手");
  assert.equal(lines[1], "1,12.5,10");
  assert.equal(lines[2], "2,,");
  assert.equal(lines[3], "3,18,15.5");
});

test("export buttons require full data for every selected run and never download sampled fallbacks", async () => {
  const ctx = loadUiSandbox();
  await new Promise((resolve) => setImmediate(resolve)); // Finish the initial dashboard refresh.
  const { state } = ctx.__test;
  state.selected = ["R1", "R2"];
  state.runs = state.selected.map((id) => ({ id }));
  const sampled = { round_steps: [1, 3], round_metrics: { win: [10, 30] } };
  state.seriesByRun = { R1: sampled, R2: sampled };
  const downloads = [];
  const alerts = [];
  ctx.downloadTextFile = (name, data) => downloads.push({ name, data });
  ctx.window.alert = (message) => alerts.push(message);
  ctx.console = { error() {} };
  const handlers = {};
  ctx.document.getElementById("ckptSideBody").querySelector = (id) => id.startsWith("#export") && {
    addEventListener(_, fn) { handlers[id] = fn; },
  };
  await ctx.loadSidebarCheckpoints(true);
  const spec = { id: "wins", kind: "round", key: "win", title: "Wins" };
  const chart = ctx.makeEChartOption(spec, ctx.buildChartSeries(spec));
  const exportChart = chart.toolbox.feature.myExportData.onclick;
  const full = { round_steps: [1, 2, 3], round_metrics: { win: [10, 20, 30] } };
  let missing = true;
  ctx.fetch = async (url) => {
    const params = new URL(url, "https://dashboard.invalid").searchParams;
    assert.equal(params.get("max_points"), "0");
    const id = params.get("runs");
    return Response.json({ series: missing && id === "R1" ? {} : { [id]: full } });
  };
  await handlers["#exportCsvBtn"]();
  await handlers["#exportJsonBtn"]();
  await exportChart();
  assert.equal(downloads.length, 0);
  assert.equal(alerts.length, 3);

  missing = false;
  await handlers["#exportCsvBtn"]();
  await handlers["#exportJsonBtn"]();
  await exportChart();
  assert.match(downloads[0].data, /\n2,,20\n/);
  assert.deepEqual(JSON.parse(downloads[1].data), full);
  assert.match(downloads[2].data, /\n2,20,20\n/);

  const pending = exportChart();
  state.selected.splice(1, 1, "R3", "R4");
  await pending;
  assert.equal(downloads[3].name, "compare-2-wins.csv");
  assert.match(downloads[3].data, /,R1,R2\n/);
  assert.match(downloads[3].data, /\n2,20,20\n/);
});

test("UI reads config/model/character translations from dashboard.json without hardcoding training keys", () => {
  for (const coupledKey of ["combat_lambda", "logit_softcap", "combat_entropy_weight", "Public entities", "Ironclad"]) {
    assert.equal(UI_HTML.includes(coupledKey), false, `dashboard_ui.html must not hardcode ${coupledKey}`);
  }
  assert.deepEqual(DASHBOARD_CFG.config_hidden, [
    "experiment_dir", "elapsed_seconds", "optimizer_updates", "critic_move_vocabulary_id",
  ]);
  const ctx = loadUiSandbox();
  ctx.applyDashboardConfig(DASHBOARD_CFG);
  assert.equal(ctx.formatConfigValue(["Ironclad", "Silent"]), "铁甲战士、静默猎手");
  assert.equal(
    ctx.formatConfigValue({ combat_entropy_weight: 0.0025, between_combat_entropy_weight: 0.006 }),
    "战斗熵系数 0.0025 / 局外熵系数 0.006",
  );
  assert.equal(ctx.modelNodeTitle("Public scene"), "场景主干");
  assert.equal(ctx.modelPortLabel("public_entity_recipes"), "公开实体");

  // Topbar has 10 grouped tabs (credit merged into signal) and auth gate renders blur preview + GitHub login
  assert.equal(DASHBOARD_CFG.tabs.length, 10);
  assert.equal(DASHBOARD_CFG.tabs.some((t) => t.id === "credit"), false);
  assert.deepEqual(
    Array.from(new Set(DASHBOARD_CFG.tabs.map((t) => t.group))),
    ["progress", "diag", "archive"],
  );
  const gateHtml = ctx.renderAuthGate({
    message: "登录后可查看调整记录",
    authUrl: "/api/checkpoint-auth?tab=changelog",
    variant: "changelog",
  });
  assert.equal(gateHtml.includes("auth-blur-preview"), true);
  assert.equal(gateHtml.includes("/api/checkpoint-auth?tab=changelog"), true);
  assert.equal(gateHtml.includes("GitHub 登录"), true);
});

test("run-item never shrinks vertically and view settings bar exposes log-scale controls without duplicate theme dropdown", () => {
  const runItemBlock = /\.run-item\s*\{[\s\S]*?\}/.exec(UI_HTML);
  assert.ok(runItemBlock, "Expected .run-item CSS rule");
  assert.match(runItemBlock[0], /flex:\s*0\s+0\s+auto|flex-shrink:\s*0/, ".run-item must not shrink inside .run-list");
  assert.equal(UI_HTML.includes('id="themeSelect"'), false);
  assert.equal(UI_HTML.includes('id="themeBtn"'), true);
  assert.equal(UI_HTML.includes('id="xScaleSelect"'), true);
  assert.equal(UI_HTML.includes('id="yScaleSelect"'), true);
});

test("theme mode supports follow-system auto mode and reacts to OS color-scheme changes", () => {
  const ctx = loadUiSandbox();
  let currentAttr = "dark";
  let osPrefersLight = false;
  let mediaChangeHandler = null;
  ctx.document.documentElement.setAttribute = (k, v) => {
    if (k === "data-theme") currentAttr = v;
  };
  ctx.document.documentElement.getAttribute = (k) => (k === "data-theme" ? currentAttr : null);
  ctx.window.matchMedia = (q) => ({
    matches: q === "(prefers-color-scheme: light)" ? osPrefersLight : false,
    addEventListener(ev, fn) { if (ev === "change") mediaChangeHandler = fn; },
  });

  // Follow system: dark when OS is dark, light when OS switches to light
  ctx.applyTheme("auto", { persist: false, rerender: false });
  assert.equal(ctx.__test.state.themeMode, "auto");
  assert.equal(currentAttr, "dark");

  osPrefersLight = true;
  ctx.applyTheme("auto", { persist: false, rerender: false });
  assert.equal(currentAttr, "light");

  // Explicit dark/light overrides OS preference
  ctx.applyTheme("dark", { persist: false, rerender: false });
  assert.equal(ctx.__test.state.themeMode, "dark");
  assert.equal(currentAttr, "dark");

  osPrefersLight = false;
  ctx.applyTheme("light", { persist: false, rerender: false });
  assert.equal(ctx.__test.state.themeMode, "light");
  assert.equal(currentAttr, "light");
  assert.equal(mediaChangeHandler, null); // listener was attached during boot before override
});

test("estimateRemainingTime predicts strictly from (round_steps, round_elapsed) across linear, nonlinear, and resumed runs", () => {
  const ctx = loadUiSandbox();

  // 1. Constant linear speed: 10s/round from R10..R200 -> target R400 should be ~2000s
  const linSteps = Array.from({ length: 20 }, (_, i) => (i + 1) * 10);
  const linElapsed = linSteps.map((r) => r * 10);
  const linEst = ctx.estimateRemainingTime({ round_steps: linSteps, round_elapsed: linElapsed }, 400, 200);
  assert.ok(linEst && Math.abs(linEst.seconds - 2000) < 60, `Expected ~2000s, got ${linEst?.seconds}`);

  // 2. Concave logarithmic ramp-up: t'(r) = 2 + 3*ln(r+1) -> target R2000 from R1..R1000
  const g = (r) => (r + 1) * Math.log(r + 1) - r;
  const nlSteps = Array.from({ length: 40 }, (_, i) => (i + 1) * 25);
  const nlElapsed = nlSteps.map((r) => 2 * r + 3 * g(r));
  const trueRem = (2 * 2000 + 3 * g(2000)) - (2 * 1000 + 3 * g(1000));
  const nlEst = ctx.estimateRemainingTime({ round_steps: nlSteps, round_elapsed: nlElapsed }, 2000, 1000);
  assert.ok(nlEst && Math.abs(nlEst.seconds - trueRem) / trueRem < 0.05,
    `Expected ~${trueRem.toFixed(0)}s (log_rate), got ${nlEst?.seconds?.toFixed(0)}s (${nlEst?.model})`);

  // 3. Pause/resume timer reset: first segment 20s/r (R10..R100), second segment 5s/r (R110..R250) -> uses latest segment
  const resSteps = [10, 40, 70, 100, 110, 130, 150, 170, 190, 210, 230, 250];
  const resElapsed = [200, 800, 1400, 2000, 50, 150, 250, 350, 450, 550, 650, 750];
  const resEst = ctx.estimateRemainingTime({ round_steps: resSteps, round_elapsed: resElapsed }, 350, 250);
  assert.ok(resEst && Math.abs(resEst.seconds - 500) < 40, `Expected ~500s from resumed segment, got ${resEst?.seconds}`);

  // 4. getRunEta only returns ETA for active incomplete runs
  ctx.__test.state.seriesByRun = { r1: { round_steps: linSteps, round_elapsed: linElapsed } };
  assert.ok(ctx.getRunEta({ id: "r1", active: true, completed: false, latest_round: 200, target_rounds: 400 }));
  assert.equal(ctx.getRunEta({ id: "r1", active: false, completed: false, latest_round: 200, target_rounds: 400 }), null);
  assert.equal(ctx.getRunEta({ id: "r1", active: true, completed: true, latest_round: 400, target_rounds: 400 }), null);
});

test("xScale and yScale log modes handle positive, zero, and all-nonpositive charts safely", () => {
  const ctx = loadUiSandbox();
  ctx.__test.state.smoothing = 0;
  ctx.__test.state.xScale = "log";
  ctx.__test.state.yScale = "log";

  // Series with x=0 and y<=0 mixed with positive values
  const mixed = [{ label: "R1", xs: [0, 1, 10, 100], ys: [0, 0, 0.2, 0.8], color: "--c-run-0" }];
  const opt = ctx.makeEChartOption({ id: "core_win", title: "训练通关率", fmt: "pct" }, mixed, { containerWidth: 480 });
  assert.equal(opt.xAxis.type, "log");
  assert.equal(opt.yAxis.type, "log");
  assert.deepEqual(JSON.parse(JSON.stringify(opt.series[0].data)), [[1, null], [10, 0.2], [100, 0.8]]);
  assert.ok(opt.yAxis.min({ min: 0.2, max: 0.8 }) > 0);

  // Series with all zeros / negatives must fall back to linear Y axis instead of crashing ECharts
  const nonPos = [{ label: "R1", xs: [1, 10, 100], ys: [0, -0.5, 0], color: "--c-run-0" }];
  const optFallback = ctx.makeEChartOption({ id: "sys_budget", title: "超预算", fmt: "int" }, nonPos, { containerWidth: 480 });
  assert.equal(optFallback.xAxis.type, "log");
  assert.equal(optFallback.yAxis.type, "value");
  assert.deepEqual(JSON.parse(JSON.stringify(optFallback.series[0].data)), [[1, 0], [10, -0.5], [100, 0]]);
});

test("charts enable dual-axis (X+Y) zoom, per-chart Y dataZoom IDs, and Magic Mouse zoom/pan math", () => {
  const ctx = loadUiSandbox();
  const opt = ctx.makeEChartOption(
    { id: "core_floors", title: "训练平均楼层", fmt: "num1" },
    [{ label: "R1", xs: [1, 2, 3], ys: [10, 20, 30], color: "--c-run-0" }],
    { containerWidth: 480, yZoomRange: { start: 20, end: 80 } },
  );
  assert.equal(opt.toolbox.feature.dataZoom.xAxisIndex, 0);
  assert.equal(opt.toolbox.feature.dataZoom.yAxisIndex, 0);
  assert.equal(opt.dataZoom.length, 2);
  assert.equal(opt.dataZoom[0].id, "dzX");
  assert.equal(opt.dataZoom[0].xAxisIndex, 0);
  assert.equal(opt.dataZoom[0].zoomOnMouseWheel, false);
  assert.equal(opt.dataZoom[1].id, "dzY_core_floors");
  assert.equal(opt.dataZoom[1].yAxisIndex, 0);
  assert.equal(opt.dataZoom[1].start, 20);
  assert.equal(opt.dataZoom[1].end, 80);

  // Zooming in by 0.5 around anchor 0.25 keeps anchor fixed at 25%
  const zoomed = ctx.computeZoomWindow(null, 0.5, 0.25);
  assert.ok(zoomed && Math.abs(zoomed.start - 12.5) < 1e-6 && Math.abs(zoomed.end - 62.5) < 1e-6);

  // Zooming all the way back out returns null (full range)
  assert.equal(ctx.computeZoomWindow(zoomed, 3, 0.5), null);

  // Panning shifts window and clamps cleanly at [0, 100]
  const pannedRight = ctx.computePanWindow({ start: 20, end: 60 }, 0.5);
  assert.deepEqual(JSON.parse(JSON.stringify(pannedRight)), { start: 40, end: 80 });
  const pannedClamp = ctx.computePanWindow({ start: 20, end: 60 }, 2.0);
  assert.deepEqual(JSON.parse(JSON.stringify(pannedClamp)), { start: 60, end: 100 });
  assert.equal(ctx.computePanWindow(null, 0.2), null);

  // Silent + escapeConnect batched dispatch prevents echarts.connect N^2 freeze storms,
  // and scheduleAxisZoom coalesces rapid wheel events into one animation frame.
  const callsA = [];
  const callsB = [];
  const makeEntry = (id, calls) => ({
    spec: { id },
    box: { classList: { toggle() {}, remove() {} }, getBoundingClientRect() { return { top: 0, bottom: 250 }; } },
    chart: { dispatchAction(payload, opts) { calls.push({ payload, opts }); }, resize() {}, dispose() {} },
    yZoomRange: null,
    boxZoomActive: false,
  });
  const entryA = makeEntry("a", callsA);
  const entryB = makeEntry("b", callsB);
  ctx.__test.state.charts.set("a", entryA);
  ctx.__test.state.charts.set("b", entryB);

  const rafQueue = [];
  ctx.requestAnimationFrame = (fn) => { rafQueue.push(fn); return rafQueue.length; };
  for (let i = 1; i <= 10; i++) {
    ctx.scheduleAxisZoom(entryA, { start: i, end: 100 - i }, { start: i * 2, end: 100 - i * 2 });
  }
  assert.equal(rafQueue.length, 1, "10 wheel ticks must coalesce into 1 rAF callback");
  assert.equal(callsA.length, 0, "dispatchAction must wait until rAF flush");
  rafQueue.shift()();
  assert.equal(callsA.length, 1, "entryA X+Y update must batch into 1 dispatchAction");
  assert.equal(callsA[0].payload.escapeConnect, true);
  assert.equal(callsA[0].opts?.silent, true);
  assert.equal(callsA[0].payload.batch.length, 2);
  assert.equal(callsB.length, 1, "entryB receives only 1 silent X update");
  assert.equal(callsB[0].payload.escapeConnect, true);
  assert.equal(callsB[0].opts?.silent, true);
  assert.equal(callsB[0].payload.dataZoomId, "dzX");
});

test("Command+K search matches Chinese metric titles, raw metric keys, tabs, and runs", () => {
  const ctx = loadUiSandbox();
  ctx.applyDashboardConfig(DASHBOARD_CFG);
  ctx.__test.state.runs = [
    { id: "g4-l8-run", name: "g4-l8-run", active: true, completed: false, latest_round: 120, target_rounds: 512 },
  ];
  ctx.__test.state.selected = ["g4-l8-run"];
  ctx.__test.state.seriesByRun = {
    "g4-l8-run": {
      round_steps: [1, 2],
      round_metrics: { "opt/approx_kl": [0.01, 0.02], "core/mean_floors": [12, 18] },
      eval_steps: [128],
      eval_metrics: { "eval/mean_floors": [35] },
      train_chars: {},
      eval_chars: {},
    },
  };

  const byKey = ctx.searchCommandItems("approx_kl");
  assert.ok(byKey.length >= 1);
  assert.equal(byKey[0].kind, "chart");
  assert.equal(byKey[0].spec.key, "opt/approx_kl");

  const byChineseMultiToken = ctx.searchCommandItems("核心 楼层");
  assert.ok(byChineseMultiToken.some((it) => it.kind === "chart" && it.spec.id === "core_floors"));

  const byRun = ctx.searchCommandItems("g4-l8");
  assert.ok(byRun.some((it) => it.kind === "run" && it.runId === "g4-l8-run"));

  const byTab = ctx.searchCommandItems("留出评估");
  assert.ok(byTab.some((it) => it.kind === "tab" && it.tabId === "eval"));
});

test("global keyboard shortcuts handle Cmd+K, tabs, theme, scales, settings bar, and ignore editable inputs", () => {
  const ctx = loadUiSandbox();
  ctx.applyDashboardConfig(DASHBOARD_CFG);
  let prevented = 0;
  const ev = (key, extra = {}) => ({
    key,
    metaKey: false,
    ctrlKey: false,
    altKey: false,
    shiftKey: false,
    target: { tagName: "BODY" },
    preventDefault() { prevented++; },
    ...extra,
  });

  // Number key switches tab (2 -> core)
  assert.equal(ctx.handleGlobalKeydown(ev("2")), true);
  assert.equal(ctx.__test.state.tab, "core");

  // ] advances to next tab (eval), [ moves back (core)
  assert.equal(ctx.handleGlobalKeydown(ev("]")), true);
  assert.equal(ctx.__test.state.tab, "eval");
  assert.equal(ctx.handleGlobalKeydown(ev("[")), true);
  assert.equal(ctx.__test.state.tab, "core");

  // t cycles theme auto -> dark -> light -> auto
  assert.equal(ctx.__test.state.themeMode, "auto");
  assert.equal(ctx.handleGlobalKeydown(ev("t")), true);
  assert.equal(ctx.__test.state.themeMode, "dark");
  assert.equal(ctx.handleGlobalKeydown(ev("t")), true);
  assert.equal(ctx.__test.state.themeMode, "light");

  // x and y toggle log scales
  assert.equal(ctx.handleGlobalKeydown(ev("x")), true);
  assert.equal(ctx.__test.state.xScale, "log");
  assert.equal(ctx.handleGlobalKeydown(ev("y")), true);
  assert.equal(ctx.__test.state.yScale, "log");

  // s toggles display settings bar
  const bar = ctx.document.getElementById("viewSettingsBar");
  assert.equal(bar.classList.contains("open"), false);
  assert.equal(ctx.handleGlobalKeydown(ev("s")), true);
  assert.equal(bar.classList.contains("open"), true);

  // Plain shortcuts must be ignored while typing inside an <input>
  assert.equal(ctx.handleGlobalKeydown(ev("x", { target: { tagName: "INPUT" } })), false);
  assert.equal(ctx.__test.state.xScale, "log");

  // Cmd+K opens command palette even from an <input>, and Escape closes it
  const backdrop = ctx.document.getElementById("cmdPaletteBackdrop");
  assert.equal(ctx.handleGlobalKeydown(ev("k", { metaKey: true, target: { tagName: "INPUT" } })), true);
  assert.equal(backdrop.classList.contains("open"), true);
  assert.equal(ctx.handleGlobalKeydown(ev("Escape")), true);
  assert.equal(backdrop.classList.contains("open"), false);
  assert.ok(prevented >= 1);
});

test("performance optimizations memoize getRunEta, reuse Cmd+K catalog, and skip hidden background polls", async () => {
  const ctx = loadUiSandbox();
  const steps = Array.from({ length: 20 }, (_, i) => (i + 1) * 10);
  const elapsed = steps.map((r) => r * 10);
  const series = { round_steps: steps, round_elapsed: elapsed };
  ctx.__test.state.seriesByRun = { r1: series };
  const run = { id: "r1", active: true, completed: false, latest_round: 200, target_rounds: 400 };

  const first = ctx.getRunEta(run);
  const second = ctx.getRunEta(run);
  assert.ok(first && first === second, "Repeated getRunEta calls with unchanged series must return memoized object");

  // Appending a new round invalidates cache and recomputes
  steps.push(210);
  elapsed.push(2100);
  const updated = ctx.getRunEta({ ...run, latest_round: 210 });
  assert.ok(updated && updated !== first && updated.seconds < first.seconds);

  // Hidden tab skips automatic background polls
  await new Promise((resolve) => setImmediate(resolve)); // Finish initial boot refresh
  let fetches = 0;
  ctx.fetch = async () => { fetches++; return { ok: true, json: async () => ({ runs: [] }) }; };
  ctx.document.hidden = true;
  await ctx.refreshAll({ fromPoll: true });
  assert.equal(fetches, 0, "Background poll must be skipped when document.hidden is true");
  ctx.document.hidden = false;
  await ctx.refreshAll({ fromPoll: true });
  assert.equal(fetches, 1, "Visible poll must fetch normally");
});

test("checkpoint sidebar labels complete checkpoints only when all three files are present", async () => {
  const ctx = loadUiSandbox();
  await new Promise((resolve) => setImmediate(resolve));
  const { state } = ctx.__test;
  state.selected = ["R1"];
  state.runs = [{ id: "R1", experiment: "R1" }];

  const remoteBox = { innerHTML: "" };
  const body = ctx.document.getElementById("ckptSideBody");
  body.querySelector = (sel) => {
    if (sel === "#ckptRemoteBox") return remoteBox;
    return null;
  };
  ctx.fetch = async (url) => {
    assert.match(String(url), /\/api\/checkpoints\?exp=R1$/);
    return {
      ok: true,
      status: 200,
      headers: { get() { return "application/json"; } },
      json: async () => ({
        experiment: "R1",
        shared_files: [
          { name: "model.json", path: "model.json", size: 100, role: "inference" },
          { name: "training.json", path: "training.json", size: 200, role: "resume" },
        ],
        rounds: [
          {
            round: 128,
            complete: false,
            missing_files: ["optimizer.pt"],
            files: [
              { name: "checkpoint.json", path: "round-128/checkpoint.json", size: 300, role: "inference" },
              { name: "model.pt", path: "round-128/model.pt", size: 1024, role: "inference" },
            ],
          },
          {
            round: 96,
            files: [
              { name: "optimizer.pt", path: "round-96/optimizer.pt", size: 2048, role: "resume" },
            ],
          },
          {
            round: 64,
            complete: true,
            missing_files: [],
            files: [
              { name: "checkpoint.json", path: "round-64/checkpoint.json", size: 300, role: "inference" },
              { name: "model.pt", path: "round-64/model.pt", size: 1024, role: "inference" },
              { name: "optimizer.pt", path: "round-64/optimizer.pt", size: 2048, role: "resume" },
            ],
          },
        ],
        archived_logs: [],
      }),
    };
  };

  await ctx.loadSidebarCheckpoints(true);
  const cards = remoteBox.innerHTML.split('<div class="ckpt-round">').slice(1);
  assert.equal(cards.length, 3);

  const groupLabelsOf = (cardHtml) =>
    Array.from(cardHtml.matchAll(/<div class="ckpt-group-label">([^<]+)<\/div>/g), (m) => m[1]);
  const pillsOf = (cardHtml) =>
    Array.from(cardHtml.matchAll(/<span class="status-pill">([^<]+)<\/span>/g), (m) => m[1]);

  // R128 missing optimizer.pt: must NOT display 完整检查点 even though shared training.json exists
  assert.match(cards[0], /R128/);
  assert.deepEqual(groupLabelsOf(cards[0]), ["推理权重", "不完整检查点"]);
  assert.deepEqual(pillsOf(cards[0]), ["不完整", "缺件：optimizer.pt"]);

  // R96 only has optimizer.pt (without worker complete flag): must still detect missing files
  assert.match(cards[1], /R96/);
  assert.deepEqual(groupLabelsOf(cards[1]), ["推理权重", "不完整检查点"]);
  assert.deepEqual(pillsOf(cards[1]), ["不完整", "缺件：checkpoint.json、model.pt"]);

  // R64 has all 3 files: must display 完整检查点 and NOT 不完整检查点
  assert.match(cards[2], /R64/);
  assert.deepEqual(groupLabelsOf(cards[2]), ["推理权重", "完整检查点"]);
  assert.deepEqual(pillsOf(cards[2]), []);
});

test("computeChartDataSig detects middle-point replacement and adjustment round changes while preserving deferred interaction refresh", () => {
  const ctx = loadUiSandbox();
  ctx.applyDashboardConfig(DASHBOARD_CFG);
  const { state } = ctx.__test;
  state.selected = ["R1"];
  state.smoothing = 0;

  const spec = { id: "core_win", tab: "core", title: "训练通关率", kind: "round", key: "core/win_rate", fmt: "pct", y_bounds: [0, 1] };

  // Counterexample 1: same xs, same endpoints, same weighted linear sum (0.2*1+0.4*2+0.8*3 === 0.4*1+0.3*2+0.8*3 === 3.4)
  state.seriesByRun = { R1: { round_steps: [1, 2, 3], round_metrics: { "core/win_rate": [0.2, 0.4, 0.8] }, adjustments: [] } };
  const seriesA = [{ label: "R1", xs: [1, 2, 3], ys: [0.2, 0.4, 0.8], color: "--c-run-0" }];
  const seriesB = [{ label: "R1", xs: [1, 2, 3], ys: [0.4, 0.3, 0.8], color: "--c-run-0" }];
  const sigA = ctx.computeChartDataSig(spec, seriesA, "dark", false, 10);
  const sigA2 = ctx.computeChartDataSig(spec, seriesA, "dark", false, 10);
  const sigB = ctx.computeChartDataSig(spec, seriesB, "dark", false, 10);
  assert.equal(sigA, sigA2, "Identical chart inputs must produce an identical signature");
  assert.notEqual(sigA, sigB, "Replacing [0.2, 0.4, 0.8] with [0.4, 0.3, 0.8] must invalidate chart cache signature");

  const optA = ctx.makeEChartOption(spec, seriesA, { containerWidth: 400 });
  const optB = ctx.makeEChartOption(spec, seriesB, { containerWidth: 400 });
  assert.notDeepEqual(JSON.parse(JSON.stringify(optA.series[0].data)), JSON.parse(JSON.stringify(optB.series[0].data)));

  // Counterexample 2: moving the single adjustment mark from R1 to R2 (adjustments.length stays 1)
  state.seriesByRun = {
    R1: {
      round_steps: [1, 2, 3],
      round_metrics: { "core/win_rate": [0.2, 0.4, 0.8] },
      adjustments: [{ round: 1, changes: [{ key: "learning_rate", before: 1e-4, after: 2e-4 }], note: "lr" }],
    },
  };
  const sigAdjR1 = ctx.computeChartDataSig(spec, seriesA, "dark", false, 10);
  const optAdjR1 = ctx.makeEChartOption(spec, seriesA, { containerWidth: 400 });
  assert.equal(optAdjR1.series[0].markLine.data[0].xAxis, 1);

  state.seriesByRun.R1.adjustments = [{ round: 2, changes: [{ key: "learning_rate", before: 1e-4, after: 2e-4 }], note: "lr" }];
  const sigAdjR2 = ctx.computeChartDataSig(spec, seriesA, "dark", false, 10);
  const optAdjR2 = ctx.makeEChartOption(spec, seriesA, { containerWidth: 400 });
  assert.equal(optAdjR2.series[0].markLine.data[0].xAxis, 2);
  assert.notEqual(sigAdjR1, sigAdjR2, "Moving an adjustment mark from R1 to R2 must change chart signature");

  // Editing an adjustment note at the same round must also invalidate the signature
  state.seriesByRun.R1.adjustments = [{ round: 2, changes: [{ key: "learning_rate", before: 1e-4, after: 2e-4 }], note: "lr-v2" }];
  const sigAdjNote = ctx.computeChartDataSig(spec, seriesA, "dark", false, 10);
  assert.notEqual(sigAdjR2, sigAdjNote, "Changing an adjustment note must change chart signature");

  // Verify renderCharts redraws on signature change, skips when unchanged, and defers while isInteracting === true
  const setOptionCalls = [];
  const fakeChart = {
    setOption(opt, opts) { setOptionCalls.push({ opt, opts }); },
    dispatchAction() {},
    resize() {},
    dispose() {},
    on() {},
    getOption() { return { dataZoom: [] }; },
  };
  const echartsStub = {
    init() { return fakeChart; },
    connect() {},
  };
  ctx.echarts = echartsStub;
  ctx.window.echarts = echartsStub;
  const grid = ctx.document.getElementById("chartsGrid");
  grid.children = [];
  grid.clientWidth = 400;
  grid.removeChild = (el) => {
    const i = grid.children.indexOf(el);
    if (i >= 0) grid.children.splice(i, 1);
  };
  grid.insertBefore = (el, ref) => {
    const existingIdx = grid.children.indexOf(el);
    if (existingIdx >= 0) grid.children.splice(existingIdx, 1);
    const refIdx = ref ? grid.children.indexOf(ref) : -1;
    if (refIdx >= 0) grid.children.splice(refIdx, 0, el);
    else grid.children.push(el);
    el.parentNode = grid;
  };
  const contentEl = ctx.document.getElementById("content");
  contentEl.scrollTop = 0;

  // Pre-seed a single chart entry using the real dashboard.json spec and buildChartSeries output
  const coreWinSpec = DASHBOARD_CFG.charts.find((c) => c.id === "core_win");
  state.tab = "core";
  state.runs = [{ id: "R1", name: "R1" }];
  state.seriesByRun = {
    R1: {
      round_steps: [1, 2, 3],
      round_metrics: { "core/win_rate": [0.2, 0.4, 0.8] },
      adjustments: [{ round: 1, changes: [{ key: "learning_rate", before: 1e-4, after: 2e-4 }], note: "lr" }],
    },
  };
  const initialSig = ctx.computeChartDataSig(coreWinSpec, ctx.buildChartSeries(coreWinSpec), "dark", false, 10);
  const card = {
    dataset: { chartId: coreWinSpec.id },
    parentNode: grid,
    removeChild() {},
  };
  grid.children.push(card);
  const entry = {
    card,
    latestEl: { textContent: "" },
    box: { clientWidth: 400, classList: { toggle() {}, remove() {} } },
    chart: fakeChart,
    spec: coreWinSpec,
    dataSig: initialSig,
    theme: "dark",
    gridTop: 24,
    yZoomRange: null,
    boxZoomActive: false,
    legendSelected: null,
    lastPointer: null,
    isPointerInside: false,
    isInteracting: false,
    pendingUpdate: null,
  };
  state.charts.clear();
  state.charts.set(coreWinSpec.id, entry);

  // 1. Unchanged data -> must NOT call setOption
  ctx.renderCharts();
  assert.equal(setOptionCalls.length, 0);

  // 2. Replace middle point [0.2, 0.4, 0.8] -> [0.4, 0.3, 0.8] -> MUST trigger setOption immediately
  state.seriesByRun.R1.round_metrics["core/win_rate"] = [0.4, 0.3, 0.8];
  ctx.renderCharts();
  assert.equal(setOptionCalls.length, 1);
  assert.deepEqual(
    JSON.parse(JSON.stringify(setOptionCalls[0].opt.series[0].data)),
    [[1, 0.4], [2, 0.3], [3, 0.8]],
  );

  // 3. Move adjustment mark from R1 to R2 while user is interacting -> defer into pendingUpdate, flush on release
  entry.isInteracting = true;
  state.seriesByRun.R1.adjustments = [{ round: 2, changes: [{ key: "learning_rate", before: 1e-4, after: 2e-4 }], note: "lr" }];
  ctx.renderCharts();
  assert.equal(setOptionCalls.length, 1, "Update must be deferred while entry.isInteracting is true");
  assert.ok(entry.pendingUpdate, "Deferred update must be queued on entry.pendingUpdate");

  ctx.releaseChartInteractions();
  assert.equal(entry.isInteracting, false);
  assert.equal(entry.pendingUpdate, null);
  assert.equal(setOptionCalls.length, 2, "Pending update must flush once interaction ends");
  assert.equal(setOptionCalls[1].opt.series[0].markLine.data[0].xAxis, 2);

  // 4. A -> B -> A while interacting: returning to A clears pending B so releasing interaction never replays stale B
  const dataA = [0.4, 0.3, 0.8];
  const dataB = [0.1, 0.9, 0.8];
  const dataC = [0.5, 0.6, 0.9];
  assert.deepEqual(
    JSON.parse(JSON.stringify(setOptionCalls.at(-1).opt.series[0].data)),
    [[1, 0.4], [2, 0.3], [3, 0.8]],
  );
  entry.isInteracting = true;
  state.seriesByRun.R1.round_metrics["core/win_rate"] = dataB;
  ctx.renderCharts();
  assert.equal(setOptionCalls.length, 2, "B must stay deferred while interacting");
  assert.ok(entry.pendingUpdate, "B enters pendingUpdate slot");

  state.seriesByRun.R1.round_metrics["core/win_rate"] = dataA;
  ctx.renderCharts();
  assert.equal(entry.pendingUpdate, null, "Returning to displayed signature A must clear stale pendingUpdate B");

  ctx.releaseChartInteractions();
  assert.equal(entry.isInteracting, false);
  assert.equal(entry.pendingUpdate, null);
  assert.equal(setOptionCalls.length, 2, "Releasing interaction after A->B->A must not replay stale B");
  assert.deepEqual(
    JSON.parse(JSON.stringify(setOptionCalls.at(-1).opt.series[0].data)),
    [[1, 0.4], [2, 0.3], [3, 0.8]],
  );

  // 5. A -> B -> C while interacting: releasing interaction applies latest C (not B)
  entry.isInteracting = true;
  state.seriesByRun.R1.round_metrics["core/win_rate"] = dataB;
  ctx.renderCharts();
  state.seriesByRun.R1.round_metrics["core/win_rate"] = dataC;
  ctx.renderCharts();
  ctx.releaseChartInteractions();
  assert.equal(setOptionCalls.length, 3);
  assert.deepEqual(
    JSON.parse(JSON.stringify(setOptionCalls.at(-1).opt.series[0].data)),
    [[1, 0.5], [2, 0.6], [3, 0.9]],
  );
});

test("cross-platform shortcut labels adapt to Mac vs Windows/Linux and wheel helpers handle Shift+Wheel & line-mode mice", () => {
  assert.equal(UI_HTML.includes("妙控鼠标"), false, "Shortcut UI copy must not single out Magic Mouse");
  const ctx = loadUiSandbox();

  // Platform detection across userAgentData, platform, and userAgent
  assert.equal(ctx.detectIsMacPlatform({ userAgentData: { platform: "macOS" } }), true);
  assert.equal(ctx.detectIsMacPlatform({ platform: "MacIntel" }), true);
  assert.equal(ctx.detectIsMacPlatform({ userAgentData: { platform: "Windows" }, platform: "Win32" }), false);
  assert.equal(ctx.detectIsMacPlatform({ platform: "Linux x86_64" }), false);

  // applyPlatformShortcutLabels updates search button, title, and shortcut modal keycaps per OS
  const modNodes = [{ textContent: "" }, { textContent: "" }];
  const altNodes = [{ textContent: "" }];
  const searchNodes = [{ textContent: "" }];
  const modalEl = ctx.document.getElementById("shortcutModal");
  modalEl.querySelectorAll = (sel) => {
    if (sel === "[data-mod-key]") return modNodes;
    if (sel === "[data-alt-key]") return altNodes;
    if (sel === "[data-search-kbd]") return searchNodes;
    return [];
  };
  const cmdBtn = ctx.document.getElementById("cmdSearchBtn");
  const attrs = {};
  cmdBtn.setAttribute = (k, v) => { attrs[k] = v; };
  const cmdKbd = ctx.document.getElementById("cmdKbd");

  ctx.applyPlatformShortcutLabels(false);
  assert.equal(cmdKbd.textContent, "Ctrl+K");
  assert.equal(attrs.title, "快速搜索指标、页面与实验 (Ctrl+K)");
  assert.deepEqual(modNodes.map((n) => n.textContent), ["Ctrl", "Ctrl"]);
  assert.deepEqual(altNodes.map((n) => n.textContent), ["Alt"]);
  assert.deepEqual(searchNodes.map((n) => n.textContent), ["Ctrl+K"]);

  ctx.applyPlatformShortcutLabels(true);
  assert.equal(cmdKbd.textContent, "⌘K");
  assert.equal(attrs.title, "快速搜索指标、页面与实验 (⌘K)");
  assert.deepEqual(modNodes.map((n) => n.textContent), ["⌘", "⌘"]);
  assert.deepEqual(altNodes.map((n) => n.textContent), ["⌥"]);
  assert.deepEqual(searchNodes.map((n) => n.textContent), ["⌘K"]);

  // Shift + Ctrl + Wheel where Chrome/Safari converts vertical wheel into deltaX (deltaY === 0)
  assert.equal(ctx.resolveWheelZoomDelta({ deltaX: 100, deltaY: 0, deltaMode: 0, shiftKey: true }), 100);
  // Line-mode wheel (Firefox on Windows/Linux: deltaMode === 1) normalizes lines to pixels
  assert.equal(ctx.resolveWheelZoomDelta({ deltaX: 0, deltaY: -3, deltaMode: 1, shiftKey: false }), -48);
  // Shift + Wheel horizontal pan works both when browser keeps deltaY and when it emits deltaX
  assert.deepEqual({ ...ctx.resolveWheelPanDelta({ deltaX: 0, deltaY: 3, deltaMode: 1, shiftKey: true }) }, { dx: 48, dy: 0 });
  assert.deepEqual({ ...ctx.resolveWheelPanDelta({ deltaX: 100, deltaY: 0, deltaMode: 0, shiftKey: true }) }, { dx: 100, dy: 0 });
  // Regular 2D trackpad pan preserves both axes
  assert.deepEqual({ ...ctx.resolveWheelPanDelta({ deltaX: 12, deltaY: -20, deltaMode: 0, shiftKey: false }) }, { dx: 12, dy: -20 });
});

test("omnidirectional Magic Mouse zoom, tiny deltas, narrow desktop viewports, and axis-dominant chart panning", () => {
  const ctx = loadUiSandbox();

  // 1. Narrow / split-screen desktop viewport (<= 900px) still mounts both X and Y dataZoom
  ctx.window.matchMedia = (q) => ({ matches: q === "(max-width: 900px)" });
  const compactOpt = ctx.makeEChartOption(
    { id: "core_floors", title: "训练平均楼层", fmt: "num1" },
    [{ label: "R1", xs: [1, 2, 3], ys: [10, 20, 30], color: "--c-run-0" }],
    { containerWidth: 720 },
  );
  assert.equal(compactOpt.dataZoom.length, 2, "Split-screen narrow viewport must not strip dataZoom");
  assert.equal(compactOpt.dataZoom[0].id, "dzX");
  assert.equal(compactOpt.dataZoom[1].id, "dzY_core_floors");

  // 2. Tiny Magic Mouse zoom-in ticks accumulate cleanly from [0, 100] instead of snapping back to null
  let win = null;
  for (let i = 0; i < 10; i++) {
    const f = ctx.computeWheelZoomFactor(-0.5);
    assert.ok(f < 1 && f > 0.99);
    win = ctx.computeZoomWindow(win, f, 0.5);
    assert.ok(win !== null, `Tick ${i} must not snap back to null when zooming in`);
  }
  assert.ok(win.end - win.start < 95, `10 tiny zoom-in ticks should noticeably zoom, got span=${win.end - win.start}`);
  // Zooming back out still snaps cleanly to null
  assert.equal(ctx.computeZoomWindow({ start: 0.1, end: 99.9 }, 1.01, 0.5), null);

  // 3. Notched wheel clicks clamp consistently while small touch deltas remain smooth
  assert.equal(ctx.computeWheelZoomFactor(-120), ctx.computeWheelZoomFactor(-48));
  assert.ok(ctx.computeWheelZoomFactor(-2) < 0.98);

  // 4. Modifier intents: Ctrl / Cmd / Alt-only dual zoom, Shift+mod Y-only, Alt+mod X-only
  assert.equal(ctx.resolveWheelZoomIntent({ ctrlKey: false, metaKey: false, altKey: false, shiftKey: false }), null);
  assert.deepEqual({ ...ctx.resolveWheelZoomIntent({ ctrlKey: true }) }, { zoomX: true, zoomY: true });
  assert.deepEqual({ ...ctx.resolveWheelZoomIntent({ metaKey: true }) }, { zoomX: true, zoomY: true });
  assert.deepEqual({ ...ctx.resolveWheelZoomIntent({ altKey: true }) }, { zoomX: true, zoomY: true });
  assert.deepEqual({ ...ctx.resolveWheelZoomIntent({ metaKey: true, shiftKey: true }) }, { zoomX: false, zoomY: true });
  assert.deepEqual({ ...ctx.resolveWheelZoomIntent({ metaKey: true, altKey: true }) }, { zoomX: true, zoomY: false });

  // 5. Omnidirectional Magic Mouse with Shift+Cmd does not flip sign to deltaX when deltaY is present
  assert.equal(ctx.resolveWheelZoomDelta({ deltaX: 15, deltaY: -2, deltaMode: 0, shiftKey: true }), -2);
  assert.equal(ctx.resolveWheelZoomDelta({ deltaX: 15, deltaY: 0, deltaMode: 0, shiftKey: false }), 0);

  // 6. Chart wheel pan suppresses Magic Mouse cross-axis noise so vertical page scroll is never hijacked
  assert.deepEqual(
    { ...ctx.resolveChartWheelPan({ deltaX: 3, deltaY: 40, deltaMode: 0, shiftKey: false }, { hasXZoom: true, hasYZoom: false }) },
    { dx: 0, dy: 0 },
  );
  assert.deepEqual(
    { ...ctx.resolveChartWheelPan({ deltaX: 25, deltaY: 4, deltaMode: 0, shiftKey: false }, { hasXZoom: true, hasYZoom: false }) },
    { dx: 25, dy: 0 },
  );
  assert.deepEqual(
    { ...ctx.resolveChartWheelPan({ deltaX: 15, deltaY: 12, deltaMode: 0, shiftKey: false }, { hasXZoom: true, hasYZoom: true }) },
    { dx: 15, dy: 12 },
  );
  assert.deepEqual(
    { ...ctx.resolveChartWheelPan({ deltaX: 2, deltaY: 30, deltaMode: 0, shiftKey: false }, { hasXZoom: true, hasYZoom: true }) },
    { dx: 0, dy: 30 },
  );
});

test("V6 dashboard presents greedy evaluation, HL-Gauss Critic, aux heads, unified GAE and policy distillation", () => {
  const ctx = loadUiSandbox();
  ctx.applyDashboardConfig(DASHBOARD_CFG);

  const byKey = Object.fromEntries(DASHBOARD_CFG.charts.filter((c) => c.key).map((c) => [c.key, c]));
  for (const key of [
    "core/mean_return",
    "eval/mean_win_rate",
    "opt/actor_steps_performed",
    "opt/optimizer_steps_performed",
    "opt/kl_early_stop",
    "critic/value_loss",
    "critic/win_loss",
    "critic/floors_loss",
    "critic/hp_loss",
    "critic/brier_score",
    "critic/combat_brier_score",
    "critic/between_combat_brier_score",
    "critic/combat_exit_value_jump",
    "signal/effective_gamma",
    "signal/effective_gae_lambda",
    "bootstrap/policy_kl",
    "bootstrap/combat_policy_kl",
    "bootstrap/between_combat_policy_kl",
    "bootstrap/critic_bce",
    "bootstrap/critic_brier",
    "bootstrap/critic_ev",
  ]) {
    assert.ok(byKey[key], `Expected V6 chart spec for ${key}`);
    assert.ok(byKey[key].title && byKey[key].title.length >= 4, `Expected readable Chinese title for ${key}`);
  }
  for (const removed of [
    "distill/policy_kl",
    "distill/critic_bce",
    "distill/phase",
    "opt/difference_loss",
    "critic/fork_rank_accuracy",
    "signal/fork_rate",
    "signal/between_causal_beta",
    "signal/between_control_variate_corr",
    "signal/effective_combat_lambda",
  ]) {
    assert.equal(byKey[removed], undefined, `Removed legacy chart ${removed} must not exist`);
  }

  // Character keys and model output ports use the same locale as their charts.
  assert.equal(ctx.formatConfigValue(["combat", "card_select", "map", "meta"]), "战斗、局外选牌、地图选路、商店/篝火/事件");
  assert.equal(
    ctx.formatConfigValue({ Ironclad: 9, Defect: 10 }),
    "铁甲战士 9 / 故障机器人 10",
  );
  assert.equal(ctx.modelPortLabel("win_logit"), "整局胜率 Logit");
  assert.equal(ctx.modelPortLabel("action_scores"), "动作联合对数概率");
  assert.equal(ctx.modelNodeTitle("Entity FFN"), "实体前馈变换");

  // Search also finds the new measurements by Chinese title.
  ctx.__test.state.runs = [{ id: "v5-run", name: "v5-run", active: true, completed: false, latest_round: 3, target_rounds: 3 }];
  ctx.__test.state.selected = ["v5-run"];
  ctx.__test.state.seriesByRun = {
    "v5-run": {
      round_steps: [1, 2],
      round_metrics: {
        "opt/actor_steps_performed": [4, 2],
        "critic/brier_score": [0.25, 0.35],
        "bootstrap/policy_kl": [0.5, 0.2],
      },
      eval_steps: [],
      eval_metrics: {},
      train_chars: {},
      eval_chars: {},
    },
  };
  assert.ok(ctx.searchCommandItems("actor_steps_performed").some((it) => it.kind === "chart" && it.spec.key === "opt/actor_steps_performed"));
  assert.ok(ctx.searchCommandItems("Brier").some((it) => it.kind === "chart" && it.spec.key === "critic/brier_score"));
  assert.ok(ctx.searchCommandItems("离线预热策略").some((it) => it.kind === "chart" && it.spec.key === "bootstrap/policy_kl"));
  const { state } = ctx.__test;
  state.tab = "overview";
  state.runs[0].latest_eval = { round: 2, mean_win_rate: 0.625, mean_floors: 30 };
  ctx.renderKpiStrip();
  const strip = ctx.document.getElementById("kpiStrip");
  assert.match(strip.innerHTML, /角色等权贪心胜率[\s\S]*62.5%/);
  state.runs[0].latest_eval.mean_win_rate = null;
  ctx.renderKpiStrip();
  assert.doesNotMatch(strip.innerHTML, /62.5%/);
});

test("curriculum evaluations label changing difficulty and retain the promotion diagnostics", () => {
  const ctx = loadUiSandbox();
  ctx.applyDashboardConfig(DASHBOARD_CFG);
  const { state } = ctx.__test;
  state.tab = "overview";
  state.selected = ["course"];
  state.runs = [{
    id: "course", name: "course", latest_round: 16, eval_count: 1,
    latest_eval: { round: 16, panel: "curriculum", mean_win_rate: null, curriculum_mean_win_rate: 0.625 },
    latest_eval_by_char: {
      铁甲战士: { round: 16, ascension: 2, valid_runs: 4, wins: 3, win_rate: 0.75,
        curriculum: { promoted: true, win_rate: 0.75, next_ascension: 3, attempts: 4,
          peak_eval_win_rate: null, in_backoff: false, promoted_round: 16, reasons: [] } },
      静默猎手: { round: 16, ascension: 3, valid_runs: 4, wins: 2, win_rate: 0.5,
        curriculum: { promoted: false, passed: false, win_rate: 0.5, next_ascension: 3, attempts: 4,
          peak_eval_win_rate: 0.65, in_backoff: true, promoted_round: 8, reasons: ["win_rate"] } },
    },
  }];
  ctx.renderKpiStrip();
  const strip = ctx.document.getElementById("kpiStrip").innerHTML;
  assert.match(strip, /课程贪心胜率（角色等权）[\s\S]*62.5%/);
  assert.doesNotMatch(strip, /角色等权贪心胜率/);
  ctx.renderEvalTable();
  const table = ctx.document.getElementById("evalTableWrap").innerHTML;
  assert.match(table, /课程评估/);
  assert.match(table, /A2[\s\S]*升至 A3/);
  assert.match(table, /75.0%[\s\S]*正常[\s\S]*R16/);
  assert.match(table, /胜率不足[\s\S]*65.0%[\s\S]*回退中[\s\S]*R8/);
  assert.ok(DASHBOARD_CFG.charts.some(c => c.key === "eval/curriculum_mean_win_rate" && c.title.includes("课程")));
  assert.match(ctx.formatConfigValue({ promotionWinRate: 0.55, cooldownRounds: 32 }), /升阶胜率门槛 0.55.*新晋冷却保护轮数 32/);
});

test("checkpoint auth redirect selects the exact training experiment regardless of benchmark ordering", async () => {
  const ctx = loadUiSandbox();
  await new Promise((resolve) => setImmediate(resolve));
  const { state } = ctx.__test;

  const benchRun = {
    id: "bench--trial",
    name: "bench/trial",
    benchmark: { measured_rounds: 4, warmup_rounds: 1 },
  };
  const trainRun = {
    id: "exp--bench--trial",
    name: "bench--trial",
    experiment: "bench--trial",
    benchmark: {},
  };

  const remoteBox = { innerHTML: "" };
  const ckptBody = ctx.document.getElementById("ckptSideBody");
  ckptBody.querySelector = (sel) => (sel === "#ckptRemoteBox" ? remoteBox : null);

  for (const orderedRuns of [
    [benchRun, trainRun],
    [trainRun, benchRun],
  ]) {
    state.runs = orderedRuns;
    state.selected = ["bench--trial"];
    state.sideTab = "cfg";
    const fetchedUrls = [];
    ctx.fetch = async (url) => {
      const str = String(url);
      fetchedUrls.push(str);
      if (str.startsWith("/api/series")) {
        return { ok: true, status: 200, json: async () => ({ series: {} }) };
      }
      if (str.startsWith("/api/checkpoints")) {
        return {
          ok: true,
          status: 200,
          headers: { get() { return "application/json"; } },
          json: async () => ({ experiment: "bench--trial", shared_files: [], rounds: [], archived_logs: [] }),
        };
      }
      return { ok: true, status: 200, json: async () => ({}) };
    };

    const matched = await ctx.openCheckpointsForExperiment("bench--trial");
    assert.equal(matched?.id, "exp--bench--trial");
    assert.deepEqual(Array.from(state.selected), ["exp--bench--trial"]);
    assert.equal(state.sideTab, "ckpt");
    assert.ok(
      fetchedUrls.some((u) => u.includes("/api/series?runs=exp--bench--trial")),
      `Expected /api/series for exp--bench--trial, got ${JSON.stringify(fetchedUrls)}`,
    );
    assert.ok(
      fetchedUrls.some((u) => u === "/api/checkpoints?exp=bench--trial"),
      `Expected /api/checkpoints?exp=bench--trial, got ${JSON.stringify(fetchedUrls)}`,
    );
  }

  // Benchmark-only list must never match as a training experiment.
  assert.equal(ctx.findTrainingRunByExperiment([benchRun], "bench--trial"), null);
});

test("getVisibleTabs hides empty tabs for bootstrap runs, falls back active tab, and restores tabs for RL runs", () => {
  const ctx = loadUiSandbox();
  ctx.applyDashboardConfig(DASHBOARD_CFG);
  const { state } = ctx.__test;

  // Before any series loads, all configured tabs stay visible.
  assert.equal(ctx.getVisibleTabs().length, DASHBOARD_CFG.tabs.length);

  // Pure Bootstrap run: only overview, opt, sys, changelog, model should appear.
  state.runs = [
    { id: "bs-1", name: "bs-1", active: true, completed: false },
    { id: "rl-1", name: "rl-1", active: true, completed: false, latest_eval_by_char: { 铁甲战士: { win_rate: 0.4 } } },
  ];
  state.selected = ["bs-1"];
  state.seriesByRun = {
    "bs-1": {
      round_steps: [1, 2],
      round_metrics: {
        "bootstrap/policy_kl": [0.3, 0.1],
        "sys/update_seconds": [80, 75],
      },
      eval_steps: [],
      eval_metrics: {},
      train_chars: {},
      eval_chars: {},
      adjustments: [{ round: 0, config: { learning_rate: 0.0008 } }],
    },
  };
  const bsTabIds = ctx.getVisibleTabs().map((t) => t.id);
  assert.deepEqual(bsTabIds, ["overview", "opt", "sys", "changelog", "model"]);
  assert.equal(ctx.searchCommandItems("留出评估").some((it) => it.kind === "tab" && it.tabId === "eval"), false);

  // Partial series object without eval_metrics/train_chars must not throw.
  state.seriesByRun["bs-partial"] = { round_steps: [1], round_metrics: { "bootstrap/policy_kl": [0.2] } };
  state.selected = ["bs-partial"];
  assert.deepEqual(ctx.getVisibleTabs().map((t) => t.id), ["overview", "opt", "model"]);
  state.selected = ["bs-1"];

  // Active hidden tab falls back to overview on renderTabs().
  state.tab = "eval";
  ctx.renderTabs();
  assert.equal(state.tab, "overview");

  // Keyboard navigation steps strictly across visible tabs.
  assert.equal(ctx.handleGlobalKeydown({ key: "]", target: { tagName: "BODY" } }), true);
  assert.equal(state.tab, "opt");
  assert.equal(ctx.handleGlobalKeydown({ key: "2", target: { tagName: "BODY" } }), true);
  assert.equal(state.tab, "opt");

  // Switching to an RL run restores core, eval, chars, and signal tabs.
  state.selected = ["rl-1"];
  state.seriesByRun["rl-1"] = {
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
    eval_chars: {},
    adjustments: [],
    config: { learning_rate: 0.0006 },
  };
  const rlTabIds = ctx.getVisibleTabs().map((t) => t.id);
  assert.deepEqual(rlTabIds, ["overview", "core", "eval", "chars", "opt", "critic", "signal", "sys", "changelog", "model"]);
});

test("selectRun updates tabs immediately on selection, deduplicates background poll races, and reuses cached series", async () => {
  const ctx = loadUiSandbox();
  await new Promise((resolve) => setImmediate(resolve));
  ctx.applyDashboardConfig(DASHBOARD_CFG);
  const { state } = ctx.__test;

  const bsRun = {
    id: "bs-1",
    name: "bs-1",
    active: false,
    completed: true,
    latest_round: 20,
    round_count: 20,
    eval_count: 0,
    updated_at: 100,
    file_bytes: 500,
    kpi: { bootstrap_policy_kl: 0.02 },
    config: { learning_rate: 0.0008 },
    adjustment_count: 1,
  };
  const rlRun = {
    id: "rl-1",
    name: "rl-1",
    active: false,
    completed: false,
    latest_round: 2240,
    round_count: 2240,
    eval_count: 17,
    updated_at: 200,
    file_bytes: 900000,
    kpi: { mean_floors: 39.2, win_rate: 0.41 },
    latest_eval_by_char: { 铁甲战士: { win_rate: 0.45 } },
    config: { learning_rate: 0.0006 },
    adjustment_count: 2,
  };
  const bsSeries = {
    round_steps: [1, 2],
    round_metrics: { "bootstrap/policy_kl": [0.3, 0.02], "sys/update_seconds": [80, 75] },
    eval_steps: [],
    eval_metrics: {},
    train_chars: {},
    eval_chars: {},
    adjustments: [{ round: 0, config: { learning_rate: 0.0008 } }],
  };
  const rlSeries = {
    round_steps: [1, 2],
    round_metrics: {
      "core/mean_floors": [30, 39.2],
      "opt/approx_kl": [0.002, 0.003],
      "critic/value_loss": [0.4, 0.35],
      "signal/combat_entropy": [0.6, 0.55],
      "sys/throughput_dec_s": [12000, 12500],
    },
    eval_steps: [128],
    eval_metrics: { "eval/mean_win_rate": [0.42] },
    train_chars: { floors: { 铁甲战士: [30, 39.2] } },
    eval_chars: {},
    adjustments: [],
    config: { learning_rate: 0.0006 },
  };

  const tabsEl = ctx.document.getElementById("tabs");
  const appendedTabs = [];
  Object.defineProperty(tabsEl, "innerHTML", {
    get() { return ""; },
    set() { appendedTabs.length = 0; },
    configurable: true,
  });
  tabsEl.appendChild = (node) => { appendedTabs.push(node); };

  state.runs = [bsRun, rlRun];
  state.selected = ["bs-1"];
  state.seriesByRun = { "bs-1": bsSeries };
  state.seriesCache.set("bs-1", { stamp: ctx.buildRunStamp("bs-1"), maxPts: 1200, data: bsSeries });
  state.lastSeriesStamp = ctx.buildSeriesStamp();
  ctx.renderTabs();

  const renderedTabLabels = () => appendedTabs
    .filter((ch) => typeof ch.onclick === "function")
    .map((ch) => ch.textContent);

  assert.equal(renderedTabLabels().includes("留出评估"), false);

  // Mock a slow /api/series fetch for rl-1 that resolves only when we trigger resolveRlFetch().
  let resolveRlFetch = null;
  let seriesFetchCount = 0;
  ctx.fetch = (url) => {
    const u = String(url);
    if (u.startsWith("/api/runs")) {
      return Promise.resolve({ ok: true, status: 200, json: async () => ({ runs: [bsRun, rlRun] }) });
    }
    if (u.startsWith("/api/series")) {
      seriesFetchCount++;
      return new Promise((resolve) => {
        resolveRlFetch = () => resolve({ ok: true, status: 200, json: async () => ({ series: { "rl-1": rlSeries } }) });
      });
    }
    return Promise.resolve({ ok: true, status: 200, json: async () => ({}) });
  };

  // Clicking rl-1 must update #tabs synchronously BEFORE /api/series resolves.
  ctx.selectRun("rl-1");
  assert.equal(seriesFetchCount, 1);
  assert.equal(renderedTabLabels().includes("留出评估"), true, "Tabs must update immediately on selectRun before /api/series finishes");
  assert.equal(renderedTabLabels().includes("核心指标"), true);

  // A 5s background refreshAll poll during the slow fetch must NOT cancel or duplicate the in-flight request.
  await ctx.refreshAll({ fromPoll: true });
  assert.equal(seriesFetchCount, 1, "Background poll must not start a duplicate /api/series fetch for the same in-flight stamp");

  // Completing the original fetch populates rl-1 series and caches it.
  resolveRlFetch();
  await new Promise((resolve) => setImmediate(resolve));
  await new Promise((resolve) => setImmediate(resolve));
  assert.ok(state.seriesByRun["rl-1"], "Original in-flight /api/series response must commit cleanly");
  assert.equal(state.lastSeriesStamp, ctx.buildSeriesStamp());

  // Switching back to cached bs-1 and then back to cached rl-1 must update tabs immediately with ZERO network fetches.
  ctx.selectRun("bs-1");
  assert.equal(seriesFetchCount, 1, "Cached bs-1 switch must not trigger /api/series");
  assert.equal(renderedTabLabels().includes("留出评估"), false);

  ctx.selectRun("rl-1");
  assert.equal(seriesFetchCount, 1, "Cached rl-1 switch must not trigger /api/series");
  assert.equal(renderedTabLabels().includes("留出评估"), true);
});

test("groupChartsForTab buckets charts by tab config, falls back to flat on single group, and persists collapse state", () => {
  const ctx = loadUiSandbox();
  ctx.applyDashboardConfig(DASHBOARD_CFG);
  const { state } = ctx.__test;

  const sampleItems = (specs) => specs.map((spec) => ({ spec, series: [{ label: "r1", xs: [1], ys: [0.5], color: "--c-run-0" }] }));

  // Critic tab has 3 configured groups; items across multiple groups must stay ordered by dashboard.json chart_groups.
  const criticSpecs = DASHBOARD_CFG.charts.filter((c) => c.tab === "critic");
  const criticGrouped = ctx.groupChartsForTab("critic", sampleItems(criticSpecs));
  assert.equal(criticGrouped.grouped, true);
  assert.deepEqual(
    Array.from(criticGrouped.groups, (g) => g.id),
    ["overall", "calibration", "schedule"],
  );
  assert.equal(criticGrouped.groups[1].label, "分域校准与方差解释");

  // Overview tab uses overview_group to group progress / diag / sys cleanly.
  const overviewSpecs = DASHBOARD_CFG.charts.filter((c) => c.overview);
  const overviewGrouped = ctx.groupChartsForTab("overview", sampleItems(overviewSpecs));
  assert.equal(overviewGrouped.grouped, true);
  assert.deepEqual(Array.from(overviewGrouped.groups, (g) => g.id), ["progress", "diag", "sys"]);

  // Single-group tab (chars) stays flat without redundant group headers.
  const charSpecs = DASHBOARD_CFG.charts.filter((c) => c.tab === "chars");
  const charsGrouped = ctx.groupChartsForTab("chars", sampleItems(charSpecs));
  assert.equal(charsGrouped.grouped, false);

  // Auto-discovered dynamic metrics map into semantic groups via inferAutoChartGroup.
  assert.equal(ctx.inferAutoChartGroup("critic", "critic/critic_decisions"), "schedule");
  assert.equal(ctx.inferAutoChartGroup("opt", "opt/ppo_epochs_completed"), "policy");
  assert.equal(ctx.inferAutoChartGroup("sys", "sys/gpu.temperature.gpu"), "gpu");
  assert.equal(ctx.inferAutoChartGroup("sys", "sys/replay_seconds"), "perf");

  // Collapsing and expanding a group persists to localStorage and expandChartGroupForSpec auto-expands it.
  const store = new Map();
  ctx.localStorage.setItem = (k, v) => { store.set(k, String(v)); };
  ctx.localStorage.getItem = (k) => (store.has(k) ? store.get(k) : null);
  ctx.setChartGroupCollapsed("critic:calibration", true);
  assert.equal(state.collapsedGroups.has("critic:calibration"), true);
  assert.match(store.get("autospire.collapsedGroups") || "", /critic:calibration/);
  state.tab = "critic";
  const brierSpec = DASHBOARD_CFG.charts.find((c) => c.id === "cr_brier");
  ctx.expandChartGroupForSpec(brierSpec);
  assert.equal(state.collapsedGroups.has("critic:calibration"), false);

  // Cmd+K search matches Chinese group labels too.
  state.runs = [{ id: "r1", name: "r1", active: true, completed: false }];
  state.selected = ["r1"];
  state.seriesByRun = { r1: { round_steps: [1], round_metrics: { "critic/brier_score": [0.4] } } };
  assert.ok(ctx.searchCommandItems("分域校准").some((it) => it.kind === "chart" && it.spec.id === "cr_brier"));

  // Column count slider normalizes 0/auto and 1..6 cleanly and toggles cols-fixed + --grid-cols.
  assert.equal(ctx.normalizeCols("0"), "auto");
  assert.equal(ctx.normalizeCols("6"), "6");
  assert.equal(ctx.normalizeCols("9"), "6");
  assert.equal(ctx.formatColsLabel("auto"), "自动");
  assert.equal(ctx.formatColsLabel("6"), "6 列");
  const cssProps = new Map();
  ctx.document.documentElement.style.setProperty = (k, v) => { cssProps.set(k, v); };
  ctx.document.documentElement.style.removeProperty = (k) => { cssProps.delete(k); };
  state.cols = "6";
  ctx.applyGridLayout(false);
  assert.equal(ctx.document.getElementById("chartsGrid").classList.contains("cols-fixed"), true);
  assert.equal(cssProps.get("--grid-cols"), "6");
  state.cols = "auto";
  ctx.applyGridLayout(false);
  assert.equal(ctx.document.getElementById("chartsGrid").classList.contains("cols-fixed"), false);
  assert.equal(cssProps.has("--grid-cols"), false);
});

test("buildChartSeries respects per-Act credit chart buckets and Chinese phase labels", () => {
  const ctx = loadUiSandbox();
  ctx.applyDashboardConfig(DASHBOARD_CFG);
  ctx.__test.state.selected = ["r1"];
  ctx.__test.state.seriesByRun = {
    r1: {
      round_steps: [1, 2],
      round_metrics: {
        "credit/act1/critic_explained_variance": [0.12, 0.25],
        "credit/act2/critic_explained_variance": [0.30, 0.42],
        "credit/act3/critic_explained_variance": [0.55, 0.61],
        "credit/combat/critic_bias": [0.02, 0.01],
        "credit/between_combat/critic_bias": [-0.01, 0.0],
      },
    },
  };
  const actSpec = DASHBOARD_CFG.charts.find((c) => c.id === "cr_act_ev");
  assert.ok(actSpec);
  const actSeries = ctx.buildChartSeries(actSpec);
  assert.deepEqual(Array.from(actSeries, (s) => s.label), ["第一幕", "第二幕", "第三幕+"]);
  assert.deepEqual(Array.from(actSeries[0].ys), [0.12, 0.25]);

  const domainSeries = ctx.buildChartSeries({
    id: "cr_bias", tab: "critic", kind: "credit", field: "critic_bias",
  });
  assert.deepEqual(Array.from(domainSeries, (s) => s.label), ["战斗", "非战斗"]);

  // Ensure none of the known per-Act or domain credit keys leak into auto-discovered charts.
  const effective = ctx.getEffectiveCharts();
  assert.equal(effective.some((c) => String(c.id).startsWith("auto:credit/")), false);

  // Forced cascading promotion renders A0->A2 badge cleanly in curriculumCells.
  const cellHtml = ctx.curriculumCells({
    wins: 180,
    valid_runs: 256,
    curriculum: {
      promoted: true,
      forced_by_win_rate: true,
      next_ascension: 2,
      attempts: 256,
      win_rate: 180 / 256,
      critic_runs: 0,
      critic_ev: null,
      critic_bss: null,
      preview_runs: 0,
      cascade: [
        { ascension: 0, next_ascension: 1, win_rate: 0.92, promoted: true },
        { ascension: 1, next_ascension: 2, win_rate: 0.88, promoted: true },
        { ascension: 2, next_ascension: 2, win_rate: 180 / 256, promoted: false },
      ],
    },
  });
  assert.match(cellHtml, /高速升至 A2 \(A0→A2\)/);
});

test("reflected model graphs translate all labels, expand explicit subnodes, and group config/signal sections", () => {
  const ctx = loadUiSandbox();
  ctx.applyDashboardConfig(DASHBOARD_CFG);
  const { state } = ctx.__test;

  const reflectedDoc = {
    format: "autospire-architecture-v1",
    metadata: [{ name: "Trainable parameters", value: "1,000,000" }],
    modules: [{
      inputs: [],
      outputs: [{ name: "action_scores" }],
      nodes: [
        {
          name: "entities",
          type: { name: "EntityRecipeEncoder" },
          inputs: [],
          outputs: [{ name: "entities->scene_encoder:entity_tokens" }],
          attributes: [
            { name: "parameter_count", value: "931,072" },
            { name: "parameter_share", value: "93.11%" },
          ],
          subnodes: [
            {
              name: "embedding",
              type: { name: "Embedding" },
              inputs: [],
              outputs: [{ name: "entities:embedding->entity_ffn_in" }],
              attributes: [{ name: "shape", value: "Embedding(4799×256)" }, { name: "parameter_count", value: "800,000" }],
            },
            {
              name: "entity_ffn_in",
              type: { name: "FrozenLinear" },
              inputs: [{ name: "entities:embedding->entity_ffn_in" }],
              outputs: [{ name: "entities->scene_encoder:entity_tokens" }],
              attributes: [{ name: "shape", value: "FrozenLinear(256→512)" }, { name: "parameter_count", value: "131,072" }],
            },
          ],
        },
        {
          name: "operation_embeddings",
          type: { name: "Embedding" },
          inputs: [],
          outputs: [{ name: "operation_embeddings->action_head:op_emb" }],
          attributes: [{ name: "shape", value: "Embedding(19×256)" }],
        },
        {
          name: "action_head",
          type: { name: "ActionHead" },
          inputs: [{ name: "operation_embeddings->action_head:op_emb" }],
          outputs: [{ name: "action_scores" }],
          attributes: [{ name: "readout", value: "SwiGLU MLP: 1 × 768" }],
        },
      ],
    }],
  };

  const collapsed = ctx.layoutModelGraph(reflectedDoc, new Set());
  assert.deepEqual(Array.from(collapsed.expandableNames), ["entities"]);
  assert.equal(collapsed.nodes[0].hasSubnodes, true);

  const expanded = ctx.layoutModelGraph(reflectedDoc, new Set(["entities"]));
  assert.equal(expanded.groups.length, 1);
  assert.equal(expanded.groups[0].name, "entities");
  assert.equal(expanded.groups[0].memberIndices.length, 2);

  // All reflected node, type, port, and submodule strings translate cleanly to Chinese.
  assert.equal(ctx.modelNodeTitle("entities"), "实体编码器");
  assert.equal(ctx.modelNodeTitle("root_parameters"), "根共享参数");
  assert.equal(ctx.modelNodeTitle("operation_embeddings"), "动作操作嵌入");
  assert.equal(ctx.modelTypeTitle("EntityRecipeEncoder"), "实体配方编码器");
  assert.equal(ctx.modelTypeTitle("TransformerStack"), "场景 Transformer");
  assert.equal(ctx.modelTypeTitle("CriticHead"), "特权 Critic 头");
  assert.equal(ctx.modelPortLabel("operation_embeddings->action_head:op_emb"), "操作嵌入");
  assert.equal(
    ctx.localizeModelValue("submodules", "entity_ffn_in: FrozenLinear(256→512) (131,072)"),
    "实体前馈升维：冻结缓冲线性层(256→512) (131,072)",
  );
  assert.equal(ctx.localizeModelValue("readout", "SwiGLU MLP: 1 × 768"), "SwiGLU 多层感知机：1 × 768");

  // Config values & keys (including rewards and mode=train/resume) translate cleanly and render semantic groups.
  assert.equal(ctx.formatConfigValue({ floorReward: 0.02, victoryReward: 4.0 }), "每层奖励 0.02 / 最终通关奖励 4");
  assert.equal(ctx.formatConfigValue("resume"), "断点续训");
  state.runs = [{
    id: "r1",
    name: "r1",
    config: {
      mode: "resume",
      learning_rate: 1e-4,
      rewards: { floorReward: 0.02, victoryReward: 4.0 },
      groups_per_round: 192,
      group_size: 2,
    },
  }];
  state.selected = ["r1"];
  state.lastCfgSig = "";
  ctx.renderConfigPanel();
  const cfgHtml = ctx.document.getElementById("cfgGrid").innerHTML;
  assert.match(cfgHtml, /cfg-group-head/);
  assert.match(cfgHtml, /课程与里程碑奖励/);
  assert.match(cfgHtml, /最终通关奖励 4/);

  // Signal tab exposes entropy, advantage, and volume groups cleanly.
  const sigSpecs = DASHBOARD_CFG.charts.filter((c) => c.tab === "signal");
  const sigGrouped = ctx.groupChartsForTab(
    "signal",
    sigSpecs.map((spec) => ({ spec, series: [{ label: "r1", xs: [1], ys: [0.5], color: "--c-run-0" }] })),
  );
  assert.equal(sigGrouped.grouped, true);
  assert.deepEqual(Array.from(sigGrouped.groups, (g) => g.id), ["entropy", "advantage", "volume"]);
});
