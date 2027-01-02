import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ModelGraphView } from "../../src/components/ModelGraphView";
import { getPlatformKeys } from "../../src/lib/commands";
import type { ModelGraphDoc, RunSummary } from "../../src/types/api";
import { type DashboardConfig, normalizeDashboardConfig } from "../../src/types/config";

const REPO_ROOT = resolve(import.meta.dirname, "../../..");
const CFG = normalizeDashboardConfig(
  JSON.parse(readFileSync(resolve(REPO_ROOT, "configs/dashboard.json"), "utf-8")) as DashboardConfig,
);
const PLATFORM_KEYS = getPlatformKeys(true);

const PRIMARY_RUN: RunSummary = {
  id: "v8-run-1",
  name: "v8-run-1",
  latest_round: 64,
  config: {
    width: 512,
    heads: 8,
    layers: 12,
  },
};

function makeV8ModelGraphDoc(): ModelGraphDoc {
  return {
    format: "autospire-architecture-v1",
    metadata: [
      { name: "Trainable parameters", value: "42,100,000" },
      { name: "Active parameters", value: "21,500,000" },
      { name: "Entity vocabulary rows", value: "4,812" },
      // Hidden by cfg.modelMetaHidden
      { name: "Source", value: "reflected" },
    ],
    modules: [
      {
        inputs: [
          { name: "public_entity_recipes" },
          { name: "legal_action_routes" },
          { name: "privileged_columns" },
        ],
        outputs: [{ name: "action_scores" }, { name: "win_logit" }],
        nodes: [
          {
            name: "entities",
            type: { name: "StructuredTokenEncoder" },
            inputs: [{ name: "public_entity_recipes" }],
            outputs: [{ name: "entities->scene:entity_tokens" }],
            attributes: [
              { name: "parameter_count", value: "1,850,000" },
              { name: "parameter_share", value: "4.4%" },
              { name: "width", value: 512 },
              { name: "class", value: "StructuredTokenEncoder" },
            ],
            subnodes: [
              {
                name: "embedding",
                type: { name: "Embedding" },
                inputs: [{ name: "public_entity_recipes" }],
                outputs: [{ name: "entities:embedding->norm" }],
                attributes: [{ name: "shape", value: "Embedding(4812×256)" }],
              },
              {
                name: "discrete_norm",
                type: { name: "RMSNorm" },
                inputs: [{ name: "entities:embedding->norm" }],
                outputs: [{ name: "entities:discrete->fusion" }],
                attributes: [{ name: "shape", value: "RMSNorm(256)" }],
              },
              {
                name: "numeric_norm",
                type: { name: "RMSNorm" },
                inputs: [{ name: "entities:embedding->norm" }],
                outputs: [{ name: "entities:numeric->fusion" }],
                attributes: [{ name: "shape", value: "RMSNorm(256)" }],
              },
              {
                name: "normalization",
                type: { name: "RMSNorm" },
                inputs: [{ name: "entities:discrete->fusion" }, { name: "entities:numeric->fusion" }],
                outputs: [{ name: "entities:fusion->ffn" }],
                attributes: [{ name: "shape", value: "RMSNorm(256)" }],
              },
              {
                name: "entity_ffn_in",
                type: { name: "Linear" },
                inputs: [{ name: "entities:fusion->ffn" }],
                outputs: [{ name: "entities:ffn->out_norm" }],
                attributes: [{ name: "shape", value: "Linear(256→512)" }],
              },
              {
                name: "output_norm",
                type: { name: "RMSNorm" },
                inputs: [{ name: "entities:ffn->out_norm" }],
                outputs: [{ name: "entities:output_norm->scene_summary_embed" }],
                attributes: [{ name: "shape", value: "RMSNorm(512)" }],
              },
              {
                name: "scene_summary_embed",
                type: { name: "Embedding" },
                inputs: [{ name: "entities:output_norm->scene_summary_embed" }],
                outputs: [{ name: "entities->scene:entity_tokens" }],
                attributes: [
                  { name: "parameter_count", value: "4,096" },
                  { name: "parameter_share", value: "0.01%" },
                  { name: "shape", value: "Embedding(8×512)" },
                ],
              },
            ],
          },
          {
            name: "scene",
            type: { name: "TransformerStack" },
            inputs: [{ name: "entities->scene:entity_tokens" }],
            outputs: [{ name: "scene->heads:actor_residual" }],
            attributes: [
              { name: "parameter_count", value: "30,200,000" },
              { name: "parameter_share", value: "71.7%" },
              { name: "layers", value: 12 },
              { name: "heads", value: 8 },
              { name: "character_experts", value: ["Ironclad", "Silent", "Defect"] },
            ],
          },
          {
            name: "action_head",
            type: { name: "ActionHead" },
            inputs: [{ name: "scene->heads:actor_residual" }, { name: "legal_action_routes" }],
            outputs: [{ name: "action_scores" }],
            attributes: [
              { name: "parameter_count", value: "4,150,000" },
              { name: "parameter_share", value: "9.9%" },
              { name: "readout", value: "SwiGLU MLP: 1 × 768" },
              { name: "logit_softcap", value: 30.0 },
            ],
          },
          {
            name: "critic",
            type: { name: "CriticHead" },
            inputs: [{ name: "scene->heads:actor_residual" }, { name: "privileged_columns" }],
            outputs: [{ name: "win_logit" }],
            attributes: [
              { name: "parameter_count", value: "5,900,000" },
              { name: "parameter_share", value: "14.0%" },
              { name: "stop_gradient", value: true },
            ],
            subnodes: [
              // 6 parallel embeddings sharing identical (in=[], out=[transformer]) signature -> 2D parallel bank
              ...[
                "character_embedding",
                "scene_embedding",
                "ascension_embedding",
                "act_embedding",
                "token_kind",
                "draw_position",
              ].map((embName) => ({
                name: embName,
                type: { name: "Embedding" },
                inputs: [{ name: "privileged_columns" }],
                outputs: [{ name: `critic:${embName}->transformer` }],
                attributes: [{ name: "shape", value: "Embedding(16×256)" }],
              })),
              {
                name: "transformer",
                type: { name: "Critic Transformer" },
                inputs: [
                  { name: "scene->heads:actor_residual" },
                  { name: "critic:character_embedding->transformer" },
                  { name: "critic:scene_embedding->transformer" },
                  { name: "critic:ascension_embedding->transformer" },
                  { name: "critic:act_embedding->transformer" },
                  { name: "critic:token_kind->transformer" },
                  { name: "critic:draw_position->transformer" },
                ],
                outputs: [{ name: "critic:transformer->readout" }],
                attributes: [{ name: "layers", value: 4 }],
              },
              {
                name: "readout",
                type: { name: "Linear" },
                inputs: [{ name: "critic:transformer->readout" }],
                outputs: [{ name: "win_logit" }],
                attributes: [{ name: "shape", value: "Linear(256→128)" }],
              },
            ],
          },
        ],
      },
    ],
  };
}

function mockFetchPreview(response: { ok: boolean; status: number; json?: () => Promise<ModelGraphDoc> }) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => ({
      ok: response.ok,
      status: response.status,
      type: "basic",
      headers: new Headers({ "content-type": "application/json" }),
      json: response.json ?? (async () => ({})),
    })),
  );
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("ModelGraphView, ModelCanvas, and ModelInspector", () => {
  it("renders empty, auth, unavailable, and error states cleanly", async () => {
    const { rerender } = render(
      <ModelGraphView primaryRun={undefined} cfg={CFG} platformKeys={PLATFORM_KEYS} />,
    );
    expect(screen.getByText("请先选择实验")).toBeTruthy();

    mockFetchPreview({ ok: false, status: 401 });
    rerender(<ModelGraphView primaryRun={PRIMARY_RUN} cfg={CFG} platformKeys={PLATFORM_KEYS} />);
    expect(await screen.findByText("登录后可查看模型结构")).toBeTruthy();

    mockFetchPreview({ ok: false, status: 404 });
    rerender(
      <ModelGraphView
        primaryRun={{ ...PRIMARY_RUN, id: "v8-run-missing", name: "v8-run-missing" }}
        cfg={CFG}
        platformKeys={PLATFORM_KEYS}
      />,
    );
    expect(await screen.findByText("暂无模型结构")).toBeTruthy();

    vi.stubGlobal("fetch", vi.fn(async () => { throw new Error("network down"); }));
    rerender(
      <ModelGraphView
        primaryRun={{ ...PRIMARY_RUN, id: "v8-run-err", name: "v8-run-err" }}
        cfg={CFG}
        platformKeys={PLATFORM_KEYS}
      />,
    );
    expect(await screen.findByText("加载失败，请稍后重试")).toBeTruthy();
  });

  it("renders V8 reflected graph, defaults inspector to scene, and updates selection & active edges on click", async () => {
    const doc = makeV8ModelGraphDoc();
    mockFetchPreview({ ok: true, status: 200, json: async () => doc });

    const { container } = render(
      <ModelGraphView primaryRun={PRIMARY_RUN} cfg={CFG} platformKeys={PLATFORM_KEYS} />,
    );

    await waitFor(() => {
      expect(container.querySelectorAll(".model-node").length).toBe(4);
    });

    // Metadata strip renders visible metrics and hides cfg.modelMetaHidden entries.
    expect(screen.getByText("42,100,000")).toBeTruthy();
    expect(screen.getByText("21,500,000")).toBeTruthy();
    expect(screen.queryByText("reflected")).toBeNull();

    // Default selected node is `scene` (index 1), populating ModelInspector.
    const inspector = container.querySelector("#modelInspector")!;
    expect(inspector.textContent).toContain("场景主干");
    expect(inspector.textContent).toContain("30,200,000 参数");
    expect(inspector.textContent).toContain("铁甲战士");

    // Clicking `action_head` selects it, updates inspector, and highlights incident edges.
    const actionBtn = Array.from(container.querySelectorAll<HTMLButtonElement>(".model-node")).find(
      (btn) => btn.textContent?.includes("分层动作头"),
    );
    expect(actionBtn).toBeDefined();
    fireEvent.click(actionBtn!);

    expect(actionBtn!.classList.contains("selected")).toBe(true);
    expect(inspector.textContent).toContain("分层动作头");
    expect(inspector.textContent).toContain("SwiGLU 多层感知机：1 × 768");
    const activeEdges = container.querySelectorAll(".model-edge.active");
    const dimmedEdges = container.querySelectorAll(".model-edge.dim");
    expect(activeEdges.length).toBeGreaterThan(0);
    expect(dimmedEdges.length).toBeGreaterThan(0);
  });

  it("expands entities with output_norm -> scene_summary_embed -> scene wiring and wraps critic parallel embeddings into a 2D grid", async () => {
    const doc = makeV8ModelGraphDoc();
    mockFetchPreview({ ok: true, status: 200, json: async () => doc });

    const { container } = render(
      <ModelGraphView primaryRun={PRIMARY_RUN} cfg={CFG} platformKeys={PLATFORM_KEYS} />,
    );

    await waitFor(() => {
      expect(container.querySelectorAll(".model-node").length).toBe(4);
    });

    // Expand `entities` subgraph via its node expand toggle.
    const entitiesExpand = container.querySelector<HTMLElement>('[data-toggle-expand="entities"]');
    expect(entitiesExpand).not.toBeNull();
    fireEvent.click(entitiesExpand!);

    await waitFor(() => {
      expect(container.querySelectorAll(".model-group").length).toBe(1);
    });

    const nodeIndexByTitle = (title: string): number => {
      const btn = Array.from(container.querySelectorAll<HTMLButtonElement>(".model-node")).find(
        (el) => el.querySelector(".model-node-name")?.textContent === title,
      );
      expect(btn).toBeDefined();
      return Number(btn!.dataset.nodeIdx);
    };

    const outputNormIdx = nodeIndexByTitle("输出归一化");
    const summaryEmbedIdx = nodeIndexByTitle("场景摘要嵌入");
    const sceneIdx = nodeIndexByTitle("场景主干");

    // Verify directed edges: output_norm -> scene_summary_embed -> scene.
    const edges = Array.from(container.querySelectorAll<SVGPathElement>("path.model-edge")).map((p) => ({
      from: Number(p.dataset.from),
      to: Number(p.dataset.to),
      d: p.getAttribute("d") || "",
    }));
    expect(edges.some((e) => e.from === outputNormIdx && e.to === summaryEmbedIdx && e.d.startsWith("M "))).toBe(true);
    expect(edges.some((e) => e.from === summaryEmbedIdx && e.to === sceneIdx && e.d.startsWith("M "))).toBe(true);

    // Collapse via ModelInspector button.
    const inspCollapse = container.querySelector<HTMLButtonElement>("#inspToggleExpandBtn");
    expect(inspCollapse?.textContent).toBe("收起分组");
    fireEvent.click(inspCollapse!);
    await waitFor(() => {
      expect(container.querySelectorAll(".model-group").length).toBe(0);
    });

    // Expand all via toolbar button and verify critic's 6 parallel embeddings wrap into a 2D grid.
    const expandAllBtn = container.querySelector<HTMLButtonElement>("#modelExpandAllBtn")!;
    expect(expandAllBtn.textContent).toBe("展开子结构");
    fireEvent.click(expandAllBtn);

    await waitFor(() => {
      expect(container.querySelectorAll(".model-group").length).toBe(2);
      expect(expandAllBtn.textContent).toBe("全部收起");
    });

    const parallelTitles = ["角色嵌入", "场景嵌入", "进阶嵌入", "幕次嵌入", "特权 Token 类型嵌入", "抽牌堆位置嵌入"];
    const coords = parallelTitles.map((title) => {
      const btn = Array.from(container.querySelectorAll<HTMLButtonElement>(".model-node")).find(
        (el) => el.querySelector(".model-node-name")?.textContent === title,
      );
      expect(btn).toBeDefined();
      return {
        left: parseFloat(btn!.style.left),
        top: parseFloat(btn!.style.top),
      };
    });
    const distinctCols = new Set(coords.map((c) => Math.round(c.left)));
    const distinctRows = new Set(coords.map((c) => Math.round(c.top)));
    // 6 siblings wrap into 3 cols × 2 rows instead of a single 6-wide row.
    expect(distinctCols.size).toBeGreaterThanOrEqual(2);
    expect(distinctCols.size).toBeLessThanOrEqual(4);
    expect(distinctRows.size).toBeGreaterThanOrEqual(2);
  });

  it("handles zoom controls, gesture zoom, and removes all window & viewport listeners on unmount", async () => {
    const doc = makeV8ModelGraphDoc();
    mockFetchPreview({ ok: true, status: 200, json: async () => doc });

    const windowAdds: Array<{ type: string; listener: EventListenerOrEventListenerObject }> = [];
    const windowRemoves: Array<{ type: string; listener: EventListenerOrEventListenerObject }> = [];
    const origWinAdd = window.addEventListener.bind(window);
    const origWinRemove = window.removeEventListener.bind(window);
    vi.spyOn(window, "addEventListener").mockImplementation((type, listener, options) => {
      windowAdds.push({ type, listener });
      origWinAdd(type, listener, options);
    });
    vi.spyOn(window, "removeEventListener").mockImplementation((type, listener, options) => {
      windowRemoves.push({ type, listener });
      origWinRemove(type, listener, options);
    });

    const viewportAdds: Array<{ type: string; listener: EventListenerOrEventListenerObject; capture: boolean }> = [];
    const viewportRemoves: Array<{ type: string; listener: EventListenerOrEventListenerObject; capture: boolean }> = [];
    const origProtoAdd = HTMLElement.prototype.addEventListener;
    const origProtoRemove = HTMLElement.prototype.removeEventListener;
    const toCapture = (opts?: boolean | AddEventListenerOptions | EventListenerOptions): boolean =>
      typeof opts === "boolean" ? opts : Boolean(opts?.capture);

    vi.spyOn(HTMLElement.prototype, "addEventListener").mockImplementation(function (
      this: HTMLElement,
      type: string,
      listener: EventListenerOrEventListenerObject,
      options?: boolean | AddEventListenerOptions,
    ) {
      if (this.id === "modelViewport") {
        viewportAdds.push({ type, listener, capture: toCapture(options) });
      }
      return origProtoAdd.call(this, type, listener, options);
    });
    vi.spyOn(HTMLElement.prototype, "removeEventListener").mockImplementation(function (
      this: HTMLElement,
      type: string,
      listener: EventListenerOrEventListenerObject,
      options?: boolean | EventListenerOptions,
    ) {
      if (this.id === "modelViewport") {
        viewportRemoves.push({ type, listener, capture: toCapture(options) });
      }
      return origProtoRemove.call(this, type, listener, options);
    });

    const { container, unmount } = render(
      <ModelGraphView primaryRun={PRIMARY_RUN} cfg={CFG} platformKeys={PLATFORM_KEYS} />,
    );

    await waitFor(() => {
      expect(container.querySelector("#modelViewport")).not.toBeNull();
    });

    const zoomPctBtn = container.querySelector<HTMLButtonElement>("#modelZoomPct")!;
    const zoomInBtn = container.querySelector<HTMLButtonElement>("#modelZoomIn")!;
    const zoomOutBtn = container.querySelector<HTMLButtonElement>("#modelZoomOut")!;
    const viewport = container.querySelector<HTMLDivElement>("#modelViewport")!;

    fireEvent.click(zoomPctBtn);
    expect(zoomPctBtn.textContent).toBe("100%");
    fireEvent.click(zoomInBtn);
    expect(zoomPctBtn.textContent).toBe("120%");
    fireEvent.click(zoomOutBtn);
    expect(zoomPctBtn.textContent).toBe("100%");

    // Safari pinch gesture zoom updates scale.
    act(() => {
      viewport.dispatchEvent(Object.assign(new Event("gesturestart", { cancelable: true }), { scale: 1 }));
      viewport.dispatchEvent(
        Object.assign(new Event("gesturechange", { cancelable: true }), { scale: 1.5, clientX: 100, clientY: 100 }),
      );
      viewport.dispatchEvent(Object.assign(new Event("gestureend", { cancelable: true }), { scale: 1.5 }));
    });
    expect(zoomPctBtn.textContent).toBe("150%");

    // Verify expected listeners were attached before unmount.
    const addedViewportTypes = new Set(viewportAdds.map((e) => e.type));
    expect(addedViewportTypes.has("wheel")).toBe(true);
    expect(addedViewportTypes.has("gesturestart")).toBe(true);
    expect(addedViewportTypes.has("gesturechange")).toBe(true);
    expect(addedViewportTypes.has("gestureend")).toBe(true);

    const expectedWinTypes = ["resize", "pointermove", "pointerup", "pointercancel"];
    for (const t of expectedWinTypes) {
      expect(windowAdds.some((e) => e.type === t)).toBe(true);
    }

    unmount();

    // Every listener added to #modelViewport must be removed with matching capture flag.
    for (const added of viewportAdds) {
      expect(
        viewportRemoves.some(
          (rem) => rem.type === added.type && rem.listener === added.listener && rem.capture === added.capture,
        ),
      ).toBe(true);
    }

    // Every window listener added by ModelCanvas must be removed on unmount.
    for (const t of expectedWinTypes) {
      const addsForType = windowAdds.filter((e) => e.type === t);
      for (const added of addsForType) {
        expect(windowRemoves.some((rem) => rem.type === t && rem.listener === added.listener)).toBe(true);
      }
    }
  });
});
