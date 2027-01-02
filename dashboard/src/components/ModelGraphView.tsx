import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { fetchModelPreview } from "../lib/api";
import type { PlatformKeys } from "../lib/commands";
import { formatConfigValue, formatModelScale } from "../lib/format";
import {
  type ElkChildNode,
  type ElkEdgeSpec,
  type ModelGraphGroup,
  type ModelGraphLayout,
  buildElkSpec,
  layoutModelGraph,
  loadElk,
  localizeModelValue,
  modelNodeTitle,
  modelPortLabel,
  modelTypeTitle,
  roundedOrthoPath,
} from "../lib/modelGraph";
import {
  computeWheelZoomFactor,
  resolveWheelPanDelta,
  resolveWheelZoomDelta,
  resolveWheelZoomIntent,
} from "../lib/zoom";
import type { ModelGraphDoc, RunSummary } from "../types/api";
import type { NormalizedDashboardConfig } from "../types/config";
import { AuthGate } from "./AuthGate";

interface ModelGraphViewProps {
  primaryRun: RunSummary | undefined;
  cfg: NormalizedDashboardConfig;
  platformKeys: PlatformKeys;
}

interface PositionedBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface LaidOutEdge {
  from: number;
  to: number;
  d: string;
  isSkip: boolean;
}

interface LaidOutGraph {
  canvasW: number;
  canvasH: number;
  pos: Map<number, PositionedBox>;
  groupBoxes: Array<ModelGraphGroup & PositionedBox>;
  edges: LaidOutEdge[];
}

function nodeCategory(kind: string): string {
  const k = String(kind || "").toLowerCase();
  if (k.includes("critic")) return "cat-critic";
  if (k.includes("swiglu") || k.includes("action")) return "cat-action";
  if (
    k.includes("embed") || k.includes("encoder") || k.includes("token") || k.includes("film")
    || k.includes("binding") || k.includes("cross-attention") || k.includes("readout")
    || k.includes("rmsnorm") || k.includes("linear")
  ) {
    return "cat-embed";
  }
  return "cat-scene";
}

async function computeLaidOutGraph(graph: ModelGraphLayout): Promise<LaidOutGraph> {
  const nodeW = 196;
  const nodeH = 68;
  const subW = 196;
  const subH = 58;
  const gapX = 24;
  const gapY = 40;

  const pos = new Map<number, PositionedBox>();
  const groupBoxes: Array<ModelGraphGroup & PositionedBox> = [];
  let canvasW = 480;
  let canvasH = 140;
  let edges: LaidOutEdge[] = [];

  const elk = await loadElk();
  if (elk) {
    try {
      const laid = await elk.layout(buildElkSpec(graph, { nodeW, nodeH, subW, subH }));
      canvasW = Math.max(480, Math.ceil(laid.width || 480));
      canvasH = Math.max(140, Math.ceil(laid.height || 140));
      const absOrigin = new Map<string, { x: number; y: number }>([["root", { x: 0, y: 0 }]]);
      const groupById = new Map(graph.groups.map((grp) => [grp.id, grp]));

      const walk = (item: ElkChildNode, ox: number, oy: number) => {
        const ax = ox + (item.x || 0);
        const ay = oy + (item.y || 0);
        absOrigin.set(item.id, { x: ax, y: ay });
        if (item.id.startsWith("n:")) {
          const idx = parseInt(item.id.slice(2), 10);
          pos.set(idx, { x: ax, y: ay, w: item.width || nodeW, h: item.height || nodeH });
        } else if (groupById.has(item.id)) {
          groupBoxes.push({ ...groupById.get(item.id)!, x: ax, y: ay, w: item.width || 200, h: item.height || 90 });
        }
        for (const child of item.children || []) walk(child, ax, ay);
      };
      for (const child of laid.children || []) walk(child, 0, 0);

      const collectEdges = (item: ElkChildNode, defaultContainer: string): Array<{ edge: ElkEdgeSpec; container: string }> => {
        const out: Array<{ edge: ElkEdgeSpec; container: string }> = [];
        for (const e of item.edges || []) out.push({ edge: e, container: e.container || defaultContainer });
        for (const child of item.children || []) out.push(...collectEdges(child, child.id));
        return out;
      };

      const laidEdges = collectEdges(laid, "root");
      edges = laidEdges.flatMap(({ edge, container }) => {
        const origIdx = parseInt(edge.id.slice(2), 10);
        const orig = graph.edges[origIdx];
        if (!orig) return [];
        const base = absOrigin.get(container) || { x: 0, y: 0 };
        const segs: string[] = [];
        for (const sec of edge.sections || []) {
          const pts: Array<{ x: number; y: number }> = [];
          if (sec.startPoint) pts.push({ x: base.x + sec.startPoint.x, y: base.y + sec.startPoint.y });
          for (const bp of sec.bendPoints || []) pts.push({ x: base.x + bp.x, y: base.y + bp.y });
          if (sec.endPoint) pts.push({ x: base.x + sec.endPoint.x, y: base.y + sec.endPoint.y });
          const d = roundedOrthoPath(pts, 8);
          if (d) segs.push(d);
        }
        if (!segs.length) return [];
        const sameGroup = Boolean(
          graph.nodes[orig.from]?.groupId && graph.nodes[orig.from]?.groupId === graph.nodes[orig.to]?.groupId,
        );
        const isSkip = !sameGroup && (graph.nodes[orig.to]?.depth - graph.nodes[orig.from]?.depth) > 1;
        return [{ from: orig.from, to: orig.to, d: segs.join(" "), isSkip }];
      });
    } catch (err) {
      console.error("ELK layout failed, using fallback:", err);
      pos.clear();
      groupBoxes.length = 0;
    }
  }

  if (!pos.size) {
    const maxCols = Math.max(1, ...graph.layers.map((l) => l.length));
    canvasW = Math.max(480, maxCols * nodeW + (maxCols - 1) * gapX + 40);
    canvasH = Math.max(140, graph.layers.length * nodeH + Math.max(0, graph.layers.length - 1) * gapY + 40);
    graph.layers.forEach((layer, rowIdx) => {
      const rowW = layer.length * nodeW + (layer.length - 1) * gapX;
      const startX = (canvasW - rowW) / 2;
      const y = 20 + rowIdx * (nodeH + gapY);
      layer.forEach((node, colIdx) => {
        pos.set(node.idx, { x: startX + colIdx * (nodeW + gapX), y, w: nodeW, h: nodeH });
      });
    });
    edges = graph.edges.flatMap((e) => {
      const a = pos.get(e.from);
      const b = pos.get(e.to);
      if (!a || !b) return [];
      const x1 = a.x + a.w / 2;
      const y1 = a.y + a.h;
      const x2 = b.x + b.w / 2;
      const y2 = b.y;
      const cy = (y1 + y2) / 2;
      const isSkip = (graph.nodes[e.to]?.depth - graph.nodes[e.from]?.depth) > 1;
      return [{ from: e.from, to: e.to, d: `M ${x1} ${y1} C ${x1} ${cy}, ${x2} ${cy}, ${x2} ${y2}`, isSkip }];
    });
  }

  return { canvasW, canvasH, pos, groupBoxes, edges };
}

export function ModelGraphView({ primaryRun, cfg, platformKeys }: ModelGraphViewProps) {
  const [loadState, setLoadState] = useState<
    | { kind: "loading" }
    | { kind: "auth" }
    | { kind: "unavailable" }
    | { kind: "error" }
    | { kind: "ok"; doc: ModelGraphDoc }
  >({ kind: "loading" });

  const [expanded, setExpanded] = useState<Set<string>>(() => new Set());
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [focusName, setFocusName] = useState<string | null>(null);
  const [laidOut, setLaidOut] = useState<LaidOutGraph | null>(null);
  const [zoomPct, setZoomPct] = useState(100);

  const viewportRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const viewRef = useRef({ x: 0, y: 0, scale: 1 });
  const panRef = useRef<{ startX: number; startY: number; origX: number; origY: number; moved: boolean } | null>(null);

  useEffect(() => {
    if (!primaryRun) return;
    let cancelled = false;
    setLoadState({ kind: "loading" });
    setExpanded(new Set());
    setFocusName(null);
    setLaidOut(null);
    fetchModelPreview(primaryRun.id)
      .then((res) => {
        if (cancelled) return;
        if (res.status === "auth") setLoadState({ kind: "auth" });
        else if (res.status === "unavailable") setLoadState({ kind: "unavailable" });
        else setLoadState({ kind: "ok", doc: res.data });
      })
      .catch(() => {
        if (!cancelled) setLoadState({ kind: "error" });
      });
    return () => { cancelled = true; };
  }, [primaryRun?.id]);

  const graph = useMemo(
    () => (loadState.kind === "ok" ? layoutModelGraph(loadState.doc, expanded) : null),
    [loadState, expanded],
  );

  useEffect(() => {
    if (!graph) {
      setLaidOut(null);
      return;
    }
    let cancelled = false;
    computeLaidOutGraph(graph).then((res) => {
      if (cancelled) return;
      let nextSel = -1;
      if (focusName) {
        nextSel = graph.nodes.findIndex((n) => n.name === focusName || n.parentName === focusName);
      }
      if (nextSel < 0) {
        nextSel = graph.nodes.findIndex((n) => n.name === "scene" || n.kind.includes("Scene Transformer") || n.kind === "TransformerStack");
      }
      setSelectedIdx(nextSel >= 0 ? nextSel : 0);
      setLaidOut(res);
    });
    return () => { cancelled = true; };
  }, [graph, focusName]);

  const applyTransform = useCallback(() => {
    const stage = stageRef.current;
    const view = viewRef.current;
    if (!stage) return;
    const tx = Math.round(view.x);
    const ty = Math.round(view.y);
    stage.style.transform = Math.abs(view.scale - 1) < 0.002
      ? `translate(${tx}px, ${ty}px)`
      : `translate(${tx}px, ${ty}px) scale(${view.scale.toFixed(4)})`;
    setZoomPct(Math.round(view.scale * 100));
  }, []);

  const clampScale = (s: number) => Math.max(0.35, Math.min(2.2, s));

  const fitView = useCallback((minScale = 0.35) => {
    const viewport = viewportRef.current;
    if (!viewport || !laidOut) return;
    const vw = viewport.clientWidth || 560;
    const vh = viewport.clientHeight || 520;
    const pad = 24;
    const rawFit = Math.min(1, (vw - pad) / laidOut.canvasW, (vh - pad) / laidOut.canvasH);
    const s = clampScale(Math.max(minScale, rawFit));
    viewRef.current.scale = s;
    const selPos = laidOut.pos.get(selectedIdx);
    const fitsHorizontally = laidOut.canvasW * s <= vw - pad;
    if (s > rawFit + 0.01 && selPos) {
      viewRef.current.x = fitsHorizontally
        ? (vw - laidOut.canvasW * s) / 2
        : vw / 2 - (selPos.x + selPos.w / 2) * s;
      viewRef.current.y = Math.min(18, vh / 2 - (selPos.y + selPos.h / 2) * s);
    } else {
      viewRef.current.x = (vw - laidOut.canvasW * s) / 2;
      viewRef.current.y = Math.max(12, (vh - laidOut.canvasH * s) / 2);
    }
    applyTransform();
  }, [laidOut, selectedIdx, applyTransform]);

  const zoomAround = useCallback((nextScale: number, cx: number, cy: number) => {
    const view = viewRef.current;
    const s = clampScale(nextScale);
    const ratio = s / view.scale;
    view.x = cx - (cx - view.x) * ratio;
    view.y = cy - (cy - view.y) * ratio;
    view.scale = s;
    applyTransform();
  }, [applyTransform]);

  useEffect(() => {
    if (!laidOut) return;
    fitView(0.9);
    const onResize = () => fitView(0.9);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
    // Fit whenever laidOut changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [laidOut]);

  useEffect(() => {
    const viewport = viewportRef.current;
    if (!viewport || !laidOut) return;

    const onPointerMove = (e: PointerEvent) => {
      const pan = panRef.current;
      if (!pan) return;
      const dx = e.clientX - pan.startX;
      const dy = e.clientY - pan.startY;
      if (!pan.moved && Math.hypot(dx, dy) > 4) {
        pan.moved = true;
        viewport.classList.add("panning");
      }
      if (pan.moved) {
        viewRef.current.x = pan.origX + dx;
        viewRef.current.y = pan.origY + dy;
        applyTransform();
      }
    };
    const onPointerUp = () => {
      if (!panRef.current) return;
      panRef.current = null;
      viewport.classList.remove("panning");
    };
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      if (resolveWheelZoomIntent(e)) {
        const rect = viewport.getBoundingClientRect();
        const zoomDelta = resolveWheelZoomDelta(e);
        if (Math.abs(zoomDelta) < 1e-6) return;
        const factor = 1 / computeWheelZoomFactor(zoomDelta);
        zoomAround(viewRef.current.scale * factor, e.clientX - rect.left, e.clientY - rect.top);
      } else {
        const { dx, dy } = resolveWheelPanDelta(e);
        viewRef.current.x -= dx;
        viewRef.current.y -= dy;
        applyTransform();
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
      if (!Number.isFinite(ratio) || Math.abs(ratio - 1) < 1e-4) return;
      const rect = viewport.getBoundingClientRect();
      const cx = typeof ge.clientX === "number" && Number.isFinite(ge.clientX) ? ge.clientX - rect.left : rect.width / 2;
      const cy = typeof ge.clientY === "number" && Number.isFinite(ge.clientY) ? ge.clientY - rect.top : rect.height / 2;
      zoomAround(viewRef.current.scale * ratio, cx, cy);
    };
    const onGestureEnd = (e: Event) => {
      e.preventDefault();
      lastGestureScale = 1;
    };

    viewport.addEventListener("wheel", onWheel, { passive: false, capture: true });
    viewport.addEventListener("gesturestart", onGestureStart, { passive: false });
    viewport.addEventListener("gesturechange", onGestureChange, { passive: false });
    viewport.addEventListener("gestureend", onGestureEnd, { passive: false });
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
    window.addEventListener("pointercancel", onPointerUp);
    return () => {
      viewport.removeEventListener("wheel", onWheel, { capture: true });
      viewport.removeEventListener("gesturestart", onGestureStart);
      viewport.removeEventListener("gesturechange", onGestureChange);
      viewport.removeEventListener("gestureend", onGestureEnd);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("pointercancel", onPointerUp);
    };
  }, [laidOut, applyTransform, zoomAround]);

  if (!primaryRun) {
    return <div id="modelPanelWrap"><div className="empty">请先选择实验</div></div>;
  }

  const previewUrl = `/api/model-preview/${encodeURIComponent(primaryRun.id)}.json`;
  const ms = formatModelScale(primaryRun.config);
  const metaText = [ms.spec, ms.params].filter(Boolean).join(" · ");
  const expandableNames = graph?.expandableNames || [];
  const allOpen = expandableNames.length > 0 && expandableNames.every((name) => expanded.has(name));

  const toggleNodeExpand = (nodeName: string) => {
    setFocusName(nodeName);
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(nodeName)) next.delete(nodeName);
      else next.add(nodeName);
      return next;
    });
  };

  const toggleExpandAll = () => {
    setFocusName(null);
    setExpanded(allOpen ? new Set() : new Set(expandableNames));
  };

  const activeNode = graph ? (graph.nodes[selectedIdx] || graph.nodes[0]) : null;
  const activeInputs = new Set(activeNode?.inputs || []);
  const activeOutputs = new Set(activeNode?.outputs || []);

  const zoomCenter = (factor: number) => {
    const vw = viewportRef.current?.clientWidth || 560;
    const vh = viewportRef.current?.clientHeight || 520;
    zoomAround(viewRef.current.scale * factor, vw / 2, vh / 2);
  };

  return (
    <div id="modelPanelWrap">
      <div className="model-panel">
        <div className="model-bar">
          <div className="model-bar-title">
            <strong>{primaryRun.name}</strong>
            {metaText && <span className="status-pill">{metaText}</span>}
          </div>
          <div className="model-bar-actions">
            {expandableNames.length > 0 && (
              <button type="button" className="btn" id="modelExpandAllBtn" onClick={toggleExpandAll}>
                {allOpen ? "全部收起" : "展开子结构"}
              </button>
            )}
            {loadState.kind === "ok" && (
              <a className="btn" id="modelExportBtn" href={previewUrl} download={`${primaryRun.id}-model.json`}>
                导出 JSON
              </a>
            )}
          </div>
        </div>

        <div id="modelGraphHost" className={`model-host${loadState.kind !== "ok" && loadState.kind !== "auth" ? " empty" : ""}`}>
          {loadState.kind === "loading" && "加载中…"}
          {loadState.kind === "unavailable" && "暂无模型结构"}
          {loadState.kind === "error" && "加载失败，请稍后重试"}
          {loadState.kind === "auth" && (
            <AuthGate message="登录后可查看模型结构" authUrl="/api/checkpoint-auth?tab=model" variant="model" />
          )}
          {loadState.kind === "ok" && graph && laidOut && (
            <>
              {graph.metadata.filter((m) => !cfg.modelMetaHidden.has(m.name)).length > 0 && (
                <div className="model-meta-strip">
                  {graph.metadata
                    .filter((m) => !cfg.modelMetaHidden.has(m.name))
                    .map((m) => (
                      <div className="model-pill" key={m.name}>
                        <span>{cfg.modelMetaLabels[m.name] || m.name}</span>
                        <strong>{m.value}</strong>
                      </div>
                    ))}
                </div>
              )}

              <div className="model-layout">
                <div className="model-canvas-wrap">
                  {graph.inputs.length > 0 && (
                    <div className="model-io-row">
                      <span className="ckpt-group-label">输入</span>
                      {graph.inputs.map((t) => (
                        <span
                          key={t}
                          className={`model-io-chip${activeInputs.has(t) ? " active" : ""}`}
                          data-dir="in"
                          data-port={t}
                        >
                          {modelPortLabel(t, cfg)}
                        </span>
                      ))}
                    </div>
                  )}

                  <div
                    className="model-viewport"
                    id="modelViewport"
                    ref={viewportRef}
                    onPointerDown={(e) => {
                      if (e.button !== 0 && e.button !== 1) return;
                      const target = e.target as HTMLElement;
                      if (target.closest(".model-zoom-hud") || target.closest("[data-toggle-expand]")) return;
                      if (e.button === 1) e.preventDefault();
                      panRef.current = {
                        startX: e.clientX,
                        startY: e.clientY,
                        origX: viewRef.current.x,
                        origY: viewRef.current.y,
                        moved: false,
                      };
                    }}
                  >
                    <div className="model-stage" id="modelStage" ref={stageRef}>
                      <div className="model-dag" id="modelDagInner" style={{ width: laidOut.canvasW, height: laidOut.canvasH }}>
                        {laidOut.groupBoxes.map((gb) => (
                          <div
                            className="model-group"
                            key={gb.id}
                            style={{ left: gb.x, top: gb.y, width: gb.w, height: gb.h }}
                          >
                            <div className="model-group-head">
                              <span className="model-group-title">{modelNodeTitle(gb.name, cfg)}</span>
                              <button
                                type="button"
                                className="model-group-collapse"
                                data-toggle-expand={gb.name}
                                onClick={(e) => { e.stopPropagation(); toggleNodeExpand(gb.name); }}
                              >
                                收起 ▴
                              </button>
                            </div>
                          </div>
                        ))}

                        <svg className="model-svg" width={laidOut.canvasW} height={laidOut.canvasH}>
                          <defs>
                            <marker id="dagArrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--edge-arrow)" />
                            </marker>
                            <marker id="dagArrowActive" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--accent)" />
                            </marker>
                          </defs>
                          {laidOut.edges.map((edge, idx) => {
                            const isRel = Boolean(activeNode && (edge.from === activeNode.idx || edge.to === activeNode.idx));
                            return (
                              <path
                                key={`${edge.from}-${edge.to}-${idx}`}
                                className={`model-edge${edge.isSkip ? " skip" : ""}${isRel ? " active" : ""}${activeNode && !isRel ? " dim" : ""}`}
                                data-from={edge.from}
                                data-to={edge.to}
                                d={edge.d}
                                markerEnd={isRel ? "url(#dagArrowActive)" : "url(#dagArrow)"}
                              />
                            );
                          })}
                        </svg>

                        {graph.nodes.map((node) => {
                          const p = laidOut.pos.get(node.idx);
                          if (!p) return null;
                          const isSub = Boolean(node.groupId);
                          const title = modelNodeTitle(node.name, cfg);
                          const typeLabel = modelTypeTitle(node.kind, cfg);
                          const sub = isSub
                            ? ([node.paramCount, node.paramShare].filter(Boolean).join(" · ") || `${node.inputs.length} 输入 · ${node.outputs.length} 输出`)
                            : ([node.paramCount ? `${node.paramCount} 参数` : "", node.paramShare].filter(Boolean).join(" · ") || `${node.inputs.length} 输入 · ${node.outputs.length} 输出`);
                          const sharePct = parseFloat(String(node.paramShare || "").replace("%", ""));
                          return (
                            <button
                              type="button"
                              key={node.idx}
                              className={`model-node ${nodeCategory(node.parentKind || node.kind)}${isSub ? " sub" : ""}${node.idx === selectedIdx ? " selected" : ""}`}
                              data-node-idx={node.idx}
                              style={{ left: p.x, top: p.y, width: p.w, height: p.h }}
                              onClick={() => setSelectedIdx(node.idx)}
                            >
                              <div className="model-node-top">
                                <div className="model-node-type">{typeLabel}</div>
                                {node.hasSubnodes && (
                                  <span
                                    className="node-expand-btn"
                                    data-toggle-expand={node.name}
                                    onClick={(e) => { e.stopPropagation(); toggleNodeExpand(node.name); }}
                                  >
                                    展开 ▾
                                  </span>
                                )}
                              </div>
                              <div className="model-node-name" title={title}>{title}</div>
                              <div className="model-node-sub">{sub}</div>
                              {Number.isFinite(sharePct) && sharePct > 0 && (
                                <div className="model-node-bar">
                                  <div className="model-node-bar-fill" style={{ width: `${Math.max(4, Math.min(100, sharePct)).toFixed(1)}%` }} />
                                </div>
                              )}
                            </button>
                          );
                        })}
                      </div>
                    </div>

                    <div
                      className="model-zoom-hud"
                      title={`鼠标拖拽或滚轮平移（Shift + 滚轮水平平移）· ${platformKeys.mod} / ${platformKeys.alt} + 滚轮缩放`}
                    >
                      <button type="button" className="model-zoom-btn" id="modelZoomOut" aria-label="缩小" onClick={() => zoomCenter(1 / 1.2)}>−</button>
                      <button
                        type="button"
                        className="model-zoom-btn"
                        id="modelZoomPct"
                        title="重置为 100%"
                        onClick={() => {
                          const vw = viewportRef.current?.clientWidth || 560;
                          const vh = viewportRef.current?.clientHeight || 520;
                          viewRef.current = {
                            scale: 1,
                            x: (vw - laidOut.canvasW) / 2,
                            y: Math.max(12, (vh - laidOut.canvasH) / 2),
                          };
                          applyTransform();
                        }}
                      >
                        {zoomPct}%
                      </button>
                      <button type="button" className="model-zoom-btn" id="modelZoomIn" aria-label="放大" onClick={() => zoomCenter(1.2)}>+</button>
                      <button type="button" className="model-zoom-btn" id="modelZoomFit" onClick={() => fitView(0.35)}>适应画布</button>
                    </div>
                  </div>

                  {graph.outputs.length > 0 && (
                    <div className="model-io-row">
                      <span className="ckpt-group-label">输出</span>
                      {graph.outputs.map((t) => (
                        <span
                          key={t}
                          className={`model-io-chip${activeOutputs.has(t) ? " active" : ""}`}
                          data-dir="out"
                          data-port={t}
                        >
                          {modelPortLabel(t, cfg)}
                        </span>
                      ))}
                    </div>
                  )}
                </div>

                <div className="model-inspector" id="modelInspector">
                  {!activeNode ? (
                    <div className="empty">无节点信息</div>
                  ) : (() => {
                    const visibleAttrs = activeNode.attributes.filter((a) => !cfg.modelAttrHidden.has(a.name));
                    const sharePct = parseFloat(String(activeNode.paramShare || "").replace("%", ""));
                    const hasShareBar = Number.isFinite(sharePct) && sharePct > 0;
                    const expandTarget = activeNode.hasSubnodes ? activeNode.name : activeNode.parentName;
                    const expandLabel = activeNode.hasSubnodes ? "展开内部" : (activeNode.parentName ? "收起分组" : "");
                    return (
                      <>
                        <div>
                          <div className="model-insp-head">
                            <div className="model-insp-title-wrap">
                              <div className="model-node-type">{modelTypeTitle(activeNode.kind, cfg)}</div>
                              <div className="section-title">{modelNodeTitle(activeNode.name, cfg)}</div>
                            </div>
                            {expandTarget && (
                              <button
                                type="button"
                                className="model-group-collapse"
                                id="inspToggleExpandBtn"
                                onClick={() => toggleNodeExpand(expandTarget)}
                              >
                                {expandLabel}
                              </button>
                            )}
                          </div>
                          {(activeNode.paramCount || activeNode.paramShare) && (
                            <>
                              <div className="model-insp-meta">
                                <span>{activeNode.paramCount ? `${activeNode.paramCount} 参数` : ""}</span>
                                <strong>{activeNode.paramShare || ""}</strong>
                              </div>
                              {hasShareBar && (
                                <div className="model-insp-bar">
                                  <div className="model-insp-bar-fill" style={{ width: `${Math.min(100, sharePct).toFixed(1)}%` }} />
                                </div>
                              )}
                            </>
                          )}
                        </div>

                        {activeNode.inputs.length > 0 && (
                          <div className="model-insp-sec">
                            <div className="ckpt-group-label">输入</div>
                            <div className="model-io-row">
                              {activeNode.inputs.map((t) => (
                                <span key={t} className="model-io-chip">{modelPortLabel(t, cfg)}</span>
                              ))}
                            </div>
                          </div>
                        )}

                        {activeNode.outputs.length > 0 && (
                          <div className="model-insp-sec">
                            <div className="ckpt-group-label">输出</div>
                            <div className="model-io-row">
                              {activeNode.outputs.map((t) => (
                                <span key={t} className="model-io-chip">{modelPortLabel(t, cfg)}</span>
                              ))}
                            </div>
                          </div>
                        )}

                        {visibleAttrs.length > 0 && (
                          <div className="model-insp-sec">
                            <div className="ckpt-group-label">配置参数</div>
                            <div className="attr-list">
                              {visibleAttrs.map((a) => {
                                const label = cfg.modelAttrLabels[a.name] || a.name;
                                const v = a.value;
                                if (Array.isArray(v)) {
                                  const items = v.map((item) => localizeModelValue(a.name, item, cfg));
                                  if (items.length <= 2 && items.join("、").length <= 22) {
                                    return (
                                      <div className="attr-row" key={a.name}>
                                        <span className="attr-k">{label}</span>
                                        <span className="attr-v">{items.join("、")}</span>
                                      </div>
                                    );
                                  }
                                  return (
                                    <div className="attr-row stacked" key={a.name}>
                                      <span className="attr-k">{label}</span>
                                      <div className="attr-chips">
                                        {items.map((it, i) => <span className="attr-chip" key={i}>{it}</span>)}
                                      </div>
                                    </div>
                                  );
                                }
                                const text = v && typeof v === "object"
                                  ? formatConfigValue(v, cfg)
                                  : localizeModelValue(a.name, v ?? "", cfg);
                                return (
                                  <div className={`attr-row${text.length > 26 ? " stacked" : ""}`} key={a.name}>
                                    <span className="attr-k">{label}</span>
                                    <span className="attr-v">{text}</span>
                                  </div>
                                );
                              })}
                            </div>
                          </div>
                        )}
                      </>
                    );
                  })()}
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
