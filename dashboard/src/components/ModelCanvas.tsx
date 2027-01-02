import { useCallback, useEffect, useRef, useState } from "react";
import type { PlatformKeys } from "../lib/commands";
import {
  type LaidOutGraph,
  type ModelGraphLayout,
  type ModelGraphNode,
  modelNodeTitle,
  modelPortLabel,
  modelTypeTitle,
  nodeCategory,
} from "../lib/modelGraph";
import {
  attachPinchZoomListeners,
  computeWheelZoomFactor,
  resolveWheelPanDelta,
  resolveWheelZoomDelta,
  resolveWheelZoomIntent,
} from "../lib/zoom";
import type { NormalizedDashboardConfig } from "../types/config";

interface ModelCanvasProps {
  graph: ModelGraphLayout;
  laidOut: LaidOutGraph;
  activeNode: ModelGraphNode | null;
  selectedIdx: number;
  cfg: NormalizedDashboardConfig;
  platformKeys: PlatformKeys;
  onSelectNode: (idx: number) => void;
  onToggleExpand: (nodeName: string) => void;
}

function clampScale(s: number): number {
  return Math.max(0.35, Math.min(2.2, s));
}

export function ModelCanvas({
  graph,
  laidOut,
  activeNode,
  selectedIdx,
  cfg,
  platformKeys,
  onSelectNode,
  onToggleExpand,
}: ModelCanvasProps) {
  const [zoomPct, setZoomPct] = useState(100);
  const viewportRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const viewRef = useRef({ x: 0, y: 0, scale: 1 });
  const panRef = useRef<{ startX: number; startY: number; origX: number; origY: number; moved: boolean } | null>(null);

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

  const fitView = useCallback((minScale = 0.35) => {
    const viewport = viewportRef.current;
    if (!viewport) return;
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
    fitView(0.9);
    const onResize = () => fitView(0.9);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
    // Fit whenever laidOut changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [laidOut]);

  useEffect(() => {
    const viewport = viewportRef.current;
    if (!viewport) return;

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

    const detachPinch = attachPinchZoomListeners(viewport, ({ ratio, clientX, clientY }) => {
      const rect = viewport.getBoundingClientRect();
      const cx = clientX !== null ? clientX - rect.left : rect.width / 2;
      const cy = clientY !== null ? clientY - rect.top : rect.height / 2;
      zoomAround(viewRef.current.scale * ratio, cx, cy);
    });

    viewport.addEventListener("wheel", onWheel, { passive: false, capture: true });
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
    window.addEventListener("pointercancel", onPointerUp);
    return () => {
      detachPinch();
      viewport.removeEventListener("wheel", onWheel, { capture: true });
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("pointercancel", onPointerUp);
    };
  }, [laidOut, applyTransform, zoomAround]);

  const activeInputs = new Set(activeNode?.inputs || []);
  const activeOutputs = new Set(activeNode?.outputs || []);

  const zoomCenter = (factor: number) => {
    const vw = viewportRef.current?.clientWidth || 560;
    const vh = viewportRef.current?.clientHeight || 520;
    zoomAround(viewRef.current.scale * factor, vw / 2, vh / 2);
  };

  return (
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
                    onClick={(e) => { e.stopPropagation(); onToggleExpand(gb.name); }}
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
                  onClick={() => onSelectNode(node.idx)}
                >
                  <div className="model-node-top">
                    <div className="model-node-type">{typeLabel}</div>
                    {node.hasSubnodes && (
                      <span
                        className="node-expand-btn"
                        data-toggle-expand={node.name}
                        onClick={(e) => { e.stopPropagation(); onToggleExpand(node.name); }}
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
  );
}
