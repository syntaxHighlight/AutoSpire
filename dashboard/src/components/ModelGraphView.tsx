import { useEffect, useMemo, useState } from "react";
import { fetchModelPreview } from "../lib/api";
import type { PlatformKeys } from "../lib/commands";
import { formatModelScale } from "../lib/format";
import { type LaidOutGraph, computeLaidOutGraph, layoutModelGraph } from "../lib/modelGraph";
import type { ModelGraphDoc, RunSummary } from "../types/api";
import type { NormalizedDashboardConfig } from "../types/config";
import { AuthGate } from "./AuthGate";
import { ModelCanvas } from "./ModelCanvas";
import { ModelInspector } from "./ModelInspector";

interface ModelGraphViewProps {
  primaryRun: RunSummary | undefined;
  cfg: NormalizedDashboardConfig;
  platformKeys: PlatformKeys;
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
  const visibleMetadata = graph ? graph.metadata.filter((m) => !cfg.modelMetaHidden.has(m.name)) : [];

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
              {visibleMetadata.length > 0 && (
                <div className="model-meta-strip">
                  {visibleMetadata.map((m) => (
                    <div className="model-pill" key={m.name}>
                      <span>{cfg.modelMetaLabels[m.name] || m.name}</span>
                      <strong>{m.value}</strong>
                    </div>
                  ))}
                </div>
              )}

              <div className="model-layout">
                <ModelCanvas
                  graph={graph}
                  laidOut={laidOut}
                  activeNode={activeNode}
                  selectedIdx={selectedIdx}
                  cfg={cfg}
                  platformKeys={platformKeys}
                  onSelectNode={setSelectedIdx}
                  onToggleExpand={toggleNodeExpand}
                />
                <ModelInspector
                  activeNode={activeNode}
                  cfg={cfg}
                  onToggleExpand={toggleNodeExpand}
                />
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
