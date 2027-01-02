import { formatConfigValue } from "../lib/format";
import {
  type ModelGraphNode,
  localizeModelValue,
  modelNodeTitle,
  modelPortLabel,
  modelTypeTitle,
} from "../lib/modelGraph";
import type { NormalizedDashboardConfig } from "../types/config";

interface ModelInspectorProps {
  activeNode: ModelGraphNode | null;
  cfg: NormalizedDashboardConfig;
  onToggleExpand: (nodeName: string) => void;
}

export function ModelInspector({ activeNode, cfg, onToggleExpand }: ModelInspectorProps) {
  if (!activeNode) {
    return (
      <div className="model-inspector" id="modelInspector">
        <div className="empty">无节点信息</div>
      </div>
    );
  }

  const visibleAttrs = activeNode.attributes.filter((a) => !cfg.modelAttrHidden.has(a.name));
  const sharePct = parseFloat(String(activeNode.paramShare || "").replace("%", ""));
  const hasShareBar = Number.isFinite(sharePct) && sharePct > 0;
  const expandTarget = activeNode.hasSubnodes ? activeNode.name : activeNode.parentName;
  const expandLabel = activeNode.hasSubnodes ? "展开内部" : (activeNode.parentName ? "收起分组" : "");

  return (
    <div className="model-inspector" id="modelInspector">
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
              onClick={() => onToggleExpand(expandTarget)}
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
    </div>
  );
}
