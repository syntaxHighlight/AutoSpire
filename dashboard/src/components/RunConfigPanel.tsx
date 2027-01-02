import { Fragment, type RefObject, useMemo } from "react";
import {
  buildConfigKeyToGroupMap,
  formatConfigValue,
  formatModelScale,
  groupConfigItems,
} from "../lib/format";
import type { NormalizedDashboardConfig } from "../types/config";

interface RunConfigPanelProps {
  config: Record<string, unknown> | undefined;
  cfg: NormalizedDashboardConfig;
  hidden: boolean;
  gridRef: RefObject<HTMLDivElement | null>;
}

export function RunConfigPanel({ config, cfg, hidden, gridRef }: RunConfigPanelProps) {
  const configRows = useMemo(() => {
    if (!config || !Object.keys(config).length) return null;
    const ms = formatModelScale(config);
    const rows: Array<{ key: string; group: string; label: string; value: string }> = [];
    if (ms.detail) rows.push({ key: "_model_detail", group: "model", label: "模型结构", value: ms.detail });
    if (ms.params) rows.push({ key: "_model_params", group: "model", label: "参数量 (活跃/总)", value: ms.params });

    const keyToGroup = buildConfigKeyToGroupMap(cfg);
    const consumedKeys = new Set(cfg.configSidebarExclude);
    for (const item of cfg.configLayout) {
      if (typeof item === "string") {
        consumedKeys.add(item);
        if (config[item] !== undefined && config[item] !== null) {
          rows.push({
            key: item,
            group: keyToGroup.get(item) || "other",
            label: cfg.configLabels[item] || item,
            value: formatConfigValue(config[item], cfg),
          });
        }
      } else if ("keys" in item && Array.isArray(item.keys) && item.keys.length >= 2) {
        for (const k of item.keys) consumedKeys.add(k);
        const vals = item.keys.map((k) => config[k]);
        if (vals.some((v) => v !== undefined && v !== null)) {
          const sep = item.sep || "/";
          rows.push({
            key: item.keys.join("+"),
            group: keyToGroup.get(item.keys[0]) || "other",
            label: item.label || item.keys.join(` ${sep} `),
            value: vals.map((v) => (v != null ? formatConfigValue(v, cfg) : "—")).join(` ${sep} `),
          });
        }
      } else if ("key" in item && item.mode === "count") {
        consumedKeys.add(item.key);
        const raw = config[item.key];
        if (raw !== undefined && raw !== null) {
          rows.push({
            key: item.key,
            group: keyToGroup.get(item.key) || "other",
            label: item.label || cfg.configLabels[item.key] || item.key,
            value: String(Array.isArray(raw) ? raw.length : 1),
          });
        }
      }
    }
    for (const key of Object.keys(config).sort()) {
      if (consumedKeys.has(key) || cfg.configHidden.has(key)) continue;
      const val = config[key];
      if (val === undefined || val === null) continue;
      rows.push({
        key,
        group: keyToGroup.get(key) || "other",
        label: cfg.configLabels[key] || key,
        value: formatConfigValue(val, cfg),
      });
    }
    return groupConfigItems(rows, (r) => r.group, cfg, { includeModelGroup: true });
  }, [config, cfg]);

  return (
    <div className="cfg-grid" id="cfgGrid" ref={gridRef} style={{ display: hidden ? "none" : undefined }}>
      {!configRows ? (
        <div style={{ fontSize: 11.5, color: "var(--muted)", padding: "4px 0" }}>暂无配置</div>
      ) : configRows.useHeaders ? (
        configRows.groups.map((g) => (
          <Fragment key={g.label}>
            <div className="cfg-group-head">{g.label}</div>
            {g.items.map((r) => (
              <Fragment key={r.key}>
                <div className="cfg-k">{r.label}</div>
                <div className="cfg-v" title={r.value}>{r.value}</div>
              </Fragment>
            ))}
          </Fragment>
        ))
      ) : (
        configRows.groups.flatMap((g) => g.items).map((r) => (
          <Fragment key={r.key}>
            <div className="cfg-k">{r.label}</div>
            <div className="cfg-v" title={r.value}>{r.value}</div>
          </Fragment>
        ))
      )}
    </div>
  );
}
