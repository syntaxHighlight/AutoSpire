import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { type AuthFetchResult, fetchCheckpoints, fetchFullRunSeries } from "../lib/api";
import { runColor } from "../lib/colors";
import { getRunEta } from "../lib/eta";
import { buildRunCsv, downloadTextFile, reportExportFailure } from "../lib/export";
import {
  buildConfigKeyToGroupMap,
  fmtBytes,
  fmtDuration,
  fmtVal,
  formatConfigValue,
  formatModelScale,
  groupConfigItems,
} from "../lib/format";
import { evaluationKpi, isBenchmarkRun, isBootstrapOnlyRunMeta } from "../lib/series";
import { storageGet, storageRemove, storageSet } from "../lib/storage";
import type { CheckpointsResponse, RunSummary, SeriesPayload } from "../types/api";
import type { NormalizedDashboardConfig } from "../types/config";
import { AuthGate } from "./AuthGate";

interface SidebarProps {
  runs: RunSummary[];
  selected: string[];
  seriesByRun: Record<string, SeriesPayload>;
  cfg: NormalizedDashboardConfig;
  sideTab: "cfg" | "ckpt";
  onSideTabChange: (tab: "cfg" | "ckpt") => void;
  ckptReloadToken: number;
  onSelectRun: (runId: string, opts: { multi: boolean }) => void;
  onCloseDrawer: () => void;
}

const REQUIRED_CKPT_FILES = ["checkpoint.json", "model.pt", "optimizer.pt"];

export function Sidebar({
  runs,
  selected,
  seriesByRun,
  cfg,
  sideTab,
  onSideTabChange,
  ckptReloadToken,
  onSelectRun,
  onCloseDrawer,
}: SidebarProps) {
  const [search, setSearch] = useState("");
  const [manualCfgH, setManualCfgH] = useState<boolean>(() => {
    const saved = parseInt(storageGet("autospire.cfgManualH") || "", 10);
    return Number.isFinite(saved) && saved >= 88 && saved <= 720;
  });
  const [exporting, setExporting] = useState<"csv" | "json" | null>(null);
  const [ckptState, setCkptState] = useState<
    | { kind: "idle" }
    | { kind: "loading" }
    | { kind: "error" }
    | { kind: "result"; exp: string; result: AuthFetchResult<CheckpointsResponse> }
  >({ kind: "idle" });
  const [localRefreshTick, setLocalRefreshTick] = useState(0);

  const sidebarRef = useRef<HTMLElement>(null);
  const cfgPanelRef = useRef<HTMLDivElement>(null);
  const cfgGridRef = useRef<HTMLDivElement>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);
  const resizerRef = useRef<HTMLDivElement>(null);

  const primary = useMemo(() => runs.find((r) => r.id === selected[0]), [runs, selected]);

  const filteredRuns = useMemo(() => {
    const q = search.trim().toLowerCase();
    return runs.filter((r) => !q || r.name.toLowerCase().includes(q));
  }, [runs, search]);

  useEffect(() => {
    const saved = parseInt(storageGet("autospire.cfgManualH") || "", 10);
    if (Number.isFinite(saved) && saved >= 88 && saved <= 720) {
      document.documentElement.style.setProperty("--cfg-h", `${saved}px`);
    }
  }, []);

  const manualCfgHRef = useRef(manualCfgH);
  manualCfgHRef.current = manualCfgH;

  const syncCfgAutoHeight = useCallback(() => {
    const sidebar = sidebarRef.current;
    const panel = cfgPanelRef.current;
    const grid = cfgGridRef.current;
    if (!sidebar || !panel || !grid || manualCfgHRef.current) return;
    const sideH = sidebar.getBoundingClientRect().height || 0;
    if (sideH <= 0) return;
    const headEl = panel.querySelector(".cfg-head");
    const headH = headEl ? headEl.getBoundingClientRect().height + 8 : 34;
    const wasHidden = grid.style.display === "none";
    if (wasHidden) grid.style.display = "";
    const gridH = grid.scrollHeight || 0;
    if (wasHidden) grid.style.display = "none";
    if (gridH <= 0) return;
    const maxH = Math.max(140, Math.floor(sideH * 0.7));
    const targetH = Math.max(140, Math.min(maxH, Math.ceil(headH + gridH + 18)));
    document.documentElement.style.setProperty("--cfg-auto-h", `${targetH}px`);
  }, []);

  useEffect(() => {
    const sidebar = sidebarRef.current;
    if (!sidebar || typeof ResizeObserver === "undefined") return;
    const obs = new ResizeObserver(() => syncCfgAutoHeight());
    obs.observe(sidebar);
    return () => obs.disconnect();
  }, [syncCfgAutoHeight]);

  useEffect(() => {
    if (sideTab !== "ckpt") return;
    if (!primary || isBenchmarkRun(primary)) {
      setCkptState({ kind: "idle" });
      return;
    }
    const exp = primary.experiment || primary.id;
    let cancelled = false;
    setCkptState({ kind: "loading" });
    fetchCheckpoints(exp)
      .then((result) => {
        if (!cancelled) setCkptState({ kind: "result", exp, result });
      })
      .catch(() => {
        if (!cancelled) setCkptState({ kind: "error" });
      });
    return () => { cancelled = true; };
  }, [sideTab, primary?.id, primary?.experiment, ckptReloadToken, localRefreshTick]);

  const startCfgResize = (e: React.PointerEvent<HTMLDivElement>) => {
    const sidebar = sidebarRef.current;
    const resizer = resizerRef.current;
    if (!sidebar || !resizer) return;
    e.preventDefault();
    manualCfgHRef.current = true;
    setManualCfgH(true);
    resizer.classList.add("dragging");
    document.body.style.cursor = "row-resize";

    const onMove = (ev: PointerEvent) => {
      const rect = sidebar.getBoundingClientRect();
      const h = Math.max(88, Math.min(Math.max(140, Math.floor(rect.height * 0.78)), Math.round(rect.bottom - ev.clientY)));
      document.documentElement.style.setProperty("--cfg-h", `${h}px`);
    };
    const stop = () => {
      resizer.classList.remove("dragging");
      document.body.style.cursor = "";
      const v = Math.round(cfgPanelRef.current?.getBoundingClientRect().height || 0);
      if (v >= 88) storageSet("autospire.cfgManualH", String(v));
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", stop);
      window.removeEventListener("pointercancel", stop);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", stop);
    window.addEventListener("pointercancel", stop);
  };

  const resetCfgResize = () => {
    manualCfgHRef.current = false;
    setManualCfgH(false);
    document.documentElement.style.removeProperty("--cfg-h");
    storageRemove("autospire.cfgManualH");
    requestAnimationFrame(syncCfgAutoHeight);
  };

  const configRows = useMemo(() => {
    const c = primary?.config;
    if (!c || !Object.keys(c).length) return null;
    const ms = formatModelScale(c);
    const rows: Array<{ key: string; group: string; label: string; value: string }> = [];
    if (ms.detail) rows.push({ key: "_model_detail", group: "model", label: "模型结构", value: ms.detail });
    if (ms.params) rows.push({ key: "_model_params", group: "model", label: "参数量 (活跃/总)", value: ms.params });

    const keyToGroup = buildConfigKeyToGroupMap(cfg);
    const consumedKeys = new Set(cfg.configSidebarExclude);
    for (const item of cfg.configLayout) {
      if (typeof item === "string") {
        consumedKeys.add(item);
        if (c[item] !== undefined && c[item] !== null) {
          rows.push({
            key: item,
            group: keyToGroup.get(item) || "other",
            label: cfg.configLabels[item] || item,
            value: formatConfigValue(c[item], cfg),
          });
        }
      } else if ("keys" in item && Array.isArray(item.keys) && item.keys.length >= 2) {
        for (const k of item.keys) consumedKeys.add(k);
        const vals = item.keys.map((k) => c[k]);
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
        const raw = c[item.key];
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
    for (const key of Object.keys(c).sort()) {
      if (consumedKeys.has(key) || cfg.configHidden.has(key)) continue;
      const val = c[key];
      if (val === undefined || val === null) continue;
      rows.push({
        key,
        group: keyToGroup.get(key) || "other",
        label: cfg.configLabels[key] || key,
        value: formatConfigValue(val, cfg),
      });
    }
    return groupConfigItems(rows, (r) => r.group, cfg, { includeModelGroup: true });
  }, [primary?.config, cfg]);

  useEffect(() => {
    if (!manualCfgH) {
      syncCfgAutoHeight();
    }
  }, [manualCfgH, primary?.id, configRows, sideTab, syncCfgAutoHeight]);

  const handleExport = async (kind: "csv" | "json") => {
    if (!primary) return;
    const exp = primary.experiment || primary.id;
    setExporting(kind);
    try {
      const s = await fetchFullRunSeries(primary.id);
      if (kind === "csv") {
        downloadTextFile(`${exp}-metrics.csv`, buildRunCsv(s), "text/csv;charset=utf-8");
      } else {
        downloadTextFile(`${exp}-series.json`, JSON.stringify(s), "application/json;charset=utf-8");
      }
    } catch (err) {
      reportExportFailure(err);
    } finally {
      setExporting(null);
    }
  };

  return (
    <aside className={`sidebar${manualCfgH ? " manual-cfg-h" : ""}`} id="sidebar" ref={sidebarRef}>
      <div className="brand">
        <h1><span className="dot-logo" />AutoSpire 面板</h1>
        <button
          type="button"
          className="icon-btn mobile-close-btn"
          id="closeDrawerBtn"
          title="关闭"
          aria-label="关闭"
          onClick={onCloseDrawer}
        >
          <svg viewBox="0 0 24 24"><path d="M18 6 6 18M6 6l12 12" /></svg>
        </button>
      </div>

      <div className={`search-box${search ? " has-value" : ""}`} id="searchBox">
        <span className="search-icon">
          <svg className="svg-ico" viewBox="0 0 24 24"><circle cx="11" cy="11" r="7" /><path d="m21 21-4.3-4.3" /></svg>
        </span>
        <input
          ref={searchInputRef}
          id="runSearch"
          type="text"
          placeholder="搜索实验…"
          autoComplete="off"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Escape" && search) setSearch("");
          }}
        />
        <button
          type="button"
          className="search-clear"
          id="runSearchClear"
          aria-label="清除搜索"
          onClick={() => {
            setSearch("");
            searchInputRef.current?.focus();
          }}
        >
          ×
        </button>
      </div>

      <div className={`compare-bar${selected.length > 1 ? " visible" : ""}`} id="compareBar">
        <span id="compareCount">{selected.length > 1 ? `对比中 · ${selected.length} 项` : ""}</span>
        <button
          type="button"
          className="compare-clear"
          id="compareClearBtn"
          onClick={() => {
            if (selected.length > 1) onSelectRun(selected[0], { multi: false });
          }}
        >
          仅看当前
        </button>
      </div>

      <div className="run-list" id="runList">
        {!filteredRuns.length ? (
          <div className="empty" style={{ padding: 20 }}>无匹配实验</div>
        ) : (
          filteredRuns.map((r) => {
            const checked = selected.includes(r.id);
            const isPrimary = selected[0] === r.id;
            const pct = r.target_rounds ? Math.min(100, (r.latest_round / r.target_rounds) * 100) : 0;
            const evaluation = evaluationKpi(r);
            const ms = formatModelScale(r.config);
            const eta = getRunEta(r, seriesByRun);
            const etaLabel = eta ? fmtDuration(eta.seconds) : "";
            const msTip = [ms.detail, ms.params, eta ? `预计剩余 ~${etaLabel}（${eta.modelLabel}）` : ""].filter(Boolean).join(" · ");
            const statusCls = r.completed ? "done" : (r.active ? "live" : "idle");
            const statusLabel = r.completed ? "已完成" : (r.active ? "运行中" : "已停止");
            const isBootstrap = isBootstrapOnlyRunMeta(r);
            const rightMeta = r.benchmark?.measured_rounds != null
              ? `${fmtVal(r.benchmark.committed_policy_decisions_per_second, "num1")} dec/s`
              : (isBootstrap
                  ? `策略 KL ${fmtVal(r.kpi?.bootstrap_policy_kl, "num3")}`
                  : (r.eval_count
                      ? `${evaluation.label} ${fmtVal(evaluation.rate, "pct")}`
                      : `训练通关率 ${fmtVal(r.kpi?.win_rate, "pct")}`));
            const leftProgress = isBootstrap
              ? `第 ${r.latest_round}${r.target_rounds ? `/${r.target_rounds}` : ""} 轮`
              : `R${r.latest_round}${r.target_rounds ? `/${r.target_rounds}` : ""}`;
            const leftMeta = `${leftProgress}${!r.target_rounds && ms.short ? ` · ${ms.short}` : ""}${etaLabel ? ` · 剩余 ~${etaLabel}` : ""}`;

            return (
              <div
                key={r.id}
                className={`run-item${checked ? " selected" : ""}${isPrimary ? " primary" : ""}`}
                onClick={(e) => {
                  const multi = (e.target as HTMLElement).tagName === "INPUT" || e.metaKey || e.ctrlKey;
                  onSelectRun(r.id, { multi });
                }}
              >
                <div className="run-head">
                  <input
                    type="checkbox"
                    checked={checked}
                    aria-label={`对比 ${r.name}`}
                    onChange={() => {}}
                  />
                  <span className="run-swatch" style={{ background: runColor(r.id) }} />
                  <span className="run-name" title={r.name}>{r.name}</span>
                  <span className={`badge ${statusCls}`}>{statusLabel}</span>
                </div>
                <div className="run-meta">
                  <span title={msTip}>{leftMeta}</span>
                  <span>{rightMeta}</span>
                </div>
                {r.target_rounds ? (
                  <div className="prog-bar">
                    <div className="prog-fill" style={{ width: `${pct.toFixed(1)}%` }} />
                  </div>
                ) : null}
              </div>
            );
          })
        )}
      </div>

      {primary && (
        <>
          <div
            className="cfg-resizer"
            id="cfgResizer"
            ref={resizerRef}
            onPointerDown={startCfgResize}
            onDoubleClick={resetCfgResize}
          />
          <div className="cfg-panel" id="cfgPanel" ref={cfgPanelRef}>
            <div className="cfg-head">
              <div className="side-tabs">
                <button
                  type="button"
                  className={`side-tab${sideTab === "cfg" ? " active" : ""}`}
                  id="sideTabCfg"
                  onClick={() => onSideTabChange("cfg")}
                >
                  实验配置
                </button>
                <button
                  type="button"
                  className={`side-tab${sideTab === "ckpt" ? " active" : ""}`}
                  id="sideTabCkpt"
                  onClick={() => onSideTabChange("ckpt")}
                >
                  导出与下载
                </button>
              </div>
              {sideTab === "ckpt" && (
                <button
                  type="button"
                  className="side-refresh-btn"
                  id="ckptRefreshBtn"
                  onClick={() => setLocalRefreshTick((n) => n + 1)}
                >
                  刷新列表
                </button>
              )}
            </div>

            <div className="cfg-grid" id="cfgGrid" ref={cfgGridRef} style={{ display: sideTab === "ckpt" ? "none" : undefined }}>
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

            <div className="ckpt-side-wrap" id="ckptSideBody" style={{ display: sideTab === "ckpt" ? undefined : "none" }}>
              {isBenchmarkRun(primary) ? (
                <div className="empty" style={{ padding: 16 }}>无可用检查点</div>
              ) : (
                <>
                  <div className="ckpt-round">
                    <div className="ckpt-group-label">全局指标导出</div>
                    <div className="ckpt-files">
                      <button
                        type="button"
                        className="ckpt-link primary"
                        id="exportCsvBtn"
                        disabled={exporting !== null}
                        onClick={() => handleExport("csv")}
                      >
                        {exporting === "csv" ? "导出中…" : "CSV"}
                      </button>
                      <button
                        type="button"
                        className="ckpt-link"
                        id="exportJsonBtn"
                        disabled={exporting !== null}
                        onClick={() => handleExport("json")}
                      >
                        {exporting === "json" ? "导出中…" : "JSON"}
                      </button>
                    </div>
                  </div>

                  <div id="ckptRemoteBox">
                    {ckptState.kind === "loading" && <div className="empty" style={{ padding: 12 }}>加载中…</div>}
                    {ckptState.kind === "error" && <div className="empty" style={{ padding: 12 }}>加载失败</div>}
                    {ckptState.kind === "result" && ckptState.result.status === "auth" && (
                      <AuthGate
                        message="登录后可下载检查点"
                        authUrl={`/api/checkpoint-auth?exp=${encodeURIComponent(ckptState.exp)}`}
                        variant="compact"
                      />
                    )}
                    {ckptState.kind === "result" && ckptState.result.status === "unavailable" && (
                      <div className="empty" style={{ padding: 12 }}>当前环境暂不支持下载</div>
                    )}
                    {ckptState.kind === "result" && ckptState.result.status === "ok" && (() => {
                      const data = ckptState.result.data;
                      const exp = ckptState.exp;
                      const shared = Array.isArray(data.shared_files) ? data.shared_files : [];
                      const rounds = Array.isArray(data.rounds) ? data.rounds : [];
                      const logs = Array.isArray(data.archived_logs) ? data.archived_logs : [];
                      if (!rounds.length && !shared.length && !logs.length) {
                        return <div className="empty" style={{ padding: 12 }}>暂无检查点</div>;
                      }
                      const sharedInfer = shared.filter((f) => f.role === "inference");
                      const sharedResume = shared.filter((f) => f.role !== "inference");
                      const fileHref = (path: string) =>
                        `/api/checkpoint-file?exp=${encodeURIComponent(exp)}&file=${encodeURIComponent(path)}`;
                      return (
                        <>
                          {rounds.map((r) => {
                            const roundFiles = Array.isArray(r.files) ? r.files : [];
                            const roundNames = new Set(roundFiles.map((f) => f.name));
                            const hasAllThree = REQUIRED_CKPT_FILES.every((name) => roundNames.has(name));
                            const isComplete = typeof r.complete === "boolean" ? r.complete && hasAllThree : hasAllThree;
                            const missingFiles = Array.isArray(r.missing_files) && r.missing_files.length
                              ? r.missing_files
                              : REQUIRED_CKPT_FILES.filter((name) => !roundNames.has(name));
                            const inferFiles = roundFiles.filter((f) => f.role === "inference").concat(sharedInfer);
                            const resumeFiles = roundFiles.filter((f) => f.role !== "inference").concat(sharedResume);
                            return (
                              <div className="ckpt-round" key={r.round}>
                                <strong>R{r.round}</strong>
                                {!isComplete && <> <span className="status-pill">不完整</span></>}
                                <div className="ckpt-group-label">推理权重</div>
                                <div className="ckpt-files">
                                  {inferFiles.length ? inferFiles.map((f) => (
                                    <a key={f.path} className="ckpt-link primary" href={fileHref(f.path)} download>
                                      {f.name} <span>({fmtBytes(f.size)})</span>
                                    </a>
                                  )) : <span className="status-pill">—</span>}
                                </div>
                                {isComplete ? (
                                  resumeFiles.length > 0 && (
                                    <>
                                      <div className="ckpt-group-label">完整检查点</div>
                                      <div className="ckpt-files">
                                        {resumeFiles.map((f) => (
                                          <a key={f.path} className="ckpt-link" href={fileHref(f.path)} download>
                                            {f.name} <span>({fmtBytes(f.size)})</span>
                                          </a>
                                        ))}
                                      </div>
                                    </>
                                  )
                                ) : (
                                  <>
                                    <div className="ckpt-group-label">不完整检查点</div>
                                    <div className="ckpt-files">
                                      <span className="status-pill">缺件：{missingFiles.join("、")}</span>
                                    </div>
                                  </>
                                )}
                              </div>
                            );
                          })}
                          {logs.length > 0 && (
                            <div className="ckpt-round">
                              <div className="ckpt-group-label">训练日志</div>
                              <div className="ckpt-files">
                                {logs.map((l) => (
                                  <a key={l.path} className="ckpt-link" href={fileHref(l.path)} download>
                                    {l.name} <span>({fmtBytes(l.size)})</span>
                                  </a>
                                ))}
                              </div>
                            </div>
                          )}
                        </>
                      );
                    })()}
                  </div>
                </>
              )}
            </div>
          </div>
        </>
      )}
    </aside>
  );
}
