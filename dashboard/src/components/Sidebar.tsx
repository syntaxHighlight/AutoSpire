import { forwardRef, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { storageGet, storageRemove, storageSet } from "../lib/storage";
import type { RunSummary, SeriesPayload } from "../types/api";
import type { NormalizedDashboardConfig } from "../types/config";
import { CheckpointPanel } from "./CheckpointPanel";
import { RunConfigPanel } from "./RunConfigPanel";
import { RunList } from "./RunList";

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

export const Sidebar = forwardRef<HTMLElement, SidebarProps>(function Sidebar(
  {
    runs,
    selected,
    seriesByRun,
    cfg,
    sideTab,
    onSideTabChange,
    ckptReloadToken,
    onSelectRun,
    onCloseDrawer,
  },
  forwardedRef,
) {
  const [search, setSearch] = useState("");
  const [manualCfgH, setManualCfgH] = useState<boolean>(() => {
    const saved = parseInt(storageGet("autospire.cfgManualH") || "", 10);
    return Number.isFinite(saved) && saved >= 88 && saved <= 720;
  });
  const [localRefreshTick, setLocalRefreshTick] = useState(0);

  const sidebarRef = useRef<HTMLElement | null>(null);
  const cfgPanelRef = useRef<HTMLDivElement>(null);
  const cfgGridRef = useRef<HTMLDivElement>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);
  const resizerRef = useRef<HTMLDivElement>(null);

  const setSidebarNode = useCallback(
    (node: HTMLElement | null) => {
      sidebarRef.current = node;
      if (typeof forwardedRef === "function") forwardedRef(node);
      else if (forwardedRef) forwardedRef.current = node;
    },
    [forwardedRef],
  );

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
    if (!manualCfgH) {
      syncCfgAutoHeight();
    }
  }, [manualCfgH, primary?.id, primary?.config, cfg, sideTab, syncCfgAutoHeight]);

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

  return (
    <aside className={`sidebar${manualCfgH ? " manual-cfg-h" : ""}`} id="sidebar" ref={setSidebarNode}>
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

      <RunList
        runs={filteredRuns}
        selected={selected}
        seriesByRun={seriesByRun}
        onSelectRun={onSelectRun}
      />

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

            <RunConfigPanel
              config={primary.config}
              cfg={cfg}
              hidden={sideTab === "ckpt"}
              gridRef={cfgGridRef}
            />

            <CheckpointPanel
              primary={primary}
              active={sideTab === "ckpt"}
              reloadToken={ckptReloadToken + localRefreshTick}
            />
          </div>
        </>
      )}
    </aside>
  );
});
