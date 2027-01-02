import { runColor } from "../lib/colors";
import { getRunEta } from "../lib/eta";
import { fmtDuration, fmtVal, formatModelScale } from "../lib/format";
import { evaluationKpi, isBootstrapOnlyRunMeta } from "../lib/series";
import type { RunSummary, SeriesPayload } from "../types/api";

interface RunListProps {
  runs: RunSummary[];
  selected: string[];
  seriesByRun: Record<string, SeriesPayload>;
  onSelectRun: (runId: string, opts: { multi: boolean }) => void;
}

export function RunList({ runs, selected, seriesByRun, onSelectRun }: RunListProps) {
  return (
    <div className="run-list" id="runList">
      {!runs.length ? (
        <div className="empty" style={{ padding: 20 }}>无匹配实验</div>
      ) : (
        runs.map((r) => {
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
  );
}
