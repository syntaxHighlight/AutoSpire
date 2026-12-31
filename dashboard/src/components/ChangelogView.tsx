import { Fragment } from "react";
import { runColor } from "../lib/colors";
import { buildConfigKeyToGroupMap, formatConfigValue, formatIsoTime, groupConfigItems } from "../lib/format";
import type { AdjustmentEntry, RunSummary, SeriesPayload } from "../types/api";
import type { NormalizedDashboardConfig } from "../types/config";
import { AuthGate } from "./AuthGate";

interface ChangelogViewProps {
  runs: RunSummary[];
  selected: string[];
  seriesByRun: Record<string, SeriesPayload>;
  cfg: NormalizedDashboardConfig;
}

export function ChangelogView({ runs, selected, seriesByRun, cfg }: ChangelogViewProps) {
  if (!selected.length) {
    return <div id="changelogPanelWrap"><div className="empty">请先选择实验</div></div>;
  }
  const anyLocked = selected.some((id) => seriesByRun[id]?.adjustments_locked === true);
  if (anyLocked) {
    return (
      <div id="changelogPanelWrap">
        <AuthGate message="登录后可查看调整记录" authUrl="/api/checkpoint-auth?tab=changelog" variant="changelog" />
      </div>
    );
  }

  const keyToGroup = buildConfigKeyToGroupMap(cfg);

  return (
    <div id="changelogPanelWrap">
      <div className="changelog-panel">
        {selected.map((runId) => {
          const run = runs.find((r) => r.id === runId);
          const data = seriesByRun[runId];
          const runName = run ? run.name : runId;
          const swatch = runColor(runId);
          const rawAdj = data && Array.isArray(data.adjustments) ? data.adjustments : [];
          const latestRound = run?.latest_round
            ?? (data?.round_steps?.length ? data.round_steps[data.round_steps.length - 1] : 0);

          const entries: AdjustmentEntry[] = rawAdj.length
            ? rawAdj
            : (data?.config && Object.keys(data.config).length
                ? [{ round: 0, optimizer_updates: null, timestamp: null, mode: "train", note: null, changes: [], config: data.config }]
                : []);

          if (!entries.length) {
            return (
              <div className="changelog-run" key={runId}>
                <div className="changelog-run-head">
                  <div className="changelog-run-title">
                    <span className="run-swatch" style={{ background: swatch }} />
                    {runName}
                  </div>
                </div>
                <div className="empty">暂无调整记录</div>
              </div>
            );
          }

          let totalChanges = 0;
          const cards = entries.map((entry, idx) => {
            const startR = typeof entry.round === "number" ? entry.round : 0;
            const nextEntry = entries[idx + 1];
            const endLabel = nextEntry && typeof nextEntry.round === "number"
              ? `R${nextEntry.round}`
              : (latestRound >= startR ? `R${latestRound}` : "当前");
            const changes = Array.isArray(entry.changes) ? entry.changes : [];
            totalChanges += changes.length;
            const hasChanges = changes.length > 0;
            const isStart = idx === 0 && entry.mode !== "resume" && startR === 0;
            const cardKind = isStart ? "kind-start" : (hasChanges ? "kind-adjust" : "");
            const chipKind = isStart ? "start" : (hasChanges ? "adjust" : "resume");
            const chipText = isStart ? "首次启动" : (hasChanges ? `调整 ${changes.length} 项` : "续训");
            const metaParts: string[] = [];
            if (typeof entry.optimizer_updates === "number") metaParts.push(`优化步 ${entry.optimizer_updates}`);
            if (entry.commit) metaParts.push(`commit ${String(entry.commit).slice(0, 8)}`);
            if (entry.timestamp) metaParts.push(formatIsoTime(entry.timestamp));
            if (entry.run_id) metaParts.push(entry.run_id);

            const cfgObj = entry.config && typeof entry.config === "object" ? entry.config : {};
            const snapKeys = Object.keys(cfgObj).filter((k) => !cfg.configHidden.has(k)).sort();
            const { groups: activeSnapGroups, useHeaders } = groupConfigItems(snapKeys, (k) => keyToGroup.get(k), cfg);

            const renderSnapRow = (k: string) => {
              const label = cfg.configLabels[k] || k;
              const val = formatConfigValue(cfgObj[k], cfg);
              return (
                <div className="changelog-snap-row" key={k}>
                  <span>{label}</span>
                  <strong title={val}>{val}</strong>
                </div>
              );
            };

            return (
              <div className={`changelog-card ${cardKind}`} key={`${startR}-${idx}`}>
                <div className="changelog-card-head">
                  <div className="changelog-head-left">
                    <span className="changelog-range">R{startR} → {endLabel}</span>
                    <span className={`changelog-chip ${chipKind}`}>{chipText}</span>
                  </div>
                  <div className="changelog-meta">
                    {metaParts.map((p) => <span key={p}>{p}</span>)}
                  </div>
                </div>
                {entry.note && <div className="changelog-note">{entry.note}</div>}
                {hasChanges && (
                  <table className="changelog-diff-table">
                    <thead>
                      <tr>
                        <th style={{ width: "34%" }}>参数</th>
                        <th style={{ width: "33%" }}>原值</th>
                        <th style={{ width: "33%" }}>新值</th>
                      </tr>
                    </thead>
                    <tbody>
                      {changes.map((ch) => (
                        <tr key={ch.key}>
                          <td>{cfg.configLabels[ch.key] || ch.key}</td>
                          <td className="diff-old">{formatConfigValue(ch.before, cfg)}</td>
                          <td className="diff-new">{formatConfigValue(ch.after, cfg)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
                {snapKeys.length > 0 && (
                  <details className="changelog-snap" open={isStart && entries.length === 1}>
                    <summary>参数快照 ({snapKeys.length})</summary>
                    <div className="changelog-snap-grid">
                      {useHeaders
                        ? activeSnapGroups.map((g) => (
                            <Fragment key={g.label}>
                              <div className="changelog-snap-group">{g.label}</div>
                              {g.items.map(renderSnapRow)}
                            </Fragment>
                          ))
                        : snapKeys.map(renderSnapRow)}
                    </div>
                  </details>
                )}
              </div>
            );
          }).reverse();

          const stageSummary = totalChanges > 0
            ? `${entries.length} 个阶段 · ${totalChanges} 项变更`
            : `${entries.length} 个阶段`;

          return (
            <div className="changelog-run" key={runId}>
              <div className="changelog-run-head">
                <div className="changelog-run-title">
                  <span className="run-swatch" style={{ background: swatch }} />
                  {runName}
                </div>
                <span className="status-pill">{stageSummary}</span>
              </div>
              <div className="changelog-timeline">{cards}</div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
