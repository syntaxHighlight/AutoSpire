import { useEffect, useState } from "react";
import { type AuthFetchResult, fetchCheckpoints, fetchFullRunSeries } from "../lib/api";
import { buildRunCsv, downloadTextFile, reportExportFailure } from "../lib/export";
import { fmtBytes } from "../lib/format";
import { isBenchmarkRun } from "../lib/series";
import type { CheckpointsResponse, RunSummary } from "../types/api";
import { AuthGate } from "./AuthGate";

interface CheckpointPanelProps {
  primary: RunSummary;
  active: boolean;
  reloadToken: number;
}

type CkptLoadState =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "error" }
  | { kind: "result"; exp: string; result: AuthFetchResult<CheckpointsResponse> };

export function CheckpointPanel({ primary, active, reloadToken }: CheckpointPanelProps) {
  const [exporting, setExporting] = useState<"csv" | "json" | null>(null);
  const [ckptState, setCkptState] = useState<CkptLoadState>({ kind: "idle" });

  const isBench = isBenchmarkRun(primary);

  useEffect(() => {
    if (!active) return;
    if (isBench) {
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
  }, [active, isBench, primary.id, primary.experiment, reloadToken]);

  const handleExport = async (kind: "csv" | "json") => {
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
    <div className="ckpt-side-wrap" id="ckptSideBody" style={{ display: active ? undefined : "none" }}>
      {isBench ? (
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
                onClick={() => { void handleExport("csv"); }}
              >
                {exporting === "csv" ? "导出中…" : "CSV"}
              </button>
              <button
                type="button"
                className="ckpt-link"
                id="exportJsonBtn"
                disabled={exporting !== null}
                onClick={() => { void handleExport("json"); }}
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
                    const isComplete = Boolean(r.complete);
                    const missingFiles = Array.isArray(r.missing_files) ? r.missing_files : [];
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
                              <span className="status-pill">
                                {missingFiles.length ? `缺件：${missingFiles.join("、")}` : "文件不完整"}
                              </span>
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
  );
}
