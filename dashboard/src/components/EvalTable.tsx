import { CHAR_COLORS, sortedChars } from "../lib/colors";
import { fmtVal, formatConfigValue } from "../lib/format";
import type { CharEvalSummary, RunSummary } from "../types/api";
import type { NormalizedDashboardConfig } from "../types/config";

interface EvalTableProps {
  activeTab: string;
  primaryRun: RunSummary | undefined;
  selectedCount: number;
  cfg: NormalizedDashboardConfig;
}

export function formatCurriculumStatus(entry: CharEvalSummary, cfg: NormalizedDashboardConfig): string {
  const gate = entry.curriculum;
  if (!gate) return "等待升阶判定";
  const cascade = Array.isArray(gate.cascade) && gate.cascade.length > 1
    ? ` (A${gate.cascade[0].ascension}→A${gate.next_ascension})`
    : "";
  if (gate.promoted) {
    return gate.forced_by_win_rate ? `高速升至 A${gate.next_ascension}${cascade}` : `升至 A${gate.next_ascension}`;
  }
  if (gate.passed) return `连续达标 ${gate.consecutive_passes} 次`;
  return formatConfigValue(gate.reasons, cfg);
}

export function EvalTable({ activeTab, primaryRun, selectedCount, cfg }: EvalTableProps) {
  if (activeTab !== "overview" && activeTab !== "eval") return null;
  const map = primaryRun?.latest_eval_by_char;
  if (!primaryRun || !map || !Object.keys(map).length) return null;

  const course = primaryRun.latest_eval?.panel === "curriculum";
  const titleSuffix = selectedCount > 1 ? ` · ${primaryRun.name}` : "";

  return (
    <div id="evalTableWrap">
      <div className="section-card">
        <div className="section-head">
          <div className="section-title" title={primaryRun.name}>
            最新{course ? "课程评估 · 各角色当前进阶" : "留出评估"}{titleSuffix}
          </div>
        </div>
        <table className="eval-table">
          <thead>
            <tr>
              <th>角色</th>
              <th>轮次</th>
              <th>评估进阶</th>
              {course ? (
                <>
                  <th>升阶判定</th>
                  <th>胜率（胜/有效）</th>
                  <th>有效/计划</th>
                  <th>当前阶峰值</th>
                  <th>健康状态</th>
                  <th>上次升阶</th>
                </>
              ) : (
                <>
                  <th>平均楼层</th>
                  <th>最高楼层</th>
                  <th>一幕首领胜率</th>
                  <th>二幕首领胜率</th>
                  <th>通关率</th>
                </>
              )}
            </tr>
          </thead>
          <tbody>
            {sortedChars(map).map((ch) => {
              const e = map[ch];
              const col = Object.hasOwn(CHAR_COLORS, ch) ? CHAR_COLORS[ch] : "var(--accent)";
              const gate = e.curriculum;
              return (
                <tr key={ch}>
                  <td>
                    <span className="char-pill">
                      <span className="char-dot" style={{ background: col }} />
                      {ch}
                    </span>
                  </td>
                  <td>R{e.round}</td>
                  <td>A{e.ascension}</td>
                  {course ? (
                    gate ? (
                      <>
                        <td>{formatCurriculumStatus(e, cfg)}</td>
                        <td>{fmtVal(gate.win_rate, "pct")} ({e.wins}/{e.valid_runs})</td>
                        <td>{e.valid_runs}/{fmtVal(gate.attempts, "int")}</td>
                        <td>{gate.peak_eval_win_rate != null ? fmtVal(gate.peak_eval_win_rate, "pct") : "—"}</td>
                        <td>{gate.in_backoff ? "回退中" : "正常"}</td>
                        <td>{gate.promoted_round != null ? `R${gate.promoted_round}` : "—"}</td>
                      </>
                    ) : (
                      <td colSpan={6}>等待升阶判定</td>
                    )
                  ) : (
                    <>
                      <td>{fmtVal(e.mean_floors, "num1")}</td>
                      <td>{fmtVal(e.max_floors, "int")}</td>
                      <td>{fmtVal(e.boss_rate, "pct")}</td>
                      <td>{fmtVal(e.boss2_rate, "pct")}</td>
                      <td>{fmtVal(e.win_rate, "pct")} ({e.wins}/{e.valid_runs})</td>
                    </>
                  )}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
