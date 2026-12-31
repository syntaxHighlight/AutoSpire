import { fmtVal } from "../lib/format";
import type { BenchmarkSummary, RunSummary } from "../types/api";

interface BenchTableProps {
  activeTab: string;
  runs: RunSummary[];
  selected: string[];
}

const COMPARE_FIELDS: Array<keyof BenchmarkSummary> = [
  "opening_sha256",
  "warmup_rounds",
  "measured_rounds",
  "drain_rounds",
  "groups_per_round",
  "group_size",
];

export function BenchTable({ activeTab, runs, selected }: BenchTableProps) {
  if (activeTab !== "overview" && activeTab !== "sys") return null;
  const benchRuns = runs.filter(
    (r) => selected.includes(r.id) && r.benchmark && Object.keys(r.benchmark).length > 0,
  );
  if (!benchRuns.length) return null;

  const firstBench = benchRuns[0].benchmark!;
  const mismatch = benchRuns.length > 1 && benchRuns.some((r) => {
    const b = r.benchmark!;
    return COMPARE_FIELDS.some((key) => b[key] == null || b[key] !== firstBench[key]);
  });

  return (
    <div id="benchTableWrap">
      <div className="section-card">
        <div className="section-head">
          <div className="section-title">基准对比</div>
          {mismatch && <span className="section-warn">基准条件不一致，不可直接对比</span>}
        </div>
        <table className="eval-table">
          <thead>
            <tr>
              <th>实验</th>
              <th>开局</th>
              <th>预热/测量/尾轮</th>
              <th>组配置</th>
              <th>提交 (dec/s)</th>
              <th>采集 (dec/s)</th>
              <th>更新 (dec/s)</th>
              <th>GPU (%)</th>
              <th>显存 (MiB)</th>
              <th>功耗 (W)</th>
            </tr>
          </thead>
          <tbody>
            {benchRuns.map((r) => {
              const b = r.benchmark || {};
              const g = r.gpu || {};
              return (
                <tr key={r.id}>
                  <td>{r.name}</td>
                  <td>{String(b.opening_sha256 || "").slice(0, 8)}</td>
                  <td>{fmtVal(b.warmup_rounds, "int")} / {fmtVal(b.measured_rounds, "int")} / {fmtVal(b.drain_rounds, "int")}</td>
                  <td>{fmtVal(b.groups_per_round, "int")} × {fmtVal(b.group_size, "int")}</td>
                  <td>{fmtVal(b.committed_policy_decisions_per_second, "num1")}</td>
                  <td>{fmtVal(b.capture_decisions_per_second, "num1")}</td>
                  <td>{fmtVal(b.update_decisions_per_second, "num1")}</td>
                  <td>{fmtVal(g["utilization.gpu"], "num1")}</td>
                  <td>{fmtVal(g["memory.used"], "int")}</td>
                  <td>{fmtVal(g["power.draw"], "num1")}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
