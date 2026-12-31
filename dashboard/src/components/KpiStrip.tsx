import type { ReactNode } from "react";
import { getRunEta } from "../lib/eta";
import { fmtDuration, fmtEtaClock, fmtVal, formatModelScale } from "../lib/format";
import { evaluationKpi, isBootstrapOnlyRunMeta } from "../lib/series";
import type { RunSummary, SeriesPayload } from "../types/api";

interface KpiStripProps {
  activeTab: string;
  primaryRun: RunSummary | undefined;
  seriesByRun: Record<string, SeriesPayload>;
}

interface KpiCardModel {
  label: string;
  val: ReactNode;
  sub: string;
  subTitle?: string;
  prog?: number | null;
}

export function KpiStrip({ activeTab, primaryRun, seriesByRun }: KpiStripProps) {
  if (activeTab !== "overview" || !primaryRun) return null;

  const k = primaryRun.kpi || {};
  const evaluation = evaluationKpi(primaryRun);
  const evalRound = primaryRun.latest_eval?.round;
  const ms = formatModelScale(primaryRun.config);
  const moeNote = primaryRun.config?.model_moe_layers != null
    ? (primaryRun.config?.model_scene_moe_layers != null
      ? ` · 角色/场景 MoE ${primaryRun.config.model_moe_layers}/${primaryRun.config.model_scene_moe_layers} 层`
      : ` · MoE ${primaryRun.config.model_moe_layers} 层`)
    : "";
  const modelSub = ms.active && ms.total
    ? `活跃 ${ms.active} / 总计 ${ms.total}${moeNote}`
    : (ms.total ? `总参数 ${ms.total}` : ms.detail);
  const pct = primaryRun.target_rounds ? Math.min(100, (primaryRun.latest_round / primaryRun.target_rounds) * 100) : null;
  const floorSubParts = [`最高 ${fmtVal(k.max_floors, "int")} 层`];
  if (k.terminal_runs != null) floorSubParts.push(`${fmtVal(k.terminal_runs, "int")} 终局`);
  const perfSubParts: string[] = [];
  if (k.gpu_peak_gib != null) perfSubParts.push(`峰值显存 ${fmtVal(k.gpu_peak_gib, "gib")}`);
  if (k.round_interval_s != null) perfSubParts.push(`单轮耗时 ${fmtVal(k.round_interval_s, "sec")}`);
  const hasModelScale = Boolean(ms.spec || ms.params);
  const eta = getRunEta(primaryRun, seriesByRun);
  const etaDur = eta ? fmtDuration(eta.seconds) : "";
  const etaClock = eta ? fmtEtaClock(eta.seconds) : "";
  const progSubParts: string[] = [];
  if (primaryRun.target_rounds) progSubParts.push(`目标 ${primaryRun.target_rounds}`);
  progSubParts.push(fmtDuration(k.elapsed_seconds));
  if (etaDur) progSubParts.push(`剩余 ~${etaDur}`);
  const progSubTitle = eta ? `预计 ${etaClock || "—"} 完成 · 仅基于轮次时间轨迹（${eta.modelLabel}）` : undefined;
  const isBootstrap = isBootstrapOnlyRunMeta(primaryRun);

  const cards: KpiCardModel[] = isBootstrap
    ? [
        {
          label: "离线预热进度",
          val: `第 ${primaryRun.latest_round} 轮`,
          sub: progSubParts.join(" · "),
          subTitle: progSubTitle,
          prog: pct,
        },
        ...(hasModelScale ? [{ label: "模型规模", val: ms.spec || ms.params, sub: modelSub }] : []),
        { label: "离线预热策略 KL 散度", val: fmtVal(k.bootstrap_policy_kl, "num4"), sub: "前向 KL · 离线软标签目标" },
        {
          label: "决策吞吐",
          val: <>{fmtVal(k.throughput_dec_s, "num1")}<span className="kpi-unit">dec/s</span></>,
          sub: perfSubParts.join(" · ") || "—",
        },
      ]
    : [
        {
          label: "训练进度",
          val: `R${primaryRun.latest_round}`,
          sub: progSubParts.join(" · "),
          subTitle: progSubTitle,
          prog: pct,
        },
        ...(hasModelScale
          ? [{ label: "模型规模", val: ms.spec || ms.params, sub: modelSub }]
          : [{ label: "Critic 解释方差", val: fmtVal(k.critic_ev, "num3"), sub: "—" }]),
        {
          label: evaluation.label,
          val: fmtVal(evaluation.rate, "pct"),
          sub: evalRound != null ? `${evaluation.panel} R${evalRound}` : "暂无评估",
        },
        { label: "训练平均楼层", val: fmtVal(k.mean_floors, "num1"), sub: floorSubParts.join(" · ") },
        {
          label: "训练通关率",
          val: fmtVal(k.win_rate, "pct"),
          sub: `一幕 / 二幕首领 ${fmtVal(k.act1_boss_win_rate, "pct")} / ${fmtVal(k.act2_boss_win_rate, "pct")}`,
        },
        {
          label: "决策吞吐",
          val: <>{fmtVal(k.throughput_dec_s, "num1")}<span className="kpi-unit">dec/s</span></>,
          sub: perfSubParts.join(" · ") || "—",
        },
      ];

  return (
    <div className="kpi-strip" id="kpiStrip">
      {cards.map((c) => (
        <div className="kpi" key={c.label}>
          <div className="kpi-label">{c.label}</div>
          <div className="kpi-value">{c.val}</div>
          <div className="kpi-sub" title={c.subTitle}>{c.sub}</div>
          {c.prog != null && (
            <div className="kpi-prog">
              <div className="kpi-prog-fill" style={{ width: `${c.prog.toFixed(1)}%` }} />
            </div>
          )}
        </div>
      ))}
    </div>
  );
}
