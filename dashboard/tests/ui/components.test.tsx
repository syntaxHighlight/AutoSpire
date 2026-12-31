import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AuthGate } from "../../src/components/AuthGate";
import { ChangelogView } from "../../src/components/ChangelogView";
import { CommandPalette } from "../../src/components/CommandPalette";
import { EvalTable } from "../../src/components/EvalTable";
import { Sidebar } from "../../src/components/Sidebar";
import { ViewSettingsBar } from "../../src/components/ViewSettingsBar";
import { buildCommandCatalog } from "../../src/lib/commands";
import type { RunSummary, SeriesPayload } from "../../src/types/api";
import { type DashboardConfig, normalizeDashboardConfig } from "../../src/types/config";

const REPO_ROOT = resolve(import.meta.dirname, "../../..");
const CFG = normalizeDashboardConfig(
  JSON.parse(readFileSync(resolve(REPO_ROOT, "configs/dashboard.json"), "utf-8")) as DashboardConfig,
);

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("React dashboard components", () => {
  it("renders AuthGate with blur preview and GitHub login URL", () => {
    const { container } = render(
      <AuthGate message="登录后可查看调整记录" authUrl="/api/checkpoint-auth?tab=changelog" variant="changelog" />,
    );
    expect(container.querySelector(".auth-blur-preview")).not.toBeNull();
    const link = screen.getByRole("link", { name: "GitHub 登录" });
    expect(link.getAttribute("href")).toBe("/api/checkpoint-auth?tab=changelog");
  });

  it("renders EvalTable curriculum cascade badge cleanly", () => {
    const run: RunSummary = {
      id: "r1",
      name: "r1",
      latest_round: 128,
      latest_eval: { round: 128, panel: "curriculum", curriculum_mean_win_rate: 0.7 },
      latest_eval_by_char: {
        铁甲战士: {
          round: 128,
          ascension: 0,
          wins: 180,
          valid_runs: 256,
          curriculum: {
            promoted: true,
            forced_by_win_rate: true,
            next_ascension: 2,
            attempts: 256,
            win_rate: 180 / 256,
            cascade: [
              { ascension: 0, next_ascension: 1, win_rate: 0.92, promoted: true },
              { ascension: 1, next_ascension: 2, win_rate: 0.88, promoted: true },
              { ascension: 2, next_ascension: 2, win_rate: 180 / 256, promoted: false },
            ],
          },
        },
      },
    };
    render(<EvalTable activeTab="overview" primaryRun={run} selectedCount={1} cfg={CFG} />);
    expect(screen.getByText(/高速升至 A2 \(A0→A2\)/)).toBeTruthy();
  });

  it("renders Sidebar config grouping, compare bar, and checkpoint completeness badges", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        ok: true,
        status: 200,
        type: "basic",
        headers: new Headers({ "content-type": "application/json" }),
        json: async () => ({
          experiment: "r1",
          shared_files: [{ name: "model.json", path: "model.json", size: 120, role: "inference" }],
          rounds: [
            {
              round: 128,
              complete: true,
              files: [
                { name: "checkpoint.json", path: "round-128/checkpoint.json", size: 100, role: "inference" },
                { name: "model.pt", path: "round-128/model.pt", size: 1024, role: "inference" },
                { name: "optimizer.pt", path: "round-128/optimizer.pt", size: 2048, role: "resume" },
              ],
            },
            {
              round: 64,
              complete: false,
              missing_files: ["optimizer.pt"],
              files: [
                { name: "checkpoint.json", path: "round-64/checkpoint.json", size: 100, role: "inference" },
                { name: "model.pt", path: "round-64/model.pt", size: 1024, role: "inference" },
              ],
            },
          ],
          archived_logs: [],
        }),
      })),
    );

    const runs: RunSummary[] = [
      {
        id: "r1",
        name: "r1",
        latest_round: 128,
        target_rounds: 256,
        active: true,
        config: {
          mode: "resume",
          learning_rate: 1e-4,
          rewards: { floorReward: 0.02, victoryReward: 4.0 },
          groups_per_round: 256,
          group_size: 1,
        },
      },
      { id: "r2", name: "r2", latest_round: 64, active: false },
    ];
    const onSideTabChange = vi.fn();
    const { rerender } = render(
      <Sidebar
        runs={runs}
        selected={["r1", "r2"]}
        seriesByRun={{}}
        cfg={CFG}
        sideTab="cfg"
        onSideTabChange={onSideTabChange}
        ckptReloadToken={0}
        onSelectRun={vi.fn()}
        onCloseDrawer={vi.fn()}
      />,
    );
    expect(screen.getByText("对比中 · 2 项")).toBeTruthy();
    expect(screen.getByText("断点续训")).toBeTruthy();
    expect(screen.getByText("优化与信用分配")).toBeTruthy();

    rerender(
      <Sidebar
        runs={runs}
        selected={["r1"]}
        seriesByRun={{}}
        cfg={CFG}
        sideTab="ckpt"
        onSideTabChange={onSideTabChange}
        ckptReloadToken={0}
        onSelectRun={vi.fn()}
        onCloseDrawer={vi.fn()}
      />,
    );
    expect(await screen.findByText("完整检查点")).toBeTruthy();
    expect(await screen.findByText(/缺件：optimizer\.pt/)).toBeTruthy();
  });

  it("renders ChangelogView locked gate and unlocked parameter diffs", () => {
    const runs: RunSummary[] = [{ id: "r1", name: "r1", latest_round: 64 }];
    const lockedSeries: Record<string, SeriesPayload> = { r1: { adjustments_locked: true } };
    const { rerender } = render(
      <ChangelogView runs={runs} selected={["r1"]} seriesByRun={lockedSeries} cfg={CFG} />,
    );
    expect(screen.getByText("登录后可查看调整记录")).toBeTruthy();

    const unlockedSeries: Record<string, SeriesPayload> = {
      r1: {
        adjustments: [
          { round: 0, mode: "train", changes: [], config: { learning_rate: 1e-4, mode: "train" } },
          {
            round: 32,
            mode: "resume",
            note: "切到 KL 自适应",
            changes: [{ key: "learning_rate_schedule", before: "cosine_restarts", after: "adaptive_kl" }],
            config: { learning_rate: 5e-5, learning_rate_schedule: "adaptive_kl" },
          },
        ],
      },
    };
    rerender(<ChangelogView runs={runs} selected={["r1"]} seriesByRun={unlockedSeries} cfg={CFG} />);
    expect(screen.getByText("切到 KL 自适应")).toBeTruthy();
    expect(screen.getAllByText("KL 自适应").length).toBeGreaterThanOrEqual(2);
  });

  it("filters CommandPalette items and defaults ViewSettingsBar collapsed", () => {
    const runs: RunSummary[] = [{ id: "r1", name: "r1", latest_round: 10 }];
    const catalog = buildCommandCatalog(CFG, runs, ["r1"], {}, CFG.tabs);
    const onExecute = vi.fn();
    render(<CommandPalette open={true} catalog={catalog} onClose={vi.fn()} onExecute={onExecute} />);
    const input = screen.getByPlaceholderText(/搜索指标名称/);
    fireEvent.change(input, { target: { value: "approx_kl" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onExecute).toHaveBeenCalledTimes(1);
    expect(onExecute.mock.calls[0][0].id).toBe("chart:opt_kl");

    const { container } = render(
      <ViewSettingsBar
        open={false}
        smoothing={0.6}
        onSmoothingChange={vi.fn()}
        rawTraceMax={2}
        onRawTraceMaxChange={vi.fn()}
        cols="auto"
        onColsChange={vi.fn()}
        chartHeight={250}
        onChartHeightChange={vi.fn()}
        pollMs={5000}
        onPollMsChange={vi.fn()}
        xScale="linear"
        onXScaleChange={vi.fn()}
        yScale="linear"
        onYScaleChange={vi.fn()}
      />,
    );
    expect(container.querySelector("#viewSettingsBar")?.classList.contains("open")).toBe(false);
    expect(container.querySelector("#xScaleSelect")).not.toBeNull();
    expect(container.querySelector("#yScaleSelect")).not.toBeNull();
  });
});
