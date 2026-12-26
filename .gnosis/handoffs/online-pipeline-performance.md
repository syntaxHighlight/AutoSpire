# 在线训练性能交接给训练监视代理

核实于 2026-12-26 00:50–00:51 UTC，AutoSpire 本地验收版本为 `d25f24de7f697c412dfa9020d481cf5fcc74fb6b`。用户将自行通知监视代理。

**先沿用已有监视，核对训练实际版本。** 本次优化只在本地分支，未合并、推送、部署或启动远端任务。请继续执行你原有的监视约定。这份交接不改变正在运行的实验，不新增停机、续训、发布、使用凭据或另开 GPU 作业的授权。

## 现场与接手入口

- 本机已有 `autospire storage watch` 监视实验 `g4-l8-d384-64x4-4096-20261226`。进程号为 95670（uv）和 95671（Python），目标 4096 轮，轮询间隔 60 秒，停滞阈值 900 秒。请核对进程身份和原会话输出，避免另起监视器。进程号可能变化。
- 这里只核实了本机进程。**远端是否仍在训练、当前轮次、检查点、run_id、GPU 型号和实际提交均未核实。** 本次没有访问远端存储。实验名与默认配置相似，不能据此认定它运行了优化版。
- 主工作树 `main` 在 `7be61cec`，也是本分支基点。优化工作树是主工作树下的 `.local/worktrees/training-perf`，分支 `perf/online-pipeline`。交接前两处均干净。从基点到 `d25f24de` 的 11 次提交归本轮优化，最后一次代码修改是 `fd0139b0`。本次没有遗留构建或测试任务。保留优化工作树、其虚拟环境和原生构建，不动其他工作树。
- 在同机主工作树可运行以下只读检查。跨机器须先核对该提交是否可达，本地工作树和虚拟环境不会随通知传送。

```sh
git worktree list
git -C .local/worktrees/training-perf status --short --branch
git log --oneline 7be61cec..perf/online-pipeline
ps -p 95670,95671 -o pid,ppid,etime,comm
```

## 先判断这次训练能提供什么

1. 从现有监视结果或对应运行的元数据核对 `run_id`、`latest_round`、`latest_checkpoint_round` 和 `run_archived`。按 [watch 判定逻辑](../../src/autospire/storage.py#L672)，最新轮次和最新完整检查点都应达到 4096。若能识别 run_id，还要求该次运行已归档。提前归档、监视停滞或存储报错时，按原监视约定报告原因，监视器的退出不证明训练成功。
2. 用已有启动记录的实际 Git SHA，或 `events.jsonl` 中该次 `rloo_started.commit`、归档 `version.json` 的 `commit` 核实版本。基准查看 `setup.json` 的 `environment.commit`。这些字段依赖 `AUTOSPIRE_REVISION`，为空时保留未知。若本机有对应提交，将实际 SHA 设为 `RUN_SHA`，用 `git merge-base --is-ancestor fd0139b0 "$RUN_SHA"` 核对包含关系。只包含 `fe25ace2` 可说明引入了计时改动，不能证明包含全部优化。遇到摘取或变基，直接核对差异与产物字段。
3. 若版本早于优化或不明，保留已有训练证据，注明来源与缺项。不要为补指标中断现有训练、重跑整局或用新版汇总器重读旧组清单。普通 [远端归档](../../src/autospire/storage.py#L386) 的 `experiments/<实验名>/runs/<run_id>/` 可有 `events.jsonl.gz`、`version.json` 和 `gpu-summary.json`。它不会自动带回每轮 `metrics.json` 或 Nsight 文件。优先读已有元数据和摘要，额外全量解压扫描遵循 [项目约定](../../AGENTS.md)。

## 有目标卡证据时接续 task-028

[规格与本地验收](../../specs/online-pipeline-performance.md#本地验收结果)记录了 task-020 至 task-027 的完成情况。[task-023](../../issues/task-023.md) 已提供主机计时和静态图填充率。[task-028](../../issues/task-028.md) 仍为 `blocked`，先核对目标卡上的有效行分布和核耗时，再决定是否值得减少填充计算。尚无整轮加速结论。

| 证据 | 读取位置与判定 |
| --- | --- |
| 每轮 Actor | 按 `rloo_round_committed.metrics` 定位训练机上的 `rollouts/attempt-*/metrics.json`。读 `onlineRecipeBatching.graph_buckets` 和 `resident_eager_batches`。同目录的 `groups.json` 按计划排列，未完成组可能为 `null`。 |
| 稳态图回放 | 优先取在线基准 `benchmark.json` 的 `actor.graph_buckets`。逐桶汇总 `replays`、`valid_rows`、`capacity_rows`。整体填充率用有效行总和除以容量总和，对应 `actor.graph_fill_fraction`。无回放为 `null`，回退批次另计。 |
| 整轮吞吐 | 对相同设备、配置、开局和测量窗口，去掉预热和排空段后计算 `sum(committed_policy_decisions) / sum(commit_interval_seconds)`。保留跳过更新轮次的时间。主机计时有重叠，不能相加当 GPU 耗时。见 [计时口径](../../docs/profiling.md#原生-actor-计时与静态图填充率)。 |
| GPU 时间 | 优先复用已有 `nsys_summary.json`、`profile.sqlite` 或对应时间线，核对采集阶段具体热点和 GPU 忙碌区间。只凭低填充率无法判断实际损失。诊断运行单独标注，不作为常规吞吐对照。 |

若已有剖析权限与独立目标卡资源，先检查 [实际 CLI](../../src/autospire/bench/cuda_profile.py#L655)。本版本的 [性能分析说明](../../docs/profiling.md) 仍提到不存在的 `scripts/profile_cuda.py`。以下帮助命令在优化工作树根目录执行，已在本机核实，不启动作业。

```sh
.venv/bin/python -B -m autospire.cli bench profile nsys --help
.venv/bin/python -B -m autospire.cli bench profile analyze-nsys --help
.venv/bin/python -B -m autospire.cli bench online --help
```

已有 SQLite 时可用 `bench profile analyze-nsys` 指定新的 `--out-dir` 做离线汇总。确需新诊断且已有授权时，在独立目录用 `bench profile nsys` 选择 `--range capture --rounds 5 --warmup 3 --drain 1 --fixed-openings`，仅用于定位稳态一轮。先确认目标机加载该版本 Python 和配套 Rust 扩展。核对 [CUDA 对照测试](../../tests/autospire/test_cuda_graph.py) 中异常采样、混合角色、权重刷新与尾批。若修改内核，需另有可比吞吐证据。若决定保留现状，请记录测量依据。

## 本地证据与回报

macOS arm64、Python 3.14.10 自由线程版、PyTorch 2.15.0，CUDA 不可用。已分批执行 `.venv/bin/python -m pytest -q` 定向测试、`.venv/bin/python vendor/spire-sim/tools/build_campaign.py --offline --source ../../../vendor/spire-sim/target/campaign-upstream --test`（复用主工作树的上游源码）、`ruff check`、`ty check` 和 `git diff --check`，具体计数见规格。冻结基准曾因依赖已移除的逐步对象失败，已在 [task-024](../../issues/task-024.md) 修复并通过单局复验。唯一已知测试失败为 `node --test deploy/dashboard-worker/test/*.test.mjs` 的既有中文标签断言，基线同样失败，见 [task-027](../../issues/task-027.md)。

请按原监视约定回报实验名与 run_id、实际提交、最新轮次与完整检查点、归档状态，以及可用的 GPU 证据路径。若缺少版本、逐桶计数或核耗时，列明缺项并保持 task-028 开放。交接本身没有完成该项验证。
