# 性能剖析

从仓库根目录运行。在线阶段以 `events.jsonl` 中的 `rloo_round_committed` 和轮次 `metrics.json` 对齐采集、准备、更新、检查点和批宽。 [训练与面板入口](engine.md#同步-rloo-与-gae-训练)

## 同步在线训练吞吐

按轮汇总采集和更新耗时、真实终局数及提交的策略决策数。整体吞吐用提交决策数之和除以 `commit_interval_seconds` 之和。`autospire bench online` 在 `benchmark.json` 中提供整局验证统计、Actor 批宽和可见行复用情况。跨实验对照时可用 `--fixed-openings` 固定角色轮转。

CUDA 的提交事件用 `round_peak_device_active_bytes` 和 `peak_device_active_bytes` 分别记录本轮和进程的显存分配峰值。CPU 上这两个字段为 0。

单算子性能对照使用 `tests/kernels/` 中的真实分段形状测前向及反向。速度结论须区分局部算子耗时与端到端实局整轮吞吐。 [历史测量与口径](../reports/local-experiment-conclusions-20261201.md)

## Python 调用和线程

VizTracer 随 uv 的可选 `profiling` 组安装。下面用 CPU 配置读取测试验证工具，输出可在本地 `vizviewer` 中查看。时间线记录函数墙钟跨度，包含该函数内的子调用和等待。比较函数时先按线程区分，避免叠加嵌套调用。环形缓冲满后只保留尾部事件。

```sh
mkdir -p .local/runs/profile
out="$(mktemp -d "$PWD/.local/runs/profile/python-XXXXXXXX")"
uv run --project . --locked --group profiling viztracer \
  --tracer_entries 150000 --min_duration 15us \
  --ignore_c_function --ignore_multiprocess -o "$out/python.json" \
  -m pytest -- -q tests/autospire/test_config.py
uv run --project . --locked --group profiling vizviewer "$out/python.json"
```

分析真实训练短跑时，可将采集目标替换为 `-- .venv/bin/autospire train <临时目录> --training <短跑配置>`。 [VizTracer 并发文档](https://viztracer.readthedocs.io/en/latest/concurrency.html)

## C# 对拍引擎

在线训练在 Python 进程内调用 Rust。单独运行 [C# 对拍](engine.md#原生检查)时，用 `dotnet tool run dotnet-trace ps` 找到正在执行的 Sts2Headless 进程，将其 PID 赋给 `engine_pid`。对拍进程若设置了 `TMPDIR`，采样工具使用同一值。以下命令采集 6 秒并生成独占栈报告。

```sh
dotnet tool restore
dotnet tool run dotnet-trace collect --process-id "$engine_pid" \
  --profile dotnet-sampled-thread-time,dotnet-common \
  --duration 00:00:00:06 --output "$out/engine.nettrace"
dotnet tool run dotnet-trace report "$out/engine.nettrace" topN --number 20
```

如需查看单条 C# 命令的分段墙钟，可给独立对拍进程设置 `AUTOSPIRE_COMMAND_TIMING=1`。Rust 会话可用 `autospire collect <运行名> <种子> --debug-validation` 查看推进与编码计时。 [.NET EventPipe 采集文档](https://learn.microsoft.com/en-us/dotnet/core/diagnostics/dotnet-trace)

## PyTorch 更新耗时

用 `--profile-update` 剖析最后一次预热更新。以下命令运行三轮，每轮一个开局组，排除首轮预热和末轮排空。输出目录须尚未创建。

```sh
uv run --project . --locked autospire bench online .local/runs/profile/update \
  --groups 1 --rounds 3 --warmup 1 --drain 1 --profile-update
```

在输出目录查看 `self_cpu_time_total.txt`。CUDA 上还会生成 `self_device_time_total.txt`。两个表分别按主机和设备上的算子自身耗时排序，整轮吞吐以 `benchmark.json` 中的稳态测量为准。对照实验需匹配实际测量轮次、组数、组大小和开局。`--timeline` 记录独立诊断运行。`--gpu-telemetry` 按训练设备的 UUID 选择物理卡，使用 CPU 或无法识别 UUID 时请省略该选项，并确保未设置 `AUTOSPIRE_GPU_TELEMETRY=1`。

单独剖析更新时，可用 `scripts/bench_learner.py <新目录> --seed 42`。脚本采集两轮，复用第二轮数据比较不同分批方案，并单独执行一次行为概率审计。每次回放恢复相同的模型和优化器状态。
