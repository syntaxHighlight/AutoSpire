# 性能剖析

从仓库根目录运行。在线阶段以 `events.jsonl` 中的 `rloo_round_committed` 和轮次 `metrics.json` 对齐采集、准备、更新、检查点和批宽。 [训练与面板入口](engine.md#整局-rloo-训练)

## 在线 RLOO 吞吐

在线吞吐直接由 `autospire train` 的事件日志和轮次 `metrics.json` 观察：每轮记录采集与更新墙钟、有效局数、参与策略损失的决策数、重叠时长、实际滞后和 MLX 活跃内存峰值。需要做短窗口对照时，派生一个仅跑少量 `rounds`（并按需关闭 `evaluation`）的临时训练配置，用 `autospire train` 启动并对比稳态轮次。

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

## C# 引擎

从运行的训练进程用 `pgrep -P "$training_pid" dotnet` 查找引擎 PID，选一台正在采集的引擎。训练进程若设置了 `TMPDIR`，采样工具使用同一值。以下命令采集 6 秒并生成独占栈报告。

```sh
dotnet tool restore
dotnet tool run dotnet-trace collect --process-id "$engine_pid" \
  --profile dotnet-sampled-thread-time,dotnet-common \
  --duration 00:00:00:06 --output "$out/engine.nettrace"
dotnet tool run dotnet-trace report "$out/engine.nettrace" topN --number 20
```

如需查看单条命令的分段墙钟，可给训练进程设置 `AUTOSPIRE_COMMAND_TIMING=1` 或运行 `autospire train --debug-validation` / `autospire collect --debug-validation`。 [.NET EventPipe 采集文档](https://learn.microsoft.com/en-us/dotnet/core/diagnostics/dotnet-trace)

## Metal 设备时间线

在能使用 Metal 的本地 Apple Silicon 会话运行。用 `xcrun xctrace list templates` 确认 `Metal System Trace` 可用。准备好训练进程的 PID，选择几秒的推理或更新窗口。数秒的 trace 也可能在采集时临时占用数 GB。

```sh
xcrun xctrace record --template 'Metal System Trace' \
  --attach "$training_pid" --time-limit 3s --output "$out/metal.trace"
xcrun xctrace export --input "$out/metal.trace" --toc --output "$out/metal-toc.xml"
xcrun xctrace export --input "$out/metal.trace" --output "$out/gpu.xml" \
  --xpath "/trace-toc/run[@number='1']/data/table[@schema='metal-gpu-intervals']"
```

在 Instruments 中按训练进程查看命令缓冲区提交、GPU 执行区间和等待。计算覆盖率时合并重叠的活跃区间，再除以录制窗口长度。 [Apple Metal 性能工具](https://developer.apple.com/metal/tools/)
