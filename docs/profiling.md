# 性能剖析

从仓库根目录运行。在线阶段以 `rloo_round_committed`、轮次 `metrics.json` 和组 `summary.json` 对齐采集、准备、更新、检查点和批宽。固定输入优先复用少量已核验的回放。 [训练与回放入口](engine.md#整局-rloo-训练)

## 在线 RLOO 吞吐

`autospire profile` 用正式训练路径从新权重开始跑短测，支持带特权输入的 Critic。用 `--model` 和 `--training` 可覆盖默认配置。默认预热 1 轮、测量 3 轮。预热照常执行采集和更新。入口关闭周期评估、自适应并发和进阶课程，使用训练配置里的角色、起始进阶、每轮局数和种子，输出目录须是新路径。 [CLI 配置](engine.md#命令配置)

```sh
uv run --project . --locked autospire profile critic-concurrency-4 --rollout-concurrency 4
```

示例写入 `.local/runs/profile/critic-concurrency-4`。终端表格和目录下的 `profile.json` 都给出测量轮次、有效局数、参与策略损失的决策数、采集与更新耗时、检查点耗时和 MLX 活跃内存峰值。总吞吐按测量轮次的上述决策总数除以提交间隔之和。启用流水线后，采集与上一轮更新的重叠时长另行记录。`profile.json` 同时记录采集和训练的版本差。调并发时保持其余设置一致，并确保每轮局数足以用满待测并发。

`--warmup-rounds` 和 `--measure-rounds` 可调整测量长度。若要测启用价值信用分配后的更新，预热轮数至少覆盖训练配置的 `criticWarmupRounds`。加 `--device-memory` 会同步设备，额外汇总更新阶段耗时。流水线模式下，阶段内存读数使用包含 actor 活动的进程峰值窗口。这种诊断模式会影响吞吐，应单独比较。

## 模型更新与单算子对照

比较模型更新时，复用同一份已核验的录制及对应检查点，固定训练配置和优化器初态。回放给出预热后的完整更新耗时及 MLX 活跃峰值。定位瓶颈时，可另开一次同步分阶段计时。单算子用真实设备批的行数、分段长度和精度测前向及反向，速度结论适用于测得的形状。同步的阶段服务时间含设备等待，在线决策吞吐须由实局整轮测量。 [录制与回放](engine.md#录制与回放) · [历史测量与口径](../reports/local-experiment-conclusions-20261201.md)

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

分析固定回放时，将采集命令中的 `-m pytest -- -q tests/autospire/test_config.py` 换成 `-- .venv/bin/autospire replay <检查点> <录制目录>`。使用 `--include_files` 时需要包含入口的调用链，否则采集可能只留下线程元数据。 [录制与回放](engine.md#录制与回放) · [VizTracer 并发文档](https://viztracer.readthedocs.io/en/latest/concurrency.html)

## C# 引擎

从运行的训练进程用 `pgrep -P "$training_pid" dotnet` 查找引擎 PID，选一台正在采集的引擎。训练进程若设置了 `TMPDIR`，采样工具使用同一值。以下命令采集 6 秒并生成独占栈报告。采样包含等待中的线程，用组摘要的 `timings` 交叉核实引擎阶段耗时。

```sh
dotnet tool restore
dotnet tool run dotnet-trace collect --process-id "$engine_pid" \
  --profile dotnet-sampled-thread-time,dotnet-common \
  --duration 00:00:00:06 --output "$out/engine.nettrace"
dotnet tool run dotnet-trace report "$out/engine.nettrace" topN --number 20
```

仅需汇总公开列生成耗时时，可以给该训练进程设置 `AUTOSPIRE_COMMAND_TIMING=1`，同时查看 `native_public_columns_timed_replies` 的覆盖。 [.NET EventPipe 采集文档](https://learn.microsoft.com/en-us/dotnet/core/diagnostics/dotnet-trace)

## Metal 设备时间线

在能使用 Metal 的本地 Apple Silicon 会话运行。用 `xcrun xctrace list templates` 确认 `Metal System Trace` 可用。准备好训练进程的 PID，选择几秒的推理或更新窗口。数秒的 trace 也可能在采集时临时占用数 GB。

```sh
xcrun xctrace record --template 'Metal System Trace' \
  --attach "$training_pid" --time-limit 3s --output "$out/metal.trace"
xcrun xctrace export --input "$out/metal.trace" --toc --output "$out/metal-toc.xml"
xcrun xctrace export --input "$out/metal.trace" --output "$out/gpu.xml" \
  --xpath "/trace-toc/run[@number='1']/data/table[@schema='metal-gpu-intervals']"
```

在 Instruments 中按训练进程查看命令缓冲区提交、GPU 执行区间和等待。计算覆盖率时合并重叠的活跃区间，再除以录制窗口长度。若录制收尾报错，先检查现有文件能否导出所需数据。 [Apple Metal 性能工具](https://developer.apple.com/metal/tools/)
