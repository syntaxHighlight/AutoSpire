# 性能剖析

从仓库根目录运行。在线阶段以 `events.jsonl` 中的 `rloo_round_committed` 和轮次 `metrics.json` 对齐采集、准备、更新、检查点和批宽，参见[训练指南](training-guide.md)。

## 同步在线训练吞吐

按轮汇总采集和更新耗时、真实终局数及提交的策略决策数。整体吞吐用提交决策数之和除以 `commit_interval_seconds` 之和。`autospire bench online` 在 `benchmark.json` 中提供整局验证统计、Actor 批宽和可见行复用情况。跨实验对照时可用 `--fixed-openings` 固定角色轮转。

CUDA 的提交事件用 `round_peak_device_active_bytes` 和 `peak_device_active_bytes` 分别记录本轮和进程的显存分配峰值。CPU 上这两个字段为 0。

单算子性能对照使用 `tests/kernels/` 中的真实分段形状测前向及反向。速度结论须区分局部算子耗时与端到端实局整轮吞吐。 [关键问题与教训](lessons-learned.md)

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

在无 `perf_event_open` 的容器环境（如 Colab）和自由线程 CPython 3.14t 下，可直接给 `autospire bench online` 传 `--cpu-profile`，对稳态第 `warmup + 1` 轮做 500 Hz 全线程堆栈采样（按 `capture` / `update` 与线程组归类），输出 `cpu_profile.md` 和 `cpu_profile.json`：

```sh
uv run --project . --locked autospire bench online .local/runs/profile/cpu --dashboard-storage none \
  --rounds 5 --warmup 3 --drain 1 --fixed-openings --cpu-profile
```

## 模拟器与桥接计时

Rust 模拟器会话可用 `autospire collect <运行名> <种子> --debug-validation` 查看单步推进与编码计时。
如需与官方游戏进程做桥接对拍或排查桥接耗时，参见 [tools/sts2-bridge/README.md](../tools/sts2-bridge/README.md)。

## PyTorch 更新耗时

用 `--profile-update` 剖析最后一次预热更新。以下命令运行三轮，每轮一个开局组，排除首轮预热和末轮排空。输出目录须尚未创建。

```sh
uv run --project . --locked autospire bench online .local/runs/profile/update \
  --groups 1 --rounds 3 --warmup 1 --drain 1 --profile-update
```

在输出目录查看 `self_cpu_time_total.txt`。CUDA 上还会生成 `self_device_time_total.txt`，并同步导出可在 [Perfetto](https://ui.perfetto.dev/) 中查看的压缩时间线 `update_trace.json.gz`。两个表分别按主机和设备上的算子自身耗时排序，整轮吞吐以 `benchmark.json` 中的稳态测量为准。对照实验需匹配实际测量轮次、组数、组大小和开局。`--timeline` 记录独立诊断运行。`--gpu-telemetry` 按训练设备的 UUID 选择物理卡，使用 CPU 或无法识别 UUID 时请省略该选项，并确保未设置 `AUTOSPIRE_GPU_TELEMETRY=1`。

如需剖析显存峰值与碎片构成，可加 `--memory-snapshot` 在最后一次预热更新中录制 CUDA 分配历史，输出 `memory_snapshot.pickle`（可拖入 PyTorch Memory Viz）及 `memory_summary.json`：

```sh
uv run --project . --locked autospire bench online .local/runs/profile/mem --dashboard-storage none \
  --rounds 5 --warmup 3 --drain 1 --fixed-openings --profile-update --memory-snapshot
python3 scripts/profile_cuda.py analyze-mem .local/runs/profile/mem/memory_snapshot.pickle
```

## Nsight Systems 与 Nsight Compute（CUDA）

`autospire bench online` 支持 `--nvtx`（或 `AUTOSPIRE_NVTX=1`）在 Actor、Learner、模型前向与优化器边界注入零常态开销的 NVTX 区间，并支持 `--cuda-profile-range {round,capture,update}` 配合 `--cuda-profile-round N`（默认 `warmup + 1`）只用 `cudaProfilerStart/Stop` 精确框住单个稳态窗口，避免把预热和 CUDA Graph 捕获混入剖析文件。

统一通过 `scripts/profile_cuda.py` 驱动（默认自动传入 `--dashboard-storage none` 并剥离远端存储环境变量，不会上传在线面板）：

```sh
# 1. Nsight Systems：抓取单轮稳态时间线（穿透展开 CUDA Graph 节点）并生成汇总
python3 scripts/profile_cuda.py nsys .local/runs/profile/nsys-round \
  --range round --rounds 5 --warmup 3 --drain 1 --fixed-openings

# 2. Nsight Compute：对热点 kernel 做 Roofline、SM/内存吞吐、占用率与 Warp Stall 剖析
python3 scripts/profile_cuda.py ncu .local/runs/profile/ncu-update \
  --range update --rounds 5 --warmup 3 --drain 1 --fixed-openings \
  --kernel-regex "triton|flash|gemm" --launch-count 40
```

产物中的 `nsys_summary.md` / `nsys_summary.json` 给出真实合并后的 GPU Busy %、NVTX 阶段耗时、Top 25 CUDA kernel 与 CUDA Runtime 同步停顿；`ncu_summary.md` / `ncu_summary.json` 汇总各热点 kernel 的 SM/DRAM/L2 吞吐、占用率、寄存器与主要 Warp Stall 原因。
