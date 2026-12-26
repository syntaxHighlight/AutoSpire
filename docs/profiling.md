# 性能剖析

从仓库根目录运行。在线阶段以 `events.jsonl` 中的 `rloo_round_committed` 和轮次 `metrics.json` 对齐采集、准备、更新、检查点和批宽，参见[训练指南](training-guide.md)。

## 同步在线训练吞吐

按轮汇总采集和更新耗时、真实终局数及提交的策略决策数。整体吞吐用提交决策数之和除以 `commit_interval_seconds` 之和。`autospire bench online` 在 `benchmark.json` 中提供整局验证统计、Actor 批宽和可见行复用情况。跨实验对照时可用 `--fixed-openings` 固定角色轮转。

`captureAndQualificationWallSeconds` 与 `summary.capture_seconds` 覆盖从采集开始到整轮就绪的墙钟时间，包含主机汇总与分批规划。末段的 `summary.qualification_seconds` 已计入总时间。采集下一轮时 Learner 可以同时更新上一轮。

CUDA 的提交事件用 `round_peak_device_active_bytes` 和 `peak_device_active_bytes` 分别记录本轮和进程的显存分配峰值。CPU 上这两个字段为 0。

单算子性能对照使用 `tests/kernels/` 中的真实分段形状测前向及反向。速度结论须区分局部算子耗时与端到端实局整轮吞吐。 [关键问题与教训](lessons-learned.md)

## 原生 Actor 计时与静态图填充率

每轮的 `metrics.json` 在 `onlineRecipeBatching` 中记录主机墙钟毫秒数。`benchmark.json` 的 `actor` 仅汇总扣除预热和排空后的轮次。下列区间可以重叠，不能相加推算采集墙钟或 GPU 内核耗时。

| 字段 | 原生路径的测量范围 |
| --- | --- |
| `native_take_ms` | 驱动线程调用引擎取批的时间，包含阻塞、空轮询和最后一次取批，排除终局回调 |
| `host_prepare_service_ms` | 静态图准备尝试和普通执行（eager）绑定设备前的主机装包，包含回退前的准备 |
| `sample_service_ms` | 设备执行线程实际执行任务的时间，包含图发射尝试和 eager 的装包、前向、采样与回读，排除执行器排队 |
| `native_wait_ms` | 驱动线程等待执行器结果和回收图结果的时间，含已有的完成事件等待与回读 |
| `native_submit_ms` | 驱动线程向引擎提交采样结果的时间 |

eager 的准备也计入设备执行线程时间。该线程运行时，驱动线程可能在取下一批、准备、等待或回收上一批。原生路径未单独测量 Python 队列等待、根准备、结算准备和旧调度器的 `device_service_ms`，对应字段为 `null`。需要核对 GPU 执行时长时，使用下文的 Nsight 工具。

`graph_buckets` 按实际回放桶标识记录次数 `replays`、主干有效行 `valid_rows`、容量 `capacity_rows` 和填充率 `fill_fraction`。标准桶（主干容量等于桶宽乘以 64）以桶宽命名，解耦主干容量的紧凑子桶以 `<桶宽>@<主干容量>` 命名（如 `64@2048`、`64@3072`）。有效行读取主机上累积序列长度的末项，包含场景摘要。普通执行和回退均不占用回放容量。启用静态图时，`resident_eager_batches` 统计回退批次。基准的 `graph_fill_fraction` 用所有测量桶的 `graph_valid_rows` 总量除以 `graph_capacity_rows` 总量，没有图回放时为 `null`。

`autospire bench frozen` 在引擎取批时记录实体行、动作数和词项数，以终局有效决策数交叉核对。它在采集后只准备保留的回放样本，准备过程不计入采集或回放耗时。原生调度器未提供排队时长和就绪队列深度，阶段报告中的相应分布没有样本。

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
uv run --project . --locked autospire bench profile analyze-mem .local/runs/profile/mem/memory_snapshot.pickle
```

## Nsight Systems 与 Nsight Compute（CUDA）

`autospire bench online` 支持 `--nvtx`（或 `AUTOSPIRE_NVTX=1`）在 Actor、Learner、模型前向与优化器边界注入零常态开销的 NVTX 区间，并支持 `--cuda-profile-range {round,capture,update}` 配合 `--cuda-profile-round N`（默认 `warmup + 1`）只用 `cudaProfilerStart/Stop` 精确框住单个稳态窗口，避免把预热和 CUDA Graph 捕获混入剖析文件。

统一通过 `autospire bench profile` 驱动（默认自动传入 `--dashboard-storage none` 并剥离远端存储环境变量，不会上传在线面板）：

```sh
# 1. Nsight Systems：抓取单轮稳态时间线（穿透展开 CUDA Graph 节点）并生成汇总
uv run --project . --locked autospire bench profile nsys .local/runs/profile/nsys-round \
  --range round --rounds 5 --warmup 3 --drain 1 --fixed-openings

# 2. Nsight Compute：对热点 kernel 做 Roofline、SM/内存吞吐、占用率与 Warp Stall 剖析
uv run --project . --locked autospire bench profile ncu .local/runs/profile/ncu-update \
  --range update --rounds 5 --warmup 3 --drain 1 --fixed-openings \
  --kernel-regex "triton|flash|gemm" --launch-count 40
```

产物中的 `nsys_summary.md` / `nsys_summary.json` 给出真实合并后的 GPU Busy %、NVTX 阶段耗时、Top 25 CUDA kernel 与 CUDA Runtime 同步停顿；`ncu_summary.md` / `ncu_summary.json` 汇总各热点 kernel 的 SM/DRAM/L2 吞吐、占用率、寄存器与主要 Warp Stall 原因。
