# 性能剖析

从仓库根目录运行。在线阶段以 `events.jsonl` 中的 `rloo_round_committed` 和轮次 `metrics.json` 对齐采集、准备、更新、检查点和批宽，参见[训练指南](training-guide.md)。

## 在已有 L4 或 G4 上对照 V5 模型规模

本机装好训练依赖并构建 Rust 模拟器后可用 `--dry-run` 核对参数量和计划，无需 CUDA。远端只用已有的 Colab 会话，成功、失败和中断均不调用释放命令。`--session` 通过 [Colab 启动器](colab.md) 在 VM 上拉取已推送的 Git 版本。下面的变量分别代表会话名和包含本次脚本及 V5 配置的提交。

```sh
uv run --project . --locked autospire bench scale l4-v5-01 --dry-run
uv run --no-default-groups autospire bench scale l4-v5-01 --session "$SESSION" --ref "$REV"
```

也可在准备好的 CUDA 主机直接运行 `PYTHON_GIL=0 .venv/bin/autospire bench scale l4-v5-01`。实验名不决定卡型。不同 GPU 的专家算子分块可能不同，每台机器独立测量基准 A 并比较相对吞吐。默认按下表顺序串行运行，每个阶段使用独立进程。

| 组 | Actor 层数 × 宽度 | 角色 / 共享 / 场景层数 | 对照目的 |
| --- | --- | --- | --- |
| A | 12 × 384 | 4 / 4 / 4 | 当前 V5 |
| B | 8 × 384 | 2 / 4 / 2 | 减少路由层 |
| C | 12 × 256 | 4 / 4 / 4 | 缩窄主干和专家 |
| D | 8 × 256 | 2 / 4 / 2 | 同时缩短和缩窄 |
| E | 12 × 384 | 0 / 12 / 0 | 与 A 保持单路激活参数相同，观察稠密 FFN 和专家路由的差异 |
| F | 8 × 512 | 2 / 4 / 2 | 检查较浅、较宽的矩阵形状 |

每头宽度 64，每层激活 FFN 宽度为主干的 3 倍。Critic 固定 4 层，宽度和头数随 Actor 变化。各组从头初始化，只比较性能，不据此判断策略质量。

1. 固定输入取六个角色的 A8 原生模拟开局，用固定随机动作生成决策。校验输入摘要后比较批宽 16、32、64、128 的 eager Actor、复用 Actor 上下文的 Critic 和联合正反向。每项预热 3 次，取 30 次 CUDA 事件耗时的中位数。联合损失使用动作 NLL 和合成 BCE 目标，不含优化器。注意默认批宽 16–128（约 768–6,144 行）低于真实在线 Learner 微批次规模，不会覆盖 SM89 共享 FFN 训练融合阈值（≥2,048 行）以外的大批区间，仅作架构相对对照，不直接替代在线实局吞吐。
2. 在线实局沿用 V5 的 192 组 × 2 局、并发 256 和批宽 64。固定训练种子，Defect 和 Regent 用 A10，其余 A9。显式关闭课程、评测、反事实分叉和 Critic 单独校准，保留学习率预热和 KL 早停。默认 8 轮，去掉开头 3 轮和末轮。使用 GPU 遥测和轻量诊断，采样与更新可能重叠。开局相同仍可走出不同轨迹，测量窗口内提前停止或少做更新的组不参加在线排名。
3. 另跑 A 和可比候选中在线吞吐最高的一组，单独采集 PyTorch 更新算子表和 CPU 线程堆栈。可用 `--skip-profile` 跳过，之后同名加 `--profiles torch nsys ncu` 补采。Nsight 工具须在 VM 上可用，NCU 还需硬件计数器权限。剖析数据不计入吞吐。

可先加 `--micro-only`，再去掉该选项同名续跑。只测部分架构可指定 `--cases A D E`。重新执行时须保持机器、代码、架构列表、批宽、重复次数和轮次设置一致。完整阶段直接复用，未完成的阶段从头运行。中断连接后先确认原进程是否仍在执行。

VM 上的结果保存在 `.local/runs/bench/scale/<名称>/`，查看 `summary.md` 和 `summary.json`。配置了 `--storage` 或 `AUTOSPIRE_STORAGE` 时，配置、各阶段摘要和报告同步到 `bench/scale/<名称>/`。检查点、原始轨迹和剖析大文件留在 VM。续跑依赖 VM 上的原目录，换机器请使用新名称。

## 同步在线训练吞吐

按轮汇总采集和更新耗时、真实终局数及提交的策略决策数。整体吞吐用提交决策数之和除以 `commit_interval_seconds` 之和。`autospire bench online` 在 `benchmark.json` 中提供整局验证统计、Actor 批宽和可见行复用情况。角色等额轮转，进阶按训练配置采样。短基准在测量窗口内不执行周期评估或升阶。基准跳过单独校准 Critic 的轮次，直接测量联合更新。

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

eager 的准备也计入设备执行线程时间。该线程运行时，驱动线程可能在取下一批、准备、等待或回收上一批。需要核对 GPU 执行时长时，使用下文的 Nsight 工具。

`graph_buckets` 按实际回放桶标识记录次数 `replays`、主干有效行 `valid_rows`、容量 `capacity_rows` 和填充率 `fill_fraction`。有效行包含场景摘要。普通执行和回退均不占用回放容量。启用静态图时，`resident_eager_batches` 统计回退批次。基准的 `graph_fill_fraction` 用所有测量桶的 `graph_valid_rows` 总量除以 `graph_capacity_rows` 总量，没有图回放时为 `null`。

[Actor 静态桶](../src/autospire/torch_model/static_buckets.py)按整个批次的主干总行数选择。批宽 4 至 48 的桶预留桶宽乘以 32 行，标识为 `4@128` 至 `48@1536`。单个场景可以超过 32 行。批次超出容量时继续尝试更大的桶，包括 `64@2048`、`64@3072`、`64` 和 `128`。后两者的主干容量分别为 4,096 和 8,192 行。原始实体、词项和动作的容量独立检查。

## Python 调用和线程

在无 `perf_event_open` 的容器环境（如 Colab）和自由线程 CPython 3.14t 下，推荐直接给 `autospire bench online` 传 `--cpu-profile`，对稳态第 `warmup + 1` 轮做 500 Hz 全线程堆栈采样（按 `capture` / `update` 与线程组归类），输出 `cpu_profile.md` 和 `cpu_profile.json`：

```sh
uv run --project . --locked autospire bench online .local/runs/profile/cpu --dashboard-storage none \
  --rounds 5 --warmup 3 --drain 1 --cpu-profile
```

如需临时录制 Python 函数级时间线，可通过 `--with viztracer` 按需运行 VizTracer（主仓库 `pyproject.toml` 不内置 `profiling` 依赖组）。比较函数时先按线程区分，避免叠加嵌套调用；环形缓冲满后只保留尾部事件：

```sh
mkdir -p .local/runs/profile
out="$(mktemp -d "$PWD/.local/runs/profile/python-XXXXXXXX")"
uv run --project . --locked --with viztracer viztracer \
  --tracer_entries 150000 --min_duration 15us \
  --ignore_c_function --ignore_multiprocess -o "$out/python.json" \
  -m pytest -- -q tests/autospire/test_config.py
uvx --from viztracer vizviewer "$out/python.json"
```

分析真实训练短跑时，可将采集目标替换为 `-- .venv/bin/autospire train <临时目录> --training <短跑配置>`。[VizTracer 并发文档](https://viztracer.readthedocs.io/en/latest/concurrency.html)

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

如需剖析显存峰值与碎片构成，可加 `--memory-snapshot` 在最后一次预热更新中录制 CUDA 分配历史，直接输出 `memory_snapshot.pickle`（可拖入 PyTorch Memory Viz 查看）及结构化摘要 `memory_summary.json`：

```sh
uv run --project . --locked autospire bench online .local/runs/profile/mem --dashboard-storage none \
  --rounds 5 --warmup 3 --drain 1 --profile-update --memory-snapshot
```

## Nsight Systems 与 Nsight Compute（CUDA）

`autospire bench online` 支持 `--nvtx`（或 `AUTOSPIRE_NVTX=1`）在 Actor、Learner、模型前向与优化器边界注入零常态开销的 NVTX 区间，并支持 `--cuda-profile-range {round,capture,update}` 配合 `--cuda-profile-round N`（默认 `warmup + 1`）只用 `cudaProfilerStart/Stop` 精确框住单个稳态窗口，避免把预热和 CUDA Graph 捕获混入剖析文件。

统一通过 `autospire bench profile` 驱动（默认自动传入 `--dashboard-storage none` 并剥离远端存储环境变量，不会上传在线面板）：

```sh
# 1. Nsight Systems：抓取单轮稳态时间线（穿透展开 CUDA Graph 节点）并生成汇总
uv run --project . --locked autospire bench profile nsys .local/runs/profile/nsys-round \
  --range round --rounds 5 --warmup 3 --drain 1

# 2. Nsight Compute：对热点 kernel 做 Roofline、SM/内存吞吐、占用率与 Warp Stall 剖析
uv run --project . --locked autospire bench profile ncu .local/runs/profile/ncu-update \
  --range update --rounds 5 --warmup 3 --drain 1 \
  --kernel-regex "triton|flash|gemm" --launch-count 40
```

产物中的 `nsys_summary.md` / `nsys_summary.json` 给出真实合并后的 GPU Busy %、NVTX 阶段耗时、Top 25 CUDA kernel 与 CUDA Runtime 同步停顿；`ncu_summary.md` / `ncu_summary.json` 汇总各热点 kernel 的 SM/DRAM/L2 吞吐、占用率、寄存器与主要 Warp Stall 原因。
