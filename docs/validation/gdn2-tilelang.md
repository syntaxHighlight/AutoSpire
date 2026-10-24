# GDN-2 TileLang 重构验收

日期：2026-10-21。替换 `c4bddcc` 的手写 Metal 算子，模型语义及默认 SDPA 保持不变。
对应任务 `.scratch/gdn2-trace/issues/02-tilelang-wy.md`。

## 依赖与算法

- TileLang 固定为 0.1.15，使用官方 macOS arm64 wheel；通过 `uv sync --extra gdn2`
  安装。其 Metal torch adapter 使用 `torch.mps.compile_shader`，直接接收 MPS 张量。
- 该版本需要 `z3-solver<4.16`，锁文件从 4.16 调整到 4.15.4。约束求解定向回归
  `tests/replay/compilation/test_crystal.py`：25 passed；完整回归结果见下。
- 核心采用因果 WY／三角分块、FP32 GEMM、保存块中间量与解析反向。原先逐位置前缀
  重放被移除；不使用浮点原子加汇总梯度。FP32/BF16 输入的核心计算和状态均为 FP32。
- 参数量、模型层数、循环、宽度、完整动作监督与已保存权重格式没有变化。
- 三角逆使用逐列前向代入。初期矩阵幂倍增方案在未归一化压力输入上产生
  约 0.10 的逆矩阵绝对误差，导致输出约 0.71、梯度约 9.5 的误差，已经移除。
  该回归不是正常 FP32 换序差异。
- 输入的 dtype 转换、padding 和布局变换合为 TileLang packing；反向不再计算
  用不到的前向 value 变换。Dk 补齐后大于 128 时按块调度 GPU GEMM，避免共享
  内存超限，不回传 CPU；这一路径调用次数随块数增长。
- 为适配 0.1.15 Metal adapter 的 buffer 排序行为，参数按位置前缀排序并检查
  PrimFunc 元数据；GEMM 的共享内存交换显式同步。更新自定义算子名称，避免旧
  AOT 缓存复用不同的保存状态 ABI。

算法依据为
[NVlabs 固定 GDN-2 源码](https://github.com/NVlabs/GatedDeltaNet-2/blob/e3580edec6b12d788572cbda3a7b326451df5ed1/lit_gpt/gdn2_ops/chunk_gdn2.py)，
保留原适用许可证。编译与执行依据为
[TileLang v0.1.15 Metal adapter](https://github.com/tile-ai/tilelang/blob/v0.1.15/tilelang/jit/adapter/torch/metal.py)。
参考了 [FlashQLA](https://github.com/QwenLM/FlashQLA) 的分块和融合方向，但它实现的是 GDN，
本项目没有把其单门公式当作 GDN-2，也没有直接复制其 CUDA 硬件路径。

## 验证

- M4 Pro、macOS 27.0.1、PyTorch 2.14.1、TileLang 0.1.15；未启用 MPS CPU fallback。
- 公共算子：26 passed、1 strict xfail。覆盖完整状态梯度、FP32/BF16、长序列、
  padding／尾块、chunk64/128、Dk257、重复调用、compiled 非连续输入和 checkpoint。
- `PYTHONPATH=src uv run --project . --extra gdn2 pytest -q`：
  **2671 passed、617 skipped、1 xfailed**（217.82 秒）。跳过用例需要其他本地
  环境／引擎条件，不能作为执行通过；压力 xfail 单独见下。
- 变更核心、基准脚本和算子测试共 6 个文件严格 mypy 通过，Ruff 通过。
- wheel 构建通过；检查包含三个新／更新的 GDN-2 Python 模块和可选依赖元数据，
  不再包含已移除的旧 Metal shader。
- 独立 Standards／Spec 审查均无未解决代码发现。审查过程中修复了大 key 的共享
  内存上限与非连续输入的 fake 输出布局问题；审查不替代数值及性能证据。

## 数值诊断

FP32 与 FP32 为主要行为对照，CPU FP64 仅辅助误差定位，不进入生产训练或性能基准。
独立 CPU 诊断同时比较逐步递归和 chunk 1/8/32 的三角参考，区分计算次序差异与
实际内核错误。固定 FP32 输入、seed 2261、T1024、Dk3/Dv5：CPU FP32 递归自身
对 FP64 递归有 7 个梯度元素超过 `rtol=1e-4, atol=1e-5`，最大绝对误差约
4.95e-4。CPU FP32 chunk32 对 FP32 递归的九项输出及梯度中，最大 relative L2
为 1.764e-6。见 [CPU 换序证据](evidence/gdn2-tilelang-2026-10-21/cpu-reference-ordering.json)。

[最终 Metal 数值报告](evidence/gdn2-tilelang-2026-10-21/numerics.json) 的 14 个归一化／
门边界用例对 FP32 与 FP64 参考均无超限，包含 FP32/BF16、非对齐形状和 T4096。
剩余未归一化压力用例对 FP32 的结果如下（最大梯度绝对误差出现在 k）：

| 项目 | 最大绝对误差 | relative L2 | 逐元素超限数 |
| --- | ---: | ---: | ---: |
| 输出 | 9.77e-4 | 1.09e-6 | 2 |
| 最终状态 | 4.05e-6 | 1.15e-6 | 0 |
| k 梯度 | 1.83e-3 | 1.42e-6 | 9 |
| 衰减梯度 | 9.16e-4 | 1.77e-6 | 47 |
| 擦除门梯度 | 1.75e-3 | 1.41e-6 | 10 |

另有 1 个 q 梯度超限，总数 69；对 FP64 总数 62。归一化层路径的结果不能
外推到这类未归一化输入，重构也没有实现所有合法输入的统一逐元素容差保证。
旧手写版本在相同 FP32 压力用例中为 11 个超限、最大误差约 1.28e-3，
见[旧数值报告](evidence/gdn2-2026-10-21/numerics.json)。新实现该样本的逐元素表现
更差，不能把算法重构概括为精度提升；当前结论仅是归一化代表输入通过、严重
回归已消除，并公开保留压力边界。

严格逐元素压力诊断仍保留为 xfail，不计入通过数。另加 `relative L2 <= 1e-5`
的固定输入回归检查，阻止初期约 5e-3 的重大漂移被 xfail 掩盖；这一检查不替代
原逐元素容差，不证明训练质量无影响。极端负衰减的前缀和仍可能溢出，不能宣称
对任意有限输入都稳定。

CPU 诊断复现：

```sh
PYTHONPATH=src uv run --project . --extra gdn2 python scripts/benchmarks/gdn2_numerics.py \
  --reference-ordering --output /tmp/gdn2-cpu-ordering.json
```

## 性能

**按用户要求暂停，正式性能验收留待机器条件合适时执行。** 已完成的算子计时仅是
临时观察，不作为可靠加速结论。完整 FP32 模型计时已中断，未得到完整结果；
因此不声称达到端到端性能目标，默认仍为 SDPA。

临时原始记录保留供审计：[旧 B1](evidence/gdn2-tilelang-2026-10-21/old-operator-b1.json)、
[新 B1](evidence/gdn2-tilelang-2026-10-21/tilelang-operator-b1.json)、
[旧 B8](evidence/gdn2-tilelang-2026-10-21/old-operator-b8.json)、
[新 B8](evidence/gdn2-tilelang-2026-10-21/tilelang-operator-b8.json)。
这些运行串行使用 GPU，但未控制其他系统负载，用户认为当前条件不可靠。

以下命令在仓库根目录执行，默认每组预热 10 次、测量 10 次、共 3 组交错运行。
内存采样在单独的额外更新中执行，不进入计时样本；采样最大值只是峰值下界。
FP64 不参与任何性能测试。

```sh
uv sync --extra gdn2
PYTHONPATH=src uv run --project . --extra gdn2 python scripts/benchmarks/gdn2.py \
  --mode operator --precision fp32 --batch-size 1 --length 1024 \
  --output /tmp/gdn2-tilelang-operator-b1.json
PYTHONPATH=src uv run --project . --extra gdn2 python scripts/benchmarks/gdn2.py \
  --mode operator --precision fp32 --batch-size 8 --length 1024 \
  --output /tmp/gdn2-tilelang-operator-b8.json
PYTHONPATH=src uv run --project . --extra gdn2 python scripts/benchmarks/gdn2.py \
  --mode model --precision fp32 --data .local/data/replay-traces-all \
  --output /tmp/gdn2-tilelang-model-fp32.json
```

模型命令比较 GDN-2 与 SDPA 的完整更新，包含编码、loss、反向、梯度裁剪和
AdamW，使用完整真实轨迹与 activation checkpoint。数据目录需存在且验证通过；
可以替换 `--data`，但对比双方必须使用同一目录。输出包含数据绑定、有效完整动作数、
模型参数量、冷调用、各次计时及内存采样限制。

需要复测旧手写内核时，在同一环境中提取固定版本，不切换或改动当前工作树：

```sh
baseline_dir=$(mktemp -d /tmp/autospire-gdn2-baseline.XXXXXX)
git archive c4bddcc1a8032178b0807531222127728a570edf \
  src scripts/benchmarks/gdn2.py | tar -x -C "$baseline_dir"
PYTHONPATH="$baseline_dir/src" uv run --project . --extra gdn2 python \
  "$baseline_dir/scripts/benchmarks/gdn2.py" --mode operator --precision fp32 \
  --batch-size 1 --length 1024 --output /tmp/gdn2-old-operator-b1.json
```

旧版与新版都可将 `--batch-size` 改为 8，另存输出文件。串行执行，比较相同输入
哈希和精度的报告；若系统负载或参考耗时明显漂移，不据此宣布加速。

## 运行时工作量尺寸与编译复用（2026-10-24）

WY 内核的编译缓存键移除 batch、batch×heads、heads×chunk 数、chunk 数和
sequence 容量。它们改为 TileLang 动态符号，从本次输入／输出工作区形状绑定；
C、K、V 物理 tile 和矩阵转置方向仍按静态参数优化。原有分桶、padding、
custom-op 工作区 ABI 与 Torch compile 输入形状保留。

项目内 `encoding.tilelang_metal` 适配固定 TileLang 0.1.15 的 Metal ABI，
不修改安装目录，也不增加依赖补丁步骤。它通过 TileLang lowering 取得生成的
Metal 源码和设备参数元数据，按设备参数顺序重排 buffer，并将整型符号按生成
代码的每项八字节常量槽合并传入。启动 grid 每次根据实际 tensor.shape 计算。
符号绑定和 grid 表达式在编译时生成 Python callable，运行时不遍历 TIR、不读取
GPU 张量内容、不分配尺寸张量。调用方继续提供全部输出和工作区 tensor。
该适配器目前限定一个设备 kernel、由 tensor 独立轴绑定的整型动态尺寸；
不承担任意多 kernel PrimFunc 或显式标量接口的通用适配。

真实 MPS 验证：

- 最小动态内核以故意反序的 buffer 名测试参数重排，并在同一 shader 下改变两个
  动态轴、尾块和零 grid，验证 packed scalar 常量与动态启动范围。
- Dense 的 `(batch,time,heads)` 为 `(1,5,1)`、`(2,33,2)`、`(1,65,3)`。
  Packed 的 `(heads,chunk容量,sequence容量)` 为 `(1,2,1)`、`(2,4,4)`、
  `(3,6,2)`、`(1,6,4)`，包括空段和容量尾部。两类测试均覆盖 FP32/BF16，
  对独立 CPU 参考验证输出、最终状态与全部七个输入梯度。
- 上述 `C=K=V=16` 的每类完整前后向首组各需 **12 个**静态内核变体；随后各形状
  的逐工厂 cache miss 均不增加。此数目对应该测试 tile 配置，其他 C/K/V 组合
  仍可能需要更多静态矩阵变体；工作量维变化不再新增变体。
- `test_gdn2_metal.py`、`test_gdn2_buckets.py`、`test_tilelang_metal.py`、
  `test_packed_trace.py` 原定向组为 **124 passed、1 existing xfailed**（21.60 秒）；
  新增多工作量真实缓存／梯度四例为 **4 passed**（5.87 秒）。既有组包含非连续输入、
  checkpoint、部分输出损失、空段、C64/128 和大 key 存储路径。
- 共用适配器的数值编码前向／反向也移除 rows 特化，既有 workspace 分桶保留。
  数值编码及批量路径 **21 passed**（4.77 秒），覆盖连续／离散值和 FP32/BF16；
  八组静态／动态直接对照的输出、参数梯度和 quantity 梯度最大绝对差均为 0。
- 核心三个文件与两个改动测试文件严格 mypy、Ruff 通过。

本轮验收针对编译复用与数值正确性，没有启动训练或做吞吐基准；不能据此宣称
训练震荡全部消失或端到端吞吐提升。现有未归一化压力输入的 strict xfail 保留，
数值边界与上文一致。该 Metal 路径仍是进程内编译复用，未新增磁盘 AOT 缓存。
