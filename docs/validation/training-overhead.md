# 训练热路径 overhead 消除验收

2026-10-22。规格：[training-overhead](../../.scratch/training-overhead/spec.md)。
基准生产源码为 `634a95d70379faa267d635033fcfb9266f4f86ba`，保留开始本任务前已有的
运行配置/内存观测改动，两侧共用同一 benchmark harness。本任务不提交无关配置和依赖改动。

## 实施结果

- 学习侧使用 NumberFeatures/DecimalFeatures，只携带实际消费的 values/status/quantity。
  精确 Codec.pack、ArrayDecimal 系数/符号/尺度和持久化缓存保持不变。共享 dtype pool
  同步精简，未将不消费列留在底层传输池中。模型导出的整数 values 仍为动态输入。
- 数值缺失掩码改用非原地 masked_fill；共享输入及非连续视图不受污染。
- Action 行装配直接生成最终桶宽，删除两个先按实际最大宽装配再 F.pad 的路径；
  保留行 padding 的轻量反向。对象引用按 Scene 批量 index_select，保留顺序及重复梯度累加。
- GDN 与 Norm 不再自动物化不可导工作区零梯度；output-only/state-only 的缺失 adjoint
  只为真正可导的输出补零。GDN 后向删除仅用于形状的 decay 参数，并以新 custom-op
  名称隔离 AOT ABI。没有更改核心 WY 算法或权重格式。
- Scene 关系 bias 只对局部新建缓冲区原地填充，不复制整个稠密矩阵。
- 价值头批量计算后按轨迹拆分，保持四输出、轨迹内位置平均、再按有标签轨迹平均。

候选 CE 按桶归约未采用：当前公开 ActionScores 和评估指标仍消费全局稠密 logits，
只改损失计算不会消除目标矩阵，还会增加分组工作。没有新增 lazy/ragged 评分接口。
具体取舍见 [Action/value 记录](evidence/training-overhead-2026-10-22/action-value-decisions.md)。

## 局部证据及解释边界

- [GDN 自动求导元数据](evidence/training-overhead-2026-10-22/gdn-autograd-metadata.json)：
  B1/T4096/H8/D32 的五个反向 workspace 零张量请求从 20.03 MiB 降到 0；非 checkpoint
  保存项减少 4 MiB。checkpoint 外层仍需保存 decay 用于重算，其保存量不变。
  这是 FakeTensor 元数据诊断，不是完整更新实测峰值。附[复现脚本](evidence/training-overhead-2026-10-22/gdn-autograd-probe.py)。
- [关系 bias](evidence/training-overhead-2026-10-22/bias.json)：CPU B2/H2/L1024 的前向
  正分配流量减少 16 MiB，等于一份 bias；不是峰值。完整 Scene 的输出和全部梯度
  在 checkpoint 开/关下均与旧实现精确相等。附[复现源码](evidence/training-overhead-2026-10-22/bias-probe.py.txt)。
- [价值头](evidence/training-overhead-2026-10-22/action-value-cpu.json)：CPU、2 线程、
  8 个不同长度、4 次预热、20 组成对交错测量，前后向中位数 7.758 → 5.548 ms，
  loss 差为 0，最大输入/参数梯度差 1.49e-8。这不是完整更新的 GPU 加速结论。
- 数值精简、mask、padding 的前置归因见[训练内存调查](training-memory.md)；
  原始形状重放不用于声称当前完整训练的独占节省量。

## 审查

Standards 与 Spec 两个独立审查轴完成。Standards 发现模型导出中遗漏的旧数值类型消费者；
既有“磁盘重载后改变字段”测试复现失败，修复后 6 项导出测试通过，审查复核关闭。
最终两个轴均无未解决发现。测试证明局部数学契约，性能由真实更新对照决定。

## 完整更新对照

M4 Pro／24 GiB，PyTorch 2.14.1、TileLang 0.1.15，固定 GDN2/BF16、checkpoint 开启、
prefer Metal、4 CPU 线程，同一已准备数据和 seed=42。计划序列为 0、0、0、1、2，
保持真实 optimizer/scheduler 更新；新进程分别运行基线和组合。计时包括加载，阶段边界同步，
不含 profiler。配置、数据身份、环境、源码 SHA 和样本身份均在原始 JSON 中。

| 更新 | 基线耗时（秒） | 组合耗时（秒） | 基线结束 footprint（GiB） | 组合结束 footprint（GiB） |
| --- | ---: | ---: | ---: | ---: |
| 首次计划 0 | 81.68 | 75.75 | 6.83 | 5.74 |
| 重复计划 0 | 57.18 | 56.97 | 6.98 | 5.17 |
| 重复计划 0 | 57.43 | 57.55 | 6.76 | 5.59 |
| 新计划 1 | 76.93 | 70.36 | 10.49 | 9.10 |
| 新计划 2 | 72.84 | 67.49 | 11.26 | 9.20 |

总耗时 **346.05 → 328.12 秒（减少 5.18%）**；热更新中位数 57.30 → 57.26 秒，
基本持平，收益主要在新形状进入时。第五次更新结束 footprint 减少 **2.06 GiB／18.31%**。
这些是有限窗口的结束内存，不是全程峰值，也不证明任意形状序列长期内存有界。

[基线](evidence/training-overhead-2026-10-22/baseline.json)、
[组合](evidence/training-overhead-2026-10-22/candidate.json)、
[数值与资源比较](evidence/training-overhead-2026-10-22/comparison.json)。
首更新动作/价值 loss 完全一致；五次更新的监督计数均一致，总 loss 最大绝对差 1.40e-4。
五步后的参数全局相对 L2 差 0.0807%，梯度差 0.4283%，最大参数绝对差 0.01045。
批量化和重复索引累加改变了低精度运算的分组，不能将此实现称为逐位等价；
局部参考检查与短程 loss 证据不代替长期训练质量评估。

第五次更新的 MPS 活跃张量约 63.26 → 62.38 MiB，驱动分配约 5.02 → 4.97 GiB。
因此 footprint 的主要改善不能解释成同量张量容量节省，也不能把驱动、RSS 和 footprint 相加。

独立首更新复测为 **76.87 → 71.90 秒**，结束 footprint **6.64 → 5.37 GiB**。
两次首更新耗时中位数为 79.27 → 73.82 秒（减少 6.87%）；范围分别为
76.87–81.68／71.90–75.75 秒。同形状热运行没有明确加速，不能将首更新收益外推到所有批次。
复测的首步 loss 完全一致，参数全局相对 L2 差 0.00201%，梯度差 0.00787%；
最大参数绝对差 4.21e-4，最大梯度绝对差 2.87e-5。两侧源码 SHA 均与各自五步运行一致。
原始记录：[基线复测](evidence/training-overhead-2026-10-22/baseline-repeat.json)、
[组合复测](evidence/training-overhead-2026-10-22/candidate-repeat.json)、
[首步数值比较](evidence/training-overhead-2026-10-22/comparison-first.json)。

## 验证结果

- 数值协议、数组/Prepared 输入、共享传输池及字段/vmap 路径：320 passed、2 skipped。
- Action/value/padding 定向 CPU：91 passed；另补的 4 个训练模式价值梯度比较通过。
- 旧/新 Scene 完整输出及全部梯度，checkpoint 开/关：精确相等。
- GDN 定向 CPU：87 passed、72 skipped；MPS partial-loss、fullgraph、Norm checkpoint
  及 fake 元数据组合：31 passed。详见 [GDN 验证](evidence/training-overhead-2026-10-22/gdn-validation.json)。
- MPS Action/padding/共享池传输：9 passed、68 deselected。命令为
  `uv run --project . --no-sync pytest -q tests/policy/test_batched_complete_actions.py tests/policy/test_tensor_batching.py tests/encoding/test_batch_transfer.py -k mps`。
- 模型导出：6 passed；遗留整数消费者已用既有字段变动测试先复现失败再修复。
- 本次 15 个源码/基准/新增测试文件 strict mypy 通过，所有修改的 Python 文件 Ruff 通过。
- [全量 CPU 测试](evidence/training-overhead-2026-10-22/full-cpu-tests.txt)：
  **2931 passed、725 skipped、2 failed**。两项失败为示例 YAML 的 trace_loops=4／trace_layers=2
  与测试期待的 2／4 冲突；[改动前源码复测](evidence/training-overhead-2026-10-22/baseline-config-failures.txt)
  得到同样失败。本任务未调整用户配置或无关测试期望。

首次全量尝试在沙箱中遇到本地 HTTP bind／spawn 权限错误及 worker 等待，已中断；
随后在允许本地服务和子进程的环境重跑。CPU 全量启动使用以下包装，保持 PyTorch
可用性函数的缓存接口，仅选择 CPU 测试；GPU 数学正确性由上述定向 MPS 检查独立覆盖。
这不是全量 GPU suite，也未运行完整 epoch。

```sh
UV_CACHE_DIR=/tmp/autospire-uv-cache uv run --project . --no-sync python -c \
  "import functools, torch, pytest; torch.backends.mps.is_available = functools.lru_cache()(lambda: False); raise SystemExit(pytest.main(['-q']))"
```

## 复现与限制

从仓库根运行，使用已有数据，不重建回放。先将基准提交的 `src` 用 git archive 解到
独立临时目录；实际归档基线还覆盖了开始本任务前已有的 CLI/train 和
training analysis/config/trainer/runtime 模块，以便两侧共用运行配置及观测实现。
这些公共模块没有本次 overhead 改动；源码与 harness SHA 已记录在每份 JSON。

```sh
UV_CACHE_DIR=/tmp/autospire-uv-cache PYTORCH_MPS_PREFER_METAL=1 PYTHONPATH=src \
  uv run --project . --no-sync python scripts/benchmarks/training_performance.py \
  --config docs/validation/evidence/training-overhead-2026-10-22/config.yaml \
  --sequence 0,0,0,1,2 --max-footprint-gib 20 \
  --output /tmp/candidate.json --save-state /tmp/autospire-overhead-candidate-state.pt
```

基线仅将 PYTHONPATH 切换到归档目录的 src，使用同一 harness；独立首更新复测将
sequence 改为 0。若比较数值，分别保存对应 baseline/candidate 的 state 文件，
用[比较源码](evidence/training-overhead-2026-10-22/compare.py.txt)计算；`--first-update`
选择复测 JSON 和 first-state 文件。参数/梯度原始文件用于核对后清理，不作为测试依赖。

基准固定 prefer Metal，最初误用不含此设置的旧配置所启动的一次尝试已中止，
不纳入结果。进程冷启动不代表清空磁盘上的 TileLang 缓存。没有通过减少轨迹、改变
精度、缩减模型或调整分片获得本次收益，也没有把剩余 footprint 全部归因于单一缓存。
