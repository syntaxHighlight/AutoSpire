# 06: 评估指标批量归约

**What to build:** 现有评估入口批量计算准确率和交叉熵，再读取必要的统计量；每个场景只做一次所需适配，减少逐标量设备同步。该改动独立于新动作结构及磁盘缓存，现有数据即可验证。

**Blocked by:** None (can start immediately)。

**Status:** ready-for-agent

## 验收标准

- [x] 在设备上批量计算选择正确性与交叉熵，统一读取必要统计，不按每个选择分别取回标量。
- [x] 现有输入的场景类型每个观察仅求取一次；后续预处理元数据可复用同一语义，不为本任务引入新的缓存要求。
- [x] loss、有效选择数、有效动作数、分场景统计及完整动作准确率与参考评估一致，覆盖全确定动作和终局。
- [x] 保持验证覆盖、频率、示范历史和自由解码行为，不将该任务变成减少验证样本或改变评估定义。
- [x] 通过现有评估入口验证；对不同轨迹长度与候选数量分组保持一致，不断言私有 helper 布局。
- [x] 记录同步行为及可用设备上的适度测量，正确性测试不设置固定加速倍数；记录结果与完成日期。

## Comments

2026-10-18：用户确认发布。可与任务 01 同时启动；修改共享评估区域时须协调。尚未实施。

2026-10-18：实现完成。`training.trainer.evaluate` 按轨迹在设备上批量计算分叉行的交叉熵与正确性，以场景归约后将这些统计和总 loss 合并为一次 CPU 读取。场景类型在评估统计中每个观察适配一次，确定动作计完整动作但不进入有效监督分母，终局不计动作。自由解码和示范历史处理保持原入口。接口接受 Iterable，为按需验证保留逐轨迹释放边界。

验证：先以原逐标量评估为差分参考，覆盖 card_select、bundle_select、map_select、全确定动作和终局，轨迹长度倍率 1/3，缓存/非缓存解码；公共入口指标在浮点容差内一致。资源测试 RED 阶段两入口均 36 次 `aten::_local_scalar_dense`，批量实现后减少。`.venv/bin/pytest tests/training/test_evaluation_metrics.py tests/training/test_scene_trace.py -q`：13 passed；`.venv/bin/mypy src/training/trainer.py tests/training/test_evaluation_metrics.py` 和对应 Ruff 检查通过。

适度 CPU 测量（PyTorch 2.14.1，2 threads，16 维、单层 Scene/Trace，3 个 card_select、1 个确定动作、终局；预热各一次，计时 5 次取中位数，profiler 独立运行）：逐标量参考 23.278 ms，批量入口 24.053 ms；完整评估的标量读取 36 → 8，剩余读取来自自由解码等既有路径；两入口 loss 均 4.520186424255371，有效动作数均 3。该小 CPU fixture 未显示提速，且批量计时有一次 140.817 ms 离群，不外推端到端收益。模型监督本身一次交叉熵保持不变；指标从逐行 log_softmax 改为一次批量交叉熵。沙箱内 `mps_built=True`、`mps_available=False`，未测 MPS；真实轨迹和 MPS 资源验收由任务 07 记录。

整合补查：初版只保证统计阶段每观察适配一次，仍与 `encode` 重复。现由 `TraceMemory.scene_types` 复用编码阶段已有场景类型，标准入口端到端每观察只适配一次；字段默认 `None` 保留手工构造旧内存的兼容回退。不改变磁盘、权重或检查点格式。评估与场景缓存定向回归 20 passed，两个改动源文件 mypy、ruff 通过。
