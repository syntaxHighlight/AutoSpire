# 验证与训练交接（2026-10-20）

完整动作策略、地图更新、四输出价值头、BF16、激活检查点和可选查询头 compile 已实现。四输出同标签监督，报告 sigmoid 概率均值及总体方差；方差仅作为欠训练的启发式信号，不能保证反映覆盖程度。

最终真实数据词表模型：6,535,808 个参数，循环展开逻辑计数 10,095,744。2957 条轨迹按独立来源划分为训练 2099 / 验证 858；另有 2 条失败轨迹排除。复用预处理数据，未重跑全量回放。

最终长轨迹联合更新：1617 个决策、3234 个 Trace 位置，不截断历史；BF16、激活检查点及查询头 compile 开启，237.723 秒（包含冷编译），进程峰值 RSS 7,534,346,240 字节，最终 MPS driver 分配 6,202,114,048 字节。实际吞吐 6.80 决策/秒。环境为现有稳定版 torch 2.14.1，无需 nightly。不同优化共同改变，不能把全部提升归因于 compile。

最终原生引擎短链通过：3 次出牌、结束回合、嵌套有序选 3 张牌，每次历史恰增加 2。最终四输出模型 10 次小规模联合拟合完成；只证明可拟合与执行连通，不证明泛化、胜率或完整 epoch 结果。详细本地证据位于 `.local/training/complete-action-policy/{smoke-and-fit,resource-measurement,compile-probe}.json`。

全量测试：2497 passed、616 skipped；2 个失败中，训练目录断言已修复且对应文件 29 项通过；剩余失败为已有删除 `configs/replays/process-reuse.yaml` 导致的 replay 测试，未恢复用户已删除配置。相关 Ruff 通过，policy/encoding/training 的 mypy 39 文件通过。全项目 mypy 仍有原有 115 个错误（12 文件）。独立规范与规格审查的问题均已针对性修复。

用户明确接手完整训练。代理启动的 epoch 已停止，当前检查点为第 0 步，未完成更新，首轮训练及其独立验证指标尚未完成。保留旧实验和预处理数据；无旧权重迁移。

从项目根启动：

```sh
PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.9 \
uv run --project . python -m cli.train --config configs/train/scene-trace.yaml --no-trackio
```

默认输出 `.local/training/complete-action-policy`；可追加 `--compile-query-head` 开启已测的查询头优化。相同配置的训练输出目录存在完整检查点后，追加 `--resume` 恢复。代理留下的第 0 步检查点在 `epoch-1` 子目录，恢复时显式传入 `--output .local/training/complete-action-policy/epoch-1 --no-eval-enabled --resume`，以匹配该运行设置。
