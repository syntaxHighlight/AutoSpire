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


## 2026-10-21：MPS 验证修复与吞吐优化

用户首轮训练完成83次更新后在独立验证崩溃，耗时约12小时。真实 MPS 红测确认：autocast 允许 Scene 残差摘要保持 FP32，原 Trace cache 校验错误地强制 BF16；现同时接受主权重精度及当前 autocast 精度，缓存签名与非法精度拒绝保持有效。真实 CPU/MPS FP32/BF16 的 cached/eager 动作和 evaluate 报告一致。

吞吐改动：Scene 注意力批预算从262144提高到4194304单元（仍受8192实体槽位限制）；字段按源设备/dtype池化传输；主训练预读一个优化器更新的CPU输入和独立监督分母，每微批次只联合反传一次，结束后释放输入和GPU图。通用Iterable保留流式归约。BF16/FP32、强制动作、缺标签、价值权重0/1/2.5、AOT编译及中断恢复均有回归覆盖。

同权重、相同两条完整真实轨迹（242位置）交替测量：热态旧实现2.714/2.720秒，新实现0.944/0.875秒，均值约2.99倍；BF16全参数梯度相对误差0.00497，损失差约4e-5。默认YAML首个真实Muon更新（32轨迹、7微批次、19662位置）实测140.66秒，进程峰值RSS7.07GB；用户旧运行相同首个计划更新日志为613.57秒，约4.36倍，但属于跨运行观测，不当作严格消融。最长训练轨迹2966位置一次AdamW联合更新33.62秒，峰值RSS5.40GB。未截断历史，未重跑完整epoch，未测得GPU持续满载或所有批次的内存上界。

主训练默认随Trackio启动本地非阻塞看板127.0.0.1:7860，退出仅关闭自己启动的服务；`--no-live-dashboard`关闭自动启动。真实本地服务起停验证通过，不打开浏览器、不上传远程。

用户允许丢弃旧结果后，已清理失败训练的检查点、旧第0步实验和运行状态，保留预处理数据、共享Trackio历史库及必要性能证据。直接重新运行默认命令，无需`--resume`：

```sh
PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.9 \
uv run --project . python -m cli.train --config configs/train/scene-trace.yaml
```

必要JSON测量与复现脚本保存在`.local/training/complete-action-policy/performance-fix-2026-10-21/`。本轮静态检查：相关Ruff通过，mypy41源文件通过；独立复核未发现P0–P2。

最终全量回归：2525 passed、617 skipped；仅1项已有失败，仍为用户原先删除`configs/replays/process-reuse.yaml`引起的replay CLI测试。MPS验证错误、字段传输和联合训练相关回归均通过。
