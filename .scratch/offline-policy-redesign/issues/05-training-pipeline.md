# 05 — 共享主干单入口分阶段训练

## What to build

依据 [规格](../spec.md)。连接共享主干Flow/Q/V，统一参数更新；行为预训练→价值头预热→联合训练，单配置与入口、身份验证、目标EMA、阶段checkpoint、续训、监控与最终导出/评估命令。保留已有训练路径。由后续实施者负责训练/配置/CLI集成。

实施必须遵守 implement-spec 与 tdd 技能；用户已确认 PolicySession 完整动作链路与转移／Q/V 数值契约测试边界，无需再次询问。只运行有界测试／冒烟，正式训练由用户启动。

## Blocked by

02 — 认证转移与训练数据资格；03 — 离散 Flow 模型与完整动作会话；04 — 双 Q、IQL 目标与完整路径 EMA

## Status

ready-for-agent

## 验收标准

- [x] 三阶段小模型冒烟、续训等价、资格mask、生产配置解析与dry-run通过；给出正式运行命令，不能启动正式训练。
- [x] 定向验证通过，记录结果及完成日期。

## Comments

2026-10-27：从总任务 01 拆分；状态不代表依赖解除或已经完成。

2026-10-27 完成：新增 `training.flow_iql` 独立 workflow，`cli.train` 根据
`training.workflow=flow-iql` 分支；旧模仿训练路径与配置导出保持原行为。
`FlowIQLModel` wrapper 持有一套共享 policy 与双 Q，部署仅导出标准可加载 policy，
不把 wrapper Q 权重混入 `SceneTracePolicy.from_pretrained` 的格式。
统一优化器所有权，Muon/AdamW 参数组不重叠；Flow/Q 输出读出归入 AdamW。

固定生产计划为 BC 4 epoch、冻结主干的 MC 1 epoch、联合 Flow/IQL 4 epoch。
按认证资格分别归约 BC/MC/TD，MC 轨迹等权；同次更新先完成并释放无梯度目标前向，
再复用一次在线 Scene/Trace 特征，后继 V 对齐同次决策表示并停止梯度。
目标覆盖全部共享历史路径、独立当前动作编码器及双 Q，不保留 Flow/V 读出，
工厂与 runtime 独立初始化，成功统一更新后推进一次 EMA。
缺失后继包括未证明为决策的 `final_after` 均不作为 V 输入；无 TD 资格仍参与行为训练，权重 1。

新 `shared-flow-iql-training-v1` checkpoint 保存来源/sidecar/schema/配置/划分身份、
阶段/epoch/更新组位置、在线/目标权重、优化器、scheduler、CPU/Python/设备/Flow RNG。
阶段转换与完整更新边界可恢复；已完成 checkpoint 直接返回，不重启引擎或阶段；
评估中断只续其冻结种子 journal。按配置保留全局 epoch 快照。
每阶段结束计算开发集未加权 endpoint loss、Q/V 尺度与有效 TD 残差；固定私有 CPU RNG
自由生成最多 `evaluation.offline_action_limit=64` 个完整动作，报告匹配、fallback、实际计数及
scene/动作长度/source reload 分项。条件为示范历史，不称为自主游戏质量指标。
训练分组统计先缓存 min-Q，再按分组索引归约，避免逐决策重复完整向量计算。

`--dry-run` 在数组加载前只读 finalized SQL 元数据，不生成转换索引或模型。
缺 sidecar 时明确报告 `needs_transition_preparation=true`、待执行阶段与未知 TD/MC 计数；
正常入口自动认证导出缺失 sidecar，已有但身份不匹配则报错，不覆盖。
`--smoke` 限制最多 2 条训练轨迹、每阶段 1 个更新，输出隔离到 `output/smoke`，不运行原生评估。

验证：新增 workflow 8 passed、1 skipped（MPS 不可见）；与配置/override/head/runtime/checkpoint
相关检查合计 196 passed、1 skipped；旧训练 workflow/value 132 passed。
7 个修改/新增 Python 文件严格 mypy 与 ruff 通过。真实生产只读 dry-run 约 6 秒，
保留既定 4324 train / 227 dev，报告未准备 sidecar 和未知资格计数，没有启动认证导出或训练。
CPU 三阶段 5 次更新、联合阶段中断恢复的在线/EMA 权重及 CPU/Flow RNG 逐项完全一致；
覆盖未知尾部资格、完成后恢复、sidecar 变化拒绝、固定开发 RNG、无数组 blob 的 CLI dry-run。
已提供启用 scene/action_encoder/query_head 编译的 tiny GDN2 MPS BF16 三阶段+恢复测试，
由集成验收执行：`pytest tests/training/test_flow_iql_workflow.py::test_mps_bf16_three_stage_smoke_and_resume -q`。
本轮未运行全量认证导出、正式训练或 50 局原生质量评估；全训练峰值内存/吞吐仍待实际验证。

统一命令（从项目根执行；正式命令只交接，不在本轮执行）：

```sh
PYTHONPATH=src uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --dry-run
PYTHONPATH=src uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --smoke
PYTHONPATH=src uv run --project . python -m cli.train --config configs/train/flow-iql.yaml
PYTHONPATH=src uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --resume latest
PYTHONPATH=src uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --evaluate
```

正式入口默认训练结束后自动运行新的 A0 每角色 10 局评估；`--evaluate` 可单独恢复/重读该套评估。
冒烟若尚无 sidecar，也会先执行正常认证准备；dry-run 不做该准备。

2026-10-27 集成修复：`bab3e34`／`fc27946`。预检与正式加载共用完整元数据身份校验；
MC 分母改为 CPU FP64 归约以兼容 MPS。真实 compiled GDN2 BF16 三阶段及恢复通过
（14.30 秒），CPU 逐位等价；MPS RNG／计数严格相同、参数按明确 BF16 容差验收。
详细数值与双轴复核见 [审查记录](../review.md)。

有界资源复核入口：用 `/usr/bin/time -l env PYTHONPATH=src uv run --project . pytest
tests/training/test_flow_iql_workflow.py::test_mps_bf16_three_stage_smoke_and_resume -q -s`
记录整个 compiled tiny GDN2 测试的用时与进程 max RSS。该测试共 6 个实际训练更新
（基准 3、中断运行 2、恢复 1），包含首次编译、保存和恢复，不是生产稳定更新吞吐。
如需 MPS allocator 观测，可把此测试函数作为 callback 传入既有
`training.resource_measurement.measure_memory(..., device='mps', interval_ms=10)`，
在临时目录中调用测试并明确报告采样范围为整个 6 更新测试；其默认
`diagnostic_updates=1` 应按该范围覆盖为 6。allocated/driver 采样最大值是峰值下界，不能相加。
