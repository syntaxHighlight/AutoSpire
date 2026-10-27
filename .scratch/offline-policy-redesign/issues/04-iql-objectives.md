# 04 — 双 Q、IQL 目标与完整路径 EMA

## What to build

依据 [规格](../spec.md)。负责独立可组合的完整动作双Q读出、IQL/MC损失、资格mask、权重停止梯度、可保存恢复的EMA工具。范围新增 src/policy/iql.py（或同责模块）与数值测试，不改scene_trace/trainer/config。预期输入已编码状态[B,D]、完整动作表示[B,A]与转移张量；集成方连接主干与动作编码。目标网络必须排除Flow头、覆盖完整Q路径，无优化器。

实施必须遵守 implement-spec 与 tdd 技能；用户已确认 PolicySession 完整动作链路与转移／Q/V 数值契约测试边界，无需再次询问。只运行有界测试／冒烟，正式训练由用户启动。

## Blocked by

None

## Status

ready-for-agent

## 验收标准

- [x] 手算随机转移、expectile、真终局／未知后继、非有限检查、微批分母、双Qmin、停止梯度、EMA全路径与恢复。
- [x] 定向验证通过，记录结果及完成日期。

## Comments

2026-10-27：从总任务 01 拆分；状态不代表依赖解除或已经完成。

2026-10-27：完成独立 `policy.iql` 模块。`TwinQHead` 接收状态／完整动作矩阵；
`iql_losses` 返回 Q/V 原始 loss sums、有效转移计数、停止梯度的 TD/min-Q 目标与优势权重。
双 Q 平方误差相加，V 使用 expectile 平方误差；缺失后继屏蔽，真实终局保留奖励并关闭自举。
`mc_losses` 按轨迹内平均、轨迹等权，逐决策传入完整轨迹的有效长度；其分母是
可跨微批相加的轨迹质量 `sum(1 / trajectory_length)`。`LossTerm.mean(global_count)`
接受整次更新的共享分母，不能分别平均微批后再等权相加。

`QTargetEMA(online, factory=..., module_paths=..., parameter_names=..., buffer_names=...)`
通过全新同构工厂保留原模型类的公开前向方法，仅保留明确选择的完整 Q 路径；
根参数如 `start_action` 必须显式列入，未选择的 Flow/V 模块裁为 `None`。
工厂应构建未配置 runtime 的模型；创建后目标模型独立配置 runtime，禁止携带在线编译闭包。
调用方在 `no_grad` 下计算目标；目标没有可训练参数或优化器，缓冲直接复制，参数按
`rate=.005` EMA。只在 `optimizer_step_succeeded=True` 时更新；标准 `state_dict`
保存路径、rate、更新次数与目标张量，`synchronize` 支持 MC 后同步。
非有限检查成功路径每组每设备只同步一次，失败后逐字段定位。

验证：`pytest tests/policy/test_iql.py -q` 11 passed；定向 `ruff check` 与严格
`mypy src/policy/iql.py tests/policy/test_iql.py` 通过。包括已配置 query 编译及
activation checkpoint 的真实小 `SceneTracePolicy` 通过独立工厂建立目标、独立配置后
完成双决策 `encode/log_prob`，不复制 dispatcher／在线闭包。尚未接新 Flow 的完整
目标前向、共享训练编排或 MPS 性能；由后续集成验证。不启动正式训练。
