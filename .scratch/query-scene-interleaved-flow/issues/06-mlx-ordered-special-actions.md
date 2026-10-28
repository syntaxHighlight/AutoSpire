# 06: 覆盖有序多选与水晶动作

关联：[设计规格](../spec.md)；首版任务关联[既有总任务](01-replace-policy-architecture.md)，后续评估以规格的阶段顺序为准。

**What to build:** 让有序及未知多选、水晶坐标动作经过同一 MLX 模型完成监督更新、历史写入和合法提交。

**Blocked by:** 03 — 贯通多选顺序语义; 05 — 贯通整段轨迹训练与增量会话

**Status:** ready-for-agent

- [x] 有序和未知多选保持角色、顺序、停止与 padding 语义；同对象不同顺序可区分，不提前集合化。
- [x] 水晶场景保留棋盘、工具、坐标、资源和完整命令约束，适配统一实体、摘要与动作接口，不保留旧 AR 读出。
- [x] 使用真实特殊场景样本完成更新及 PolicySession 合法解码，动作历史引用在发生时场景解析。
- [x] 验证空集合、取消、数量边界、重复对象与大候选场景；不能裁掉合法对象或丢失附件和公开关系。

## Comments

2026-10-28：用户已确认拆分并要求发布。尚未实施；ready-for-agent 不表示依赖已解除。仅发布任务，不启动实现或正式训练。

2026-10-28 完成有界实施与验收：

- `ActionLayout` 对 ordered/unknown 使用 operation 与位置化 selected 槽，容量为真实最大选择数加 finish；短动作的剩余槽全部监督 PAD。停止、空集/取消、数量上下限、重复对象均由既有 `ActionStructure` 校验。投影按完整容量比较终点分数，每个保留前缀检查全部合法候选；最多保留 32 条搜索路径，不裁剪场景或候选对象。该有界搜索不保证全局最高分，也不是完整动作概率。显式 unordered 在本票尚未接通时明确拒绝，由 07 的集合状态路径接续，unknown 不转成 unordered。
- 完整动作历史采用动态 selected 长度、角色、顺序与数量编码，finish 仅作为完整动作内部停止语义，不额外写历史位置；不把它解析为实体引用。相同对象逆序产生不同历史。历史对象继续从动作发生时的 Scene 解析，覆盖跨场景重复引用及 packed/增量一致性（携带相同地图版本）。
- 新增纯 MLX 路径使用的公开水晶坐标语义解析，按精确归档数组读取 tool/x/y/board dimensions，拒绝未知、非整数、越界与重复工具坐标。棋盘两种工具的全部主体、disabled cell、资源及其属性附件进入统一浅层主体与 query 摘要，不通过旧 Torch 水晶模型或 AR 头。Flow 使用 tool/x/y 槽及普通资源对象角色，最终仅在原生命令全集上投影，不能提交内部不合法的工具/坐标组合。
- 保留一份有用途的 126,813-byte 原生公开单状态夹具 `tests/fixtures/protocol/crystal-sphere.json`：debug enter_room CRYSTAL_SPHERE / UNCOVER_FUTURE，11×11 棋盘、242 个工具主体、194 条合法命令；夹具含来源和 DLL SHA，不含 replay evidence。复用既有 card-selection 原生夹具验证 ordered/unknown，额外协议变体覆盖空集、取消、固定/可变数量、重复引用与 160 个候选和各自属性归属。未修改真实 SQL、旧 sidecar 或原始回放。
- TDD 先复现入口拒绝真实多选及缺失 tool/x/y，再实现。`tests/policy/test_mlx_special_actions.py` 的 7 项及现有 policy/trajectory/GDN/字段回归合计 21 passed；5 个改动源码 strict mypy、Ruff、diff check 通过。命令使用 `PYTHONPATH=src /Users/unlikely/projects/AutoSpire/.venv/bin/python -m pytest tests/policy/test_mlx_special_actions.py tests/policy/test_mlx_trajectory.py tests/policy/test_mlx_policy.py tests/policy/test_mlx_gdn.py tests/encoding/test_mlx_fields.py -q`，Metal 需升级执行。
- 在 MLX 0.32.4 / M4 Pro 原生 16×128 GDN 上，以真实水晶单决策执行一次小配置 AdamW BC：loss=1.2402632236，grad_norm=0.3794451654，1 有效动作；随后同一更新后模型的 PolicySession 对新原生同 seed 场景采样并 `EngineClient.submit` 成功，后继为 event_choice，历史为 1 个完整决策。原生使用已有 .NET 9.0.21 和主仓库 DLL SHA `3503013d5c3b0b6111d07077b4607b982a2b10073ffa1c267aa5ea5f055293b9`，不安装或改变引擎。
- 此票不代表正式训练、整局游戏质量、长轨迹资源或吞吐通过；同形状 Flow endpoint 的整批 SDPA 仍由后续生产收敛接续。真正无序的每候选状态、集合历史/Q 不变性由 07 完成；未声称原生真实多项无序已经证明。
