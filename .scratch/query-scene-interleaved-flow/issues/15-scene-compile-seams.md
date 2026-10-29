# 15: Scene 编译边界收敛

关联：[设计规格](../spec.md#补充规格数据管线解耦与-scene-编译边界收敛)。

**What to build:** 实施规格中的Scene 编译边界收敛，复用用户已确认的测试边界。

**Blocked by:** 13 — 模型无关纯数组准备

**Status:** ready-for-agent

- [x] 分离同类型字段编码、关系聚合和规则 Scene 网络的编译边界，保留参数与数学语义。
- [x] 审计并按证据采用 shapeless 或有限容量块；前后向均不得依赖完整稀疏维度组合。
- [x] 验证 FP32/BF16 输出梯度、附件依赖、场景与 padding 隔离，复用有界 VJP。

## Comments

2026-10-29：用户授权 implement-spec；本票尚未完成。


2026-10-29：数值边界实施完成。保留 SceneArrayInputs、PreparedArrayTrajectory 与参数路径；直接执行与有界调度共享字段、附件、关系和规则 query primitive。字段按类型独立编译，附件消息按类型跨层复用，content/map 分离，规则 Scene 图只接收统一实体与必要索引、掩码。原生 VJP 逐边界编译，未引入外层 Scene 反向重新融合或截断 BPTT。

Shapeless 审计：消息 MLP 前后向可复用；metadata/候选前向可复用，metadata 的原生 concat VJP 使用不支持动态推导的 Slice，保留各自局部容量编译。字段列 Slice 不支持 output_shapes；标量列 Take 的非索引行轴复用会保留旧行数，因此字段前后向均按自身行容量编译。独立 card/enemy padding 的四种组合保持输出，规则 core 前后向各 1 次 trace、各类型字段前后向各 2 次 trace，避免稀疏轴笛卡尔积。以上均为 Python trace 证据，实际 Metal library/pipeline 数未知，无硬缓存上限承诺。

验证：GPU 定向 39 项通过（Scene seams/compile/packed/rows、global compile、precision、bounded full BPTT 与字段编码），涵盖 FP32/BF16 输出、全部参数梯度、嵌套附件、padding 与动态参数。共享 embedding lookup 在 FP32 master 上 gather 后转换输出，保留 FP32 scatter adjoint。真实短长 BC/joint 完整更新成本及新增轨迹编译增长由任务 16 统一验收，本票不宣称性能收益。


2026-10-29 性能验收修正（取代上述逐 typed Tape/shapeless 的候选方案）：真实长轨迹显示过细 Scene Tape 保留大量全宽路由/字段中间 primal，进入 Trace/Flow 反向前已约 8.5GB 活跃；同步参考仍约 9.29GB。仅字段共享 VJP 降到约 4.95GB，字段与关系合并为单个有界原生 VJP 后降到约 1.68GB。因此最终 `forward_subjects` 在每个现有 Scene group 内原生执行及求 VJP，稀疏树不进入 compiled 缓存；仅 `forward_entities` 的规则核心分别编译前向及 VJP。删除逐 typed 调度、shapeless 选项、参数根筛选及其固定 reshape，保留成熟 native primitive、参数树和完整 BPTT。这一更深边界依据实际完整成本采用，不强求每个稀疏小函数都编译。

最终生产验证：GPU 39 项通过，encoding/policy mypy 43 files、ruff、diff check 通过；独立 card/enemy padding 的四种组合保持输出与全部参数梯度，并复用规则 core 前后向图。现有真实 A44/B55/C57/D1394 单轮完整 BC、workers=0，生产方案 sum 4.608s、pipeline 4.679s、peak 1,679,417,008 bytes，D1394 update 2.786s；同条件过细候选 sum 6.016s、peak 9,514,215,801 bytes，D1394 update 4.114s。这里只是定位和修复对照，最终 BC/joint 配对及预取/GIL 决策仍由任务 16 验收，无正式训练或质量结论。在线 global 同样先执行拆分 Scene，再把 SceneArrayOutputs 交给历史/Flow 编译，不保留在线稀疏例外。
