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
