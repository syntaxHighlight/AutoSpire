# 05: 合法候选批量评分

**What to build:** 普通动作与多选在训练和解码中通过预解析合法候选索引进行有界批量评分，减少重复字符串查找、无效候选计算与小算子调用，不要求磁盘缓存先完成。

**Blocked by:** 02 — 多选动作：贯通紧凑约束状态机。

**Status:** ready-for-agent

## 验收标准

- [x] 仅使用当前合法符号／对象候选，保留缩放、候选排序、mask 和平分选择行为；普通动作与多选共用评分契约。
- [x] 分组与 padding 有明确容量边界，不生成无界的全部 query × 全部对象密集张量。
- [x] 通过现有训练／评估入口及评分行为对照，logits、loss、梯度、完整动作和指标与参考实现一致。
- [x] 覆盖混合候选类型、不同候选数量、确定链、地图与附件索引、多个轨迹及共享循环 1／3。
- [x] 采用现有 PyTorch 算子，不依赖 CUDA Graph、自定义 Metal kernel 或跨决策 KV 会话；末尾 token 行为不变。
- [x] 记录操作规模、padding 成本及适度 CPU／可用设备测量；不以常规单测的脆弱耗时阈值判定通过，不预设 MPS 提速。
- [x] 不修改任务 03 的缓存格式；记录检查结果、资源限制和完成日期。

## Comments

2026-10-18：用户确认发布。与任务 03 无阻塞边，可在任务 02 完成后分别推进；共享数据契约变更须先协调。尚未实施。

2026-10-18：任务 01/02 接口验收后完成实现。`SceneTracePolicy._scores` 复用观察局部预解析 token 索引，同一次调用中复用同场景相同合法候选列表的索引解析；`policy.candidate_scoring` 仅 gather 合法 symbol_head 权重／bias 行及合法对象 key，以 ragged 候选对批量点积。中间工作每组最多 128 个 query、8192 个候选 slots，单个超大候选行可拆分；没有候选向量 padding，也不生成 query × 全部对象的分数矩阵。缩放、原顺序、单候选零分及平分选首项保持不变。

公开 `ActionScores.logits` 继续按最大合法候选数 padding，保持训练／评估接口与权重形状。这份输出仍取决于整轨迹选择数和最大候选数，不能据中间预算声称整体评分内存固定有界。未修改缓存格式、动作解码游标及末尾 token 前向。对没有使用的评分头，以参数空切片的零值梯度连接保持原先 grad=0 而非 grad=None，避免改变 AdamW 的衰减／状态；连接在 padding 之前附加，避免再复制整个输出。

验证：公共 score、supervise、act_trajectory、evaluate 和 update 对照旧逐 query 评分公式，覆盖混合符号／对象、多选、地图、两层附件、全确定动作、多轨迹、循环 1/3、150 动作和 1000 候选 × 9 动作的跨组顺序、平分 logits，以及只有指针／只有符号分叉时的 AdamW 更新。新增 8 tests passed；相关 policy/training 定向回归 34 passed；`.venv/bin/mypy src/policy/candidate_scoring.py src/policy/scene_trace.py tests/policy/test_candidate_scoring.py` 及对应 Ruff 通过。资源测试先确认 RED（矩阵分发 49 == 49），实现后减少。梯度在 3e-6 绝对容差内一致，grad None/非 None 逐参数完全一致；默认 AdamW epsilon 对理论零注意力 bias 梯度的浮点差异有放大，单步参数容差 1e-5（观察到最大差 8.74e-6，对应梯度最大差 1.49e-8）。

CPU 适度测量（PyTorch 2.14.1，2 threads，16 维、单层 Scene/Trace，Scene 预编码后的公共 supervise；预热 1 次、计时 5 次取中位数，profiler 独立运行）：逐 query 参考 2.645 ms，批量入口 2.613 ms，同一量级，不据此推断实际训练提速。该混合 fixture 共 23 行、14 分叉；原方法对分叉计算 1966 个全符号／对象分数，新方法计算 59 个合法候选分数，mm/mv/addmm 分发 49 → 8。公开输出 138 slots（68 个有效候选 slots，70 padding），计算中间候选 padding 为零。loss 均 3.7559776306152344，有效动作均 6。MPS／真实轨迹端到端测量由任务 07 统一记录。
