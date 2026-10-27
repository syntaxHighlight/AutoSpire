# 02 — 认证转移与训练数据资格

## What to build

依据 [规格](../spec.md)。负责转移 sidecar、来源身份与连续性认证、奖励区间／终止／截断、数据加载接口。优先复用现有原始执行记录和数组，不重建引擎；不能将相邻保留 steps 自动视为连续。向后续训练提供每条轨迹与决策对应的有效 TD 资格、奖励、后继索引及 MC 资格，缺证据 fail closed。范围 src/training/data、必要预处理加载与新数据CLI、对应测试；不改模型与trainer。

实施必须遵守 implement-spec 与 tdd 技能；用户已确认 PolicySession 完整动作链路与转移／Q/V 数值契约测试边界，无需再次询问。只运行有界测试／冒烟，正式训练由用户启动。

## Blocked by

None

## Status

ready-for-agent

## 验收标准

- [x] 认证普通／恢复／自动推进／截断／终局；稳定映射训练数组；可从现有原始记录生成、持久化和校验 sidecar；不虚构未知后继。
- [x] 定向验证通过，记录结果及完成日期。

## Comments

2026-10-27：从总任务 01 拆分；状态不代表依赖解除或已经完成。


2026-10-27 完成：新增 `training.data.transitions` 的版本化认证契约与独立 sidecar，
`training.data.transition_export.export_prepared_transitions` / `python -m cli.transitions export`
可直接读取 finalized 生产 SQL 数组和 pinned IR 包，不重播游戏、不重做预处理。
原始 record orders 和完整动作逐一对照 IR，执行证据绑定 package key/runtime；
旧 serial Executor v3 的 published 执行证据认证同段内部转移，跨 restore 即使公开观察相等也屏蔽。
旧内容指纹 executor `98887a8d…` 已核查冻结 `execution.py` 与声明 v1 逐字节相同，
只接受该已审计 identity，并校验 snapshot manifest 与该文件 SHA；未知实现拒绝。

新预处理流式保存 `provenance.transition_evidence`：IR hash、每个保留原生动作的前后边界 hash、
公开进度及最终 after，附整体内容 hash，不进入策略输入、不修改既有数组格式。
导出优先使用该证据验证包括自动推进在内的边界并累计实际奖励；
缺少后继决策的非终局 after 保留为证据，不能当作中间 V 输入。
旧缓存已丢失的最后 after 不伪造，仅屏蔽该尾部 TD；普通内部边继续可用。
Boss 奖励沿整个恢复段记账，覆盖嵌套选择，避免逐边端点丢失或重复计奖。
真实闭合且全链有效才提供 MC returns，来源胜负、source reload、IR restore 与构建搜索分别保留为诊断元数据。

验证：新增完整动作转移/sidecar/stream/binary 位置测试，相关 binary、stream replay 及 preprocessing 套件
合计 326 项通过（318 项沙箱内；8 项首次因 multiprocessing sandbox PermissionError 失败，
经授权 require_escalated 后全部通过，仅使用 fixture 假协议引擎）。ruff 通过；严格 mypy 对修改的
7 个 Python 文件通过。真实生产只读有界导出：`0331e9a7f6b2a6bf` 24 决策/23 TD，
仅最后未知 after 屏蔽；`b42c42c5977a89fc` 44 决策/44 TD/1 MC。
未运行全量导出、完整预处理、正式训练或真实游戏评估；全量 TD/MC 计数由实际全量 sidecar 导出确定。

接口：`load_transition_sidecar(path, dataset_fingerprint=...) -> dict[run_hash, CertifiedTrajectory]`。
每个 transition 提供 `decision_index/record_order/action/reward/next_index/terminated/truncated/td_valid/segment/reason/evidence/interval_orders`。
`next_index` 只指真正下一数组决策；真实终局为 None 且 terminated=True。
有界 `--run-hash` 导出允许部分来源，训练编排必须核对所需来源完整覆盖；sidecar 内容与完整 prepared dataset fingerprint 双重校验。
