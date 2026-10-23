# 01 普通 Scene 的所属对象属性编码

## What to build

按[规格](../spec.md)引入模型交互布局，将可折叠 attribute 作为直接 owner 的内部字段，批量编码与聚合；保留 Power／Intent／CardEffect、实例身份、实际动作目标及必要跨边。配置支持有属性对象的一或两个交互 token，起始单 token、沿用当前宽度，由用户实施后调参。预算按新布局计算，更新模型输入／权重版本与相关ADR，不修改原始观察协议。

## Blocked by

None

## Status

ready-for-agent

## 验收标准

- [x] 字段保留kind/source/availability/数值语义、直接父对象与多重性；不同实例不合并。
- [x] Power／Intent／CardEffect独立，必要动作引用或跨边属性独立保留，无静默丢字段。
- [x] 独立保留条件只读取公开观察与完整合法空间，示范标签不改变Scene布局或编码；不合法标签报错，不补token。
- [x] 一／两槽位配置、主体指针、有效mask、分桶预算和保存加载通过。
- [x] 采用批量字段路径，不逐对象运行Python神经网络循环；旧数组输入可确定性准备。
- [x] 通过公开策略／输入行为检查、因果及梯度smoke；不要求与旧架构logits等价。
- [x] 相关ADR、权重版本、配置及迁移限制准确记录，不启动参数扫描。

## Comments

2026-10-23：用户要求先转规格，参数在实现后自行调整；尚未实施。此项只收拢attribute，不恢复旧的全附件GRU方案。

2026-10-23：已完成。代码、公开策略／训练入口、CPU及真实MPS验证已验收；依赖亦已完成。完整测试、原生执行、容量与独立资源测量及限制见[统一验收记录](../../../docs/validation/model-input-compute.md)。Status保留triage语义，完成情况以勾选和本条记录为准。
