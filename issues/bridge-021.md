---
id: bridge-021
title: C#真实公开数据生成二进制模型列并接入Python消费
status: done
category: enhancement
triage: ready-for-agent
depends_on: [perf-012, bridge-020]
---

用户于2026-11-25在[侧聊](thread://01a2115d-7f39-7042-bd94-59098532103e?hostId=local)授权实现：C#直接发送二进制列，保留现有IPC，Python用NumPy视图消费；不增加Rust中转或共享内存。

- [x] 一次安装词表与已核验静态canonical参数；实际PublicDecision直接生成可闭合模型records，不以预装Python模型字段夹具代替源端投影。
- [x] 15数组little-endian单blob附dtype/shape/offset/length，修订、计划和词表绑定；未变化列通过引用复用，按条数换代，无递归对象记账。
- [x] Python只对新外部资产核验并以只读np.frombuffer包装，旧视图在reply释放、缓存换代后存活；sidecar不进入模型公开事实、诊断或进展判定。
- [x] 现行在线向量cache miss和训练准备实际消费原生列，覆盖之外的records保留Python准备，词表不匹配明确失败。
- [x] 原始typed夹具与实际引擎决策逐位对照；覆盖来源卡参数、分组、顺序、别名、预览/目标、缺失/空/null、恢复、引用和缓存生命周期。
- [x] 正常训练一次48槽完整更新及恢复，测量源端投影/数值化/打包、线字节、IPC及Python消费成本；局部与整轮结论分别报告。
- [x] 独立审查、当前调用方/文档同步、相关检查通过；未覆盖领域明确记录，不声称整个Python字段图已消失。

当前source覆盖玩家/战斗摘要、球、地图及节点，以及主要公开牌区/卡牌候选；外层场景、敌人、宠物、权能、道具、检查披露、动作角色、历史和差分标签继续现行Python语义。最终证据记录于[既有管线报告](../reports/model-input-pipeline-20261124.md)。

真实限量采集51帧/4078记录/61170数组逐位一致；受控raw source fixture及C#生命周期/续行/错误检查通过，联合324测试通过（7原生标记未选中），最终开关及身份等50项通过（1项受环境门控的原生测试未运行，已有独立真实采集替代该入口的运行证明）。两位独立审查者的确定P2已修复并复核。

实际48槽2796决策，采集17.956秒、更新29.443秒、整轮47.527秒，提交并恢复round-1无重复更新。此前Python历史首轮44.612秒；局后准备服务23.432→15.938秒，但回复38.041→80.370 MB抵消收益。该历史对照不是同二进制隔离A/B，不能精确归因单项。已提供[启用配置](../configs/training/grpo-local-48-native-columns.json)，`nativeModelColumns`默认false；开关不改变实验/模型身份。尚未证明全游戏特殊场景均实局覆盖、整轮净加速或完整Python字段图移出。
