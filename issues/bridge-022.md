---
id: bridge-022
title: 从权威公开事实发布扁平模型配方和合法路由
status: cancelled
category: enhancement
triage: ready-for-agent
depends_on: []
---

**2026-12-14 取消。** 训练改由 Rust 发布原生批次，停止 C# 配方线协议的完整等价与成本对照。原下游 bridge-023、model-016 和 bridge-024 同步取消。 [现行训练边界](../docs/adr/0012-rust-training-batches.md)

统一 C# 配方写入与 Python 通用读取的边界，为轨迹与模型提供同一份可用决策帧。保留建议的 Protobuf 外层和现有回执、提交修订。先用固定原生观察串起写入及读取，再补齐正常训练消费的战斗和非战斗场景。该切片提供可验证的帧和路由，生产切换依赖后续集成。 [规格 A1、A2、A4 和 V1](../specs/typed-decision-embedding-20261129.md)

- [ ] 用固定公开样本比较配方索引、可选系数、分段、场景关系、决策内行和具角色的合法路由。明确战斗、非战斗及复杂选择的覆盖。核对 X 类型及已知金额、固定费用零及相关公开值状态，保留公开预览、定义与目录身份。
- [ ] 以同修订原生候选核对有限候选和通用组合路由。覆盖候选顺序、序列和集合、上下限、取消、空提交、隐含目标及旧修订提交。
- [ ] 用只读数组读取边界帧，在接收时拒绝截断、错配、错误偏移及路由引用。动作与自动推进的错误回执保留已确认前缀。
- [ ] 记录同一固定观察保留预览时，现行路径与配方路径的线字节、生产布局及读取成本，包含目录和静态状态发布成本。配方帧的 Python 消费接口只接触模型操作、行和路由。

验证使用现有原生公开观察及操作检查，配合 Python 传输、类型化发布、动作与原生非战斗回归。 [验证入口](../specs/typed-decision-embedding-20261129.md#5-验收与验证入口)

已接通独立纯配方会话和原生按位置执行。定向夹具覆盖公开 X、已知零、战斗目标、地图坐标、水晶坐标、有序及定义排序选牌、取消和空提交。行与地图边沿上一个修订复用。完整场景的字段等价和同权重基准仍按验收项追踪。 [原生配方夹具](../vendor/sts2-cli/tests/Observation.Checks/RecipeNativeRowsChecks.cs) · [原生路由夹具](../vendor/sts2-cli/tests/Observation.Checks/RecipeActionRoutesChecks.cs) · [实机会话](../tests/autospire/test_native_recipe_session.py)
