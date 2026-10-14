# 10：修复确定 IR 路径的原生开场选择与保存生命周期

**What to build:** 在新确定执行协议下，修复进入房间时 `Reconstruction requires a stable owned opening selection` 的原生生命周期错误。先最小复现并明确保存入口、实际未完成选择及所属父操作，保留原生游戏逻辑；不通过历史同名牌搜索绕过错误。

**Blocked by:** None。IR 执行 06 与旧 headless 09 已完成；本票是 rewrite 05 本轮暴露的新切片，不重开旧 09。

**Status:** ready-for-agent

规格：[来源优先与受限 fallback](../../replay-ir-execution/spec.md)。证据：[32 前缀报告](../../../docs/validation/replay-prefix-fixes.md)。

## 固定复现范围

使用原固定 40 集中的六条，不扩大来源：

| 来源 | 停止索引 | 来源附近场景 |
| --- | ---: | --- |
| `2390aac8b5b567b1` | 3930 | VAKUU 后选择地图节点 |
| `94bacdd4281eae92` | 6811 | 进入 ENTOMANCER_ELITE |
| `ab86d673b028db0f` | 1615 | TEZCATARA 后选择地图节点 |
| `ce56290bd2121401` | 1987 | TEZCATARA 后选择地图节点 |
| `d0ea010cb095acf2` | 1977 | TEZCATARA 后选择地图节点 |
| `fe3d68fd9d4513f6` | 1981 | TEZCATARA 后选择地图节点 |

位置以 `delivery/status.json` 复核；源码及引擎身份在同目录 run.json。后两类描述是来源位置，不假设原生实际房间与来源一致。

## 验收标准

- [ ] 明确每类保存/选择生命周期失败的最早执行触发点，区分未处理输入、保存捕获时机与原生实现缺口。
- [ ] 使用来源已有输入和原生选择接口推进；不得忽略未完成选择或删除保存归属断言来伪造成功。
- [ ] 定向真实来源与必要反例通过；恢复失败仍保留完整操作前缀，不将引擎异常伪装为身份歧义。
- [ ] 发布的 IR 在禁止来源/搜索模块导入的独立进程复播通过；IR 执行端不新增决策或来源验证。
- [ ] 沿用 64/40/256/240 限制，不提高预算；同一时刻仅一个重回归批次，整个任务并发上限 8。

## Comments

- 2026-10-14：从 rewrite 05 本轮来源优先绑定分析中拆出。原错误曾被宽泛回退掩盖，严格 fallback 现在直接报告实际原生错误。此票尚未开始实现；不用别的来源新增胜利抵消 `ce56290bd2121401`、`d0ea010cb095acf2` 的覆盖下降。

- 2026-10-14（控制变量归因修正）：不能再称原错误被宽泛回退掩盖。ce56290bd2121401 与 d0ea010cb095acf2 在停止前新旧 IR 命令完全一致；同一旧 IR 的地图命令在旧冻结 engine 成功、commit-engine 失败。旧 engine 含普通 FromHand 与其他选择来源捕获前置，commit-engine 缺失。优先审查并纳入这些已有前置、冻结可追溯引擎，再判断其余来源是否仍有新生命周期缺口；不得删除归属断言或扩大搜索。详见[三条回撤分析](../../../docs/validation/replay-prefix-regressions.md)。本票未完成。
