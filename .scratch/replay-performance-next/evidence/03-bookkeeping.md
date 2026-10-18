# 03 增量统计与相邻编码（2026-10-17）

Executor 在成功记录动作时增量维护动作/自动动作/保留战斗数。来源恢复仅扣除第一次废弃的战斗，重复恢复不会重复扣除；已执行动作继续计数。确认全库只有定义/追加而无读取后，移除 SourceCompiler.prefixes，保留实际使用的 prefix。

Transcript 缓存相邻规范化状态的 JSON 字节，以逐元素更新 SHA 的方式保留原有 JSON 数组字节。没有改成状态摘要的二次摘要，restore 仍清空相邻缓存。Unicode、转义、负零、小数及小指数的两步固定摘要从修改前版本取得，作为独立常量验收。

## 验证

- execution/statistics、execution_v5、verification_v5、search_v5 非原生组合 44 项通过（此后补充固定编码摘要测试单文件 5 项通过）；关键生产两模块及新增统计测试 strict mypy 通过。
- 真实冻结路径四条的每条指令摘要全部与01侧车相同，动作/自动动作/保留战斗/终局计数也一致。覆盖普通长路径、20次来源恢复、水晶球、预算前缀及原生 transfer。
- 三轮858命令复播：基线 5.385/5.490/5.369 秒，优化 5.375/4.948/5.289 秒，全部逐步摘要相同。此轮与02的文件IO测量有部分重叠，不把小幅时间差视作稳定端到端收益；最终串行整合由11验收。
- 统计微测每次追加最小动作记录并读取 result：1000/2000/4000次，旧0.0352/0.1412/0.5620秒，新0.00065/0.00057/0.00112秒。跳过原生构造，仅测统计累积成本；不是完整重放提速倍数。小数值受计时噪声影响，但平方扫描已消除。

复播脚本为`experiments/replay-performance-next/bookkeeping.py`，结果在 `03-bookkeeping.json`；统计结果在 `03-statistics.json`。优化副本从01冻结源复制，仅替换 execution/verification 及移除冗余 prefixes，位于 `.local/replay-performance-next/bookkeeping-src`。`03-identity.json` 记录该运行副本的源码身份；它在运行后核对，副本从创建到结束未修改，不宣称替代01的运行前完整冻结。

统计微测使用修改前 execution 模块与当前 Executor，通过不启动原生的实例装载 records、frame、parent、failed，分别逐次追加记录、更新新版计数并调用 result；最终动作/战斗数与输入数量相等。此微测不作为实现细节约束的单元测试。永久回归通过公共 replay_program 和外部协议夹具覆盖重复恢复计数。
