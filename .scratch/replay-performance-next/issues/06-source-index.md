# 06 特殊奖励静态关联索引

**What to build:** 在共享SourcePreparation中索引或缓存特殊卡牌奖励查询，避免长来源及重复尝试向前扫描全部历史。

**Blocked by:** 01 冻结基线与分解真实成本

**Status:** ready-for-agent

规格：[路径重放器后续性能优化与搜索回退复用](../spec.md)

## 实施范围

- 保持恢复边界、act/floor、实例、显式decision及reward version的语义。
- 跨候选共享只读查询，不共享可变对象绑定。

## 验收标准

- [x] 同楼层重复访问、gap/remap、显式关联、缺失匹配与多个匹配的结果/错误等价。
- [x] 不因遇到不同楼层而提前丢失合法历史匹配。
- [x] 长输入复杂度对照与代表来源构建/复播通过。

## Comments

- 2026-10-17 完成：冻结旧 Python/engine 中仅替换来源准备索引，ab86d673b028db0f 的最终 program 与基线相等；独立新 Python/native 进程复播 858 条逐指令摘要全部相等、25 战斗，最终摘要 edc34de83ca6caded144d0b4a9f254ce9a6e1a396edda1371d1e3b918d678356。可复现脚本 experiments/replay-performance-next/build_verification.py；结果 .local/replay-performance-next/issue06/result.json 与 verification.json。首次未保存输出的整包断言失败，保留输出后重跑 program 递归比较无差异；该首次差异未归因，不据此宣称重复稳定性或端到端加速，最终整合继续覆盖。

- 2026-10-17 实施中：来源准备建立按边界区间、act、floor、实例分组的只读索引，查询保留逆序验证与多匹配错误。preparation/alignment/search_v5 共 93 项通过；5 个冻结真实来源 35,866 个位置的查询返回值及错误与旧实现逐项一致。包含建索引的合成 1,000/2,000/4,000 查询旧版约 0.014/0.054/0.215 秒，新版约 0.0016/0.0035/0.0066 秒，仅为局部复杂度证据。数据见 ../evidence/06-source-index.json；代表来源构建及 fresh 复播仍待验证，尚未完成。

- 2026-10-17：依据用户要求建立，测试边界已由用户确认。尚未实施；领取前核对阻塞任务的完成记录，完成时补验证结果与日期。
