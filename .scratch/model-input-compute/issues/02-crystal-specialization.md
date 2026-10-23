# 02 水晶球轻量输入与工具坐标完整动作

## What to build

按[规格](../spec.md)为精确水晶球小游戏上下文建立专用编码／动作分支：公开二维棋盘压成一个Scene向量，跳过普通Scene全实体attention；操作选择后点击采用tool→x→y，保留discard_potion等其它合法操作与必要目标。旧引用双向转换，完整动作历史仍一位置，联合概率贯通监督、公开评分、采样与log_prob。沿用旧观察、数据及执行命令。

## Blocked by

[01 普通 Scene 的所属对象属性编码](01-owner-attributes.md)：先确定共享Scene布局、配置与模型版本接口，避免两套输入路由冲突。

## Status

ready-for-agent

## 验收标准

- [x] Small／Big按坐标校验并合并公开字段，保留已揭格与未知／空格区别，私有evidence不影响输入。
- [x] 普通Scene attention不再接收水晶球242选项及其属性，压缩向量适配既有Trace维度。
- [x] operation、tool、x、y条件mask与联合概率正确，强制阶段和全masked不可选分支正确处理。
- [x] 保留非点击合法操作；旧示范和命令引用映射一一对应，全部合法完整动作可表达。
- [x] 动作角色及工具／坐标进入一个完整Action历史位置，不能依赖当前待预测Trace输出。
- [x] 公开score/sample/log_prob/supervise与保存加载、混合普通场景、奖励和嵌套选牌回归通过。
- [x] 有条件时有界原生Small／Big及非点击／奖励续接验证；缺环境明确保留未验证项，不启动长回放。

## Comments

2026-10-23：用户接受小游戏策略质量折衷；合法性、可见性和历史因果性保持严格。121个全局格子token的中间方案已否决，不作为并行生产实现。

2026-10-23：已完成。代码、公开策略／训练入口、CPU及真实MPS验证已验收；依赖亦已完成。完整测试、原生执行、容量与独立资源测量及限制见[统一验收记录](../../../docs/validation/model-input-compute.md)。Status保留triage语义，完成情况以勾选和本条记录为准。
