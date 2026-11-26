---
id: model-013
title: 解耦在线 CPU 准备与 GPU 执行并按工作量合批
status: done
category: enhancement
triage: ready-for-agent
depends_on: [model-012]
---

当前策略 actor 集中准备和同步执行，32 局实测平均批宽约 1.03。实现 CPU 准备、设备就绪队列、单一 GPU 所有者和结果交付。 [设备调度 B3](../specs/grpo-cpu-gpu-pipeline-20261122.md#b3-在线设备调度历史缓存与可度量的异步)

- [x] 分开配置引擎、CPU worker 和 GPU 批预算。就绪任务按实际工作量及期限合批，普通根和组合后继均能及时发批并保持身份、随机流、最小工作量路径。
- [x] 合并历史独立同步，以固定输入验证动作及 logP。对照单请求和变长合批。设备忙时 CPU 仍能准备下一批。
- [x] 注入队列饱和、取消、长尾和迟到结果，确认逐局顺序、资源占用和可追溯失败。 [验收 A3](../specs/grpo-cpu-gpu-pipeline-20261122.md#5-验收与测量)

就绪根按场景与完整因果历史的 pair、合法根和组合前缀深度计价，按工作量或最早期限发批。同一批的组合后继继续按分支轮次一起读回。CPU 的准备额度先用观察集合、合法根和历史长度预估，再按已装配主机列的实际大小计账。超预算准备或设备批单独执行。设备持有模型和各局历史；已取消的设备工作完成后才释放该局和预算。可选的增量历史缓存默认关闭，完整前缀的计算随根概率一起求值。

隔离的无 Metal PolicyBatcherTests 与 CollectorTests 共 12 项通过，覆盖设备阻塞时的 CPU 准备、取消后同局排队、工作量和期限、已装配字节背压以及预约超预算工作独占。四局固定轨迹的 213 个采样动作一致，合批与串行的最大 logP 差为 `0.0007005`。正式热轮合批宽度从 1.05 升至 1.36。异步设备提交、双缓冲、跨批组合后继和额外形状桶保留为独立实验。 [在线重放](../.local/grpo-pipeline-validation.hJJ29d/frozen-online.jsonl) · [实际合批数据](../.local/grpo-pipeline-validation.hJJ29d/throughput.json)
