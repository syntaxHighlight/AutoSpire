# 新 Flow/IQL 生产尺寸有界资源冒烟

2026-10-27，集成代码 `fc27946`，M4 Pro／MPS BF16／GDN2，启用
scene、action_encoder、query_head 编译与 activation checkpointing。
在线模型 15,483,703 参数，完整 Q target 12,464,694 参数。

仅执行 BC／MC／joint 各一次更新，不保存训练模型，不运行游戏。BC 和 joint 使用
真实 run `000bf73ab3f5796c` 的全部 637 决策，632 条有效 TD，5 个恢复边界屏蔽；
此轨迹没有闭合 MC，MC 使用已有闭合两决策多选测试夹具。MC 后同步 EMA。

| 更新 | 输入 | 单次耗时 |
| --- | --- | ---: |
| BC | 真实 637 决策 | 42.88 秒 |
| MC | 闭合两决策夹具 | 8.63 秒 |
| joint | 真实 637 决策 | 14.04 秒 |

耗时包括首次编译和内存采样，不代表稳态吞吐，不能与旧代理测量直接计算增量。
joint 的 MPS 采样最大 allocated 为 720,824,832 B，driver 为 1,396,768,768 B
（约 1.30 GiB）；两者不可相加。进程生命周期峰值 RSS 为 2,354,823,168 B
（约 2.19 GiB），不是单次更新独占内存。请求 10ms 采样，实际最大间隔约 508ms；
采样峰值是下界，不是设备精确峰值。

该轨迹最大场景有 352 实体（决策 533），生成 3 token 的完整动作通过语法合法性检查，
无 fallback。轨迹最多 5 个 Flow 槽、示范动作最多 5 token。无非有限损失或更新错误。
覆盖长历史和该轨迹内最大场景；没有扫描全数据极值，也没有验证生产 8192 决策累积规模。

必要证据为 [结果](results.jsonl) 和 [临时测量脚本快照](bench.py)。脚本只在 `/tmp`
创建诊断夹具；不依赖正式训练产物。复现前从项目根导出限定单 run 的 sidecar：

```sh
PYTHONPATH=src uv run --project . python -m cli.transitions export \
  --prepared .local/data/replay-traces-merged-20261026 \
  --output /tmp/autospire-flow-bench-sidecar.json --run-hash 000bf73ab3f5796c
PYTHONPATH="$PWD" uv run --project . python -u .scratch/offline-policy-redesign/resource-smoke/bench.py
```

脚本固定本次数据指纹，数据变更时应重新核实，不能删除身份校验继续测量。
