# Triage labels

| `triage` | 含义 |
| --- | --- |
| `needs-triage` | 待评估 |
| `needs-info` | 缺少信息 |
| `ready-for-agent` | 已明确，可由代理执行 |
| `ready-for-human` | 需要人工处理 |
| `wontfix` | 不处理 |

工单的 `status` 单独记录执行进展。领取 `ready-for-agent` 工单前，仍须检查 `depends_on`。
