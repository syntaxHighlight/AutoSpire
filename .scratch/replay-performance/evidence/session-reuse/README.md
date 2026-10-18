# 回放会话复用验证（2026-10-16）

显式启用 `ReplayEngineHost(engine, reuse=True)`；默认 fresh。能力版本 `replay_session_reuse_version=1`，外层 begin/session/end 传输控制不进入 IR。每会话随机身份，旧检查点 ID 与已释放 Python 会话拒绝使用；原生 owner 和 SaveManager 必须匹配。

支持原生健康终局和已证明没有选择/Offer/父操作的普通奖励视图。其他位置、未知取消、原生故障、协议错误或清理超时退役。清理保留原 turn-loop 引用并等待完成，取消必须匹配原 run/token 和成功的 native Reset。transfer 先关闭旧进程再启动替代进程。

新 SaveManager 重建 profile、prefs、progress；不重建 ModelDb 或重复安装 Harmony。完整 Defect 路径发现并修复了遗漏 prefs 初始化引起的回合末卡牌空引用，回归固定到 `tests/fixtures/replay/defect-turn-end-session.json`。

验证：`tests/game/engine/test_replay_session_reuse.py` 六项真实引擎测试通过，覆盖 A→B→A、普通奖励、真实选牌退役、独占所有权、已释放会话拒绝、旧检查点拒绝、capture 隐藏保存内容摘要、跨尝试共享预算及回合末卡牌。五角色完整冻结路径独立摘要全部通过，Regent 的四次恢复保留原 transfer 路径并退役。原生随机代理五角色各 5/5 完成（25 局，0 卡死）；replay_next 非集成基线 299 项通过。

三轮普通奖励 A→B→A：fresh 4.292/3.852/3.951 秒，reuse 1.622/1.622/1.615 秒；每组命令与摘要相同。这是三条短尝试的局部收益，不代表完整批次。
连续 30 会话同 PID，29 次命中；working set 163,545,088–173,686,784 字节，不做强制 GC。host 限定每进程最多 64 会话，事件环仅保留 256 条；后续跨来源测量继续检查内存趋势。

JSONL 保留启动、热开局、清理、PID、摘要及内存。五角色文件含 transfer 后 fresh 重启，不把它算作同 PID 完成恢复。身份文件记录本阶段源码及有效 DLL 的事后校验值；正式前置基线身份仍以 baseline 的冻结快照为准。
