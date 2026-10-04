# 路径重放工具 V1 验收

2026-10-04。按确定的支持边界完成收尾，重新转换原始 100 条公开日志，没有复用转换缓存，也没有重新训练模型。

## 结果

| 指标 | 数量 |
| --- | ---: |
| 原始轨迹 | 100 |
| 完整终局重放 | 16 |
| 完整死亡 / 胜利 | 15 / 1 |
| 默认配置 / 推断解锁配置下完整重放 | 15 / 1 |
| 提供有效战斗样本的轨迹（包含完整重放） | 36 |
| 已校验完整战斗 | 357 |
| 动作样本 | 7,741 |
| 编码及动作往返审计通过 | 7,741 / 7,741 |

完整重放要求终局核对通过；片段可用不等于整局成功。胜利路径使用已记录的 Architect 剧情对话归一化，仍执行原生胜利结算。未完成战斗不导出；水晶球之前的已验证完整战斗可保留。

按转换器返回的主要停止原因分类，每条轨迹只计一次：

| 主要结果 | 轨迹数 |
| --- | ---: |
| 完整重放 | 16 |
| 不兼容环境（声明 gameplay mod 36、版本不符 19） | 55 |
| 整局排除（控制台 8、缺少开局 1） | 9 |
| 未到终局 | 8 |
| 水晶球输入缺失 | 3 |
| 不支持的重载／缺口 | 1 |
| 状态或适配差异 | 8 |

这是主要停止原因统计，不是根因穷举：例如 `not terminal` 可能同时带有 `restart_error`。逐条结果保留这些细节。原始筛查曾发现 15 条控制台／缺少开局日志，其中部分先因版本或 mod 被拒绝，因而上表该类只有 9 条；这些来源均不输出样本。剩余差异包括奖励实例、HP、能量、变形目标、战斗结果、选择前缀及缺少 `from_c` 字段，未在收尾中扩展修复。

## 配置和支持范围

原生 `start_run` 增加可选 `unlock_profile`，默认 `all`，另支持 `ironclad3_locked`、`ironclad6_locked`（仅 Ironclad）。配置构造独立的每局 UnlockState，不修改共享默认状态。未知或不适用的配置在开局报错。

`1403f1b33bd5f818` 使用 `ironclad3_locked` 完整重放到序号 1554，8 场战斗、168 个动作，死亡。`ironclad6_locked` 也独立通过同样的完整验证，因此不能唯一还原历史账号解锁状态。V1 选择前者并记录 `origin=inferred`、原始日志 SHA256 和已验证替代配置；不重复导出替代配置的样本。配置仅作为样本元数据，不进入模型观察。

支持检查点一致的战斗与未完成事件重载；不精确实例映射仅做存档点牌组顺序和完整属性匹配，不搜索候选排列。被撤销尝试独立校验。水晶球恢复按约定放弃。含控制台或缺少开局的来源整局排除，旧的未经 eligibility v1 筛选的数据不能直接训练。

## 重放方法与信息边界

原始资料是 Spire Codex replay journal，不能直接作为逐步观察快照。固定批次由 `scripts/download_replays.py` 经 `GET /api/replays` 和 `GET /api/runs/{run_hash}/replay` 获取；run 摘要导出不能替代 replay。v7 录制器记录的 seed、精确版本、RNG counter、实例及输入事件用于离线重建，模型观察仍来自正常引擎接口并经白名单转换。历史来源核查对应 [服务端固定提交](https://github.com/ptrlrd/spire-codex/tree/fa412c4d887db4e1475ed6b04886e3a6b8d0db2d) 和 [录制器固定提交](https://github.com/ptrlrd/spire-codex-mod/tree/8fe3273cd9557e38574266485bc44b2b495a2b50)。

转换器通过原生合法操作重建轨迹，核对初始敌人、抽牌与出牌实例、手牌、HP、能量、金币、奖励和终局牌组／遗物／药水。导出已完成且通过校验的战斗及战斗内选牌决策，不包含全部地图、商店、奖励等路径决策训练样本；完整重放不等于全部内部状态逐字段一致。

重载必须对应同幕、同层、同坐标的未完成非嵌套房间。战斗核对遭遇、尝试编号、已记录开战 RNG 计数及敌人属性；事件要求完整初始选项一致。先独立验证被撤销尝试，再从开局重放保留路径，不导入日志中的 HP、金币、牌组或 RNG 状态。RNG counter 相同本身不足以证明恢复正确。

存档点匹配比较房间入口牌组与恢复牌组：数量、顺序和所有已记录属性一致，仅实例编号可变；编号必须唯一，已有映射不能冲突。`exact=false` 时记录 `mapping_origin=checkpoint_order` 和具体映射；`exact=true` 仍要求完整一致。事件旧提示的延迟取消仅接受匹配 decision_id、选择类型和空结果的情况，不扩展到任意跨边界输入。

Architect 的 `RUN_MANAGER` 死亡属于原生胜利清理。只在连续编号的单选对白、唯一 PROCEED、随后的剧情死亡与完整 end 都符合时归一化多出的一行对白；不生成剧情训练样本，仍必须核对原生胜利和最终状态。更长的原生对白或其他分支不在此支持范围。

## 验证和版本证据

- 原生引擎构建成功：0 错误、4 条现有警告。
- 完整测试套件：273 通过、1 跳过；随后新增的报告完整性测试另有 5 项通过。
- mypy、Ruff、主仓库和子仓库 diff 空白检查通过。
- 全批报告核对原始日志哈希、100 条结果唯一性、转换器及引擎指纹一致性、样本数量、配置一致性、排除来源零样本和观察中无 `replay_evidence`。
- 按玩家或种子相连分组：22 个独立组，固定随机种子 42，29 条训练轨迹、7 条验证轨迹。词表仅从训练观察和固定目录构建；全量 7,741 个样本通过编码及合法动作往返审计。

机器证据：[逐条验收](replay-v1-100.json)、[数据划分](replay-v1-split.json)、[编码审计](replay-v1-encoding.json)、[引擎源码指纹](replay-v1-engine.json)。固定输入见 [manifest](../../data/replay-manifest-v1.json)，配置见 [profiles](../../data/replay-profiles-v1.json)。逐条验收记录未压缩原始日志和样本 SHA256，以及转换器和实际 DLL 指纹。

使用游戏 build 24724944、.NET 9.0.20。引擎基准提交为 `42a868173c0ab04836778c51786c48d53c45be13`，包含尚未提交的本地修改；源码指纹与实际 DLL 指纹才代表本轮运行版本，单独检出该提交不能复现。验收运行当时未创建提交或发布仓库。随后按用户要求将同一引擎源码提交为 `fdd1a3e`；已核对全部 C# 源码哈希与本次证据一致，保留原始运行 provenance。

## 本地复现

从项目根执行，先按 README 准备游戏依赖并构建当前引擎。固定 manifest 引用已有 `.local/bootstrap-100/raw/` 原始文件，必须保留这些文件，且哈希应一致；不应重新抽取“最新 100 条”代替本批输入。原始游戏 DLL、日志与生成样本没有纳入版本控制。

```sh
mkdir -p .local/replay-v1-2026-10-04
cp data/replay-manifest-v1.json .local/replay-v1-2026-10-04/manifest.json
export AUTOSPIRE_DOTNET="$PWD/.local/dotnet-runtime/dotnet"
export AUTOSPIRE_ENGINE="$PWD/vendor/sts2-cli"
export UV_CACHE_DIR=.local/uv-cache
uv run --project . python scripts/convert_replays.py \
  --dataset .local/replay-v1-2026-10-04 --engine vendor/sts2-cli \
  --profiles data/replay-profiles-v1.json
uv run --project . python scripts/report_replays.py \
  --dataset .local/replay-v1-2026-10-04 --output .local/replay-v1-report.json
uv run --project . python scripts/audit_replay_encoding.py \
  --dataset .local/replay-v1-2026-10-04 \
  --split docs/validation/replay-v1-split.json --output .local/replay-v1-encoding.json
```

V1 表示当前约定范围内的转换、筛选和审计闭环完成，不表示所有日志或游戏机制均已支持，也不表示模型已具备自主通关能力。
