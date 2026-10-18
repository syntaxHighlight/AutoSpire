# 04 精简传输验证（2026-10-17）

`compact_v1` 是显式协商的传输选项，默认仍为 `full`。EngineClient 在 ready 宣告版本后、start 之前独立握手；IR start 与游戏摘要不改变。原生浅复制响应，移除顶层重复 state，saved_projection 首次发布内容、后续引用。Python 在原有 decision_response 前还原完整逻辑 frame，协议元数据不进入验收或模型观察。

普通和 reconstruction 描述保留各自身份，内容可按 SHA-256 共享。引用绑定 session、generation、descriptor kind 和 id/epoch/save_generation/save/build 等字段。保存代次/epoch 改变时重置；当前响应未引用的内容即时淘汰，控制响应/会话结束/transfer 后需要重新发布。native 最多四类描述，decoder 上限八项、8 MiB UTF-8内容；超大 native 内容保持完整 inline，不截断、不产生悬空引用。新进程没有旧表，恢复包不依赖构建进程缓存。

缓存只保存已经校验 SHA-256 和 JSON 结构的不可变原始 JSON；每帧使用标准 JSON 解码器物化独立对象。第一次使用 deepcopy 的变体在正常路径慢约0.5秒，记录为 deepcopy-regression.json；改成 json.loads 后物化成本约0.26秒（原0.75秒），消费者修改旧帧不会污染后续内容。没有增加依赖。

## 实测结果

现有冻结确定 IR，原生单进程/单CPU，full/compact三轮交错，逐轮 fresh 进程，所有验收摘要与冻结构建相同。完整记录与复现脚本见 results.json、measure.py、identity.json；未保存原始 wire。

| 路径 | full字节 | compact字节 | 降幅 | 缓存峰值UTF-8内容 | 原生进程 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 858动作胜利 | 96,754,019 | 约51,971,800 | 46.3% | 111,389字节／2项 | 1 |
| 865动作、含transfer | 110,242,896 | 55,925,430 | 49.3% | 160,527字节／2项 | 2（先退役再启动） |

正常路径 full 墙钟5.843/4.710/4.748秒，compact为5.259/5.080/4.664秒；transfer full6.937秒、compact6.891秒。**没有稳定总耗时提升证据，因此不默认启用，不把带宽减少说成总提速。** 初轮冷启动差异也不能用作收益。

compact native投影编码累计约0.02秒，Python解码/物化约0.26秒；transfer约0.33秒。native计时不含最终JSON序列化/写管道，Python decoder含内部content JSON解析，与json_loads统计重叠，不能相加。缓存大小是UTF-8内容量，不冒充Python对象RSS；总量由8MiB硬上限控制。

## 检查

- 先写外部协议测试，缺模块红；实现后14条Python协议/客户端边界通过，覆盖缺失内容、SHA损坏、错误session/generation/epoch/kind、表淘汰、新进程、共享内容独立描述、消费者修改、边界上限、协商顺序。
- native full/compact：完整操作、capture→restore以及两个fresh进程验收摘要一致。
- native跨会话：同进程两次新会话与full公开状态、完成回执、全部保存内容相同；只沿用既有save_identity对save_time/start_time/run_time的规范化，不修改验收规则。会话结束缓存归零。
- 真实865动作路径full/compact各产生两次进程启动，说明transfer后新表独立工作，最终摘要严格一致。
- 新模块、EngineClient、新测试 strict mypy、ruff通过；既有wire/automatic/run-reuse组合50项Python测试通过（增加共享内容用例后为51项）。native最终15项通过，其中两个集成测试；之后追加共享内容纯Python用例单独通过。
- .NET构建0错误、10条其他既有文件警告。旧baseline DLL与运行时未修改。

主代理负责将profile参数接入构建/验收/host/config并做最终整合；所有默认值保持full。三轮数字仅覆盖固定路径，完整40/24与构建成本归任务11。
