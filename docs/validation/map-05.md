# 05：地图编码与路线选择

验证日期：2026-10-02。固定 build 24724944 和项目隔离引擎补丁。

真实普通路线证据在 `tests/fixtures/map.json`：观察导出 64 个可见节点，编码当前与已访问状态、有向连接及坐标，选定节点后进入真实战斗。没有导出问号节点背后的遭遇或未来事件结果。

节点重排以及向原始节点注入隐藏遭遇字段不改变规范化观察。最后一行到 Boss 的连通关系也有测试。节点引用使用章节和坐标，引用本身不作为 embedding，坐标是独立有意义的属性。

源码调查发现上游 MapSelectState 仅使用 Children，遗漏 Winged Boots 的自由旅行选项。补丁通过游戏的 MapTravel.GetTravelablePointsFrom 和特殊 Boss 转场规则生成候选，并同步原始 choices 与动作前缀。真实受控测试验证了：获得 Winged Boots 后，下一行所有节点可选；非相邻节点能成功进入且成为当前节点。

该测试使用 debug enter_room/leave_room 隔离路线规则，不是自然完成前一场战斗的通关轨迹。

```sh
uv run --project . pytest tests/test_map.py -q
AUTOSPIRE_ENGINE=.local/wuhao21-sts2-cli-084d1aa \
  uv run --project . pytest tests/test_engine_integration.py -k winged -q
```

地图快照只包含当前章节的可见结构。后续章节的未揭示地图不进入模型；可旅行集合由当前引擎状态计算，而非模型预测。
