---
id: task-005
title: 加固 Cloudflare Dashboard Worker JWT 鉴权并修复本地/远端面板与文档
status: done
depends_on: []
category: bug
spec: specs/v1-post-review-remediation.md
---

## 目标

修复 Dashboard Worker 鉴权漏洞与 Range 边界、本地/远端预览发布与容错、前端交互及文档一致性（对应 `SC-10`, `SC-11`, `SC-12`, `SC-20`）。

## 独占文件边界

- `deploy/dashboard-worker/**`
- `src/autospire/training/{dashboard,dashboard_publish,run_metrics}.py`
- `src/autospire/training/dashboard_ui.html`
- `configs/dashboard.json`
- `docs/r2-dashboard.md`
- `tests/autospire/test_dashboard.py`, `tests/autospire/test_model_preview.py`

## 验收条件

- [ ] `wrangler.jsonc` 设置 `"workers_dev": false`；`index.mjs` 对 `cf-access-jwt-assertion` 执行真实 JWKS RS256 签名与 `aud`/`iss`/`exp` 校验，收紧 `SAFE_ARCHIVE_FILE`，修复 `handleCheckpointFile` `Content-Range` 边界，并补充完整单测。
- [ ] `dashboard.py` URL 解码 `/api/model-preview/<run>.json`、补传 `vocabulary_sizes` 与 `allow_nan=False`。
- [ ] `dashboard_publish.py` 修复 `publish_model_preview_from_remote` 使用 `list_prefixes` 读取 `round-N/checkpoint.json`、允许预览上传失败重试、捕获 `zlib.error`/`TypeError` 并保护 `close()` 回退调用。
- [ ] `run_metrics.py` 修复 `max_points=2` 除零、稀疏序列越界与 `_ingest_started` `_finite()` 过滤。
- [ ] `dashboard_ui.html` 与 `configs/dashboard.json` 修复 `Object.hasOwn(CHAR_COLORS, ch)`、空 `config` 保留下载页签、`?open_checkpoints=` 刷新主图、DAG 缩放与 `by_progress/*/critic_count` 路由，并运行 `sync-ui.sh` 同步至 `deploy/dashboard-worker/public/`。
- [ ] `docs/r2-dashboard.md` 同步更新 `.pt` 后缀、`dashboard/models/`、Access JWT 配置与 Dagre 说明。

## 验证入口

- `node --test deploy/dashboard-worker/test/*.test.mjs && bash deploy/dashboard-worker/sync-ui.sh && AUTOSPIRE_DEVICE=cpu uv run --project . --locked python -m pytest -q tests/autospire/test_dashboard.py tests/autospire/test_model_preview.py`
