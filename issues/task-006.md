---
id: task-006
title: 修复 Dockerfile、Bootstrap/Colab 脚本、CI 工作流与 build_campaign.py
status: done
depends_on: []
category: bug
spec: specs/v1-post-review-remediation.md
---

## 目标

修复镜像烟雾测试、预检脚本、Colab 缓存发布、GitHub Actions 工作流及 `build_campaign.py` 的构建与验证缺陷（对应 `SC-21`）。

## 独占文件边界

- `Dockerfile`
- `scripts/{env_defaults,prepare_colab}.sh`
- `.github/workflows/*.yml`
- `vendor/spire-sim/tools/build_campaign.py`

## 验收条件

- [ ] `Dockerfile` 与 `scripts/env_defaults.sh` 修正 `autospire.engine.native_ext` -> `autospire.engine.native`、`autospire.engine.session` -> `autospire.engine`。
- [ ] `scripts/prepare_colab.sh` 兼容 `_spire_native.so` 为普通文件或软链。
- [ ] `.github/workflows/cleanup-ghcr.yml` 改用 `github.repository` 提取包名并为 `gh api --paginate` 添加 `--slurp` 展平分页。
- [ ] `.github/workflows/{ci,native-release,docker}.yml` 修正 `Cargo.lock` 缓存路径与输入哈希、将 `env_defaults.sh` 纳入 `bash -n`、`sync-ui.sh` 后校验 `git diff --exit-code`、为 `docker.yml` `resolve-matrix` 设置 `permissions: contents: read`。
- [ ] `build_campaign.py` 使 `_verify_native` 使用指定 `release_dir`，`_download_prebuilt` 增加超时与临时 staging 目录，容器内 `--allow-unstamped` 不盲目复用过期 `.so`。

## 验证入口

- `bash -n scripts/env_defaults.sh scripts/bootstrap.sh scripts/prepare_colab.sh deploy/dashboard-worker/sync-ui.sh`
- `python3 vendor/spire-sim/tools/build_campaign.py --print-native-key`
