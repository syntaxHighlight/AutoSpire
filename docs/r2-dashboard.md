# Cloudflare R2 / S3 统一存储与在线训练面板

通过内置 `boto3` S3 客户端与 Cloudflare R2（或任意 S3 兼容对象存储），可以把 **AutoDL、Colab 与本机** 的检查点、日志归档、评估、基准测试和实时面板统一到同一个私有对象存储桶中，无需安装 `rclone`，并由单文件 Cloudflare Worker 提供随时可访问的在线训练面板。

## 1. 准备 R2 存储桶与环境变量

1. 在 Cloudflare 控制台创建一个 R2 存储桶（例如 `autospire`），并生成具备该存储桶读写权限的 **R2 API Token**（Access Key ID 与 Secret Access Key）。
2. 在运行机器（AutoDL、本机或发起 Colab 的控制端）注入以下环境变量，或写入仓库根目录的 `.env`（**切勿写入镜像或提交到 Git**）：

```sh
export AUTOSPIRE_STORAGE="s3://autospire"
export AUTOSPIRE_S3_ENDPOINT="https://<你的 Account ID>.r2.cloudflarestorage.com"
export AUTOSPIRE_S3_ACCESS_KEY_ID="<你的 Access Key ID>"
export AUTOSPIRE_S3_SECRET_ACCESS_KEY="<你的 Secret Access Key>"
# 可选，Cloudflare R2 默认为 auto
# export AUTOSPIRE_S3_REGION="auto"
```

## 2. 各平台运行命令

- **AutoDL 容器**：
  ```sh
  autospire --storage s3://autospire train R1
  autospire --storage s3://autospire resume R1
  autospire --storage s3://autospire eval R1 --count 32 --greedy
  autospire --storage s3://autospire bench online autodl-route-b-01 --rounds 10 --fixed-openings --gpu-telemetry
  ```
- **Colab（跳过 Google Drive 授权，全自动无人值守）**：
  只要本机已设置上述 `AUTOSPIRE_STORAGE` 和 `AUTOSPIRE_S3_*`（可直接写入 `.env`）或显式传 `--storage s3://autospire`，`autospire` 会自动跳过 `colab drivemount` 并将 `AUTOSPIRE_S3_*` 透传到 VM：
  ```sh
  uv run --no-default-groups autospire --gpu G4,A100,L4 --storage s3://autospire resume R1
  ```
- **本机**：无需额外安装工具，直接用 `--storage s3://autospire`（或 `.env` 默认值）即可参与续训、评估和存储管理。

- **管理存储与清理面板**（统一通过 `autospire storage`，自动读取 `.env`）：
  ```sh
  # 列出所有实验、基准与面板条目
  uv run --no-default-groups autospire storage ls

  # 仅从在线面板移除某条曲线（保留检查点）
  uv run --no-default-groups autospire storage rm-panel <panel-key>

  # 删除实验及元数据中明确归属该实验的面板，保留名称前缀相同的其他实验
  uv run --no-default-groups autospire storage rm <实验名> --yes

  # 删除某次基准归档及面板条目
  uv run --no-default-groups autospire storage rm-bench <输出名> --yes
  ```

### 对象存储目录布局与同步频率

- 远端检查点跳过 `round-0` 初始随机权重上传，周期同步默认每 30 分钟一次，保留最近 2 份完整副本。课程晋级、训练结束和中断保存可立即同步。评估和续训共用恢复时选定的完整轮次与配置，独立评估不改写检查点。
- 在线面板快照由后台线程默认每 120 秒节流推送一次（启动、评估与检查点同步时立即刷新）。

| 前缀 | 内容 |
|---|---|
| `experiments/<exp>/checkpoints/round-<N>/` | 完整检查点（先传 `model.safetensors` / `optimizer.safetensors`，最后传 `checkpoint.json`，保留最近 2 份） |
| `experiments/<exp>/runs/<run_id>/` | 结束时归档的 `events.jsonl.gz`、`gpu-summary.json`、`version.json` |
| `experiments/<exp>/eval/<run_id>/` | 留出评估结果 |
| `bench/<name>/` | 基准摘要与遥测 |
| `dashboard/meta/<run_key>.json` | 面板列表页单条元数据（~1–2 KB，各实验独立写入无竞态） |
| `dashboard/runs/<run_key>.json.gz` | 面板列式数值快照（2560 轮约 100–250 KB，训练期后台节流更新） |

## 3. 部署 Cloudflare Worker 在线面板

[deploy/dashboard-worker](../deploy/dashboard-worker/) 与本地 `autospire dashboard` 共用同一份 [dashboard_ui.html](../src/autospire/training/dashboard_ui.html)。

```sh
cd deploy/dashboard-worker
./sync-ui.sh
# 使用 Cloudflare CLI (cf) 或 Wrangler 部署（先确保 wrangler.jsonc 中 bucket_name 与你的 R2 桶名一致）
npx wrangler deploy
```

- 建议在 Cloudflare Zero Trust 中为该 Worker 域名配置 **Cloudflare Access**（邮箱验证码或 GitHub 登录），即可在手机和电脑浏览器免密安全查看所有实验。
- 每次修改 `src/autospire/training/dashboard_ui.html` 后，运行 `./sync-ui.sh` 再重新部署即可同步前端。
