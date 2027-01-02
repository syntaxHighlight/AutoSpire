# Cloudflare R2 / S3 统一存储与在线训练面板

通过内置 `boto3` S3 客户端与 Cloudflare R2（或任意 S3 兼容对象存储），可以把 **AutoDL、Colab 与本机** 的检查点、日志归档、评估、基准测试和实时面板统一到同一个私有对象存储桶中，无需安装 `rclone`，并由单文件 Cloudflare Worker 提供随时可访问的在线训练面板。

## 1. 准备 R2 存储桶与环境变量

1. 在 Cloudflare 控制台创建一个 R2 存储桶（例如 `autospire`），并生成具备该存储桶读写权限的 **R2 API Token**（Access Key ID 与 Secret Access Key）。
2. 在运行机器（AutoDL、本机或发起 Colab 的控制端）通过环境变量或仓库根目录的 `.env` 提供设置。下面的示例使用 `.env` 格式。请限制文件的读取权限，避免把凭据写进 shell 历史、镜像或 Git。

```dotenv
AUTOSPIRE_STORAGE=s3://autospire
AUTOSPIRE_S3_ENDPOINT=https://<你的 Account ID>.r2.cloudflarestorage.com
AUTOSPIRE_S3_ACCESS_KEY_ID=<你的 Access Key ID>
AUTOSPIRE_S3_SECRET_ACCESS_KEY=<你的 Secret Access Key>
# 可选，Cloudflare R2 默认为 auto
# AUTOSPIRE_S3_REGION=auto
```

同一个桶内可以用 `s3://autospire/team/a` 这样的前缀隔离实验。下文所有对象键都相对于这个存储根。子命令上的 `--storage` 优先于环境变量和 `.env`。删除前用相同的 `--storage` 运行 `storage ls` 核对目标。

若希望将**检查点存储**与**在线面板推送**解耦，可单独指定 `--dashboard-storage`（或环境变量 `AUTOSPIRE_DASHBOARD_STORAGE`）：

```sh
# 检查点存在本地数据盘，仅把轻量曲线快照实时推送到 R2 在线面板
autospire train R1 --storage /root/autodl-tmp/AutoSpire --dashboard-storage s3://autospire

# 检查点存 S3，但显式关闭在线面板推送
autospire train R1 --storage s3://autospire --dashboard-storage none
```

## 2. 各平台运行命令

- **AutoDL 容器**：
  ```sh
  autospire train R1 --storage s3://autospire
  autospire resume R1 --storage s3://autospire
  autospire eval R1 --storage s3://autospire --count 32 --greedy
  autospire bench online autodl-route-b-01 --storage s3://autospire --rounds 10 --gpu-telemetry
  ```
- **Colab** 使用 S3 时跳过 Google Drive 授权。控制端通过临时文件传递上面列出的四项 S3 设置，VM 在 Git 检出前读完并清理文件，最终运行 `autospire` 时才将设置加入进程环境。只选择可信的会话和 `--ref`。详见[跨机续训](colab.md#持久化与跨机续训)。
  ```sh
  uv run --no-default-groups autospire resume R1 --gpu G4,A100,L4 --storage s3://autospire
  ```
- **本机**：无需额外安装工具，直接用 `--storage s3://autospire`（或 `.env` 默认值）即可参与续训、评估和存储管理。

- **管理存储与清理面板**（统一通过 `autospire storage`，自动读取 `.env`）：
  ```sh
  # 列出所有实验、基准与面板条目
  uv run --no-default-groups autospire storage ls

  # 实时跟踪指定实验的远端训练进度与指标
  uv run --no-default-groups autospire storage watch <实验名> --storage s3://autospire

  # 仅从在线面板移除某条曲线（保留检查点）
  uv run --no-default-groups autospire storage rm-panel <panel-key>

  # 删除实验及元数据中明确归属该实验的面板，保留名称前缀相同的其他实验
  uv run --no-default-groups autospire storage rm <实验名> --yes

  # 删除某次基准归档及面板条目
  uv run --no-default-groups autospire storage rm-bench <输出名> --yes
  ```

### 对象存储目录布局与同步频率

- 评估面板区分课程胜率与固定面板胜率。课程表列出各角色当前前沿进阶、有效终局数、晋级/冷却/回退状态及预览统计。比较跨轮策略强度时需保持评估进阶一致。
- 远端检查点跳过 `round-0` 初始随机权重上传，周期同步默认每 64 轮一次（`checkpointEveryRounds: 64`），滚动保留最近 2 份完整副本，并每 1024 轮永久归档一份里程碑检查点（`checkpointArchiveEveryRounds: 1024`）。角色升阶、训练结束和中断保存可立即同步。评估和续训共用恢复时选定的完整轮次与配置，独立评估不改写检查点。
- 在线面板快照由后台线程默认按每 32 轮（`dashboardEveryRounds: 32`）或 180 秒上限节流推送一次（启动、评估与检查点同步时立即刷新）。

| 前缀 | 内容 |
|---|---|
| `experiments/<exp>/checkpoints/round-<N>/` | 完整检查点（先传 `model.pt` / `ema_model.pt`（若启用 EMA）/ `optimizer.pt`，最后传 `checkpoint.json`，保留最近 2 份） |
| `experiments/<exp>/runs/<run_id>/` | 结束时归档的 `events.jsonl.gz`、`gpu-summary.json`、`version.json` |
| `experiments/<exp>/eval/<run_id>/` | 留出评估结果 |
| `bench/<name>/` | 基准摘要与遥测 |
| `dashboard/meta/<run_key>.json` | 面板列表页单条元数据（~1–2 KB，各实验独立写入无竞态） |
| `dashboard/runs/<run_key>.json.gz` | 面板列式数值快照（2560 轮约 100–250 KB，训练期后台节流更新） |
| `dashboard/models/<run_key>.json` | 面板模型结构预览 JSON（由 `preview.py` 生成，供 `/api/model-preview/<run>.json` 读取，需 Access 鉴权） |

## 3. 部署 Cloudflare Worker 在线面板

[dashboard/](../dashboard/) 是独立的 `Vite + React + TypeScript` 前端与 Cloudflare Worker 子包，构建时直接读取仓库根目录的 [configs/dashboard.json](../configs/dashboard.json) 输出静态产物至 `dashboard/dist/`（不入库）。

### 自动部署（推荐）

[Deploy Dashboard Worker](../.github/workflows/deploy-dashboard.yml) 在 `main` 分支改动涉及 `dashboard/**` 或 `configs/dashboard.json` 时自动运行类型检查、UI 与 Worker 单测、构建静态包并部署到 Cloudflare。在 GitHub 仓库的 **Settings → Secrets and variables → Actions** 配置以下两个 Secret 即可生效（未配置时 `push` 自动退化为 `--dry-run` 检查，不会破坏提交）：

- `CLOUDFLARE_API_TOKEN`（具备 Workers Scripts Edit 权限）
- `CLOUDFLARE_ACCOUNT_ID`

### 手动部署与本地开发

在 [wrangler.jsonc](../dashboard/wrangler.jsonc) 里把 `r2_buckets` 中的 `bucket_name` 设为实际桶名，`vars.AUTOSPIRE_STORAGE` 设为与训练端相同的完整 URI。例如桶名为 `autospire`、存储根为 `s3://autospire/team/a` 时，面板从 `team/a/dashboard/meta/` 和 `team/a/dashboard/runs/` 读取。Worker 通过桶绑定访问对象，无需设置 S3 凭据。

```sh
cd dashboard
npm ci
npm run build
npx wrangler deploy
```

本地前端开发时可在 `dashboard/` 下直接运行 `npm run dev`（默认将 `/api/*` 代理到线上 Worker，或通过 `AUTOSPIRE_DASHBOARD_API` 指向本地 `wrangler dev`）。

- 建议在 Cloudflare Zero Trust 中配置 **Cloudflare Access**（支持 GitHub、Google 或邮箱一次性验证码）：
  - **推荐做法（公开曲线、保护产物与档案）**：在 Cloudflare Zero Trust → **Settings → Authentication** 接入 GitHub OAuth App，然后为路径 `你的面板域名/api/checkpoint*`（确保同时覆盖 `/api/checkpoints`、`/api/checkpoint-file` 与 `/api/checkpoint-auth`）创建 Access Application（白名单填允许访问的 GitHub 账号/邮箱）。在 Worker 控制台（Settings → Variables and Secrets，推荐设为 **Secret**；`wrangler.jsonc` 已启用 `"keep_vars": true` 防止 CI 部署清空控制台变量）配置 `CF_ACCESS_TEAM_DOMAIN`（如 `<team>.cloudflareaccess.com`）与 `CF_ACCESS_AUD`（该 Access Application 的 Application Audience Tag），Worker 将通过 `https://<CF_ACCESS_TEAM_DOMAIN>/cdn-cgi/access/certs` JWKS 校验 `cf-access-jwt-assertion` 请求头或 `CF_Authorization` Cookie 中的 RS256 签名与 `aud`/`iss`/`exp`/`nbf` 声明；未配置或校验失败时默认 fail-closed（`/api/checkpoint*` 与 `/api/model-preview/*` 返回 401，`/api/series` 剥离 `adjustments` 并标记锁定，前端展示模糊骨架与 GitHub 登录解锁）。`wrangler.jsonc` 默认保持 `"workers_dev": true` 以便 `*.workers.dev` 开箱可用；若仅通过自定义域名对外提供服务，可在 `wrangler.jsonc` 中将其改为 `"workers_dev": false`。
  - **模型结构面板**：面板消费 `/api/model-preview/<run>.json`（由 `preview.py` 生成的单一权威 JSON，含 `subnodes` 子结构），打开页面时通过动态 `import()` 懒加载内置 `elkjs` 计算层级复合图正交布局（不可用时自动回退到内置分层布局），内置拖拽平移/滚轮缩放视口、暗/亮主题自适应、子图原位展开收起、参数占比条与节点属性检查器，并支持一键导出结构 JSON。
