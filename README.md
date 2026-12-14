# DiffusionStation for DGX

> 面向 NVIDIA DGX 的扩散模型一站式数据清洗、自动标注与分布式微调中心。  
> *An all-in-one labeling, deduplication, dataset packaging, and distributed training hub built for Diffusion models on NVIDIA DGX.*
>
> *Independent open-source project built for NVIDIA DGX systems; not affiliated with or endorsed by NVIDIA.*

**DiffusionStation for DGX** 将扩散模型微调的完整链路整合进同一套 Web 工作台与轻量物理机编排代理（`train-agent`）：从原始视频/图片素材抽帧、感知哈希自动去重、多协议 VLM 自动标注与 Token 成本追踪，到无压缩 WebDataset `.tar` 分片导出、双机 DGX Spark 200GbE 分布式预缓存与 LoRA 训练、中间采样验收及 ComfyUI 兼容 LoRA 资产发布。

---

## 核心特性

- **视频抽帧与感知哈希去重**：支持磁盘目录可视化浏览、FFmpeg 按帧间隔抽帧、多进程 pHash 计算与自动去重，并在图册中实时调试去重阈值。
- **多协议 VLM 批量标注与成本观测**：支持 [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)、[Anthropic Messages](https://platform.claude.com/docs/en/api/messages/create) 和 [Gemini generateContent](https://ai.google.dev/api/generate-content)；内置系统提示词模板、可选参考图、前缀缓存预热，以及按任务汇总的请求明细与 Token 缓存命中统计。API Key 使用 [Fernet](https://cryptography.io/en/stable/fernet/) 加密存储在本地 SQLite 中。
- **解耦的数据集快照**：以磁盘原图与同名 `.json` sidecar 为真源，支持质量过滤预览、触发词注入与流式打包无压缩 WebDataset `.tar` 分片，一份数据集可衍生多套不同分辨率的离线缓存。
- **双机 DGX Spark 分布式训练编排（`train-agent`）**：
  - 物理机部署轻量 Master / Worker 同源守护进程（不装 PyTorch/CUDA，严禁 Docker-in-Docker），仅计算任务运行在短生命周期容器内，退出即释放统一内存。
  - 基于 ConnectX-7 200GbE 直连实现对称只读 `rsyncd` 同步、私有 Docker Registry 分发与 PyTorch 静态 Rendezvous（RoCEv2 NCCL）。
  - 内置七阶段任务状态机、双机租约与 Watchdog 异常恢复。
- **模型 × 后端二维可插拔与 LoRA 资产发布**：通过 `ModelProfile` × `TrainerBackend` 解耦“训什么模型”与“用什么框架训”（首发适配 MiniMax H3-Image 33.1B + `DiffSynth-Studio`）；支持中间验证出图预览、正式 LoRA 归档（含 ComfyUI 键名转换与 `.alpha` 校验）及一键硬链接发布。

---

## 目录结构

```text
.
├── server/          # FastAPI 后端、SQLite 数据层、任务调度、VLM 标注与训练控制面接口
├── webui/           # React + TypeScript + Vite 工作台（切片、标注、训练）
├── train-agent/     # 物理机分布式训练编排代理（Master/Worker 同源）、插件体系与 Docker 训练镜像
├── docs/            # 功能需求归档与接口/实现说明
├── knowledge/       # 扩散模型标注规范 SOP、LoRA 训练指南与双机 DGX Spark 架构协议设计
├── config.toml      # 去重阈值与并发 Worker 基础配置
├── .env.example     # 服务端环境变量模板（本地复制为 .env，严禁提交）
├── start.bat        # Windows 一键启动开发服务脚本
└── CONTRIBUTING.md  # 代码提交、安全隐私红线与协作守则
```

---

## 快速开始

### 1. 环境准备

- **Python 3.12+**
- **Node.js 20.19+ / 22.13+ / 24+**
- **FFmpeg**（可选；未配置 `APP_FFMPEG` 时优先使用系统 FFmpeg，其次使用 `imageio-ffmpeg`）
- **Docker + NVIDIA Container Toolkit**（仅运行 `train-agent` 分布式训练节点时需要）

### 2. 安装依赖与初始化配置

#### Windows（PowerShell）

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r server/requirements.txt
npm --prefix webui ci
npm --prefix webui run build

if (-not (Test-Path .env)) { Copy-Item .env.example .env }
New-Item -ItemType Directory -Force data/input | Out-Null
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
```

#### Linux / macOS

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r server/requirements.txt
npm --prefix webui ci
npm --prefix webui run build

cp -n .env.example .env
mkdir -p data/input
./.venv/bin/python -c "import secrets; print(secrets.token_urlsafe(32))"
```

编辑本地 `.env`（已被 `.gitignore` 忽略），填入管理员登录密码 `APP_PASSWORD` 与上面生成的随机令牌 `APP_TOKEN`。

### 3. 启动工作台

- **Windows 开发模式**：双击根目录 `start.bat`，自动启动 FastAPI（`127.0.0.1:8000`）与 Vite 前端（`127.0.0.1:8200`）。
- **跨平台单进程生产模式**（构建完 `webui/dist` 后由 FastAPI 直接托管前端与 API）：

```bash
./.venv/bin/python -m uvicorn server.app.main:app --host 127.0.0.1 --port 8000
```

- **前端开发模式**（在后端运行的同时另开终端）：

```bash
npm --prefix webui run dev
```

前端开发服务监听 `8200` 端口并将 `/api` 代理到同机 `8000` 端口（可通过 `API_PROXY_TARGET` 覆盖）。

登录后，在「切片」中创建抽帧任务并查看图片，在「标注」中创建标注任务并查看结果。「训练」下设「训练中心」和「模型管理」。桌面端点击左下角「主题色」，手机端点击右上角调色板，即可更换默认蓝色。所选颜色保存在当前浏览器中。

运行 `npm --prefix webui run typecheck` 可单独检查 TypeScript 类型，`npm --prefix webui run lint` 检查代码和 React Hooks。`npm --prefix webui run build` 会先检查类型，再生成 `webui/dist`。

### 4. 部署双机 DGX 分布式训练代理（可选）

在 Master（如 Spark-0）和 Worker（如 Spark-1）物理机上安装 `train-agent`：

```bash
python3 -m venv /opt/train-agent/.venv
/opt/train-agent/.venv/bin/pip install -e ./train-agent
```

随后按节点角色分别复制模板并填写实机网卡、路径与共享密钥（**切勿将实机配置提交到 Git**）：

- `train-agent/agent.master.toml.example` → `/etc/train-agent/agent.toml`（Master）
- `train-agent/agent.worker.toml.example` → `/etc/train-agent/agent.toml`（Worker）
- `train-agent/deploy/rsyncd.master.conf.example` / `rsyncd.worker.conf.example`
- `train-agent/deploy/train-agent.service`（按实际 Linux 用户名修改 `User=`）

并在服务端 `.env` 中启用 `TRAIN_AGENT_URL`、`TRAIN_AGENT_TOKEN` 及 `/srv/*` 相关路径。完整拓扑、通信协议与容器契约请参阅 [双机 DGX Spark + DiffSynth-Studio 分布式训练架构与协议设计](knowledge/双机DGX-Spark_DiffSynth-Studio分布式训练架构与协议设计.md)。

---

## 配置说明

### `config.toml`

- `[deduplication].hamming_threshold`：自动去重汉明距离阈值（`0–64`，默认 `3`）。
- `[workers].video_extract_max_running` / `image_caption_max_running`：各类任务并发上限（`1–8`，默认 `1`）。
- `[workers].ffmpeg_max_parallel` 控制每个切片任务同时抽帧的视频数（`1–8`，默认 `1`）。单个视频只启动一个 FFmpeg 进程。修改后重启后端生效。

同时运行的 FFmpeg 进程最多有 `video_extract_max_running × ffmpeg_max_parallel` 个。多视频任务可保持切片任务数为 `1`，将 `ffmpeg_max_parallel` 设为 `2`，用同一批视频比较后端日志里的抽帧、pHash 和去重耗时。若总耗时增加或内存紧张，调回 `1`。

### 环境变量（`.env`）

| 环境变量 | 必填 | 用途 |
| --- | --- | --- |
| `APP_PASSWORD` | 是 | 工作台单用户管理员登录密码 |
| `APP_TOKEN` | 是 | 固定登录签名令牌（建议使用 `secrets.token_urlsafe(32)` 生成） |
| `APP_INPUT_ROOTS` | 否 | 输入目录选择器的快捷入口列表（Windows 用 `;` 分隔，Linux/macOS 用 `:`） |
| `APP_OUTPUT_ROOTS` | 否 | 允许写入的输出根目录列表，默认 `./data` |
| `APP_DB_PATH` | 否 | SQLite 数据库路径，默认 `./data/tasks.sqlite3` |
| `APP_SCAN_INTERVAL_SECONDS` | 否 | 后台任务扫描间隔（秒），默认 `3` |
| `APP_CONFIG_PATH` | 否 | 可选 TOML 配置文件路径，默认 `config.toml` |
| `APP_COOKIE_SECURE` | 否 | HTTPS 部署时设为 `true`，默认 `false` |
| `APP_FFMPEG` | 否 | 自定义 FFmpeg 可执行文件路径 |
| `TRAIN_AGENT_URL` | 否 | Master `train-agent` HTTP 地址，默认 `http://127.0.0.1:9100` |
| `TRAIN_AGENT_TOKEN` | 否 | 与 Master `agent.toml` 一致的 `server_token` |
| `TRAIN_CALLBACK_BASE_URL` | 否 | 训练进度回调的 Server 地址，默认 `http://127.0.0.1:8000` |
| `TRAIN_MODEL_ROOT` / `TRAIN_DATA_ROOT` / `TRAIN_WORK_ROOT` | 否 | 本地模型、数据集分片与训练工作目录 |
| `LORA_ASSETS_ROOT` / `COMFYUI_LORAS_DIR` | 否 | 正式 LoRA 归档目录与 ComfyUI 硬链接目标目录 |

> **安全提示**：首次在「模型管理」中保存上游 API Key 时，会在数据库同目录生成 `<数据库文件名>.llm-key` 用于 Fernet 加密。请妥善保管并严格限制其访问权限，**绝对不要将其纳入版本控制**。

---

## 文档与知识库

- [功能需求归档（`docs/`）](docs/README.md)
- [模型训练知识库（`knowledge/`）](knowledge/README.md)
  - [动画截图二次元风格标注规范与执行 SOP](knowledge/动画截图二次元风格标注规范与SOP.md)
  - [MiniMax H3-Image（33.1B）二次元风格 LoRA 训练完整指南](knowledge/MiniMax-H3-Image_二次元风格LoRA训练指南.md)
  - [双机 DGX Spark + DiffSynth-Studio 分布式训练架构、通信协议与同步方案设计](knowledge/双机DGX-Spark_DiffSynth-Studio分布式训练架构与协议设计.md)

---

## 贡献与提交守则

在提交代码或发起 Pull Request 前，请务必阅读 [CONTRIBUTING.md](CONTRIBUTING.md)，严格遵守**隐私与密钥保护红线**及 Git 提交规范。
