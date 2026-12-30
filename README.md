# DiffusionStation for DGX

> 面向 NVIDIA DGX 的扩散模型一站式数据清洗、自动标注与分布式微调中心。  
> *An all-in-one labeling, deduplication, dataset packaging, and distributed training hub built for Diffusion models on NVIDIA DGX.*
>
> *Independent open-source project built for NVIDIA DGX systems; not affiliated with or endorsed by NVIDIA.*

**DiffusionStation for DGX** 将扩散模型微调的完整链路整合进同一套 Web 工作台与轻量物理机编排代理（`train-agent`）：从原始视频/图片素材抽帧、感知哈希自动去重、多协议 VLM 自动标注与 Token 成本追踪，到无压缩 WebDataset `.tar` 分片导出、双机 DGX Spark 200GbE 分布式预缓存与 LoRA 训练、中间采样验收及 ComfyUI 兼容 LoRA 资产发布。

---

## 核心特性

- **中英文界面**。顶部语言菜单可选择简体中文、English 或跟随浏览器。切换语言保留页面和输入内容。详见[中英文界面](docs/2026-12-18_中英文界面.md)。
- **视频抽帧与感知哈希去重**：支持磁盘目录可视化浏览、FFmpeg 按帧间隔抽帧、多进程 pHash 计算与自动去重，并在图册中实时调试去重阈值。
- **多协议 VLM 批量标注与成本观测**：支持 [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)、[Anthropic Messages](https://platform.claude.com/docs/en/api/messages/create) 和 [Gemini generateContent](https://ai.google.dev/api/generate-content)；内置系统提示词模板、可选参考图、前缀缓存预热，以及按任务汇总的请求明细与 Token 缓存命中统计。API Key 使用 [Fernet](https://cryptography.io/en/stable/fernet/) 加密存储在本地 SQLite 中。
- **标注集合与训练数据集**。SQLite 保存标注正文、标签、属性与任务进度，原图留在磁盘。可选择多个标注集合做质检、添加触发词并导出无压缩 WebDataset `.tar` 分片。同一数据集可生成多套不同分辨率的离线缓存。
- **双机 DGX Spark 分布式训练编排（`train-agent`）**：
  - 物理机部署轻量 Master / Worker 同源守护进程（不装 PyTorch/CUDA，严禁 Docker-in-Docker），仅计算任务运行在短生命周期容器内，退出即释放统一内存。
  - 基于 ConnectX-7 200GbE 直连实现对称只读 `rsyncd` 同步、私有 Docker Registry 分发与 PyTorch 静态 Rendezvous（RoCEv2 NCCL）。
  - 内置七阶段任务状态机、双机租约与 Watchdog 异常恢复。
  - [预缓存容器按需解包 tar](knowledge/训练数据流与特征缓存/README.md)，只提取本节点待编码图片，退出后清理。图像和标注特征合存在宿主机挂载的缓存中，正式训练无需挂载原数据集。
  - 训练特征缓存显示实时进度、速度和预计剩余时间。图片编码时可以暂停，断电或失败后可[继续原任务，只补缺失或损坏的样本](docs/2026-12-15_训练特征缓存进度与断点续跑.md)。
- **模型 × 后端二维可插拔与 LoRA 资产发布**：通过 `ModelProfile` × `TrainerBackend` 解耦“训什么模型”与“用什么框架训”（首发适配 MiniMax H3-Image 33.1B + `DiffSynth-Studio`）；支持中间验证出图预览、正式 LoRA 归档（含 ComfyUI 键名转换与 `.alpha` 校验）及一键硬链接发布。

---

## 目录结构

```text
.
├── server/          # FastAPI 后端、SQLite 数据层、任务调度、VLM 标注与训练控制面接口
│   └── skill/       # MCP 工具 get_usage_doc 默认返回的使用指南 skill.md
├── webui/           # React + TypeScript + Vite 工作台（切片、标注、训练）
├── train-agent/     # 物理机分布式训练编排代理（Master/Worker 同源）、插件体系与 Docker 训练镜像
├── docs/            # 功能需求归档与接口/实现说明
├── knowledge/       # 扩散模型标注规范 SOP、LoRA 训练指南与双机 DGX Spark 架构协议设计
├── config.toml      # 去重阈值、并发 Worker 和图片缓存容量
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

后端通过 Peewee 管理 SQLite 表结构。升级前请备份数据库及同目录的密钥文件。启动时会在工作进程锁内执行迁移，沿用原来的 `APP_DB_PATH`。详见 [Peewee 数据模型与 SQLite 迁移](docs/2026-12-16_Peewee数据模型与SQLite迁移.md)。

首次升级到[共享图片表](docs/2026-12-26_共享图片表与原位迁移.md)时，工作台会校验并分批登记现有原图，启动时间会随图片总量增加。请先挂载原来的抽帧目录和训练工作目录。原图位置、已有链接和业务编号保持不变。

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

**工作台按管理员账号累计登录失败次数**，所有设备和 IP 共享计数。每输错 3 次密码，依次锁定 5 分钟、30 分钟、5 小时、24 小时，之后每轮锁定 24 小时。工作台一次只校验一个登录请求，其他同时提交的请求可在 1 秒后重试。已登录的设备不受影响。详见[账号登录限流](docs/2026-12-23_登录限流.md)。

左侧依次是「01 切片」「02 标注」「03 训练」。在「切片」创建抽帧任务并查看图片，在「标注 → 标注集合管理」新建集合，再创建标注任务。

右上角可调整主题色和界面语言。点击「管理员」进入系统配置页，在「大模型配置」「提示词模板」和「MCP 密钥管理」之间切换。点击「返回工作台」可回到原页面，退出登录也在管理员页。

| 训练菜单 | 页内功能 |
| --- | --- |
| 训练任务与 LoRA | 训练任务、LoRA 管理、生成记录 |
| 生图验证 | 新建、暂停和继续验证任务，逐图评价、批次对比和 DPO 整组删除 |
| [RL 训练集](docs/2026-12-28_Mask-DPO集合与ZIP导入.md) | 导入和追加离线配对、管理原始样本、恢复误删、下载 ZIP、导出训练数据集 |
| 缓存与数据集 | 训练数据集、验证集合、RL 数据集与缓存、Mask DPO 数据集与缓存 |
| 本地模型管理 | 注册和管理训练用的本地模型 |
| 集群镜像管理 | 集群节点、训练镜像 |

[MOSS-Image-Base 文生图训练](docs/2026-12-30_MOSS-Image-Base离线偏好训练.md)支持 LoRA SFT、离线 Flow-DPO 和 Mask DPO。先用普通图文缓存训练 MOSS LoRA，再从同一基模的原生 Checkpoint 开始偏好训练。单机和双机均可选，每机每个微批次处理 1 张图或 1 对正负样本。使用带 MOSS 能力的新镜像，历史 H3、Qwen 镜像和缓存可保留。

「训练数据集」显示训练特征缓存，「验证集合」显示验证词缓存。选择具体的数据集或集合后，缓存和构建记录会一起筛选，新建缓存时也会默认选中这个来源。

「验证集合」可新建 T2I 集合或图像集合，图像集合支持编辑、单图参考和多图参考。「导入 ZIP」先预检再新建，集合行的下载按钮可导出整组。每条用例是根目录的一个 JSON，原图共用 `images/`，T2I 只含 JSON。详见[使用说明和样例](docs/2026-12-26_图像验证与集合交换.md)。

要在训练中验证编辑或参考生成，先为图像集合生成匹配基模的验证缓存，再到「新建训练 → 中途验证集合」选择它。可展开预览输入顺序，按验证间隔对比各步样图，也可选择是否生成 Step 0 对照图。双机训练可以只让主节点出图或由两台机器分担。详见[训练中途图像验证](docs/2026-12-26_训练中途图像验证.md)。

复用同一组验证样本时，在集合里只写画面描述，保留「使用触发词」勾选。生成缓存时从训练数据集、已发布 LoRA 或 Checkpoint 取词，也可以手填或不添加。无触发词对照可单独取消勾选。已有集合和缓存沿用原文，集合行的剪刀按钮可以[移除旧触发词并另存](docs/2026-12-26_验证集合与LoRA触发词解耦.md)。

**每个 Checkpoint 只能成功发布一次。** 改名或调整版本请编辑已有资产。归档或删除资产后也不能重复发布。已发布的原始权重不能剪枝、覆盖或随训练任务删除。需要从该权重重新训练时，可以新建子任务。

打开「训练 → 生图验证」（`#/training-validation`），点击「新建验证任务」。普通验证和批量生成均先选择权重类型，再选择具体的「已发布的 LoRA」或「训练 Checkpoint」。使用原始 Checkpoint 需要 Master Agent 0.5.0 或以上，直接读取训练权重，无需发布或生成转换文件。选择提示词缓存，设置权重、尺寸、步数、生成节点和镜像。Seed 可沿用每条提示词的原值、全组固定或逐条随机。列表显示生成进度、运行时长和平均生成速度。点击「查看」全屏预览，或勾选多个普通验证任务后点击「对比所选」。旧链接 `#/training/evaluations` 仍可打开此页。详见[单条提示词缓存与 LoRA 独立评测](docs/2026-12-17_单条提示词缓存与LoRA独立评测.md)。

普通验证中，点击已生成的图片即可填写 **0–100 整数质量分**，清空分数后保存即可撤销。分数与通过判定、备注可分别修改。单批预览和多批对比均可按最低分、最高分筛选，包含边界，支持只填一端。设定范围后会排除未评分图片。DPO 素材组仍使用独立的偏好评价。[评分与 MCP 批量修改](docs/2026-12-19_普通LoRA验证图质量评分.md)

在任务行点「暂停」，等状态变为「已暂停」后可点「继续」。普通验证和 DPO 批次都会保留已验收的图片和评价，继续时只排队生成未完成项。删除 DPO 批次时，点该行的垃圾桶并核对整组候选图和标注数量。尚未结束的任务需先停止。详见[验证任务暂停、继续与 DPO 整组删除](docs/2026-12-19_验证任务暂停继续与DPO整组删除.md)。

独立评测可选自动、单机或双机。新建训练时勾选「验证图按训练节点分配并逐张回传」可让两个 DDP 节点同时出图。启用前请按[双机生图部署说明](docs/2026-12-18_双机生图与逐图回传.md)更新两端 Agent、只读输入同步配置和训练镜像。

「新建 DiT 训练」中可分别设置每机 Batch Size 和梯度累积步数。H3 普通 LoRA 训练默认每机 1 张。使用 BF16 基模和[新版多图训练镜像](docs/2026-12-22_自定义训练批量.md)时，720p、1080p、[2K 和 4K 动态长宽比缓存](docs/2026-12-28_H3高分辨率训练.md)均支持每机 1、2、4、8 张。可选范围取决于节点、镜像和缓存样本数。高分辨率训练的内存峰值需实测。双机每机 4 张、累积 1 次时，每次更新使用 8 张图。

「训练任务与 LoRA → 生成记录」（`#/training/generated-images`）汇总训练采样和独立评测，支持按来源、状态、模型、Checkpoint 和 SHA-256 查询。升级前备份数据库、密钥及工作目录，配套更新工作台、WebUI、Master 和 Worker。启动时自动回填历史图片和发布标记，已有的重复发布资产全部保留。[生成记录、单次发布与迁移说明](docs/pending_task/2026-12-18_统一生成图片表与迁移方案.md)

在「训练数据集」列表中点击「删除」并确认，可移除该数据集的导出记录和输出目录，原图和标注会保留。若仍有特征缓存或训练任务引用该数据集，包括历史训练任务，系统会阻止删除。详见[删除训练数据集](docs/2026-12-14_标注集合合并导出与全屏阅览.md#删除训练数据集)。

桌面端点击左下角「主题色」，手机端点击右上角调色板，即可更换默认蓝色。所选颜色保存在当前浏览器中。

### 创建标注任务与管理集合

在「标注 → 标注集合管理」中，点击「新建集合」并填写名称即可创建集合，描述选填。列表支持按名称、描述或 ID 搜索。点击「删除」并确认后，集合会移入回收站，原图和标注都会保留。可在「回收站」中恢复集合。集合有任务排队或运行时，请先暂停任务或等待完成再编辑或删除。

已有标注时，可在「新建集合」中直接[导入 ZIP](docs/2026-12-27_ZIP导入标注集合.md)。将图片和[同名 JSON](webui/public/caption-example.json)打包，子目录会展平，重名图片自动编号。默认跳过没有 JSON 的图片，勾选「允许导入无标注图片」可保留它们并创建空标注。导入不调用模型。

在「标注 → 标注任务」中新建任务时，选择或新建标注集合，填写备注，去掉首尾空白后须为 1–20 个字符。任务列表会显示备注，旧任务可以没有备注。在「图片来源」切换输入方式。

- **服务器目录**。点击「选择任务」使用已完成的抽帧任务结果，或点击「选择目录」浏览服务器文件夹。任务会扫描子目录。
- **[上传 ZIP](docs/2026-12-19_上传ZIP创建标注任务.md)**。选择或拖入本机的 ZIP 压缩包，点击「创建任务」。服务器会解压并标注包内及子目录中的 JPG、JPEG、PNG 和 WebP 图片。压缩包最大 2 GB，解压后的原图保存在首个输出根目录下的 `caption-uploads/<任务 ID>/`。

在「管理员 → 提示词模板」中按用途[创建标注模板](docs/2026-12-24_标注提示词模板分类.md)。单图标注和重新标注使用 `caption` 模板，服务会自动附上示例和 [JSON Schema](docs/2026-12-20_图片标注结构化输出.md)。请选择支持结构化输出的模型和接口。成功后，训练正文只保存 `caption`，评分和理由可在「标注阅览」中查看。旧任务沿用原快照。

创建 DPO 素材组时，每词 1 张可选[固定种子](docs/2026-12-26_单图DPO固定种子.md)，适合比较原图和局部修复图。每词 2–32 张时，同一提示词下的随机种子互不重复。

离线偏好数据请先在「训练 → RL 训练集」[导入 ZIP 或手动新增配对](docs/2026-12-28_Mask-DPO集合与ZIP导入.md)。在「管理配对」中核对图片和提示词，再点「导出训练数据集」。当前配对中有掩码时生成 Mask DPO 快照，全部无掩码时生成普通 Flow-DPO 快照。点击「前往创建缓存」为该快照构建训练特征缓存。之后编辑原始训练集不会影响已导出的快照、缓存和训练任务。

在「训练 → 生图验证」中打开 DPO 素材组，点击「模型评分」或[新建批量标注](docs/2026-12-24_DPO批量自动标注.md)。每次请求带一条原始提示词和全部候选图，模型逐图给出 0–100 分。系统统一规定 JSON 输出格式，评分标准和权重由所选 DPO 模板定义。要使用[细节优先 60/40](docs/2026-12-25_DPO细节优先评分.md)，请先在「管理员 → 提示词模板」创建模板。

模型评分自动保存，无需采纳。可直接修改某张图的分数，重跑模型会保留人工分数。每条提示词的候选图全部有分后，[导出 DPO 数据集](docs/2026-12-22_DPO数据集与训练缓存.md)时自动取最高分和最低分各一张。全同分的条目跳过，0 分也算有效评分。

在「大模型配置 → 添加供应商 / 编辑 → 响应模式」选择[流式响应（SSE）](docs/2026-12-20_供应商流式响应.md)或非流式响应。页面新建供应商默认选择流式，已有供应商升级后仍为非流式。保存后可点击「测试模型」验证接口。

通过 API 从服务器目录创建任务时，须指定顶层 `collection_id`、`input_dir`，在 `params` 中填写 `template_id`、`remark`，可选填 `tags`。使用抽帧任务作为来源时，另传顶层 `source_task_id`。手动选择目录和上传 ZIP 都会逐张按 SHA-256 查找抽帧来源，无法唯一匹配的图片可以独立标注。详见[创建请求示例](docs/2026-12-12_提示词模板与图片标注.md#创建标注任务)。

[标注集合](docs/2026-12-15_标注集合与数据库存储方案.md)按相对路径保存条目。同一集合中，多个任务可沿用同一路径、同一内容的标注。不同集合中的文本、标签、属性和回收站互相独立。常规标注任务不会读取原图旁的旧 JSON。删除标注任务会保留集合中的标注，回收站中的标注仍会阻止删除其引用的原图。

集合与条目的 `status` 为 `active` 或 `deleted`。条目的 `processing_status` 表示任务进度，可为 `pending`、`running`、`succeeded` 或 `failed`。未开启覆盖时，已有非空标注会计入成功且无需再次请求模型。`summary.succeeded` 已包含沿用数 `summary.reused`。

在「标注阅览」勾选一个或多个活动集合即可[质检并导出训练集](docs/2026-12-14_标注集合合并导出与全屏阅览.md#选择和打包)。API 通过 `collection_ids` 数组选择来源。若有任务排队或正在运行，请先暂停或等待完成。

在「标注任务」列表或详情中点击「暂停」，已发出的请求会处理完毕。服务重启时，运行中和暂停中的标注任务会转为「已暂停」，等待手动继续。尚未开始的排队任务照常调度。

- 已暂停和失败的标注任务都可以「继续」或「重试」。「继续」优先处理未完成的图片，只剩失败项时会补做失败项。「重试」一次处理所有失败和未完成的图片。两者都会保留成功项，包括沿用已有标注的图片。
- 「继续」「重试」和「重新标注」时可以[切换标注模型](docs/2026-12-15_继续与重试时选择标注模型.md)，默认选中上次使用的模型。更换模型只影响后续请求，历史记录仍显示当时使用的模型。
- 「重新标注」还可以[选择提示词模板](docs/2026-12-14_标注任务暂停与重新标注.md)。默认沿用任务快照，选择模板后使用该模板的最新内容。参考图保持不变，始终跳过软删除项。每次打开弹窗时，覆盖选项都默认不勾选。默认只补齐缺失或空白的标注，保留所有非空标注，包括手动修改的内容。勾选后会重做该任务的全部可用图片，成功后替换集合中的标注，失败时保留原文。
- 新建、继续、重试和重新标注都可设置并发请求数。填写正整数即可，默认新建为 `4`，其他操作沿用上次设置。请根据本机资源和模型服务的限流策略调整。

运行 `npm --prefix webui run typecheck` 可单独检查 TypeScript 类型，`npm --prefix webui run lint` 检查代码和 React Hooks。`npm --prefix webui run build` 会先检查类型，再生成 `webui/dist`。

### 通过 MCP 审阅标注、管理提示词、创建缓存和训练任务（可选）

升级现有工作台时，在项目虚拟环境中运行 `python -m pip install -r server/requirements.txt` 更新依赖，重新构建前端并重启后端。

管理员登录后，打开「管理员 → MCP 密钥管理」（`#/mcp-keys`），为每个客户端生成一把命名密钥并复制。列表只显示脱敏值，可以再次复制完整密钥、禁用、重新启用或确认删除。每把密钥的「最后使用时间」仅在对应的 MCP POST 请求通过鉴权且返回 HTTP 2xx 时更新。只有工作台管理员能管理密钥。

在 MCP 客户端选择 **Streamable HTTP**，地址填 `http://127.0.0.1:8000/mcp`，请求头填 `Authorization: Bearer <密钥值>` 或 `X-API-Key: <密钥值>`。客户端可审阅和修订标注、管理模板和验证集合、查看训练进度与 loss。**所有启用的 MCP 密钥都能创建缓存和启动 GPU 训练**，请仅交给可信客户端。详见[客户端连接、工具参数和权限说明](docs/2026-12-15_MCP标注审阅与训练查询.md)。

用 `list_lora_evaluations` 查找普通验证批次，`list_lora_eval_samples` 按 `min_score` 和 `max_score` 筛选图片。用 `review_lora_eval_sample` 核对图片后，`batch_edit_lora_eval_samples` 可一次修改 1–100 张图的评分、判定和备注。详见 [MCP 示例](server/skill/skill.md)。

验证图列表和单图查询均含 `quality_score`。验证图和标注图查询统一返回 [24 小时原图链接](docs/2026-12-19_MCP图片临时链接.md) `image_url` 和 UTC 到期时间 `image_expires_at`。持有完整链接即可读取原图。远程使用时请设置 `MCP_PUBLIC_ORIGIN`，并让 HTTPS 代理同时转发 `/mcp` 和 `/mcp/images/` 下的请求。

在「标注阅览」和任务详情的「标注项」中，可按字符数和[标注总分](docs/2026-12-19_标注评分筛选与展示.md)筛选。卡片和列表显示已保存的分数与等级，点击图片可查看评分理由、字符数并编辑标注。分数范围为 0–100，包含上下限，可只填一端。填写任一端后，只显示有总分的标注。字符数忽略首尾空白。

调用 MCP 工具 `list_caption_items` 时，参数 `task_id` 可填 `list_caption_tasks` 返回的任务 ID 或集合 ID。用 `min_caption_chars`、`max_caption_chars` 限定字符数，用 `min_total_score`、`max_total_score` 限定标注总分。

用 `review_caption` 取得版本后，可通过 `edit_caption` [写入标注评分](docs/2026-12-15_MCP标注审阅与训练查询.md#写入标注评分)。只评分时省略 `caption`。MCP 仅允许修改属性中的 `total_score`、`grade` 和 `reason`，其他属性和标签保持原值。

标注模板指导模型描述图片，验证词集合供训练采样和独立评测共用，每组支持 [1–4096 条](docs/2026-12-26_验证集合上限4096条.md)。MCP 编辑只改集合。用 `create_val_prompt_cache` 为当前版本生成验证清单，用 `create_train_feature_cache` 为已导出的数据集构建训练特征缓存。用 `get_cache_status` 确认就绪后，可通过 `create_training_job` 提交训练。相同编码配置下，相同文本可跨集合复用，改 Seed、顺序和标签只需更新清单。历史训练仍读取原缓存。[MCP 缓存和训练示例](docs/2026-12-26_MCP缓存与训练任务.md)

连接后调用 `get_usage_doc()` 即可获取[工具使用指南](server/skill/skill.md)。部署时保留与 `server/app/` 同级的 `server/skill/` 目录。更新 `skill.md` 后，下一次调用就能读到新内容。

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

新建双机训练任务时，DDP 集合通信默认等待 1800 秒（`pg_timeout_seconds`），进度停滞看门狗默认等待 2400 秒（`progress_stall_timeout_seconds`），给主节点整批验证留出余量。单机默认值仍为 600 秒和 1200 秒。创建任务时显式指定的值优先。可在任务参数中核对这两项。

---

## 配置说明

### `config.toml`

- `[deduplication].hamming_threshold`：自动去重汉明距离阈值（`0–64`，默认 `3`）。
- `[workers].video_extract_max_running` 控制同时运行的抽帧任务数（`1–8`，默认 `1`）。
- `[workers].image_caption_max_running` 控制同时运行的标注任务数（正整数，默认 `1`）。同一集合的任务依次执行。每个标注任务的并发请求数在页面上单独设置，两项均无固定上限。
- `[workers].ffmpeg_max_parallel` 控制每个切片任务同时抽帧的视频数（`1–8`，默认 `1`）。单个视频只启动一个 FFmpeg 进程。修改后重启后端生效。
- `[image_cache]` 中的 `frame`、`caption`、`train_sample`、`eval_sample` 分别控制抽帧、标注、训练采样和独立评测的元数据 LRU 容量，各默认 200 条。网格按需加载 WebP，放大查看原图。四类图片共用[图片接口与 HTTP 协商缓存](docs/2026-12-17_统一图片接口与独立LRU.md)。

同时运行的 FFmpeg 进程最多有 `video_extract_max_running × ffmpeg_max_parallel` 个。多视频任务可保持切片任务数为 `1`，将 `ffmpeg_max_parallel` 设为 `2`，用同一批视频比较后端日志里的抽帧、pHash 和去重耗时。若总耗时增加或内存紧张，调回 `1`。

### 环境变量（`.env`）

| 环境变量 | 必填 | 用途 |
| --- | --- | --- |
| `APP_PASSWORD` | 是 | 工作台单用户管理员登录密码 |
| `APP_TOKEN` | 是 | 固定登录签名令牌（建议使用 `secrets.token_urlsafe(32)` 生成） |
| `MCP_API_KEY` | 否 | 可在工作台管理的环境密钥。禁用或删除后，重启仍对原值生效。更换为新值并重启后按新密钥管理。留空不影响页面生成的密钥。没有可用密钥时 `/mcp` 返回 404 |
| `MCP_PUBLIC_ORIGIN` | 否 | 远程访问时额外信任的源，同时用于生成图片链接，例如 `https://labeling.example.com`。默认仅允许本机访问，链接使用本机回环地址 |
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

> **安全提示**：首次在「管理员 → 大模型配置」中保存上游 API Key 时，会在数据库同目录生成 `<数据库文件名>.llm-key` 用于 Fernet 加密。请妥善保管并严格限制其访问权限，**绝对不要将其纳入版本控制**。
>
> 工作台生成的 MCP 密钥加密保存在 SQLite 中。备份和迁移时请保留数据库同目录的 `<数据库文件名>.mcp-key`，限制访问权限并排除在版本控制之外。

---

## 文档与知识库

- [功能需求归档（`docs/`）](docs/README.md)
- [待实现需求（`docs/pending_task/`）](docs/pending_task/README.md)
- [模型训练知识库（`knowledge/`）](knowledge/README.md)
  - [动画截图二次元风格标注规范与执行 SOP](knowledge/动画截图二次元风格标注规范与SOP.md)
  - [MiniMax H3-Image（33.1B）二次元风格 LoRA 训练完整指南](knowledge/MiniMax-H3-Image_二次元风格LoRA训练指南.md)
  - [MiniMax H3-Image LoRA 混合精度原理与实测基线](knowledge/MiniMax-H3-Image_LoRA混合精度训练方案.md) · [待实现需求](docs/pending_task/2026-12-18_LoRA混合精度训练.md)
  - [分布式训练原理与跨机通信带宽分析（DDP、FSDP 与 200G 双机算例）](knowledge/分布式训练原理与跨机通信带宽分析.md)
  - [双机 DGX Spark + DiffSynth-Studio 分布式训练架构、通信协议与同步方案设计](knowledge/双机DGX-Spark_DiffSynth-Studio分布式训练架构与协议设计.md)

---

## 贡献与提交守则

在提交代码或发起 Pull Request 前，请务必阅读 [CONTRIBUTING.md](CONTRIBUTING.md)，严格遵守**隐私与密钥保护红线**及 Git 提交规范。
