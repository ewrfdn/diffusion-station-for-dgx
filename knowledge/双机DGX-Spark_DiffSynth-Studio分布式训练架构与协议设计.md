# 双机 DGX Spark + DiffSynth-Studio 分布式训练架构、通信协议与同步方案设计

> **2026-12-18 实现更新**　下文记录早期设计。当前 DiffSynth 预缓存容器只读挂载 tar 分片，在临时目录按需提取图片。正式训练直接读取联合缓存。下文宿主机 `unpacked/` 目录和旧命令示例已过时，请参照[训练数据流架构图](训练数据流与特征缓存/README.md)和[风格 LoRA 数据流说明](训练数据流与特征缓存/风格LoRA数据流说明.md)。

> **文档日期**：2026-12-13  
> **适用目标**：在 `image-auto-labeling` 标注工作台集成**模型可插拔、训练后端可插拔**的全自动双机分布式 LoRA 训练平台（首发适配 MiniMax H3-Image 33.1B + `DiffSynth-Studio`）  
> **硬件拓扑**：2 × NVIDIA DGX Spark（GB10，单机 128GB 统一内存，ARM64 / DGX OS，ConnectX-7 200Gbps QSFP112 直连）  
> **部署模式**：标注 Server 与 Master Agent 同机部署在 Spark-0；Worker Agent 部署在 Spark-1；训练与预缓存任务运行在 Docker 容器中  
> **插件体系**：`ModelProfile`（模型插件）× `TrainerBackend`（后端适配器）× 标准化容器契约 v1（首发 `DiffSynth-Studio`，可平滑扩展 `SimpleTuner` / `diffusion-pipe` / `ai-toolkit` / 自研脚本）  
> **关联文档**：[MiniMax-H3-Image_二次元风格LoRA训练指南.md](MiniMax-H3-Image_二次元风格LoRA训练指南.md)、[动画截图二次元风格标注规范与SOP.md](动画截图二次元风格标注规范与SOP.md)、[分布式训练原理与跨机通信带宽分析](分布式训练原理与跨机通信带宽分析.md)

---

## 目录

1. [总体架构与网络/存储平面规划](#1-总体架构与网络存储平面规划)
2. [任务生命周期与阶段状态机](#2-任务生命周期与阶段状态机训练缓存验证词缓存与纯-dit-训练彻底解耦)
3. [通信协议设计（三层链路规范）](#3-通信协议设计三层链路规范)
4. [高速权重、数据集与离线缓存同步方案](#4-高速权重数据集与离线缓存同步方案)
5. [可插拔架构设计（Model Profile × Trainer Backend × 容器契约）](#5-可插拔架构设计model-profile--trainer-backend--容器契约)
6. [DiffSynth-Studio 容器化执行与 DGX Spark 适配规范](#6-diffsynth-studio-容器化执行与-dgx-spark-适配规范)
   - [双机并行策略与链路预算](#parallel-strategy)
7. [容错、双机看门狗（Watchdog）与异常恢复](#7-容错双机看门狗watchdog与异常恢复)
8. [工程目录、配置规范与 `server/` 集成清单](#8-工程目录配置规范与-server-集成清单)
9. [实机模型布局分析、LoRA 资产管理与端到端用户操作流程](#9-实机模型布局分析lora-资产管理与端到端用户操作流程)

---

## 1. 总体架构与网络/存储平面规划

### 1.1 设计目标与核心原则

针对 2 台固定直连 DGX Spark 的专用训练集群，架构遵循 **“去重型集群化、主从同源、控制面与计算面隔离、模型与后端双向可插拔”** 五项原则：

1. **编排主从与计算主从合一**：
   - **Spark-0（Master Agent）** 同时作为：① 标注 Server 的唯一对接入口；② 模型权重与数据集的源头节点；③ 双机分布式训练的 `node_rank=0`（主协调、写 Checkpoint、出 6-Step 验证图）。
   - **Spark-1（Worker Agent）** 保持无状态：只负责报心跳、从 Master 拉取同步数据、按指令启停本地 Docker 容器（`node_rank=1`）、回传容器日志与退出状态。
2. **同一套代码，配置切角色**：两台 Spark 部署完全相同的 `train-agent` 守护进程，仅通过 `agent.toml` 中 `role = "master"` / `"worker"` 区分行为；Master 内部把本机执行器与远程 Worker 代理抽象为同一套 `NodeExecutor` 接口。
3. **Agent 直接运行在物理机（宿主机 `systemd`），仅计算载荷容器化（严禁 Docker-in-Docker）**：
   - 两台 DGX Spark 物理机（DGX OS / Ubuntu）上直接通过独立 Python 虚拟环境 + `systemd` 运行极轻量的 `train-agent`（**不装 PyTorch/CUDA**，职责类似 K8s `kubelet`），通过宿主机 `/var/run/docker.sock` 拉起短生命周期计算容器（预缓存容器、验证词编码容器、纯 DiT 训练容器）。
   - **明确不做 Docker-in-Docker（DinD）**：避免嵌套 `dockerd` 在 GPU（NVIDIA Container Toolkit）、ConnectX-7 `/dev/infiniband` 透传和 OverlayFS 上的隐患；容器退出即彻底释放 GB10 128GB 统一内存。
4. **零容器内 SSH + 确定性静态 Rank 绑定**：双机容器之间通过 PyTorch **静态 Rendezvous（`--rdzv_backend=static` + `MASTER_ADDR=10.0.0.10:29500`）** 固定绑定 Spark-0 为 `RANK=0`、Spark-1 为 `RANK=1`，无需在训练镜像内配置 `sshd` 或 DeepSpeed `hostfile`。
5. **模型与后端二维解耦**：把“**训什么模型**”（`ModelProfile`：组件结构、默认 LoRA 目标层、验证出图规范、内存红线）与“**用什么后端训**”（`TrainerBackend`：分布式能力、数据集格式视图、容器命令、缓存策略）彻底分离；Master 调度器、Watchdog、200GbE 同步与前端 WebUI 均不写死特定模型或训练框架。

### 1.2 系统拓扑图

```mermaid
flowchart TB
    subgraph Spark0["DGX Spark 0 (物理机 Master / 10.0.0.10)"]
        WebUI["WebUI 浏览器"] --> Server["image-auto-labeling Server (物理机 FastAPI + SQLite)"]
        Server <-->|"本机 HTTP / SSE (127.0.0.1:9100)"| Master["train-agent (物理机 role=master, systemd)"]
        Master --> Rsyncd["只读 rsyncd 服务 (绑定 10.0.0.10:8730)"]
        Master --> Registry["本地私有 Registry (registry:2, 绑定 10.0.0.10:5000)"]
        Master --> Docker0["宿主机 Docker Engine (/var/run/docker.sock)"]
        Docker0 --> C0["短生命周期计算容器 (node_rank=0, --network host)"]
        NVMe0["本地 NVMe (/srv/model, /srv/train-data, /srv/train-work)"]
        Server ---|"直写导出 tar 分片 / 绑定本地模型"| NVMe0
        Master --- NVMe0
        Rsyncd --- NVMe0
        C0 ---|"卷挂载 (/workspace/*)"| NVMe0
    end

    subgraph Spark1["DGX Spark 1 (物理机 Worker / 10.0.0.11)"]
        Worker["train-agent (物理机 role=worker, systemd)"]
        Rsyncd1["只读 rsyncd 服务 (绑定 10.0.0.11:8730, 仅暴露 cache/)"]
        Docker1["宿主机 Docker Engine (/var/run/docker.sock)"]
        Worker --> Docker1
        Docker1 --> C1["短生命周期计算容器 (node_rank=1, --network host)"]
        NVMe1["本地 NVMe (/srv/model, /srv/train-data, /srv/train-work)"]
        Worker --- NVMe1
        Rsyncd1 --- NVMe1
        C1 ---|"卷挂载 (/workspace/*)"| NVMe1
    end

    Master <-->|"管理指令 / 心跳与租约 (ConnectX-7 10.0.0.0/24)"| Worker
    Rsyncd ==>|"200GbE 只读 Pull: 模型权重 / 数据集 / shard_0 / init 权重与快照"| Worker
    Rsyncd1 ==>|"200GbE 只读 Pull (P_MERGING): Master 拉取 shard_1"| Master
    Registry ==>|"200GbE 按需 docker pull 增量层同步镜像"| Docker1
    C0 <==>|"200GbE RoCEv2 RDMA (NCCL AllReduce + Static Rendezvous:29500)"| C1
```

### 1.3 双网络平面规划

两台 Spark 均存在两张网卡，配置中必须严格隔离，防止训练流量误走慢速管理网：

| 网络平面 | 典型网段 | 承载流量 | 约束说明 |
| :--- | :--- | :--- | :--- |
| **管理网平面（RJ-45 / 局域网）** | 如 `192.168.x.x` | 用户访问 WebUI、SSH 运维、拉取外部 HuggingFace/ModelScope/Docker 镜像 | 严禁承载双机 NCCL 与大文件同步流量 |
| **高速互联平面（ConnectX-7 200GbE DAC 直连）** | `10.0.0.10/24`（Spark-0）<br>`10.0.0.11/24`（Spark-1） | 1. Master↔Worker 控制信令与心跳（`:9100` / `:9101`）<br>2. `rsyncd` 高速数据与权重同步（`:8730`）<br>3. 本地私有 Docker Registry 镜像分发（`:5000`）<br>4. PyTorch 静态 Rendezvous（`:29500`）<br>5. NCCL RoCEv2 梯度同步 | 启动前 Preflight 强制校验网卡 UP 状态及 RDMA 设备存在 |

### 1.4 主从统一存储与挂载规范

主从两台机器的宿主机目录结构与 Docker 容器内部挂载点**保持 100% 一致**，确保同一份 `DiffSynth-Studio` 配置/命令无需路径改写即可在两机运行：

| 宿主机统一路径 | 容器内挂载点 | 挂载权限 | 节点存放范围 | 存储内容与生命周期 |
| :--- | :--- | :---: | :---: | :--- |
| `/srv/model` | `/workspace/models` | `:ro` | **主从双机同步** | 按不可变 `<model_id>` 存放底模权重（同分区硬链接 `cp -al` / 跨分区 `mount --bind`，**严禁跨根目录软链接**）、`id.txt`、`manifest.json`、`.verified` |
| `/srv/train-data` | `/workspace/datasets` | `:ro` | **主从双机同步** | 按不可变 `<dataset_id>` 存放与模型解耦的**无压缩 WebDataset `.tar` 分片**、`id.txt`、`manifest.json`、`.verified`（及不支持直读 tar 后端的本地展开视图 `unpacked/`） |
| `/srv/train-work/cache` | `/workspace/cache` | `:rw` | **主从双机同步** | **独立特征缓存资产（`feature_caches`）**：按 `<cache_id>` 存放离线预缓存（Latent + Qwen3-VL Layer 50 文本隐状态），按 `shard_0/`、`shard_1/` 分片生成并 200GbE 双向合并，附 `id.txt`、`manifest.json`、`.verified` |
| `/srv/train-work/val-cache` | `/workspace/val-cache` | `:ro` | **仅 Master 节点** | **验证词小缓存（`feature_caches` 中 `cache_type='val_prompt'`）**：仅由 Spark-0 单机生成并本地存放（~几 MB），供 `rank=0` 训练中途 6-Step 出图直接读取，**不同步到 Worker** |
| `/srv/train-work/jobs/<job_id>` | `/workspace/output` | `:rw` | **Spark-0 权威（单任务隔离挂载）** | 按单任务隔离挂载的扁平运行目录：`logs/`、`init/`、`run_spec.json`、`effective_config.json`、`metrics.jsonl`、`checkpoints/`、`resume_states/`、`samples/`（跨任务起步权重与续训快照由 Master 经 200GbE 同步至 Spark-1 同路径） |
| `/srv/lora-assets` | *(不挂训练容器)* | — | **仅 Master 节点** | 正式发布的 LoRA 资产库（`/srv/lora-assets/<lora_id>/`），支持一键硬链接发布到 `~/models/loras/` 供 ComfyUI 加载 |

> **关键约束（防踩坑）**：
> 1. **模型、数据集、特征缓存目录一律使用不可变 ID（`model_id` / `dataset_id` / `cache_id`），与人填的 `display_name` 解耦**：用户可随时在 WebUI 重命名而不破坏路径与缓存；一份数据集可衍生多份不同模型/分辨率的特征缓存，一份特征缓存可无限次复用给不同超参的纯 DiT 训练任务。
> 2. **模型注册严禁跨挂载根软链接**：指向 `/srv/model` 外部的 symlink 在 Docker 容器与 `rsyncd chroot` 内会直接断链。Spark-0 上同分区统一采用文件级硬链接（零额外占用），跨分区采用 `mount --bind`。
> 3. **验证词小缓存只在主节点计算和存放**：中途采样只由 `rank=0` 执行，验证 Prompt 只有 3~6 条（单机编码 ~10 秒、体积几 MB），完全不做多机并行与跨机同步，将系统复杂度降到最低。

---

## 2. 任务生命周期与阶段状态机（训练缓存、验证词缓存与纯 DiT 训练彻底解耦）

系统将 **「训练特征缓存（`train_feature`，双机 50/50）」**、**「验证词缓存（`val_prompt`，仅主节点单机）」** 与 **「纯 DiT LoRA 训练（`train_job`）」** 拆分为相互独立的资产准备与训练流程：
- 先分别创建好 **训练特征缓存**（每次创建只生成 **1 个分辨率**，存入 `feature_caches(cache_type='train_feature')`）和 **验证词缓存**（基于已管理的验证提示词集合，仅 Spark-0 单机 ~10 秒生成，存入同一张 `feature_caches(cache_type='val_prompt')`）；
- 提交纯 DiT 训练任务时，直接下拉选择 **1 个已就绪的训练特征缓存** + **1 个已就绪的验证词缓存**，立即启动双机 DDP 开训；后续反复调整 `batch_size`、`learning_rate`、`rank`、`epochs`、`save_every_steps` 或验证出图分辨率时，**零重算秒开**。

### 2.1 双任务状态机

```mermaid
stateDiagram-v2
    state "独立缓存生成任务 (precache_job)" as PJ {
        [*] --> P_QUEUED
        P_QUEUED --> P_PREFLIGHT: 预检 (train_feature 检双机 / val_prompt 仅检 Spark-0)
        P_PREFLIGHT --> P_SYNC: train_feature -> 200GbE 同步模型与 tar 分片
        P_SYNC --> P_ENCODING: 双机 50/50 并行编码 (Qwen3-VL + VAE, 单分辨率)
        P_ENCODING --> P_MERGING: 200GbE 双向合并分片并写 .verified
        P_MERGING --> P_READY: 入库 feature_caches (type=train_feature, ready)

        P_PREFLIGHT --> P_VAL_ENCODING: val_prompt -> 仅 Spark-0 单机编码验证词 (~10s, 不走双机)
        P_VAL_ENCODING --> P_READY: 写本地 /srv/train-work/val-cache -> feature_caches (type=val_prompt, ready)
    }

    state "纯 DiT 训练任务 (train_job, 单任务单分辨率, 双机 DDP)" as TJ {
        [*] --> T_QUEUED
        T_QUEUED --> T_PREFLIGHT: 双机预检 (校验 train_cache_id 与主节点 val_cache_id 已 ready)
        T_PREFLIGHT --> T_SYNC_ASSETS: 校验/同步 DiT 权重、训练缓存与可选 init_checkpoint (~0.1s)
        T_SYNC_ASSETS --> T_TRAINING: 双机 DDP 训练 (仅加载 DiT; rank=0 读本地 val-cache 出图)
        T_TRAINING --> T_PUBLISHING: 汇总 Checkpoint 与中间采样图
        T_PUBLISHING --> T_SUCCEEDED
    }
```

> **两阶段精修（720p → 1080p）如何串联？**  
> **每个 `train_job` 严格只跑 1 个分辨率阶段**（绑定 1 个 `train_cache_id`）。720p 任务跑完后，用户在 WebUI 对比 6-Step 采样图**人工挑出最健康的一步 Checkpoint**，点「基于此权重开新任务」创建第 2 个 `train_job`（绑定 `1080p` 训练缓存 + 同一份 `val_cache_id` + `parent_job_id` + `init_checkpoint_id`），彻底消除任务内多阶段嵌套。

### 2.2 各阶段职责与幂等/跳过规则

| 任务 / 阶段 | 执行节点 | 幂等与快速跳过条件 | 失败恢复策略 |
| :--- | :--- | :--- | :--- |
| **缓存 `P_PREFLIGHT`** | `train_feature`: 双机<br>`val_prompt`: 仅 Spark-0 | 每次必检（内存/镜像/RDMA/磁盘） | 返回明确故障节点与原因 |
| **缓存 `P_SYNC`（仅 `train_feature`）** | Master→Worker | 对比模型与数据集 `.verified` 哈希一致则 **0 秒跳过** | `rsync --partial` 断点续传 |
| **缓存 `P_ENCODING`（`train_feature`）** | Spark-0 (`shard_0`) + Spark-1 (`shard_1`) | 每次只算 1 个分辨率；已存在单样本特征文件则跳过重算；命中 `cache_key(ready)` 整个任务直接复用 | 仅重跑缺失分片 |
| **缓存 `P_MERGING`（`train_feature`）** | Spark-0 ↔ Spark-1 双向补齐 | 校验 `count(shard_0)+count(shard_1)==sample_count` 后双机落盘 `.verified` | 重试 `rsync` 补齐 |
| **缓存 `P_VAL_ENCODING`（`val_prompt`）** | **仅 Spark-0（Master 单机）** | 命中 `cache_key(ready)` 则 **0 秒跳过**；未命中单机 ~10 秒算完即释放 Qwen3-VL，**不同步 Worker** | 单独重试 |
| **训练 `T_SYNC_ASSETS`** | Master→Worker | 校验 DiT 权重与 `train_cache_id` 一致即跳过；若携带 `init_checkpoint_id`（如 720p→1080p），Master 先校验源权重 `sha256` 并物化到本任务目录 `jobs/<job_id>/init/init_lora.safetensors`，再经 200GbE 仅 ~0.1s 同步 `jobs/<job_id>/init/` 至 Spark-1 | `rsync` 重试 |
| **训练 `T_TRAINING`** | Spark-0 (`rank=0`) + Spark-1 (`rank=1`) DDP | 直接读取已选定的 `train_cache_id` 与主节点 `val_cache_id`；产物扁平落盘 `jobs/<job_id>/` | **原地续训清残尾**：① 续训前清理 `step > resume_step` 的残缺指标与半截文件（保留 `logs/run_<轮次>_rank<N>.log` 排错现场）；② 优先用滚动 `resume_states/` 精确续跑（`exact_state`），无快照则降级 `weights_only`；③ 主动回退改参一律新建子 `train_job` |
| **训练 `T_PUBLISHING`** | Master → Server | 汇总 Checkpoint、中间采样图与最终指标回调 Server | 幂等覆盖写入 |

> **支持单机降级模式**：当任务参数 `target_nodes = ["spark-0"]`（仅 1 台节点）时，自动跳过双机同步与缓存合并，直接以 `nnodes=1` 运行预缓存或纯 DiT 训练，方便快速调试或单机维护期继续工作。

---

## 3. 通信协议设计（三层链路规范）

集群通信划分为三条边界清晰的链路，全部使用 **HTTP/1.1 JSON + SSE**（无需引入 gRPC/MQ 中间件，与现有 FastAPI 技术栈完全一致，易于抓包排错）。

### 3.1 链路 A：标注 Server ↔ Master Agent（本机控制面协议）

- **基础地址**：`http://127.0.0.1:9100/api/v1`（仅监听本机回环或受控内网）
- **鉴权方式**：请求头 `Authorization: Bearer <SERVER_AGENT_TOKEN>`
- **设计原则**：Server 提交任务并接收异步事件推送；即便某次回调丢失，Server 仍可通过轮询 `GET /jobs/{job_id}` 获取完整权威状态（Push + Pull 双保险）。

#### 3.1.1 端点总览

| 方法与路径 | 方向 | 用途 |
| :--- | :--- | :--- |
| `GET /api/v1/cluster/status` | Server → Master | 查询集群总览（Master/Worker 在线状态、双机统一内存/GPU/磁盘、ConnectX-7 链路、当前运行任务） |
| `GET /api/v1/plugins` | Server → Master | 能力发现接口：返回已注册的模型插件（`models`）、后端适配器（`backends`）、兼容性矩阵、能力标志及参数默认值（驱动前端动态表单） |
| `GET /api/v1/models` | Server → Master | 列出 Master 本地已安装权重目录及双机同步就绪状态 |
| `POST /api/v1/precache-jobs` | Server → Master | 提交**独立缓存生成任务**（通过 `cache_type` 区分：`train_feature` 双机 50/50 编单分辨率训练缓存；`val_prompt` 仅 Spark-0 单机编验证词缓存） |
| `POST /api/v1/train-jobs` | Server → Master | 提交**纯 DiT 训练任务**（通用 `TrainJobSpec`，显式选择已就绪的 `train_cache_id` 与可选 `val_cache_id`） |
| `GET /api/v1/jobs/{job_id}` | Server → Master | 获取任意 `precache_job` 或 `train_job` 的全量状态、当前阶段、各节点子状态与产物列表 |
| `POST /api/v1/jobs/{job_id}/cancel` | Server → Master | 取消或安全早停任务（保留已落盘 Checkpoint 或已完成分片） |
| `POST /api/v1/jobs/{job_id}/resume` | Server → Master | 故障续训，显式指定 `resume_mode`：`exact_state`（基于 `resume_states/` 完整快照恢复优化器/调度器/RNG/步数）或 `weights_only`（仅加载 `.safetensors` 热启动） |
| `GET /api/v1/jobs/{job_id}/stream` | Server ← Master | SSE 实时流：推送阶段切换、step 级 `metrics`、双机汇总日志尾流、新验证图事件 |
| `POST <server_callback_url>` | Master → Server | 关键事件回调（缓存就绪、阶段切换、Checkpoint/验证图生成、任务终态），供 Server 持久化入 SQLite |

#### 3.1.2 核心请求体示例：`POST /api/v1/precache-jobs` 与 `POST /api/v1/train-jobs`

**1）独立缓存生成任务：`POST /api/v1/precache-jobs`（严格 1 任务 = 1 份缓存资产）**

通过 `cache_type` 统一驱动两类缓存生成：
- **`cache_type = "train_feature"`（训练集特征缓存）**：选 1 个数据集 + 1 个基座模型 + **1 个分辨率档位**，双机 50/50 并行编码并合并。
- **`cache_type = "val_prompt"`（验证集提示词缓存）**：选 1 个验证提示词集合 + 1 个基座模型，**仅 Spark-0 单机 ~10 秒编码并存主节点**（纯文生图下无需绑定分辨率，详见第 4.2 节第四层）。

```json
// 示例 A：生成单分辨率训练集特征缓存 (cache_type = "train_feature")
{
  "job_id": "precache_20261213_001",
  "feature_cache_id": "fc_720p_8a12f0c3",
  "cache_type": "train_feature",
  "backend_id": "diffsynth_studio",
  "model_profile_id": "minimax_h3_image",
  "target_nodes": ["spark-0", "spark-1"],
  "dataset_id": "ds_20261213_x9y8",
  "dataset_manifest_sha256": "e3b0c44298fc1c149afbf4c8996fb924...",
  "model_id": "mdl_20261213_a1b2",
  "text_encoder_precision": "bf16",
  "resolution_profile": {
    "name": "720p_ar",
    "mode": "max_pixels",
    "max_pixels": 921600,
    "width": null,
    "height": null,
    "align_multiple": 32
  },
  "trainer_image": {
    "id": "img_diffsynth_20261213_v1",
    "image_ref": "10.0.0.10:5000/h3-diffsynth:2026.12.1-arm64",
    "expected_digest": "sha256:7d8f9e0a..."
  },
  "callback_url": "http://127.0.0.1:8000/api/internal/training/events"
}
```
```json
// 示例 B：生成主节点验证词小缓存 (cache_type = "val_prompt"，仅 Spark-0 执行，不需指定分辨率)
{
  "job_id": "precache_20261213_002",
  "feature_cache_id": "vc_9c31a5e0",
  "cache_type": "val_prompt",
  "backend_id": "diffsynth_studio",
  "model_profile_id": "minimax_h3_image",
  "target_nodes": ["spark-0"],
  "val_prompt_set_id": "vps_anime_6prompts",
  "prompts": [
    { "index": 0, "label": "雨夜机甲少女", "text": "xyz_style，雨夜霓虹街头，身穿深色风衣的机械少女回眸撑伞，湿润柏油路倒映彩色灯光", "seed": 42 },
    { "index": 1, "label": "中世纪酒馆", "text": "xyz_style，中世纪木质酒馆室内，戴着尖顶帽的猫耳少年正在木桌前翻阅发光古籍，壁炉暖光照亮侧脸", "seed": 42 },
    { "index": 2, "label": "雪景铁道空镜", "text": "xyz_style，冬日清晨的雪景乡间铁道空镜，白色积雪覆盖铁轨与道口栏杆，远处山峦笼罩浅蓝晨雾", "seed": 42 }
  ],
  "model_id": "mdl_20261213_a1b2",
  "text_encoder_precision": "bf16",
  "resolution_profile": null,
  "trainer_image": {
    "id": "img_diffsynth_20261213_v1",
    "image_ref": "10.0.0.10:5000/h3-diffsynth:2026.12.1-arm64",
    "expected_digest": "sha256:7d8f9e0a..."
  },
  "callback_url": "http://127.0.0.1:8000/api/internal/training/events"
}
```
*(说明：`train_feature` 的 `resolution_profile.mode` 支持 `"max_pixels"` 动态宽高比缩放（推荐，保留原图比例不裁切，按 `32px` 向下对齐；16:9 原图在 720p `921600` 下落到 `1280×704`，1080p `2073600` 下落到 `1920×1056`）与 `"fixed"` 固定宽高模式；单次提交严格只生成 1 个缓存资产。)*

**2）纯 DiT 训练任务：`POST /api/v1/train-jobs`（显式选择已就绪的训练缓存与验证词缓存，秒开）**

请求体扁平清晰：**1 个 `train_job` 显式绑定 1 个 `train_cache_id`（`train_feature`）与可选 1 个 `val_cache_id`（`val_prompt`）**；若为 720p→1080p 精修或分支调参，仅传 **`init_checkpoint_id`**（与数据库 `train_jobs.init_checkpoint_id` 严格一致，严禁传宿主机父任务绝对路径——Master 会在 `T_SYNC_ASSETS` 阶段校验并复制到当前任务目录 `jobs/<job_id>/init/init_lora.safetensors`，同步给 Worker 后以容器内路径 `/workspace/output/init/init_lora.safetensors` 传入）：

```json
{
  "job_id": "train_20261213_002",
  "backend_id": "diffsynth_studio",
  "model_profile_id": "minimax_h3_image",
  "target_nodes": ["spark-0", "spark-1"],
  "dataset_id": "ds_20261213_x9y8",
  "train_cache_id": "fc_1080p_4b91e7d2",
  "init_checkpoint_id": "ckpt_20261213_001_s750",
  "init_checkpoint_sha256": "5e884898da28047151d0e56f8dc62927...",
  "model_weights": {
    "model_id": "mdl_20261213_a1b2",
    "precision": "bf16",
    "text_encoder_precision": "bf16",
    "training_adapter": null
  },
  "lora": {
    "rank": 64,
    "alpha": 32,
    "target_modules": ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"],
    "layer_range": [0, 49],
    "extra_exclude": ["adaln_proj"]
  },
  "training": {
    "epochs": 2,
    "micro_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "learning_rate": 4e-5,
    "lr_scheduler": "cosine",
    "warmup_ratio": 0.05,
    "optimizer": "adamw8bit",
    "weight_decay": 0.01,
    "caption_dropout": 0.08,
    "save_every_steps": 250,
    "eval_every_steps": 250
  },
  "validation": {
    "enabled": true,
    "val_cache_id": "vc_9c31a5e0",
    "steps": 6,
    "cfg_scale": 1.0,
    "seed": 42,
    "width": 1920,
    "height": 1088
  },
  "backend_options": {
    "use_gradient_checkpointing": true,
    "remove_prefix_in_ckpt": "pipe.dit."
  },
  "runtime": {
    "trainer_image": {
      "id": "img_diffsynth_20261213_v1",
      "image_ref": "10.0.0.10:5000/h3-diffsynth:2026.12.1-arm64",
      "expected_digest": "sha256:7d8f9e0a..."
    },
    "pg_timeout_seconds": 1800,
    "progress_stall_timeout_seconds": 2400,
    "callback_url": "http://127.0.0.1:8000/api/internal/training/events"
  }
}
```
*(说明：训练分辨率由已选定的 `train_cache_id` 唯一决定；验证图的出图尺寸由 `validation.width / height` 自由指定，同一份 `val_cache_id` 可同时用于 720p 与 1080p 训练任务。)*

#### 3.1.3 回调事件协议（Master → Server）

所有回调事件采用统一信封，携带单调递增的 `seq` 序号便于 Server 去重保序：

```json
{
  "event_id": "evt_01J...",
  "seq": 42,
  "job_id": "train_20261213_002",
  "run_token": "train_20261213_002:r0",
  "timestamp": "2026-12-13T18:10:05.123Z",
  "type": "metric_batch",
  "payload": {
    "total_steps": 1250,
    "eta_seconds": 17800,
    "points": [
      { "ts": "2026-12-13T18:08:54Z", "step": 246, "epoch": 0.394, "loss": 0.0841, "lr": 3.74e-5, "step_time_sec": 17.6, "samples_per_sec": 0.91 },
      { "ts": "2026-12-13T18:09:12Z", "step": 247, "epoch": 0.395, "loss": 0.0835, "lr": 3.73e-5, "step_time_sec": 17.9, "samples_per_sec": 0.89 },
      { "ts": "2026-12-13T18:09:30Z", "step": 248, "epoch": 0.397, "loss": 0.0824, "lr": 3.73e-5, "step_time_sec": 17.7, "samples_per_sec": 0.90 },
      { "ts": "2026-12-13T18:09:47Z", "step": 249, "epoch": 0.398, "loss": 0.0819, "lr": 3.72e-5, "step_time_sec": 17.8, "samples_per_sec": 0.90 },
      { "ts": "2026-12-13T18:10:05Z", "step": 250, "epoch": 0.400, "loss": 0.0812, "lr": 3.72e-5, "step_time_sec": 17.8, "samples_per_sec": 0.90 }
    ],
    "nodes": {
      "spark-0": { "mem_used_gb": 94.2, "gpu_util_pct": 98, "temp_c": 69 },
      "spark-1": { "mem_used_gb": 93.8, "gpu_util_pct": 98, "temp_c": 68 }
    }
  }
}
```

事件类型 `type` 枚举：
- `stage_changed`：阶段流转（`from_stage`, `to_stage`, `reason`）
- `sync_progress`：同步进度（`scope`: `model|dataset|cache`, `bytes_transferred`, `bytes_total`, `speed_mbps`）
- `feature_cache_ready`：缓存构建并校验完成（统一支持 `train_feature` 与 `val_prompt` 两类，回写 `feature_caches` 表）：
  ```json
  {
    "feature_cache_id": "fc_720p_8a12f0c3",
    "cache_type": "train_feature",
    "cache_key": "8a12f0c3...",
    "resolution_profile": "720p_ar",
    "item_count": 10000,
    "total_bytes": 26843545600,
    "synced_nodes": ["spark-0", "spark-1"],
    "mount_dir": "/srv/train-work/cache/fc_720p_8a12f0c3"
  }
  ```
- `metric_batch`：每 N 步汇总指标（默认每 5 步或每 10 秒聚合一次）
- `checkpoint_saved`：可发布纯 LoRA 权重落盘（`step`, `epoch`, `loss`, `file_path`, `file_size_bytes`, `sha256`, `is_final`）
- `resume_state_saved`：滚动故障恢复快照落盘（`step`, `epoch`, `state_dir`, `total_bytes`，用于更新 `train_jobs.latest_resume_*`，旧于保留窗口的快照已自动清理）
- `validation_samples`：6-Step 验证图生成完成（`step`, `checkpoint_id`, `images`: `[{prompt_index, prompt_text, seed, image_path, thumb_path, width, height}]`）
- `job_finished`：任务终态（`status`: `succeeded|failed|cancelled`, `error_code`, `error_detail`, `summary`）

---

### 3.2 链路 B：Master Agent ↔ Worker Agent（集群内部编排协议）

- **绑定网卡**：**仅监听 ConnectX-7 静态 IP**（Master `10.0.0.10:9100`，Worker `10.0.0.11:9101`）
- **鉴权方式**：请求头 `X-Cluster-Secret: <SHARED_SECRET>` + `X-Node-Id: spark-1`
- **双向租约隔离（Lease / Epoch 防串台与防脑裂）**：
  - Master 为每次执行生成全局唯一 `run_token = "{job_id}:r{retry_count}"`（仅用于集群租约防旧容器串台，**不建子目录、不进业务明细表主键**），所有下发指令均携带 `run_token`；Worker 同时只允许持有 **1 个活跃 GPU 租约**，收到旧 `run_token` 指令或旧容器尚未彻底退出时直接返回 `409 Conflict`。
  - **Worker 本地租约续期与失联自停**：Master 在每次心跳 `200 OK` 响应中对活跃任务续租（`lease_ttl_sec = 45`，刻意大于 Master 侧 `heartbeat_timeout_sec = 30`）；Worker 若连续超过 `45 秒` 未获得续租（或收到 `action = "abort"`），立即自主 `docker stop/kill` 停止本地容器并释放租约，彻底杜绝网络断连后无 NCCL 的预缓存容器继续空烧 GPU 或污染分片目录。

#### 3.2.1 Worker → Master：心跳、硬件遥测与双向租约续期（每 5 秒）

`POST http://10.0.0.10:9100/internal/v1/nodes/heartbeat`

请求体：
```json
{
  "node_id": "spark-1",
  "agent_version": "0.1.0",
  "rdma_ip": "10.0.0.11",
  "rdma_ifname": "enp1s0f0np0",
  "worker_api_url": "http://10.0.0.11:9101",
  "timestamp": "2026-12-13T18:10:00Z",
  "hardware": {
    "mem_total_gb": 128.0,
    "mem_available_gb": 116.4,
    "mem_page_cache_gb": 6.2,
    "gpu_util_pct": 0,
    "gpu_temp_c": 44,
    "disk_free_gb": 1820.5,
    "rdma_link_up": true,
    "rdma_speed_gbps": 200,
    "ib_devices": ["rocep1s0f0"]
  },
  "inventory": {
    "docker_images": {
      "10.0.0.10:5000/h3-diffsynth:2026.12.1-arm64": "sha256:7d8f9e0a..."
    },
    "models": {
      "mdl_20261213_a1b2": "sha256:9f86d081..."
    },
    "datasets": {
      "ds_20261213_x9y8": "sha256:e3b0c442..."
    },
    "caches": ["fc_720p_8a12f0c3"]
  },
  "active_task": {
    "run_token": "train_20261213_002:r0",
    "container_id": "a1b2c3d4e5f6",
    "state": "running"
  }
}
```

Master 响应体（携带租约续期或主动撤租指令）：
```json
{
  "server_time": "2026-12-13T18:10:00Z",
  "lease": {
    "run_token": "train_20261213_002:r0",
    "action": "renew",
    "lease_ttl_sec": 45
  }
}
```
*(租约动作 `action` 枚举：`renew`=刷新本地过期时钟；`abort`=Master 已中止该任务，即使此前 `stop` 请求丢包，Worker 也必须立刻强杀对应容器；`none`=当前无活跃租约。网络重连后双方先核对 `active_task.run_token`，确认旧容器退出后才接受新任务。)*

#### 3.2.2 Master → Worker：指令下发接口

| 方法与路径 | 语义 | 关键字段 |
| :--- | :--- | :--- |
| `POST /worker/v1/preflight` | 训前硬核预检 | 校验所需 `image_ref` 的精确 `image_digest` 一致、`mem_available_gb >= min_mem_gb`（如 `105`）、`disk_free_gb >= min_disk_gb`、`/dev/infiniband` 可访问、能 `ping` 通 Master `rdma_ip` |
| `POST /worker/v1/images/pull` | 按需拉取训练镜像 | 当 Preflight 发现 Worker 缺失目标镜像或 `image_digest` 不一致时，通知 Worker 从 `10.0.0.10:5000` 经 200GbE `docker pull` 增量拉齐并回传校验后的 `image_digest` |
| `POST /worker/v1/sync/pull` | 触发高速只读拉取同步 | 指定 `scope`（`model`/`dataset`/`cache_shard`/`job_init`/`resume_state`）、`rsync_source`（`rsync://10.0.0.10:8730/...`）、`target_dir`、`expected_manifest_sha256`；异步执行，通过 `GET /worker/v1/sync/{sync_id}` 查进度。*(注：集群采用**双机对称只读 `rsyncd` 互拉模式**，`P_MERGING` 阶段由 Master 直接从 Spark-1 只读 `rsync://10.0.0.11:8730/cache/.../shard_1` 拉取，无需额外的 `sync/push` 接口。)* |
| `POST /worker/v1/containers/start` | 拉起计算容器 | 携带 `run_token`、`stage`、`docker_spec`（镜像、环境变量、卷挂载、启动命令），Worker 创建容器并挂上 Docker Label `train_agent.run_token=<run_token>` |
| `GET /worker/v1/containers/{id}/status` | 查询容器状态与退出码 | 返回 `running/exited/oom_killed`、`exit_code`、最新尾部日志 |
| `POST /worker/v1/containers/{id}/stop` | 优雅停止或强杀容器 | 参数 `timeout_sec`（先 `SIGTERM`，超时直接 `SIGKILL`），保证清理完成才返回 `200` |
| `POST /worker/v1/containers/cleanup` | 强制清理指定 `run_token` 残留容器 | Watchdog 兜底接口，幂等返回 |

#### 3.2.3 双任务解耦执行时序图（`precache_job` 与 `train_job` 独立调度）

```mermaid
sequenceDiagram
    autonumber
    participant S as 标注 Server (Spark-0)
    participant M as Master Agent (Spark-0 / 10.0.0.10)
    participant W as Worker Agent (Spark-1 / 10.0.0.11)
    participant C0 as Docker rank=0 (Spark-0)
    participant C1 as Docker rank=1 (Spark-1)

    rect rgb(42, 48, 62)
    Note over S,C1: 一、独立训练缓存任务 (precache_job, 单任务单分辨率; val_prompt 仅 Spark-0 单机 ~10s 不走双机)
    S->>M: POST /api/v1/precache-jobs (cache_type=train_feature, resolution=720p_ar)
    M-->>S: 202 Accepted (P_QUEUED)

    Note over M,W: P_PREFLIGHT & P_SYNC (双机预检 + 镜像 digest 对齐 + 200GbE 只读拉取)
    M->>W: POST /worker/v1/preflight (内存/镜像 digest/RDMA/磁盘)
    W-->>M: 200 OK (all checks passed)
    M->>W: POST /worker/v1/sync/pull (model + dataset shards/*.tar)
    W->>M: rsync://10.0.0.10:8730 只读拉取并校验 manifest.json -> 写 .verified
    W-->>M: sync done

    Note over M,W: P_ENCODING (双机 50/50 独立单卡编码, 无 NCCL)
    par 双机并行 sft:data_process (外加 Spark-0 编 empty_prompt_embed.pt)
        M->>C0: docker run entrypoint.py (shard_0 -> cache/<id>/shard_0)
        M->>W: POST /worker/v1/containers/start (shard_1)
        W->>C1: docker run entrypoint.py (shard_1 -> cache/<id>/shard_1)
    end
    C0-->>M: exit 0 (释放 64GB Qwen3-VL 内存)
    C1-->>W: exit 0 (释放 64GB Qwen3-VL 内存)
    W-->>M: container exited 0

    Note over M,W: P_MERGING (双机对称只读 rsyncd 互拉补齐分片)
    par 200GbE 双向只读 Pull
        M->>W: Master 从 rsync://10.0.0.11:8730/cache/<id>/shard_1 拉取 shard_1
        M->>W: POST /worker/v1/sync/pull (Worker 从 10.0.0.10:8730 拉取 shard_0)
    end
    M->>M: 校验样本总数一致 -> 写入 .verified
    W->>W: 校验样本总数一致 -> 写入 .verified
    M->>S: POST callback (feature_cache_ready -> P_READY)
    end

    rect rgb(55, 44, 38)
    Note over S,C1: 二、纯 DiT 单阶段双机 DDP 训练任务 (train_job, 显式绑定 1 份训练缓存 + 可选 1 份验证词缓存)
    S->>M: POST /api/v1/train-jobs (train_cache_id + val_cache_id + 可选 init_checkpoint_id)
    M-->>S: 202 Accepted (T_QUEUED)

    Note over M,W: T_PREFLIGHT & T_SYNC_ASSETS (若含 init_checkpoint_id 则物化至 jobs/<id>/init/ 并 200GbE 同步)
    M->>W: POST /worker/v1/preflight + 可选 sync/pull (jobs/<id>/init/ 或 resume_states/)
    W-->>M: ready

    Note over M,W: T_TRAINING (静态双机 DDP, 无容器内 SSH; 720p→1080p 精修通过新建子 train_job 串联)
    par 同步拉起双机 DDP 容器 (entrypoint.py -> accelerate launch diffsynth_h3_train.py)
        M->>C0: docker run (node_rank=0, static rdzv=10.0.0.10:29500, 挂本地 val-cache)
        M->>W: POST /worker/v1/containers/start (node_rank=1, static rdzv=10.0.0.10:29500)
        W->>C1: docker run (node_rank=1, static rdzv=10.0.0.10:29500)
    end
    C0<-->C1: 静态 Rendezvous，NCCL RoCEv2 按累积周期归约 LoRA 梯度，保存快照时汇聚 RNG
    loop 训练中实时观测 (双边心跳/租约看门狗)
        C0->>M: 写 metrics.jsonl / checkpoints / 滚动 resume_states / rank=0 6-step 验证图
        M->>S: POST callback (metric_batch / checkpoint_saved / resume_state_saved / validation_samples)
    end
    C0-->>M: exit 0
    C1-->>W: exit 0

    Note over M,S: T_PUBLISHING -> T_SUCCEEDED
    M->>S: POST callback (job_finished: succeeded)
    end
```

---

### 3.3 链路 C：双机容器间通信（训练数据面，强制静态 Rank 绑定）

- **Rendezvous 模式（关键红线）**：**必须使用静态 Rendezvous（`--rdzv_backend=static`）**，指定主控端点 `MASTER_ADDR=10.0.0.10`、`MASTER_PORT=29500`，并在 Spark-0 固定传 `node_rank=0`、Spark-1 固定传 `node_rank=1`。
  - **为什么严禁使用 `--rdzv_backend=c10d` 动态 Rendezvous？** PyTorch `torch.distributed.run` 中 `--node_rank` **仅对 `static` Rendezvous 生效**；动态 `c10d` 会按连接先后动态分配 Rank，一旦 Spark-1 先握手就会变成 `RANK=0`，导致仅挂载在 Spark-0 的 `/workspace/val-cache` 读取失败或 Checkpoint/样图错写到 Spark-1！
- **启动前 Rank 强校验断言（纵深防御）**：`DockerRunner` 向双机容器注入 `TRAIN_AGENT_NODE_ROLE=master|worker` 与 `TRAIN_AGENT_EXPECTED_RANK=0|1`；由 `entrypoint.py` 通过 `accelerate launch` 拉起的分布式训练进程 **`diffsynth_h3_train.py`** 在 `Accelerator()` 初始化完成后、加载模型之前执行硬断言：
  ```python
  actual_rank = int(os.environ.get("RANK", "-1"))
  expected_rank = int(os.environ["TRAIN_AGENT_EXPECTED_RANK"])
  if actual_rank != expected_rank:
      raise RuntimeError(f"FATAL: expected RANK={expected_rank} on {os.environ['TRAIN_AGENT_NODE_ROLE']}, got RANK={actual_rank}")
  ```
  任何误配置都会在 0.1 秒内 Fail-Fast 报错中止，绝不带病开训。
- **通信后端与超时参数精确区分**：NCCL over RoCEv2（200Gbps ConnectX-7）
  - **集合通信操作超时（`AllReduce` / `dist.barrier()`）** 由 PyTorch Process Group 的 `timeout` 控制。`diffsynth_h3_train.py` 在初始化 `Accelerator` 时传入 `InitProcessGroupKwargs(timeout=timedelta(seconds=pg_timeout_seconds))`，双机新任务默认等待 1800 秒。`TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC` 单独监测 NCCL 看门狗线程。
  - **NCCL Watchdog 线程自身心跳超时**：由 `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC` 控制（默认设为 `300 秒`），仅用于检测底层 NCCL Watchdog 线程本身卡死，配合 `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` 避免进程无限挂起。
- **必备 NCCL 环境变量**（由 Master 统一生成并注入双机容器）：
  ```bash
  NCCL_SOCKET_IFNAME=<connectx7_ifname>      # 例如 enp1s0f0np0，强制走直连网口
  GLOO_SOCKET_IFNAME=<connectx7_ifname>      # 绑定 PyTorch Gloo CPU 集合通信网口 (如 dist.gather_object / monitored_barrier 等；TCPStore 本身直接路由至 MASTER_ADDR=10.0.0.10)
  NCCL_IB_DISABLE=0                          # 启用 RoCE/RDMA
  NCCL_IB_HCA=<mlx5_or_roce_dev>             # 如 rocep1s0f0，精确指定 HCA
  NCCL_IB_GID_INDEX=3                        # RoCEv2 常见 GID（以双机实测 show_gids 为准）
  TORCH_NCCL_ASYNC_ERROR_HANDLING=1          # 异步错误传播，防单机崩溃导致通信线程挂死
  TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=300       # NCCL Watchdog 线程自身心跳超时 (集合通信超时另由 ProcessGroup timeout=1800s 控制)
  TRAIN_PG_TIMEOUT_SEC=1800                   # 由 diffsynth_h3_train.py 读取并传入 InitProcessGroupKwargs(timeout=...)
  NCCL_DEBUG=WARN                            # 正常训练用 WARN，首次排障切 INFO 确认走 NET/IB
  ```

---

## 4. 高速权重、数据集与离线缓存同步方案

### 4.1 传输机制选型：为何选「内网只读 `rsyncd`（无加密直传）」

在 200Gbps（理论 ~25 GB/s）ConnectX-7 点对点直连环境下，常见方案对比如下：

| 方案 | 实测瓶颈 | 适用性结论 |
| :--- | :--- | :--- |
| **Windows/Linux SMB 或 NFS 共享挂载训练** | 10,000 张小图随机读元数据开销大、网络抖动即触发 IO 卡死 | ❌ 不推荐用于训练期读取 |
| **把模型+数据打成单个大 `.tar` 包推送** | 每次调参/加 100 张图都要重打包上百 GB，无法复用与增量 | ❌ 坚决避免 |
| **`rsync over SSH`** | SSH 单流 AES 加密会把 ARM 单核 CPU 打满，吞吐常被卡在 300~800 MB/s | ⚠️ 浪费 200GbE 带宽 |
| **直连专用 `rsyncd` 守护进程（无加密直传）** | 仅绑定直连网口并限制对端地址。[首次模型同步记录](../docs/2026-12-14_双机DGX-Spark首次全链路缓存与训练实机调试报告.md#L49)约 1.9 GB/s，文件吞吐受磁盘与 CPU 影响 | 用于资产分发，训练链路另测 [NCCL 有效带宽](分布式训练原理与跨机通信带宽分析.md#verify) |

> **选定的同步架构与安全边界（双机对称只读 `rsyncd` 互拉，严禁开可写模块）**：  
> - **Spark-0（`10.0.0.10:8730`）** 运行只读 `rsyncd`（`read only = yes`、`hosts allow = 10.0.0.11`），对外暴露 `models`（`/srv/model`）、`datasets`（`/srv/train-data`）、`cache`（`/srv/train-work/cache`）与 `jobs`（`/srv/train-work/jobs`，用于同步 `init/` 与 `resume_states/`）；  
> - **Spark-1（`10.0.0.11:8730`）** 运行同构轻量只读 `rsyncd`（`read only = yes`、`hosts allow = 10.0.0.10`），**仅暴露 `cache`（`/srv/train-work/cache`）一个只读模块**；  
> - 所有跨机传输（包括 `P_MERGING` 双向合并分片）统一采用**单向只读 Pull**（Worker 拉 `shard_0`，Master 拉 `shard_1`），两台主机均不监听管理网口、均无远程写入权限，代码复用同一套 Pull 逻辑且杜绝远程覆盖误删风险。

### 4.2 三层分层同步与原子发布协议

#### 第一层：基础模型权重层（`/srv/model/<model_id>`，硬链接绑定 + 双文件校验）
- **频率**：极低（用户在 Server 登记本地模型并同步一次后，长期常驻双机 NVMe）。
- **Spark-0 绑定方式（方案 1B）**：
  - 用户在 Server 录入本地模型（填写 `display_name`、选择 `model_profile_id`、指定原始权重路径 `source_path`），Server 分配不可变主键 `model_id`（如 `mdl_20261213_a1b2`）。
  - 同文件系统分区内通过文件级硬链接（`os.link` / `cp -al`）将权重文件映射至 `/srv/model/<model_id>/files/`（零额外空间占用，Docker 容器与 `rsyncd` 均视为普通真实文件）；跨分区则使用 `mount --bind`。
- **双身份校验文件（`id.txt` + `manifest.json`）**：
  ```text
  /srv/model/mdl_20261213_a1b2/
  ├── id.txt                    # 仅一行: mdl_20261213_a1b2 (供人工快速对应 Server 记录)
  ├── manifest.json             # 程序强校验唯一权威清单
  ├── .verified                 # 同步并校验全部文件通过后最后写入
  └── files/                    # 真实权重文件 (dit/, text_encoder/, vae/)
  ```
  `manifest.json` 结构：
  ```json
  {
    "id": "mdl_20261213_a1b2",
    "display_name": "MiniMax H3-Image BF16",
    "model_profile_id": "minimax_h3_image",
    "revision_sha256": "9f86d081...",
    "total_bytes": 134217728000,
    "files": [
      { "rel_path": "files/dit/model-00001-of-00014.safetensors", "size": 4980123456, "sha256": "..." }
    ]
  }
  ```
- **同步逻辑**：
  1. Worker 心跳已携带本地 `inventory.models[model_id]`（即 `.verified` 中的 `revision_sha256`）；若与 Master 一致，**0 秒跳过**。
  2. 不一致时，Worker 先拉取到 `/srv/model/.staging/<model_id>`，使用 `rsync -a --partial --info=progress2`（对已有旧版文件配合 `--link-dest` 免重复复制）。
  3. **严禁仅凭 `id.txt` 判定同步完成**：必须先逐文件校验 `size`（首次同步校验 `sha256`）与 `manifest.json` 完全吻合，最后原子 `rename` 切换目录并写入 `.verified`。

#### 第二层：训练数据集层（`/srv/train-data/<dataset_id>`，无压缩 WebDataset `.tar` 分片 + 按后端能力双态消费）
- **为什么用「无压缩 `.tar` 分片（WebDataset 格式）」而不是 `.tgz`**：
  - 动画截图原始文件（保留原始格式与字节不二次转码，如 `.png` / `.jpg` / `.webp`）本身已是压缩编码格式，再包一层 gzip（`.tgz`）几乎 0 压缩率却会吃满单核 CPU 把打包/解包速度拖慢 10 倍；
  - 采用 **无压缩 POSIX `.tar` 分片**（每片建议 `500 MB ~ 1 GB`，约 500~2,000 张 1080p 图；内部严格成对存放原始图片文件 `000001.<ext>` + `000001.txt` + `000001.json`，原样保留格式与像素不做转码），既避免海量小文件跨机 `rsync` 的 stat/inode 开销、跑满 200GbE 顺序吞吐（10GB 约 2~3 秒），又面向未来十万～百万级数据集与 WebDataset 生态完全兼容。
- **导出结构（Server 在 Spark-0 本地生成，与模型解耦）**：
  ```text
  /srv/train-data/ds_20261213_x9y8/
  ├── id.txt                         # 仅一行: ds_20261213_x9y8 (关联 Server exported_datasets 表)
  ├── manifest.json                  # id + revision_sha256 + 总样本数 + 每个 shard_xxx.tar 的 size/sha256
  ├── .verified                      # 全部分片校验通过后最后落盘
  ├── shards/                        # 权威存储与 200GbE 同步单元 (无压缩 WebDataset tar 分片)
  │   ├── shard_000.tar              # 含 000001.<ext>(保留原格式 png/jpg/webp) + 000001.txt + 000001.json ...
  │   ├── shard_001.tar
  │   └── ...
  └── unpacked/                      # 仅当所选后端 supports_webdataset_tar = false 时按需本地展开
      ├── canonical_manifest.jsonl   # {"id","image","caption","w","h","sha256"}
      ├── images/
      └── views/<backend_id>/        # 如 diffsynth_studio/metadata_shard_{0,1}.csv
  ```
- **同步与双态消费规则**：
  1. **同步只传 `shards/` + `id.txt` + `manifest.json`**（不传 `unpacked/`），Worker 拉取完每个 `.tar` 后逐片校验 `sha256`，全部一致才写入 `.verified`。
  2. **按后端能力自动分流**：
     - 若后端声明 `supports_webdataset_tar = true`（如 `SimpleTuner / webshart` 或自定义 WebDataset Loader）：**直接流式读取 `/workspace/datasets/<dataset_id>/shards/*.tar`**，零解包、零额外空间；
     - 若后端声明 `supports_webdataset_tar = false`（如原生开箱的 `DiffSynth-Studio`、`ai-toolkit`、`diffusion-pipe`）：由 `TrainerBackend.prepare_dataset_view()` 在本机 NVMe 将分片快速展开到 `unpacked/`（10GB 无压缩 tar 仅需 2~3 秒）并生成轻量视图索引；`P_ENCODING` 离线预缓存完成后，`unpacked/` 可随 LRU 回收释放空间，权威数据始终保留在 `shards/`。

#### 第三层：独立特征缓存资产（`/srv/train-work/cache/<cache_id>`，双机 50/50 生成 + 双向合并）
将 VLM（Qwen3-VL-32B）+ VAE 编码与纯 DiT 训练彻底解耦后，特征缓存成为独立一等资产。**v1 版本明确采用「方案 A：文本与 VAE 合并绑定单分辨率」**，即每份 `feature_cache` 严格绑定单个分辨率档位，每次 `precache_job` 只生成一个分辨率的缓存资产。

1. **VAE 分辨率、Latent 缓存与 DiT 训练的关系**：
   - **为什么必须指定分辨率**：纯文生图（T2I）场景下，Qwen3-VL-32B 只编码文本，其输出与图像分辨率无关；**真正绑定分辨率的是 16× VAE**——原始 1080p（16:9）图像先按 `max_pixels` 动态缩放并向下对齐到 `32px` 倍数（720p 对齐为 `1280 × 704`，1080p 对齐为 `1920 × 1056`），再由 16× VAE 压缩为对应尺寸的 Latent 张量（720p 为 `24 × 44 × 80`，1080p 为 `24 × 66 × 120`；经 DiT 2×2 Patchify 后对应 `22 × 40 = 880` 与 `33 × 60 = 1,980` 个视觉 Token），不同分辨率的 Latent 无法通用。
   - **训练期彻底脱离原始样本**：纯 DiT 训练阶段**不读原始图片文件、不读原始 `.txt`、不加载 VAE 与 Qwen3-VL**；DiT 看到的全部世界就是缓存中的 Latent 张量 + 文本嵌入张量（每步实时加随机噪声 `noise` 与时间步 `t` 学去噪）。
   - **关于 `caption_dropout` 与数据增强**：预缓存时顺手多存 **1 条空字符串 `""` 的文本嵌入**（~2 MB），训练期触发 `caption_dropout` 时直接替换，无需重载 Qwen3-VL；另外离线 Latent 不支持训练期实时随机裁剪/翻转（对 1 万张含场景文字的动画截图本身也不建议翻转）。
   - **只用 720p 缓存 vs 两阶段（720p → 1080p）的画质权衡**：
     - 仅用 720p 缓存完全可以正常训练并学出整体画风色调，且速度比 1080p 快 **2.2~2.5×**，**非常适合前期快速验证标注质量、Rank、LR 与防过拟合**；
     - 但如果成品只训 720p 不补 1080p 精修，在 1080p/2K 推理时细黑描边与瞳孔高光会偏“肉”，且中远景小人脸（720p `1280×704` 下全图仅 `880 Token`，小脸可能只占 2×2 Token）还原力较弱。因此推荐：**调参期只建 1 份 720p 缓存快跑 → 定稿后加载 720p 最佳 Checkpoint 补 1 份 1080p 缓存精修 1~2 Epoch**（或配方已稳时直接单建 1 份 1080p 一训到底）。

2. **缓存落盘策略对比：v1 采用方案 A，方案 B 留作未来演进优化**：

   | 维度 | ⭐ **方案 A：合并绑定单分辨率（v1 采用）** | 🔮 **方案 B：Text 与 VAE Latent 物理拆解（未来优化，本版不做）** |
   | :--- | :--- | :--- |
   | **存储结构** | 沿用 `DiffSynth-Studio` 原生 `sft:data_process`，单样本的文本嵌入与 VAE Latent 合并落进同一个 `.pth`；1 份缓存绑定 1 个分辨率 | 拆分为两张资产表与两层目录：`text_caches/`（Qwen3-VL，~20–25 GB，分辨率无关只算 1 次）+ `latent_caches/<res>/`（VAE，~2–4 GB，2~3 分钟一份） |
   | **多后端兼容性** | **极高（不改缓存格式）**：完全复用各后端原生离线缓存格式，不侵入上游 `diffsynth/` 模型与数据加载器源码（仅外置轻量训练循环脚本 `diffsynth_h3_train.py`） | **需维护自定义胶水**：需在 `diffsynth_h3_train.py` 中额外维护 ~50 行双缓存 Dataset Wrapper，在 `__getitem__` 现场按 `sample_id` 拼合字典 |
   | **磁盘与重算耗时** | 720p + 1080p 双档位约占 ~55 GB，换分辨率需顺带重算一遍文本嵌入（双机约多花 10~15 分钟） | 多分辨率下可省 ~50% 磁盘与 ~90% 重算耗时（切分辨率仅需花 2~3 分钟重跑 2.2 GB VAE） |
   | **版本决策** | **v1 正式方案**：当前 Spark 剩余 1.3 TB NVMe，优先保证架构简洁、缓存格式无侵入与多后端可插拔 | **Phase 3 演进预留**：未来若高频在同一批数万张图上反复试 3~4 个分辨率档位时再平滑升级，上层任务协议无需大改 |

3. **缓存键（`cache_key`）确定性计算与复用边界**：
   ```text
   cache_key = sha256(
       dataset_revision_sha256
     + model_revision_sha256
     + text_encoder_precision
     + resolution_profile (如 "720p_ar" [1280×704] 或 "1080p_ar" [1920×1056])
     + backend_id + cache_schema_version
   )[:16]
   ```

   | 后续调参动作 | 是否需要重算 `feature_caches`？ | 说明 |
   | :--- | :---: | :--- |
   | 改 `batch_size` / `gradient_accumulation` / `epochs` / `steps` | ❌ **不需要** | 单样本独立缓存，DataLoader 自由组 Batch |
   | 改 `learning_rate` / `optimizer` / `scheduler` / LoRA `rank` / `alpha` / 目标层 | ❌ **不需要** | 仅影响 DiT LoRA 更新 |
   | 改 `save_every_steps` / `eval_every_steps` / 采样 `seed` / `steps` / `cfg` | ❌ **不需要** | 仅影响训练期采样策略 |
   | 切单机调试（`nnodes=1`）或双机正式训（`nnodes=2`） | ❌ **不需要** | 两机缓存已合并完整 |
   | 修改验证提示词（3~6 条） | ❌ **不重算大缓存** | 走下方第四层「主节点验证词小缓存」，约 10 秒单机重算 |
   | 增删数据集图片 / 改标注文本 / 换 Text Encoder 精度 / 换分辨率档位 | ✅ **需要重算** | 生成新 `cache_id`（`720p` 与 `1080p` 可并存复用） |

4. **50/50 确定性分片 + 零冲突合并与双文件校验**：
   ```text
   /srv/train-work/cache/fc_1080p_4b91e7d2/
   ├── id.txt                   # 仅一行: fc_1080p_4b91e7d2 (关联 Server feature_caches 表)
   ├── manifest.json            # cache_key + 总样本数 + shard_0/shard_1 文件统计与校验和
   ├── .verified                # 双机合并且校验 sample_count == total_samples 后最后落盘
   ├── .last_used_at            # 每次被训练命中时刷新，供 LRU 空间清理
   ├── shard_0/                 # Spark-0 编码产出 (~5,000 条)
   └── shard_1/                 # Spark-1 编码产出 (~5,000 条)
   ```
   - Spark-0 算 `shard_0/`、Spark-1 算 `shard_1/`，两机容器退出（完全释放 64GB Qwen3-VL 内存）后经 200GbE 双向 `rsync` 补齐对方分片（单向 ~15GB 约 3~6 秒），校验样本总数一致后落盘 `.verified`。

5. **缓存空间管理（防 NVMe 爆盘）**：
   - 当宿主机可用磁盘低于阈值（如 `200 GB`）时，Master 按 `.last_used_at` 触发 LRU 清理最久未使用的非活跃 `feature_caches`（同步清理双机并回写 DB 状态为 `evicted`，**永不自动删除 `models/`、`shards/` 与 `lora-assets/`**）。

#### 第四层：验证词小缓存（`/srv/train-work/val-cache/<val_cache_id>`，仅 Master 单机生成与存放）
- **为什么验证词缓存「不需要」指定分辨率？**
  - 训练特征缓存（`train_feature`）必须指定分辨率，唯一原因是它缓存了 **16× VAE 编码后的训练图片 Latent**（张量尺寸直接取决于图片宽高）；
  - **纯文生图（T2I）验证集合里没有训练图片、只有纯文字 Prompt**，编码时只过 **Qwen3-VL-32B 文本编码器**（不过 VAE！），产出纯文本隐状态 `embeddings.pt`（形状 `(seq_len, 5120)`），**与你采样生成 720p 还是 1080p 还是 2K 图完全无关**！
  - 因此针对同一个基座模型，一份验证词集合只需生成 **1 份验证词缓存**；到了具体 `train_job` 里，你可以在 `validation.width / height` 自由指定出图分辨率（720p 训练和 1080p 训练直接复用同一份 `val_cache_id`）。*(仅当未来扩展带参考图的图生图编辑验证时，`resolution_profile` 才可按需填写，表设计已留空兼容。)*
- **为什么只存在 Master（Spark-0）且不做多机并行？**
  - 中途 6-Step 验证采样只在 `rank == 0`（Spark-0）执行，Spark-1（`rank == 1`）不读取验证提示词；
  - 验证提示词仅 3~6 条，Spark-0 单机加载 Qwen3-VL 编码仅需 **~10 秒**、产物仅 **十几 MB**，存入同一张 `feature_caches` 表（`cache_type = 'val_prompt'`、`synced_nodes_json = ["spark-0"]`），不通过 `rsyncd` 同步到 Worker。
- **目录结构（仅 Spark-0 存在）**：
  ```text
  /srv/train-work/val-cache/vc_9c31a5e0/
  ├── id.txt                   # vc_9c31a5e0 (关联 Server feature_caches 表)
  ├── prompts.json             # 集合快照 (含 label/text/seed + prompts_sha256 + model_id)
  ├── embeddings.pt            # Qwen3-VL Layer 50 文本隐状态 (约 5~15 MB)
  └── .verified
  ```
- **缓存键**：`cache_key = sha256("val_prompt" + model_revision_sha256 + text_encoder_precision + canonical_json(prompts) + backend_id + schema_ver)[:16]`。

---

## 5. 可插拔架构设计（Model Profile × Trainer Backend × 容器契约）

为了实现 **“训什么模型可插拔、用什么后端可插拔、新增组合不改调度器与前端”**，系统在 `train-agent` 内部采用 **二维插件注册表 + 标准化容器运行时契约**。

### 5.1 二维正交解耦架构

```mermaid
flowchart LR
    UI["WebUI / 标注 Server"] -->|"GET /api/v1/plugins 能力发现"| Reg["PluginRegistry (Master Agent)"]
    UI -->|"POST /api/v1/precache-jobs & train-jobs (model_profile_id + backend_id)"| Orch["JobOrchestrator (双任务解耦状态机)"]

    subgraph ModelAxis["轴 1: 模型插件 (ModelProfile, 声明式 TOML)"]
        M1["minimax_h3_image.toml (33.1B, 6-Step PDD)"]
        M2["qwen_image.toml (未来扩展)"]
        M3["flux2.toml / video_model.toml (未来扩展)"]
    end

    subgraph BackendAxis["轴 2: 训练后端插件 (TrainerBackend, Python Adapter)"]
        B1["DiffSynthBackend (accelerate DDP)"]
        B2["SimpleTunerBackend (accelerate DDP/FSDP2)"]
        B3["DiffusionPipeBackend (DeepSpeed)"]
        B4["AiToolkitBackend (单机 / 多任务并行)"]
    end

    Reg --- ModelAxis
    Reg --- BackendAxis
    Orch -->|"1. 能力校验 & 生成视图"| BackendAxis
    Orch -->|"2. 注入模型默认规范"| ModelAxis
    BackendAxis -->|"3. 渲染标准 ContainerSpec"| Contract["Container Runtime Contract v1 (run_spec.json / metrics.jsonl / checkpoints / samples)"]
```

### 5.2 轴 1：模型插件（`ModelProfile` — 声明式 TOML 驱动）

**80% 的新基座模型接入只需新增一个 TOML Profile 文件，无需修改 Agent Python 代码。** `ModelProfile` 只描述模型架构自身的客观属性与默认最佳实践，不绑定具体训练框架：

```toml
# plugins/models/minimax_h3_image.toml
id = "minimax_h3_image"
display_name = "MiniMax H3-Image (33.1B)"
modality = "image"                        # image | video | image_edit
resolution_multiple = 32                  # VAE 16x + Patchify 2x2
caption_rules = { allow_shuffle = false, max_tokens = 512 }

[hardware_requirements]
min_available_mem_gb_bf16 = 105.0
min_available_mem_gb_fp8 = 75.0
requires_offline_precache = true          # Qwen3-VL-32B 必须离线预缓存

[components]
required = ["dit", "text_encoder", "vae"]
optional = ["training_adapter"]

[defaults.lora]
rank = 64
alpha = 32
target_modules = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"]
exclude_modules = ["adaln_proj"]
layer_count = 50

[defaults.validation]
steps = 6                                 # 6-Step PDD 蒸馏专属
cfg_scale = 1.0
default_width = 1920
default_height = 1088
```

当未来需要新增 **Qwen-Image** 或 **FLUX.2** 时，只需新增 `plugins/models/qwen_image.toml`（声明它的分辨率倍数、`steps=28`、`cfg_scale=4.0`、默认 LoRA 层及显存阈值），Master 启动自动扫描加载并暴露给 WebUI。

### 5.3 轴 2：训练后端插件（`TrainerBackend` — 能力协商 + 统一接口）

#### 5.3.1 后端能力声明矩阵（`BackendCapabilities`）

每个后端插件通过声明式 `BackendCapabilities` 向调度器和前端汇报自身边界，**由系统自动拦截不合法组合**（例如不能把 `ai-toolkit` 调度成双机 DDP）：

| `backend_id` | 支持模型族（示例） | `supports_multi_node` | `supports_sharded_precache` | `supports_mid_train_validation` | `supports_webdataset_tar` | 分布式启动器 | 数据集消费方式 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **`diffsynth_studio`**（首发） | `minimax_h3_image`, `qwen_image`, `flux*`, `wan*` | ✅ | ✅ | ✅（基于主节点 `val_prompt` 缓存出 6-Step 图） | ❌（原生读目录 CSV；可在容器扩展支持） | `accelerate` | 自动展开 `.tar` → `metadata.csv` 视图 |
| **`simpletuner`**（预留） | `minimax_h3_image`, `flux*`, `sd3*` | ✅ | ✅ | ✅ | ✅（内置 `webshart` 索引直读） | `accelerate` | 直接流式消费 `shards/*.tar` |
| **`diffusion_pipe`**（预留） | `minimax_h3_image`, `wan*`, `flux*` | ✅ | ✅ | ⚠️（视具体模型脚本） | ❌（常规目录 TOML） | `deepspeed` | 自动展开 `.tar` → `dataset.toml` 视图 |
| **`ai_toolkit`**（预留） | `minimax_h3_image`, `flux*`, `qwen_image` | ❌（仅单机或双机独立并行实验） | ⚠️（内置缓存） | ✅ | ❌ | `none` | 自动展开 `.tar` → 同名 `.txt` 视图 |

#### 5.3.2 统一 Python 插件接口（`TrainerBackend`，对齐双任务解耦状态机）

所有后端只需实现以下标准方法，通过 Python `entry_points` 或目录扫描自动注册到 `PluginRegistry`：

```python
class TrainerBackend(ABC):
    id: str
    capabilities: BackendCapabilities  # 含 supports_multi_node / supports_sharded_precache / supports_mid_train_validation / supports_webdataset_tar

    @abstractmethod
    def validate_precache(self, job: PrecacheJobSpec, model: ModelProfile) -> None:
        """校验预缓存任务参数（train_feature 或 val_prompt）、分辨率模式与节点数合法性；不合法直接抛 400。"""

    @abstractmethod
    def validate_train(self, job: TrainJobSpec, model: ModelProfile) -> None:
        """校验训练任务参数、模型兼容性、节点数与中途验证能力（如启用 validation 但不支持则直接抛 400）。"""

    @abstractmethod
    def prepare_dataset_view(
        self, dataset_dir: Path, model: ModelProfile, num_shards: int
    ) -> DatasetViewResult:
        """基于 canonical_manifest.jsonl 零拷贝生成后端所需索引文件（CSV/TOML/TXT）与分片清单。"""

    @abstractmethod
    def compute_cache_key(self, job: PrecacheJobSpec, model: ModelProfile) -> str:
        """按 precache 任务规格计算确定性 cache_key（同时覆盖 train_feature 与 val_prompt，用于命中复用）。"""

    @abstractmethod
    def build_train_precache_container(
        self, ctx: PrecacheContext, node_rank: int
    ) -> ContainerLaunchSpec:
        """渲染当前节点执行 train_feature 离线特征预缓存（P_ENCODING）的容器规格。"""

    @abstractmethod
    def build_val_precache_container(
        self, ctx: PrecacheContext
    ) -> ContainerLaunchSpec:
        """渲染仅在 Spark-0 执行的 val_prompt 验证词小缓存编码容器（P_VAL_ENCODING）；不支持中途出图的后端抛 NotSupportedError。"""

    @abstractmethod
    def build_train_container(
        self, ctx: TrainJobContext, node_rank: int, world_size: int
    ) -> ContainerLaunchSpec:
        """渲染纯 DiT 训练容器规格（T_TRAINING，同时写入 /workspace/output/run_spec.json）。"""

    @abstractmethod
    def collect_artifacts(self, job_output_dir: Path) -> ArtifactSnapshot:
        """按标准容器契约读取最新 Checkpoint 列表、滚动 resume_states 与验证图清单。"""
```

### 5.4 轴 3：标准化容器运行时契约（Container Runtime Contract v1）

为了保证未来接入任何新后端容器时，**Master Agent 的日志采集、Loss 曲线上报、验证图回传和 Watchdog 一行代码都不用改**，同时保持目录极简扁平（单 `train_job` 单阶段 + 原地续训不套 `attempt` 目录），所有训练镜像统一遵守以下目录结构与 4 条 I/O 契约：

```text
/workspace/output/                                    # 对应宿主机 /srv/train-work/jobs/<job_id>/
├── logs/
│   ├── run_1_rank0.log                               # 主节点首轮，另一节点对应 run_1_rank1.log
│   └── run_2_rank0.log                               # 主节点重试
├── init/                                             # 可选：子任务跨阶段起步权重（Master 物化并双机同步，自包含防父任务被清理）
│   ├── manifest.json                                 # 记录 source_checkpoint_id 与 sha256
│   └── init_lora.safetensors                         # 容器内固定读取路径 /workspace/output/init/init_lora.safetensors
├── run_spec_rank<N>.json                             # 本节点输入，主节点另留 run_spec.json
├── effective_config_rank<N>.json                     # 本节点配置，主节点另留 effective_config.json
├── accelerate_rank<N>.yaml                           # 进程拓扑和自动混合精度开关
├── metrics.jsonl                                     # 按 optimizer_step 追加的连贯指标流
├── checkpoints/
│   ├── index.json                                    # 原子更新 (tmp + rename)
│   └── step_000250.safetensors
├── resume_states/                                    # 滚动只留最近 1~2 份 (Spark-0 含全部 rank 的完整快照)
│   ├── latest.json                                   # 含 complete_ranks: [0,1] 与文件校验清单，齐全才原子更新
│   └── step_000250/
└── samples/
    └── step_000250/
        ├── manifest.json
        └── prompt_00.png
```

| 契约维度 | 统一路径（相对 `/workspace/output/`） | 规范要求 |
| :--- | :--- | :--- |
| **1. 任务输入与实效配置** | `run_spec.json`（输入）<br>`effective_config.json`（输出） | `TrainerBackend` 启动前写入 `run_spec.json`；容器 `entrypoint.py` 校验参数、落盘 `effective_config.json`，再按任务类型拉起 `diffsynth_h3_train.py` 或预缓存脚本。 |
| **2. 指标流与运行日志** | `metrics.jsonl`<br>`logs/run_<轮次>_rank<N>.log` | 仅 `rank == 0` 追加写入 `metrics.jsonl`，**`step` 统一按 `optimizer_step` 计数**：`{"ts","step","total_steps","epoch","loss","lr","step_time_sec"}`；每次重试的容器 stdout 独立写 `logs/run_<轮次>_rank<N>.log` 不覆盖历史错误日志。 |
| **3. 产物与快照索引** | `checkpoints/index.json`<br>`resume_states/latest.json`<br>`samples/step_<N>/manifest.json` | **两类落盘严格分离**（纯权重 vs 滚动完整快照），每次落盘原子更新索引；故障原地续训前先清理 `step > resume_step` 的崩溃残尾，保证续跑后产物与曲线连贯无冲突。 |
| **4. 容器退出归因判定（严禁仅凭 `137` 判取消）** | `docker inspect`（`.State.ExitCode` + `.State.OOMKilled`）+ Agent `stop_requested` / `stop_reason` | **严格按 4 级优先级判定**：<br>① `ExitCode == 0` → `SUCCEEDED`；<br>② **`.State.OOMKilled == true` 或 `ExitCode == 42`** → **`FAILED (OOM_KILLED)`**（**压过 `137`**，因为 `--memory 116g` 触发 cgroup OOMKill 退出码同样为 `137`）；<br>③ `stop_requested == true` 且 `ExitCode in (137, 143)` → 用户主动早停记 `CANCELLED`，因对端故障/心跳/租约/停滞触发的止损强杀记原故障码 `FAILED (<stop_reason>)`；<br>④ 其余非零退出（含 **`stop_requested == false` 时的 `137`/`143`**）→ `FAILED (CONTAINER_KILLED_EXTERNALLY / TRAIN_ERROR)`。 |

### 5.5 能力发现协议（`GET /api/v1/plugins`）与前端动态联动

标注工作台前端不再硬编码模型和后端，启动训练弹窗时调用 `GET /api/v1/plugins` 获取最新注册表：

```json
{
  "models": [
    {
      "id": "minimax_h3_image",
      "display_name": "MiniMax H3-Image (33.1B)",
      "compatible_backends": ["diffsynth_studio", "simpletuner", "diffusion_pipe", "ai_toolkit"],
      "defaults": {
        "lora_rank": 64,
        "lora_alpha": 32,
        "validation_steps": 6,
        "validation_cfg": 1.0
      }
    }
  ],
  "backends": [
    {
      "id": "diffsynth_studio",
      "display_name": "DiffSynth-Studio (双机 DDP)",
      "capabilities": {
        "supports_multi_node": true,
        "supports_sharded_precache": true,
        "supports_mid_train_validation": true,
        "supports_webdataset_tar": false,
        "distributed_launcher": "accelerate"
      },
      "default_docker_image": "10.0.0.10:5000/h3-diffsynth:2026.12.1-arm64",
      "options_schema": { "...": "JSON Schema 供前端渲染后端专属高级项" }
    }
  ]
}
```

前端交互联动：选择模型 → 自动过滤 `compatible_backends` 并填充该模型推荐默认值 → 若用户选中 `supports_multi_node = false` 的后端（如 `ai_toolkit`），界面自动将节点选择器切换为单选并提示原因。

---

## 6. DiffSynth-Studio 容器化执行与 DGX Spark 适配规范

### 6.1 ARM64 训练镜像构建、版本管理与双机分发（本地 `registry:2`）

**职责边界明确切分**：**镜像构建（`docker build`）属于低频离线运维动作，不做进 `train-agent` 运行时与 WebUI；`train-agent` 与 Server 专职负责镜像版本登记、双机精确 `image_digest` 校验、200GbE 按需拉取与一键回滚。**

1. **基础镜像与封装原则（两层容器脚本 + 上游只读库边界）**：
   - 选用 NVIDIA NGC 官方 ARM64 PyTorch 镜像（如 `nvcr.io/nvidia/pytorch:25.xx-py3` / `26.xx-py3`，原生包含适配 Blackwell `sm_121` 的 CUDA、cuDNN、NCCL 与 RDMA 用户态驱动）。
   - **上游依赖与自维护边界（不 fork `diffsynth/` 库内部，独立维护轻量训练循环脚本）**：
     - 镜像内以 Git Commit Pin 方式只读安装上游 `DiffSynth-Studio`（仅复用其模型定义 `diffsynth.models.*`、`MiniMaxH3ImagePipeline`、`pdd_fused_heads`、LoRA 注入原语与原生 `sft:data_process` 缓存格式，**绝不 fork/patch `diffsynth/` 包内部源码**）；
     - 同时内置我们自己维护的轻量容器契约脚本（总计 ~300–400 行，存放于 `train-agent/docker/diffsynth/`）：
       - `/opt/h3_runner/entrypoint.py`（外层分发器）：校验 `/workspace/output/run_spec.json`、落盘 `effective_config.json`，按任务类型分别调起 `sft:data_process`、`val_precache.py`，或渲染 `accelerate_rank${NODE_RANK}.yaml` 后 `exec` 拉起 `accelerate launch ... /opt/h3_runner/diffsynth_h3_train.py`；
       - `/opt/h3_runner/diffsynth_h3_train.py`（自维护 DDP 训练循环脚本，替代上游 `examples/.../train.py` + `runner.py`）：直接在分布式进程内接管 `InitProcessGroupKwargs(timeout)`、`RANK == TRAIN_AGENT_EXPECTED_RANK` 强断言、PEFT `LoraConfig(r, lora_alpha)`、Cosine+Warmup 调度器、按 `accelerator.sync_gradients` 精确递增 `optimizer_step`、`caption_dropout`、仅含可训练参数且跨 Rank 汇总 RNG 的滚动 `save_state()` / `load_state()`、rank-0 6-Step 验证出图与 `metrics.jsonl` 写入；
       - `/opt/h3_runner/val_precache.py`：仅在 Spark-0 执行的轻量 Qwen3-VL 验证词编码脚本。
     - **上游升级与合并策略**：升级 `DiffSynth-Studio` 版本时无需解决 Git fork 冲突，只需在 `Dockerfile.arm64` 更新 Commit SHA 并跑一遍 Phase 0 回归检查（核对 Pipeline 构造签名、forward 输入字典与缓存 `.pth` 键名），仅在 API 变更处同步调整 `diffsynth_h3_train.py` 对应调用点即可。
2. **显式不可变版本 Tag 规范（严禁生产任务使用 `:latest`）**：
   - 镜像命名统一采用 `10.0.0.10:5000/<backend_slug>:<version>-arm64`（例如 `10.0.0.10:5000/h3-diffsynth:2026.12.1-arm64`），并在 Server 的 **`trainer_images`** 表登记精确 `image_digest`（`sha256:...`）、`upstream_commit`、`contract_version`、`cache_schema_version` 与变更备注；
   - 每次 `precache_job` 和 `train_job` 均绑定 `trainer_image_id` + 不可变 `image_digest` 快照，支持随时把默认镜像切换到新版灰度测试或一键回滚到已验证旧版。
3. **双机镜像高速同步（Spark-0 本地私有 `registry:2`）**：
   - 在 Spark-0 常驻运行轻量官方仓库容器 `registry:2`（仅绑定 ConnectX-7 `10.0.0.10:5000`，数据卷挂载 `/srv/docker-registry`）；两台 Spark 宿主机在 `/etc/docker/daemon.json` 中配置 `"insecure-registries": ["10.0.0.10:5000"]`。
   - **发布与同步流**：
     1. 运维在 Spark-0 执行 `docker build` 与 `docker push 10.0.0.10:5000/h3-diffsynth:2026.12.1-arm64`（改 1 行 `entrypoint.py` / `diffsynth_h3_train.py` 仅推送几 KB 增量层，秒级完成），在 WebUI「镜像版本管理」登记该版本（自动读取本地 `image_digest` 入库 `trainer_images`）。
     2. Worker 每 5 秒心跳上报本机 `{image_ref: image_digest}`；任务 Preflight 若发现 Worker 缺镜像或 `image_digest` 与目标版本不一致，Master 自动下发 `POST /worker/v1/images/pull` 让 Worker 经 ConnectX-7 200GbE 增量拉齐（几秒完成），校验 `image_digest` 比特级一致后才放行开训。

### 6.2 `DockerRunner` 必备容器参数清单（DGX Spark 专属）

`train-agent` 拉起任何预缓存或 DDP 训练容器时，通用必选参数如下（**绝不可在 bash 续行符 `\` 后面跟 `#` 注释**）：

```bash
docker run -d \
  --name "train_${JOB_ID}_${STAGE}_rank${NODE_RANK}" \
  --label "train_agent.managed=true" \
  --label "train_agent.run_token=${RUN_TOKEN}" \
  --gpus all \
  --network host \
  --ipc host \
  --device /dev/infiniband:/dev/infiniband \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --memory 116g \
  --memory-swap 116g \
  -e TRAIN_AGENT_NODE_ROLE=${NODE_ROLE} \
  -e TRAIN_AGENT_EXPECTED_RANK=${NODE_RANK} \
  -v /srv/model:/workspace/models:ro \
  -v /srv/train-data:/workspace/datasets:ro \
  -v /srv/train-work/cache:/workspace/cache:rw \
  -v /srv/train-work/jobs/${JOB_ID}:/workspace/output:rw \
  10.0.0.10:5000/h3-diffsynth:2026.12.1-arm64 \
  python /opt/h3_runner/entrypoint.py --run_spec /workspace/output/run_spec.json
```

**按任务类型与节点角色条件追加参数**：
- **双机 DDP 训练容器（`T_TRAINING`）额外注入**：
  ```bash
  -e MASTER_ADDR=10.0.0.10 \
  -e MASTER_PORT=29500 \
  -e NCCL_SOCKET_IFNAME=${RDMA_IFNAME} \
  -e GLOO_SOCKET_IFNAME=${RDMA_IFNAME} \
  -e NCCL_IB_DISABLE=0 \
  -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
  -e TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=300 \
  -e TRAIN_PG_TIMEOUT_SEC=1800
  ```
- **仅 Spark-0（`rank == 0`）条件挂载验证词缓存**：
  - `T_TRAINING` 开启中途验证采样时追加只读挂载：`-v /srv/train-work/val-cache:/workspace/val-cache:ro`；
  - `P_VAL_ENCODING` 生成验证词缓存时追加读写挂载：`-v /srv/train-work/val-cache:/workspace/val-cache:rw`；
  - **Spark-1（Worker）永不挂载 `/srv/train-work/val-cache`**。

> **为什么设 `--memory 116g --memory-swap 116g`？**  
> GB10 是 128GB 统一内存，禁用额外 swap 并为 DGX OS + `train-agent` + Docker daemon 硬留 12GB 保护垫，可以确保即便某个配置写错导致显存/内存暴涨，也只是容器触发 OOM 被精准回收，**绝不会把整台 DGX Spark 卡死断联**。

### 6.3 DiffSynth-Studio 双阶段命令映射

#### `P_ENCODING`（离线训练缓存）：双机分片编码（每台机器独立单卡运行，无需 NCCL）

> **分辨率与分桶职责边界**：
> - **外部数据集（`/srv/train-data/<dataset_id>`）永远保存原始未裁剪、未缩放、未二次转码的原图文件（保留原始格式如 `.png` / `.jpg` / `.webp`）+ 原始宽高元数据，绝不在工程外部强行裁切、缩放或物理分桶**；
> - **缩放、对齐倍数（32px）与分桶全部交由训练引擎内部完成**：在 `DiffSynth-Studio` 中，不传固定 `--height/--width` 而传 `--max_pixels` 即可自动启用**动态分辨率模式**（超过像素上限按原比例等比缩放并对齐 32 倍数，低于上限保持原尺寸，完整保留构图）；
> - 当 `micro_batch_size = 1`（双机 128GB DGX Spark 跑 33.1B DiT 的默认配置，靠梯度累积凑大 Batch）时，每微批仅 1 张图，天然兼容任意参差不齐的长宽比；未来若开 `micro_batch_size >= 2`，则由 `SimpleTuner`/`diffusion-pipe` 等引擎内部按 Latent 尺寸自动做 Aspect Ratio Bucketing。
> - **何时需要多份分辨率缓存**：仅当你采用「720p 快速定型（速度 2.2~2.5×）→ 1080p 细节精修」两阶段提速策略时，才需要分别为 720p 与 1080p 各建 1 份缓存；若直接单阶段全程 1080p，只需 1 份缓存。

```bash
# 容器统一入口为 entrypoint.py；当 task_type="precache_train" 时，由 entrypoint.py 调度上游 sft:data_process
# （Spark-0 跑 shard_0，Spark-1 跑 shard_1；动态分辨率模式只传 --max_pixels，勿同时传 --height/--width 以免触发固定裁剪）
# 并在 Spark-0 侧顺手编码 1 条空字符串 "" 的文本嵌入写入 /workspace/cache/${CACHE_ID}/empty_prompt_embed.pt（供训练期 caption_dropout 使用）
python examples/minimax_h3_image/model_training/train.py \
  --dataset_base_path /workspace/datasets/${DATASET_ID}/unpacked \
  --dataset_metadata_path /workspace/datasets/${DATASET_ID}/unpacked/views/diffsynth_studio/metadata_shard_${NODE_RANK}.csv \
  --data_file_keys "image" \
  --max_pixels ${MAX_PIXELS} \
  --model_paths '["/workspace/models/${MODEL_ID}/files/text_encoder", "/workspace/models/${MODEL_ID}/files/vae"]' \
  --output_path /workspace/cache/${CACHE_ID}/shard_${NODE_RANK} \
  --task "sft:data_process"
```

#### `T_TRAINING`（纯 DiT 训练）：双机 DDP LoRA 训练（`entrypoint.py` → 静态 `accelerate launch` → `diffsynth_h3_train.py`，走 ConnectX-7 RoCEv2）

> **为什么必须显式启用 `--multi_gpu --rdzv_backend static`（或渲染显式 `accelerate` YAML 配置）？**  
> 每台 DGX Spark 本地只有 1 张 GPU；在不传 `--config_file` 且漏掉 `--multi_gpu` 时，`accelerate launch` 存在回退到单进程启动器而非分布式 `torchrun` 的风险；同时必须指定 `rdzv_backend: static` 以保证 Spark-0 永远为 `RANK=0`、Spark-1 永远为 `RANK=1`。

[后端适配器](../train-agent/src/train_agent/plugins/backends/diffsynth_studio.py#L279)为每个节点准备独立的 `run_spec_rank<N>.json`。[容器入口](../train-agent/docker/diffsynth/entrypoint.py#L159)写入 `effective_config_rank<N>.json`，主节点另写 `effective_config.json`。双机 `accelerate_rank<N>.yaml` 示例如下。
```yaml
compute_environment: LOCAL_MACHINE
distributed_type: MULTI_GPU
num_machines: 2
num_processes: 2
machine_rank: 0                 # Spark-0 为 0，Spark-1 为 1
main_process_ip: 10.0.0.10
main_process_port: 29500
rdzv_backend: static            # 强制静态绑定，严禁 c10d 动态分配 Rank
same_network: true
mixed_precision: "no"           # 关闭 Accelerate 自动混合精度，脚本分模块指定 dtype
```

随后由 `entrypoint.py` 通过 `os.execvp` 直接拉起我们自维护的分布式训练循环脚本 `/opt/h3_runner/diffsynth_h3_train.py`（不再直接跑上游 `examples/.../train.py`，以便在分布式进程内部直接控制 `InitProcessGroupKwargs`、`RANK` 断言、`optimizer_step`、`lora_alpha`、Cosine 调度器、`caption_dropout`、仅含可训练权重的 `save_state()` 与 6-Step 验证出图；同时强制加载 `transformer` + `pdd_fused_heads.safetensors`）：
```bash
# entrypoint.py 在 Spark-0 (NODE_RANK=0) 与 Spark-1 (NODE_RANK=1) 容器内 exec 执行：
accelerate launch \
  --config_file /workspace/output/accelerate_rank${NODE_RANK}.yaml \
  /opt/h3_runner/diffsynth_h3_train.py \
  --run_spec /workspace/output/run_spec_rank${NODE_RANK}.json
```
*(说明：若子任务携带起步权重，`run_spec_rank<N>.json` 中的 `init_lora_path` 固定指向本任务挂载目录内由 Master 物化并同步好的 `/workspace/output/init/init_lora.safetensors`，严禁直接引用宿主机父任务路径。)*

当前训练脚本显式加载 BF16 底座，LoRA 主权重与默认 DDP 梯度为 FP32，导出 A/B 时转为 BF16。详见[训练精度与恢复文件](分布式训练原理与跨机通信带宽分析.md#precision)。

#### 上游 `DiffSynth-Studio` 实测差异与 `DiffSynthBackend` + `diffsynth_h3_train.py` 强制适配规范

核验上游 `DiffSynth-Studio`（MiniMax H3-Image）实现，以下 7 项存在原生差异，**严禁前端配置与实际运行出现静默偏差**（`DiffSynthBackend.validate()` 必须拒绝未实现的参数，且每次运行由 `entrypoint.py` 落盘 `/workspace/output/effective_config.json` 记录真实生效参数）：

| 项目 | 方案目标语义 | `DiffSynth-Studio` 上游默认行为 | `DiffSynthBackend` + `diffsynth_h3_train.py` 强制适配方案 |
| :--- | :--- | :--- | :--- |
| **脚本与库复用边界** | 不 fork 上游库源码，但完全掌控训练循环 | `examples/minimax_h3_image/model_training/train.py` + `runner.py` 缺少契约能力 | `sft:data_process` 复用 `minimax_h3_image` 预处理入口；`sft:train` 由自维护 `diffsynth_h3_train.py` 调用只读 `diffsynth` 模型库接管训练循环 |
| **PDD 输出头** | 原生 6-Step 蒸馏保护 | DiT 前向强依赖 `pdd_fused_heads.safetensors` | `diffsynth_h3_train.py` 加载模型时强制一并载入 `/workspace/models/${MODEL_ID}/files/pdd_fused_heads.safetensors`（受益于整包硬链接，已在目录内） |
| **Step 计数口径（高危）** | **统一按优化器更新步数（`optimizer_step`）** | 原生 `runner.py` / `ModelLogger` 按 **micro-batch** 递增（`grad_accum=8` 时日志 250 步仅更新 ~31 次） | **`diffsynth_h3_train.py` 仅在 `accelerator.sync_gradients == True` 时递增 `optimizer_step`**，并以此统一驱动 `metrics.jsonl`、保存频率、验证频率与 ETA |
| **LoRA Alpha** | 支持 `Alpha = Rank / 2`（如 `64 / 32`） | `add_lora_to_model` 默认 `lora_alpha = lora_rank` | `diffsynth_h3_train.py` 显式透传 `lora_alpha` 至 PEFT `LoraConfig`；若参数组合不受支持则提交时直接 `400` 拒绝，绝不静默跑成 `Alpha=Rank` |
| **导出 `.alpha` 与 ComfyUI 键名（高危）** | ComfyUI 加载强度与训练一致（防 2× 翻倍） | PEFT/DiffSynth 导出的单文件 `.safetensors` 可能不含每层 `.alpha` 标量且键名与 ComfyUI 不一致；缺 `.alpha` 时 ComfyUI 默认 `alpha = rank` 导致强度翻倍 | 1）`diffsynth_h3_train.py` 落盘时在 safetensors `metadata` 记录 `lora_rank`/`lora_alpha`；<br>2）发布阶段由 `lora_assets.py` 按 `ModelProfile.comfyui_lora_format` **转换键名并为每组 `down/up` 显式写入标量 `.alpha`（如 `32.0`）**，再做静态校验与 Phase 0 实机 ComfyUI 验收 |
| **LR 调度器** | 支持 `cosine` + Warmup | 原生默认线性 Warmup 后恒定（`constant_with_warmup`） | `diffsynth_h3_train.py` 按 `run_spec.json` 挂载 `get_cosine_schedule_with_warmup`；未支持的调度器枚举在 `validate()` 阶段直接拒绝 |
| **动态宽高比** | 保留原图比例缩放对齐 32px | 同时传 `--height` 和 `--width` 会执行固定尺寸居中裁剪 | `mode="max_pixels"` 时**严格不传 `--height`/`--width`**，仅传 `--max_pixels`；仅在 `mode="fixed"` 时传固定宽高 |

<a id="parallel-strategy"></a>

### 6.4 双机并行策略：DDP 完整基模加载、并行方式对比与单点落盘规范

#### 1. 节点加载机制：模型完整加载，数据/批次切分
在本方案的 **DDP（Distributed Data Parallel，数据并行）** 模式下，**每台 DGX Spark 加载的都是完整的基模权重，不跨机切分模型参数**，切分并行的是数据分片与训练 Batch：
- **`P_ENCODING`（离线预缓存）**：Spark-0 与 Spark-1 各自加载完整的 `text_encoder`（63 GB Qwen3-VL-32B）+ `vae`（2.2 GB），各处理 **50% 的样本分片**，退出容器后释放全部内存。
- **`T_TRAINING`（双机 DDP 训练）**。Spark-0 和 Spark-1 各自加载完整的 BF16 `transformer`（33.1B 约 66.2 GB，即 61.65 GiB）、PDD 融合头和 LoRA。两机各读本地图文缓存中的不同批次，累积窗口末尾按桶归约 FP32 LoRA 梯度，随后各自更新。另有初始化广播、loss 标量归约及快照同步等开销。
- *(概念澄清：`transformer/` 目录下看到的 `model-00001-of-00012.safetensors` 仅是 HuggingFace 为方便存储做的磁盘分卷，加载进内存时两台机器都会将全部 12 个文件读入拼成完整的 33.1B DiT。)*

#### 2. 双机并行方式与链路预算

下表按**每机、每次优化器更新、单向发送**计量。接收量相同。基准为 BF16 冻结 DiT、FP32 LoRA，目标模块与[首跑参数统计](../docs/2026-12-14_双机DGX-Spark首次全链路缓存与训练实机调试报告.md#L220)一致。仅 DDP 是当前 H3 训练实现。

| 并行方式 | 主要跨机流量 | Rank 32，累积 4 次 | Rank 64，累积 8 次 |
| --- | --- | ---: | ---: |
| DDP 完整副本 | 末次归约完整 LoRA 梯度 | 0.620 GB | 1.240 GB |
| 冻结底座分片，LoRA 复制 | 每微批两次收集底座，末次归约 LoRA 梯度 | 265.42 GB | 530.84 GB |
| FSDP 全部分片算例 | 每微批两次收集底座与 LoRA，末次归约并切分梯度 | 267.59 GB | 540.14 GB |

200 Gb/s 的单向线速上限为 25 GB/s。两组 DDP 的纯传输下限分别约 24.81 ms 和 49.62 ms。全部分片的下限分别约 10.70 s 和 21.61 s。实际等待受计算重叠、分片范围和驻留策略影响。未用同一配置实测时，无法据此给出双机加速比。

**当前选择**。单机能容纳完整训练状态时优先采用 DDP。若权重成为容量瓶颈，再评估 FSDP、ZeRO-3 或按层划分的流水线并行。张量并行会在层内交换中间结果，需单独评估时延。详见[各类并行方式](分布式训练原理与跨机通信带宽分析.md#parallel)、[分片公式与累积](分布式训练原理与跨机通信带宽分析.md#sharding)和[带宽选型](分布式训练原理与跨机通信带宽分析.md#bandwidth)。

#### 3. 可发布权重、故障恢复快照与中途验证采样的分离规范（核心纠偏）

必须严格区分 **「跨阶段初始化（Phase 1 → Phase 2）」** 与 **「同阶段故障精确续训（Mid-Stage Resume）」**，绝不能将纯 LoRA `.safetensors` 权重等同于完整训练状态快照：

| 产物类型 | 权威存放位置（Spark-0 单点权威） | 包含内容与单份体积 | 保留策略 | 核心用途 |
| :--- | :--- | :--- | :--- | :--- |
| **可发布 LoRA 权重**（`lora_checkpoints` 表） | `/srv/train-work/jobs/<id>/checkpoints/`（仅 `rank == 0` 写入） | BF16 LoRA A/B（Rank 32 约 310 MB，Rank 64 约 620 MB，元数据含 `lora_rank`/`lora_alpha`）；**不含优化器/调度器/RNG 状态** | 按 `save_every_steps` 全量保留，发布后可手动清理未选中步数（`is_pruned=1`） | 1. 6-Step 质量对比与转换发布正式 `lora_assets`<br>2. **新建子 Job 精修/分支初始化**（Master 物化复制到子任务 `init/init_lora.safetensors` 并同步 Worker，不继承旧优化器动量）<br>3. 无完整快照时的 `weights_only` 热启动 |
| **故障恢复训练快照**（滚动窗口） | `/srv/train-work/jobs/<id>/resume_states/step_<N>/`（全 Rank 参与保存，经 `gather_object` 汇聚至 Spark-0 统一封口） | FP32 LoRA 主权重（跳过完整冻结底座）+ AdamW 优化器状态 + LR 调度器 + **全参与 Rank 的 RNG 状态（`random_states_0.pkl` + `random_states_1.pkl`）** + 当前 `step`/`epoch` 元数据（大小取决于 Rank 和优化器） | **滚动只保留最近 1~2 份**（默认 `keep_last_snapshots = 2`），校验全 Rank 文件齐全并原子写 `latest.json`（含 `complete_ranks: [0,1]`）后才删除更旧快照 | **同任务崩溃/断电/掉线后的精确原地续训**（`resume_mode = "exact_state"`，Master 单向 200GbE 同步完整目录给 Spark-1，不丢失 AdamW 动量、学习率与双机 RNG 进度） |

- **关于「同任务原地续训」与「新建子 Job（精修/回退分支）」的极简边界**：
  - **同任务故障恢复（原地继续，不建 `attempt` 子目录）**：
    - 崩溃后从最近完好快照（如 `step_500`，须校验 `latest.json.complete_ranks` 覆盖当前全部参与节点）原地续训时，Server 先执行一次残尾清理（`DELETE FROM train_metrics WHERE job_id = ? AND step > 500` 并清理 `step > 500` 的残缺文件），然后直接在 `/srv/train-work/jobs/<id>/` 接着往 `501, 502...` 跑；
    - 容器 stdout 日志按运行轮次和分布式进程编号保留，如主节点的 `logs/run_1_rank0.log`、`logs/run_2_rank0.log`。
  - **跨分辨率精修（720p → 1080p）或用户主动回退历史步数改超参**：
    - 一律创建一条**新的 `train_jobs` 记录**（写入 `parent_job_id` + `init_checkpoint_id` 保留血缘），天然独立目录与独立曲线，互不污染。
- **关于 `DiffSynth-Studio` 原生行为的两项关键适配细节**：
  1. **新建子 Job 权重初始化（720p → 1080p / 分支调参）**：Server 仅向 Master 传 `init_checkpoint_id`；Master 在 `T_SYNC_ASSETS` 阶段校验源 `.safetensors` 的 `sha256` 并复制到当前子任务目录 `/srv/train-work/jobs/<id>/init/init_lora.safetensors`（写 `init/manifest.json`），经 200GbE `rsync` 同步 `jobs/<id>/init/` 至 Spark-1（BF16 A/B 的体积见上表），双机容器统一从 `/workspace/output/init/init_lora.safetensors` 加载起步权重并以全新优化器/学习率开训（父任务即使后续清理中间权重也不影响子任务）。
  2. **同任务精确故障续训（`exact_state`）与跨机本地盘 RNG 汇聚协议**：
     - **跳过冻结底座**。[LoRA 保存与加载钩子](../train-agent/docker/diffsynth/diffsynth_h3_train.py#L839)只序列化 FP32 可训练参数，避免在每份恢复快照中重复写入约 66.2 GB 的冻结 DiT。
     - **双机本地盘 RNG 状态汇聚（解决 `random_states_1.pkl` 缺失冲突）**：`accelerator.save_state(step_dir)` 由双机共同调用，rank 0 在 Spark-0 写出权重/优化器/调度器/`random_states_0.pkl`，rank 1 在 Spark-1 本地写出 `random_states_1.pkl`（几十 KB）。紧接 `save_state()` 后，rank 1 通过 `torch.distributed.gather_object()` 将 `random_states_1.pkl` 字节回传给 rank 0 落盘至 Spark-0 同目录；rank 0 核验全部文件齐全后，**才原子写入 `resume_states/latest.json`（含 `complete_ranks: [0, 1]` 与文件清单）**并滚动清理旧快照，rank 1 同步清理本机临时副本。*(注：若未来接入无法在容器内 `gather_object` 的第三方后端，则改为由 Master Agent 反向 `rsync` 拉取 Worker 的 `random_states_1.pkl` 后再封口 `latest.json`。)*
     - **续训单向恢复**：续训前 Master 校验 `latest.json.complete_ranks` 完整后，通过 200GbE `rsync --delete` 将 Spark-0 上 100% 完整的 `resume_states/step_<N>/`（含 `random_states_0.pkl` 与 `random_states_1.pkl`）同步到 Spark-1，双机调用 `accelerator.load_state()` + `accelerator.skip_first_batches()` 精确续跑；若快照不完整或后端未启用完整快照，则明确阻断 `exact_state` 并提示降级使用 `resume_mode = "weights_only"`。
- **中途 6-Step 验证采样默认仅在 `rank == 0` 执行**。主节点生成整批验证图并写入清单，`rank == 1` 在 `dist.barrier()` 等待，双机默认等待上限为 1800 秒。第 0 步和末步验证同样需要同步。

---

## 7. 容错、双机看门狗（Watchdog）与异常恢复

### 7.1 双机“半边死亡”、脑裂与四类超时分层防护

分布式训练与离线预缓存需同时防御两类故障：**① 训练期单机崩导致另一台卡在 NCCL 死等；② 无 NCCL 的预缓存期断网导致 Worker 孤儿容器继续空跑写盘**。系统通过明确分工的四类超时与双向租约看门狗兜底：

| 超时类型 | 配置位置与默认值 | 职责与触发动作 |
| :--- | :--- | :--- |
| **1. Master 心跳超时** | `agent.master.toml`: `heartbeat_timeout_sec = 30` | **检测 Worker 节点失联**。连续 30s 未收到 Worker 心跳 → Master 立即强杀 Spark-0 容器，将任务置为 `FAILED (WORKER_HEARTBEAT_TIMEOUT)`。 |
| **2. Worker 本地租约 TTL** | `agent.worker.toml`: `worker_lease_ttl_sec = 45`（**须大于 Master 30s**） | **反向防脑裂（尤其保护无 NCCL 的预缓存阶段）**。Worker 连续 45s 未在心跳响应中获得 `lease.action = "renew"`（或收到 `abort`）→ Worker **自主 `docker stop/kill` 停止本地容器**并重置为 `idle`；重连后双方核对 `run_token`，确认旧容器已退出才接受新任务。 |
| **3. PyTorch Process Group 超时** | 容器 `TRAIN_PG_TIMEOUT_SEC = 1800` → `InitProcessGroupKwargs(timeout=...)` | 双机任务的 `AllReduce`、`dist.barrier()` 等集合通信默认等待 30 分钟，包含 Worker 等待 Master 验证的时间。 |
| **4. 训练进度停滞超时** | `TrainJobSpec.runtime.progress_stall_timeout_seconds = 2400` | 双机默认 40 分钟，给模型加载和整批验证留出余量。Master 观察训练步、检查点和验证清单，超时后中止任务。 |

补充联动规则：
1. **容器退出精准归因与秒级联动**：`DockerRunner` 严禁仅凭 `ExitCode == 137` 判定为正常中止，必须结合 `docker inspect` 的 `.State.OOMKilled` 与本地 `stop_requested` / `stop_reason` 标记按第 5.4 节 4 级优先级分类（一旦 `.State.OOMKilled == true` 或 `ExitCode == 42`，即便 `ExitCode == 137` 也必须定性为 `FAILED (OOM_KILLED)`；未发过 `stop` 的 `137`/`143` 定性为 `FAILED (CONTAINER_KILLED_EXTERNALLY)`）。同一 `run_token` 下任意节点出现非零故障退出 → Master **1 秒内**向另一节点发送 `stop`（标记 `stop_reason = "peer_failed"`，且下一次心跳响应置 `lease.action = "abort"` 双重兜底）。
2. **优雅早停与产物/快照保留**：用户在 WebUI 点击「停止训练」时，Master 标记 `stop_requested = true, stop_reason = "user_cancel"` 并下发 `stop(timeout_sec=15)`，清理双机容器，同时完整保留 `jobs/<job_id>/checkpoints/` 与最近 1~2 份 `resume_states/`。

### 7.2 GB10 统一内存（UMA）专属保护

- **⚠️ 中途 6-Step 验证采样防 OOM 铁律（必看）**：
  - 训练时只加载约 66.2 GB 的 BF16 DiT 及相关训练组件，Qwen3-VL-32B 已卸载。[首跑的双机内存记录](../docs/2026-12-14_双机DGX-Spark首次全链路缓存与训练实机调试报告.md#L52)仅供相应 720p 配置参考，1080p 与不同 Rank 需重新测峰值。
  - 中途验证使用预编码提示词。此时再加载完整的 Qwen3-VL-32B 可能超过容器内存上限。
  - **强制方案**：通过主节点独立的验证词缓存资产（`feature_caches(cache_type='val_prompt')`，落地 `/srv/train-work/val-cache/<val_cache_id>/`），提前由 Spark-0 单机花 ~10 秒将验证词集合中的 3~6 条固定 Prompt 编码为 `embeddings.pt`（约十几 MB，**仅存主节点，不同步 Worker**）并退出释放 Qwen3-VL。到了训练中途采样时，`rank == 0` 仅使用常驻内存的 DiT + 只读挂载的 `/workspace/val-cache/<val_cache_id>/embeddings.pt` + 轻量 2.2 GB VAE（+ 12 MB `pdd_fused_heads.safetensors`）直接跑 6 步出图，额外内存开销极小、零 OOM 风险，且修改验证提示词绝不连累 1 万张图的大缓存失效。
- **阶段切换清场**：`P_ENCODING`（预缓存）容器**完全退出并确认 `docker inspect` 状态为已删除**后，Master 等待双机上报一次新心跳，确认两机 `mem_available_gb >= 105` 再放行 `T_TRAINING`（DiT 训练），杜绝 Qwen3-VL 残留与 33.1B DiT 撞车。
- **Page Cache 提示**：如果 Linux Page Cache 占用过高导致 `MemAvailable` 告警但无活跃训练容器，Preflight 明确提示缓存水位，必要时可由宿主机运维脚本执行 `sync && echo 3 > /proc/sys/vm/drop_caches`。

### 7.3 Agent 重启后的自愈逻辑

- Master 将所有任务状态实时落盘至 `/srv/train-work/agent-state/jobs/<job_id>.json`（原子写 tmp + rename）。
- 若 `train-agent` 进程意外重启：
  - 启动时扫描本地所有带 Label `train_agent.managed=true` 的 Docker 容器；
  - 若对应 `run_token` 已不是活跃任务（僵尸容器），立即 `docker rm -f` 清理释放内存；
  - 若 Master 异常重启且在 **45 秒租约窗口内**由 `systemd` 快速拉起（通常 3~5 秒），Master 从 `agent-state/jobs/<job_id>.json` 恢复活跃 `run_token` 并继续在心跳中对 Worker 下发 `lease.action = "renew"`，可无感接管正在运行的双机训练容器；若 Master 宕机超过 45 秒，Worker 自动停容器止损，避免空烧 GPU。

---

## 8. 工程目录、配置规范与 `server/` 集成清单

### 8.1 `train-agent/` 目录规划（建议将当前 `traing-agent` 更名为 `train-agent`）

```text
train-agent/
├── pyproject.toml                   # 轻依赖: fastapi, uvicorn, httpx, pydantic, psutil, docker
├── agent.master.toml.example        # Spark-0 主节点配置样例
├── agent.worker.toml.example        # Spark-1 从节点配置样例
├── docker/
│   ├── common/
│   │   └── contract_sdk.py          # 容器侧契约工具库 (写 metrics.jsonl / index.json / samples)
│   └── diffsynth/
│       ├── Dockerfile.arm64         # 基于 NGC ARM64 PyTorch + Commit Pin 只读 DiffSynth-Studio
│       ├── entrypoint.py            # 外层容器分发器: 校验 run_spec / 写 effective_config / 渲染 accelerate YAML
│       ├── diffsynth_h3_train.py    # 自维护 DDP 训练循环 (~300行, 消费只读 diffsynth 库, 接管契约/alpha/save_state/采图)
│       └── val_precache.py          # 仅 Spark-0 运行的 Qwen3-VL 验证词编码脚本
├── deploy/
│   ├── train-agent.service          # systemd 守护进程单元文件
│   └── rsyncd.conf.example          # 仅绑定 ConnectX-7 的只读高速 rsyncd 配置
└── src/train_agent/
    ├── config.py                    # TOML 配置解析 (role = master | worker)
    ├── models.py                    # 通信协议 Pydantic Schema (PrecacheJobSpec, TrainJobSpec, Heartbeat, Event)
    ├── telemetry.py                 # 采集 GB10 统一内存/GPU/NVMe/ConnectX-7 RDMA 状态
    ├── docker_runner.py             # Docker 容器拉起、Label 追踪、日志流、安全强杀
    ├── sync.py                      # rsyncd 增量拉取、进度解析、manifest 校验、缓存 LRU
    ├── preflight.py                 # 训前自检 (内存/镜像/RDMA/连通性)
    ├── plugins/
    │   ├── registry.py              # 二维插件注册表 (自动加载 ModelProfile + TrainerBackend)
    │   ├── model_schema.py          # ModelProfile 定义与 TOML 加载器
    │   ├── backend_base.py          # TrainerBackend 抽象基类与 BackendCapabilities
    │   ├── dataset_views.py         # canonical_manifest.jsonl -> 各后端零拷贝视图生成器
    │   ├── models/
    │   │   └── minimax_h3_image.toml # MiniMax H3-Image 模型插件 (新增模型只需加 TOML)
    │   └── backends/
    │       ├── diffsynth_studio.py  # 首发: DiffSynth-Studio 双机 DDP 后端插件
    │       └── ...                  # 未来: simpletuner.py / diffusion_pipe.py / ai_toolkit.py
    ├── master/
    │   ├── api.py                   # 对标注 Server 的 HTTP/SSE/插件发现接口 + 接收 Worker 心跳
    │   ├── orchestrator.py          # 双任务解耦状态机 (precache_job + train_job) + 集群锁 + 双机 Barrier
    │   ├── watchdog.py              # 双机健康巡检、超时止损、回调重试
    │   └── node_executor.py         # LocalExecutor 与 RemoteWorkerClient 统一抽象
    └── worker/
        └── api.py                   # Worker 本地 HTTP 指令接收端 + 后台心跳循环
```

### 8.2 配置文件对照示例（Master vs Worker）

**Spark-0（`agent.master.toml`）**：
```toml
role = "master"
node_id = "spark-0"

[network]
server_listen = "127.0.0.1:9100"          # 给同机 image-auto-labeling Server 调用
cluster_listen = "10.0.0.10:9100"         # 给 Worker 上报心跳
rdma_ip = "10.0.0.10"
rdma_ifname = "enp1s0f0np0"               # 按实际 ip link 填写
rdzv_port = 29500
rsync_port = 8730

[auth]
server_token = "replace-with-random-token"
cluster_secret = "replace-with-shared-cluster-secret"

[paths]
model_root = "/srv/model"
dataset_root = "/srv/train-data"
work_root = "/srv/train-work"
state_dir = "/srv/train-work/agent-state"

[limits]
min_available_mem_gb = 105.0
container_mem_limit_gb = 116.0
heartbeat_timeout_sec = 30
```

**Spark-1（`agent.worker.toml`）**：
```toml
role = "worker"
node_id = "spark-1"

[network]
worker_listen = "10.0.0.11:9101"          # 仅监听 ConnectX-7，接收 Master 指令
master_url = "http://10.0.0.10:9100"
rdma_ip = "10.0.0.11"
rdma_ifname = "enp1s0f0np0"
rsync_port = 8730

[auth]
cluster_secret = "replace-with-shared-cluster-secret"

[paths]
model_root = "/srv/model"
dataset_root = "/srv/train-data"
work_root = "/srv/train-work"
state_dir = "/srv/train-work/agent-state"

[limits]
min_available_mem_gb = 105.0
container_mem_limit_gb = 116.0
heartbeat_interval_sec = 5
worker_lease_ttl_sec = 45                 # 连续 45s 未获 Master 续租则本地自主强杀计算容器
```

### 8.3 现有 `image-auto-labeling/server` 最小侵入扩展与完整 SQLite DB 结构

沿用现有 [server/app/models/tasks.py](../server/app/models/tasks.py) 的 SQLite + Repository 模式，无需额外数据库。核心服务与接口扩展：

1. **新增服务**：
   - `server/app/services/local_models.py`：本地模型整包/组件硬链接绑定至 `/srv/model/<model_id>/files/`，生成 `id.txt`、`manifest.json`、`.verified` 并入库 `local_models`。
   - `server/app/services/dataset_export.py`：
     - **磁盘真源原则**：导出数据**一律以磁盘上现存图片及图片旁同名 `.json` sidecar 的 `caption` 字段为唯一真源**（兼容 `skipped` 状态但磁盘已有有效标注的样本；多目录/多任务合并时按图片绝对路径去重，跳过已删除或无有效 `.json` 的文件；天然兼容未来人工编辑 `.json` 与删除坏截图）；
     - **预览与打包一致**：前端「质检预览」生成确定性临时清单（`preview_snapshot_id`），确认导出时直接消费同一份清单打包无压缩 WebDataset 分片 `/srv/train-data/<dataset_id>/shards/shard_XXX.tar`，写入 `id.txt`、`manifest.json`、`.verified` 并入库 `exported_datasets`。
   - `server/app/services/lora_assets.py`：发布正式 LoRA 时，先按 `ModelProfile.comfyui_lora_format` 执行 **ComfyUI 兼容键名转换与每层 `.alpha` 标量张量显式写入 + 静态完整性断言**（杜绝缺 `.alpha` 导致 ComfyUI 强度翻倍为 2×），将成品归档至 `/srv/lora-assets/<lora_id>/` 并计算最终 `sha256`，支持一键硬链接发布到 `/home/<user>/models/loras/` 及清理废弃中间 Checkpoint。
2. **新增控制器 `server/app/controllers/training.py` & `loras.py`**：
   - 前端接口：本地模型管理、集群节点监控、插件能力发现（代理 `GET /api/v1/plugins`）、数据集导出、**独立特征缓存管理（创建/查看/清理）**、**纯 DiT 训练提交/早停/续训**、Loss 曲线、中间采样对比矩阵、LoRA 资产发布与下载；
   - 内部回调接口：`POST /api/internal/training/events`（接收 Master Agent 推送并幂等入库）。

#### 完整 SQLite 建表结构（`server/app/models/training.py`）

> 说明：通用主键 `id` 及 `created_at` / `updated_at` / `started_at` / `finished_at` 时间戳不再赘述，下面重点对所有业务字段逐一标注用途与约束。

```sql
-- ============================================================================
-- 1. 本地基础模型资产表 (主从双机同步，落地 /srv/model/<id>)
-- ============================================================================
CREATE TABLE IF NOT EXISTS local_models (
    id                 TEXT PRIMARY KEY,
    display_name       TEXT NOT NULL,                 -- 前端展示名(如"MiniMax H3-Image BF16")；与磁盘目录解耦，可随时重命名不影响缓存与历史任务
    model_profile_id   TEXT NOT NULL,                 -- 绑定的模型插件 ID(如 minimax_h3_image / qwen_image)，决定默认 LoRA 目标层、验证步数、最小显存水位等规则
    bind_mode          TEXT NOT NULL CHECK (bind_mode IN ('bundle_dir', 'component_assembly')),
                                                      -- 登记方式：bundle_dir=整包硬链接(如 ~/models/MiniMax-H3-Image)；component_assembly=按组件拼装(如 ComfyUI 单文件版)
    source_paths_json  TEXT NOT NULL,                 -- Spark-0 上原始权重绝对路径 JSON(用于溯源、重新校验或跨分区重启后恢复 mount --bind)
    mount_dir          TEXT NOT NULL UNIQUE,          -- 统一挂载根目录 /srv/model/<id>(容器与 rsyncd 的唯一标准入口)
    revision_sha256    TEXT NOT NULL,                 -- 模型 manifest.json 的全量内容摘要；Worker 靠它判断权重是否变更，也作为下游 feature_caches 失效的依据
    total_bytes        INTEGER NOT NULL,              -- 权重总字节数；用于 Preflight 校验 Worker 剩余 NVMe 空间及前端展示同步进度百分比
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL
);

-- ============================================================================
-- 2. 训练镜像版本管理表 (登记 Spark-0 本地 Registry 镜像版本，追踪 digest 与双机同步态)
--    说明：不做在线 docker build；专管显式不可变版本 Tag、精确 sha256 校验、默认切换与一键回滚
-- ============================================================================
CREATE TABLE IF NOT EXISTS trainer_images (
    id                   TEXT PRIMARY KEY,            -- 如 img_diffsynth_20261213_v1
    backend_id           TEXT NOT NULL,               -- 关联训练后端插件(如 diffsynth_studio / simpletuner / diffusion_pipe)
    image_ref            TEXT NOT NULL UNIQUE,        -- 完整不可变镜像地址(如 10.0.0.10:5000/h3-diffsynth:2026.12.1-arm64，严禁使用 :latest)
    image_digest         TEXT NOT NULL,               -- Docker 镜像精确 sha256 digest/ID；双机一致性校验唯一真源，防同名 Tag 漂移
    upstream_commit      TEXT NOT NULL DEFAULT '',    -- 镜像内固化的上游训练框架 Git Commit(如 DiffSynth-Studio@a1b2c3d)，便于问题溯源
    contract_version     TEXT NOT NULL DEFAULT 'v1',  -- 遵守的容器运行时契约版本(v1)，保证与当前 train-agent 兼容
    cache_schema_version TEXT NOT NULL DEFAULT 'v1',  -- 该镜像对应的特征缓存结构版本；参与 feature_caches.cache_key 防止升级后误读旧缓存
    synced_nodes_json    TEXT NOT NULL DEFAULT '[]',  -- 已核验拥有相同 image_digest 的节点列表(如 ["spark-0","spark-1"])，由心跳自动更新
    is_default           INTEGER NOT NULL DEFAULT 0,  -- 是否为该 backend_id 当前默认版本(0/1，同后端最多 1 条为 1)，支持秒级切回旧版回滚
    status               TEXT NOT NULL CHECK (status IN ('active', 'deprecated')),
                                                      -- active=可选用；deprecated=已弃用(新建任务隐藏，但保留历史任务外键血缘)
    notes                TEXT NOT NULL DEFAULT '',    -- 版本变更日志(如"支持 H3-Image pdd_fused_heads 与 optimizer_step 计数")
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS trainer_images_backend_idx ON trainer_images (backend_id, status, is_default);

-- ============================================================================
-- 3. 导出数据集快照表 (主从双机同步，落地 /srv/train-data/<id>，与模型解耦)
-- ============================================================================
CREATE TABLE IF NOT EXISTS exported_datasets (
    id                   TEXT PRIMARY KEY,
    display_name         TEXT NOT NULL,               -- 数据集快照名称(如"二次元柔光画风_10k_v1")
    source_task_ids_json TEXT NOT NULL,               -- 溯源字段：由哪些上游 image_caption 任务导出合并而成，便于追溯标注批次
    trigger_word         TEXT NOT NULL DEFAULT '',    -- 导出时统一拼接在每条 caption 句首的触发词(如 "xyz_style，")；后续发布 LoRA 时自动带入默认触发词
    filter_rules_json    TEXT NOT NULL,               -- 质检过滤规则快照(拒答词/黑名单词/长度上下限/剔除数量)，保证数据集完全可复现
    sample_count         INTEGER NOT NULL,            -- 清洗后的有效图文对总数；作为预缓存完成校验(count(shard_0)+count(shard_1)==sample_count)的基准真值
    shard_count          INTEGER NOT NULL,            -- 生成的无压缩 WebDataset .tar 分片个数，决定双机 50/50 切分粒度与同步分片校验数
    format               TEXT NOT NULL DEFAULT 'webdataset_tar',
                                                      -- 导出存储格式标识(当前固定 webdataset_tar)，预留未来扩展视频分片或编辑对格式
    mount_dir            TEXT NOT NULL UNIQUE,        -- 宿主机统一路径 /srv/train-data/<id>(与模型目录解耦，可被多个模型/后端复用)
    revision_sha256      TEXT NOT NULL,               -- 数据集 manifest.json 内容摘要(聚合所有 .tar 分片哈希)；一旦数据重导，自动触发下游特征缓存重新计算
    total_bytes          INTEGER NOT NULL,            -- 所有 .tar 分片总字节数；用于 Preflight 磁盘预检与 200GbE 同步进度条
    created_at           TEXT NOT NULL
);

-- ============================================================================
-- 4. 验证提示词集合表 (管理跨实验复用的固定跨域验证评测集，如"二次元风格6题评测集")
-- ============================================================================
CREATE TABLE IF NOT EXISTS val_prompt_sets (
    id                 TEXT PRIMARY KEY,
    name               TEXT NOT NULL,                 -- 集合名称(如"二次元通用风格6题评测集")
    description        TEXT NOT NULL DEFAULT '',      -- 用途说明(如覆盖人物特写/全身动作/纯风景空镜/复杂光影)
    default_seed       INTEGER NOT NULL DEFAULT 42,   -- 集合默认固定随机种子，确保不同实验/不同步数严格控制变量对比
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL
);

-- ============================================================================
-- 5. 验证提示词明细表 (集合内的每一条提示词，驱动前端采样矩阵的行头与提示词快照)
-- ============================================================================
CREATE TABLE IF NOT EXISTS val_prompt_items (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    set_id             TEXT NOT NULL REFERENCES val_prompt_sets(id) ON DELETE CASCADE,
                                                      -- 所属验证集合
    sort_order         INTEGER NOT NULL,              -- 排序下标(0, 1, 2...)，直接对应采样对比矩阵的行坐标 prompt_index
    label              TEXT NOT NULL,                 -- 短标题(如"雨夜机甲少女"、"雪景铁道空镜")，用于前端对比矩阵行头展示
    prompt_text        TEXT NOT NULL,                 -- 完整验证提示词(含风格触发词，例如 "xyz_style，...")
    seed               INTEGER,                       -- 可选单条覆写种子；为 NULL 时继承 val_prompt_sets.default_seed
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL,
    UNIQUE (set_id, sort_order)
);

-- ============================================================================
-- 6. 统一缓存资产表 (合并"训练特征缓存"与"验证词缓存"，以 cache_type 严格区分)
--    - cache_type = 'train_feature': 落地 /srv/train-work/cache/<id>，双机同步，绑定 dataset_id + resolution_profile
--    - cache_type = 'val_prompt'   : 落地 /srv/train-work/val-cache/<id>，仅 Spark-0 存放，绑定 val_prompt_set_id，纯文生图无需分辨率
-- ============================================================================
CREATE TABLE IF NOT EXISTS feature_caches (
    id                     TEXT PRIMARY KEY,
    cache_type             TEXT NOT NULL CHECK (cache_type IN ('train_feature', 'val_prompt')),
                                                      -- 资产类型：train_feature=训练集特征缓存(Qwen3-VL+VAE，双机同步)；
                                                      -- val_prompt=验证词文本嵌入缓存(仅Qwen3-VL，仅存主节点)
    cache_key              TEXT NOT NULL UNIQUE,      -- 确定性内容指纹：用于 O(1) 精准查重复用，避免重复编码
                                                      -- train_feature: sha256('train'+dataset_rev+model_rev+te_precision+resolution_profile+backend_id+schema_ver)
                                                      -- val_prompt   : sha256('val'+model_rev+te_precision+canonical_json(prompts)+backend_id+schema_ver)
    display_name           TEXT NOT NULL,             -- 人类可读名(如"二次元10k × H3-BF16 × 1080p" 或 "通用6题验证集 × H3-BF16")
    dataset_id             TEXT REFERENCES exported_datasets(id),
                                                      -- 仅 cache_type='train_feature' 必填：绑定源数据集快照；val_prompt 时为 NULL
    val_prompt_set_id      TEXT REFERENCES val_prompt_sets(id) ON DELETE SET NULL,
                                                      -- 仅 cache_type='val_prompt' 必填：绑定源验证词集合(SET NULL 防止删集合破坏历史缓存血缘)
    prompts_snapshot_json  TEXT,                      -- 仅 cache_type='val_prompt' 必填：生成缓存当时的完整提示词列表快照(label/text/seed)，
                                                      -- 必要性：用户后续修改 val_prompt_items 时，已生成的旧缓存仍能准确知道自己编的是哪几句词
    model_id               TEXT NOT NULL REFERENCES local_models(id),
                                                      -- 绑定源基础模型；不同模型的 Text Encoder 隐状态与 VAE 通道完全不互通
    backend_id             TEXT NOT NULL,             -- 生成该缓存的训练后端(如 diffsynth_studio)；隔离不同框架的序列化格式
    cache_schema_version   TEXT NOT NULL DEFAULT 'v1',-- 后端缓存结构版本号；框架升级改格式时递增版本号防脏读
    resolution_profile     TEXT,                      -- train_feature 必填(如 720p_ar / 1080p_ar，因 VAE Latent 绑定分辨率)；
                                                      -- val_prompt 纯文生图时为 NULL(同一份验证词嵌入全分辨率通用；预留未来图生图参考图验证可填)
    text_encoder_precision TEXT NOT NULL,             -- 编码精度(bf16 / fp8 / int8)，确保训练与验证的文本隐状态分布一致
    item_count             INTEGER NOT NULL DEFAULT 0,-- train_feature=校验通过的样本总数；val_prompt=已编码的验证提示词条数
    total_bytes            INTEGER NOT NULL DEFAULT 0,-- 磁盘占用体积(train_feature ~25-30GB；val_prompt ~10MB)，用于空间统计与 LRU 回收
    mount_dir              TEXT NOT NULL UNIQUE,      -- train_feature=/srv/train-work/cache/<id>；val_prompt=/srv/train-work/val-cache/<id>
    synced_nodes_json      TEXT NOT NULL DEFAULT '[]',-- 已完成 .verified 校验的节点列表：train_feature 通常为 ["spark-0","spark-1"]，val_prompt 固定仅 ["spark-0"]
    status                 TEXT NOT NULL CHECK (status IN ('building', 'ready', 'failed', 'evicted')),
                                                      -- 生命周期：building=编码中；ready=可被训练任务选择；failed=失败可重试；evicted=已被 LRU 清理但保血缘
    last_used_at           TEXT,                      -- 最近一次被训练任务命中的时间，用于 NVMe LRU 淘汰(通常仅淘汰大体积 train_feature)
    created_at             TEXT NOT NULL,
    updated_at             TEXT NOT NULL,
    CHECK (
        (cache_type = 'train_feature' AND dataset_id IS NOT NULL AND resolution_profile IS NOT NULL AND val_prompt_set_id IS NULL)
        OR
        (cache_type = 'val_prompt' AND val_prompt_set_id IS NOT NULL AND prompts_snapshot_json IS NOT NULL AND dataset_id IS NULL)
    )
);
CREATE INDEX IF NOT EXISTS feature_caches_lookup_idx
    ON feature_caches (cache_type, model_id, backend_id, status);

-- ============================================================================
-- 7. 独立缓存生成任务记录表 (统一驱动 train_feature 与 val_prompt 两类缓存产出)
-- ============================================================================
CREATE TABLE IF NOT EXISTS precache_jobs (
    id                 TEXT PRIMARY KEY,
    feature_cache_id   TEXT NOT NULL REFERENCES feature_caches(id),
                                                      -- 关联目标缓存资产(单次任务只产 1 份缓存；同份缓存失败重试允许新建记录，表级呈 N:1 关系，由下方部分唯一索引保证同缓存同时仅 1 个活跃构建任务)
    trainer_image_id   TEXT NOT NULL REFERENCES trainer_images(id),
                                                      -- 执行本次编码所使用的训练镜像版本记录
    image_digest       TEXT NOT NULL,                 -- 运行时镜像精确 sha256 快照，保证可复现
    target_nodes_json  TEXT NOT NULL,                 -- train_feature=["spark-0","spark-1"] 双机 50/50 加速；val_prompt=["spark-0"] 仅主节点单机
    status             TEXT NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
                                                      -- 执行态；与资产态 feature_caches.status 分离，失败后可发起新 precache_job 重试而不覆盖历史失败记录
    current_stage      TEXT NOT NULL,                 -- 当前子阶段(P_PREFLIGHT / P_SYNC / P_ENCODING / P_MERGING / P_VAL_ENCODING)
    progress_pct       REAL NOT NULL DEFAULT 0.0,     -- 已编码条目百分比(0.0 ~ 100.0)，用于前端实时进度展示与 ETA 估算
    error_code         TEXT,                          -- 结构化错误码(如 OOM_KILLED / WORKER_HEARTBEAT_TIMEOUT / MERGE_COUNT_MISMATCH)
    error_detail       TEXT,                          -- 完整错误上下文/尾部容器日志摘要，供排错
    created_at         TEXT NOT NULL,
    started_at         TEXT,
    finished_at        TEXT
);
-- 保证同一份 feature_cache 同一时刻最多只有 1 个活跃构建任务，同时保留 N:1 失败重试历史记录
CREATE UNIQUE INDEX IF NOT EXISTS precache_jobs_active_cache_uidx
    ON precache_jobs (feature_cache_id)
    WHERE status IN ('queued', 'running');

-- ============================================================================
-- 8. 纯 DiT 训练任务表 (单任务单分辨率：显式选择 1 个训练缓存 + 可选 1 个验证词缓存)
-- ============================================================================
CREATE TABLE IF NOT EXISTS train_jobs (
    id                 TEXT PRIMARY KEY,
    display_name       TEXT NOT NULL,                 -- 实验名称(如"H3二次元_1080p精修_r64_lr4e5")，方便多轮调参横向对比
    model_id           TEXT NOT NULL REFERENCES local_models(id),
                                                      -- 使用的本地基座模型
    model_profile_id   TEXT NOT NULL,                 -- 冗余快照模型插件 ID，防止未来插件配置调整影响历史任务展示
    backend_id         TEXT NOT NULL,                 -- 执行本次训练的后端插件(如 diffsynth_studio / simpletuner / diffusion_pipe)
    trainer_image_id   TEXT NOT NULL REFERENCES trainer_images(id),
                                                      -- 本次训练使用的镜像版本记录(默认取该后端 is_default=1，也可手动选指定版本灰度测试或回滚)
    image_digest       TEXT NOT NULL,                 -- 实际运行的 Docker 镜像精确 sha256 快照，彻底固化软件栈血缘
    dataset_id         TEXT NOT NULL REFERENCES exported_datasets(id),
                                                      -- 血缘追溯：本任务归属哪份数据集快照(由所选 train_cache_id 自动带出)
    train_cache_id     TEXT NOT NULL REFERENCES feature_caches(id),
                                                      -- 一级外键(必填)：用户显式选择的已就绪训练特征缓存(cache_type='train_feature')，唯一决定训练分辨率
    val_cache_id       TEXT REFERENCES feature_caches(id),
                                                      -- 一级外键(可选)：用户显式选择的已就绪主节点验证词缓存(cache_type='val_prompt')；关闭中途采图时为 NULL
    parent_job_id      TEXT REFERENCES train_jobs(id) ON DELETE SET NULL,
                                                      -- 血缘追溯：720p→1080p 精修或从历史某步改参分支实验的父任务 ID
    init_checkpoint_id TEXT REFERENCES lora_checkpoints(id) ON DELETE SET NULL,
                                                      -- 血缘追溯：跨任务初始化 LoRA 权重(如 720p 的 step_750)；T_SYNC_ASSETS 物化至本任务 jobs/<id>/init/init_lora.safetensors；从零训练为 NULL
    retry_count        INTEGER NOT NULL DEFAULT 0,    -- 同任务故障原地重试次数(仅用于拼租约 run_token = "{id}:r{retry_count}" 与日志文件 logs/run_<轮次>_rank<N>.log，不建产物子目录)
    target_nodes_json  TEXT NOT NULL,                 -- 参与本次训练的节点(["spark-0","spark-1"] 跑双机 DDP 或 ["spark-0"] 跑单机调试)
    spec_json          TEXT NOT NULL,                 -- 完整 TrainJobSpec 不可变快照(含 BatchSize、LR、Rank、Alpha、验证出图宽高等，供复现与一键克隆)
    status             TEXT NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
                                                      -- 任务终态；用户看采样图满意/过拟合点早停时记为 cancelled(但保留已存 Checkpoint 供发布 LoRA)
    current_stage      TEXT NOT NULL,                 -- 当前阶段(T_PREFLIGHT / T_SYNC_ASSETS / T_TRAINING / T_PUBLISHING)
    current_step       INTEGER NOT NULL DEFAULT 0,    -- 当前已完成优化步数(快速展示进度，无需每次聚合 train_metrics 大表)
    total_steps        INTEGER NOT NULL DEFAULT 0,    -- 本任务计划总步数(用于算进度百分比与剩余时间)
    latest_loss              REAL,                    -- 最近一次回调的 Loss 值(任务列表页直接展示，免查明细表)
    latest_resume_state_dir  TEXT,                    -- 最近一份可用完整恢复快照目录(/srv/train-work/jobs/<id>/resume_states/step_<N>，Spark-0 已汇聚全 rank 的 random_states_*.pkl)；
                                                      -- 与 lora_checkpoints(纯权重)分离，仅滚动保留最近 1~2 份供 exact_state 故障精确续训
    latest_resume_step       INTEGER,                 -- 最近恢复快照对应优化步数；原地续训前用于清理 step > latest_resume_step 的崩溃残尾
    output_dir               TEXT NOT NULL,           -- Spark-0 扁平产物根目录 /srv/train-work/jobs/<id>(logs/、init/、metrics.jsonl、checkpoints/、resume_states/、samples/)
    error_code         TEXT,                          -- 结构化故障码(如 OOM_KILLED / CONTAINER_KILLED_EXTERNALLY / PG_TIMEOUT / WORKER_HEARTBEAT_TIMEOUT)
    error_detail       TEXT,                          -- 故障详情摘要
    created_at         TEXT NOT NULL,
    started_at         TEXT,
    finished_at        TEXT
);
CREATE INDEX IF NOT EXISTS train_jobs_status_idx ON train_jobs (status, created_at);

-- ============================================================================
-- 9. 训练指标明细表 (支撑前端 Loss / LR / 吞吐实时曲线；原地续训前清 step > resume_step 残尾保证连贯)
-- ============================================================================
CREATE TABLE IF NOT EXISTS train_metrics (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id             TEXT NOT NULL REFERENCES train_jobs(id) ON DELETE CASCADE,
    step               INTEGER NOT NULL,              -- 优化器更新步数 optimizer_step(横轴)
    epoch              REAL NOT NULL,                 -- 对应小数 Epoch(如 1.35)，方便跨不同 BatchSize 实验按数据遍历量对齐对比
    loss               REAL NOT NULL,                 -- 当前步训练 Loss(纵轴主曲线)
    lr                 REAL NOT NULL,                 -- 当前实际学习率(核对 Warmup 与调度器衰减是否按预期生效)
    step_time_sec      REAL,                          -- 单步耗时(秒)，用于发现 ConnectX-7 退化为 TCP 或磁盘 IO 抖动
    samples_per_sec    REAL,                          -- 双机聚合吞吐(张/秒)，直观测评双机 DDP 加速比是否达标
    recorded_at        TEXT NOT NULL,
    UNIQUE (job_id, step)
);

-- ============================================================================
-- 10. 可发布 LoRA 权重 Checkpoint 表 (仅 rank=0 落盘纯 .safetensors 权重；
--     专供 6-Step 评测、发布正式 LoRA 及新建子 Job 初始化；不含优化器快照)
-- ============================================================================
CREATE TABLE IF NOT EXISTS lora_checkpoints (
    id                 TEXT PRIMARY KEY,
    job_id             TEXT NOT NULL REFERENCES train_jobs(id) ON DELETE CASCADE,
    step               INTEGER NOT NULL,              -- 保存优化步数(如 250 / 500 / 750)，与 lora_samples 对齐
    epoch              REAL NOT NULL,                 -- 保存时的 Epoch
    loss               REAL,                          -- 保存时刻的平滑 Loss，辅助对比筛选
    file_path          TEXT NOT NULL,                 -- Spark-0 上的 .safetensors 绝对路径 (/srv/train-work/jobs/<job_id>/checkpoints/...)
    file_size_bytes    INTEGER NOT NULL,              -- 文件大小(BF16，Rank 64 约 620 MB)，用于统计可释放空间
    sha256             TEXT NOT NULL,                 -- 完整性校验；跨任务初始化同步到 Spark-1 或发布正式 LoRA 时防文件损坏
    is_final           INTEGER NOT NULL DEFAULT 0,    -- 是否为本任务的最终一步(0/1)，方便快速筛选
    is_pruned          INTEGER NOT NULL DEFAULT 0,    -- 是否已执行"清理未选中临时权重"(1=磁盘文件已删释放空间，但保留数据库历史记录与关联采样图)
    created_at         TEXT NOT NULL,
    UNIQUE (job_id, step)
);

-- ============================================================================
-- 11. 训练中间采样验证图表 (支撑 WebUI "步数 × 提示词" 矩阵对比与早停决策)
-- ============================================================================
CREATE TABLE IF NOT EXISTS lora_samples (
    id                 TEXT PRIMARY KEY,
    job_id             TEXT NOT NULL REFERENCES train_jobs(id) ON DELETE CASCADE,
    checkpoint_id      TEXT REFERENCES lora_checkpoints(id) ON DELETE SET NULL,
                                                      -- 关联对应步数的 Checkpoint，方便用户在图册里看到满意的图直接点"发布此步 LoRA"
    step               INTEGER NOT NULL,              -- 采样优化步数(矩阵列坐标)
    prompt_index       INTEGER NOT NULL,              -- 对应 val_prompt_items.sort_order / feature_caches.prompts_snapshot_json 的序号(矩阵行坐标)，确保同一行永远对比同一条提示词
    prompt_text        TEXT NOT NULL,                 -- 冗余快照当时的提示词全文，避免后续查看历史图册还要反查 JSON
    seed               INTEGER NOT NULL,              -- 固定随机种子，确保不同步数之间的画风变化可严格控制变量对比
    steps              INTEGER NOT NULL,              -- 推理步数(MiniMax H3-Image 固定为 6，用于核验 6-Step PDD 轨道是否健康)
    cfg_scale          REAL NOT NULL,                 -- 引导系数(H3-Image 固定为 1.0)
    width              INTEGER NOT NULL,              -- 采样图宽
    height             INTEGER NOT NULL,              -- 采样图高
    image_path         TEXT NOT NULL,                 -- 原图路径 (/srv/train-work/jobs/<job_id>/samples/step_<N>/...)
    thumb_path         TEXT,                          -- 缩略图路径(加速矩阵画廊首屏加载)
    created_at         TEXT NOT NULL,
    UNIQUE (job_id, step, prompt_index)
);

-- ============================================================================
-- 12. 正式 LoRA 资产库表 (仅 Spark-0 归档；保存完整血缘并支持一键发布至 ComfyUI)
-- ============================================================================
CREATE TABLE IF NOT EXISTS lora_assets (
    id                   TEXT PRIMARY KEY,
    name                 TEXT NOT NULL,               -- 成品 LoRA 资产名(如"日系柔光动画画风")
    version              TEXT NOT NULL DEFAULT 'v1',  -- 版本标签(v1 / v2 / 1080p-fix)，支持同画风多代演进管理
    trigger_word         TEXT NOT NULL DEFAULT '',    -- 推理必须使用的触发词(自动继承自 exported_datasets.trigger_word，可微调)
    base_model_id        TEXT NOT NULL REFERENCES local_models(id),
                                                      -- 适用的基座模型，防止把 H3-Image LoRA 误挂到 Qwen-Image 上
    model_profile_id     TEXT NOT NULL,               -- 所属模型家族(minimax_h3_image)，便于资产库按架构筛选
    source_job_id        TEXT REFERENCES train_jobs(id) ON DELETE SET NULL,
                                                      -- 血缘追溯：产自哪次训练任务(SET NULL 保证清理旧训练任务不删除成品 LoRA)
    source_checkpoint_id TEXT REFERENCES lora_checkpoints(id) ON DELETE SET NULL,
                                                      -- 血缘追溯：从哪一步 Checkpoint 精选发布
    dataset_id           TEXT REFERENCES exported_datasets(id) ON DELETE SET NULL,
                                                      -- 血缘追溯：基于哪份数据集快照训出
    rank                 INTEGER NOT NULL,            -- LoRA 秩(如 64)，方便推理评估容量
    alpha                REAL NOT NULL,               -- LoRA Alpha(如 32)；发布归档时已显式写入每层 .alpha 标量张量，确保 ComfyUI 缩放系数准确
    recommended_weight   REAL NOT NULL DEFAULT 0.85,  -- 人工实测后的推荐推理权重(如 0.8~0.9)，使用资产时一目了然
    file_path            TEXT NOT NULL UNIQUE,        -- 永久归档路径 /srv/lora-assets/<id>/<slug>.safetensors(已完成 ComfyUI 格式转换与 .alpha 注入校验，独立于可清理的 jobs 目录)
    comfyui_link_path    TEXT,                        -- 可选硬链接路径(如 /home/<user>/models/loras/<slug>.safetensors)，一键推送/撤回 ComfyUI
    file_size_bytes      INTEGER NOT NULL,            -- 权重文件体积
    sha256               TEXT NOT NULL,               -- 成品权重校验和(下载/分发校验)
    cover_sample_id      TEXT REFERENCES lora_samples(id) ON DELETE SET NULL,
                                                      -- 资产卡片封面图(直接选用该步最满意的一张 6-Step 采样图)
    tags_json            TEXT NOT NULL DEFAULT '[]',  -- 自定义标签(如 ["二次元","柔光","1080p"])，供检索过滤
    notes                TEXT NOT NULL DEFAULT '',    -- 人工评测笔记(适用题材、避坑说明、过拟合临界点等)
    status               TEXT NOT NULL CHECK (status IN ('active', 'archived')),
                                                      -- active=在用主力；archived=历史归档隐藏
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL
);
```

#### 重点字段设计必要性说明（Review 速查）

1. **为什么 `feature_caches` 同时需要 `id` 和 `cache_key`？**
   - `cache_key` 是由 `(dataset_rev + model_rev + te_precision + resolution_profile + backend_id + schema_ver)` 算出的确定性哈希，用于程序自动**命中复用**；`id`（如 `fc_1080p_4b91e7d2`）是磁盘目录和人类可读外键标识。拆开后，前端/日志可读性好，而缓存查重永远精确 O(1)。
2. **为什么 `feature_caches` 必须记录 `backend_id`、`cache_schema_version` 与 `text_encoder_precision`？**
   - `DiffSynth-Studio`、`SimpleTuner`、`diffusion-pipe` 落盘的 Latent/Embedding 文件结构完全不兼容，且 `bf16` 与 `int8` 文本编码器输出的隐状态存在数值分布差异；把三者纳入表字段与 `cache_key`，才能在**可插拔多后端**下彻底杜绝“A 后端误读 B 后端缓存”或“量化错配”的静默灾难。
3. **为什么 `feature_caches` 需要 `synced_nodes_json` 和 `evicted` 状态？**
   - **单机切双机无缝衔接**：假设你先用单机 `spark-0` 生成了缓存做小步调试（`synced_nodes_json = ["spark-0"]`），确认没问题后改成双机正式开训，Master 一查发现缺少 `spark-1`，直接 3 秒经 200GbE 补齐同步，**完全不需要重算**。
   - **保血缘不删行**：当 NVMe 紧张触发 LRU 清理掉某个 30GB 旧缓存目录时，把状态改为 `evicted` 而不是 `DELETE` 删行，这样历史 `precache_jobs` / `train_jobs` 的记录依然完整可查；下次若再用到同一组合，可直接重新构建并切回 `ready`。
4. **为什么将训练缓存与验证词缓存合并到同一张 `feature_caches` 表（用 `cache_type` 区分），且 `val_prompt` 无需绑定 `resolution_profile`？**
   - 两类缓存共享 `model_id`、`backend_id`、`text_encoder_precision`、`status`、`mount_dir`、`synced_nodes_json`、`precache_jobs` 调度链路与缓存管理页 UI，合表配合表级 `CHECK` 约束即可同时保证代码简洁与强数据完整性；
   - `val_prompt` 缓存由 `val_prompt_sets` + `val_prompt_items` 衍生，仅过 Qwen3-VL 文本编码器、不过 VAE，因此不依赖分辨率（720p/1080p 训练任务通用，具体出图尺寸由 `train_jobs` 的 `validation.width/height` 指定），且通过 `prompts_snapshot_json` 锁定当时的提示词全文，不因后续编辑验证集而污染历史记录；`synced_nodes_json` 固定仅 `["spark-0"]`，不同步 Worker。
5. **为什么 `train_jobs` 坚持“单任务单阶段（直接绑定 1 个 `feature_cache_id`）+ 原地续训不建 `attempt` 子目录”？**
   - 720p 快速定型与 1080p 高清精修拆分为两个有父子血缘的 `train_jobs`（`parent_job_id` + `init_checkpoint_id`），让你可以在 720p 结束后**人工挑选最健康的一步 Checkpoint**再去 1080p 精修，且直接省掉了任务内多阶段嵌套与 `stage_name` 列；
   - 同任务崩溃续训直接在原目录 `/srv/train-work/jobs/<id>/` 清理 `step > latest_resume_step` 的残尾指标后继续跑（仅 stdout 按 `logs/run_<轮次>_rank<N>.log` 编号留痕），保证 Loss 曲线连贯、目录扁平、SQL 唯一键极简（`UNIQUE (job_id, step)`）；需要主动回退改参时则建新子 Job，绝不冲突。
6. **为什么 `lora_checkpoints` 要设 `is_pruned`，而 `lora_assets` 要单独建表并用 `ON DELETE SET NULL`？**
   - 训练会按保存间隔产出 BF16 的 `.safetensors` 检查点（Rank 32 约 310 MB，Rank 64 约 620 MB），选中最佳步数发布为 `lora_assets`（永久归档至 `/srv/lora-assets/`）后，其余未选中权重文件可以清理释放磁盘（`is_pruned = 1`），但保留数据库记录和 `lora_samples` 采样图，让你几个月后依然能回看当初为什么选了 Step 750 而不是 Step 1000。
7. **为什么将「可发布 LoRA 权重（`lora_checkpoints`）」与「故障恢复快照（`train_jobs.latest_resume_state_dir` / `resume_states/`）」分开管理？**
   - `DiffSynth-Studio` 原生 `.safetensors` 仅保存可训练权重，不含 AdamW 优化器状态、学习率调度器、RNG 随机数与 DataLoader 步数；
   - **跨阶段训练（720p → 1080p）** 换了分辨率与学习率，只需同步单个 `.safetensors` 做新阶段初始化（不应继承旧优化器）；
   - **同阶段故障精确续训（`exact_state`）** 才需要 `diffsynth_h3_train.py` 通过 LoRA-only Hook（仅保存 FP32 LoRA，跳过冻结基模）+ `gather_object` 汇聚全 Rank `random_states_*.pkl` 后落盘在 Spark-0 的完整快照，且**滚动只保留最近 1~2 份**避免占满 NVMe，因此在 `train_jobs` 记录最新可用快照指针即可，无需为其建冗余明细表。
8. **为什么单独建 `trainer_images` 表管理训练镜像版本，并要求 `precache_jobs` / `train_jobs` 固化 `image_digest`？**
   - 镜像构建仍由运维离线完成，但版本登记、精确 `sha256` 校验与回滚必须可追踪：双机 DDP 如果一台跑旧版、一台跑新版会直接报错或产生静默数值偏差；
   - `trainer_images` 记录显式不可变 Tag（禁 `:latest`）、`image_digest`、`upstream_commit`、`cache_schema_version` 与 `synced_nodes_json`，既能让 Preflight 自动触发 Worker 经 200GbE `docker pull` 拉齐，也能在升级新版踩坑时一键切回旧版 `is_default=1` 秒级回滚，且任何历史 LoRA 都能完整回溯当时的底层框架版本。

---

### 8.4 分阶段落地检查清单（先验证，再编码）

- **Phase 0（环境、镜像与上游 DiffSynth-Studio 验收，编码前必做）**：
  - [ ] 在 Spark-0 / Spark-1 确认 ConnectX-7 网卡名、静态 IP（`10.0.0.10` / `10.0.0.11`）及 `ibv_devinfo` 设备名；
  - [ ] 在 Spark-0 启动仅绑定 `10.0.0.10:5000` 的本地 `registry:2`，双机 `/etc/docker/daemon.json` 配置 `insecure-registries: ["10.0.0.10:5000"]` 并验证 200GbE `docker push/pull`；
  - [ ] 按[双机 NCCL 实测流程](分布式训练原理与跨机通信带宽分析.md#verify)记录各端 RoCE 设备、数据通道、消息大小、`busbw` 和稳定训练步时。将 `NET/IB` 路径确认与有效吞吐测量分开。
  - [ ] 构建并推送 `10.0.0.10:5000/h3-diffsynth:2026.12.1-arm64` 镜像，手动用 20 张样图跑通一次 `entrypoint.py` 分发的 `sft:data_process`（`--max_pixels` + `empty_prompt_embed.pt`）+ 静态双机 `accelerate launch --config_file ... /opt/h3_runner/diffsynth_h3_train.py`；
  - [ ] 逐项验收上游 7 项差异：`pdd_fused_heads.safetensors` 加载、Rank 强断言、`optimizer_step` 计数、`lora_alpha` 与 Cosine 调度器真实生效、`effective_config.json` 落盘与峰值内存水位；
  - [ ] 验收双机滚动快照精确续训：核验 `save_state()` 保存 FP32 LoRA、优化器与调度器状态，确认未写入冻结基模、Spark-0 `resume_states/step_<N>/` 完整包含 `random_states_0.pkl` + `random_states_1.pkl` 且模拟强杀后单向同步 `exact_state` 续跑成功；
  - [ ] **实机 ComfyUI LoRA 加载与强度一致性验收**：将 20 步 `rank=64, alpha=32` 冒烟 LoRA 经格式转换并显式写入 `.alpha` 后加载至 `local-dgx` 实际运行的 ComfyUI，验证日志 **0 条未识别键警告**，且同 Prompt / Seed / 6-Step 出图风格强度与容器内验证图一致（彻底排除缺 `.alpha` 导致 2× 翻倍或键名错配）。
- **Phase 1（通信、同步与插件注册表 MVP）**：
  - [ ] 重命名 `traing-agent` → `train-agent`（部署在两台物理机 `systemd`），实现 `PluginRegistry`（`ModelProfile` + `TrainerBackend`）、Master/Worker 心跳与租约自停、Preflight（含镜像 `image_digest` 校验与按需 `docker pull`）、200GbE `rsyncd` 同步、DockerRunner 与 Watchdog；
  - [ ] 跑通单阶段双机容器拉起、契约 `metrics.jsonl` 回传、模拟 Worker 断连/强杀验证双机自动止损。
- **Phase 2（`DiffSynth-Studio` × `minimax_h3_image` 完整闭环 + 前端接入）**：
  - [ ] 完成 `minimax_h3_image.toml` 与 `DiffSynthBackend`（零拷贝 CSV 视图、方案 A 单分辨率 50/50 并行预缓存 + 双向合并、仅主节点验证词小缓存、6-Step 验证图回传）；
  - [ ] 集成 `server/` 磁盘真源导出服务、12 张资产/镜像/缓存/训练/LoRA 管理表与 WebUI 动态插件化「训练中心」页面。
- **Phase 3（未来可选演进，不阻塞当前方案，v1 暂不实现）**：
  - [ ] **标注工作台人工精修能力**：支持在图册详情页**人工在线修改单图标注**（原子写回磁盘同名 `.json`）以及**人工手动删除/剔除坏截图**（含水印、字幕、过渡糊帧）；因导出服务已设计为“以磁盘图片与 `.json` 为唯一真源”，该能力上线后训练导出零改动无缝衔接；
  - [ ] **缓存方案 B 演进**：将 `feature_caches` 拆分为分辨率无关的 `text_caches`（Qwen3-VL，一次编码永久复用）与轻量 `latent_caches`（VAE，按分辨率 2~3 分钟快速生成），在 `diffsynth_h3_train.py` 现场拼合喂给 DiT；
  - [ ] **扩展后端插件**：按需接入 `SimpleTuner`（原生 `webshart` 直读 `.tar`）、`diffusion-pipe`（去蒸馏 Adapter / DeepSpeed）或 `ai-toolkit`（单机快训）。

---

## 9. 实机模型布局分析、LoRA 资产管理与端到端用户操作流程

### 9.1 `local-dgx`（`spark-adeb`）实机模型盘点与链接层级结论

基于 `local-dgx` 实际磁盘排查结果：
- 整机 `/home/<user>` 与 `/srv` 同处于 **单块 3.7TB NVMe 分区（`/dev/nvme0n1p2` 挂载 `/`）**，因此采用**方案 1B 文件级硬链接（`os.link` / `cp -al`）可实现 0 字节额外空间占用**，且 Docker 容器与 `rsyncd` 均 100% 视为普通真实文件。
- `/home/<user>/models/` 下同时存在两种形态的权重：
  1. **整包 Pipeline 目录（推荐训练主力）**：
     - `/home/<user>/models/MiniMax-H3-Image/`（[首跑同步的整包约 135.4 GB](../docs/2026-12-14_双机DGX-Spark首次全链路缓存与训练实机调试报告.md#L49)）：包含 `model_index.json`、`modular_model_index.json`、**`pdd_config.json`（6-Step sigmas 调度表）**、**`pdd_fused_heads.safetensors`（12 MB，6-Step 蒸馏融合头）**、`transformer/`（BF16 约 66.2 GB，12 个磁盘分卷）、`text_encoder/`（Qwen3-VL-32B，14 个磁盘分卷）、`vae/`（2.2 GB）、`tokenizer/`、`processor/`、`scheduler/`。
     - `/home/<user>/models/MiniMax-H3-Image-diffusers/`（Diffusers 转换版，其 `text_encoder/` 已与前者共享硬链接）。
     - `/home/<user>/models/qwen-image-2.1/`（同构整包目录：`model_index.json` + `transformer/` + `text_encoder/` + `vae/` + `processor/` + `scheduler/`）。
  2. **ComfyUI 拆散单文件目录（按组件分放）**：
     - `diffusion_models/minimax_h3_image_pruned_bf16.safetensors`（40 GB，剪枝版）
     - `text_encoders/H3/qwen3vl_32b_h3_*_int8_convrot.safetensors`、`text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`
     - `vae/minimax_h3_image_vae_fp16.safetensors`

#### 核心结论：链接到哪一层？`Qwen3-VL` 和扩散 `DiT` 分开还是合一？

**结论：逻辑上「合一为一个模型包（同一个 `model_id`）」，物理上「硬链接到模型整包根目录这一层，并保留内部子目录层级」。**

1. **为什么必须合一，不能把 `text_encoder`（Qwen3-VL）和 `transformer`（DiT）拆成两个孤立模型记录？**
   - 根目录下除了 `transformer/` 和 `text_encoder/`，还包含 **`pdd_config.json`、`pdd_fused_heads.safetensors`、`model_index.json`、`processor/`、`tokenizer/`、`scheduler/`**。这些文件与 DiT + Qwen3-VL 强绑定，缺一不可（尤其 6-Step 验证出图必须加载完整 Pipeline）。
   - 拆成两个独立模型会让用户每次建训练任务都要手工配对 4~5 个路径，极易出现“H3 的 DiT 错配成 Qwen-Image 的 Text Encoder”的低级事故。
   - **合一完全不影响两阶段按需省内存**：
     - `P_ENCODING`（离线预缓存）容器只读 `/workspace/models/<model_id>/files/text_encoder` + `vae` + `processor`；
     - `T_TRAINING`（双机 DDP 训练）容器只读 `/workspace/models/<model_id>/files/transformer` + `pdd_fused_heads.safetensors` + `pdd_config.json`。
2. **链接到哪一层？（以 `/home/<user>/models/MiniMax-H3-Image` 为例）**
   - 直接以 **模型根目录** `/home/<user>/models/MiniMax-H3-Image` 为来源，递归对内部文件建硬链接到 `/srv/model/<model_id>/files/`（自动忽略 `.cache/`、`examples/`、`.git/`）：
     ```text
     /srv/model/mdl_20261213_a1b2/
     ├── id.txt
     ├── manifest.json
     ├── .verified
     └── files/                                 # 硬链接自 /home/<user>/models/MiniMax-H3-Image/
         ├── model_index.json
         ├── modular_model_index.json
         ├── pdd_config.json
         ├── pdd_fused_heads.safetensors
         ├── transformer/                      # BF16 约 66.2 GB (硬链接, 0 额外占用)
         ├── text_encoder/                     # (Qwen3-VL-32B, 硬链接)
         ├── vae/                              # 2.2 GB
         ├── tokenizer/
         ├── processor/
         └── scheduler/
     ```
3. **兼顾 ComfyUI 拆散单文件（双登记模式）**：
   - `local_models` 表支持 `bind_mode = "bundle_dir"`（默认，直接选整包目录如 `~/models/MiniMax-H3-Image` 或 `~/models/qwen-image-2.1`）与 `bind_mode = "component_assembly"`（进阶，分别指定 `transformer` / `text_encoder` / `vae` / `training_adapter` 路径，系统同样通过硬链接组装成统一的 `/srv/model/<model_id>/files/{transformer,text_encoder,vae,...}` 布局）。

---

### 9.2 LoRA 资产管理与中间采样查看体系

一次 MiniMax H3-Image 训练往往会保存 6~15 个中间 Checkpoint，且**最佳画风步数常常出现在中间步数而非最后一步**（后期可能过拟合或 6-Step 轨道开始发糊）。因此 Server 必须将「过程 Checkpoint / 中间采样图」与「正式 LoRA 资产」分离管理：

#### 1. 核心数据表设计（SQLite）

| 表名 | 核心字段 | 用途 |
| :--- | :--- | :--- |
| **`lora_checkpoints`** | `id`, `job_id`, `step`, `epoch`, `loss`, `file_path`, `file_size_bytes`, `sha256`, `is_final`, `is_pruned`, `created_at` | 记录每次训练产生的所有可发布纯权重文件；支持按任务清理废弃未选中的中间 `.safetensors` 释放空间（`is_pruned = 1`）。 |
| **`lora_samples`** | `id`, `job_id`, `checkpoint_id`, `step`, `prompt_index`, `prompt_text`, `seed`, `steps`（`6`）, `cfg_scale`（`1.0`）, `width`, `height`, `image_path`, `thumb_path`, `created_at` | 记录每个步数生成的验证采样图；Master 每次触发 `validation_samples` 回调后立即入库，前端实时刷新。 |
| **`lora_assets`** | `id`, `name`, `version`, `trigger_word`, `base_model_id`（外键 `local_models.id`）, `model_profile_id`, `source_job_id`, `source_checkpoint_id`, `dataset_id`, `rank`, `alpha`, `recommended_weight`, `file_path`（`/srv/lora-assets/<lora_id>/<slug>.safetensors`）, `file_size_bytes`, `sha256`, `cover_sample_id`, `tags_json`, `notes`, `status`（`active`/`archived`）, `created_at` | 正式 LoRA 资产库：用户从健康 Checkpoint 一键“发布为正式 LoRA”，永久保留完整血缘（基座模型、数据集、触发词、Rank/Alpha、推荐权重与对比样图），支持直接下载或一键硬链接发布到 `~/models/loras/` 供 ComfyUI 使用。 |

#### 2. WebUI 中间采样查看与决策能力
- **步数 × 提示词矩阵对比视图**：行 = 固定跨域验证 Prompt（如“雨夜机甲少女”“中世纪酒馆”“雪景铁道空镜”），列 = `Step 250 | Step 500 | Step 750 | Step 1000 | ...`；支持点击大图左右切换、同位置缩放对比细节与 6-Step 清晰度。
- **训练中实时早停**：看到某步 6-Step 验证图出现发糊、人物僵硬或画风崩坏，直接在详情页点「早停训练」，然后选中上一个健康步数（例如 `step_500`）点击「发布为正式 LoRA」或「基于此权重开 1080p 精修任务」。
- **一键瘦身**：发布正式 LoRA 后，可点「清理本任务其余中间 Checkpoint」，把 未选中的临时权重安全删除，只保留采样图和已发布成品 LoRA。

---

### 9.3 端到端真实用户操作全流程（从视频切片到 LoRA 交付）

以下为用户在浏览器打开 `image-auto-labeling` WebUI（运行在 `spark-adeb`）完成一次 **MiniMax H3-Image 二次元画风 LoRA** 从 0 到 1 训练的完整操作路径：

1. **步骤 1：视频切片与自动去重（已有能力）**
   - 在「任务列表」新建 `video_extract` 任务，选择动画生肉目录（如 `/home/<user>/videos/...`）与抽帧间隔（如 `30` 帧）。
   - 系统后台抽帧、多进程计算 pHash 并自动去重，在「图册」人工抽检，剔除含字幕、黑边或过渡糊帧的图片（确保含 15%~25% 纯场景空镜）。
2. **步骤 2：配置提示词模板与 VLM 批量自动标注（已有能力）**
   - 在「提示词模板」录入风格 LoRA 专用模板（内容全标、画风留白、无作品/角色名，分详细版 65% + 短句版 35%）。
   - 创建 `image_caption` 任务批量生成每张图的同名 `.json` sidecar 标注，结合「请求明细与 Token 统计」确认全部标注完成且无异常失败。
3. **步骤 3：本地基础模型登记与绑定（一次性操作）**
   - 打开「训练中心 → 本地模型管理」点击「新增本地模型」：填写名称 `MiniMax H3-Image BF16`，选择模型插件 `minimax_h3_image`，选择整包目录 `/home/<user>/models/MiniMax-H3-Image`。
   - Server 分配 `model_id`（如 `mdl_20261213_a1b2`），通过同分区文件硬链接映射至 `/srv/model/<model_id>/files/`，生成 `id.txt`、`manifest.json`（含全量文件哈希）与 `.verified` 并写入 `local_models` 表。
4. **步骤 4：质检清洗与 WebDataset `.tar` 分片导出（磁盘 `.json` 为唯一真源）**
   - 打开「训练中心 → 数据集导出」，勾选一个或多个已完成标注的目录/任务（**以当前磁盘现存图片和同名 `.json` sidecar 为准**，自动按路径去重并兼容 `skipped` 但磁盘已有有效标注的图），设置风格触发词（如 `xyz_style，`）与过滤规则，先点「质检预览」生成确定性预览清单（`preview_snapshot_id`）。
   - 确认无误后点击「导出数据集」：Server 直接消费该同一份预览清单，将清洗后的图文对流式打包为无压缩分片 `/srv/train-data/<dataset_id>/shards/shard_XXX.tar`（每片 500MB~1GB，保留图片原始格式不转码，成对含 `.<ext>`+`.txt`+`.json`），写入 `id.txt`、`manifest.json`、`.verified` 并入库 `exported_datasets`。
5. **步骤 5：准备两类独立缓存资产（训练缓存 + 验证词缓存）**
   - **5a. 维护验证词集合并生成验证词缓存（一次性操作，仅主节点 ~10 秒）**：
     - 在「训练中心 → 验证词集合」新建集合（写入 `val_prompt_sets` + `val_prompt_items`，例如录入 3~6 条带标题的跨域测试 Prompt）；
     - 点击「生成验证词缓存」：选定验证集合 + 基座模型 `MiniMax H3-Image BF16`（**纯文生图无需选分辨率**）→ Master 提交 `precache_job (cache_type="val_prompt")`，仅在 Spark-0 单机 ~10 秒编码存入 `/srv/train-work/val-cache/<id>` 并入库 `feature_caches (status=ready)`，不同步 Worker。
   - **5b. 生成单分辨率训练特征缓存（一次编码、后续调参无限复用）**：
     - 在「训练中心 → 缓存管理」点击「新建训练缓存」：选择 1 个数据集 `ds_20261213_x9y8` + 1 个基座模型 `MiniMax H3-Image BF16` + 后端 `DiffSynth-Studio` + **1 个目标分辨率档位**（如先建 `720p_ar`，需要 1080p 精修时再单独建 `1080p_ar`）；
     - Master 提交 `precache_job (cache_type="train_feature")` 调度双机完成 **Preflight → 200GbE 同步模型与 `.tar` → 50/50 并行编码 → 200GbE 双向合并写 `.verified`**，回调 `feature_cache_ready` 入库 `feature_caches (status=ready)`。
6. **步骤 6：创建纯 DiT 双机训练任务（显式选定两类缓存，改超参秒开）**
   - 打开「训练中心 → 新建训练」：
     - 显式下拉选择 **1 份已就绪的训练缓存**（`train_cache_id`，如 `fc_720p_...`）+ **1 份已就绪的验证词缓存**（`val_cache_id`，如 `vc_9c31a5e0`），并指定验证图输出尺寸（如 `1920×1088`，与验证词缓存解耦）；
     - 调整 `batch_size`、`LR`、`Rank`、`Step`、`save_every_steps` 等超参后点击「开始训练」；
   - Master 直接拉起双机 DDP 容器只加载 33.1B DiT 开训；用户在 WebUI 实时查看双机负载、Loss 曲线和 **每 250 步自动刷新的 6-Step 中间采样对比矩阵**，异常可随时点「早停」。
   - *(可选 1080p 精修)*：720p 任务完成后，在采样对比视图挑出最健康的一步 Checkpoint（如 `step_750`），点「基于此权重开新任务」→ 下拉切换为 `1080p` 训练缓存 + 复用同一份验证词缓存 + 调低 LR 至 `4e-5` 发起第 2 个 `train_job`（自动记录 `parent_job_id` 与 `init_checkpoint_id`）。
7. **步骤 7：挑选最佳 Checkpoint 发布为正式 LoRA 资产**
   - 训练完成（或早停）后，在「中间采样对比视图」对比所有步数的 6-Step 出图质量，选中最稳的一步（如 1080p 任务的 `step_750`）。
   - 点击「发布为正式 LoRA」：填写资产名称、版本号、触发词、推荐权重（如 `0.85`）和封面图 → Server 按 `ModelProfile.comfyui_lora_format` 执行 **ComfyUI 键名转换并显式写入每层 `.alpha` 标量张量**，静态校验通过后归档至 `/srv/lora-assets/<lora_id>/` 并写入 `lora_assets` 表；可选一键硬链接到 `/home/<user>/models/loras/` 直接在 ComfyUI 加载生图（确保缩放强度与训练一致），并一键清理其余未选中的中间 Checkpoint 释放磁盘。

---

### 9.4 完整端到端顺序流程图（从切片到 LoRA 发布）

```mermaid
sequenceDiagram
    autonumber
    actor U as 用户 (WebUI)
    participant S as 标注 Server (Spark-0 / FastAPI+SQLite)
    participant M as Master Agent (Spark-0 / 10.0.0.10)
    participant W as Worker Agent (Spark-1 / 10.0.0.11)
    participant D as 双机 Docker 容器 (DiffSynth-Studio)

    rect rgb(35, 45, 60)
    Note over U,S: 一、数据准备阶段 (切片 → 去重 → 标注)
    U->>S: 创建 video_extract 任务 (选择动画目录与抽帧间隔)
    S-->>U: 抽帧 + pHash 去重完成, 图册人工抽检剔除坏帧
    U->>S: 创建 image_caption 任务 (风格 LoRA 提示词模板)
    S-->>U: VLM 批量生成同名 .json sidecar 标注 + Token 统计
    end

    rect rgb(40, 52, 48)
    Note over U,S: 二、资产登记与标准数据集导出 (Spark-0 本地)
    U->>S: 登记本地模型 (选 ~/models/MiniMax-H3-Image, 整包硬链接)
    S->>S: 硬链接至 /srv/model/<model_id>/files + 写 id.txt & manifest.json -> local_models 表
    U->>S: 导出数据集 (以磁盘最新图片与 .json 为真源, 预览与打包同一快照)
    S->>S: 打包 /srv/train-data/<dataset_id>/shards/*.tar + manifest.json -> exported_datasets 表
    U->>S: 维护验证提示词集合 (录入 3~6 条固定跨域评测 Prompt)
    S->>S: 写入 val_prompt_sets + val_prompt_items 表
    end

    rect rgb(50, 42, 60)
    Note over U,D: 三、独立缓存准备 (训练缓存双机 50/50 + 验证词缓存主节点单机, 同入 feature_caches 表)
    U->>S: 创建验证词缓存 (选验证集合 + 基座模型, 纯文生图无需分辨率)
    S->>M: POST /api/v1/precache-jobs (cache_type=val_prompt, target=spark-0)
    M->>D: 仅 Spark-0 单机 ~10s 编码写入 /srv/train-work/val-cache/<id> (不同步 Worker)
    M->>S: POST callback (feature_cache_ready) -> feature_caches (type=val_prompt, ready)

    U->>S: 创建训练特征缓存 (选数据集 + 基座模型 + 单个分辨率档位如 720p_ar)
    S->>M: POST /api/v1/precache-jobs (cache_type=train_feature, target=spark-0+spark-1)
    M->>W: POST /worker/v1/preflight + sync/pull (200GbE 增量同步模型与 shards/*.tar)
    W-->>M: 校验 manifest.json 通过写 .verified
    M->>D: 双机 50/50 并行跑 sft:data_process (Qwen3-VL + VAE, 按 max_pixels 动态缩放对齐)
    D-->>M: 预缓存容器退出 (释放 64GB) -> 200GbE 双向合并写 .verified
    M->>S: POST callback (feature_cache_ready) -> feature_caches (type=train_feature, ready)
    end

    rect rgb(60, 45, 38)
    Note over U,D: 四、纯 DiT 双机 DDP 训练 (显式选训练缓存 + 验证词缓存, 改超参秒开)
    U->>S: 新建训练 (选 1 个训练缓存 + 1 个验证词缓存 + 采样输出尺寸 + 超参)
    S->>M: POST /api/v1/train-jobs (train_cache_id + val_cache_id) -> 写入 train_jobs 表
    M->>W: POST /worker/v1/containers/start (node_rank=1, static rdzv=10.0.0.10:29500)
    M->>D: 双机同步拉起纯 DiT DDP 容器 (含 pdd_fused_heads; 静态 Rank=0 断言校验)
    loop 每 N 个 optimizer_step 持续回报 (双边心跳/租约看门狗巡检)
        D->>M: rank=0 读本地 val-cache 出 6-step 验证图 + 写 metrics.jsonl / checkpoint / 滚动 resume_state
        M->>S: POST callback (metric_batch / checkpoint_saved / resume_state_saved / validation_samples)
        S->>S: 入库 train_metrics + lora_checkpoints + lora_samples
        U->>S: WebUI 实时看 Loss 曲线 + 步数×提示词采样对比矩阵 (异常可点早停)
    end
    D-->>M: 双机训练容器退出 (exit 0)
    M->>S: POST callback (job_finished: succeeded)
    Note over U,S: 如需 720p→1080p 精修: 挑健康步数 Checkpoint 点「基于此权重开新任务」, 选 1080p 训练缓存 + 同份验证词缓存
    end

    rect rgb(38, 55, 42)
    Note over U,S: 五、LoRA 资产精选发布与清理
    U->>S: 对比中间采样图, 选中最佳步数 Checkpoint -> 点击「发布为正式 LoRA」
    S->>S: ComfyUI 键名转换 + 显式写入 .alpha 校验 -> 归档 /srv/lora-assets/<lora_id>/ 入库 lora_assets (可选硬链接到 ~/models/loras/)
    U->>S: 可选「清理本任务其余未选中 Checkpoint」释放 NVMe 空间
    end
```

