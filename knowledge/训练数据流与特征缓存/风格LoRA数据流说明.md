# 风格 LoRA 训练数据流说明

[训练数据流架构图](README.md) · [标注与缓存反查](标注与缓存反查.md) · [预缓存暂停与续跑](../../docs/2026-12-15_训练特征缓存进度与断点续跑.md) · [容器部署与验收](../../docs/2026-12-18_预缓存容器按需解包tar.md)

适用于 MiniMax H3-Image 和 DiffSynth-Studio 的风格 LoRA 训练，按 2026-12-18 的仓库实现整理。目录使用 [train-agent 默认配置](../../train-agent/src/train_agent/config.py#L30)，实际部署以各节点的 `[paths]` 为准。

**一个图文样本对应一个 `.pth` 文件。** 训练时按字段名取出 VAE 图像潜变量和 Qwen3-VL 文本向量。图文配对已经保存在缓存里，预缓存容器清理图片和 CSV 后，正式训练仍能读取完整样本。

## 一个 .pth 文件里有什么

![单样本的磁盘归档与 torch.load 加载后的三组输入](lora/sample.svg)

`torch.load` 根据 `data.pkl` 中的存储键读取 ZIP 内的张量字节。训练器用 `input_latents` 取图像潜变量，用 `prompt_embeds` 取标注文本向量。详见 [`.pth` 存储结构与图文特征映射](PTH存储结构与图文特征映射.md)，其中包含 720p 样本字段表和改变写入顺序的实验。

## 预缓存、断点续跑与正式训练

### 1. 服务端导出图文快照

服务端读取 `caption_items`，完成过滤、触发词处理和图片校验。无压缩 tar 中同名的三个文件组成一条样本。

```text
/srv/train-data/<dataset_id>/shards/shard_000.tar
├── 000004.jpg      原始图片字节
├── 000004.txt      最终训练文本
└── 000004.json     图片哈希、原路径、标注集合、条目 ID 与版本等
```

各参与节点的代理扫描 tar 文件头、TXT 和 JSON，在内存中按旧版 CSV 格式计算各分片的 SHA-256。双方核对样本数和摘要后，代理检查已有缓存，列出每个节点已完成和需补算的记录。宿主机不再生成 `unpacked/`、散图或完整 CSV 文件。

实现见 [数据集导出](../../server/app/services/dataset_export.py#L442)、[tar 索引](../../train-agent/src/train_agent/plugins/dataset_views.py#L51) 和 [分片计划](../../train-agent/src/train_agent/master/orchestrator.py#L1369)。

### 2. 续跑时怎样判断一条样本是否完成

代理先[核对缓存身份](../../train-agent/src/train_agent/master/precache.py#L39)，检查数据集、模型版本、缓存键、节点顺序、镜像和完整分片 CSV 摘要，再按原分片内的记录号判断应有的 `.pth`。例如，双节点模式下第 4 条有效记录位于 `shard_1/0/1.pth`。

| 检查结果 | 处理方式 |
|---|---|
| 预期路径的文件存在，ZIP 结构和 CRC 通过 | 复用文件，跳过这张图片的提取和两种编码 |
| 文件不存在，或上次只留下未发布的临时文件 | 重新提取这张图及对应标注，计算两种特征 |
| 正式文件损坏、截断或 CRC 失败 | 将损坏文件改名为 `*.invalid-*` 保留，按原记录号重建 |
| 缓存身份不符，或出现预期以外的 `.pth` | 停止任务，防止图文错配 |
| 图片特征全部完成，仅缺少有效的空提示词缓存 | 主节点只补算空提示词，不解包图片 |

[文件检查](../../train-agent/src/train_agent/precache.py#L16)会核对 ZIP 成员名、存储方式、非空的 `data.pkl`、`version` 和数字编号的张量存储，并检查 CRC。它不加载张量，也不判断内容的语义是否正确。**完成状态以整条图文样本为单位。** 即使其中一路编码已经计算完，只要没有完整发布对应的 `.pth`，续跑时两路都会重新计算。

编码时界面的进度来自已写出的样本数量。进入就绪状态前，还要核对空提示词、分片完整性及双机合并结果。详见[代理校验和合并](../../train-agent/src/train_agent/master/orchestrator.py#L1445)。

### 3. 容器按需解包与编码

预缓存容器只读挂载当前数据集的 `shards/`。容器内的 `precache_runner.py` 使用与宿主机相同的索引代码重建顺序，先校验**完整分片**的摘要，再筛选待编码的样本。每张图片按 tar 内的字节偏移和大小读取，若 JSON 提供了图片 SHA-256，写出时会核对。

```text
/tmp/precache-<随机后缀>/               仅在本次容器中存在
├── images/000004.jpg                  本节点本次需要编码的图片
└── pending.csv                        image,prompt,sample_id
```

DiffSynth 的 `sft:data_process` 用 `dataset_base_path` 和 CSV 里的相对路径找到图片，取同一行的 `prompt` 编码文本。每条样本的 VAE 潜变量 `input_latents`、Qwen3-VL 文本向量 `prompt_embeds` 和图文位置索引合存在同一个 `.pth` 中。自动标注阶段的 API 请求缓存与这些训练特征无关。

实现见 [容器准备输入](../../train-agent/src/train_agent/plugins/backends/precache_runner.py#L30)、[按偏移提取图片](../../train-agent/src/train_agent/plugins/dataset_views.py#L130) 和 [编码器参数](../../train-agent/docker/diffsynth/entrypoint.py#L50)。

### 4. 发布特征与正式训练

```text
/srv/train-work/cache/<train_cache_id>/
├── .precache.json                     节点顺序、镜像摘要、各分片 CSV 摘要等
├── .verified                          校验及合并完成后的就绪标记
├── empty_prompt_embed.pt              caption dropout 使用的空提示词
├── shard_0/0/0.pth
└── shard_1/0/1.pth                    双节点示例，分片 1 的第 2 条记录
```

新特征先写到缓存挂载下的 `.pending-*/`。校验通过后，程序在同一文件系统内用硬链接发布到原分片行号对应的路径，再移除临时文件名。预缓存容器和正式训练容器在同一节点上访问的是同一份文件，无需 `docker cp`。

创建训练任务时，服务端根据就绪的 `train_cache_id` 取得数据集和模型。主节点检查 `.verified`。训练器枚举 `shard_*/**/*.pth`，打乱顺序，逐个执行 `torch.load`，合并图像和文本输入交给 `FlowMatchSFTLoss`。训练循环不会在线补算缺失特征。

- **丢弃标注时**，训练器用 `empty_prompt_embed.pt` 替换文本特征，并重建图文位置索引。
- **验证出图时**，主节点使用独立验证词缓存并临时加载 VAE 解码。旧版直接读 `embeddings.pt`，新版 `vc2_` 缓存按清单读取共享条目，在主节点训练容器内临时组装 `embeddings.pt`。

实现见 [原子发布](../../train-agent/src/train_agent/plugins/backends/precache_runner.py#L48)、[选择训练缓存](../../server/app/controllers/training.py#L922)、[读取特征](../../train-agent/docker/diffsynth/diffsynth_h3_train.py#L52)、[计算损失](../../train-agent/docker/diffsynth/diffsynth_h3_train.py#L1009) 和 [验证词组装](../../train-agent/src/train_agent/plugins/backends/val_cache.py#L141)。

## 容器挂载与磁盘占用

Docker 通过 `-v` 绑定宿主机目录。下表中 `ro` 表示只读，`rw` 表示可读写，`—` 表示未挂载。

| 宿主机默认目录 | 容器内目录 | 训练特征预缓存 | 正式训练 | 验证词预缓存 |
|---|---|---|---|---|
| `/srv/model` | `/workspace/models` | ro | ro | ro |
| `/srv/train-data/<dataset_id>/shards` | `/workspace/datasets/shards` | ro | — | — |
| `/srv/train-work/cache` | `/workspace/cache` | rw | rw | — |
| `/srv/train-work/val-cache` | `/workspace/val-cache` | — | 仅开启验证的主节点 ro | 主节点 rw |
| `/srv/train-work/jobs/<job_id>` | `/workspace/output` | rw | rw | rw |

正式训练仍以 `rw` 挂载特征缓存，训练循环主要执行读取。容器中修改或删除挂载目录下的文件会影响宿主机。输入图片和待处理 CSV 位于挂载目录之外的 `/tmp`。

**双机间仍有复制。** 工作节点缺少对应数据集版本时，先用 rsync 从主节点拉取原始归档与清单，排除旧 `unpacked/`。两个节点分别编码各自的分片，完成后互拉特征，最终各持有一份完整缓存。开训时工作节点缺少该缓存，也可从主节点补同步。

**每台机器都要留出临时空间。** 正常情况下，长期占用包括 tar 和完整特征缓存。编码期间还要容纳本节点所有待处理图片、CSV 和临时输出。`/tmp` 使用容器可写层，通常占用 Docker 所在磁盘。这里没有配置内存盘。提取前会检查可用空间，实际还需给文件系统开销和特征输出留余量。

实现见 [预缓存挂载](../../train-agent/src/train_agent/plugins/backends/diffsynth_studio.py#L137)、[正式训练挂载](../../train-agent/src/train_agent/plugins/backends/diffsynth_studio.py#L242)、[双机合并](../../train-agent/src/train_agent/master/orchestrator.py#L1454) 和 [训练前同步](../../train-agent/src/train_agent/master/orchestrator.py#L1585)。

## 谁在何时清理文件

| 文件 | 生命周期 |
|---|---|
| 容器 `/tmp/precache-*/` | 正常完成、可处理的异常或暂停时，由预缓存程序清理。代理读取退出状态后移除编码容器。若遭遇强杀，残留的可写层随容器移除而释放 |
| 宿主机 `shards/` | 保留供以后预缓存、续跑和反查。删除导出数据集时服务端会先检查引用 |
| 宿主机旧 `unpacked/` | 升级不会自动删除。仅在接管缺少 `.precache.json` 的早期任务时，可能需要原分片 CSV 作为顺序证据 |
| 缓存目录 `.pending-*/` | 只存待发布的特征。正常退出时清理，强杀或掉电可能留下临时文件，删除容器不会清掉这部分挂载数据 |
| 正式 `.pth` 与空提示词缓存 | 保留供后续训练和断点续跑。显式删除缓存或主节点低磁盘回收可能移除旧缓存 |

**升级时同步更新主节点和工作节点的 `train-agent`。** 节点间的分片准备接口返回摘要，旧版返回文件路径。代理会把运行脚本和 tar 读取模块放入任务输出目录，现有 v1 训练镜像可继续使用。

实现见 [临时目录](../../train-agent/src/train_agent/plugins/backends/precache_runner.py#L96)、[编码容器回收](../../train-agent/src/train_agent/master/orchestrator.py#L1449)、[Docker 停止与移除](../../train-agent/src/train_agent/docker_runner.py#L228) 和 [特征缓存回收](../../train-agent/src/train_agent/sync.py#L293)。

## 在节点上只读核对

在预缓存运行期间，将变量替换为实际值，在 Linux 宿主机执行。预缓存完成后仍可使用最后一条命令核对长期占用。

```bash
container='实际预缓存容器名'
dataset='实际数据集ID'
cache='实际训练缓存ID'

docker inspect --format '{{range .Mounts}}{{println .Type .Source "->" .Destination "rw=" .RW}}{{end}}' "$container"
docker exec "$container" sh -c 'du -sh /tmp/precache-*'
du -sh "/srv/train-data/$dataset/shards" "/srv/train-work/cache/$cache"
```

若只需补算空提示词，不会提取图片。即使已经移除容器，也可以[从原 tar 重新核对标注与缓存的对应关系](标注与缓存反查.md)。
