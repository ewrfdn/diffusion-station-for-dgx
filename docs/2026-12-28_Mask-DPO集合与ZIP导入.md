# 离线 RL 训练集、ZIP 分批导入、快照与 Mask DPO 训练

「训练 → RL 训练集」管理可编辑的离线配对。目前支持 H3 文生图的 Flow-DPO 和 Mask DPO。生图验证产生的 DPO 素材组仍可在「缓存与数据集 → RL 数据集与缓存」按评分导出。

## 从导入到训练

1. 在「RL 训练集」点「导入 ZIP」，选择一个或多个包，填写训练集名称，点「上传并校验」。核对新增、跳过和合并后的对数，再点「合并导入」。也可先「新建训练集」，再手动「新增配对」。导入、追加和编辑时无需连接训练集群或选择基模。
2. 点「管理配对」打开全屏窗口。「当前」和「回收站」各自每页显示 10 对。可以输入页码跳转、点击缩略图查看原图、编辑提示词或交换优劣。点「删除」直接移入回收站，恢复时保留原编号。若图片已被其他当前配对使用，先处理冲突，再恢复。训练集本身也可移入回收站和恢复。
3. 「追加 ZIP」只修改当前训练集。需要将当前配对带到其他机器时，点「下载 ZIP」，所得文件可重新导入。回收站里的配对不会进入 ZIP 或训练快照。
4. 整理完毕后点「导出训练数据集」，填写名称并选择已登记的 MiniMax H3 基模。每次导出都会写入一条独立的 `exported_datasets` 记录和一份不可变的 TAR 快照。只要当前配对有一张灰度掩码，就会导出 Mask DPO 数据集，未附掩码的配对按整图训练。所有配对均无掩码时导出普通 Flow-DPO 数据集。
5. 点「前往创建缓存」，在「缓存与数据集」为刚导出的快照创建训练特征缓存。每对编码两张图，掩码不占缓存图像数量。这里的「查看配对」为只读预览。
6. 缓存就绪后，在「训练任务」选择相应的训练目标、缓存和兼容的原生 LoRA 检查点。该检查点同时用于初始化策略和冻结参考。每机每个微批处理一对，至少要有一个完整的梯度累积窗口。Mask DPO 的局部损失比例为 0 至 1，默认 0.8，全图比例由系统补足。

例如，导入 466 对后，删除 16 对，第一次导出会得到 450 对和 900 张训练图。之后恢复 1 对，旧快照和旧缓存仍为 450 对。要使用 451 对训练，需重新导出并为新快照创建缓存。

## 分批上传与追加

- 每个 ZIP 都应能单独打开，含自己的清单和全部引用文件。不要使用 `.z01`、`.zip.001` 等压缩软件分卷。同名路径可以出现在不同包中。可用[分包脚本](../tools/split_mask_dpo.py)把现成的大 ZIP 拆小，逐对保留图片、掩码和提示词，输出目录须尚未创建。

  ```powershell
  python tools/split_mask_dpo.py "checked.zip" "checked-parts" --max-mib 90
  ```

- 同一次选择的文件按自然文件名排序，多次添加按批次排列。脚本生成的 `名称-part-001-of-003.zip` 会按各自系列的编号重排。遇到缺号时可补选，也可以确认只导入一部分。合并顺序与已暂存列表一致，每个包内部沿用清单顺序。
- 上传中可暂停，网络中断或格式错误后可重试，或移除出错的包再补选。暂存从最近一次修改起保留 24 小时，点「稍后继续」后在同一浏览器重新打开同一个入口即可恢复成功的包。未上传的文件需重新选择。点「放弃暂存」仅清理该批次。合并前不会写入训练集明细。
- 和原集合完全一致的配对自动跳过，依据为同方向的两图 RGB 像素、完整提示词与掩码文件摘要。重复传同一 ZIP 不会重复计数。若新包与其他暂存包共用训练图片，或与原集合图片相同但方向、提示词或掩码不同，会拒绝该包，保留已通过的包。若全部重复，原集合保持不变。
- 另一窗口修改了同一训练集时，先点「重新核对」，用已上传的文件重新检查冲突和数量，再点「确认追加」。导出期间若训练集发生变化，系统会取消这次导出，请刷新后重新导出。
- 同一个训练集的导出快照按版本编号。旧快照可以继续查看，旧缓存和已有任务仍指向原来的快照。导出时会按原始样本顺序给有效配对重新编号，来源样本 ID 保存在版本清单中。

## ZIP 约定

根目录放一个 UTF-8 编码的 `pairs.jsonl`，每行一个 JSON 对象。也可以将清单和全部图像一起放入一个顶层目录。文件路径相对清单，使用 `/`，大小写须与 ZIP 内文件一致。下面的示例有一对局部训练和一对整图训练。

```jsonl
{"prompt":"my_style，少女双手握住一本打开的书","chosen":"chosen/001.png","rejected":"rejected/001.png","mask":"masks/001.png"}
{"prompt":"my_style，夜晚的车站","chosen":"chosen/002.jpg","rejected":"rejected/002.png"}
```

- `prompt` 是两图共用的完整训练文本，含需要的触发词。系统去除首尾空白，单条 UTF-8 最多 64 KiB。
- `chosen` 是优选图，`rejected` 是劣选图。图片为同尺寸、静态、不透明的 PNG、JPEG 或 WebP，请提前应用 EXIF 旋转。每个路径只引用一次，同一集合中的训练图片不可重复。
- `mask` 是同尺寸的 8 位单通道灰度 PNG，白色局部权重最高，黑色局部权重为零，灰色保留连续权重。不可上传彩色热力图或全黑图。整图配对省略该字段即可。单个分包或整个训练集都可以没有掩码。
- 本批次 ZIP 合计不超过 8 GiB，单个包解压后最多 8 GiB。合并后含原训练集最多 4096 对当前配对，图片与掩码合计不超过 8 GiB，提示词合计不超过 16 MiB。单文件最多 16 MiB，每图最多 16,777,216 像素，单边最多 8192 像素。每包文件和目录总数不超过 20,000。支持存储或 Deflate，禁止加密、链接、路径越界和未声明的图片。反向代理也需要允许相应单包大小与处理时间。

已有去指纹报告时，可在项目根目录使用[离线打包脚本](../tools/pack_mask_dpo.py)。脚本从素材组的 `manifest.json` 读取最终提示词，用 `defingerprint/report.json` 核对原图、`clean/` 和 `mask_gray/`。修复版固定为正图，原图固定为负图，打包前请人工复核胜负。

```powershell
python tools/pack_mask_dpo.py "data/dpo_repairs/示例素材组" "review.zip" --numbers 2 59
python tools/pack_mask_dpo.py "data/dpo_repairs/示例素材组" "checked.zip" --numbers 2 14 59 --mask-dir "mask_train"
```

也可用 `--tier A` 选择某个完整档位。档位反映回贴质量，不保证胜负成立。指定自定义掩码目录时，每个选中候选均须有 `<候选ID>.png`。脚本拒绝覆盖已有 ZIP。原始 `repaired/` 与去指纹后的 `clean/` 可能存在几何差异，不能随意替换。

## 训练与存储

局部比例记为 r。令 E 为各位置预测误差的平方，M 为对齐后在通道间共享的灰度图。训练器对策略、冻结参考的正图和负图分别使用下式，再按原有 [Flow-DPO 目标](2026-12-25_Flow-DPO分组指标与时间步轮换.md) 计算偏好与正例锚定损失。

```text
MSE = mean(E × ((1 − r) + r × M / mean(M)))
```

没有掩码或 r 为零时，使用原来的整图 MSE。全白掩码与整图等价。掩码与图像按同一几何规则等比缩放、居中裁切，再按实际 latent 尺寸做面积平均。若目标在训练分辨率下完全被裁掉，训练预检会指出配对 ID，请调整分辨率或掩码。训练时不把掩码送入图像编码器，推理也不需要掩码。

原始数据由 `rl_collections` 和 `rl_items` 管理。每条样本有独立 ID、顺序、提示词、修改版本和删除时间。`data_format` 当前使用 `pair`，具体图像角色、宽高、字节位置和摘要保存在 `payload_json`。图片按导入批次存放在 `TRAIN_DATA_ROOT/.rl-sources/`。备份时请同时保留 SQLite 数据库和原始素材目录。软删除保留这些文件。

每次导出会将来源训练集、来源修改版本和算法类型记录在 `rl_export_versions`。导出的图文分片、配对清单和可选的 `versions/<版本ID>.masks.tar` 独立保存在数据集目录。每个快照占一份完整数据的空间，合并和导出时还要为暂存文件预留空间。已有缓存或任务引用的快照受删除保护。更换局部损失比例可以复用已经生成的缓存。

## API 与升级

以下路径以 `/api/training/rl-collections` 为根。写入时需登录。

| 操作 | 请求 |
| --- | --- |
| 列出、创建训练集 | `GET` 或 `POST` 根路径，创建时传 `display_name` 和可选的 `description` |
| 修改、软删除和恢复训练集 | `PATCH /{id}`、`DELETE /{id}`、`POST /{id}/restore` |
| 单包导入 | `POST /import`，multipart 字段为 `file`、`display_name` 和可选的 `description` |
| 新建上传批次 | `POST /imports`，新建传 `{"display_name":"离线样本"}`，追加传 `{"collection_id":"训练集 ID"}` |
| 上传、恢复或移除分包 | `POST /imports/{uid}/parts` 每次传一个 `file`，`GET /imports/{uid}`，`DELETE /imports/{uid}/parts/{part_id}` |
| 核对、合并或放弃批次 | `POST /imports/{uid}/recheck`，`POST /imports/{uid}/commit` 传有序的 `{"part_ids":["分包 ID"]}`，`DELETE /imports/{uid}` |
| 查看和新增配对 | `GET /{id}/pairs?offset=0&limit=10&deleted=false`，`POST /{id}/pairs` 传 multipart 字段 `prompt`、`chosen`、`rejected` 及可选的 `mask` |
| 修改、软删除和恢复配对 | `PATCH /{id}/pairs/{pid}` 传 `prompt`、`revision` 和可选的 `swap`，`DELETE /{id}/pairs/{pid}`，`POST /{id}/pairs/{pid}/restore` |
| 查看图片 | `GET /{id}/pairs/{pid}/{role}`，角色为 `chosen`、`rejected` 或 `mask`，可加 `?thumbnail=true` |
| 下载 ZIP | `GET /{id}/download` |
| 导出为训练数据集 | `POST /{id}/export` 传 `display_name`、`model_id` 和训练集当前的 `revision`，返回 `dataset`、`version_id` 和 `reused` |

原来调用 `/api/training/mask-dpo/import` 或 `/imports` 的脚本请改用上表的导入路径，导入完成后再单独导出。已导出的快照保留 `GET /api/training/mask-dpo/{dataset_id}/pairs` 和原图接口。训练请求继续使用 `training.objective=flow_dpo`，提供 `preference_version_id`、`train_cache_id` 和 `init_checkpoint_id`。仅 Mask DPO 支持 `training.dpo_mask_ratio`。

服务启动时自动执行迁移 `0024_rl_collections`，只将旧 `mask_dpo_collections` 的版本元数据迁入 `rl_export_versions`，保留原有快照、缓存和任务引用。需要在原始页面继续编辑旧配对时，请用原 ZIP 重新导入。

首次启用 Mask DPO 训练时，更新 Master 和所有 Worker，使用新版 [DiffSynth 镜像定义](../train-agent/docker/diffsynth/Dockerfile.arm64) 构建并登记训练镜像。参与 Mask DPO 的每个节点都需通过镜像摘要与标签 `org.diffusionstation.h3.flow_dpo=3` 校验。请勿只修改旧镜像标签。普通 Flow-DPO 仍可用已有兼容镜像。
