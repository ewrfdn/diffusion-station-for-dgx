# MiniMax H3-Image 六步蒸馏模型的偏好数据与 DPO 训练设计

**版本 v0.2 · 2026-12-18 · 设计稿，待接入 DiffusionStation 与实机验证**

首轮要回答一个问题。对同一个已经学到画风的 LoRA，加入手部偏好监督后，用原来的六步推理参数重新出图，按弦、握持和递物的成功率能否提高，同时保持画风、人物关系和构图？

**已定方案**　从一份原生 SFT LoRA 检查点初始化可训练的 Policy 和只读的 Reference。每张卡各加载一份冻结的 DiT 和六个 PDD 输出头，供该卡上的两个分支共享。训练时分别计算两个版本的预测，更新 Policy 的 A/B 矩阵。发布时只加载一份完整的 Policy LoRA。

**当前进度**　仓库已有 SFT、验证采样、图文预缓存、双机训练和 LoRA 资产管理。下文的候选批次、偏好评审、版本清单、`flow_dpo` 目标、表名和新增接口均为拟议设计。首轮数据量、β、学习率与发版门槛都是可修改的试验起点。更新实测结果时保留旧记录，新增版本和实验行。

[工作流与基线](#baseline) · [生成](#generation) · [评审](#review) · [数据与接口](#storage) · [缓存](#cache) · [DPO 文件格式与示例](#dpo-files) · [训练原理](#objective) · [双机执行](#execution) · [验收](#evaluation) · [实施与记录](#roadmap)

<a id="baseline"></a>

## 1. 工作流与基线

```text
选定 SFT 检查点 ──┬── 固定六步生成配方 → 每组 4 张候选 → 盲审、复审 → 冻结偏好版本
                 │                                           ├─ train 图文池 → WebDataset → 双机 .pth 缓存
                 │                                           ├─ train 配对关系 → pairs.jsonl
                 │                                           └─ val / test 留在评估库
                 ├── 复制 A/B → Reference（全程固定） ─┐
                 └── 继续优化 → Policy ────────────────┴─ 成对训练 → 六步重采样盲测 → 发布单份 Policy
```

### 1.1 操作员在工作台走一遍

| 顺序 | 操作 | 交付物和放行条件 |
|---|---|---|
| 1 | 在 LoRA 检查点页选定父检查点，创建偏好项目 | 显示基模、原生权重摘要、Rank、Alpha、目标层和六步参数。原生权重已独立留存 |
| 2 | 导入场景清单，预览触发词和种子，锁定数据划分，生成试点批次 | 64 组 × 4 张。能定位缺图、重试单个候选，复查实际尺寸 |
| 3 | 四图盲选可比的两张，放大检查手部，确定胜负，抽样复审 | 每组最多一对。能解释入选、淘汰、分歧和各场景产率 |
| 4 | 补齐配额，冻结版本，导出训练图文池并建立配对清单 | 每对能从候选 ID 追溯到原图和导出样本。校验无跨集重复 |
| 5 | 建立训练缓存，在双机跑读回检查 | 两端读同一清单，能跨分片取到两张图。文本、尺寸、哈希、张量检查通过 |
| 6 | 从偏好版本创建训练，检查只读 Reference 和 Policy 起点 | 先跑四对实机冒烟测试，再做小集过拟合与双机断点恢复测试 |
| 7 | 训练、留出集选模、锁定参数、盲测、发布或回退 | 保存按场景统计、失败样本和成本。原 SFT 资产继续可用 |

### 1.2 为什么从手和物体的关系开始

[现有训练实验报告](孤独摇滚_MiniMax-H3-Image_720p与1080p训练实验报告.md)记录了 9,210 张原图、720p 基线、两条 1080p 训练路线以及 16 条验证词。此前抽查中，报告第 07 组按弦出现拇指位置可疑，第 08 组递水出现瓶身周围手指归属或数量异常。界面从 0 编号时对应 6 和 7。切换检查点也会改变镜头远近。少量图只能提出假设，尚无法据此确定过拟合、数据不足或 LoRA 容量是主因。

- 原训练图可以筛选出来补做监督微调（SFT）。单张图和文字缺少同条件下哪张更好的信息。标注里写了“按弦”也不能证明指尖可辨。
- 先在同一条 1080p 路线内比较可用的 600、900、1200 步等检查点，用相同场景和多组种子复测。选风格稳定、手部有好有坏的版本。记录具体 ID、文件 SHA-256 和选择理由，当前不预选赢家。
- 原 16 条词永久保留作回归，包括原本无前缀的对照词。禁止导入训练池或改写成近重复训练题。另建独立的开发集和盲测集。
- 首版只做文生图、离线成对偏好训练。暂不引入奖励模型、在线 RL、局部遮罩损失、图像编辑条件或额外纠错 LoRA。若目标手部小到看不清，优先改场景或数据。

### 1.3 冻结的量与可变的量

| 组件 | 候选生成和回归 | 参考预测 | 策略预测 | 发布 |
|---|---|---|---|---|
| H3 基模与 PDD | 固定同一版本 | 冻结、共享 | 冻结、共享 | 加载同版基模 |
| 父 SFT LoRA | 生成候选时启用，强度 1.0 | 复制 A/B，冻结 | 新任务作为初值 | 可独立回滚 |
| Policy LoRA | 回归时用待测步替换父 LoRA | 不叠加 | 仅 A/B 求梯度 | 只导出它 |
| Ostris Training Adapter | 关闭 | 首轮冻结启用，强度 1.0 | 与参考完全一致 | 不导出 |
| Qwen3-VL 与 VAE | 按阶段加载 | 读缓存 | 读缓存 | 沿用推理配置 |

这里的 Reference 指训练开始前的风格 LoRA。禁用所有 LoRA 会把对照改为裸基模，每步对当前策略做 `detach()` 会让对照随训练移动。两者都改变实验问题。冻结副本能在继续训练同一份 LoRA 时保留固定起点，便于判断偏好变化，也便于发布单文件。它不保证风格自动保持，仍须做回归。

<a id="generation"></a>

## 2. 候选生成与采集预算

### 2.1 先按场景划分，再生成

`scenario_id` 表示同一场景家族，如同一镜头改写、同源连帧或近似构图。`group_id` 表示某批次中一条最终提示词和固定采样条件下的一组候选。`candidate_id` 对应一张图，`pair_id` 对应一条有方向的偏好。四者分别保存。一个场景家族在所有批次中只能落到一个 split，首轮各配额按独立场景计数，每个家族最多贡献一对。

1. 导入 UTF-8 JSONL 或 CSV，按场景标签分层。用文本规范化、来源镜头、近重复检索和人工确认建立场景分组。规范化文本仅供查重，编码用最终原文。
2. 先锁定 train、val、test 的场景池和各自补样顺序。将原 16 条回归题另列为保留集。新发现跨集合近重复时隔离相关组，复核后重发版本。禁止把同组的另一个 seed 分到盲测。
3. 每个场景预先声明必须看见的手、人物归属、动作、接触点和镜头范围。提示词只描述正向场景。评审规则保存在独立字段，避免混入模型条件。
4. 服务端生成唯一 `final_prompt`，触发词「孤独摇滚，」只加一次。在生成前去掉首尾空白，与后续数据视图的 `.strip()` 保持一致，再校验非空、长度与编码截断情况。保存 UTF-8 原文字节摘要，不带行末换行。组内使用不同种子，首版浏览器数字输入限 0 到 2^53−1。若允许 63 位种子，接口按十进制字符串传输，后端校验并转整数，避免 JavaScript 精度丢失。记录完整列表，重试不重新抽取。

一条试点输入可写成下面这样。`must_show` 用于评审与失败归类。

```json
{
  "scenario_id": "guitar-fret-side-01",
  "group_id": "guitar-01",
  "split": "train",
  "category": "guitar",
  "final_prompt": "孤独摇滚，平视近景，一名少女左手按住电吉他的琴弦，指尖与琴弦接触清晰可见。",
  "must_show": ["左手与手腕相连", "指尖落在琴弦上", "琴颈与手的前后关系可辨"],
  "seeds": [42011, 42012, 42013, 42014]
}
```

### 2.2 固定生成配方

| 参数 | 首轮取值与保存内容 |
|---|---|
| 生成模型 | 单个已选父检查点，原生训练格式，未合并。记录基模、VAE、文本编码器、PDD、LoRA、镜像和代码版本的内容摘要 |
| 采样 | 文生图、蒸馏六步、CFG 1.0、LoRA 强度 1.0、关闭辅助适配器。记录调度器、精度、随机数设备、负面条件及实际生效参数 |
| 图像 | 请求 1920 × 1088，存原始无损 PNG、实际宽高、文件 SHA-256、耗时、候选序号和种子。缩略图另存，禁止用其编码 |
| 可比性 | 同组除种子外全部相同。首版不用不同模型、修复后图、手部裁切图、不同分辨率互配。图像生成 seed 与训练噪声 seed 分开记录 |

新增 `generate_candidates` 作业，首版占用主节点一张卡，沿用 Master 单活动任务锁和镜像预检。运行中的 SFT、预缓存或验证结束后再调度。图像与进度独立于训练任务保存。

1. 当前 [验证词模型](../server/app/models/val_prompts.py)每组最多 24 条。[文本预编码](../train-agent/docker/diffsynth/val_precache.py)按整组保存 `embeddings.pt`，缓存键包含序号、标签、文本和种子。独立候选清单可按最多 24 条唯一文本分块，块内每条编码一次，在采样层用外部种子表展开四次。保存文本到向量行号的映射并验证顺序。不要修改原验证集合或冒充已有缓存命中。
2. 完成文本编码后释放文本编码器，加载 DiT、PDD、父 LoRA 和 VAE。抽取 [训练脚本](../train-agent/docker/diffsynth/diffsynth_h3_train.py) 的 `_run_rank0_validation` 采样部分，保留实际尺寸日志。输出按 `batch_id/group_id/candidate_id.png` 组织。现有 `prompt_XX.png` 和 `lora_samples(job, step, prompt_index)` 无法区分同词多个种子，训练清尾和删除也会影响样图。
3. 服务端签发任务尝试号。按尝试号隔离暂存文件，解码检查、计算哈希。仅当前尝试号通过事务校验后才能发布到不可覆盖的正式路径。回传 `batch_id + candidate_id + attempt_id + sha256`。同一结果重复回调视为成功，旧尝试回调失效，同 ID 不同内容进入冲突队列。失败只补缺图，取消保留已完成项。配置变化另开批次。
4. 同组完成四张且文件校验通过才进入盲审。统计请求数、有效图数、可评审组数、合格对数、失败原因和端到端用时。跨组完全重复图隔离，感知相似图人工复核。生成配方和父权重随批次独立固化，删除原训练任务后仍可追溯。

### 2.3 采集多少才值得开训

| 阶段 | 规模 | 用途 |
|---|---:|---|
| 试点 | 64 组 × 4 张 = 256 张 | 每类先取 16 组，核对成本、可比性、退回原因和评审一致率 |
| 工程验证 | 32–64 个合格训练对 | 可从试点复用，不足时只补 train。允许重复迭代检查能否学到方向，单独标记结果 |
| 第一轮 | 512 train + 64 val + 64 test = 640 对 | train 共 1,024 张，全部入选共 1,280 张。留出数据只进入评估流程 |
| 扩量 | train 从 1,024 到 2,048，必要时到 4,096 对 | 每次保留同一开发评估口径，增量优先补错误高且有可比正例的类别 |

| train 场景 | 建议合格对数 | 主要错误 |
|---|---:|---|
| 吉他按弦、拨弦、左右手协同 | 160 | 指尖悬空、拇指穿琴颈、手与琴弦缠连 |
| 双人递水、传物、共同握持 | 128 | 手的归属错误、遮挡穿插、凭空多出手指 |
| 单手握麦、持杯、握笔、拿手机 | 128 | 虎口方向、手指前后关系、接触位置 |
| 自然垂手、张手、弯曲、轻遮挡 | 96 | 关节和腕部连接、轮廓粘连，兼顾普通动作 |

产率 `q = 复审后合格的独立对数 / 计划生成组数`，分母包含生成失败和无偏好组。按场景和 split 分别测算，分层预算用 `4 × Σ ceil(各层目标对数 / 各层 q)`。总量粗估按 `4 × ceil(640 / q)`。假设 q 为 50%，需要约 5,120 张原始候选。按历史 720p 任务验证日志的约 32 秒/张作占位，单卡串行试点约 2.28 小时，整批约 45.5 小时，另计加载、失败重试、评审和评估。用试点实测替换该数字，不能假定双机提速一倍。

上述 64 对 val 和 64 对 test 只用于离线偏好诊断。第 8 节的六步生成评估另行预选场景，保留全好、全坏和无法组成偏好对的题目，费用另计。

全好组增加动作难度。全坏组先复查镜头和提示词，必要时从原图中精选正确动作做 SFT 或更换父检查点后另建实验。产率为零时暂停该层扩量。四张图最多入选一对，六种两两组合共享样本，不能按六份独立监督估算。

<a id="review"></a>

## 3. 人工偏好标注与质检

### 3.1 评审页

四图随机排布，显示最终提示词和必看条件。隐藏文件名、种子、来源、历史票和模型建议。先选镜头、构图、人物、画风和目标手部占比相近的两张，再随机分配 A/B。左右联动缩放，提供全图、原图 100% 和手部局部框。局部框只做证据，随评审保存归一化坐标。随时允许返回四图重选或整组跳过。

| 检查顺序 | 通过条件 | 处理 |
|---|---|---|
| 题意和可比性 | 两图都有人物、指定动作、目标手和道具，镜头尺度相近 | 一图藏手、裁掉手、换成背身或换成另一个动作时标 `not_comparable` |
| 手的归属 | 沿人物肩、臂、腕追踪到对应手。递水时分别检查两只手和瓶身前后 | 归错人或断腕记 `ownership` 或 `wrist` |
| 解剖与遮挡 | 检查多指、缺指、融合、反关节。正常握拳、物体挡住手指可通过 | 使用 `extra_digit`、`missing_digit`、`fusion`、`joint`。不可仅以可见手指数判错 |
| 动作接触 | 指尖、虎口、掌心、琴颈和物体的接触与受力合理 | 悬空、穿透或粘连记 `contact`、`penetration` |
| 其他质量 | 胜图画风、主体、脸、道具没有显著退化，两图目标差异能明确解释 | 风格或构图差异主导时退回。两图均有严重错误时不强行选较好的一张 |

**入选规则**　胜图必须满足题意，目标部位可判断且结构、接触合格。负图在可比条件下有明确缺陷。只收明确胜负且复核状态通过的方向。自然遮挡无法判断时选 `unsure`。动作要求露手而模型把手藏住，在最终评估中记失败，防止通过训练筛选规则掩盖此类退化。

| 评审结果 | 后续 |
|---|---|
| `a_wins`、`b_wins` | 服务端按已保存的随机排列换算 chosen/rejected，记录主要错误、严重度、证据和信心 |
| `tie` | 两图接近或全好，记录可见度与难度，不导出训练对 |
| `both_bad` | 两图均不合格，记录失败类别，进入补数分析 |
| `skip` | 不可比、题意不清、图像损坏或重复，必须选择退回原因 |
| `unsure` | 发给另一位评审或隔时重评，无法解决的组保留未决状态 |

例如 A 的左手手腕连续且指尖落在弦上，B 的手背穿过琴颈。两张图的镜头和画风接近，可记录下面的票。A/B 展示顺序由服务端签发的 `presentation_id` 固定。

```json
{
  "group_id": "guitar-01",
  "presentation_id": "view-008",
  "expected_revision": 2,
  "a_id": "cand-03",
  "b_id": "cand-01",
  "vote": "a_wins",
  "reason_codes": ["penetration", "contact"],
  "severity": "major",
  "confidence": "high",
  "evidence": "A 的指尖压在弦上，B 的手背从琴颈另一侧穿出。"
}
```

### 3.2 复审、纠错和版本冻结

- 试点先双评一批校准样本，确认“有遮挡”和“确有缺指”的区别。正式标注随机抽至少 10% 盲复审，按类别分层。重评同一对，重新随机左右顺序，按候选 ID 统计一致率。只有一人时做隔时复评，单列结果。
- 报告抽检量、两票均可判胜负的数量、其中同向率、弃权率、左右选择率和分歧原因。试行同向率低于 85% 时暂停该类发布，回看规则和样例。所有低信心或冲突票需仲裁，未解决的一律不导出。视觉模型可以预标框和疑点，不能直接裁决或替人工补票。
- 写入追加式评审记录，保留原票、时间、规则版本、操作者代号、替代关系。版本冲突返回 409 并刷新。仅当前有效裁决可冻结。改判从旧版本派生新版本，已启动的训练继续使用原文件。重复和反向重复以无序候选 ID 对判重。
- 胜负、评语、框、缺陷标签和自动评分只用于筛选、审计与分组报表。两张图共用同一个 `final_prompt`。不把“多指、穿模”等负例原因写进训练文本，也不把 rejected 当作负面提示词。

<a id="storage"></a>

## 4. DiffusionStation 的数据模型与接口

### 4.1 持久化边界

现有 [tasks_db.py](../server/app/models/tasks_db.py) 中的 `train_jobs`、`lora_checkpoints`、`lora_assets`、`lora_samples` 和 `feature_caches` 继续各自负责原业务。首版在同一任务库新增下列表。候选批次拥有独立文件副本和不可变的来源摘要。来源任务被清理时允许来源外键置空，保留摘要和文件。

| 拟新增表 | 主要字段与约束 |
|---|---|
| `preference_batches` | `id, project_id, recipe_json, recipe_sha256, source_checkpoint_id, source_sha256, prompt_manifest_sha256, state, attempt_id, revision`。保存独立父权重资产引用和分组规则版本 |
| `preference_groups` | `id, batch_id, scenario_id, category, split, final_prompt, prompt_sha256, must_show_json, seed_list_json, state, revision`。项目内同一场景的 split 唯一，由冻结事务再全量检查 |
| `preference_candidates` | `id, group_id, ordinal, seed, state, relpath, image_sha256, width, height, elapsed_ms, error`。分别唯一约束组内序号和种子 |
| `preference_reviews` | `id, group_id, presentation_id, a_id, b_id, reviewer_id, vote, reasons_json, evidence_json, revision, supersedes_id, created_at`。同组两张不同图，保存顺序及复审历史 |
| `preference_versions` | `id, project_id, parent_id, revision, rules_version, selection_sha256, split_counts_json, dataset_id, manifest_sha256, pairs_sha256, state`。冻结后内容只读 |
| `preference_pairs` | `version_id, pair_id, scenario_id, group_id, chosen_id, rejected_id, review_id, split, reason`。这里的两端是候选 ID。每版本每组、每场景至多一条，拒绝复用图片 |
| `preference_export_items` | `dataset_id, sample_id, candidate_id, image_sha256, prompt_sha256`。唯一键为数据集和六位样本 ID，反向唯一键为 `(dataset_id, candidate_id)`，记录导出实际顺序 |
| `preference_job_bindings` | `job_id, version_id, cache_id, reference_asset_id, reference_sha256, init_manifest_sha256, spec_sha256`。绑定不可变，运行文件租约与历史关联分开管理 |

按 [迁移约定](../server/app/migrations/tasks_db/README.md) 更新 Peewee 模型和 `TRAINING_MODELS`，补下一个编号迁移。覆盖空库、旧库升级和重复启动，不在历史迁移中导入会变动的业务模型。`feature_caches.cache_type` 当前约束只有 `train_feature` 与 `val_prompt`，首版保持它们，配对清单作为任务输入单独分发。

### 4.2 状态与接口草案

```text
生成批次    draft → queued → running → ready
                             └→ partial / failed / cancelled → 校验已完成文件后重试
评审组      waiting → reviewable → reviewed → accepted / excluded
                                   └→ disputed → 仲裁或排除
数据版本    draft → freezing → frozen → exporting → ready → archived
                            失败保留错误和上个可用版本，禁止半成品参与训练
训练        沿用 train_dit 任务状态，预检成功后才允许启动容器
```

下表的路径相对于 `/api/training`。新增接口沿用控制台鉴权，Agent 写回走已有内部鉴权通道。浏览器只交资源 ID，路径由服务端解析。创建和重试携带幂等键，列表按批次、场景、状态分页。

| 方法和路径 | 类型 | 行为 |
|---|---|---|
| `POST /preference/batches` | 新增 | 输入父检查点、场景文件、种子规则和生成配方。返回批次、配额、预计图数和冲突报告 |
| `POST /preference/batches/{id}/generate`、`/cancel`、`/retry` | 新增 | 调度、取消或补缺，返回尝试号与进度 |
| `GET /preference/batches/{id}/groups`、`GET /preference/candidates/{id}/image` | 新增 | 返回盲审队列、展示顺序与受控原图或缩略图，校验项目权限、受管根目录和符号链接 |
| `POST /preference/groups/{id}/reviews`、`/adjudicate` | 新增 | 核验展示记录、组版本、候选、票和原因，更新有效裁决 |
| `POST /preference/versions/freeze`、`POST /preference/versions/{id}/export` | 新增 | 跨批次去重和划分检查，冻结审计快照，产出 train 图文池与配对清单 |
| `GET /preference/versions/{id}` | 新增 | 返回来源、计数、摘要、缓存就绪情况、错误与任务引用 |
| `POST /datasets/export`、`POST /caches/train`、`POST /caches/val` | 已有 | 原导出只接受已登记标注集合。新增导出器复用打包逻辑，训练缓存复用原接口，回归词继续用验证缓存 |
| `POST /jobs`、`POST /jobs/{id}/resume` | 扩展 | 冻结偏好版本、参考和缓存绑定，按目标校验新建与恢复参数 |

前端在训练区增加“偏好数据”入口，分为批次、评审、版本三个视图。复用 [SampleMatrix](../webui/src/training/SampleMatrix.tsx) 的原图预览，列表键使用 `candidate_id`。[CreateJobDialog](../webui/src/training/CreateJobDialog.tsx) 选择偏好版本后显示可训练对数、有效批量、预计更新数、父权重、缓存与禁用原因。修改配置不能回写历史版本。

### 4.3 发布一致性与清理

冻结时按稳定顺序序列化来源批次摘要、评审规则版本、有效票、场景、split、最终提示词摘要、两端候选和图片摘要。计算 `selection_sha256`。先在暂存目录生成文件，再用 `BEGIN IMMEDIATE` 复查修订号和引用，原子发布文件目录并提交数据库状态。跨文件系统与数据库无法一起回滚，启动时扫描无引用暂存、孤立目录和缺失文件，校验通过才能标为 ready。

保留来源链的同时，对版本引用的图片、父权重和数据集做删除保护。[训练控制器](../server/app/controllers/training.py)和[任务库访问层](../server/app/models/training.py)都需要检查新增的引用关系。排队、运行、暂停待恢复的任务持有缓存及初始化文件租约，删除接口先在事务内检查引用、标记待删除并阻止新绑定，再删除物理文件。完成任务后缓存可按策略驱逐，历史行保留来源。缓存被驱逐需从同一图文池重建并重新验证。任何不可变输入缺失或哈希改变都阻止精确恢复。

<a id="cache"></a>

## 5. 从评审结果到可复用缓存

### 5.1 分开管理图片、特征和配对方向

| 层 | 内容 | 何时重建 |
|---|---|---|
| 候选原图 | 无损图、生成配方、种子、最终文本、来源摘要 | 更换生成配方或图像内容时建新批次 |
| 生成用文本缓存 | Qwen3-VL 文本特征和文本标签，配合候选清单 | 原 `val_prompt` 按整组识别。按其规则变更时重建。只有文本向量，缺少训练用图像 latent |
| 训练图文池 | train 中胜负两张各一条图文样本，不含方向、票、分数、评语 | 参与训练的图片集合、最终文本、预处理或导出内容变化时重导 |
| `train_feature` | 单图 VAE latent、文本向量与打包索引 | 数据集、模型、精度、分辨率、后端、缓存格式不符时重建 |
| 偏好快照与 `pairs.jsonl` | 全量审计快照与仅含 train 的方向清单，分别计算 SHA-256 | 复审改判、换对或重新分组时重发版本。图文池完全一致且仍符合隔离要求时复用训练缓存 |
| 训练初始化包 | 冻结参考、配对清单、原始分片 CSV、内容清单 | 每个训练任务独立固化。续训需逐项验证 |

**例子**　复核把 03 胜 01 改成 01 胜 03，图像和文本都没变，发新偏好版本并重新计算方向清单即可。若改成 03 胜 04，且 04 尚未编码，重新导出 train 图文池并创建缓存。若将某训练组移到 test，必须从物理训练导出中剔除，且已用该组训练过的模型不能在它上面声称盲测成绩。

### 5.2 导出契约

1. 全量快照包含三个 split 的选择、来源和评审证据。冻结事务验证最终文本摘要、图片 SHA、同源场景与近重复归属、同组同配方、方向唯一。val/test 的图、票、训练索引均不下发到优化任务。
2. 扩展 [dataset_export.py](../server/app/services/dataset_export.py) 增加已冻结候选来源。复用 WebDataset 分片和校验逻辑。`.txt` 写原始 `final_prompt`，关闭第二次触发词拼接。若任一侧在去重、过滤、解码或尺寸检查中缺失，阻止该版发布并列出受影响的对。不得静默删掉一侧。
3. 打包时按与胜负无关的稳定键排序，生成六位 `sample_id` 并写 `preference_export_items`。ID 在数据集内有效，必须保留前导零。以实际打包后的映射构建 `pairs.jsonl`，不按候选顺序推算。导出根的原有严格校验会拒绝额外文件，偏好清单保存在版本目录中。
4. 给图文池标记 `purpose=preference`，前后端都禁止把整个池作为普通 SFT 数据集。做 chosen-only 对照时从同版正例单独生成白名单或独立导出，不让负例进入单图监督。

建议逻辑目录如下。根目录从受管存储配置取得，每个条目都在对应根下解析。

```text
preferences/
  batches/<batch_id>/recipe.json
  batches/<batch_id>/groups.jsonl
  batches/<batch_id>/images/<group_id>/<candidate_id>.png
  versions/<version_id>/selection.jsonl        # 全量快照，只供管理与评估
  versions/<version_id>/export_items.jsonl     # candidate_id → dataset_id + sample_id
  versions/<version_id>/pairs.jsonl            # 只含 train
  versions/<version_id>/manifest.json
datasets/<dataset_id>/                         # 维持原导出布局
jobs/<job_id>/init/
  manifest.json
  reference_lora.safetensors
  pairs.jsonl
  metadata_shard_0.csv
  metadata_shard_1.csv
```

版本清单 `manifest.json` 固定 `schema_version`、`version_id`、`selection_sha256`、`dataset_id`、`dataset_manifest_sha256`、`export_items_sha256`、`pairs_sha256`、`pair_count` 和生成配方摘要。文件摘要按落盘字节计算，清单自身摘要保存在数据库或上层任务记录中，避免自引用。

<a id="dpo-files"></a>

### 5.3 DPO 文件格式与读写示例

**一条偏好 = 同一句提示词 + 一张胜图（chosen）+ 一张负图（rejected）。** 标注员从同组候选中选出可比的两张并判定胜负，无法判断时跳过。按本方案，DiffusionStation 负责把评审结果导出为 `pairs.jsonl`，训练器按里面的编号找到两张图各自的特征。训练结束后，推理端加载一份 `.safetensors` 格式的 Policy LoRA。

这里约定的是本项目的 `schema_version=1`。DPO 是训练目标，文件字段由数据加载器定义。当前仓库需要按第 7 节增加配对读取逻辑才能用这些文件训练。

#### 从一张评审票到一行训练数据

沿用第 3 节的按弦示例。评审看到 A 是 `cand-03`、B 是 `cand-01`，投了 `a_wins`。导出器先查这个版本的 `export_items.jsonl`，得到两张图在本次导出中的六位编号，再把胜图编号填入 `chosen_id`。第二对是递水，编号较大的图胜出。

| 训练对 | 同一提示词下比较的内容 | chosen 胜图 | rejected 负图 |
|---|---|---|---|
| `p001` 按弦 | 指尖落在琴弦上，手背是否穿过琴颈 | `cand-03 → 000001` | `cand-01 → 000002` |
| `p002` 递水 | 两人的手是否分别握住同一瓶水，瓶身前后有无多指 | `cand-08 → 000004` | `cand-06 → 000003` |

**[打开示例 pairs.jsonl](examples/h3-flow-dpo/pairs.jsonl)**。下面两行就是完整文件。JSONL 每行一个独立 JSON 对象，行间不加逗号，外层不用数组。按 `pair_id` 排序，使用 UTF-8 无 BOM、LF 换行，末行保留换行。第二行省略了可选的评语。

```jsonl
{"pair_id":"p001","group_id":"guitar-01","split":"train","chosen_id":"000001","rejected_id":"000002","prompt_sha256":"89ca6e33b3b5a2800c048bc1722ffc03e7d67397c7b0aaa3bc6ae8fe7bab1fab","reason":"胜图指尖落在弦上，负图手背穿过琴颈。"}
{"pair_id":"p002","group_id":"handoff-01","split":"train","chosen_id":"000004","rejected_id":"000003","prompt_sha256":"ee4767b3f892ffbe733f719337937f57a3621509a5677c17ad82c449d9e93e82"}
```

| 字段 | 类型 | 是否必填 | 含义与校验 |
|---|---|---|---|
| `pair_id` | 字符串 | 是 | 版本内唯一的偏好对编号，用于追溯、采样和恢复 |
| `group_id` | 字符串 | 是 | 生成组编号。两张图须来自同一组，同一版本每组最多一对 |
| `split` | 字符串 | 是 | 训练文件固定为 `"train"`。`val` 和 `test` 只保留在独立评估数据中 |
| `chosen_id` | 六位数字字符串 | 是 | 胜图在该 `dataset_id` 下的 `sample_id`，如 `"000004"` |
| `rejected_id` | 六位数字字符串 | 是 | 负图的 `sample_id`，必须和胜图不同。交换这两个字段会反转监督方向 |
| `prompt_sha256` | 64 位小写十六进制字符串 | 是 | 两侧最终提示词的 UTF-8 字节摘要。训练前分别从两条 CSV 读出原文并重算，必须都匹配 |
| `reason` | 字符串 | 否 | 人工偏好依据，仅供复核。不给文本编码器，也不参与损失计算 |

六个必填字段都使用非空字符串。不要把 `"000001"` 转成数字 `1`，也不要把候选 ID、PNG 路径或缓存文件名填入胜负字段。模型根据两个字段的位置学习方向，无需额外打 0/1 分。`tie`、`both_bad` 和未裁决的票不产生训练行。

#### 提示词和图片存在哪里

两对样本对应 **2 行偏好、4 张原图、4 份单图特征**。原图放入 WebDataset。假设四张 PNG 都在 `shards/shard_000.tar` 内，解包前的成员名如下。

```text
000001.png   000001.txt   000001.json
000002.png   000002.txt   000002.json
000003.png   000003.txt   000003.json
000004.png   000004.txt   000004.json
```

`000001.txt` 与 `000002.txt` 完全相同，内容是第 2 节的按弦提示词。`000003.txt` 与 `000004.txt` 则共用递水提示词。每张图的 `.json` 保存 `id`、`caption`、宽高、扩展名、原图 `sha256` 等单图元数据。图片字节摘要与 `prompt_sha256` 各自校验不同内容。计算提示词摘要时，取解析后的最终文本，保留一次触发词，去掉首尾空白。文件行尾、CSV 的包围引号和 JSON 编码时添加的转义符都不参与计算。以 Python 为例，`hashlib.sha256(final_prompt.encode("utf-8")).hexdigest()` 得到配对行中的值。

预缓存阶段按第 5.4 节生成两份 CSV。以下[分片 0](examples/h3-flow-dpo/metadata_shard_0.csv) 和[分片 1](examples/h3-flow-dpo/metadata_shard_1.csv) 的 `sample_id` 与上面的 `pairs.jsonl` 一一对应。

`metadata_shard_0.csv`

```csv
image,prompt,sample_id
images/000001.png,孤独摇滚，平视近景，一名少女左手按住电吉他的琴弦，指尖与琴弦接触清晰可见。,000001
images/000003.png,孤独摇滚，平视中近景，两名少女交接一瓶水，左侧少女握住瓶身下部，右侧少女伸手接住瓶身上部。,000003
```

`metadata_shard_1.csv`

```csv
image,prompt,sample_id
images/000002.png,孤独摇滚，平视近景，一名少女左手按住电吉他的琴弦，指尖与琴弦接触清晰可见。,000002
images/000004.png,孤独摇滚，平视中近景，两名少女交接一瓶水，左侧少女握住瓶身下部，右侧少女伸手接住瓶身上部。,000004
```

CSV 用标准解析器按字符串读取。含英文逗号、引号或换行的提示词由 CSV 写入器负责转义。归档时逐字节复制预缓存实际生成的 CSV，保留其换行格式，以免校验失败。

**训练器读到 `p002` 时**，先查胜图 `000004`，它在分片 1 的第二条数据行，对应 `shard_1/0/1.pth`。再查负图 `000003`，它在分片 0 的第二条数据行，对应 `shard_0/0/1.pth`。校验两行文本和摘要后，整对交给同一个训练进程。图片编号大小、CSV 行序和分片号都不代表好坏。

这三个示例文件可用于核对格式和映射，未附原图、真实缓存或模型权重。正式任务由系统从冻结版本生成文件。仅有 `pairs.jsonl` 无法还原图片或启动训练。

#### 训练完成后加载哪个文件

| 文件 | 用途 | 推理时需要 |
|---|---|---|
| `pairs.jsonl`、分片 CSV、`.pth` | 训练时找出胜负关系与图文特征 | 否 |
| `init/reference_lora.safetensors` | 冻结的父 SFT 权重，训练与恢复时作为固定对照 | 否 |
| `checkpoints/step_000064.safetensors` | 例示第 64 次更新保存的完整 Policy LoRA。沿用 [H3 保存逻辑](../train-agent/docker/diffsynth/diffsynth_h3_train.py)，保存 BF16 的 A/B 张量和 Rank、Alpha 等元数据 | 选中该步时，用它或其发布转换版，配合同版基模 |
| `resume_states/step_000064/` | 精确恢复用的训练状态目录，含策略主权重、优化器、调度器与随机状态等 | 否 |

选模若第 32 步更好，就发布第 32 步。部署时只挂载所选的完整 Policy LoRA，避免再叠加父 SFT 或 Reference。需要精确续训时保留状态目录和第 7 节的初始化包。

### 5.4 复用双机预缓存与读取规则

现有 [训练控制器](../server/app/controllers/training.py) 的训练缓存键取决于数据集 manifest、模型 revision、ModelProfile、文本编码器精度、分辨率配置、后端和缓存 schema。保留原键以便复用，同时在任务内保存完整 SHA-256。短缓存 ID、文件名和大小不足以证明内容相同。[模型扫描](../server/app/services/local_models.py)允许跳过文件内容哈希，冻结前要补齐实际使用的模型文件摘要。

[数据视图](../train-agent/src/train_agent/plugins/dataset_views.py)对有序样本做轮转分片。设分片数为 S，全局零基序号 i 对应 `shard = i % S`、`row = i // S`。实际读取以**生成该缓存时的全量 CSV**为准。数据集的共享 `views` 目录可能随分片数改变而重写。预编码完成即按 `cache_id` 归档原始 CSV 和摘要。旧缓存没有归档时，按原节点次序与分片数重建 CSV，只有逐文件摘要与原标记一致才能复用。[预缓存恢复](../train-agent/src/train_agent/plugins/backends/precache_runner.py)保留原零基行号。不能使用补跑时只含缺失行的 CSV，不能按文件名字典序配对。

```python
# 索引伪代码。按 init manifest 指定的分片顺序读取，CSV 使用标准解析器处理引号。
lookup = {}
for shard, csv_file in enumerate(verified_full_csvs):
    for row, item in enumerate(read_csv_dicts(csv_file)):  # 不计表头
        sid = item["sample_id"]
        require(sid not in lookup and is_six_digit_id(sid))
        path = cache_root / f"shard_{shard}" / "0" / f"{row}.pth"
        require(trusted_regular_file(path))
        lookup[sid] = (path, sha256_utf8(item["prompt"]))
for pair in train_pairs:
    require(pair.split == "train" and pair.chosen_id != pair.rejected_id)
    c, r = lookup[pair.chosen_id], lookup[pair.rejected_id]
    require(c[1] == r[1] == pair.prompt_sha256)
    yield c[0], r[0]
```

假设示例里的两个 ID 排在图文池前两行，且 S=2，`000001` 落在 `shard_0/0/0.pth`，`000002` 落在 `shard_1/0/0.pth`。任一进程拿到 `p001` 都要读出这两个文件。缓存分片决定保存位置，训练采样器决定哪张卡处理整个 pair。

- 缓存构建后合并两端分片，每台机器都必须能读到任意一对。[Master 缓存校验](../train-agent/src/train_agent/master/precache.py)中的 `.precache.json` 记录缓存键、节点数、镜像与有序 CSV 摘要。将这些值纳入初始化包，并对照合并完成标记 `.verified`、实际文件数和两机内容清单。即使 Worker 没有原始标记文件，也要验证收到的完整清单。具体断点规则见[训练特征缓存设计](../docs/2026-12-15_训练特征缓存进度与断点续跑.md)。
- **启动检查**　遍历所有对，要求每个样本只用一次，512 对应有 1,024 个唯一 ID。检查 CSV 字段 `image,prompt,sample_id`、导出映射、同组图像摘要不同，核对数据集和 cache 对应关系。损坏、越界、路径逃逸或缺文件时两机共同中止，禁止某一 rank 单独跳样。
- **张量检查**　按 `(inputs_shared, inputs_posi, inputs_nega)` 解包，合并前两部分。只读可信缓存，优先以 `weights_only=True` 加载普通张量。`input_latents` 应为 `[1,24,1,H,W]`，组内 shape、dtype、设备一致，数值有限。首版要求 `noise_scale=1`，无参考图 latent 或编辑 token。
- **条件检查**　比对 `prompt_embeds` 形状、`position_ids`、`token_tags`、`image_indices`、`text_indices` 和有效文本长度。沿用原精度与布局，保留位置坐标的 FP64 和整数索引。同文本独立编码允许经验证的数值微差，确认无错配后两图共用一套条件。
- **图像检查**　[H3 配置](../train-agent/src/train_agent/plugins/models/minimax_h3_image.toml)为 VAE 缩放 16、尺寸对齐 32。`1080p_ar` 上限 2,073,600 像素，生成请求 1920 × 1088 已超过该值。记录实际训练桶并抽查缩放后的手指和接触点。若裁切抹掉判据则退回该组，不能把推理尺寸写死为 latent 形状。

首版不缓存 Reference 的损失或预测。训练每次新抽时间档和噪声，用图像 ID 查一次旧损失会改变比较条件。先复用确定不变的图文特征，性能瓶颈实测后再讨论固定噪声表。

<a id="objective"></a>

## 6. 在 DiffSynth-Studio 中实现冻结参考的 Flow-DPO

### 6.1 实验假设和适用范围

当前 [ARM64 镜像](../train-agent/docker/diffsynth/Dockerfile.arm64) 固定 DiffSynth-Studio 提交 `7d490db324a7da7a4d166bdb03fa50d3e4abf7a6`。改动放在仓库的 H3 runner 与 Agent，升级上游时重新检查调度、速度方向、PDD 选头和 PEFT 键名。[模型说明](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)和[固定版本的 H3 管线](https://github.com/modelscope/DiffSynth-Studio/blob/7d490db324a7da7a4d166bdb03fa50d3e4abf7a6/diffsynth/pipelines/minimax_h3_image.py#L468-L522)是采样与预测接口的依据。

[Diffusion-DPO](https://arxiv.org/abs/2311.12908)及其[训练代码](https://github.com/SalesforceAIResearch/DiffusionDPO/blob/main/train.py#L990-L1083)提供了成对比较、共享噪声和固定参考的思路。本方案用 H3 的速度预测误差建立偏好代理目标，符号约定可对照 [Flow-Factory 的成对损失](https://github.com/X-GenGroup/Flow-Factory/blob/52c01ca6d8e2d8c88d2e049c59b8d874981f2bb5/src/flow_factory/trainers/common/dpo_objective.py#L42-L49)。这项适配尚待六步实测。

**关键限制**　对最终图重新做 VAE 编码和加噪，所得状态可能偏离六步生成时真正走过的轨迹。下式不能当作蒸馏生成器的精确对数似然。[少步偏好优化研究](https://arxiv.org/abs/2410.03190)讨论了这类分布差异。锁定 PDD 和六档只能减少变量，是否改善手部取决于重新生成的结果。若训练偏好越来越准而六步图变差，暂停扩量，回到父模型，另立实验评估轨迹方法。

### 6.2 一份基模，两套互斥的 LoRA 参数

每个进程建立一个冻结的 BF16 DiT 和冻结的 PDD，沿用 PEFT 注入。父权重必须是训练原生的、未合并的 checkpoint。核对模型 revision、实际命中的模块、层范围、排除项、Rank 32、Alpha 16、缩放规则、每个 A/B 键与形状。禁止把 ComfyUI 转换后的发布文件直接回灌训练。

- **Policy** 从父权重初始化同名可训练参数，FP32 主参数交给原优化器。新任务逐项检查与父权重相等。恢复时单独加载策略快照。
- **Reference** 从独立保存的父文件读出所有 A/B，按键复制为同设备、同 dtype 的独立张量，禁用梯度。不注册到优化器、DDP 梯度同步或策略导出。额外常驻开销按参数数目乘 4 字节估算。若 BF16 纯 A/B 约 296 MiB，FP32 副本约 592 MiB，实际峰值还包括激活、重算和优化器状态。
- **训练辅助 LoRA** 复用 `FrozenTrainingAdapterController`，参考和策略都使用同一组冻结 hook、强度和命中层。记录匹配与未匹配计数。候选生成、验证和发布关闭。若怀疑其影响，可另开两侧都关闭的对照。

建议把参考做成只读调用器，使用 `torch.func.functional_call` 对解包后的 DiT 临时替代 A/B。以下为接线伪代码，省略键名转换、自动混合精度和错误处理。

```python
base = accelerator.unwrap_model(dit)
policy_ab = trainable_lora_ab_only(base)
parent = read_and_normalize_native_ab(reference_lora_path)
require(set(parent) == set(policy_ab))  # 此前已核对所有可训练项均为预期 A/B
ref_ab = {}
for name, p in policy_ab.items():
    require(parent[name].shape == p.shape)
    ref_ab[name] = parent[name].detach().to(device=p.device, dtype=p.dtype, copy=True)
    require(not ref_ab[name].requires_grad and ref_ab[name].data_ptr() != p.data_ptr())

@torch.no_grad()
def reference_dit(*args, **kwargs):
    return torch.func.functional_call(base, ref_ab, args, kwargs, strict=False)
```

`strict=False` 仅允许未替代的冻结基模继续使用原权重。先校验 A/B 全覆盖。参考的两次前向必须串行完成，再进入带梯度的策略前向。保持 `pipe.dit` 指向经 `accelerator.prepare` 包装的 Policy。不要在梯度检查点重算期间切换适配器、原地写 `.data` 或并发调用共享模块。先用独立加载的父模型输出验证 PEFT、hook 与混合精度一致。若不一致则阻止训练。

### 6.3 六个时间档，一对共享一次随机抽样

启动与每次验证返回后执行 `pipe.scheduler.set_timesteps(6, training=True, distilled=True)`。按[固定调度器](https://github.com/modelscope/DiffSynth-Studio/blob/7d490db324a7da7a4d166bdb03fa50d3e4abf7a6/diffsynth/diffusion/flow_match.py#L439-L450)核对顺序、数值和训练模式。首版 `timestep_weighting=uniform`，关闭 caption dropout，不继承 SFT 的 `pdd_balanced`，也不额外乘 `scheduler.training_weight`。每个训练对均匀抽取 k，传入 `scheduler.timesteps[k:k+1]` 的 FP32 张量。积分终点 σ=0 没有第七个训练头。

| k | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| σ 约值 | 1.000000 | 0.967524 | 0.887549 | 0.750000 | 0.532774 | 0.232009 |
| 传入的 t 约值 | 1000 | 967.524 | 887.549 | 750 | 532.774 | 232.009 |

一对图共用相同的最终文本条件、时间档和一份高斯噪声 ε。Reference 与 Policy 还要复用完全相同的 noisy latent 和 target。图像生成时用不同 seed 产生选择空间，训练时共享 ε 减少比较中的随机差异。不同 pair、不同轮次重新抽样。不要分别调用四次[单图 SFT 损失](https://github.com/modelscope/DiffSynth-Studio/blob/7d490db324a7da7a4d166bdb03fa50d3e4abf7a6/diffsynth/diffusion/loss.py#L5-L33)，它会在内部抽样。

设 c 为 chosen、r 为 rejected，z 为各自 VAE latent。沿用 [add_noise 与 training_target](https://github.com/modelscope/DiffSynth-Studio/blob/7d490db324a7da7a4d166bdb03fa50d3e4abf7a6/diffsynth/diffusion/flow_match.py#L505-L515) 和管线的 `model_fn`。H3 管线已经处理速度符号和 PDD 选头，外面不要再翻转。单图误差按所有 latent 元素以 FP32 取均值。

```text
x_i       = (1 − σ) z_i + σ ε                 i ∈ {c, r}
target_i  = ε − z_i
M(m, i)   = mean((v_m(x_i, t, prompt) − target_i)²)
Δc        = M(policy, c) − M(reference, c)
Δr        = M(policy, r) − M(reference, r)
margin    = Δr − Δc
logit     = (β / 2) × margin
loss      = softplus(−logit) = −log sigmoid(logit)
```

当胜图的误差相对参考下降更多时，margin 为正，损失变小。若 `Δc = −0.001`、`Δr = 0`、`β = 1000`，则 logit 为 0.5，loss 约 0.4741。对调胜负后 logit 为 −0.5，loss 约 0.9741。策略刚复制自参考时 loss 应接近 `ln(2) ≈ 0.6931`，梯度仍可非零。仅让负图误差恶化也能降低损失，所以要同时观察两项误差和出图质量。

### 6.4 单对训练伪代码

```python
def pair_loss(pipe, reference_dit, pair, beta, bin_rng, noise_rng):
    c, r, cond = unpack_and_check_same_condition(pair)
    k = sample_uniform_bin(6, generator=bin_rng)
    t = pipe.scheduler.timesteps[k:k+1].to(c.device, torch.float32)
    eps = torch.randn(c.shape, device=c.device, dtype=c.dtype, generator=noise_rng)
    def prepare(z):
        return (pipe.scheduler.add_noise(z, eps, t),
                pipe.scheduler.training_target(z, eps, t))
    good, bad = prepare(c), prepare(r)

    def mse(model, example, grad_ckpt):
        x, target = example
        v = pipe.model_fn(dit=model, pdd_heads=pipe.pdd_heads, latents=x,
                          timestep=t, use_gradient_checkpointing=grad_ckpt,
                          use_gradient_checkpointing_offload=False, **cond)
        require(v.shape == target.shape)
        return F.mse_loss(v.float(), target.float(), reduction="mean")

    with torch.no_grad():
        ref_c, ref_r = mse(reference_dit, good, False), mse(reference_dit, bad, False)
    pol_c, pol_r = mse(pipe.dit, good, True), mse(pipe.dit, bad, True)
    dc, dr = pol_c - ref_c, pol_r - ref_r
    logit = 0.5 * beta * (dr - dc)
    return F.softplus(-logit), detached_metrics(k, pol_c, pol_r, ref_c, ref_r, logit)
```

每对四次模型前向，两个策略分支合并一次反传，重算产生的额外前向另计。这里 `cond` 仅含第 5 节列出的五个条件张量。两图各自跑单图前向，不能把负图塞进 H3 参考图编辑输入。

双机先验证开启梯度检查点后，同一个 DDP 模型两次前向、一次反传能正确归约。优先测试非重入式重算，检查是否出现同一参数重复触发归约的问题。

若 1080p 双分支激活超预算或双前向与 DDP 不兼容，备用实现先无梯度计算四项得到 `g = stopgrad((β/2) × sigmoid(−logit))`，再逐图重算并分别反传 `+g × M(policy,c)` 和 `−g × M(policy,r)`。重用完全相同的输入、噪声、模型状态和随机性，首臂前向和反向都放在 `no_sync` 中，末臂服从累积同步。这样每对共六次前向，只保留一张图的激活。记录原始偏好损失，切换前逐参数对照梯度和一次更新结果。

<a id="execution"></a>

## 7. 训练任务、双机分发和恢复

### 7.1 配置草案

保留 `task_type=train_dit`，扩展 `training.objective`。旧任务缺省为 `sft`。只有显式选择 `flow_dpo` 才建立配对数据集。新目标要求完整的 `preference` 对象，拒绝未知目标、非正或非有限 β、缺失参考、错误缓存和不支持该目标的镜像。SFT 任务拒绝偏好专用参数，防止误跑。

下面是**拟新增的运行配置片段**，用于说明字段及容器内路径。实际任务还要提供现有 JobSpec 所需的模型、资源、目标节点、验证缓存等字段。占位符由服务端解析为真实 ID 和完整摘要，当前版本不能直接提交。

```json
{
  "task_type": "train_dit",
  "dataset_id": "<train_dataset_id>",
  "train_cache_id": "<train_cache_id>",
  "init_checkpoint_id": "<parent_sft_id>",
  "init_checkpoint_sha256": "<parent_sha256>",
  "lora": {
    "rank": 32,
    "alpha": 16,
    "target_modules": ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"],
    "extra_exclude": ["adaln_proj"]
  },
  "training": {
    "objective": "flow_dpo",
    "dpo_beta": 1000,
    "micro_batch_size": 1,
    "gradient_accumulation_steps": 4,
    "epochs": 1,
    "learning_rate": 0.000001,
    "optimizer": "adamw8bit",
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "lr_scheduler": "cosine",
    "warmup_ratio": 0.05,
    "caption_dropout": 0,
    "timestep_weighting": "uniform",
    "training_adapter_strength": 1.0,
    "save_every_steps": 16,
    "eval_every_steps": 32,
    "seed": 42
  },
  "preference": {
    "schema_version": 1,
    "version_id": "<preference_version_id>",
    "pair_count": 512,
    "pairs_sha256": "<train_pairs_sha256>",
    "dataset_manifest_sha256": "<dataset_manifest_sha256>",
    "reference_checkpoint_id": "<parent_sft_id>",
    "reference_sha256": "<parent_sha256>",
    "init_manifest_sha256": "<init_manifest_sha256>",
    "reference_lora_path": "/workspace/output/init/reference_lora.safetensors",
    "pairs_path": "/workspace/output/init/pairs.jsonl",
    "csv_paths": ["/workspace/output/init/metadata_shard_0.csv", "/workspace/output/init/metadata_shard_1.csv"]
  }
}
```

只在训练目标内部固定均匀六档和零 caption dropout。单独核对实际生效的 `training_adapter_path`，仅填写强度不会加载辅助权重。断言模型与生成配方一致。验证启用第 0 步，6 步、CFG 1.0、1920 × 1088，使用原回归词缓存。

**β 和学习率的校准**　β=1000 仅适用于这里的 mean MSE、β/2 系数和均匀采样试跑。先检查前 8–16 次更新的 logit 分位数、各档样本量、梯度范数与裁剪比例。若大部分样本迅速达到 `|logit| > 5`，确认公式与归约后先单独降低 β 或学习率。若变化接近零，排查参数冻结、低精度相消、参考漂移和数据方向，再比较 1e-6 与 3e-6。不能从初始零差值估算 β。每次修改只动一个变量并登记新任务。

### 7.2 调度和训练循环

1. 服务端冻结 `train_jobs.spec_json` 与偏好任务绑定。下发前校验模型、生成配方、目标层、训练辅助权重、数据版本、清单和缓存。新任务须满足 `init_checkpoint_sha256 == reference_sha256 == 生成父权重摘要`。
2. [Master 编排器](../train-agent/src/train_agent/master/orchestrator.py)扩展 `_stage_init_artifact` 和 `job_init` 同步。将第 5 节初始化文件作为一组，记录文件名、长度、SHA-256、节点和 CSV 顺序、缓存身份、镜像摘要。初始化包先落盘，再计算包清单摘要并固化最终任务配置。不能在已命中的缓存目录临时追加配对表，Worker 可能只按缓存 ID 决定是否拉取。
3. 各 rank 核验初始化包和本地完整缓存，汇总预检结果。任一失败共同退出，报告文件和 pair ID。两机写 `effective_config_rank*.json`，记录实际读取的摘要、目标和训练参数，校验关键值一致。
4. 在 [H3 runner](../train-agent/docker/diffsynth/diffsynth_h3_train.py) 创建 Dataset 时选择 `PairDataset`，一个 item 同时返回两臂。`DataLoader` 每卡微批 1 对，只做一次分布式切分。全局顺序由版本、训练种子和 epoch 决定，所有 rank 从同一排列取不交叠的 pair。使用 Accelerate 分片时不再手工加一层 DistributedSampler。
5. 沿用 `accelerator.prepare`、`accelerator.accumulate(dit)`、裁剪、优化器与调度器。循环在原单图解包前分支，DPO 直接调用 `pair_loss` 与 `accelerator.backward(loss)`。仅同步更新时进行裁剪、优化、调度、清梯度、计步和保存。避免按累积次数重复除法，学习率调度器总步数按 prepare 后的每卡批次数计算。
6. 首版每次更新 `2 卡 × 每卡 1 对 × 累积 4 = 8 对`。512 对每轮 64 次更新，丢弃不足整次更新的尾部并记下数量，禁止补齐时静默重复样本。保存 16、32、48、64 步，回归 0、32、64 步。工程小集只有 4–8 次更新时另设短保存与验证间隔，冒烟测试按单卡或较小累积单独配置。
7. Rank 0 单独验证，其他进程在同步点等待。验证前后保护训练 RNG，临时关闭辅助适配器，结束或异常时恢复训练模式、辅助 hook、六档训练调度与 DDP 包装。两端共同确认成功再继续。按实测最长验证耗时设置通信和进度超时。

### 7.3 恢复语义

| 方式 | Policy 起点 | Reference 起点 | 状态与限制 |
|---|---|---|---|
| 新开 DPO | 父 SFT | 同一父 SFT | 新优化器。六档初始误差等价 |
| `exact_state` | 指定步的完整训练状态 | 任务最初冻结的 SFT | 恢复优化器、调度器、各 rank RNG、epoch、采样顺序和游标。禁止改数据、β、累积、节点布局或参考 |
| `weights_only` | 所选 Policy 原生文件 | 保留最初冻结的 SFT | 建议新建任务，显式更新策略 ID、路径和摘要。重置优化器、学习率和计步，初始 loss 不必接近 ln(2) |
| 以后重选 Reference | 新选父权重 | 同一新父权重 | 作为新实验，重新生成同源候选并冻结新版本，保留旧链路 |

现有 `exact_state` 会跳过普通起步权重装载，需要把“确保参考和清单已就绪”独立放到所有恢复分支之前。`weights_only` 必须一起更新策略 ID、SHA 和来源文件。每次恢复先核对所有不可变摘要，完成验证后再处理超出恢复点的样图、指标和快照，防止误删历史。只在完整优化步保存状态，记录已消费数量而非 DataLoader 预取量。显式用稳定哈希从训练种子、epoch、pair ID 和重复序号派生独立的噪声与时间档随机流，分别初始化第 6 节的 `noise_rng` 与 `bin_rng`，恢复时比对下一批的 ID、k 和 ε 摘要。

### 7.4 指标和产物

| 层级 | 必记指标 | 用途 |
|---|---|---|
| 生成与标注 | 请求/有效/可比/合格数量、各层 q、退回原因、分歧率、秒/图、分钟/合格对 | 估算下一批成本并识别瓶颈 |
| 训练 | 四项 MSE、Δc、Δr、margin、logit 分位数、loss、正 margin 比例、六档计数 | 区分胜图改善、负图恶化、单档偏置和饱和 |
| 资源 | 学习率、更新数、梯度范数、裁剪率、每秒训练对数、每机峰值内存、同步与验证耗时 | 与单卡和 chosen-only SFT 对照 |
| 回归 | 场景成功数和总数、藏手率、风格与画面退化、失败类型、回载一致性 | 决定选模、发布或回退 |

保留现有 `loss/ema_loss/lr/step` 字段，曲线按目标分开展示。跨 rank 汇总和与计数，分位数用合并样本或直方图计算，Rank 0 写入 `preference_metrics.jsonl`。现有指标链会挑选已知字段，首版可先提供下载。面板上线时贯通 [contract_sdk](../train-agent/docker/common/contract_sdk.py)、Master 回调、[Agent 模型](../train-agent/src/train_agent/models.py)、[服务端指标入库](../server/app/models/training.py) 和 [LossChart](../webui/src/training/LossChart.tsx)。精确恢复时按同一生效步截断或标记旧分支记录，避免曲线重复。

<a id="evaluation"></a>

## 8. 验收、选模和发布

### 8.1 分三层验证

| 层次 | 输入与操作 | 通过标准 |
|---|---|---|
| 工程正确性 | 合成张量、四个真实训练对、32–64 对小集 | 六档参考等价、方向正确、梯度与恢复可复现，峰值内存能承受 |
| 离线偏好诊断 | 64 对 val 选超参，定版后 64 对 test 做一次诊断。评估任务单独只读编码，不进入训练 DataLoader | 固定每对每档的噪声，汇总六档平均 margin 后按对统计正、零、负。单列 Δc 与 Δr，避免只看训练胜率 |
| 六步出图主评估 | 原 16 条回归，另按场景预锁开发与盲测两套生成题。每套建议 64 题 × 4 个新 seed | 用实际部署参数重新生成，匿名盲评。开发集选步，盲测只在方案锁定后打开 |

**抽样约束**　主评估提前从未用于训练的场景中抽取，各类 16 题。开发题和盲测题彼此独立，且分别与训练、偏好诊断题、原 16 条回归题去重。选题不依赖父模型是否能生成一对好坏图。预先固定必看部位、动作、四个种子和打分规则，失败图保留。对盲测结果调参后，下一版换新的盲测题。

### 8.2 对照实验

| 组别 | 起点和数据 | 要回答的问题 |
|---|---|---|
| A 父 SFT | 冻结的原始父检查点 | 保持当前模型能达到什么水平 |
| B 正例 SFT | 从 A 继续，只取同版 512 张 chosen，统一时间档和文本设置 | 仅精选正确图继续监督能否获得同样收益 |
| C 冻结参考 DPO | 从 A 继续，512 对，Reference=A | 加入明确负例比较是否有额外收益 |

B 和 C 首轮各 64 次有效更新，尽量对齐优化器、学习率、种子和验证节奏。记录两组实际图像读入数、模型前向次数、墙钟时间和峰值内存。相同更新数下 DPO 消耗更多计算，不能据此断言它的单位算力收益更高。必要时再做等时长对照。裸基模可单独评估动作能力，不混入风格训练对。

每个模型用同一组提示词、同一批种子、相同采样器和尺寸出图。每套生成题测 A/B/C 共 `64 × 4 × 3 = 768` 张，开发与最终各测一套共 1,536 张，另计训练中回归图。多次比较 checkpoint 须另加开销。随机隐藏模型和步数，先独立逐图判分，再盲选同题同种子下的整体偏好。

### 8.3 计分、判定和回滚

- **主指标为目标动作整图通过率**。一图须满足人物归属、所有指定手可判断、解剖合理、动作与接触正确。分母是计划生成的所有目标图。漏人、把手藏起来、严重模糊或目标动作缺失计失败。自然遮挡只要仍能判定可通过。基础设施失败先按同 seed 重试，持续失败单列数量并保留在总分母。
- **辅助指标**包括手部可判率、可判图内解剖通过率、接触错误率、错误类型分布、按弦与递物分项，另报画风保持、人物与乐器结构、非目标场景、构图、色彩和清晰度。原 16 条重点复查远景四人舞台与无触发词对照。小样本逐图记录，避免把偶然改善当成趋势。
- **统计口径**为每题先平均四个 seed，再按题计算 A/B/C 的配对差。报告每类分子、分母和百分点差，按场景分层、以题为单位做配对 bootstrap，给出 95% 区间。四个 seed 不当作四道独立题。结论不清时增加独立场景。
- **首轮建议门槛，待试点确定并在盲测前锁定**。C 相对 A 的整图通过率至少提高 5 个百分点，配对差区间下界高于 0。相对 B 也需看到可重复的增益，若区间跨零则标为“DPO 增益待确认”。画风通过率相对 A 降幅不超过 2 个百分点，藏手率增幅不超过 2 个百分点，按弦和递物均无明确退化。回归集出现新的系统性崩坏时暂停发布。门槛是工程决策线，64 题未必有足够统计把握。
- **失败分流**。若两种训练都退化，先查父权重、训练辅助权重、分辨率和导出缩放。若只有 C 退化，优先查配对方向、参考等价、β、负图误差和蒸馏分布差异。若 B 已满足目标且 C 无可确认增益，保留 B 为候选，暂缓扩量。盲测不通过时线上继续使用原版。

发布时从选定步提取完整 Policy 的 A/B 和 Rank、Alpha 等元数据，保留原生训练文件，再走现有发布格式转换。检查推理格式需要的缩放信息，固定种子回载比对。推理链只启用这一份策略 LoRA，禁止再叠父权重、Reference 或训练辅助权重。保存资产摘要、父版本、数据版本、训练参数、选模记录和回滚目标。回滚只切回上一可用资产，不删除失败实验。

<a id="roadmap"></a>

## 9. 实施顺序与持续更新

### 9.1 改造清单

| 顺序 | 代码入口 | 验收任务 |
|---|---|---|
| P0 固定基线 | [检查点与训练接口](../server/app/controllers/training.py)、[LoRA 资产](../server/app/controllers/loras.py) | 选定并保全一份可读原生父权重。用固定 seed 重现六步基线，录入模型和适配器摘要 |
| P1 候选生成 | [入口](../train-agent/docker/diffsynth/entrypoint.py)、[预编码](../train-agent/docker/diffsynth/val_precache.py)、[后端](../train-agent/src/train_agent/plugins/backends/diffsynth_studio.py)、[编排器](../train-agent/src/train_agent/master/orchestrator.py) | 支持新候选任务、独立目录、调度与回调。试点四类各 16 组，取消重试不覆盖，删除来源训练不丢图 |
| P2 评审与导出 | [任务库](../server/app/models/tasks_db.py)、[导出器](../server/app/services/dataset_export.py)、[训练区导航](../webui/src/training/navigation.ts)、新增偏好控制器和页面 | 对照原图反查至少 10 对，抽检通过。票冲突、改判、漏图、跨集重复、并发删除都有自动化测试 |
| P3 缓存与配对 | [数据视图](../train-agent/src/train_agent/plugins/dataset_views.py)、[预缓存执行器](../train-agent/src/train_agent/plugins/backends/precache_runner.py)、拟新增 `pair_data.py` | 双机分别读出同对同文本和同一组张量。覆盖跨分片配对、断点补行、错误 CSV、被替换文件、仅改方向复用特征 |
| P4 训练与恢复 | [JobSpec](../train-agent/src/train_agent/models.py)、[H3 runner](../train-agent/docker/diffsynth/diffsynth_h3_train.py)、[镜像](../train-agent/docker/diffsynth/Dockerfile.arm64)、拟新增 `h3_pair_loss.py` | 打包新模块，明确镜像能力。旧 SFT 回归，DPO 先单卡再双卡，完整恢复与仅权重重启分别测试 |
| P5 工作台与发布 | [任务请求](../webui/src/training/jobs.ts)、[创建任务](../webui/src/training/CreateJobDialog.tsx)、[指标](../webui/src/training/LossChart.tsx)、[发布](../webui/src/training/PublishDialog.tsx) | 显示真实对数和参考摘要。完成 A/B/C 开发与盲测、策略单文件回载和回退演练 |

[独立验证表设计](../docs/2026-12-16_LoRA独立验证表设计.md)与[单条验证词缓存设计](../docs/2026-12-16_单条验证提示词缓存表设计.md)可作为后续合并入口。首版复用现有验证表和整组缓存，不依赖两个设计稿先上线。双机链路背景见[分布式训练架构与协议设计](双机DGX-Spark_DiffSynth-Studio分布式训练架构与协议设计.md)。

### 9.2 证据和上线前检查

仓库外的 CPU 原型已通过 11 项单元测试。本机双进程 Gloo 测试中，两个进程各累积 2 对得到的平均梯度与串行计算 4 对的结果一致。环境为 Python 3.12、PyTorch 2.13 CPU、小型替代 DiT、合成缓存和固定版本真实调度器。该结果仅覆盖公式方向、参考复制、部分数据检查和简化分布式梯度。本文没有将原型代码接入生产训练链路。

- [ ] 真实 H3 原生权重按六档分别比较初始策略与参考，和单独装载父权重的预测一致。固定输入更新一次，参考输出与 A/B 摘要保持，策略梯度有限且非零。
- [ ] 反向交换胜负时 logit 取反。初始损失接近 ln(2)。单独破坏参考键、Alpha、训练适配器、调度档位和缓存哈希时均明确报错。
- [ ] 单卡 1080p 先测四对的内存与耗时。开启真实 PEFT、混合精度、梯度重算和 Accelerate 后复核普通版与低内存版梯度。
- [ ] 双机 NCCL 验证两次 Policy 前向一次反传、跨机累积、无重复 pair、无死锁。精确恢复与连续运行的下一批 ID、k、噪声、学习率、参考摘要和更新结果在预设容差内一致。
- [ ] 32–64 对训练集能稳定学到偏好方向。512 对实验前冻结开发和盲测规则。对照组完成后再决定是否扩量。
- [ ] 从发布资产回载，只启用一份 Policy，在相同引擎、种子和配置下复核六步输出，记录格式转换前后差异。

### 9.3 试点与实验记录模板

每次追加一行，保留当时的配置、样本数和失败原因。原始评审、图片与权重留在受管系统中，知识库只放可分享的汇总和版本引用。

| 批次 / 配方版本 | 场景 | 计划组 | 有效图 | 可评审组 | 合格对 | q | 复评同向数 / 可判数 | 秒/图 | 主要退回原因 |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| 试点 01（计划） | 四类 | 64 | — | — | — | — | — | — | — |

| 实验 | 父权重 / Reference 摘要 | 偏好版本 / 缓存 | LR / β / 更新步 | 峰值内存 / 耗时 | 六步通过数 / 总数 | 与 A 差值及区间 | 画风 / 藏手 | 结论 |
|---|---|---|---|---|---|---|---|---|
| A 父 SFT | 待选 | — | — | — | — | 基线 | — | 待测 |
| B 正例 SFT | 同 A | 待冻结 | 待定 / — / 64 | — | — | — | — | 待测 |
| C 冻结参考 DPO | 同 A | 待冻结 | 1e-6 / 1000 / 64 | — | — | — | — | 待测 |

### 9.4 变更记录

| 日期 | 版本 | 决策和依据 | 下次要验证的内容 |
|---|---|---|---|
| 2026-12-17 | v0.1 | 采用冻结 Reference LoRA，共享基模，单图缓存与成对清单分开，最终发布完整 Policy | 父检查点选择、四类合格率、真实 H3 参考等价与内存、六步动作通过率 |
| 2026-12-18 | v0.2 | 明确 DPO 配对清单的六个必填字段、可选评语及单图缓存映射，新增两对样例和推理权重说明 | 导出器与配对加载器按同一示例做读写联调 |
