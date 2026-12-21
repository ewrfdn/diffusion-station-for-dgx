# 单机与双机训练自定义 Batch Size

**状态　2026-12-22 已接入，待 GPU 实测**　｜　[交付记录、镜像部署与 CPU 验证结果](../2026-12-22_自定义训练批量.md)

H3 普通 LoRA 训练现支持每机 1 或 2 张。下文保留 2026-12-18 的原始需求和实验计划，代码位置及缺口描述以提出时为准。

**用户目标**　在「新建 DiT 训练」中分别设置每机一次处理的图片数 B 与梯度累积步数 K。选择单机或双机后能看见一次更新使用多少张图，并能用相同的有效批量比较显存、速度和训练效果。

[待实现需求目录](README.md) · [七种等效组合](../../knowledge/分布式训练原理与跨机通信带宽分析.md#effective-eight) · [1080p 基线与速度估算](../../knowledge/分布式训练原理与跨机通信带宽分析.md#batch-speed) · [训练效果与续训](../../knowledge/分布式训练原理与跨机通信带宽分析.md#batch-quality)

## 1. 首轮验证什么

保留当前 B=1 的训练行为，优先验证 B=2 的真正双图并行，再按后端、模型和训练镜像的实际能力开放更大的 B。**有效批量 8 是这次的对照条件**，用户仍可设置其他有效批量。N 表示参与数据并行的进程数，当前每机一个进程。

| 场景 | N | B | K | 每机每次更新处理 | 全局有效批量 | 现状 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 双机单图 | 2 | 1 | 4 | 4 张 | 8 张 | 已支持，实测基线 |
| 双机双图 | 2 | 2 | 2 | 4 张 | 8 张 | 首轮目标 |
| 单机单图 | 1 | 1 | 8 | 8 张 | 8 张 | 已支持，需补测速 |
| 单机双图 | 1 | 2 | 4 | 8 张 | 8 张 | 首轮目标 |

首轮沿用 **DDP 或单机、BF16 底座、FP32 LoRA**，复用现有图文缓存。保持分片策略和 LoRA 计算精度不变，以便单独判断组批收益。[LoRA 混合精度训练](2026-12-18_LoRA混合精度训练.md)另做对照。

## 2. 现有代码与缺口

| 位置 | 已有行为 | 下一步 |
| --- | --- | --- |
| [新建表单](../../webui/src/training/CreateJobDialog.tsx#L118) · [表单与任务类型](../../webui/src/training/jobs.ts#L5) | 提交时固定 `micro_batch_size: 1`。新建表单默认双机、K=4 | 把 B 纳入表单状态、校验和请求，展示实时换算 |
| [复制参数](../../webui/src/training/TrainJobsTab.tsx#L81) · [检查点子任务](../../webui/src/training/JobOutputs.tsx#L54) | 复制参数带 K，未带 B。检查点入口只预填部分字段 | 两个入口分别回填、重新核验 B、K 和节点选择 |
| [任务详情](../../webui/src/training/JobParamsDialog.tsx#L94) · [参数提取](../../webui/src/training/jobs.ts#L160) | 已读取 B、K 并计算有效批量 | 共用一处计算逻辑，核对详情、摘要和训练日志 |
| [Server 训练请求](../../server/app/schemas/training.py#L145) · [建任务](../../server/app/controllers/training.py#L730) | `training` 是字典，整段省略时默认 B=1、K=8。解析镜像后将配置写入任务并提交 | 创建数据库记录前校验有效配置，兼容历史请求 |
| [Agent 参数](../../train-agent/src/train_agent/models.py#L130) · [后端校验](../../train-agent/src/train_agent/plugins/backends/diffsynth_studio.py#L77) | 参数模型允许 B=1–32、K=1–256，已有传递路径。后端未校验 H3 多图支持 | 区分字段合法范围和已验证的组批能力，防止绕过 UI |
| [数据加载](../../train-agent/docker/diffsynth/diffsynth_h3_train.py#L895) · [训练循环](../../train-agent/docker/diffsynth/diffsynth_h3_train.py#L1009) | B>1 时返回样本列表，后续仍按单条三元组或字典解析 | 改造组批、位置索引、损失、逐图随机条件与恢复 |

## 3. UI 与接口

### 新建训练的交互示例

```text
训练节点             双机 DDP（2 台）
每机 Batch Size      [ 2 ] 张     梯度累积步数  [ 2 ] 次
全局有效批量         每机 2 张 × 2 台 × 累积 2 次 = 8 张 / 更新
预计更新次数         每轮 1,151 步，3 轮共 3,453 步
```

- [ ] 每机 Batch Size 默认 1。说明增大 B 通常增加激活峰值，增大 K 主要增加一次更新前的计算次数。保存和验证间隔继续按优化器更新计数。补齐[中英文文案](../../webui/src/i18n.ts#L1079)。
- [ ] B、K、目标节点或训练缓存变化时刷新计算。按实际提交的节点列表计 N。例：双机 B=2、K=2 改为单机后显示 4 张，提示 K=4 可保持 8 张，由用户决定是否采用。不要静默改学习率、K 或节点。
- [ ] 无法取得准确样本数或分桶计划时标明预估依据。开训后以实际计划为准，明确每轮使用和舍弃的样本数。空值、非整数、越界或不支持的组合应提示原因和可选值。
- [ ] 复制任务和从检查点建子任务时带出原配置。切换模型、镜像或可用节点后重新校验。历史任务缺 B 时按 1 解释，已有任务保持原参数。

### 参数传递与能力校验

沿用现有请求字段。以下为双机 B=2、K=2 的请求片段，其余训练参数仍按表单传递。

```json
{
  "target_nodes": ["spark-0", "spark-1"],
  "training": {
    "micro_batch_size": 2,
    "gradient_accumulation_steps": 2
  }
}
```

- [ ] 以最终解析的模型、后端、镜像摘要为准，声明并返回已验证的 B 取值。建议复用[后端能力发现](../../train-agent/src/train_agent/plugins/backend_base.py#L111)和 [options_schema](../../train-agent/src/train_agent/plugins/backends/diffsynth_studio.py#L397)，同步更新 [WebUI 类型](../../webui/src/training/types.ts#L35)与 [Server 离线回退](../../server/app/services/train_agent_client.py#L59)。旧镜像或能力未知时仅展示 B=1。
- [ ] UI、Server 和 Agent 校验正整数及支持范围。Server 在入库前校验，Agent 在[提交训练任务](../../train-agent/src/train_agent/master/orchestrator.py#L768)时复核。旧镜像请求 B=2 应提前拒绝，说明限制，不能静默退回 1 或启动后再报形状错误。
- [ ] 从任务 `spec`、各节点 `run_spec_rank<N>.json`、`effective_config_rank<N>.json` 到训练日志核对 B、K、N 以及实际有效批量。全局有效批量由三者推导，避免再维护一份可独立修改的值。

## 4. 训练后端实施顺序

### P0　先用两张图证明计算正确

[镜像固定的上游版本](../../train-agent/docker/diffsynth/Dockerfile.arm64#L12)有三处单图假设。[DiT 前向](https://github.com/modelscope/DiffSynth-Studio/blob/7d490db324a7da7a4d166bdb03fa50d3e4abf7a6/diffsynth/models/minimax_h3_image_dit.py#L246-L249)要求 `position_ids` 为 `[1, S, 3]`，[H3 管线](https://github.com/modelscope/DiffSynth-Studio/blob/7d490db324a7da7a4d166bdb03fa50d3e4abf7a6/diffsynth/pipelines/minimax_h3_image.py#L444-L475)取首个时间步并选择一个 PDD 头，[FlowMatchSFTLoss](https://github.com/modelscope/DiffSynth-Studio/blob/7d490db324a7da7a4d166bdb03fa50d3e4abf7a6/diffsynth/diffusion/loss.py#L4-L31)一次只抽一个时间步。直接对两条缓存做 `stack` 无法解决这些约束。

- [ ] 先用两条不同长度的图文缓存构造最小用例。验证原图、文本、索引和位置编码一一对应。组批时可按相近尺寸分桶，再采用带掩码的批量张量或按样本隔离的变长注意力。两张图不能读到对方的文本或图像 token。
- [ ] 逐图生成噪声、时间步和 Caption Dropout。独立重建替换空描述后的索引、RoPE 与图文位置，按图选择 PDD 输出头和时间步权重。用一张丢弃描述、一张保留描述，以及不同 PDD 头的样例覆盖边界。
- [ ] 先对每张图的有效元素计算平均损失，排除补齐位置，乘该图的时间步权重，再对 B 张图等权平均。沿用 Accelerate 的 K 次累积与 DDP 归约，避免重复除以 K 或 N。每次更新只做一次梯度裁剪、优化器更新、调度和清零。
- [ ] 测试时固定样本、随机条件和初始权重。逐图串行结果可用作正确性基准。检查一次前向是否确实同时处理两个样本，避免把两次单图前向包装成一次批量调用。

### P1　把组批接入完整训练

- [ ] 沿用现有 `.pth` 缓存和 [CachedFeatureDataset](../../train-agent/docker/diffsynth/diffsynth_h3_train.py#L52)。建立可复现的跨进程组批计划，协调分桶和 Accelerate 分发，防止二次切分、重复填样或某个进程少跑一轮归约。
- [ ] 按[每轮完整累积窗口](../../train-agent/docker/diffsynth/diffsynth_h3_train.py#L404)核算步数。9,210 张、有效批量 8 时，每轮预期使用 9,208 张，舍弃 2 张。分桶不能静默放大丢弃量。另测不足一窗的小数据集，并明确实际有效批量。
- [ ] 以实际处理的图片数计算吞吐，核对 loss、EMA、预热、保存、验证与末步。验证单机和双机、冻结 Training Adapter 开关、激活检查点及 FP32 主权重恢复。保留原有 B=1 的结果与导出格式。
- [ ] [原地续训](../../train-agent/src/train_agent/master/orchestrator.py#L835)复用原配置。快照中保留可复现的分桶顺序、游标和随机状态。加载前核对节点数、B、K 与批次计划。改变组合时用检查点新建子任务，避免将旧的 `micro_batch_in_epoch` 直接套用到新划分。
- [ ] 更新[训练镜像构建清单](../../train-agent/docker/diffsynth/Dockerfile.arm64#L46)，包含新增模块。两端核对镜像摘要和能力。通过 P0 与端到端验证后再在 UI 中开放对应 B 值。

## 5. 验收与实机实验

| 验收项 | 通过条件 |
| --- | --- |
| 表单与接口 | 单双机切换、复制、子任务、旧任务回显均正确。拒绝 0、小数、越界值与未支持配置。UI、API、日志中 B/K/N 一致 |
| 数据与数值 | 对同一批 8 张图固定随机条件，对照逐图损失、同步后裁剪前的梯度和一次更新后的 LoRA 参数。以同精度单图重复运行的误差为参照，记录容差与最大偏差 |
| 样本隔离 | 只改变第二张的图像、描述或时间步，固定第一张的输入与随机条件，第一张的预测和损失保持在容差内 |
| 步数与恢复 | 同一 9,210 张输入每轮 1,151 步，3 轮 3,453 步。中断恢复后下一批 ID、学习率和计步与连续运行一致。双机无重复同步或死锁 |
| 训练效果 | 相同起点、学习率、有效批量和验证种子，按相同更新步比较损失及固定验证图，检查远景人物细节、风格迁移和蒸馏退化 |
| 性能与容量 | 记录每机峰值、吞吐、P50/P95、样本覆盖与异常。能跑通和是否提速分开记录，B=2 不预设最低提速 |

建议在 [Server 集成测试](../../server/tests/test_training_integration.py)与 [Agent 测试](../../train-agent/tests/test_train_agent.py)增加上述用例。WebUI 运行 `npm run typecheck`、`npm run lint` 和 `npm run build`，再检查中英文表单和参数回显。

### 实验记录表

用同一 1080p 缓存、Rank 32、Alpha 16、学习率 `3e-5`，保持精度、适配器、重算和验证计划一致。建议预热 20 步后取连续 100 个稳定步。另测最大图像桶与长文本组合，训练和验证分别记录峰值。保留任务 ID、实际镜像摘要、两机容器内存上限及峰值、GPU 张量峰值和系统可用内存。历史面板快照仅作参考。

| 节点数 × B × K | 任务与镜像 | P50 / P95（秒） | 吞吐（张/秒） | 主 / 从峰值（GiB） | 效果与结论 |
| --- | --- | --- | --- | --- | --- |
| 2 × 1 × 4 | 新镜像基线待测 | — | — | — | 对照[历史实测](../../knowledge/MiniMax-H3-Image_LoRA混合精度训练方案.md#2-实测基线) |
| 2 × 2 × 2 | 待测 | — | — | — | 待验证 |
| 1 × 1 × 8 | 待测 | — | — | — / 不适用 | 待验证 |
| 1 × 2 × 4 | 待测 | — | — | — / 不适用 | 待验证 |

按同一节点数比较 B=1 与 B=2。若显存不足、速度下降或出现样本串扰，记录失败条件并保留 B=1 路径。B=4 与 B=8 待容量和效果验证后再决定是否对相应配置开放。
