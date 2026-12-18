# 模型训练知识库（Knowledge Base）

本目录用于沉淀围绕本图片标注工作台（`image-auto-labeling`）展开的动画数据标注规范、下游生图模型微调方案、架构参数拆解与硬件算力估算文档。

## 训练实验报告

- [《孤独摇滚》MiniMax H3-Image LoRA 训练实验报告](孤独摇滚_MiniMax-H3-Image_720p与1080p训练实验报告.md) — 记录 720p 基线、1080p 继承精修与全新训练的参数、16 条验证词、远景人物对比方法和逐步实验结果。

## 文档索引

- [LoRA 生图验证与批量标注设计](../docs/pending_task/2026-12-19_LoRA生图验证与批量标注设计.md) — [表结构图](../docs/pending_task/generated_images/eval_schema.svg) · 每项批量生图任务对应一个素材 Group，按提示词 item 查看和标注候选。
- [MiniMax H3-Image LoRA 混合精度训练方案](MiniMax-H3-Image_LoRA混合精度训练方案.md) — 解释 FP32 主权重与 BF16 分支计算的分工，记录[双机 1080p 实测基线](MiniMax-H3-Image_LoRA混合精度训练方案.md#2-实测基线)和[理论提速](MiniMax-H3-Image_LoRA混合精度训练方案.md#3-双机训练能省多少时间)。开发与验收见[混合精度训练待实现需求](../docs/pending_task/2026-12-18_LoRA混合精度训练.md)。
- [分布式训练原理与跨机通信带宽分析](分布式训练原理与跨机通信带宽分析.md) — 双机 DDP、FSDP 与 ZeRO 的通信差异，含 [BF16 与 FP32 分工](分布式训练原理与跨机通信带宽分析.md#precision)、[Batch Size、梯度累积与显存](分布式训练原理与跨机通信带宽分析.md#batch)、[Rank 算例](分布式训练原理与跨机通信带宽分析.md#cases)、[200G 链路预算](分布式训练原理与跨机通信带宽分析.md#bandwidth)、[分片速度估算](分布式训练原理与跨机通信带宽分析.md#speed)及 [NCCL 实测方法](分布式训练原理与跨机通信带宽分析.md#verify)。
  - 保持有效批量 8 时，查看[单机与双机的七种组合](分布式训练原理与跨机通信带宽分析.md#effective-eight)、[1080p 性能与内存](分布式训练原理与跨机通信带宽分析.md#batch-speed)、[训练效果与续训](分布式训练原理与跨机通信带宽分析.md#batch-quality)及[自定义 Batch Size 待实现计划](../docs/pending_task/2026-12-18_单机与双机训练自定义BatchSize.md)。
- [训练数据流架构图](训练数据流与特征缓存/README.md) · [风格 LoRA 数据流说明](训练数据流与特征缓存/风格LoRA数据流说明.md) · [`.pth` 存储结构与图文特征映射](训练数据流与特征缓存/PTH存储结构与图文特征映射.md) · [标注与缓存反查](训练数据流与特征缓存/标注与缓存反查.md)
- [MiniMax H3-Image 六步蒸馏模型的偏好数据与 DPO 训练设计](MiniMax-H3-Image_冻结Reference-LoRA偏好数据与DPO训练设计.md) — 以冻结 Reference LoRA 为起点，说明候选生成、手部盲审、图文缓存复用、双机偏好训练和六步回归验收，附实施清单与实验记录模板。
- [SDXL 与新一代生图模型对比（U-Net、DiT、CLIP 与 Qwen3-VL）](U-Net与DiT_SDXL与新一代生图模型对比.md) — 对照 SD、FLUX.1、Qwen-Image 和 MiniMax H3-Image，说明 CLIP 与 Qwen3-VL 的语义特征、SDXL 双编码器参数量、标注与缓存，以及冻结 U-Net 训练适配器的实验设计。
- [动画截图训练样本评分规范与 Agent 提示词](动画截图训练样本评分规范与Agent提示词.md) — 六维评分、筛选顺序、远景小人物判据、独立评分与复评提示词，以及三张样例的完整 JSON。
- [动画截图二次元风格标注规范与执行 SOP](动画截图二次元风格标注规范与SOP.md) — 面向 Qwen3-VL 文本编码器与本工作台的动画截图标注执行手册，包含清洗标准、六大要素词表、禁用黑名单、多场景正反范例、可直接录入工作台的 6 套提示词模板、批处理 SOP 及 sidecar `.json` 质检导出脚本。
- [MiniMax H3-Image（33.1B）二次元风格 LoRA 训练完整指南](MiniMax-H3-Image_二次元风格LoRA训练指南.md) — 覆盖 LoRA 容量限制数学机制、MiniMax H3-Image 33.1B（50 层 DiT + Qwen3-VL-32B）逐层参数量拆解、双机 NVIDIA GB10（128GB 统一内存）性能与内存估算、6-Step PDD 蒸馏保护及两阶段训练方案。
- [双机 DGX Spark + DiffSynth-Studio 分布式训练架构、通信协议与同步方案设计](双机DGX-Spark_DiffSynth-Studio分布式训练架构与协议设计.md) — 面向 2 × DGX Spark（ConnectX-7 200GbE 直连）的 Master-Worker 同源 `train-agent` 架构规范，涵盖七阶段状态机、三层通信协议、200GbE 三层增量同步（模型硬链接 + 无压缩 WebDataset `.tar` 分片 + 50/50 预缓存合并）、ModelProfile × TrainerBackend 二维可插拔体系、双机 Watchdog 容错、**实机模型布局与 LoRA 资产/中间采样管理表**及完整端到端用户操作顺序流程图。
