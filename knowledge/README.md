# 模型训练知识库（Knowledge Base）

本目录用于沉淀围绕本图片标注工作台（`image-auto-labeling`）展开的动画数据标注规范、下游生图模型微调方案、架构参数拆解与硬件算力估算文档。

## 文档索引

- [动画截图二次元风格标注规范与执行 SOP](动画截图二次元风格标注规范与SOP.md) — 面向 Qwen3-VL 文本编码器与本工作台的动画截图标注执行手册，包含清洗标准、六大要素词表、禁用黑名单、多场景正反范例、可直接录入工作台的 6 套提示词模板、批处理 SOP 及 sidecar `.json` 质检导出脚本。
- [MiniMax H3-Image（33.1B）二次元风格 LoRA 训练完整指南](MiniMax-H3-Image_二次元风格LoRA训练指南.md) — 覆盖 LoRA 容量限制数学机制、MiniMax H3-Image 33.1B（50 层 DiT + Qwen3-VL-32B）逐层参数量拆解、双机 NVIDIA GB10（128GB 统一内存）性能与内存估算、6-Step PDD 蒸馏保护及两阶段训练方案。
- [双机 DGX Spark + DiffSynth-Studio 分布式训练架构、通信协议与同步方案设计](双机DGX-Spark_DiffSynth-Studio分布式训练架构与协议设计.md) — 面向 2 × DGX Spark（ConnectX-7 200GbE 直连）的 Master-Worker 同源 `train-agent` 架构规范，涵盖七阶段状态机、三层通信协议、200GbE 三层增量同步（模型硬链接 + 无压缩 WebDataset `.tar` 分片 + 50/50 预缓存合并）、ModelProfile × TrainerBackend 二维可插拔体系、双机 Watchdog 容错、**实机模型布局与 LoRA 资产/中间采样管理表**及完整端到端用户操作顺序流程图。
