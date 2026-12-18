# 训练数据流架构图

## 风格 LoRA

[流程与续跑说明](风格LoRA数据流说明.md) · [`.pth` 存储结构与图文特征映射](PTH存储结构与图文特征映射.md) · [标注与缓存反查](标注与缓存反查.md) · [双机训练时交换哪些张量](../分布式训练原理与跨机通信带宽分析.md#parallel)

```mermaid
flowchart TD
    A["原图 + SQLite 标注"] -->|服务端导出| B["宿主机 · shards/*.tar"]
    B -->|扫描文件头与标注| C["宿主机代理<br/>核对分片顺序、摘要与缓存"]
    B -->|只读挂载| D["预缓存容器<br/>校验分片，按需提取图片"]
    C -->|分片计划与已完成记录号| D
    D --> E["容器 /tmp<br/>images/ + pending.csv"]
    E --> F["VAE 编码图片"]
    E --> G["Qwen3-VL 编码标注"]
    F -->|input_latents| H["每个图文样本一个 .pth"]
    G -->|prompt_embeds| H
    H -->|写入挂载目录| I["宿主机缓存<br/>双机通过 rsync 合并分片"]
    C -->|复用校验通过的 .pth| I
    I -->|挂载完整缓存| J["正式训练容器<br/>DiT + LoRA"]
    J -->|写入挂载目录| K["宿主机任务目录<br/>LoRA 权重、检查点与日志"]
    classDef host fill:#1E3B56,stroke:#8FC7FF,color:#EFF5FC
    classDef compute fill:#30284A,stroke:#CCB4FF,color:#F2ECFF
    classDef cache fill:#123B37,stroke:#69E2C4,color:#DAFFF6
    classDef output fill:#40301E,stroke:#FFCB82,color:#FFF0DA
    class A,B,C host
    class D,E,F,G,J compute
    class H,I cache
    class K output
```

![预缓存与断点续跑。跳过校验通过的样本，容器只提取待补图片，将 VAE 和文本特征写回同一个 .pth 文件。](lora/precache.svg)

![正式训练。容器挂载联合特征缓存和基座模型，更新 LoRA 并写回任务目录，全程无需挂载原始数据集。](lora/train.svg)

![单个 .pth 的 ZIP64 结构。data.pkl 通过存储键关联 VAE 图像潜变量、图文位置与 Qwen3-VL 文本向量的底层字节。](lora/sample.svg)

<!-- 后续 DPO 偏好训练使用独立的二级标题、说明页和 dpo/ 图目录。 -->
