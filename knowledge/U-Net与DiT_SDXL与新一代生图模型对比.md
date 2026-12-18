# SDXL 与新一代生图模型对比（U-Net、DiT、CLIP 与 Qwen3-VL）

> 整理于 2026-12-17 · 面向图片打标、LoRA 训练和文生图模型选型。文中的 SDXL 指 Base 1.0。末节的 Qwen3-VL 适配方案尚未在本项目中训练或验证。

**SDXL 的 U-Net 和新一代文生图 DiT 都接收文本嵌入（embedding）。** 这些向量把提示词的信息传给生成模型。以「左边的红发女孩把白帽子递给右边的蓝发女孩」为例，可以把生成过程拆成三个问题。

| 问题 | 负责的组件 | 在例子中要解决什么 |
| --- | --- | --- |
| 编码后保留了哪些信息？ | 文本编码器，如 CLIP、T5、Qwen3-VL | 区分两个角色、发色、左右位置和动作方向 |
| 文字如何影响画面？ | 交叉注意力、联合注意力等条件注入机制 | 把「红发」关联到相应人物，把「白色」关联到帽子 |
| 怎样逐步生成画面？ | U-Net 或 DiT 与采样器 | 在多步更新中形成构图、人物姿态和手与帽子的接触细节 |

[模型速查](#模型速查) · [生成主干](#生成主干) · [同一句话的两种编码](#同一句话的两种编码) · [SDXL 的文本条件](#sdxl-的文本条件) · [标注与缓存](#标注与缓存) · [冻结主干的适配实验](#冻结主干的适配实验)

## 模型速查

U-Net 以逐级缩小、再逐级放大的 U 形结构得名。DiT 是扩散 Transformer（Diffusion Transformer），MMDiT 是它的多模态变体。表中的「文本塔」指图文模型中负责处理文字的部分。

| 模型 | 生成主干 | 文本编码器 | 文字怎样参与生图 |
| --- | --- | --- | --- |
| [SD 1.x](https://huggingface.co/docs/diffusers/en/api/pipelines/stable_diffusion/text2img) | U-Net | CLIP ViT-L/14 文本塔 | 逐 token 特征进入交叉注意力，宽度 768 |
| [SD 2.x](https://huggingface.co/sd2-community/stable-diffusion-2-1/blob/main/text_encoder/config.json) | U-Net | OpenCLIP ViT-H/14 文本塔 | 逐 token 特征宽度 1024 |
| [SDXL Base](https://arxiv.org/abs/2307.01952) | U-Net | CLIP-L + OpenCLIP-bigG | 拼接两路逐 token 特征，另有一条全局文本条件 |
| [SD 3 Medium](https://huggingface.co/docs/diffusers/en/api/pipelines/stable_diffusion/stable_diffusion_3) | MMDiT | CLIP-L + OpenCLIP-bigG + T5-XXL 编码器 | 图像和文字各有参数，联合注意力让两者交换信息 |
| [FLUX.1-dev](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/flux/pipeline_flux.py) | 双流与单流 Transformer | CLIP-L + T5-XXL 编码器 | CLIP 提供全局向量，T5 提供逐 token 特征 |
| [Qwen-Image](https://huggingface.co/docs/diffusers/en/api/pipelines/qwenimage) | MMDiT | Qwen2.5-VL-7B-Instruct | 取多模态语言模型的隐藏状态作为文本条件 |
| [MiniMax H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) | 33.1B 单流 DiT | H3 的 Qwen3-VL 文本编码器 | 取文本编码器第 50 层特征，与图像 token 编入同一序列 |

**主干和编码器可以分别选型。** FLUX.1 仍用 CLIP，SDXL 也有 Transformer 层。模型训练好后，主干已经学会使用特定编码器的输出，替换编码器需要另行适配。

## 生成主干

在潜空间文生图中，变分自编码器（VAE）负责在像素图和较小的图像特征张量（latent）之间转换。推理时通常从随机噪声开始，生成主干每一步读取当前 latent、时间步和文本条件，采样器根据预测结果更新 latent。

```text
提示词 → 分词 → 文本编码器 → 文本条件
                                ↓
随机噪声 → 当前 latent → U-Net 或 DiT ← 时间步
               ↑              ↓
               └── 采样器更新 ─┘
完成迭代 → 最终 latent → VAE 解码 → 图片
```

| 维度 | SDXL 的 U-Net | 典型 DiT |
| --- | --- | --- |
| 图像如何表示 | 多个分辨率的二维特征图 | 把 latent 切块，每块投影成一个图像 token，并提供位置信息 |
| 空间信息如何交换 | 卷积处理邻域，逐级下采样扩大感受野，注意力连接远处位置 | 在使用全局自注意力的层里，任意两块可以直接交换信息 |
| 细节怎样传递 | 上采样时通过跳跃连接复用同尺度特征 | Transformer 逐层更新 token，输出映射回空间网格 |
| 文字怎样进入 | 交叉注意力通常由图像提供查询 Q、文本提供键 K 和值 V | 可用交叉注意力，也可像 MMDiT 一样让图文 token 双向交互 |
| 分辨率提高的代价 | 高分辨率特征图和部分注意力层的计算量增加 | 标准全局注意力的计算量随序列长度近似平方增长 |

这里的图像 token 和文字 token 要分开计数。以本项目的 **H3-Image 1280 × 704** 为例，VAE 每边压缩 16 倍，得到宽高为 `80 × 44` 的 latent 网格。DiT 再按 `2 × 2` 分块，得到 `40 × 22 = 880` 个目标图像 token。文本和参考图会另占序列位置。详见 [H3 模型卡](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) 和 [项目分辨率配置](../train-agent/src/train_agent/plugins/models/minimax_h3_image.toml)。

架构、训练目标和采样方法是三个不同选择。SDXL Base [预测噪声 ε](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/raw/main/scheduler/scheduler_config.json)，SD 3 使用 Rectified Flow 训练模型预测速度场。DiT 可以一次预测整张图像各位置的更新量，图像 token 不需要像语言模型生成文字那样逐个输出。

原理可对照 [U-Net 的多尺度与跳跃连接](https://arxiv.org/abs/1505.04597)、[潜扩散的文本交叉注意力](https://arxiv.org/abs/2112.10752)、[原始 DiT 的图像分块](https://arxiv.org/abs/2212.09748) 和 [SD 3 的多模态联合注意力](https://arxiv.org/abs/2403.03206)。

## 同一句话的两种编码

拿一对只交换动作方向的提示词做测试。

> A. 左边的红发女孩把白帽子递给右边的蓝发女孩。
>
> B. 右边的蓝发女孩把白帽子递给左边的红发女孩。

两句都有两个女孩、一顶白帽子，发色和位置也相同。模型即使把这些元素全部画对，仍可能画反递帽子的方向。要检验模型能否区分 A 和 B，可以固定种子，比较生成图里谁在递帽子、谁在接帽子。

| 维度 | CLIP | Qwen3-VL |
| --- | --- | --- |
| 训练信号 | 区分匹配和不匹配的图文对，拉近匹配图文的全局表示 | 依据上下文预测后续 token，结合图文训练和指令微调 |
| 输入怎样处理 | 图像塔和文本塔分别编码，匹配时比较投影后的向量 | 语言模型接收文本 token，有图像时还可接收视觉特征 |
| 当作提示词编码器 | SD 系列主要取文本塔的逐 token 隐藏状态，SDXL 还取全局向量 | 生图管线可直接读取指定层的隐藏状态，纯文本时无需先生成一段回答 |
| 对 A、B 的启示 | 有上下文和词序信息，但图文匹配任务可能仅靠主体、颜色就能排除大量错误候选 | 语言训练有助于区分谁发起动作、动作指向谁，生成主干仍须学会按这些差异作画 |
| 适合的标注任务 | 为候选标签排序、按文本检索图片、筛选相似图 | 按指令写描述、回答「谁把帽子递给谁」、输出结构化字段 |

广义上 CLIP 也属于视觉语言模型（VLM）。它的对比学习目标直接约束图文匹配时的**全局向量**。SDXL 送入交叉注意力的**逐 token 特征**来自中间层，两者用途不同。相关研究见 [CLIP 论文](https://arxiv.org/abs/2103.00020)、[属性、关系与词序评测 ARO](https://arxiv.org/abs/2210.01936) 和 [Qwen3-VL 技术报告](https://arxiv.org/html/2511.21631v1)。

### Embedding 和 hidden state 的关系

```text
文本 → Tokenizer → 整数 ID → 词嵌入表 → 初始向量
     → 多层 Transformer → 各层隐藏状态 → 选层、拼接或投影 → 生图条件
```

生图管线常把选出的文本条件叫作 `prompt_embeds`。它可以包含一整串编码了上下文的向量，每个位置对应一个 token，一个词也可能被拆成多个 token。即使两种编码器都输出 `[B, L, D]`，还要考虑以下差别。

- **序列长度 L** 取决于分词、特殊符号、模板、截断和补齐。两个分词器的第 10 个位置可能对应不同的词。
- **特征宽度 D** 取决于模型和取层方式。以 [Qwen3-VL-8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/raw/main/config.json) 为例，语言模型有 36 层，宽度 4096。这个例子与 H3 使用的编码器规格不同。
- **向量含义** 由权重和训练任务共同决定。宽度改成 2048 只满足了矩阵乘法的尺寸要求，仍需让 SDXL 能利用新的特征。两个模型原始隐藏状态的余弦相似度也不能直接衡量谁更理解提示词。

## SDXL 的文本条件

`B` 为批大小。下面按 Diffusers 默认单段提示词、无额外 `clip_skip`、未合并正负条件批次计算。

```text
CLIP-L        倒数第二层 [B, 77,  768] ─┐
                                        ├─ 拼接 → [B, 77, 2048]
OpenCLIP-bigG 倒数第二层 [B, 77, 1280] ─┘              ↓
                                                 U-Net 交叉注意力

OpenCLIP-bigG 全局投影 [B, 1280] → 与原图尺寸、裁剪位置、目标尺寸等
                                   条件一起编码，加入时间步嵌入
```

- `prompt_embeds` 保留 77 个位置，传给 U-Net 的 `encoder_hidden_states`。77 包含特殊符号和填充，两个编码器沿特征维拼接后长度仍是 77。
- `pooled_prompt_embeds` 由第二个文本编码器提供，经 `added_cond_kwargs["text_embeds"]` 传入。`time_ids` 携带尺寸与裁剪信息，和扩散时间步 `t` 分开传入。

实现可对照 [SDXL 的 encode_prompt](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl.py) 与 [U-Net 的 get_aug_embed](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/unets/unet_2d_condition.py)。

### 早期 SD 文本编码器有多大

下表按链接中 Diffusers 实际加载的文本塔计算，含词表、位置嵌入和实际存在的文本投影层。视觉塔、U-Net、VAE 和训练开销另计。参数量描述模型权重，输出宽度描述每个位置的特征数。

| 模型与配置 | 文本塔 | 加载层数 | 隐藏宽度 | 参数量 | 仅 FP16 权重 |
| --- | --- | ---: | ---: | ---: | ---: |
| [SD 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/raw/main/text_encoder/config.json) | CLIP-L | 12 | 768 | 123,060,480 | 246 MB |
| [SD 2.1](https://huggingface.co/sd2-community/stable-diffusion-2-1/blob/main/text_encoder/config.json) | OpenCLIP-H | 23 | 1024 | 340,387,840 | 681 MB |
| [SDXL 编码器 1](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/text_encoder/config.json) | CLIP-L | 12 | 768 | 123,060,480 | 246 MB |
| [SDXL 编码器 2](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/raw/main/text_encoder_2/config.json) | OpenCLIP-bigG | 32 | 1280 | 694,659,840 | 1,389 MB |
| **SDXL Base 合计** | **双编码器** | — | **拼接后 2048** | **817,720,320** | **1,635 MB** |

可用 `(49408 + 77 + 2) × d + n × (12d² + 13d) + P` 复算这几份配置。`d` 为隐藏宽度，`n` 为实际加载层数，只有表中 SDXL 编码器 2 含 `P = 1280²` 的额外投影，其他行 `P = 0`。权重按每参数 2 字节、每 MB 一百万字节估算。SD 2.1 此处按配置中的 23 层计，SDXL 虽取倒数第二层，仍加载表中列出的完整文本塔。

## 标注与缓存

**用 Qwen3-VL 写训练描述**时，交给下游的是文字。训练 SDXL 时，两个 CLIP 文本编码器会重新编码这些文字。**用 Qwen3-VL 做模型内部编码器**时，生成主干接收特定层的张量。前者可以换打标工具，后者受模型接口和训练方式约束。

| 用途 | 同一画面的标注示例 | 能检查什么 |
| --- | --- | --- |
| 检索或已有标签体系 | `2girls, red hair, blue hair, white hat` | 人物数量和物件是否出现 |
| 关系明确的自然语言 | 左边的红发女孩把白帽子递给右边的蓝发女孩。 | 左右、属性归属、谁递给谁 |
| 动作方向无法从单帧确认 | 左边的红发女孩和右边的蓝发女孩各握住白帽子的一侧。 | 只保留看得见的接触关系，避免补造动作 |

选择标签或自然语言时，先检查底模常用的训练描述、用户实际写的提示词和分词后的截断情况。动漫 SDXL 微调模型可能很熟悉标签，其他 SDXL 模型也能使用自然语言。训练风格 LoRA 时，可用相同图片分别试短标签和关系描述，保持训练步数与验证词一致。详见[动画截图标注 SOP](动画截图二次元风格标注规范与SOP.md)。

本仓库的 [H3 模型配置](../train-agent/src/train_agent/plugins/models/minimax_h3_image.toml) 指定 `qwen3_vl_32b` 和 `text_encoder_hidden_layer = 50`。这里的 50 指选取文本编码器的第 50 层。H3-Image 的 DiT 也有 50 层，两者分别属于不同的网络。[验证词预编码脚本](../train-agent/docker/diffsynth/val_precache.py) 以 `vision_images=None` 编码纯文本，同时保存 BF16 的 `prompt_embeds` 与 `text_token_tags`。这份缓存不能直接送入 SDXL。更换编码器权重、提示词模板、取层或分词配置后，应重新生成受影响的缓存。

## 冻结主干的适配实验

### 论文已经验证了什么

[ELLA 论文第 5 节、表 4](https://arxiv.org/html/2403.05135v1#S5) 冻结 T5-XL 编码器、U-Net 和 VAE，只训练能根据去噪时间步调整文本条件的适配器。作者在 SDXL 上使用约 **4.7 亿** 个可训练参数，先用 3,400 万图文对训练，再用 10 万张高分辨率样本精修。以下是作者报告的 DPG-Bench 分数。

| 项目 | SDXL | ELLA SDXL | 分差 |
| --- | ---: | ---: | ---: |
| 综合 | 74.65 | 80.23 | +5.58 |
| 实体 | 82.43 | 85.34 | +2.91 |
| 属性 | 80.91 | 86.67 | +5.76 |
| 关系 | 86.76 | 86.16 | −0.60 |

因此，**冻结主干也有机会提高整体提示词遵循度，具体能力要分项验证**。论文表 6 的另一组实验使用 TinyLlama，MLP、单层注意力重采样器和六层带时间步的重采样器分别得到 62.55、66.39、72.91 分。结构和参数量都变了，这些数字不能直接推算 Qwen3-VL 接入 SDXL 的收益。

### 只训练一个线性层能做什么

以 Qwen3-VL-8B 为例，带偏置的 `Linear(4096, 2048)` 有 `4096 × 2048 + 2048 = 8,390,656` 个参数。它逐位置变换通道，输入 `[B, L, 4096]` 后输出 `[B, L, 2048]`。它能利用 Qwen 已经编码的上下文，但不会把 L 个位置自动重组为 77 个，也不会生成 SDXL 所需的 1280 维 pooled 条件。

77 是标准 CLIP 管线的单段长度。直接替换交叉注意力的上下文可以尝试其他长度，需要处理有效位置、补齐和正负分支的批次对齐。若要和原始 CLIP 序列逐位置相加，两个张量必须先对齐。

| 训练目标 | 怎么做 | 结果能说明什么 |
| --- | --- | --- |
| 拟合 CLIP | 仅用文本，先对齐序列，再最小化预测特征和原 CLIP 特征的误差 | 适合检查接口或做初始化。若两条文本条件都被完美复现，固定噪声与采样过程时，U-Net 接收的信息也完全相同 |
| 优化生图效果 | 使用图文对，由冻结的 SDXL 预测噪声，让预测误差经过 U-Net 回传到适配器 | 允许适配器找出对成图有用的条件。还需用未见过的提示词验证提示词遵循度 |

### 建议的最小对照实验

三个实验组都冻结 SDXL、VAE 与用到的文本编码器，保留原始 bigG 的全局向量与尺寸条件。B、C 组只训练交叉注意力前的适配器。

| 组别 | 交叉注意力输入 | 目的 |
| --- | --- | --- |
| A · 原始 SDXL | 原有 `[B, 77, 2048]` | 记录画质与提示词遵循基线 |
| B · 单层投影 | Qwen 逐 token 特征经过一个线性层，替换原有序列 | 测试最小投影是否足够，显式处理序列长度与填充 |
| C · 残差适配 | 用 77 个 CLIP 位置作查询，从 Qwen 序列提取增量，令 `C = C_clip + α × ΔC` | 保留原有条件，测试额外语义能否改善成图 |

C 组可以把适配器末层权重和偏置初始化为零，训练时固定 `α = 1`。初始输出与 A 组一致，推理时设 `α = 0` 可复查基线。B 与 C 同时改变了结构和原始特征的保留方式，若要单独比较适配器结构，还需在相同的替换或残差方式下追加对照。

以 B 组为例，用下列伪代码追踪噪声预测误差。只有投影层的权重需要更新。

```python
# x_t 为加噪后的图像 latent，noise 为加入的噪声，t 为扩散时间步
# qwen_hidden、pooled_bigG 和 time_ids 可从缓存读取
condition = projection(qwen_hidden)
prediction = unet(
    x_t, t,
    encoder_hidden_states=condition,
    added_cond_kwargs={"text_embeds": pooled_bigG, "time_ids": time_ids},
).sample
loss = F.mse_loss(prediction.float(), noise.float())
loss.backward()
```

- **让梯度穿过 U-Net。** 冻结参数后仍需保留从损失到输入条件的计算图。若把整个 U-Net 前向包在 `torch.no_grad()` 中，适配器收不到梯度。
- **缓存冻结模块的输出。** 固定图像预处理与描述后，可以预先保存 VAE latent、两路 CLIP 条件和 Qwen 隐藏状态。适配器训练期间要实时计算它的输出。仅一份 `256 × 4096` 的 BF16 隐藏状态约 2 MiB，1 万条约 19.5 GiB，另计其他条件和元数据。
- **固定生成条件。** 各组使用相同的底模、分辨率、采样器、步数、引导强度和一组固定种子，对每条提示词生成配对结果。若启用 CFG，空提示词或负提示词也要经过各组对应的条件处理。验证集按场景留出，避免相邻动画帧同时进入训练和验证。
- **每次只改一个条件。** 分别交换角色发色、左右位置和动作方向。记录人数、发色绑定、左右、递帽方向、画质与风格保持。方向看不清的样本单列，避免把「帽子出现了」当成「递对了」。同时保留简单提示词测退化，并报告每项正确数与总数。

本项目现有的 [H3-Image LoRA 训练指南](MiniMax-H3-Image_二次元风格LoRA训练指南.md) 讨论在生成主干中训练低秩增量。这里的实验只训练文本条件适配器，两者更新的权重位置不同。
