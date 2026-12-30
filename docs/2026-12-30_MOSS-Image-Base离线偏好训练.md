# MOSS-Image-Base 文生图 LoRA 与离线偏好训练

本次接入 [MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) 的图文 LoRA SFT、离线 Flow-DPO 和 Mask DPO。训练时从已选配对读取正负样本。可以用已有离线图片对，也可以先用训练 Checkpoint 批量生成候选图并评审。训练过程不会在线生成新配对或调用评分服务。

## 在工作台开始训练

1. **绑定基模。** 在「本地模型管理」选择 MOSS-Image-Base，绑定标准整包根目录。需要 `model_index.json`、`transformer/`、`text_encoder/`、`vae/` 和 `tokenizer/`。保留分片索引、分词器和聊天模板。请使用原始 Base 权重并开启文件校验。
2. **准备起步权重。** 选普通图文训练集，生成 MOSS 专属训练特征缓存。用同一基模建立文生图验证词缓存，创建 SFT 训练。先用 1024² 动态长宽比、BF16、Rank 32、Alpha 32、学习率 1e-4 跑一个小任务，确认原生 Checkpoint 可以出图。已有同版本 MOSS 原生训练 Checkpoint 时可直接选用。
3. **准备配对。** 在「RL 训练集」按[配对 ZIP 规范](2026-12-28_Mask-DPO集合与ZIP导入.md)导入、修订并导出，导出时选择与起步权重相同的 MOSS 基模。也可用 MOSS Checkpoint 批量生成、逐图评价，再导出偏好版本。每对共用提示词与相同的编码尺寸。旧 H3 导出版本及训练特征仍归属原模型，复用原始配对时应重新导出并编码。
4. **创建离线任务。** 在「缓存与数据集」生成对应 RL 或 Mask DPO 缓存，在「新建训练」选择偏好训练、就绪缓存、配对版本和原生 Checkpoint。平台检查模型版本、后端、镜像摘要、LoRA 层和权重。起步时策略和冻结参考使用同一份 LoRA。每机每个微批次处理 1 对样本，一次更新至少需要节点数乘以梯度累积次数的配对。
5. **评测和恢复。** 可对比起步与训练后 Checkpoint 在同一验证集合、种子和采样参数下的图像。首次建议用 1～2 条文本验证词记录出图耗时，主节点独立验证会等整批完成后再汇报进度。中断后可从原快照精确续训，或只加载指定策略权重重新计步。原任务的冻结参考保持不变。开启新一轮偏好训练可另建任务并明确选择新的起步权重。

首版支持纯文本、空条件与负向提示词。新建 MOSS 任务默认使用原生 AdamW，避免依赖 ARM64 镜像中可选的 bitsandbytes。验证默认 50 步、CFG 3、shift 5，宽高按 16 对齐。仅支持原生 Checkpoint 评测和批量生成。未开放参考图、编辑、ComfyUI 发布、全量 DiT 训练及在线 GRPO。

## 镜像和部署

使用同一套 `diffsynth_studio` 后端和现有 [ARM64 Dockerfile](../train-agent/docker/diffsynth/Dockerfile.arm64)。本次修改无需新增数据库表。更新 Server、WebUI 和两台节点的 Agent（0.9.0），再为新镜像注册独立标签和摘要。保留旧版镜像及登记，旧任务按原摘要续训。

在 ARM64 Spark 的仓库根目录设置 `REGISTRY` 为训练镜像仓库地址，`RELEASE` 为本次发布的唯一版本号。按以下命令构建候选版本。

```sh
IMAGE="${REGISTRY:?}/h3-diffsynth:moss-${RELEASE:?}-arm64"
docker build -f train-agent/docker/diffsynth/Dockerfile.arm64 -t "$IMAGE" train-agent/docker
docker image inspect "$IMAGE" --format '{{json .Config.Labels}}'
```

发布候选镜像后，在目标节点拉取并核对摘要。工作台首次创建 MOSS 缓存、训练和评测时显式选择新镜像。旧镜像没有 MOSS 声明，预检应拒绝。实机回归通过前保留原默认镜像。回退时重新选择旧版镜像，保留已有 MOSS 数据和运行记录。

| 镜像标签 | 预期值 |
| --- | --- |
| `org.diffusionstation.profile.moss_image_base` | `v1:precache_train,precache_val,train_dit,evaluation,batch` |
| `org.diffusionstation.profile.moss_image_base.flow_dpo` | `3`，包括局部掩码、锚定与分层采样 |

DiffSynth 固定提交 `7d490db3` 的 MOSS 文本编码器在 Transformers 5.27.1 下转 BF16 时存在 RoPE 接口不兼容。镜像单独安装 Transformers 5.25.0 到 `/opt/moss_transformers`，在构建时检查 BF16 转换。Agent 仅为 MOSS 的预缓存、训练和评测进程优先加载此目录。H3 和 Qwen 继续使用 5.27.1。

## 数据与损失

- [模型声明](../train-agent/src/train_agent/plugins/models/moss_image_base.toml)固定训练特征版本 `moss_image_sft_v1`、验证词版本 `moss_image_prompt_v1` 和原生 LoRA 格式 `diffsynth_moss_image_v1`。冻结文本编码器与 VAE，训练读取形状为 `[1,128,H/16,W/16]` 的图像特征、文本向量及布尔掩码。验证词的预处理组件摘要来自 tokenizer。
- [通用离线偏好损失](../train-agent/docker/diffsynth/flow_dpo.py)在同一配对的两个分支和冻结参考上共享时间步与噪声。低内存模式逐个重算带梯度的分支。掩码按图像的缩放、居中裁切和 16 像素步幅映射到特征网格。未标掩码的配对保留全图损失。
- [MOSS 时间步](../train-agent/docker/diffsynth/moss_image_dpo.py)使用 1000 个原生训练时刻。均匀采样覆盖全表。分层采样将时间表分成六个区间，每对按实际访问次数轮换，在区间内随机取样。六档指标代表这六个区间。H3 仍使用自己的六个蒸馏预测头。
- 特征缓存按图片计数，偏好训练按配对计数。续训检查缓存用途、配对版本和内容摘要、冻结参考、所选镜像与模型、优化器步数和各进程随机状态。

## 验收

本地测试使用真实 DiffSynth 的缩小版 MOSS 网络和合成特征。覆盖服务端任务规格、镜像预检、遮罩、普通与低内存反传、精确续训、双进程 Gloo 和原生 LoRA 回载。

```sh
python -m pytest -q -ra server/tests/test_moss_image_base.py
python -m pytest -q -ra train-agent/tests/test_moss_agent.py train-agent/tests/test_moss_container.py train-agent/tests/test_moss_dpo.py
node --test webui/tests/mossImage.test.mjs
```

Agent 数值测试需将固定提交的 DiffSynth 根目录和 `train-agent/src` 加入 `PYTHONPATH`，安装 PyTorch、Transformers 5.25.0、Accelerate、PEFT 与 safetensors 等运行依赖。请核对跳过项。上线前仍需在 Spark 上检查完整权重的缓存和采样、单机与双机的两步更新及续训、NCCL 通信、内存峰值，以及 H3 和 Qwen 的回归。
