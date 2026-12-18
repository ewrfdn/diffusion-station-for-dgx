# 单个 `.pth` 文件的 ZIP 结构与图文特征映射

[训练数据流架构图](README.md) · [风格 LoRA 数据流说明](风格LoRA数据流说明.md) · [标注与缓存反查](标注与缓存反查.md)

![data.pkl 中的 input_latents、position_ids 和 prompt_embeds 分别通过示例存储键指向 data/0、data/1 和 data/2。torch.load 重建张量与三组输入。](lora/sample.svg)

**一条图文样本存成一个 `.pth`。** 风格 LoRA 训练器用 `[0]["input_latents"]` 取 VAE 图像潜变量，用 `[1]["prompt_embeds"]` 取 Qwen3-VL 编码的标注文本向量。两者在预缓存时已经配对，正式训练无需再读图片或 TXT。

图中的形状和类型取自[仓库的 720p 实机记录](../../docs/2026-12-14_双机DGX-Spark首次全链路缓存与训练实机调试报告.md#L234)。上半图的存储编号和字节数来自下方的三张量实验，实际缓存还会包含其他张量。

## 从字段名找到 ZIP 里的字节

`.pth` 是扩展名。自 PyTorch 1.6 起，`torch.save` 默认使用[无压缩 ZIP64 归档](https://docs.pytorch.org/docs/2.15/notes/serialization.html#serialized-file-format-for-torch-save)。PyTorch 定义归档里的成员和张量重建规则，DiffSynth 决定存哪些字段。旧版序列化文件也能使用 `.pth` 后缀。

| ZIP 成员 | 保存的内容 |
|---|---|
| `data.pkl` | Pickle 编码的对象结构、字典键、张量重建参数和对底层存储的引用 |
| `data/<存储键>` | 一块底层存储的原始字节。多个张量视图可以共享同一块存储 |
| `version`、`byteorder` | 序列化版本和字节序。其他元数据随 PyTorch 版本变化 |

用 7-Zip 或 Python 的 `zipfile` 打开时，成员名通常带有共同的目录前缀，例如 `archive/data.pkl` 和 `archive/data/2`。图中省略了这个前缀。

### 跟着 `prompt_embeds` 读一遍

1. **找字段。** `data.pkl` 保存三组输入的结构。在第 2 组字典里，`prompt_embeds` 对应一个张量的重建信息。图中 `[1]` 是从 0 开始的组序号，`inputs_posi` 是训练器解包后使用的变量名。
2. **找存储键。** 重建信息通过 Pickle 的持久化引用指向一块存储。以 PyTorch 2.9.0 为例，引用包含存储类型、`storage_key`、设备位置和存储元素数等信息。图中这个向量的键为 `"2"`，因此 `torch.load` 读取同一归档中的 `data/2`。
3. **还原张量。** PyTorch 结合数据类型、形状、步长和存储偏移恢复张量。示例中的文本向量独占连续存储，`77 × 5120 × 2` 字节正好是 `788,480` 字节。`input_latents` 同理，存储键 `"0"` 指向 `data/0`，占 `1 × 24 × 1 × 44 × 80 × 4 = 337,920` 字节。
4. **按字段使用。** 加载完成后，训练器从字典取张量。`position_ids` 和 `prompt_embeds` 同属第 2 组，却分别引用 `data/1` 和 `data/2`。**组序号、字段名和存储键各有作用，不能用文件编号判断内容。**

用 `pickletools` 检查第一次保存的 `data.pkl`，可以把 `prompt_embeds` 的关键重建参数整理成下面的形式。实际文件存的是 Pickle 指令。

```text
持久化引用    ("storage", torch.BFloat16Storage, "2", "cpu", 394240)
存储偏移      0
张量形状      (77, 5120)
步长          (5120, 1)
```

其中 `"2"` 决定读取哪个 ZIP 成员，`394240` 是底层存储的元素数。步长 `(5120, 1)` 表示每移动一行跨过 5120 个元素，每移动一列跨过 1 个元素。

对应的 PyTorch 2.9.0 实现见[保存存储引用与 ZIP 成员](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/serialization.py#L1194-L1238)、[解析存储引用](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/serialization.py#L2068-L2096)和[按偏移、形状与步长重建张量](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/_utils.py#L185-L188)。

## 加载后，训练器如何取值

[训练器](../../train-agent/docker/diffsynth/diffsynth_h3_train.py#L1009)支持三元素元组或列表，也兼容单个字典。下例展示常规三组输入的读取方式，`batch` 是已经由 `torch.load` 还原的单个样本。

```python
inputs_shared, inputs_posi, inputs_nega = batch
image_latents = inputs_shared["input_latents"]
text_embeddings = inputs_posi["prompt_embeds"]
```

| 加载后的组 | 键 | 这条样本的形状 | 存储类型 | 用途 |
|---|---|---|---|---|
| `[0] inputs_shared` | `input_latents` | `[1, 24, 1, 44, 80]` | `float32` | VAE 编码的图像潜变量 |
| `[1] inputs_posi` | `prompt_embeds` | `[77, 5120]` | `bfloat16` | Qwen3-VL 编码的标注文本 |
| `[1] inputs_posi` | `position_ids` | `[1, 957, 3]` | `float64` | 图文序列的位置坐标 |
| `[1] inputs_posi` | `token_tags` | `[957]` | `int64` | 标识序列中各位置的类型 |
| `[1] inputs_posi` | `image_indices` | `[880]` | `int64` | 图像在联合序列中的位置 |
| `[1] inputs_posi` | `text_indices` | `[77]` | `int64` | 文本在联合序列中的位置 |
| `[2] inputs_nega` | — | — | — | 负向条件。当前训练损失只使用前两组 |

实机样本的原图在编码时为 1280 × 704 像素，VAE 空间缩小 16 倍后得到 80 × 44 的潜变量网格。该样本的 880 个图像 token 与 77 个文本 token 共占 957 个位置。图片尺寸和标注长度变化时，张量形状也会变化。

训练器处理标注丢弃、设备和精度后，将前两组字典合并给损失函数。丢弃标注时使用的空提示词向量单独保存在 `empty_prompt_embed.pt` 中。

## 改变写入顺序，观察存储键

在 PyTorch 2.9.0 CPU 环境中，用三个独立的连续张量模拟图中的结构。下方代码只在内存里创建和读取自己的样本。第二次只改变正向条件字典的插入顺序。

```python
from io import BytesIO
from zipfile import ZipFile
import torch

latents = torch.zeros((1, 24, 1, 44, 80), dtype=torch.float32)
positions = torch.zeros((1, 957, 3), dtype=torch.float64)
embeds = torch.zeros((77, 5120), dtype=torch.bfloat16)

def check(positive):
    buf = BytesIO()
    torch.save(({"input_latents": latents}, positive, {}), buf)
    with ZipFile(buf) as z:
        print([(p.filename, p.file_size) for p in z.infolist() if "/data/" in p.filename])
    buf.seek(0)
    shared, posi, _ = torch.load(buf, map_location="cpu", weights_only=True)
    assert torch.equal(shared["input_latents"], latents)
    assert torch.equal(posi["prompt_embeds"], embeds)

check({"position_ids": positions, "prompt_embeds": embeds})
check({"prompt_embeds": embeds, "position_ids": positions})
```

| 保存顺序 | `data/0` | `data/1` | `data/2` |
|---|---|---|---|
| 先写位置，再写文本 | 图像 · 337,920 字节 | 位置 · 22,968 字节 | 文本 · 788,480 字节 |
| 先写文本，再写位置 | 图像 · 337,920 字节 | 文本 · 788,480 字节 | 位置 · 22,968 字节 |

PyTorch 遍历对象时为首次遇到的独立存储分配编号。两次保存后，`prompt_embeds` 引用的存储键变了，按同一字段名读取的形状和数值保持一致。真实样本可能共享存储或包含额外字段，不能按这个例子的字节数猜测字段。

## 断点续跑检查到哪一层

[代理的缓存校验](../../train-agent/src/train_agent/precache.py#L16)用 `zipfile` 检查归档成员、无压缩存储方式、必要成员非空以及 CRC。这个过程无需 GPU，也不会反序列化 `data.pkl`。CRC 可以发现文件损坏，无法确认张量的字段、形状或图文配对是否正确。需要核对一条标注对应哪个 `.pth` 时，按[标注与缓存反查](标注与缓存反查.md)核对数据集、分片摘要和原始记录号。
