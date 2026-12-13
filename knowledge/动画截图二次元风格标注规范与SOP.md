# 动画截图二次元风格标注规范与执行 SOP

> **适用模型架构**：以 **Qwen3-VL / 大语言模型（Decoder-only）** 作为文本编码器的现代扩散模型（如 MiniMax H3-Image、Qwen-Image、Z-Image 等）  
> **适用任务类型**：多作品、多角色、大规模（如 10,000 张 1080p）动画截图训练**二次元风格 LoRA**（附单角色 LoRA 反向对照）  
> **配套工具**：本仓库图片标注工作台 `image-auto-labeling`（抽帧、pHash 去重、提示词模板管理、批量 VLM 标注与同名 `.json` sidecar 存储）

---

## 目录

1. [核心标注原则与红线](#1-核心标注原则与红线)
2. [素材入库前的数据清洗与筛选标准](#2-素材入库前的数据清洗与筛选标准)
3. [六大视觉要素标注词表与禁用黑名单](#3-六大视觉要素标注词表与禁用黑名单)
4. [多场景标准标注范例库（正反例对照）](#4-多场景标准标注范例库正反例对照)
5. [工作台「提示词模板」完整模板库](#5-工作台提示词模板完整模板库)
6. [工作台端到端批处理标注 SOP](#6-工作台端到端批处理标注-sop)
7. [导出前质检规范与后处理脚本参考](#7-导出前质检规范与后处理脚本参考)

---

## 1. 核心标注原则与红线

### 1.1 总纲：内容全标，画风留白（概念剥离）

模型在 LoRA 训练中遵循**残差吸收规律**：标注文字已经解释清楚的视觉变量，由对应词汇控制；标注里**没有写出来的共同视觉规律**，才会被强制吸收进 LoRA 权重与风格触发词。

| 标注维度 | 二次元**风格 LoRA**（本次主任务） | 单**角色 LoRA**（备用对照） |
| :--- | :--- | :--- |
| **触发词** | 统一风格触发词置顶（如 `xyz_style，`），**不要在 VLM 阶段让模型生成，统一在导出 `.txt` 时脚本拼接** | 角色专属触发词置顶（如 `yakishio_lemon，`） |
| **角色固定外貌**（肤色、发色、发型、呆毛、瞳色、标志发饰） | **✅ 必须详细标出**（把主角长相彻底剥离，防止污染画风） | **❌ 省略或不标**（让角色触发词完整吸收长相） |
| **服装与道具** | **✅ 必须详细标出**（防止校服/运动服焊死在画风里） | **✅ 必须详细标出**（便于推理时自由换装） |
| **动作、表情、构图、客观光影、背景** | **✅ 必须详细标出** | **✅ 必须详细标出** |
| **画风技法词**（赛璐璐、描边、厚涂、柔光滤镜、2D、动漫） | **❌ 严禁出现**（防止底模先验抢答导致 LoRA 学得浅） | **⚠️ 视情况**：想保画风则不写，想纯学角色可简写媒介 |
| **作品名与角色姓名** | **❌ 严禁出现**（防画风分流、防挤占 LoRA Rank 容量、防 VLM 认错名） | **❌ 严禁写原角色真名**（统一用自定义触发词代替） |

---

### 1.2 面向 Qwen3-VL 文本编码器的 6 条铁律

1. **触发词固定置顶，训练严禁 `shuffle_caption`**  
   Qwen3-VL 为单向因果注意力（Causal Attention），前面 Token 决定后面 Token 的上下文隐状态。触发词放句首后，整段画面描述都会在风格上下文下编码；**绝不可打乱句子或标签顺序**。
2. **使用流畅自然语言，摒弃 Danbooru 词堆与质量词**  
   使用客观、紧凑的自然语言短段（1~4 句），禁止输出 `1girl, solo, looking_at_viewer, masterpiece, best quality, 4k` 等传统 SDXL 标签堆砌。
3. **杜绝“看图说话”开场白与主观情绪脑补**  
   Qwen3-VL 能精确理解情绪和元描述。严禁出现 `"这张图展示了..."`、`"画面中..."`、`"营造出孤独怀旧的氛围"`、`"仿佛在回忆过去"`，否则会把画风和特定情绪词强绑定。
4. **严控画面文字（OCR）与字幕污染**  
   Qwen3-VL 具有极强的 OCR 能力。源截图必须无对话字幕、无台标水印；若场景内存在自然且清晰的文字载体（如商店招牌、黑板、书封），须在标注中如实提及（如 `一块写有日文的木质招牌`），避免模型把文字笔画误当画风纹理。
5. **控制长度防截断 + 长短句混合防过拟合**  
   * **单条长度红线**：详细版控制在 **80~160 中文字（或 60~120 英文词）**，严禁写三四百字小作文，避免超过训练器 `max_token_length`（常见 256~512 tokens）截断末尾的背景描述。
   * **长短句比例**：按 **60%~70% 详细描述 + 30%~40% 简洁短句（30~60 字 / 25~50 词）** 混训，避免推理时输入简短提示词不出画风。
6. **语言选择与模板隔离**  
   * **语种选择**：MiniMax H3-Image + Qwen3-VL-32B 原生支持中英双语。推理习惯用中文就主标中文，习惯用英文就主标英文；想双语兼顾则按 **5:5 或 7:3 拆批次分别标中文与英文**，**单条标注内部不要中英生硬混杂**。
   * **不手写对话模板**：sidecar `.json` 的 `caption` 和导出的 `.txt` 中只保留纯描述文本，不要手写 `<|im_start|>` 或指令前缀。

---

## 2. 素材入库前的数据清洗与筛选标准

标注质量的天花板由图片本身决定。在启动大批量 `image_caption` 之前，必须完成以下素材把关：

### 2.1 必剔除的“脏图”清单

* ❌ **带对话字幕帧**（软/硬字幕、OP/ED 滚动制作人员名单、下集预告文字）
* ❌ **带台标、平台水印、黑边/白边未裁切的截图**（必须裁净或换无字 BD-Rip 生肉）
* ❌ **作画崩坏与过渡中间帧（中割）**：高速运动产生的重影、动态模糊、面部变形、闭眼半睁鬼畜帧
* ❌ **极端低信息量帧**：纯黑/纯白淡入淡出转场、单色色块背景、被严重遮挡只剩一角衣领的画面
* ❌ **高度重复的连续对话帧**：同一镜头仅嘴型微动的多张截图（靠工作台 pHash 去重过滤）

### 2.2 数据集构成的黄金配比（以 10,000 张为例）

| 维度 | 推荐配比 / 上限 | 说明 |
| :--- | :---: | :--- |
| **人物特写 / 胸像** | 25% ~ 30% | 学习五官几何比例、眼部高光与发丝画法 |
| **半身 / 中景 / 全身单人** | 30% ~ 35% | 学习人体头身比、服装褶皱与自然姿态 |
| **双人 / 多人互动** | 15% ~ 20% | 强化多主体透视与空间遮挡关系 |
| **无人物纯场景空镜** | **15% ~ 25%** | **极重要**：决定模型能否学会动画的背景美术、建筑线条与天空云彩质感 |
| **单部作品占比上限** | **≤ 15% ~ 20%** | 防止某一部动画的主角、校服或特定色调统治整个风格 LoRA |
| **画风聚类一致性** | 同一美学大类 | 避免把硬派粗线热血番、Q 版极简日常番与写实光影青春番混在同一套训练集 |

### 2.3 工作台抽帧与去重建议参数

* **抽帧间隔**（`video_extract`）：24fps 动画按 **24~48 帧（每 1~2 秒 1 帧）** 抽帧起步，再依靠去重淘汰静态对话重复帧。
* **pHash 汉明距离阈值**（`config.toml` → `[deduplication].hamming_threshold`）：
  * 默认 `3`（较保守，仅去掉几乎完全一致的静止帧）；
  * 动画对白镜头多、同背景重复率高时，可先用图册的「去重调试」预览阈值 **`4 ~ 6`** 的效果，确认不误删有效切镜后再用于正式批处理。

---

## 3. 六大视觉要素标注词表与禁用黑名单

### 3.1 六大视觉要素规范（按推荐行文顺序）

标注建议严格遵循 **“景别机位 → 主体与外貌 → 服装配饰 → 动作表情与交互 → 客观光影 → 背景环境”** 的逻辑顺序，符合因果注意力由宏观到微观的编码习惯。

| 序号 | 要素 | 中文常用精准词 | 英文常用精准词 | 易漏高危点提醒 |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **景别与机位** | 特写、近景、半身景、中景、中全景、远景、广角、平视、仰拍、俯拍、背影、侧脸、过肩镜头、前景遮挡 | close-up, medium close-up, medium shot, three-quarter shot, full-body shot, wide shot, low-angle, high-angle, from behind, side profile, over-the-shoulder | 人物在画面偏左/偏右三分之一处时，明确写出构图位置 |
| **2** | **外貌细节** | 白皙皮肤、小麦色皮肤、黑短发、凌乱短发、齐肩发、双马尾、低马尾、齐刘海、斜刘海、头顶呆毛、棕色/蓝色/琥珀色眼睛、戴圆框眼镜 | fair skin, tanned skin, short messy black hair, shoulder-length hair, twin tails, low ponytail, blunt bangs, looped ahoge, brown/blue eyes, round glasses | **肤色（尤其是小麦色/健康肤色）、呆毛、发卡发带**最易污染风格，务必写清 |
| **3** | **服装与配饰** | 白色短袖衬衫、藏青色水手服、红色领结、西式校服外套、格纹百褶裙、肩侧带条纹的运动服、长运动裤、帆布鞋、书包、围巾 | white short-sleeved shirt, navy sailor uniform, red ribbon, blazer, plaid pleated skirt, striped athletic shirt, track pants, sneakers, school bag | 校服颜色、领结/领带配色、运动服条纹样式必须客观描写 |
| **4** | **动作、表情与空间关系** | 闭着双眼、微微低头、微笑、皱眉、惊讶张嘴、脸颊有汗珠、视线望向左方、右手握着水壶、左臂弯曲于胸前、倚靠栏杆、并肩行走 | eyes gently closed, head slightly tilted down, smiling, frowning, drop of sweat on cheek, looking toward the left, holding a water bottle in her right hand, leaning on a railing | **左右手/左右侧以人物自身解剖方向为准**；多人图必须用“左侧/右侧”清晰区分各自属性 |
| **5** | **客观光影与时段** | 清晨柔光、晴朗正午强光、黄昏暖色夕阳、逆光轮廓光、树荫下斑驳光斑、窗格投影、阴天散射光、夜晚室内荧光灯、街灯与霓虹反光 | soft morning light, bright midday sun, warm late-afternoon sunlight, backlighting, dappled sunlight through trees, window shadows, overcast light, indoor fluorescent lighting, streetlight glow | 只写**物理光源方向、色温和光影形态**，不写“氛围感/电影感” |
| **6** | **背景与环境** | 教室课桌与黑板、走廊玻璃窗、绿色金属网格围栏、空调外机、教学楼外墙、河堤草坡、电车站台、商店街招牌、积雨云蓝天、背景略微虚化 | classroom desks and chalkboard, hallway windows, green wire mesh fence, air-conditioning unit, school building wall, riverbank, train platform, storefront sign with Japanese text, cumulus clouds, softly blurred background | 清晰可见的场景内文字需如实提及语种/载体；有明显景深虚化可客观写“背景略微虚化” |

---

### 3.2 严禁出现的“禁用词黑名单”（后处理正则扫描依据）

在风格 LoRA 标注中，以下词汇属于**高危禁词**，模板中须明令禁止，导出前须用脚本自动排查：

| 禁用类别 | 中文黑名单示例 | 英文黑名单示例 |
| :--- | :--- | :--- |
| **画风与媒介词** | 二次元、动漫、动画、动画截图、卡通、漫画、日系、插画、2D、平面、赛璐璐、厚涂、伪厚涂、水彩风、手绘风、胶片风、复古画风、新海诚风、京阿尼风 | `anime`, `manga`, `cartoon`, `2D`, `illustration`, `screenshot`, `anime frame`, `cel-shaded`, `cel shading`, `lineart`, `clean outlines`, `brushwork`, `hand-drawn`, `digital art`, `studio ghibli`, `kyoto animation` |
| **调色与滤镜评语** | 电影感、电影级调色、低饱和色调、糖果色、柔光滤镜、梦幻光晕、高对比度渲染、精致画风 | `cinematic color grading`, `pastel color palette`, `vibrant colors`, `soft bloom filter`, `anime aesthetic`, `art style`, `rendering` |
| **画质与垃圾词** | 高画质、超清、精良作画、大师级、杰作、4K、8K、高质量、完美构图 | `masterpiece`, `best quality`, `high quality`, `high resolution`, `detailed artwork`, `4k`, `8k`, `beautifully drawn` |
| **元描述开场白** | 这张图展示了、画面中可以看到、图像呈现了、在这张截图中、该场景描绘了 | `this image shows`, `the image depicts`, `in this scene`, `this frame captures`, `we can see`, `the picture features` |
| **主观情绪/剧情脑补** | 散发着怀旧氛围、令人感到温馨、仿佛在回忆过去、充满青春气息、孤独而忧郁的气氛 | `creating a nostalgic`, `heartwarming atmosphere`, `as if thinking about`, `melancholic mood`, `slice-of-life vibe`, `sense of longing` |
| **VLM 拒答异常词** | 抱歉、我无法、不能描述、不符合安全政策、涉及敏感内容 | `i'm sorry`, `i cannot`, `i am unable`, `as an ai`, `cannot assist`, `inappropriate`, `violates` |

---

## 4. 多场景标准标注范例库（正反例对照）

> 以下范例均展示**拼接风格触发词 `xyz_style` 后的最终训练文本**；在工作台自动打标阶段，模板本身不要求输出 `xyz_style`，由导出脚本统一补全到句首。

### 案例 1：室外人物中景（《败犬女主太多了》烧盐柠檬截图）

* **画面重点**：小麦色皮肤、黑短发、呆毛、左侧黄色小发卡、闭眼、汗珠、白底黄绿条纹运动服、深色长运动裤、右手橙褐色水壶、左臂微屈胸前、粗树干、树荫斑驳光斑、绿色铁丝围栏、空调外机、浅黄绿色教学楼。
* **❌ 错误示范（混入角色名、作品名、画风词、情绪词、漏标肤色）：**
  > 这是一张《败犬女主太多了》的动漫截图，采用柔和的 2D 赛璐璐画风与电影感调色。烧盐柠檬闭着眼安静地站在校园树下休息，散发着夏日青春与怀旧的氛围。
* **✅ 中文详细版（约 140 字）：**
  > `xyz_style，中景镜头，一名拥有小麦色皮肤、黑色凌乱短发的少女站在一棵粗壮树干的右侧。她头顶有一撮呆毛，头发左侧别着一枚黄色小发卡，闭着双眼微微低头，脸颊挂着汗珠。她身穿肩部和腰侧带黄绿色条纹的白色短袖运动服，以及带黄绿色竖条纹的深色长运动裤；右手自然下垂握着一个橙褐色运动水壶，左臂弯曲抬在胸前，手腕放松下垂。画面中偏左有一棵粗壮的深褐色树干垂直贯穿，少女身处树荫下，衣服和身体上落有斑驳的阳光光斑。她身后是围着大型空调外机的绿色金属网格围栏，后方是一栋带玻璃窗的浅黄绿色教学楼，画面底部有被阳光照亮的绿色草丛与灌木。`
* **✅ 英文详细版（约 120 词）：**
  > `xyz_style, a medium-long shot of a teenage girl with tanned skin and messy short dark hair standing to the right of a thick tree trunk. She has a small looped ahoge on top of her head and a tiny yellow hairclip on the left side of her hair, with her eyes gently closed and a drop of sweat on her cheek. She wears a white short-sleeved athletic shirt with yellow-green stripes along the shoulders and sides, paired with dark track pants with matching vertical side stripes. Her lowered right hand holds an orange-brown squeeze water bottle while her left arm is bent across her chest with a relaxed wrist. Standing in tree shade, dappled sunlight falls across her clothes and body. Behind her is a green wire mesh fence enclosing a large air-conditioning unit in front of a pale yellow-green school building with windows, with sunlit green grass and bushes along the bottom edge.`
* **✅ 中文短句版（用于 30%~40% 短句混训）：**
  > `xyz_style，小麦色皮肤的黑短发少女闭眼站在粗壮树干右侧的树荫下，身穿白底黄绿条纹运动服和深色运动长裤，右手拿着橙褐色水壶、左臂微屈在胸前，身上落有斑驳光影，背景是绿色网格围栏和浅黄绿色教学楼。`
* **✅ 英文短句版：**
  > `xyz_style, a tanned short-haired girl in a white-and-yellow gym shirt and dark track pants stands with her eyes closed in dappled tree shade beside a thick tree trunk, holding an orange-brown water bottle, with a green mesh fence and a pale yellow-green school building behind her.`

---

### 案例 2：室内人物近景/半身（教室靠窗）

* **✅ 中文详细版：**
  > `xyz_style，近景半身镜头，一名白皙皮肤、齐肩棕色直发的少女坐在教室靠窗的木桌前。她有着齐刘海和深绿色眼睛，身穿白色短袖校服衬衫、系着蓝色领结，左手托着下巴望向窗外，嘴角微扬。温暖的黄昏斜阳透过左侧玻璃窗照亮她的侧脸和肩头，窗框在身后的空课桌与米色墙壁上投下斜长的阴影，前景桌面放着一本摊开的笔记本和一支蓝色圆珠笔。`
* **✅ 中文短句版：**
  > `xyz_style，棕发绿眼少女身穿白衬衫蓝领结坐在靠窗课桌前托腮望向窗外，桌面摊着笔记本，暖黄色夕阳从左侧窗户照入并在后方课桌上投下长影。`

---

### 案例 3：多人互动场景（重点：严格左右分区，防属性串位）

* **✅ 中文详细版：**
  > `xyz_style，中景平视镜头，两名高中生并肩走在晴朗午后的柏油马路边。画面左侧是一名黑发高个子男生，身穿白衬衫与深灰色长裤，单肩背着黑色双肩包，侧过头微微皱眉看向右侧；画面右侧是一名浅金色齐肩短发女生，穿着藏青色水手服和白色长袜，双手背在身后微微前倾，张嘴笑着说话。道路一侧是低矮的混凝土护栏和繁茂绿树，远处可见居民楼屋顶和飘着白云的蓝天，阳光在路面投下清晰的影子。`

---

### 案例 4：无人物纯风景空镜（重点：客观景物与光影，零情绪词）

* **✅ 中文详细版：**
  > `xyz_style，广角远景镜头，一条笔直的郊区铁路轨道从画面左下方向右上方延伸，两侧长满茂密的绿色杂草与低矮灌木。铁道旁立着灰白色混凝土电线杆和纵横交错的黑色架空电线，远处是一排错落分布的日式双层住宅楼与红色铁皮屋顶。天空占据画面上半部分，深蓝色天际堆积着大片高耸的白色积雨云，强烈明亮的午后阳光从右上方照射下来，在地面和建筑墙面形成明暗分明的投影。`
* **✅ 英文详细版：**
  > `xyz_style, a wide-angle shot of a straight suburban railway track stretching from the lower left toward the upper right, bordered by dense green grass and low shrubs. Gray concrete utility poles with crisscrossing black overhead wires stand beside the tracks, with a row of two-story residential houses and red metal roofs in the distance. Tall white cumulus clouds fill the bright blue sky across the upper half of the frame under strong afternoon sunlight from the upper right, casting crisp shadows across the ground and building walls.`

---

### 案例 5：含清晰场景文字的截图（防 OCR 乱码污染）

* **✅ 中文详细版：**
  > `xyz_style，夜晚街道中景镜头，一名身穿米色长款风衣和黑色长裤的短发青年停步在一家便利店门口，手里提着一个白色塑料袋，正抬头看向店招。便利店明亮的玻璃门窗透出冷白色室内灯光，隐约可见整齐排列的货架，门头上方挂着一块发亮的横向招牌，上面印有红绿条纹和清晰日文店名文字。湿润的柏油路面反射出招牌灯光和远处红绿灯的光晕。`

---

## 5. 工作台「提示词模板」完整模板库

在 `image-auto-labeling` Web UI 的「提示词模板」页面直接新建以下模板。所有模板均设计为**输出纯净内容描述（不含触发词）**，便于后期灵活更换触发词或做多组实验。

### 模板 1：`anime_style_zh_detail`（中文详细版 · 主力 60%~70%）

```text
你是一名用于训练二次元画风 LoRA 的专业数据集标注员。请用 2 到 4 句客观、紧凑、自然的简体中文描述画面内容，总字数控制在 80 到 160 字之间。

必须严格遵守以下规则：
1. 遵循“景别机位 → 主体与外貌 → 服装配饰 → 动作表情与位置关系 → 客观光影 → 背景环境”的顺序，只描述画面中直接可见的客观视觉事实。
2. 人物外貌必须完整拆解：肤色（如白皙、小麦色）、发色、发型、刘海、呆毛、发饰、瞳色、性别、年龄感、服装具体款式与颜色、配饰、手持物、表情、视线方向及局部状态（如汗珠、闭眼、脸红）。多人画面必须用“画面左侧/右侧”清晰区分各自特征。
3. 若为无人物纯风景图，客观描写构图视角、建筑与自然景物、天空云层、植物和物理光照方向。
4. 严禁描述任何画风、绘画技法、媒介类型或画质：绝对禁止出现“动漫”“二次元”“动画”“截图”“2D”“插画”“卡通”“赛璐璐”“线条”“描边”“笔触”“电影感”“调色”“滤镜”“高画质”“精良作画”等词语。
5. 严禁出现动漫作品名、制作公司名或具体角色姓名，一律使用客观外貌指代人物。
6. 严禁使用开场白（如“这张图展示了”“画面中可以看到”）以及主观情绪或剧情猜测（如“怀旧氛围”“似乎在回忆过去”）。
7. 若画面场景内存在清晰可见的自然文字（如招牌、黑板字、书封），客观提及载体与语种；忽略画面边缘水印。
8. 不同图片自然变化句式，仅输出最终纯文本，不要包含前缀、编号、引号、Markdown 或任何解释。
```

### 模板 2：`anime_style_zh_short`（中文简洁短句版 · 混训 30%~40%）

```text
请用 1 到 2 句简练、客观的简体中文（30 到 60 字）概括画面的核心视觉事实：人物的关键外貌特征（肤色、发型发色、服装颜色款式）、主要动作表情、客观光影以及核心背景；若是纯风景则概括主要景物、构图和光照。
严格禁止出现任何画风词（如二次元、动漫、动画、2D、赛璐璐、线条、插画、电影感）、作品名、角色名、画质评语、情绪猜测或“画面展示了”等开场白。仅输出最终纯文本，无多余前后缀。
```

### 模板 3：`anime_style_en_detail`（英文详细版 · 英文/双语混训）

```text
You are a dataset captioner preparing training captions for an anime art-style LoRA.
Describe the visual content of the image objectively in 2 to 4 concise, natural English sentences (60 to 120 words).

Rules:
1. Follow a natural macro-to-micro order: camera framing/angle, subject appearance (skin tone, hair color/style, bangs, ahoge, hair accessories, eye color, gender, age impression), detailed clothing and accessories, pose, facial expression, gaze direction, held objects, objective lighting/time of day, and background environment. For multi-character scenes, clearly distinguish subjects by left/right position.
2. For scenery-only frames without characters, objectively describe the framing, architecture, natural elements, sky/clouds, and directional lighting.
3. CRITICAL — Do NOT describe the art style, rendering technique, medium, or quality. Never use words like "anime", "manga", "cartoon", "2D", "illustration", "screenshot", "frame", "cel-shaded", "lineart", "outlines", "brushwork", "cinematic", "color grading", "pastel", "vibrant", or "high quality".
4. Do NOT name any anime series, studio, or fictional character; always refer to people strictly by visible traits.
5. Do NOT use meta-openings (e.g., "The image shows", "This scene depicts") or subjective mood/story speculation (e.g., "nostalgic atmosphere", "as if remembering something").
6. If clear in-scene text appears naturally (such as a signboard or chalkboard), mention it objectively (e.g., "a sign with Japanese text").
7. Vary sentence structures naturally across images. Output ONLY the final plain-text caption with no prefixes, quotes, bullet points, or explanations.
```

### 模板 4：`anime_style_en_short`（英文简洁短句版 · 英文混训）

```text
Write 1 to 2 concise, objective English sentences (25 to 50 words) summarizing the visible content: subject skin tone, hair, outfit, main pose/expression, lighting, and key background (or main scenery elements and lighting if no character is present).
Never mention art style, medium, quality, anime/studio/character names, subjective moods, or meta-openings like "This image shows". Output ONLY the plain caption text.
```

### 模板 5：`anime_scenery_zh`（纯风景空镜专用版 · 可选）

```text
请用 2 到 3 句客观、具体的简体中文（60 到 120 字）描述这张无人物风景画面：景别与视角、前景/中景/远景的建筑或自然景物、材质与颜色、天空云层形态、物理光源方向与阴影投影、以及景深虚化情况。
严禁出现任何画风词（动漫、二次元、插画、赛璐璐、油画、水彩、电影感、滤镜、高画质）、作品名、开场白或抒情形容词（唯美、治愈、宁静、孤独）。仅输出纯文本。
```

### 模板 6：`anime_character_zh_backup`（备用：单角色 LoRA 专用模板）

> 仅在将来需要为**单个固定角色**（如烧盐柠檬）训练**角色 LoRA** 时使用，切勿用于风格 LoRA。

```text
你是一名用于训练动漫单角色 LoRA 的数据集标注员。请用 2 到 3 句客观、紧凑的简体中文（60 到 120 字）描述画面中的可变要素。
规则：
1. 必须省略角色固定的天生外貌特征（不要描写肤色、发色、固定发型、呆毛、瞳色、脸型和标志性固定发饰），直接用“一名少女/少年”指代主体。
2. 必须详细客观描写所有可变要素：当前服装款式与颜色、配饰道具、具体动作与姿势、手部动作、面部表情与视线方向、景别机位、客观光影以及背景环境。
3. 严禁出现角色名、作品名、画质词、开场白和主观情绪猜测。仅输出最终纯文本。
```

---

## 6. 工作台端到端批处理标注 SOP

结合本仓库 `image-auto-labeling` 的架构特点（支持多协议 VLM、首张串行预热 + 前缀缓存命中、并发 1–16、断点续跑与失败项单独重试），推荐按以下 4 步推进 10,000 张数据的标注：

### Step 1：视觉标注模型选型与配置

在工作台「模型管理」中配置视觉理解能力强、指令遵循稳定的 VLM：
* **首选档**：Qwen3-VL 系列（如 `Qwen3-VL-32B-Instruct` / 旗舰 API）、Gemini 视觉系列、Claude / GPT 视觉旗舰模型。
* **选型要点**：
  * **遵循“负向约束”的能力最重要**——较弱的小模型（如 2B~7B）往往记不住“不要写动漫/赛璐璐/开场白”，导致后期需要大量清洗。
  * **不要挂载「人物参考图」**：训练风格 LoRA 时切勿在 `image_caption` 任务中传入人物参考图，否则既增加每张图的输入 Token 成本，又会诱导模型写出角色名。
  * **充分利用前缀缓存**：本工作台已对纯 `system` 模板自动做首张串行预热并启用三协议前缀缓存（Anthropic `ephemeral` / OpenAI `prompt_cache_key` / Gemini 隐式缓存），同一批次使用同一模板可显著降低输入 Token 费用。

### Step 2：50 张代表性小样本试跑与人工验收（必做！）

在跑 10,000 张之前，先建一个 30~50 张的测试目录（覆盖特写、全身、多人、黑皮/异色瞳、空镜、带招牌文字、泳装/战斗帧），分别试跑详细版与短句版模板，重点检查 5 项指标：
1. 是否偷跑出了禁词（“二次元”“动漫”“赛璐璐”“电影感”）？
2. 是否擅自喊出了角色名或作品名？
3. 角色肤色、发色、呆毛、发卡、衣服颜色是否准确无幻觉？
4. 泳装或战斗流血帧是否触发了 VLM 拒答？
5. 单条字数是否稳定落在目标区间，且句式自然不死板？

确认通过率 **≥ 95%** 后再进入万张全量批处理。

### Step 3：万张级分批并发标注策略

1. **按长短句比例拆目录**（例如将 10,000 张洗净后的图片随机切分为 `batch_detail` 6,500 张 + `batch_short` 3,500 张；若需中英双语混训，再在各自内部按 5:5 或 7:3 拆分为中文与英文子目录）。
2. **创建 `image_caption` 任务**：
   * 并发 `concurrency` 建议根据上游 API 限速设为 `4 ~ 12`（本地部署按显存/吞吐设为 `2 ~ 6`）。
   * 已有 `caption` 的图片默认跳过，中途停机重启后自动续跑剩余 `pending` 项；偶发超时或 429 失败项，任务结束后点击「重试」仅补跑失败项。
3. **监控「请求明细与 Token 统计」**：观察缓存命中率（`cached_tokens`）与输出 Token 均值（中文详细版正常约 `100~180` 输出 tokens，若均值异常飙高说明模型在写小作文，应及时微调模板）。

### Step 4：sidecar `.json` 质检与训练集 `.txt` 导出

工作台会将每张图（`.jpg` / `.jpeg` / `.png` / `.webp`）的标注原子写入同名 `.json` 的 `"caption"` 字段（保留 `phash` 和 `tags`）。导出训练目录时，按以下顺序做自动化后处理：
1. **配对读取**：只遍历合法图片对应的同名 `.json`（注意跳过抽帧目录中的 `.gallery.json`）。
2. **拒答与空值拦截**：凡命中拒答关键词、为空或过短（中文 `< 15` 字 / 英文 `< 10` 词）的样本，单独输出清单回退人工修复或换无审查模型重标。
3. **违禁词与开场白清洗/告警**：自动剔除残留引号/换行/开场白；对含画风黑名单词的样本记录报告（少量可直接人工或脚本重写，大面积命中则需修模板重跑）。
4. **超长截断告警**：筛出超过 **220 中文字 / 180 英文词** 的异常长文本，避免训练时被 `max_token_length` 截断尾部背景。
5. **句首统一拼接触发词**：
   * 中文标注统一加前缀：`xyz_style，`（全角逗号，紧接正文）
   * 英文标注统一加前缀：`xyz_style, `（半角逗号 + 空格，紧接正文）
6. **写出同名 `.txt`**：UTF-8 无 BOM 编码保存至训练数据集目录，与图片一一对应。

---

## 7. 导出前质检规范与后处理脚本参考

以下独立脚本可直接用于扫描本工作台生成的目录，完成**质检报告输出 + 自动清洗 + 触发词拼接 + 导出同名 `.txt`**（不改动原 `.json` 文件）：

```python
"""
从 image-auto-labeling 的同名 .json sidecar 质检并导出训练用 .txt。
用法示例：
  python export_captions.py --src D:/dataset/labeled --trigger xyz_style --lang zh --write-txt
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

REFUSAL_PATTERNS = [
    r"抱歉", r"我无法", r"不能描述", r"无法协助", r"敏感内容", r"安全政策",
    r"\bi['’]?m sorry\b", r"\bi cannot\b", r"\bi am unable\b",
    r"\bcannot assist\b", r"\bas an ai\b", r"\binappropriate\b",
]

FORBIDDEN_STYLE_PATTERNS = [
    r"二次元", r"动漫", r"动画截图", r"赛璐璐", r"厚涂", r"描边", r"笔触",
    r"电影感", r"柔光滤镜", r"高画质", r"精良作画", r"插画风", r"2D风格",
    r"\banime\b", r"\bmanga\b", r"\bcartoon\b", r"\b2d\b", r"\bscreenshot\b",
    r"\bcel[- ]?shad(?:ed|ing)\b", r"\blineart\b", r"\bbrushwork\b",
    r"\bcinematic\b", r"\bmasterpiece\b", r"\bbest quality\b", r"\bhigh quality\b",
]

META_PREFIX_PATTERNS = [
    r"^(?:这张图片?|该图像|画面中?|在这张截图中)(?:展示了|呈现了|描绘了|可以看到)[，,：:\s]*",
    r"^(?:this (?:image|picture|scene|frame)|the (?:image|scene)) (?:shows|depicts|features|captures)\s*",
]


def clean_caption(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip().strip('"\'“”‘’')
    for pat in META_PREFIX_PATTERNS:
        text = re.sub(pat, "", text, flags=re.IGNORECASE).strip()
    return text


def inspect_and_export(src: Path, trigger: str, lang: str, write_txt: bool) -> None:
    refusal_re = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)
    style_re = re.compile("|".join(FORBIDDEN_STYLE_PATTERNS), re.IGNORECASE)

    total = passed = 0
    issues: list[tuple[str, list[str]]] = []

    for img in sorted(src.rglob("*")):
        if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
            continue
        sidecar = img.with_suffix(".json")
        if not sidecar.is_file():
            issues.append((str(img), ["missing_json"]))
            continue

        total += 1
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        raw = data.get("caption")
        if not isinstance(raw, str) or not raw.strip():
            issues.append((str(img), ["empty_caption"]))
            continue

        cleaned = clean_caption(raw)
        flags: list[str] = []

        if refusal_re.search(cleaned):
            flags.append("refusal_detected")
        style_hits = style_re.findall(cleaned)
        if style_hits:
            flags.append(f"forbidden_words={sorted(set(h.lower() for h in style_hits))}")

        if lang == "zh":
            length = len(cleaned)
            if length < 15:
                flags.append(f"too_short({length}ch)")
            elif length > 220:
                flags.append(f"too_long({length}ch)")
            sep = "，"
        else:
            words = len(cleaned.split())
            if words < 10:
                flags.append(f"too_short({words}w)")
            elif words > 180:
                flags.append(f"too_long({words}w)")
            sep = ", "

        if flags:
            issues.append((str(img), flags))
            if "refusal_detected" in flags:
                continue  # 拒答样本禁止导出

        final_text = f"{trigger}{sep}{cleaned}" if trigger else cleaned
        if write_txt:
            img.with_suffix(".txt").write_text(final_text, encoding="utf-8")
        passed += 1

    print(f"Scanned: {total} | Exportable: {passed} | Flagged: {len(issues)}")
    for path, flags in issues[:50]:
        print(f"  [FLAG] {path} -> {', '.join(flags)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True, help="已标注图片根目录")
    parser.add_argument("--trigger", type=str, default="xyz_style", help="句首风格触发词")
    parser.add_argument("--lang", choices=["zh", "en"], default="zh", help="标注语种")
    parser.add_argument("--write-txt", action="store_true", help="是否实际写出同名 .txt")
    args = parser.parse_args()
    inspect_and_export(args.src, args.trigger, args.lang, args.write_txt)
```

### 上训前最终核对 Checklist

- [ ] 数据集已剔除全部字幕、台标、黑边、崩坏帧，且含 15%~25% 纯场景空镜
- [ ] 单部作品占比 ≤ 20%，画风聚类一致，无冲突流派混杂
- [ ] 已跑过 50 张小样本人工验收，确认无作品名、角色名、画风词和情绪脑补
- [ ] 详细版（60%~70%）与简洁短句版（30%~40%）比例合理，单条未超长度红线
- [ ] 质检脚本已拦截 100% 的 VLM 拒答和空标注，并统一将触发词拼接在句首
- [ ] 训练配置文件中已确认**关闭 `shuffle_caption`**，并设置 `caption_dropout = 0.05 ~ 0.1`
