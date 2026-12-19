# 精简标注示例

单张返回一个纯 JSON 对象，多张按输入顺序返回同构 JSON 数组。下列样例均遵守 `references/annotation.schema.json`（固定 7 字段：不含 `image_id`、`flags`、`uses`；新增硬伤黑名单 `fatal_defect`，三档 `decision` 与档位严格一一对应：S/A 保留、B/C 复核、D 排除）。

## 多角色不同画风同框（A · 保留）

未命中硬伤黑名单，按六维加权计算：`15×(4+4+3+3) + 20×(4+3) = 350`，`87.5` 向上取整为 `88`（A 档 → 保留）。前景主角与旁侧小人画风不同，按角色分别交代比例与表现，再单独写背景。

```json
{
  "caption": "画面中央是常规比例的绿发少女，穿黄色外套，低垂着眼睑，双手托起一本摊开的书。右上角浮着一个头大身小的 Q 版小人，双眼眯成两个尖角，圆团状的双手贴在脸侧；背景为浅蓝色，散落着白色星点光斑。",
  "fatal_defect": false,
  "scores": {"clarity": 4, "cleanliness": 4, "style": 3, "structure": 4, "composition": 3, "information": 3},
  "total_score": 88,
  "grade": "A",
  "decision": "保留",
  "reason": "常规主角的读书姿态与旁侧 Q 版小人的简化手势区分清楚，画面干净。"
}
```

## 动作帧带多行字幕且严重遮挡主体（D · 排除 · 硬伤一票否决）

底部三排外加对白字幕直接横跨人物躯干和核心动作区域，遮挡严重，命中硬伤黑名单（`fatal_defect = true`），一票否决直接记 `0` 分（D 档 → 排除）。六项 `scores` 仍如实保留客观观察分，方便判断是否值得寻找无字源；外加字幕不写进 `caption`，只在 `reason` 中说明。

```json
{
  "caption": "低角度仰拍，一名黑短发人物身穿红色背心向右前方冲刺，咬紧牙关，一只拳头向前猛挥。颧骨下方以粗重排线压出深阴影，肩头映着醒目的橙色亮边，画面左侧拖出大片浅色速度线。",
  "fatal_defect": true,
  "scores": {"clarity": 4, "cleanliness": 1, "style": 4, "structure": 3, "composition": 4, "information": 3},
  "total_score": 0,
  "grade": "D",
  "decision": "排除",
  "reason": "命中外加字幕黑名单：底部三排对白横跨躯干和跑道，严重遮挡主体，须另找无字帧。"
}
```

## 多行字幕位于底部边缘且遮挡不严重（B · 复核 · 不一票否决）

两行外加字幕仅压在画面底部空旷地面，未遮挡人物面部、躯干与关键道具，遮挡不严重，因此不触发一票否决（`fatal_defect = false`）。在 `cleanliness` 上如实扣至 `1` 分，按六维加权计算：`15×(4+3+4+3) + 20×(1+4) = 310`，`77.5` 向上取整为 `78`（B 档 → 复核）。

```json
{
  "caption": "仰面躺在灰白水泥地上的粉发少女双臂无力垂在身侧，身穿粉色运动外套、深灰百褶裙和黑色长袜，头顶别着蓝黄方块发饰，脸上露出融化般的橘色夸张失神表情。",
  "fatal_defect": false,
  "scores": {"clarity": 4, "cleanliness": 1, "style": 4, "structure": 3, "composition": 4, "information": 3},
  "total_score": 78,
  "grade": "B",
  "decision": "复核",
  "reason": "人物造型与夸张表情清楚，底部两行外加字幕仅落在下方空地、未遮挡主体，不作一票否决，建议复核或裁切处理。"
}
```

## 关键动作局部遮挡（B · 复核）

未命中硬伤黑名单，加权和 `15×(3+2+3+3) + 20×(4+3) = 305`，`76.25` 取整为 `76`（B 档 → 复核）。只写画面上确定的关系，不推断递杯方向，在 `reason` 中指出缺口。

```json
{
  "caption": "两人隔着桌面相对而坐，左侧人物穿蓝色长袖，右侧穿白色短袖。两人的手在桌面中央交叠在一起，下方露出一截黄色杯柄。",
  "fatal_defect": false,
  "scores": {"clarity": 3, "cleanliness": 4, "style": 3, "structure": 2, "composition": 3, "information": 3},
  "total_score": 76,
  "grade": "B",
  "decision": "复核",
  "reason": "桌面互动关系大致可见，但交叠的手指被遮挡，无法确认哪一只手握着杯柄。"
}
```

## 边缘偏糊与构图信息偏弱（C · 复核）

未命中硬伤黑名单，但边缘糊连且空间层次偏弱，加权和 `15×(2+2+2+2) + 20×(3+2) = 220`，得 `55`（C 档 → 复核）。

```json
{
  "caption": "灰暗走廊中一名穿深色制服的背影人物站在右侧墙边，四周墙面细节模糊，光源方向不明确。",
  "fatal_defect": false,
  "scores": {"clarity": 2, "cleanliness": 3, "style": 2, "structure": 2, "composition": 2, "information": 2},
  "total_score": 55,
  "grade": "C",
  "decision": "复核",
  "reason": "人物轮廓偏软且缺少明确层次与有效信息，建议人工确认是否保留。"
}
```

## 无有效训练内容 / 碎片帧（D · 排除 · 硬伤一票否决）

原图没有可复述的稳定学习目标，命中无有效训练内容黑名单（`fatal_defect = true`），`caption` 为 `null`，总分记 `0`（D 档 → 排除）。纯色底上有明确 Q 版小人、表情或物品时正常写 `caption` 并按六维评分。

```json
{
  "caption": null,
  "fatal_defect": true,
  "scores": {"clarity": 4, "cleanliness": 4, "style": 2, "structure": 1, "composition": 2, "information": 1},
  "total_score": 0,
  "grade": "D",
  "decision": "排除",
  "reason": "命中无有效训练内容黑名单：原图只剩互不相连的色块碎片，无法辨认对象或稳定图案。"
}
```

## 图片读取失败（复核）

未看见图像时保留全部 7 个字段，`caption`、`fatal_defect`、`scores` 六项、`total_score` 和 `grade` 统一填 `null`，不给零分，去向为 `复核`。

```json
{
  "caption": null,
  "fatal_defect": null,
  "scores": {"clarity": null, "cleanliness": null, "style": null, "structure": null, "composition": null, "information": null},
  "total_score": null,
  "grade": null,
  "decision": "复核",
  "reason": "图片解码失败，无法判读画面内容，需要重新取得原图。"
}
```
