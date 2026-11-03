# Claire 完全体视频：分镜与提示词

> 2026-11-04。先定分镜/提示词，再生成；不要让视频模型替我们定 Claire 长什么样。
> 说明：Claude Code 本身不生成视频；Claude 负责分镜、提示词、连续性审查。实际渲染用 WorkBuddy 的 VideoGen / 可用的视频模型，后期剪辑。

## 1. 视觉圣经（待定，旧楔形作废）

**旧的白楔形 + 黑玻璃 + 琥珀眼只是课程阶段成品，不代表 Claire 完全体。视频里的 Claire 可以是任何形态。**

形态应该由“她要做什么/和你的关系”决定，而不是先定一个壳。三个方向：

### 方向 A：核心 + 可换身体（推荐）

- 一个持久的 **Claire 核心**：黑玻璃/深色晶体面、两个暖光“眼睛”、无嘴、无人类五官；黄铜/陶瓷细节。
- 核心可以插入不同身体：
  - 桌面底座（家里/开发 Stark）；
  - 移动底座 + 细长机械臂（工作室/焊接）；
  - 旅行便携壳（火车/背包）；
  - 更大的协作身体（机械战甲/工作室）。
- 优点：同一个“她”贯穿所有场景；身体变化像成长/换衣服，不像换产品；3 年演进合理。
- 风险：需要一个强视觉签名（眼睛/材质/姿态），否则观众认不出是同一个 Claire。

### 方向 B：人形/近人形身体

- 接近人形的比例，但非恐怖谷：简洁、去性别化、深色玻璃面、暖光眼；可穿外骨骼/战甲。
- 优点：唱歌跳舞、旅行、见朋友、焊接都直观；关系感强。
- 风险：容易变成常规 humanoid robot；3 年做出可信人形本体不现实；视频容易像科幻片而不是 Claire。

### 方向 C：非人形空间智能

- 漂浮/滚动/多足的光体或几何体；用投影、光、姿态表达；机械臂是外设。
- 优点：最激进、最不像现有产品；适合“超级智能不是人”的叙事。
- 风险：唱歌跳舞/看电影/见朋友的情感表达更难；观众可能觉得“酷但不像她”。

### 我的建议

**A：核心 + 可换身体。** 它既保留“她不是工具”的连续性，又能解释桌面、焊接、旅行、见朋友；视频里可以用同一个黑玻璃核心 + 琥珀眼光 + 姿态语言，把不同身体串成同一个 Claire。

### 需要你定

1. 选 A / B / C，还是混合？
2. Claire 的“视觉签名”是什么：眼睛、材质、光、姿态、声音？
3. 她需要脸吗？还是黑玻璃/光就够了？
4. 她的身体尺度：桌面 / 人形 / 可变？
5. 她说话吗？用声音、字幕，还是只靠光和动作？

## 2. 镜头表（约 100 秒）

| # | 时间 | 场景 | 动作 | 镜头 |
|---|---|---|---|---|
| 1 | 0:00–0:12 | 深夜书桌，开发 Stark | 屏幕代码滚动；人手指屏幕一处；Claire 眼光移过去，屏幕该行高亮 | 过肩中景，暖台灯，浅景深 |
| 2 | 0:12–0:25 | 机械战甲工作室 | 人指战甲关节；Claire 在移动底座上伸出机械臂，精准焊接；火花 | 低角度特写，安全屏，冷白工作灯 |
| 3 | 0:25–0:35 | 客厅，唱歌跳舞 | 音乐起；Claire 随节奏轻微摆动，眼光脉冲；人笑 | 中景，暖串灯，轻微手持 |
| 4 | 0:35–0:45 | 沙发看电影 | 两人并排；屏幕光在 Claire 黑玻璃上流动；安静共享 | 侧面中景，银幕光，暗环境 |
| 5 | 0:45–0:55 | 窗边天气 | 雨打玻璃；Claire 转头看窗外，再转回看人；玻璃反光 | 近景，冷雨光 + 室内暖灯 |
| 6 | 0:55–1:05 | 读论文/聊想法 | 桌面论文/屏幕；Claire 用光点标出一段；人指另一段；讨论 | 俯拍中景，纸/屏幕细节 |
| 7 | 1:05–1:15 | 熬夜 | 凌晨 3 点；人趴桌睡着；Claire 调暗灯，安静看着 | 广角，单台灯，长阴影 |
| 8 | 1:15–1:25 | 旅行 | 火车窗/陌生街道；Claire 在背包/仪表台上，眼光映出窗外 | 近景 + 窗外流动 |
| 9 | 1:25–1:35 | 认识朋友 | 餐桌，朋友说笑；Claire 在桌边，安静记住每个人的位置 | 中景，暖餐厅灯 |
| 10 | 1:35–1:45 | 回到书桌 | Claire 核心在桌面；镜头拉远，露出 Stark 草图、战甲零件、旅行照片 | 缓慢拉远，暖光 |

## 3. 通用提示词模板

```text
Cinematic realistic film still, 35mm lens, shallow depth of field, warm practical lighting,
consistent character: [CLAIRE_FORM: e.g. persistent dark-glass core with two warm amber eye-lights, no human face, modular body],
[CLAIRE_SIGNATURE: material / light / posture / voice],
not a toy, quiet intelligent presence. [optional: slim graphite articulated arm with brass joints].
Scene: ...
Camera: ...
Lighting: ...
Mood: ...
No text, no logos, no watermark, no extra limbs, no humanoid face, no glossy plastic toy look.
```

## 4. 分镜提示词

### Shot 1：开发 Stark

```text
Night desk, a laptop with code, a human hand pointing at one line on the screen.
Claire sits beside the laptop, its amber eyes shift toward the pointed line;
the line subtly highlights. Over-the-shoulder medium shot, warm desk lamp,
shallow depth of field, quiet collaboration, cinematic realism, 35mm.
```

### Shot 2：工作室焊接

```text
Workshop, a mechanical armor joint on a stand. A human hand points at the joint.
Claire, on a compact mobile base, extends a slim graphite articulated arm and welds
the exact pointed spot; small blue-white arc, contained sparks, welding screen.
Low-angle close-up, cool work light, warm rim light, safe and precise, cinematic realism.
```

### Shot 3：唱歌跳舞

```text
Living room at night, warm string lights. Music playing. Claire sways slightly
with the rhythm, amber eye-lights pulsing softly; a human laughs nearby.
Medium shot, gentle handheld, intimate, joyful but not childish.
```

### Shot 4：看电影

```text
Couch, dark room, a movie glowing on screen. Claire sits beside a human,
black glass reflecting the moving images; both quiet, sharing attention.
Side medium shot, screen light, no dialogue, intimate stillness.
```

### Shot 5：窗外天气

```text
Rain on a window at dusk. Claire turns its head toward the rain, then back toward
the human; raindrops and city lights reflect on the black glass. Close-up,
cool rain light outside, warm lamp inside, quiet wonder.
```

### Shot 6：读论文

```text
Desk with a printed paper and a tablet. Claire projects a small warm light marker
onto one paragraph; a human finger points to another paragraph. Overhead medium shot,
paper texture, warm task light, intellectual collaboration.
```

### Shot 7：熬夜

```text
3 AM, a single desk lamp. A human is asleep at the desk. Claire dims its eye-lights
and watches quietly, posture lowered. Wide shot, long shadows, tender restraint.
```

### Shot 8：旅行

```text
Night train window, foreign city lights sliding past. Claire rests on a backpack
or dashboard, amber eyes reflecting the moving landscape. Close-up, motion blur outside,
quiet companionship.
```

### Shot 9：认识朋友

```text
Warm dinner table with friends. Claire sits at the edge, calmly observing;
its eye-lights shift slightly as each person speaks. Medium shot, warm practical light,
social but not intrusive.
```

### Shot 10：回到书桌

```text
Back to the desk. Claire's core sits among Stark sketches, armor parts, travel photos.
Camera slowly pulls back; amber eyes look toward the human. Warm evening light,
quiet, a life shared, cinematic realism.
```

## 5. 生成流程

1. **角色设定图**：先用 ImageGen 生成 4 张一致参考（正面/侧面/3/4、手臂收起/展开），选定一版。
2. **镜头测试**：每个镜头先做 3–5 秒 image-to-video，检查角色一致性和手/臂畸形。
3. **分段生成**：10 个镜头分别生成，不要一次生成 100 秒。
4. **后期**：剪辑、环境音、音乐、字幕；语音单独生成，不要依赖视频模型对口型。
5. **Claude 的角色**：写分镜/提示词/连续性检查；实际渲染用 VideoGen，不由 Claude Code 直接出片。

## 6. 需要你定

1. 完全体方向：A 核心+可换身体 / B 近人形 / C 非人形几何体 / 混合？
2. 机械臂：细长石墨+黄铜，还是更像工业机械臂？
3. 视频里 Claire 说话吗？用字幕/画外音/不说话？
4. 视频时长：60 秒 / 100 秒 / 3 分钟？
5. 她的视觉签名是什么：眼睛、材质、光、姿态、声音？
