# Claire 完全体视频：分镜与提示词

> 2026-11-04。先定分镜/提示词，再生成；不要让视频模型替我们定 Claire 长什么样。
> 说明：Claude Code 本身不生成视频；Claude 负责分镜、提示词、连续性审查。实际渲染用 WorkBuddy 的 VideoGen / 可用的视频模型，后期剪辑。

## 1. 视觉圣经：分布式 Claire（Jarvis 式）

**旧的白楔形作废。Claire 不局限于一种形态。**

她不是“一个机器人”，而是**一个可以住在不同设备里的存在**：

- 桌面摆件（宿舍/书桌）
- 细长机械臂（工作室/焊接）
- AR 眼镜（出门/旅行）
- 床头灯/音箱（卧室）
- 手机/屏幕（随时）
- 更大的协作身体（机械战甲/工作室）

### 视觉签名（书豪 2026-11-04 定）

- **颜色**：Claude 色系——暖象牙白、陶土/珊瑚橙、深炭黑；具体形状不限。
- **声音**：甜美女声；她说话，否则没法聊天、看电影、一起造东西。
- **脸**：不需要真实人脸；有表情即可（光、姿态、屏幕/投影的抽象表情）。
- **形态**：床头/桌面可以是楔形；未来不一定是固定身体，可能调用空间摄像头、卫星或其他设备；先循序渐进，一开始不要太激进。
- **识别**：靠颜色和声音认出是同一个 Claire，而不是靠同一个壳。

### 原生视觉怎么表现

- 每个设备都有摄像头；她通过设备的眼睛看世界；
- 未来她不一定有自己的摄像头，可以调用空间摄像头、卫星或其他设备；视频先循序渐进，从桌面/床头/机械臂开始；
- 不是“调用天气 API”，而是真的看见窗外下雨；
- 不是“识别杯子”，而是看见你指的地方、你手上的活、你的表情；
- 镜头要多次给“设备上的摄像头/光点”特写，让观众知道她在看。

### 需要你定

1. 视觉签名选什么：琥珀光 / 黄铜环 / 声音 / 别的？
2. 她在 AR/桌面需要“脸”吗？还是只有光和姿态？
3. 设备清单：桌面、机械臂、AR 眼镜、床头、手机，是否都出现？
4. 视频里说话吗？画外音/字幕/不说话？
5. 请提供一张**你宿舍桌面的真实照片**，第一个镜头用真实场景打底。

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

## 2.1 每个镜头由哪个设备承载

| # | 场景 | Claire 所在的设备 |
|---|---|---|
| 1 | 开发 Stark | 桌面摆件（用真实宿舍桌面照片） |
| 2 | 焊接战甲 | 机械臂/移动底座 |
| 3 | 唱歌跳舞 | 床头音箱/桌面设备，灯光随节奏 |
| 4 | 看电影 | 桌面小设备/投影，黑玻璃反光 |
| 5 | 窗外天气 | 窗边设备（摄像头真的看窗外） |
| 6 | 读论文 | 桌面摆件 + 屏幕/投影 |
| 7 | 熬夜 | 床头灯/桌面设备 |
| 8 | 旅行 | AR 眼镜 / 便携设备 |
| 9 | 认识朋友 | 手机/桌面设备在桌边 |
| 10 | 回到书桌 | 桌面摆件，镜头拉远 |

形态可以变，**琥珀光/黄铜环/声音/移动方式**不变。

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

## 5. 生成流程（Claude 导演 → GPT-6 Astra 渲染）

1. **Claude Opus 5.5 做导演**：定分镜、镜头时长、视觉签名、连续性规则；输出给 GPT-6 Astra 的 shot prompt。
2. **GPT-6 Astra 渲染**：每个镜头 3–6 秒，分段生成；不要一次生成 100 秒。
3. **角色一致性**：每段 prompt 都带同一段视觉签名（Claude 色系 + 甜美女声 + 表情方式）；设备形态可变，签名不变。
4. **真实场景打底**：第一个镜头用书豪宿舍桌面的真实照片做 image-to-video/reference，不要凭空造一个“科技感房间”。
5. **后期**：剪辑、环境音、音乐、字幕；语音单独生成，不依赖视频模型对口型。
6. **Claude 的边界**：Claude 不直接渲染视频；它指挥 GPT-6 Astra，并检查生成结果是否偏离视觉圣经。

## 6. 待补素材（视频不急，最后做）

1. **宿舍桌面真实照片**：第一个镜头打底；请发原图。
2. **设备清单确认**：桌面、机械臂、AR 眼镜、床头、手机，是否都出现；顺序可后定。
3. **声音参考**：甜美女声；有喜欢的音色/语速可以给样例。
4. **具体形状**：先不锁；楔形可用于床头/桌面，其他设备按场景设计。
5. 视频时长：**约 2 分钟**；最后所有技术/叙事清晰后再生成，避免反复重做。

视频不是当前关键路径；先把“第一触发”实验跑通。

