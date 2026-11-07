# Claire 当前状态

> **2026-11-07 11:00：实验正式进入执行阶段。协议/报告/论文骨架已定，采集脚本已就绪。**
> 11/7 采固定测试集 + pilot；11/8 主随机经验 + True/None/Shuffle；11/9 冻结；11/10 下午报告。
> 主线文档：`docs/实验方案-正式.md`、`docs/实验讲解手册.md`、`docs/自动化与自主探索.md`、`docs/舞台演示-v1.md`、`docs/报告-课堂版-v1.md`、`docs/论文骨架-v1.md`、`docs/论文对照-WorldModels.md`。

> 更新：2026-11-02 20:40。此文件只记事实，不记愿望。

## 已确认

- 展示：2026-11-12 下午。
- **唯一核心：自运动下的世界锁定记忆。** 相机随单轴 Pan 头转动，静止物体在画面中移动，系统仍把物体保持在世界坐标中；俯仰固定。
- 三幕展示：世界锁定 → 像素锁定对照 → 短暂遮挡后重定位。
- 运动预测、在线学习、手部意图、多目标、语言、情绪、折叠臂全部后续。
- 验收阈值尚未由书豪逐条确认，当前没有量化判据生效。
- 硬件已下单，预计 11/4 全部到货；成品云台因北京航模管控作废，改为 3D 打印单轴 Pan。

## 已完成

- `claire/belief.py`：带时间戳的对象信念；本期只复用 `hold`，不做预测宣传。
- `claire/geometry.py`：像素↔世界方位角/俯仰角、两轴头姿态旋转、姿态单应。
- `claire/ego_motion.py`：自身运动补偿与残差运动高亮；静止世界抵消，环境运动画框。
- `claire/visualization.py`：实时画面上的信念叠加，AR 语义层。
- `claire/recording.py`：会话 metadata / frames.jsonl / events.jsonl / summary.json。
- `claire/world_lock.py`：已知头部姿态下的世界锁定对象记忆，以及像素锁定对照基线。
- `run_ego.py`：实时 Ego 高亮入口，可接头部串口；已验证 10 帧摄像头读取与记录。
- `experiments/head_motion.py`：合成头动对照，已生成 `artifacts/head_motion_demo.mp4`。
- `experiments/ego_motion_demo.py`：合成 Ego 高亮对照，已生成 `artifacts/ego_motion_demo.mp4`。
- `firmware/claire_head/claire_head.ino`：最小头部固件（支持两轴，本期只接 Pan）；处理目标角、限位、平滑运动和时间戳状态。
- `devices/head_client.py`：PC 串口协议与状态解析。
- `FUTURE.md`：P1–P10 痛点、数据字段、Stark 长线路线（RSI 不在本课程）。
- `docs/报告与展示.md`：60 秒脚本、论文锚点、项目路径、资金用途、预期提问。
- `hardware/pan_base.scad` / `pan_base_print.stl` / `pan_horn.stl` / `camera_adapter.stl`：3D 打印单轴 Pan 云台与 32×32 相机转接板；已用 OpenSCAD 导出，STL 水密，底座已翻面免支撑。
- **世界锁定合成实验**：240 帧、0.8px 噪声、pan ±28°；全部帧 world 0.165° / pixel 2.030°，遮挡段 world 0.040° / pixel 12.142°。数据在 `artifacts/world_lock_synthetic.csv`，说明见 `docs/研究日志.md`。
- **姿态误差可观测性实验**：恒定 2° 姿态偏差时，可见段叠加误差仍为 0.00px，但世界角误差 2.00°；100ms 延迟遮挡段叠加 2.62px。结论：叠加贴合不能证明世界坐标正确，标定必须有独立参照。
- **硬件/环境（2026-11-05）**：ESP32 COM4（CH343）、MF200 摄像头 index 1（1080p）、内置摄像头 index 0（720p）；Arduino IDE 2.3.10 便携版在 `D:/Apps/Arduino IDE`；ESP32 核心 3.3.10-cn + ESP32Servo 3.2.1 已装；固件已上传，`?` 回 `S,...` 正常。PyTorch 2.11+cu128 可用（RTX 5070 8GB），timm 1.0.31/scikit-learn 1.9.1 已装。pybullet fallback 因缺 MSVC 构建工具未装。
- 工作区已归档清理：旧外壳/预测/手部/多目标/旧固件移出到 `D:/Dev/maybe-useful/_archive/recognition-legacy-2026-11-02/`；当前只保留世界锁定链路。
- 32 项单元测试全部通过。
- Python 3.12 `.venv` 已建立，NumPy 2.5.4 / OpenCV 5.0.0 / pyserial 3.5。

## 实测问题

- 内置摄像头最初只返回恒定灰帧；11/2 00:05 复查，预热后已能出真实画面，但偏暗、雾感强、逆光明显。可用于检测开发，不能替代移动头。
- Ego 合成测试：头动但静态背景时残差低于 2% 像素；独立运动方块被合并为一个高亮框。
- `run_ego.py` 实时冒烟：10 帧读取与数据记录通过；暗光画面中人物运动被高亮。
- 北京对“航模/无人机云台”发货受限，原 19×19 云台作废；改为学校 3D 打印单轴 Pan 底座，STL 已生成并检查水密。
- 3D 打印件尚未实机打印/装配；孔距和舵机尺寸需到货后复核。
- 世界锁定与像素锁定目前只有合成验证，**尚未在真实云台和相机上验证**。
- 头部固件与串口协议已通过软件测试，尚未烧录真实 ESP32。

## 下一步（严格按顺序）

1. 打印底座/转盘/相机转接板；到货后复核舵机耳片孔距和相机孔距。
2. 装配单轴 Pan：舵机从底座下方装入，M2 固定，转盘上相机。
3. 烧录 `firmware/claire_head`，先只测 Pan 轴、限位、独立供电与串口时间戳。
4. 标定 FOV、舵机零位/方向、曝光与角度时间同步；**先做独立角度参照（E0）**，否则叠加贴合无法证明世界角正确。
5. 真实静态物体实验：world lock vs pixel lock，同时记录世界角误差和叠加误差（E1）。
6. 根据 E1 误差来源决定下一步：姿态误差（P2）→ IMU/时间同步；边缘误差（P4）→ 镜头标定；遮挡后漂移（P1）→ 才考虑预测。
7. 用 `run_ego.py --record` 和 `world_lock_synthetic` 的数据格式积累会话。

## 当前唯一风险原则

不把识别、预测、机械、学习同时调。任何问题先隔离：**检测归检测，姿态归姿态，世界坐标归世界坐标，机械归机械。**
