# Task <id>：<一句话>

Owner: DeepSeek / Claude / Kimi
Stage: plan / prototype / implement / review / integrate
Branch: plan/<id> | impl/<id> | ui/<id> | task/<id>
Base commit: <sha>

## 目标

## 不在范围内

## 输入与证据

- 相关文件：
- 数据/截图：
- 现有实验/结论：

## 约束

- 接口/坐标/单位：
- 硬件/时间：
- 不能改的文件：

## 完成定义

（这是任务完成条件，不是验收阈值；验收阈值由书豪确认。）

## 测试/检查命令

```bash
CLAIRE_PY=D:/Dev/maybe-useful/recognition/.venv/Scripts/python.exe
PYTHONPATH=. "$CLAIRE_PY" -B -m unittest discover -s tests -t . -v
```

## 交接

- 下一位：Claude / GPT / Kimi / DeepSeek
- 需要对方只回答的一个问题：
- 审查所需 commit SHA：
