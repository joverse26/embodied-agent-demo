# Embodied Multimodal Agent Demo

面向具身智能机器人大脑开发的轻量级多模态 Agent 框架（支持跨平台开发：Windows 仿真/Mock 验证 -> Ubuntu ROS 2 / MicroDuck / ORCA Hand 实机/仿真接入）。

## 核心特性
- **Tool Calling 任务规划**：将自然语言指令与视觉状态转化为结构化机器人动作调用与回执闭环。
- **异步状态机与语音打断**：基于 `asyncio` 实现 `IDLE / PLANNING / EXECUTING / INTERRUPTED` 状态流转与任务即时取消。
- **逐轮结构化日志与评测**：自动记录每轮模型输出、Tool Call 参数、设备回执及端到端时延（JSONL 格式），支持自动化批量评测。

## 快速开始
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux:   source .venv/bin/activate
pip install -r requirements.txt
python run_eval.py
```
