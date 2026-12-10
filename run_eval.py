import asyncio
import json
from pathlib import Path

from agent_core import EmbodiedAgent
from robot_adapter import MockRobotAdapter


async def run_evaluation() -> None:
    log_file = Path("logs/eval_turns.jsonl")
    if log_file.exists():
        log_file.unlink()

    robot = MockRobotAdapter()
    agent = EmbodiedAgent(robot=robot, log_path=str(log_file), use_llm_api=False)

    print("=== 1. 运行常规多轮指令测试 ===")
    normal_cases = [
        "请移动到桌子旁边",
        "帮我拿起桌上的红色杯子",
        "去拿一下蓝色积木",
        "帮我拿一下不存在的香蕉",
    ]
    for idx, text in enumerate(normal_cases, start=1):
        res = await agent.handle_instruction(idx, text)
        print(f"[Turn {idx}] '{text}' -> {res['receipt']['status']} ({res['metrics_ms']['e2e_latency_ms']} ms)")

    print("\n=== 2. 运行异步语音打断测试 ===")
    task1 = asyncio.create_task(agent.handle_instruction(5, "请移动到桌子旁边"))
    await asyncio.sleep(0.4)  # 动作执行到一半时触发新语音打断
    res_interrupt = await agent.handle_instruction(6, "停下，改成拿红色杯子")
    res_task1 = await task1
    print(f"[Turn 5 被打断任务] status={res_task1['receipt']['status']} | detail={res_task1['receipt']['detail']}")
    print(f"[Turn 6 新插入任务] status={res_interrupt['receipt']['status']} | {res_interrupt['metrics_ms']['e2e_latency_ms']} ms")

    # 汇总日志指标
    records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    total = len(records)
    success_cnt = sum(1 for r in records if r["receipt"]["success"])
    avg_e2e = sum(r["metrics_ms"]["e2e_latency_ms"] for r in records) / total
    print(f"\n=== 评测汇总 (日志已保存至 {log_file}) ===")
    print(f"总轮次: {total} | 成功执行: {success_cnt} | 平均端到端耗时: {avg_e2e:.2f} ms")


if __name__ == "__main__":
    asyncio.run(run_evaluation())
