import asyncio
import json
import os
import time
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from robot_adapter import ActionReceipt, BaseRobotAdapter


class AgentState(str, Enum):
    IDLE = "IDLE"
    PLANNING = "PLANNING"
    EXECUTING = "EXECUTING"
    INTERRUPTED = "INTERRUPTED"


class EmbodiedAgent:
    """具身智能大脑核心：支持 Tool Calling、异步语音打断、逐轮 JSONL 日志"""

    def __init__(
        self,
        robot: BaseRobotAdapter,
        log_path: str = "logs/eval_turns.jsonl",
        use_llm_api: bool = False,
    ) -> None:
        self.robot = robot
        self.state = AgentState.IDLE
        self.current_task: Optional[asyncio.Task] = None
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.use_llm_api = use_llm_api
        self.history: List[Dict[str, Any]] = []

    def _write_turn_log(self, record: Dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    async def _plan_action(self, user_text: str, obs: Dict[str, Any]) -> Dict[str, Any]:
        """
        任务规划：默认使用规则 Mock，配置 OPENAI_API_KEY 且 use_llm_api=True 时可接入真实 VLM/LLM。
        """
        if self.use_llm_api and os.getenv("OPENAI_API_KEY"):
            from openai import AsyncOpenAI

            client = AsyncOpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            )
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "move_to",
                        "description": "移动机器人到指定目标位置",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "target": {"type": "string"},
                                "speed": {"type": "number"},
                            },
                            "required": ["target"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "grasp_object",
                        "description": "抓取视野中的物体",
                        "parameters": {
                            "type": "object",
                            "properties": {"object_name": {"type": "string"}},
                            "required": ["object_name"],
                        },
                    },
                },
            ]
            resp = await client.chat.completions.create(
                model=os.getenv("VLM_MODEL", "gpt-4o-mini"),
                messages=[
                    {
                        "role": "system",
                        "content": f"你是具身机器人大脑。当前环境观测: {json.dumps(obs, ensure_ascii=False)}",
                    },
                    {"role": "user", "content": user_text},
                ],
                tools=tools,
            )
            msg = resp.choices[0].message
            if msg.tool_calls:
                tc = msg.tool_calls[0]
                return {
                    "tool": tc.function.name,
                    "args": json.loads(tc.function.arguments),
                    "raw_model": msg.content or tc.function.name,
                }
            return {"tool": "noop", "args": {}, "raw_model": msg.content}

        # 本地无 API 时的轻量模拟推理（方便离线跑通异步状态机与日志）
        await asyncio.sleep(0.15)
        if "杯子" in user_text or "red_cup" in user_text:
            return {"tool": "grasp_object", "args": {"object_name": "red_cup"}, "raw_model": "call grasp_object(red_cup)"}
        if "积木" in user_text or "blue_block" in user_text:
            return {"tool": "grasp_object", "args": {"object_name": "blue_block"}, "raw_model": "call grasp_object(blue_block)"}
        if "桌子" in user_text or "table" in user_text:
            return {"tool": "move_to", "args": {"target": "table", "speed": 0.5}, "raw_model": "call move_to(table)"}
        if "停" in user_text or "stop" in user_text.lower():
            return {"tool": "stop_all", "args": {}, "raw_model": "call stop_all()"}
        return {"tool": "grasp_object", "args": {"object_name": "unknown_item"}, "raw_model": "call grasp_object(unknown_item)"}

    async def interrupt_current(self) -> None:
        """语音打断：取消正在执行的异步动作并复位状态"""
        if self.current_task and not self.current_task.done():
            self.state = AgentState.INTERRUPTED
            self.current_task.cancel()
            try:
                await self.current_task
            except asyncio.CancelledError:
                pass
            await self.robot.stop_all()
            self.state = AgentState.IDLE

    async def handle_instruction(self, turn_id: int, user_text: str) -> Dict[str, Any]:
        """处理单轮多模态指令并记录端到端耗时与回执"""
        if self.state == AgentState.EXECUTING:
            await self.interrupt_current()

        t_start = time.perf_counter()
        self.state = AgentState.PLANNING
        obs = await self.robot.get_observation()

        t_plan_start = time.perf_counter()
        plan = await self._plan_action(user_text, obs)
        plan_latency_ms = (time.perf_counter() - t_plan_start) * 1000

        self.state = AgentState.EXECUTING
        t_exec_start = time.perf_counter()
        receipt: ActionReceipt

        async def _execute() -> ActionReceipt:
            tool = plan["tool"]
            args = plan["args"]
            if tool == "move_to":
                return await self.robot.move_to(**args)
            if tool == "grasp_object":
                return await self.robot.grasp_object(**args)
            if tool == "stop_all":
                return await self.robot.stop_all()
            return ActionReceipt(success=False, status="noop", detail="No executable tool matched")

        self.current_task = asyncio.create_task(_execute())
        try:
            receipt = await self.current_task
        except asyncio.CancelledError:
            receipt = ActionReceipt(success=False, status="interrupted", detail="Cancelled by new instruction")

        exec_latency_ms = (time.perf_counter() - t_exec_start) * 1000
        e2e_latency_ms = (time.perf_counter() - t_start) * 1000
        self.state = AgentState.IDLE

        record = {
            "turn_id": turn_id,
            "user_text": user_text,
            "observation": obs,
            "plan": plan,
            "receipt": {
                "success": receipt.success,
                "status": receipt.status,
                "detail": receipt.detail,
            },
            "metrics_ms": {
                "plan_latency_ms": round(plan_latency_ms, 2),
                "exec_latency_ms": round(exec_latency_ms, 2),
                "e2e_latency_ms": round(e2e_latency_ms, 2),
            },
        }
        self._write_turn_log(record)
        return record
