import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class ActionReceipt:
    """机器人动作执行回执"""
    success: bool
    status: str
    detail: str
    extra: Dict[str, Any] | None = None


class BaseRobotAdapter(ABC):
    """机器人接口抽象基类：Windows 用 Mock/MuJoCo，Ubuntu 替换为 ROS 2 / MicroDuck"""

    @abstractmethod
    async def get_observation(self) -> Dict[str, Any]:
        """获取当前视觉描述/状态"""
        pass

    @abstractmethod
    async def move_to(self, target: str, speed: float = 0.5) -> ActionReceipt:
        """移动/导航到目标位置"""
        pass

    @abstractmethod
    async def grasp_object(self, object_name: str) -> ActionReceipt:
        """抓取指定物体"""
        pass

    @abstractmethod
    async def stop_all(self) -> ActionReceipt:
        """紧急停止/打断当前动作"""
        pass


class MockRobotAdapter(BaseRobotAdapter):
    """Windows 端纯软件仿真适配器，用于验证异步打断与 Agent 闭环"""

    def __init__(self) -> None:
        self.position = "origin"
        self.holding: str | None = None

    async def get_observation(self) -> Dict[str, Any]:
        await asyncio.sleep(0.05)
        return {
            "position": self.position,
            "holding": self.holding,
            "visible_objects": ["red_cup", "blue_block", "table"],
        }

    async def move_to(self, target: str, speed: float = 0.5) -> ActionReceipt:
        duration = max(0.3, 1.0 / max(speed, 0.1))
        try:
            await asyncio.sleep(duration)
            self.position = target
            return ActionReceipt(
                success=True,
                status="completed",
                detail=f"Arrived at {target}",
            )
        except asyncio.CancelledError:
            # 模拟打断后立刻刹车回滚状态
            return ActionReceipt(
                success=False,
                status="interrupted",
                detail=f"Move to {target} cancelled safely at {self.position}",
            )

    async def grasp_object(self, object_name: str) -> ActionReceipt:
        try:
            await asyncio.sleep(0.8)
            if object_name not in ["red_cup", "blue_block"]:
                return ActionReceipt(
                    success=False,
                    status="failed",
                    detail=f"Object '{object_name}' not graspable or not found",
                )
            self.holding = object_name
            return ActionReceipt(
                success=True,
                status="completed",
                detail=f"Grasped {object_name}",
            )
        except asyncio.CancelledError:
            return ActionReceipt(
                success=False,
                status="interrupted",
                detail=f"Grasp '{object_name}' cancelled safely",
            )

    async def stop_all(self) -> ActionReceipt:
        return ActionReceipt(
            success=True,
            status="stopped",
            detail=f"Stopped at {self.position}",
        )
