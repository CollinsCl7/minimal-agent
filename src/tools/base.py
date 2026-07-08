"""工具基类与注册中心。

定义了 Tool 数据模型和 ToolRegistry 注册/执行机制。
每个工具包含名称、描述、参数 JSON Schema 和执行函数。
"""

import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)


class Tool:
    """工具定义。

    Attributes:
        name: 工具唯一名称，LLM 通过名称决策调用哪个工具。
        description: 工具功能描述，帮助 LLM 理解何时使用。
        parameters: JSON Schema 格式的参数定义。
        func: 实际执行函数，接收关键字参数，返回字符串结果。
    """

    def __init__(
        self,
        name: str,
        description: str,
        parameters: dict,
        func: Callable[..., str],
    ):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.func = func

    def to_openai_schema(self) -> dict:
        """转换为 OpenAI function calling 兼容的 tool 定义。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def execute(self, **kwargs) -> str:
        """执行工具，返回字符串结果。异常会被捕获并作为错误消息返回。"""
        try:
            logger.info(f"执行工具: {self.name}({kwargs})")
            result = self.func(**kwargs)
            logger.info(f"工具结果: {self.name} -> {result[:200]}")
            return str(result)
        except Exception as e:
            error_msg = f"工具执行失败: {type(e).__name__}: {e}"
            logger.error(error_msg)
            return error_msg


class ToolRegistry:
    """工具注册中心。

    管理所有已注册的工具，提供注册、查询、执行功能。
    线程不安全，仅在主线程使用。

    Usage:
        registry = ToolRegistry()
        registry.register(calculator_tool)
        schemas = registry.get_openai_schemas()
        result = registry.execute("calculator", expression="1+1")
    """

    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """注册一个工具。同名工具会被覆盖。"""
        if tool.name in self._tools:
            logger.warning(f"工具 '{tool.name}' 已存在，将被覆盖")
        self._tools[tool.name] = tool
        logger.info(f"注册工具: {tool.name}")

    def get(self, name: str) -> Tool | None:
        """按名称查找工具，不存在返回 None。"""
        return self._tools.get(name)

    def get_openai_schemas(self) -> list[dict]:
        """获取所有工具的 OpenAI function calling schema 列表。"""
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def execute(self, name: str, arguments: dict) -> str:
        """按名称执行工具，返回执行结果字符串。

        Args:
            name: 工具名称。
            arguments: 工具参数字典。

        Returns:
            工具执行结果字符串。如果工具不存在，返回错误消息。
        """
        tool = self.get(name)
        if tool is None:
            msg = f"未知工具: {name}，可用工具: {self.list_names()}"
            logger.warning(msg)
            return msg
        return tool.execute(**arguments)

    def list_names(self) -> list[str]:
        """列出所有已注册的工具名称。"""
        return list(self._tools.keys())

    def __len__(self) -> int:
        return len(self._tools)
