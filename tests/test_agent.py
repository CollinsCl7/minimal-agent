"""Agent Runtime 集成测试。

测试 Agent 核心循环，通过 Mock LLM Client 模拟不同场景。
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from src.agent import Agent, AgentCallbacks
from src.config import config
from src.context import ContextManager
from src.llm import LLMResponse, ToolCall
from src.tools.base import Tool, ToolRegistry


# --- 测试辅助函数 ---

def _create_test_tools() -> ToolRegistry:
    """创建测试用工具体系。"""
    registry = ToolRegistry()

    def calc(expression: str) -> str:
        return f"计算结果: {eval(expression)}"

    def search_mock(query: str) -> str:
        return f"搜索结果: 关于 {query} 的信息"

    def weather_mock(city: str) -> str:
        return f"{city} 天气: 晴, 25°C"

    registry.register(Tool(
        name="calculator",
        description="执行数学计算",
        parameters={
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
        func=calc,
    ))
    registry.register(Tool(
        name="search",
        description="搜索信息",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        func=search_mock,
    ))
    registry.register(Tool(
        name="weather",
        description="查询天气",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
        func=weather_mock,
    ))
    return registry


class TestAgentFinalAnswer:
    """测试 Agent 直接回复场景。"""

    def test_direct_answer_no_tools(self):
        """测试 LLM 直接回复（不调用工具）。"""
        registry = _create_test_tools()

        mock_llm = MagicMock()
        mock_llm.chat.return_value = LLMResponse(
            type="final",
            content="你好！我是 AI 助手，有什么可以帮你的吗？",
        )

        agent = Agent(tool_registry=registry, llm_client=mock_llm, max_turns=5)
        ctx = ContextManager(max_turns=10)

        result = agent.run("你好", ctx)

        assert "你好" in result
        # 验证 LLM 被调用
        assert mock_llm.chat.called
        # 验证消息被添加到 context
        messages = ctx.get_messages()
        roles = [m["role"] for m in messages]
        assert "user" in roles
        assert "assistant" in roles

    def test_answer_preserves_context(self):
        """测试回复被正确添加到上下文。"""
        registry = _create_test_tools()

        mock_llm = MagicMock()
        mock_llm.chat.return_value = LLMResponse(
            type="final",
            content="答案",
        )

        agent = Agent(tool_registry=registry, llm_client=mock_llm, max_turns=5)
        ctx = ContextManager(max_turns=10)

        agent.run("问题1", ctx)
        agent.run("问题2", ctx)

        messages = ctx.get_messages()
        user_msgs = [m for m in messages if m["role"] == "user"]
        assert len(user_msgs) == 2
        assert user_msgs[0]["content"] == "问题1"
        assert user_msgs[1]["content"] == "问题2"


class TestAgentToolCall:
    """测试 Agent 工具调用场景。"""

    def test_single_tool_call(self):
        """测试单次工具调用。"""
        registry = _create_test_tools()

        mock_llm = MagicMock()
        mock_llm.chat.side_effect = [
            # 第一次：决定调用工具
            LLMResponse(
                type="tool_call",
                tool_calls=[ToolCall(name="weather", arguments={"city": "北京"})],
            ),
            # 第二次：返回最终答案
            LLMResponse(
                type="final",
                content="北京今天晴，25°C。",
            ),
        ]

        agent = Agent(tool_registry=registry, llm_client=mock_llm, max_turns=5)
        ctx = ContextManager(max_turns=10)

        result = agent.run("北京天气怎么样？", ctx)

        assert "晴" in result
        # 验证 LLM 被调用了两次
        assert mock_llm.chat.call_count == 2
        # 验证上下文包含了工具结果
        messages = ctx.get_messages()
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        assert len(tool_msgs) == 1
        assert "晴" in tool_msgs[0]["content"]

    def test_multiple_tool_calls(self):
        """测试多次工具调用。"""
        registry = _create_test_tools()

        mock_llm = MagicMock()
        mock_llm.chat.side_effect = [
            LLMResponse(
                type="tool_call",
                tool_calls=[ToolCall(name="weather", arguments={"city": "北京"})],
            ),
            LLMResponse(
                type="tool_call",
                tool_calls=[ToolCall(name="weather", arguments={"city": "上海"})],
            ),
            LLMResponse(
                type="final",
                content="北京晴，上海多云。",
            ),
        ]

        agent = Agent(tool_registry=registry, llm_client=mock_llm, max_turns=5)
        ctx = ContextManager(max_turns=10)

        result = agent.run("北京和上海天气？", ctx)

        assert "北京" in result or "上海" in result
        assert mock_llm.chat.call_count == 3

    def test_calculator_tool(self):
        """测试计算器工具调用。"""
        registry = _create_test_tools()

        mock_llm = MagicMock()
        mock_llm.chat.side_effect = [
            LLMResponse(
                type="tool_call",
                tool_calls=[ToolCall(name="calculator", arguments={"expression": "123 * 456"})],
            ),
            LLMResponse(
                type="final",
                content="123 * 456 = 56088",
            ),
        ]

        agent = Agent(tool_registry=registry, llm_client=mock_llm, max_turns=5)
        ctx = ContextManager(max_turns=10)

        result = agent.run("123 * 456 等于多少？", ctx)

        assert "56088" in result


class TestAgentErrorHandling:
    """测试 Agent 异常处理。"""

    def test_llm_api_error(self):
        """测试 LLM API 调用失败。"""
        registry = _create_test_tools()

        mock_llm = MagicMock()
        mock_llm.chat.side_effect = RuntimeError("API 不可用")

        agent = Agent(tool_registry=registry, llm_client=mock_llm, max_turns=5)
        ctx = ContextManager(max_turns=10)

        result = agent.run("你好", ctx)

        assert "失败" in result or "异常" in result or "API" in result

    def test_tool_execution_error(self):
        """测试工具执行异常（如无效参数）。"""
        registry = _create_test_tools()

        mock_llm = MagicMock()
        mock_llm.chat.side_effect = [
            LLMResponse(
                type="tool_call",
                tool_calls=[ToolCall(name="calculator", arguments={"expression": "invalid"})],
            ),
            # 工具执行异常后 LLM 应该得到错误消息并回复
            LLMResponse(
                type="final",
                content="抱歉，表达式无效。",
            ),
        ]

        agent = Agent(tool_registry=registry, llm_client=mock_llm, max_turns=5)
        ctx = ContextManager(max_turns=10)

        result = agent.run("计算invalid", ctx)
        assert "无效" in result or "invalid" in result.lower()

    def test_max_turns_exceeded(self):
        """测试超出最大轮次限制。"""
        registry = _create_test_tools()

        mock_llm = MagicMock()
        # 每次都返回工具调用，永不结束
        mock_llm.chat.return_value = LLMResponse(
            type="tool_call",
            tool_calls=[ToolCall(name="weather", arguments={"city": "北京"})],
        )

        agent = Agent(tool_registry=registry, llm_client=mock_llm, max_turns=3)
        ctx = ContextManager(max_turns=10)

        result = agent.run("天气？", ctx)

        assert "最大" in result or "限制" in result or "步骤" in result


class TestAgentCallbacks:
    """测试 Agent 回调机制。"""

    def test_tool_call_callback(self):
        """测试工具调用回调。"""
        registry = _create_test_tools()

        mock_llm = MagicMock()
        mock_llm.chat.side_effect = [
            LLMResponse(
                type="tool_call",
                tool_calls=[ToolCall(name="weather", arguments={"city": "北京"})],
            ),
            LLMResponse(type="final", content="北京晴"),
        ]

        tool_calls_recorded = []
        tool_results_recorded = []

        callbacks = AgentCallbacks(
            on_tool_call=lambda name, args: tool_calls_recorded.append((name, args)),
            on_tool_result=lambda name, result: tool_results_recorded.append((name, result)),
        )

        agent = Agent(tool_registry=registry, llm_client=mock_llm, max_turns=5)
        ctx = ContextManager(max_turns=10)

        agent.run("天气？", ctx, callbacks)

        assert len(tool_calls_recorded) == 1
        assert tool_calls_recorded[0][0] == "weather"
        assert tool_calls_recorded[0][1] == {"city": "北京"}

        assert len(tool_results_recorded) == 1
        assert "晴" in tool_results_recorded[0][1]
