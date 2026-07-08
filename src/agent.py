"""Agent Runtime — 核心循环。

实现 Agent 的感知-决策-执行循环:
    1. 接收用户输入
    2. LLM 判断是直接回复还是调用工具
    3. 执行工具（如有）
    4. 根据结果判断继续 loop 还是返回最终回复
"""

import json
import logging
from dataclasses import dataclass
from typing import Callable

from src.config import config
from src.context import ContextManager
from src.llm import LLMClient, LLMResponse, ToolCall, get_llm_client
from src.tools import ToolRegistry

logger = logging.getLogger(__name__)


# 事件回调类型
OnThinking = Callable[[str], None]
OnToolCall = Callable[[str, dict], None]
OnToolResult = Callable[[str, str], None]
OnFinalAnswer = Callable[[str], None]


@dataclass
class AgentCallbacks:
    """Agent 运行时的回调钩子。

    用于 CLI/UI 层监听 Agent 的内部事件。
    """

    on_thinking: OnThinking | None = None
    on_tool_call: OnToolCall | None = None
    on_tool_result: OnToolResult | None = None
    on_final_answer: OnFinalAnswer | None = None


class Agent:
    """Agent 运行时。

    封装完整的 Agent 循环，负责编排 LLM 调用和工具执行。

    Usage:
        registry = ToolRegistry()
        # ... 注册工具 ...
        ctx = ContextManager()
        agent = Agent(tool_registry=registry)

        # 单次对话
        result = agent.run("北京天气怎么样？", ctx)

        # 追问
        result = agent.run("那明天呢？", ctx)
    """

    def __init__(
        self,
        tool_registry: ToolRegistry,
        llm_client: LLMClient | None = None,
        max_turns: int | None = None,
    ):
        """初始化 Agent。

        Args:
            tool_registry: 工具注册中心。
            llm_client: LLM 客户端，为 None 时使用全局单例。
            max_turns: 单次 run 的最大 LLM 调用轮数。
        """
        self._registry = tool_registry
        self._llm = llm_client or get_llm_client()
        self._max_turns = max_turns or config.AGENT_MAX_TURNS

        logger.info(f"Agent 初始化: tools={self._registry.list_names()}, max_turns={self._max_turns}")

    def run(
        self,
        user_input: str,
        context: ContextManager,
        callbacks: AgentCallbacks | None = None,
    ) -> str:
        """执行一次 Agent 对话。

        接收用户输入，运行 Agent 循环，返回最终回复。

        Args:
            user_input: 用户输入文本。
            context: 对话上下文管理器（含历史消息）。
            callbacks: 事件回调（可选）。

        Returns:
            Agent 的最终回复文本。
        """
        cb = callbacks or AgentCallbacks()

        # Step 1: 添加用户消息到上下文
        context.add_user_message(user_input)

        turn = 0
        try:
            while turn < self._max_turns:
                turn += 1
                logger.info(f"--- Agent 循环 第 {turn} 轮 ---")

                # Step 2: 调用 LLM
                messages = context.get_messages()
                tool_schemas = self._registry.get_openai_schemas()

                try:
                    response = self._llm.chat(messages, tool_schemas)
                except Exception as e:
                    error_msg = f"抱歉，LLM 调用失败: {e}"
                    logger.error(error_msg)
                    context.add_assistant_message(error_msg)
                    return error_msg

                # 触发 thinking 回调
                if response.thinking and cb.on_thinking:
                    cb.on_thinking(response.thinking)

                # Step 3: 判断回复类型
                if response.type == "final":
                    # 最终回复 — 返回给用户
                    context.add_assistant_message(
                        response.content,
                        reasoning_content=response.thinking,
                    )
                    if cb.on_final_answer:
                        cb.on_final_answer(response.content)
                    logger.info(f"Agent 返回最终回复 (轮次 {turn})")
                    return response.content

                elif response.type == "tool_call":
                    # 工具调用 — 执行并继续循环
                    import uuid

                    # 1. 构建 tool_calls 的 OpenAI 格式
                    tool_calls_openai_format = []
                    for tc in response.tool_calls:
                        tc_id = f"call_{uuid.uuid4().hex[:8]}"
                        tool_calls_openai_format.append({
                            "id": tc_id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        })

                    # 2. 先添加 assistant 消息（含 tool_calls）
                    #    OpenAI 要求: assistant(tool_calls) → tool(results)
                    context.add_assistant_message(
                        content=response.content,
                        tool_calls=tool_calls_openai_format,
                        reasoning_content=response.thinking,
                    )

                    # 3. 执行工具并将结果添加到上下文
                    for i, tc in enumerate(response.tool_calls):
                        result = self._execute_tool(tc, cb)
                        tc_id = tool_calls_openai_format[i]["id"]
                        context.add_tool_result(tc_id, tc.name, result)

                    # 继续循环，让 LLM 判断下一步
                    continue

            # 超出最大轮次
            logger.warning(f"超出最大轮次 {self._max_turns}")
            fallback = "抱歉，处理您的请求时超出了最大步骤限制。请尝试简化问题。"
            context.add_assistant_message(fallback)
            return fallback

        except Exception as e:
            error_msg = f"Agent 运行时异常: {type(e).__name__}: {e}"
            logger.exception(error_msg)
            context.add_assistant_message(f"抱歉，处理过程中出现异常: {e}")
            return f"抱歉，处理过程中出现异常: {e}"

    def _execute_tool(self, tool_call: ToolCall, callbacks: AgentCallbacks) -> str:
        """执行单个工具调用。

        Args:
            tool_call: 工具调用信息。
            callbacks: 事件回调。

        Returns:
            工具执行结果字符串。
        """
        name = tool_call.name
        args = tool_call.arguments

        # 触发回调
        if callbacks.on_tool_call:
            callbacks.on_tool_call(name, args)

        logger.info(f"执行工具: {name}({args})")

        try:
            result = self._registry.execute(name, args)
        except Exception as e:
            result = f"工具执行异常: {type(e).__name__}: {e}"
            logger.error(result)

        # 触发回调
        if callbacks.on_tool_result:
            callbacks.on_tool_result(name, result)

        return result
