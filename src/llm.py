"""LLM Client 模块。

封装 OpenAI 兼容的 API 调用，支持 function calling。
将 LLM 原始输出解析为统一的 LLMResponse 结构，屏蔽底层细节。
"""

import logging
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

from src.config import config

logger = logging.getLogger(__name__)


@dataclass
class ToolCall:
    """LLM 返回的单个工具调用。"""

    name: str
    arguments: dict


@dataclass
class LLMResponse:
    """LLM 调用的统一返回结构。

    Attributes:
        type: "final" 表示最终回复，"tool_call" 表示需要调用工具。
        content: 最终回复文本（type="final" 时有效）。
        tool_calls: 工具调用列表（type="tool_call" 时有效）。
        thinking: LLM 的思考过程（如有）。
    """

    type: str  # "final" | "tool_call"
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    thinking: str | None = None


class LLMClient:
    """OpenAI 兼容的 LLM 客户端。

    封装 API 调用、重试逻辑、输出解析。
    支持 function calling，自动判断回复类型。

    Usage:
        client = LLMClient()
        response = client.chat(messages, tools_schemas)
        if response.type == "tool_call":
            # 执行工具调用
        else:
            # 返回最终回复给用户
    """

    def __init__(self):
        """初始化 LLM 客户端。"""
        self._client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
        )
        self._model = config.OPENAI_MODEL
        logger.info(f"LLM Client 初始化完成: model={self._model}, base_url={config.OPENAI_BASE_URL}")

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_retries: int = 1,
    ) -> LLMResponse:
        """发送消息给 LLM，返回解析后的统一响应。

        Args:
            messages: OpenAI 格式的消息列表。
            tools: OpenAI function calling 工具定义列表。
            max_retries: API 调用失败时的最大重试次数。

        Returns:
            LLMResponse 统一响应对象。

        Raises:
            RuntimeError: 重试耗尽后仍然失败。
        """
        last_error = None

        for attempt in range(max_retries + 1):
            try:
                return self._call_api(messages, tools)
            except Exception as e:
                last_error = e
                logger.warning(f"LLM API 调用失败 (尝试 {attempt + 1}/{max_retries + 1}): {e}")
                if attempt < max_retries:
                    continue

        raise RuntimeError(f"LLM API 调用失败，已重试 {max_retries} 次: {last_error}")

    def _call_api(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> LLMResponse:
        """单次 API 调用并解析响应。

        Args:
            messages: 消息列表。
            tools: 工具 schema 列表。

        Returns:
            解析后的 LLMResponse。
        """
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
        }

        # 如果有工具，传入工具定义
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        logger.debug(f"发送 LLM 请求: model={self._model}, messages_count={len(messages)}, tools_count={len(tools) if tools else 0}")

        response = self._client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        message = choice.message

        # 提取思考过程（DeepSeek 等模型的 reasoning_content）
        thinking = None
        if hasattr(message, "reasoning_content") and message.reasoning_content:
            thinking = message.reasoning_content

        # 判断回复类型
        if message.tool_calls:
            # 工具调用
            tool_calls = []
            for tc in message.tool_calls:
                import json
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {}
                    logger.warning(f"无法解析工具参数 JSON: {tc.function.arguments}")
                tool_calls.append(ToolCall(name=tc.function.name, arguments=args))

            logger.info(f"LLM 决定调用工具: {[tc.name for tc in tool_calls]}")
            return LLMResponse(
                type="tool_call",
                tool_calls=tool_calls,
                content=message.content or "",
                thinking=thinking,
            )
        else:
            # 最终回复
            content = message.content or ""
            logger.info(f"LLM 返回最终回复: {content[:100]}...")
            return LLMResponse(
                type="final",
                content=content,
                thinking=thinking,
            )


# 全局单例
_llm_client: LLMClient | None = None


def get_llm_client() -> LLMClient:
    """获取全局 LLM Client 单例。"""
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client
