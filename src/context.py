"""Context Manager — 消息历史管理与基础压缩。

管理 Agent 与 LLM 之间的对话上下文，负责：
- 消息的增删与格式转换
- 最大轮次限制（超出自动裁剪）
- 基础压缩（长对话时压缩早期轮次）
- 支持追问（完整保留近期历史）

消息采用 OpenAI Chat API 格式:
    {"role": "system|user|assistant|tool", "content": "..."}
"""

import logging
from typing import Any

from src.config import config

logger = logging.getLogger(__name__)


class ContextManager:
    """对话上下文管理器。

    每个 Session 持有一个 ContextManager 实例，管理该会话的完整消息历史。

    压缩策略:
    1. System prompt 始终保留。
    2. 最近 max_turns 轮完整保留（含用户输入、工具调用、工具结果、LLM 回复）。
    3. 超出部分进行基础压缩：保留用户输入和最终回复，丢弃中间的思考/工具细节。

    Usage:
        ctx = ContextManager(system_prompt="...", max_turns=20)
        ctx.add_user_message("你好")
        ctx.add_assistant_message("你好！有什么可以帮你的？")
        messages = ctx.get_messages()
    """

    def __init__(
        self,
        system_prompt: str | None = None,
        max_turns: int | None = None,
    ):
        """初始化上下文管理器。

        Args:
            system_prompt: 系统提示词。为 None 时使用默认配置。
            max_turns: 最大保留轮次。为 None 时使用默认配置。
        """
        self._system_prompt = system_prompt or config.AGENT_SYSTEM_PROMPT
        self._max_turns = max_turns or config.AGENT_MAX_TURNS
        self._messages: list[dict] = []

        # 初始化时加入 system prompt
        self._messages.append({"role": "system", "content": self._system_prompt})

        # 轮次计数（user 消息数）
        self._turn_count = 0

        logger.info(f"ContextManager 初始化: max_turns={self._max_turns}")

    def add_user_message(self, content: str) -> None:
        """添加用户消息。"""
        self._messages.append({"role": "user", "content": content})
        self._turn_count += 1
        self._maybe_compress()

    def add_assistant_message(
        self,
        content: str,
        tool_calls: list[dict] | None = None,
        reasoning_content: str | None = None,
    ) -> None:
        """添加助手消息。

        Args:
            content: 助手文本内容（可为空字符串）。
            tool_calls: 工具调用信息列表（如有）。
            reasoning_content: DeepSeek 等模型的思考过程（thinking mode 必须回传）。
        """
        msg: dict[str, Any] = {"role": "assistant", "content": content or ""}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        if reasoning_content:
            msg["reasoning_content"] = reasoning_content
        self._messages.append(msg)

    def add_tool_result(self, tool_call_id: str, tool_name: str, result: str) -> None:
        """添加工具执行结果。

        Args:
            tool_call_id: 工具调用的唯一 ID。
            tool_name: 工具名称。
            result: 工具执行结果字符串。
        """
        self._messages.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": tool_name,
            "content": result,
        })

    def get_messages(self) -> list[dict]:
        """获取当前上下文的全部消息。

        Returns:
            OpenAI 格式的消息列表（每次返回副本，防止外部修改）。
            只返回 LLM API 需要的字段。
        """
        # 返回副本，去除内部字段
        result = []
        for msg in self._messages:
            clean = {"role": msg["role"], "content": msg.get("content", "")}
            if "tool_calls" in msg:
                clean["tool_calls"] = msg["tool_calls"]
            if "tool_call_id" in msg:
                clean["tool_call_id"] = msg["tool_call_id"]
            if "name" in msg:
                clean["name"] = msg["name"]
            if "reasoning_content" in msg:
                clean["reasoning_content"] = msg["reasoning_content"]
            result.append(clean)
        return result

    def get_turn_count(self) -> int:
        """获取当前轮次数。"""
        return self._turn_count

    def clear(self) -> None:
        """清空上下文（保留 system prompt）。"""
        self._messages = [{"role": "system", "content": self._system_prompt}]
        self._turn_count = 0

    def _maybe_compress(self) -> None:
        """检查消息数量，超出限制时触发压缩。"""
        if self._turn_count > self._max_turns:
            logger.info(f"轮次 {self._turn_count} 超出上限 {self._max_turns}，触发压缩")
            self._compress()

    def _compress(self) -> None:
        """基础压缩：保留 system prompt + 最近 max_turns 轮的完整对话。

        压缩策略:
        - 保留 system prompt（第一条消息）。
        - 保留最近 max_turns 轮（每轮 = user + assistant + 可能的 tool 消息）。
        - 丢弃最旧的超出轮次，在 system prompt 后插入一条摘要提示。
        """
        if self._turn_count <= self._max_turns:
            return

        # 分离 system prompt 和对话消息
        system_msg = self._messages[0]
        dialog = self._messages[1:]

        # 从后往前找到最近 max_turns 轮的消息
        kept = []
        turn_count = 0
        for msg in reversed(dialog):
            kept.insert(0, msg)
            if msg["role"] == "user":
                turn_count += 1
                if turn_count >= self._max_turns:
                    break

        # 检查是否有被丢弃的消息
        kept_start_idx = len(dialog) - len(kept)
        dropped_count = kept_start_idx

        if dropped_count == 0:
            return

        logger.info(f"压缩上下文: 丢弃 {dropped_count} 条早期消息，保留最近 {self._max_turns} 轮")

        # 重建消息列表
        new_messages = [system_msg]
        new_messages.append({
            "role": "system",
            "content": f"[上下文压缩提示: 之前的 {dropped_count} 条历史消息已被裁剪，保留了最近 {self._max_turns} 轮对话。]",
        })
        new_messages.extend(kept)

        self._messages = new_messages
        self._turn_count = turn_count
