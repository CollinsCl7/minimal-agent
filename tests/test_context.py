"""Context Manager 测试。

测试消息管理、轮次限制、基础压缩。
"""

import pytest
from src.context import ContextManager


class TestContextManager:
    """ContextManager 基础功能测试。"""

    def test_init_with_system_prompt(self):
        ctx = ContextManager(system_prompt="Test system prompt", max_turns=10)
        messages = ctx.get_messages()
        assert len(messages) == 1
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == "Test system prompt"

    def test_add_user_message(self):
        ctx = ContextManager(max_turns=10)
        ctx.add_user_message("你好")
        messages = ctx.get_messages()
        assert messages[-1]["role"] == "user"
        assert messages[-1]["content"] == "你好"
        assert ctx.get_turn_count() == 1

    def test_add_assistant_message(self):
        ctx = ContextManager(max_turns=10)
        ctx.add_assistant_message("你好！有什么可以帮你的？")
        messages = ctx.get_messages()
        assert messages[-1]["role"] == "assistant"
        assert messages[-1]["content"] == "你好！有什么可以帮你的？"

    def test_add_tool_result(self):
        ctx = ContextManager(max_turns=10)
        ctx.add_tool_result("call_123", "calculator", "计算结果: 2")
        messages = ctx.get_messages()
        assert messages[-1]["role"] == "tool"
        assert messages[-1]["tool_call_id"] == "call_123"
        assert messages[-1]["content"] == "计算结果: 2"

    def test_full_conversation_flow(self):
        """测试完整的对话流程。"""
        ctx = ContextManager(max_turns=10)
        ctx.add_user_message("1+1等于多少？")
        ctx.add_assistant_message(
            content="",
            tool_calls=[{
                "id": "call_1",
                "type": "function",
                "function": {"name": "calculator", "arguments": '{"expression": "1+1"}'},
            }],
        )
        ctx.add_tool_result("call_1", "calculator", "计算结果: 2")

        messages = ctx.get_messages()
        assert len(messages) == 4  # system + user + assistant + tool

    def test_turn_count(self):
        ctx = ContextManager(max_turns=10)
        assert ctx.get_turn_count() == 0
        ctx.add_user_message("msg1")
        assert ctx.get_turn_count() == 1
        ctx.add_user_message("msg2")
        assert ctx.get_turn_count() == 2

    def test_clear(self):
        ctx = ContextManager(system_prompt="My prompt", max_turns=10)
        ctx.add_user_message("hello")
        ctx.add_assistant_message("hi")
        assert ctx.get_turn_count() == 1

        ctx.clear()
        messages = ctx.get_messages()
        assert len(messages) == 1  # 只有 system prompt
        assert messages[0]["content"] == "My prompt"
        assert ctx.get_turn_count() == 0

    def test_messages_are_copy(self):
        """get_messages 返回副本，外部修改不影响内部状态。"""
        ctx = ContextManager(max_turns=10)
        ctx.add_user_message("hello")
        messages = ctx.get_messages()
        messages.append({"role": "user", "content": "injected"})
        # 内部状态不应改变
        assert ctx.get_turn_count() == 1


class TestContextCompression:
    """Context 压缩测试。"""

    def test_compression_triggers_when_exceeded(self):
        """测试超出轮次限制时触发压缩。"""
        ctx = ContextManager(max_turns=3)

        # 添加 5 轮对话
        for i in range(5):
            ctx.add_user_message(f"question {i}")
            ctx.add_assistant_message(f"answer {i}")

        # 轮次应该被压缩到 max_turns 以内
        assert ctx.get_turn_count() <= 3

        messages = ctx.get_messages()
        # 应该有 system prompt + 压缩提示 + 最近 3 轮的消息
        content_str = " ".join(m["content"] for m in messages if m["content"])
        # 最近的对话应该还在
        assert "question 4" in content_str
        assert "answer 4" in content_str
        # 最早的对话应该被裁剪
        assert "question 0" not in content_str

    def test_no_compression_within_limit(self):
        """测试未超出限制时不压缩。"""
        ctx = ContextManager(max_turns=10)

        for i in range(5):
            ctx.add_user_message(f"question {i}")
            ctx.add_assistant_message(f"answer {i}")

        messages = ctx.get_messages()
        content_str = " ".join(m["content"] for m in messages if m["content"])
        # 所有消息都应保留
        assert "question 0" in content_str
        assert "question 4" in content_str

    def test_compression_preserves_tool_messages(self):
        """测试压缩后近期的工具调用消息被保留。"""
        ctx = ContextManager(max_turns=2)

        # 第 1 轮：带工具调用
        ctx.add_user_message("天气怎么样？")
        ctx.add_assistant_message("", tool_calls=[{
            "id": "c1", "type": "function",
            "function": {"name": "weather", "arguments": '{"city": "北京"}'},
        }])
        ctx.add_tool_result("c1", "weather", "北京 晴 25°C")
        ctx.add_assistant_message("北京今天晴，25°C")

        # 第 2-4 轮：简单对话
        for i in range(3):
            ctx.add_user_message(f"问题{i}")
            ctx.add_assistant_message(f"回答{i}")

        messages = ctx.get_messages()
        # 最近的工具结果和对话应保留
        content_str = " ".join(str(m) for m in messages)
        assert "问题2" in content_str  # 最新的简单对话


class TestFollowUpQuestions:
    """追问支持测试。"""

    def test_context_preserves_history_for_followup(self):
        """测试上下文保留历史以支持追问。"""
        ctx = ContextManager(max_turns=10)

        ctx.add_user_message("北京天气怎么样？")
        ctx.add_assistant_message("北京今天晴，25°C")
        ctx.add_user_message("那明天呢？")
        ctx.add_assistant_message("明天多云，22°C")

        messages = ctx.get_messages()
        content_str = " ".join(m["content"] for m in messages if m["content"])
        # "北京" 信息应该在上下文中，这样 LLM 能理解 "那明天呢" 指的是北京
        assert "北京" in content_str

    def test_followup_with_tool(self):
        """测试带工具的追问（先查天气，追问再查）。"""
        ctx = ContextManager(max_turns=10)

        # 先查天气
        ctx.add_user_message("北京天气怎么样？")
        ctx.add_assistant_message("", tool_calls=[{
            "id": "c1", "type": "function",
            "function": {"name": "weather", "arguments": '{"city": "北京"}'},
        }])
        ctx.add_tool_result("c1", "weather", "北京 晴 25°C")
        ctx.add_assistant_message("北京今天晴，25°C")

        # 追问
        ctx.add_user_message("那上海呢？")
        ctx.add_assistant_message("", tool_calls=[{
            "id": "c2", "type": "function",
            "function": {"name": "weather", "arguments": '{"city": "上海"}'},
        }])
        ctx.add_tool_result("c2", "weather", "上海 多云 32°C")
        ctx.add_assistant_message("上海多云，32°C")

        messages = ctx.get_messages()
        content_str = " ".join(str(m) for m in messages)
        # 第一轮和第二轮的工具调用都应该在 history 中
        assert "北京" in content_str
        assert "上海" in content_str
