"""Session Manager 测试。

测试 Session 创建、切换、隔离、删除。
"""

import pytest
from src.session import Session, SessionManager


class TestSessionManager:
    """SessionManager 测试。"""

    def test_create_session(self):
        sm = SessionManager()
        session = sm.create("test-session")

        assert session.name == "test-session"
        assert session.id == "1"  # 数字 ID，从 1 开始
        assert sm.get_current() is session

    def test_create_session_auto_name(self):
        sm = SessionManager()
        s1 = sm.create()
        assert s1.name == "会话1"
        assert s1.id == "1"

        s2 = sm.create()
        assert s2.name == "会话2"
        assert s2.id == "2"

    def test_switch_session(self):
        sm = SessionManager()
        s1 = sm.create("session-1")
        s2 = sm.create("session-2")

        sm.switch(s1.id)
        assert sm.get_current() is s1

        sm.switch(s2.id)
        assert sm.get_current() is s2

    def test_switch_nonexistent_raises(self):
        sm = SessionManager()
        with pytest.raises(ValueError):
            sm.switch("nonexistent")

    def test_list_sessions(self):
        sm = SessionManager()
        sm.create("s1")
        sm.create("s2")
        sm.create("s3")

        sessions = sm.list_sessions()
        assert len(sessions) == 3
        names = [s.name for s in sessions]
        assert "s1" in names
        assert "s2" in names
        assert "s3" in names

    def test_delete_session(self):
        sm = SessionManager()
        s1 = sm.create("s1")
        s2 = sm.create("s2")

        # 删除非当前 session
        sm.switch(s1.id)
        result = sm.delete(s2.id)
        assert result is True
        assert len(sm.list_sessions()) == 1
        assert sm.get_current() is s1  # 当前不变

    def test_delete_current_session(self):
        sm = SessionManager()
        s1 = sm.create("s1")
        s2 = sm.create("s2")

        # 删除当前 session
        sm.switch(s1.id)
        sm.delete(s1.id)

        # 应该自动切换到剩余的 session
        assert sm.get_current() is s2

    def test_delete_nonexistent(self):
        sm = SessionManager()
        result = sm.delete("nonexistent")
        assert result is False

    def test_ensure_current_creates_default(self):
        sm = SessionManager()
        session = sm.ensure_current()

        assert session is not None
        assert sm.session_count() == 1
        assert sm.get_current() is session


class TestSessionIsolation:
    """Session 隔离测试。"""

    def test_sessions_have_independent_contexts(self):
        """测试两个 Session 的上下文是独立隔离的。"""
        sm = SessionManager()
        win1 = sm.create("窗口1")
        win2 = sm.create("窗口2")

        # 在窗口1中对话
        sm.switch(win1.id)
        ctx1 = sm.get_current().context
        ctx1.add_user_message("查北京天气")
        ctx1.add_assistant_message("北京今天晴")

        # 在窗口2中对话
        sm.switch(win2.id)
        ctx2 = sm.get_current().context
        ctx2.add_user_message("帮我写周报")
        ctx2.add_assistant_message("好的，本周完成了...")

        # 验证隔离
        msgs1 = ctx1.get_messages()
        msgs2 = ctx2.get_messages()

        text1 = " ".join(m["content"] for m in msgs1 if m["content"])
        text2 = " ".join(m["content"] for m in msgs2 if m["content"])

        # 窗口1 应该只有自己的内容
        assert "北京天气" in text1
        assert "周报" not in text1

        # 窗口2 应该只有自己的内容
        assert "周报" in text2
        assert "北京天气" not in text2

    def test_sessions_can_resume_independently(self):
        """测试可以随时切换回之前的 Session 继续对话。"""
        sm = SessionManager()
        win1 = sm.create("窗口1")
        win2 = sm.create("窗口2")

        # 窗口1 对话
        sm.switch(win1.id)
        sm.get_current().context.add_user_message("待办: 买牛奶")
        sm.get_current().context.add_assistant_message("已记录待办: 买牛奶")

        # 切换到窗口2
        sm.switch(win2.id)
        sm.get_current().context.add_user_message("今天天气？")
        sm.get_current().context.add_assistant_message("今天晴，25°C")

        # 切回窗口1 继续
        sm.switch(win1.id)
        msgs = sm.get_current().context.get_messages()
        text = " ".join(m["content"] for m in msgs if m["content"])
        # 应包含窗口1 之前的内容
        assert "买牛奶" in text
        # 不应包含窗口2 的内容
        assert "25°C" not in text
