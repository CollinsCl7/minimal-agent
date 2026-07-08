"""Session Manager — 多会话管理。

管理多个独立的 Session，每个 Session 持有独立的 ContextManager。
用户可创建、切换、列出、删除 Session，Session 之间完全隔离。
"""

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime

from src.config import config
from src.context import ContextManager

logger = logging.getLogger(__name__)


@dataclass
class Session:
    """单个会话。

    Attributes:
        id: 唯一标识（数字，如 "1", "2", "3"）。
        name: 会话名称。
        context: 该会话独立的上下文管理器。
        created_at: 创建时间。
    """

    id: str
    name: str
    context: ContextManager
    created_at: datetime = field(default_factory=datetime.now)


class SessionManager:
    """会话管理器。

    管理所有活跃的 Session，支持创建、切换、列表、删除。
    Session ID 使用简单数字（从 1 开始递增），方便 CLI 操作。

    Usage:
        sm = SessionManager()
        s1 = sm.create("窗口1")
        s2 = sm.create("窗口2")
        sm.switch("2")  # 切换到窗口2
        sm.switch("窗口1")  # 也支持按名称切换
        current = sm.get_current()
    """

    def __init__(self):
        self._sessions: dict[str, Session] = {}
        self._current_id: str | None = None
        self._next_id = 1

    def create(self, name: str | None = None) -> Session:
        """创建新 Session 并自动设为当前。

        Args:
            name: Session 名称，为空时自动生成。

        Returns:
            新创建的 Session 对象。
        """
        session_id = str(self._next_id)
        self._next_id += 1

        if name is None:
            name = f"会话{session_id}"

        session = Session(
            id=session_id,
            name=name,
            context=ContextManager(
                system_prompt=config.AGENT_SYSTEM_PROMPT,
                max_turns=config.AGENT_MAX_TURNS,
            ),
        )
        self._sessions[session_id] = session
        self._current_id = session_id

        logger.info(f"创建 Session: id={session_id}, name={name}")
        return session

    def get(self, session_id: str) -> Session | None:
        """获取指定 Session。

        Args:
            session_id: Session ID。

        Returns:
            Session 对象，不存在返回 None。
        """
        return self._sessions.get(session_id)

    def get_current(self) -> Session | None:
        """获取当前活跃的 Session。"""
        if self._current_id:
            return self._sessions.get(self._current_id)
        return None

    def _find_session(self, key: str) -> Session | None:
        """按 ID 或名称查找 Session。

        优先精确 ID 匹配，其次精确名称匹配，最后部分名称匹配。
        """
        # 精确 ID 匹配
        if key in self._sessions:
            return self._sessions[key]

        # 精确名称匹配
        for s in self._sessions.values():
            if s.name == key:
                return s

        # 部分名称匹配（包含关系）
        key_lower = key.lower()
        for s in self._sessions.values():
            if key_lower in s.name.lower():
                return s

        return None

    def switch(self, key: str) -> Session:
        """切换到指定 Session。

        支持按 ID（如 "1"）或名称（如 "窗口1"）切换。

        Args:
            key: Session ID 或名称。

        Returns:
            切换后的 Session。

        Raises:
            ValueError: Session 不存在或有多个匹配。
        """
        # 先尝试精确 ID 匹配
        if key in self._sessions:
            session = self._sessions[key]
            self._current_id = session.id
            logger.info(f"切换 Session: -> {session.id} ({session.name})")
            return session

        # 按名称查找
        matches = [s for s in self._sessions.values() if s.name == key]
        if len(matches) == 1:
            self._current_id = matches[0].id
            logger.info(f"切换 Session (按名称): -> {matches[0].id} ({matches[0].name})")
            return matches[0]

        # 部分匹配
        key_lower = key.lower()
        matches = [s for s in self._sessions.values() if key_lower in s.name.lower()]
        if len(matches) == 1:
            self._current_id = matches[0].id
            logger.info(f"切换 Session (模糊匹配): -> {matches[0].id} ({matches[0].name})")
            return matches[0]
        elif len(matches) > 1:
            names = ", ".join(f"[{s.id}] {s.name}" for s in matches)
            raise ValueError(f"多个 Session 匹配 '{key}': {names}。请使用 ID 精确指定。")

        raise ValueError(f"Session 不存在: '{key}'。使用 :sessions 查看所有会话。")

    def list_sessions(self) -> list[Session]:
        """列出所有 Session。"""
        return list(self._sessions.values())

    def delete(self, key: str) -> bool:
        """删除指定 Session。

        支持按 ID 或名称删除。如果删除的是当前 Session，自动切换到剩余的第一个。

        Args:
            key: Session ID 或名称。

        Returns:
            是否成功删除。
        """
        session = self._find_session(key)
        if session is None:
            return False

        session_id = session.id
        del self._sessions[session_id]
        logger.info(f"删除 Session: {session_id} ({session.name})")

        # 如果删除的是当前 Session，切换
        if self._current_id == session_id:
            if self._sessions:
                self._current_id = next(iter(self._sessions.keys()))
                s = self._sessions[self._current_id]
                logger.info(f"当前 Session 被删除，切换到: [{self._current_id}] {s.name}")
            else:
                self._current_id = None
                logger.info("所有 Session 已删除")

        return True

    def ensure_current(self) -> Session:
        """确保至少有一个 Session 存在。"""
        current = self.get_current()
        if current is None:
            return self.create("default")
        return current

    def session_count(self) -> int:
        """获取 Session 数量。"""
        return len(self._sessions)


# 全局单例
_session_manager: SessionManager | None = None


def get_session_manager() -> SessionManager:
    """获取全局 SessionManager 单例。"""
    global _session_manager
    if _session_manager is None:
        _session_manager = SessionManager()
    return _session_manager
