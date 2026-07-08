"""配置管理模块。

从环境变量加载 Agent 和 LLM 的配置参数。
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Agent 全局配置。"""

    # LLM 配置
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o")

    # Agent 配置
    AGENT_MAX_TURNS: int = int(os.getenv("AGENT_MAX_TURNS", "20"))

    # System Prompt
    AGENT_SYSTEM_PROMPT: str = os.getenv(
        "AGENT_SYSTEM_PROMPT",
        "你是一个有用的 AI 助手，可以使用工具来帮助用户解决问题。"
        "当需要计算时使用 calculator 工具，当需要查询信息时使用 search 工具，"
        "当需要查询天气时使用 weather 工具。",
    )

    @classmethod
    def validate(cls) -> bool:
        """验证必要配置是否存在。"""
        if not cls.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY 未设置，请在 .env 文件中配置")
        return True


config = Config()
