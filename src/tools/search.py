"""搜索工具（Mock 实现）。

返回预设的搜索结果，用于演示工具调用流程。
"""

# 预设的搜索结果数据集
_MOCK_DATA = {
    "python": "Python 是一种解释型、交互式、面向对象的高级编程语言。由 Guido van Rossum 于 1991 年发布。"
             "广泛应用于 Web 开发、数据科学、AI/ML 等领域。",
    "agent": "AI Agent 是一种能够自主感知环境、做出决策并执行行动的智能系统。"
            "它通常基于 LLM，通过工具调用来扩展能力。其核心运行时包含：感知-决策-执行的基本循环。",
    "天气": "天气是指某一地区在较短时间内的具体大气状态。常见的天气要素包括温度、湿度、降水量、气压、风速和风向。",
    "北京": "北京是中国的首都，位于华北平原北部。是中国的政治、文化、国际交往和科技创新中心。"
           "拥有故宫、长城、天坛等世界文化遗产。",
    "langgraph": "LangGraph 是一个基于 LangChain 的框架，用于构建有状态、多角色的 LLM 应用。"
               "它使用图结构来定义 Agent 的工作流程，支持条件分支、循环和人工介入。",
    "openai": "OpenAI 是一家人工智能研究公司，开发了 GPT 系列大语言模型。其 API 提供文本生成、图像生成、"
            "语音识别等服务。GPT-4o 是其旗舰多模态模型。",
}


def search(query: str) -> str:
    """Mock 搜索功能。

    根据 query 中的关键词在预设数据集中匹配。
    返回第一个匹配的结果，无匹配则返回通用消息。

    Args:
        query: 搜索查询字符串。

    Returns:
        搜索结果字符串。
    """
    query_lower = query.lower()

    for keyword, result in _MOCK_DATA.items():
        if keyword in query_lower:
            return f"搜索结果（关键词={keyword}）:\n{result}"

    return (
        f"搜索结果（query='{query}'）:\n未找到相关信息。这是一个 mock 搜索工具，"
        f"当前支持的关键词: {', '.join(_MOCK_DATA.keys())}。"
    )


from src.tools.base import Tool

search_tool = Tool(
    name="search",
    description="搜索互联网信息。输入查询字符串，返回相关信息。当前支持搜索关于编程、技术、地理等方面的信息。",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索查询关键词",
            }
        },
        "required": ["query"],
    },
    func=search,
)
