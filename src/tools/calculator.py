"""计算器工具。

支持基本数学表达式求值，使用安全的 eval 实现。
"""

import re


def _safe_eval(expression: str) -> float:
    """安全地求值数学表达式。

    仅允许数字、运算符、空格和小数点，防止代码注入。
    不支持函数调用（如 sin、cos 等）。
    """
    # 移除所有空白字符后检查
    cleaned = expression.strip()

    # 安全校验：只允许数学表达式字符
    allowed_pattern = r"^[\d+\-*/().%\s]+$"
    if not re.match(allowed_pattern, cleaned):
        raise ValueError(
            f"表达式包含不允许的字符。仅支持数字、运算符 (+, -, *, /, %, **)、括号和小数点。"
            f"收到: {cleaned}"
        )

    # 确保不是空表达式
    if not re.search(r"\d", cleaned):
        raise ValueError("表达式必须包含至少一个数字")

    # 使用 eval 求值，builtins 设为空防注入
    result = eval(cleaned, {"__builtins__": {}}, {})
    return result


def calculator(expression: str) -> str:
    """执行数学计算。

    Args:
        expression: 数学表达式字符串，如 "1 + 2 * 3"。

    Returns:
        计算结果字符串。

    Examples:
        >>> calculator("1+1")
        '计算结果: 2'
        >>> calculator("10 * (2 + 3)")
        '计算结果: 50'
    """
    try:
        result = _safe_eval(expression)
        return f"计算结果: {result}"
    except Exception as e:
        return f"计算错误: {e}"


from src.tools.base import Tool

calculator_tool = Tool(
    name="calculator",
    description="执行数学计算。支持四则运算、括号、幂运算等。输入为数学表达式字符串。",
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "数学表达式，如 '1 + 2 * 3' 或 '10 ** 2'",
            }
        },
        "required": ["expression"],
    },
    func=calculator,
)
