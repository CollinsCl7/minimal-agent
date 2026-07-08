"""工具体系测试。

测试 Tool 基类、ToolRegistry、以及三个工具的执行逻辑。
"""

import pytest
from src.tools.base import Tool, ToolRegistry
from src.tools.calculator import calculator, calculator_tool, _safe_eval
from src.tools.search import search, search_tool
from src.tools.weather import weather, weather_tool


class TestTool:
    """Tool 基类测试。"""

    def test_tool_creation(self):
        """测试 Tool 对象创建。"""
        def dummy_func(x: str) -> str:
            return f"result: {x}"

        tool = Tool(
            name="dummy",
            description="A dummy tool",
            parameters={
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "required": ["x"],
            },
            func=dummy_func,
        )

        assert tool.name == "dummy"
        assert tool.description == "A dummy tool"
        assert "x" in tool.parameters["properties"]

    def test_tool_to_openai_schema(self):
        """测试 OpenAI schema 转换。"""
        def dummy_func(x: str) -> str:
            return f"result: {x}"

        tool = Tool(
            name="dummy",
            description="A dummy tool",
            parameters={"type": "object", "properties": {}},
            func=dummy_func,
        )

        schema = tool.to_openai_schema()
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "dummy"
        assert schema["function"]["description"] == "A dummy tool"

    def test_tool_execute_success(self):
        """测试工具正常执行。"""
        def add(a: int, b: int) -> str:
            return str(a + b)

        tool = Tool(
            name="add",
            description="Add two numbers",
            parameters={"type": "object", "properties": {}},
            func=add,
        )

        result = tool.execute(a=1, b=2)
        assert result == "3"

    def test_tool_execute_exception(self):
        """测试工具执行异常处理。"""
        def failing_func() -> str:
            raise ValueError("test error")

        tool = Tool(
            name="failing",
            description="A tool that fails",
            parameters={"type": "object", "properties": {}},
            func=failing_func,
        )

        result = tool.execute()
        assert "工具执行失败" in result
        assert "ValueError" in result


class TestToolRegistry:
    """ToolRegistry 测试。"""

    def test_register_and_get(self):
        """测试工具注册和查找。"""
        registry = ToolRegistry()

        def dummy(x: str) -> str:
            return x

        tool = Tool(name="dummy", description="d", parameters={}, func=dummy)
        registry.register(tool)

        assert registry.get("dummy") is tool
        assert registry.get("nonexistent") is None
        assert len(registry) == 1

    def test_register_duplicate(self):
        """测试同名工具覆盖。"""
        registry = ToolRegistry()

        def f1() -> str:
            return "v1"

        def f2() -> str:
            return "v2"

        registry.register(Tool(name="t", description="d1", parameters={}, func=f1))
        registry.register(Tool(name="t", description="d2", parameters={}, func=f2))

        # 应该被覆盖，执行返回 "v2"
        result = registry.execute("t", {})
        assert result == "v2"

    def test_execute(self):
        """测试工具执行。"""
        registry = ToolRegistry()

        def greet(name: str) -> str:
            return f"Hello, {name}!"

        registry.register(Tool(
            name="greet",
            description="Greet someone",
            parameters={"type": "object", "properties": {}},
            func=greet,
        ))

        result = registry.execute("greet", {"name": "World"})
        assert result == "Hello, World!"

    def test_execute_unknown_tool(self):
        """测试执行未知工具。"""
        registry = ToolRegistry()
        result = registry.execute("nonexistent", {})
        assert "未知工具" in result
        assert "nonexistent" in result

    def test_get_openai_schemas(self):
        """测试获取 OpenAI schema。"""
        registry = ToolRegistry()

        def t1() -> str:
            return ""

        def t2() -> str:
            return ""

        registry.register(Tool(name="t1", description="d1", parameters={"type": "object", "properties": {}}, func=t1))
        registry.register(Tool(name="t2", description="d2", parameters={"type": "object", "properties": {}}, func=t2))

        schemas = registry.get_openai_schemas()
        assert len(schemas) == 2
        names = [s["function"]["name"] for s in schemas]
        assert "t1" in names
        assert "t2" in names

    def test_list_names(self):
        """测试列出工具名称。"""
        registry = ToolRegistry()
        assert registry.list_names() == []

        def t() -> str:
            return ""

        registry.register(Tool(name="test", description="d", parameters={}, func=t))
        assert registry.list_names() == ["test"]


class TestCalculator:
    """Calculator 工具测试。"""

    def test_simple_addition(self):
        result = calculator("1 + 1")
        assert "2" in result

    def test_complex_expression(self):
        result = calculator("10 * (2 + 3)")
        assert "50" in result

    def test_power(self):
        result = calculator("2 ** 10")
        assert "1024" in result

    def test_negative_numbers(self):
        result = calculator("-5 + 3")
        assert "-2" in result

    def test_float_result(self):
        result = calculator("10 / 3")
        assert "3.33" in result

    def test_safe_eval_rejects_code(self):
        """测试安全校验拒绝危险输入。"""
        with pytest.raises(ValueError):
            _safe_eval("__import__('os').system('ls')")

    def test_safe_eval_rejects_empty(self):
        """测试空表达式。"""
        with pytest.raises(ValueError):
            _safe_eval("+")

    def test_calculator_handles_invalid(self):
        """测试计算器处理无效输入。"""
        result = calculator("abc")
        assert "计算错误" in result or "错误" in result

    def test_calculator_tool_schema(self):
        """测试 calculator tool 的 schema 完整性。"""
        assert calculator_tool.name == "calculator"
        assert "expression" in calculator_tool.parameters.get("properties", {})
        assert "expression" in calculator_tool.parameters.get("required", [])


class TestSearch:
    """Search 工具测试。"""

    def test_search_existing_keyword(self):
        result = search("python")
        assert "Python" in result
        assert "Guido" in result

    def test_search_nonexistent(self):
        result = search("zzz_nonexistent_keyword_zzz")
        assert "未找到" in result

    def test_search_case_insensitive(self):
        result = search("PYTHON")
        assert "Python" in result

    def test_search_tool_schema(self):
        assert search_tool.name == "search"
        assert "query" in search_tool.parameters.get("properties", {})


class TestWeather:
    """Weather 工具测试。"""

    def test_weather_beijing(self):
        result = weather("北京")
        assert "北京" in result
        assert "温度" in result

    def test_weather_unknown_city(self):
        result = weather("火星")
        assert "天气" in result
        assert "温度" in result  # 随机生成也应该有温度

    def test_weather_case_insensitive(self):
        result = weather("BEIJING")
        # 应该能匹配到北京（部分匹配）
        assert "天气" in result

    def test_weather_tool_schema(self):
        assert weather_tool.name == "weather"
        assert "city" in weather_tool.parameters.get("properties", {})
