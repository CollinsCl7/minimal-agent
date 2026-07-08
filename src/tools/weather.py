"""天气查询工具（Mock 实现）。

返回模拟的天气数据，用于演示工具调用流程。
"""

import random

# 预设城市的天气数据
_CITIES_WEATHER = {
    "北京": {"condition": "晴", "temp": 28, "humidity": 45},
    "上海": {"condition": "多云", "temp": 32, "humidity": 70},
    "广州": {"condition": "阵雨", "temp": 33, "humidity": 85},
    "深圳": {"condition": "多云转晴", "temp": 31, "humidity": 75},
    "杭州": {"condition": "阴", "temp": 26, "humidity": 65},
    "成都": {"condition": "小雨", "temp": 24, "humidity": 80},
    "tokyo": {"condition": "Sunny", "temp": 22, "humidity": 50},
    "london": {"condition": "Cloudy", "temp": 15, "humidity": 78},
    "new york": {"condition": "Partly Cloudy", "temp": 20, "humidity": 55},
}


def weather(city: str) -> str:
    """查询指定城市的天气（Mock）。

    支持中英文城市名。预设城市返回具体数据，未知城市随机生成。

    Args:
        city: 城市名称。

    Returns:
        天气信息字符串。
    """
    city_key = city.strip().lower()

    # 尝试精确匹配和部分匹配
    matched = None
    for key, data in _CITIES_WEATHER.items():
        if key in city_key or city_key in key:
            matched = data
            break

    if matched:
        return (
            f"{city} 天气:\n"
            f"  天气状况: {matched['condition']}\n"
            f"  温度: {matched['temp']}°C\n"
            f"  湿度: {matched['humidity']}%"
        )

    # 未知城市，生成随机天气
    conditions = ["晴", "多云", "阴", "小雨", "阵雨", "晴转多云"]
    temp = random.randint(10, 35)
    humidity = random.randint(30, 90)
    condition = random.choice(conditions)

    return (
        f"{city} 天气（模拟数据）:\n"
        f"  天气状况: {condition}\n"
        f"  温度: {temp}°C\n"
        f"  湿度: {humidity}%"
    )


from src.tools.base import Tool

weather_tool = Tool(
    name="weather",
    description="查询指定城市的天气信息。支持中英文城市名称。返回天气状况、温度和湿度。",
    parameters={
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "城市名称，如 '北京'、'上海'、'Tokyo' 等",
            }
        },
        "required": ["city"],
    },
    func=weather,
)
