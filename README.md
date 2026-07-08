# Minimal Agent — 从零实现的最小可用 Agent

一个不依赖任何现有 Agent 框架（LangGraph/OpenHands/OpenClaw），从零自实现核心运行时的 AI Agent。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env 文件，填写你的 API Key 和 Base URL
```

`.env` 配置项说明：

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `OPENAI_API_KEY` | API 密钥（必填） | - |
| `OPENAI_BASE_URL` | API Base URL | `https://api.openai.com/v1` |
| `OPENAI_MODEL` | 模型名称 | `gpt-4o` |
| `AGENT_MAX_TURNS` | 单次对话最大轮次 | `20` |
| `AGENT_SYSTEM_PROMPT` | 系统提示词 | 内置默认提示词 |

> **兼容性**: 支持所有 OpenAI 兼容 API（如 DeepSeek、Qwen 等），只需修改 `OPENAI_BASE_URL` 和 `OPENAI_MODEL`。

### 3. 运行

```bash
python3 -m src.cli
```

### 4. 运行测试

```bash
python3 -m pytest tests/ -v
```

## CLI 命令

| 命令 | 说明 |
|------|------|
| `:new <name>` | 创建新 Session |
| `:switch <id>` | 切换到指定 Session |
| `:sessions` | 列出所有 Session |
| `:delete <id>` | 删除指定 Session |
| `:tools` | 列出可用工具 |
| `:help` | 显示帮助 |
| `:quit` | 退出 |

## 系统设计

### 架构概览

```
┌──────────────────────────────────────────────┐
│                  CLI (cli.py)                │
│            Rich 美化交互界面                   │
└──────────────────┬───────────────────────────┘
                   │
┌──────────────────▼───────────────────────────┐
│              Agent Runtime (agent.py)         │
│                                                │
│   while turn < max_turns:                      │
│     response = llm.chat(messages, tools)       │
│     if final → 返回给用户                       │
│     if tool_call → 执行工具 → 结果回传 → 继续   │
└────┬──────────────────────┬──────────────────┘
     │                      │
┌────▼──────┐    ┌──────────▼──────────┐
│  Session   │    │   Tool Registry     │
│  Manager   │    │  ┌────────────────┐ │
│ ┌────────┐ │    │  │  calculator    │ │
│ │Session1│ │    │  │  search (mock) │ │
│ │Session2│ │    │  │  weather (mock)│ │
│ └────────┘ │    │  └────────────────┘ │
└────┬───────┘    └─────────────────────┘
     │
┌────▼──────────┐    ┌──────────────────┐
│    Context     │    │    LLM Client    │
│    Manager     │───▶│   (OpenAI API)   │
│  消息历史+压缩  │    └──────────────────┘
└───────────────┘
```

### 核心模块

#### 1. Agent Runtime (`agent.py`)

Agent 的核心循环，实现 **感知-决策-执行** 的基本范式：

1. **接收用户输入** → 添加到 Context
2. **LLM 决策** → 判断是直接回复还是调用工具
3. **工具执行** → 如 LLM 决定调用工具，执行并返回结果
4. **循环判断** → 工具结果传入 LLM，继续决策直到获得最终回复
5. **终结** → 返回最终回复给用户，或超出最大轮次

设计要点：
- `max_turns` 限制单次对话的 LLM 调用次数（防止死循环）
- 通过 `AgentCallbacks` 暴露内部事件（工具调用、思考过程等），CLI 层可实时展示
- 异常安全：LLM 调用失败、工具执行异常均有兜底处理

#### 2. Tool 体系 (`tools/`)

实现了工具注册机制，LLM 基于 Schema 自主决策调用：

- **Tool 基类** (`base.py`)：定义工具的数据模型（名称、描述、参数 JSON Schema、执行函数）
- **ToolRegistry** (`base.py`)：工具注册中心，管理工具的注册、查找、OpenAI Schema 导出和执行
- **三个内置工具**：
  | 工具 | 实现 | 参数 |
  |------|------|------|
  | `calculator` | 安全的 `eval()`，仅允许数学字符 | `expression: str` |
  | `search` | Mock 实现，预设关键词匹配 | `query: str` |
  | `weather` | Mock 实现，预设城市数据+随机生成 | `city: str` |

#### 3. LLM Client (`llm.py`)

封装 OpenAI 兼容 API，输出统一的 `LLMResponse`：

```
LLMResponse:
  type: "final" | "tool_call"
  content: str
  tool_calls: [{name, arguments}]
  thinking: str | None
```

- 支持 Native Function Calling（`tool_choice: "auto"`）
- 自动提取 DeepSeek 等模型的 `reasoning_content` 作为思考过程
- 内置重试机制（可配置）

#### 4. Session Manager (`session.py`)

多会话管理，Session 之间完全隔离：

- 每个 Session 持有独立的 `ContextManager`，保证不同窗口/会话互不影响
- 支持创建、切换、列表、删除
- 用户可随时切换回任意 Session 继续对话

#### 5. Context Manager (`context.py`)

对话上下文管理，核心职责：

- **消息存储**：OpenAI Chat API 格式的消息列表
- **轮次追踪**：以用户消息次数为单位计轮
- **基础压缩**：当轮次超出 `max_turns` 时自动裁剪最早轮次
- **追问支持**：历史消息完整保留在 Context 中，LLM 可自然理解上下文

### Memory 的召回时机与放置方式

本项目采用 **全量上下文窗口内记忆** 策略，不实现独立的向量化长期记忆模块。设计如下：

#### 召回时机（What to recall & When）

| 时机 | 操作 | 说明 |
|------|------|------|
| **每次 LLM 调用** | 将完整的 Context Messages 传入 | LLM 基于全量上下文理解当前对话状态 |
| **追问时** | 自然召回 | Context 中保留所有历史消息，LLM 自动理解 "那明天呢？" 指代上文提到的城市 |
| **跨轮工具调用** | 工具结果在 Context 中 | 之前查询过的天气、计算过的结果都在历史中，LLM 可直接引用 |
| **Session 切换** | 加载该 Session 的 Context | 回到之前的窗口时，该 Session 的所有历史消息都在 |

#### 放置方式（Where to place）

Context 中的消息按以下优先级组织：

1. **System Prompt**（始终在开头）
   - `{"role": "system", "content": "..."}`
   - 定义 Agent 的角色和行为规范

2. **对话轮次**（按时间顺序排列）
   - `{"role": "user", "content": "..."}` — 用户输入
   - `{"role": "assistant", "content": "...", "tool_calls": [...]}` — Agent 思考/工具调用决策
   - `{"role": "tool", "tool_call_id": "...", "content": "..."}` — 工具执行结果
   - `{"role": "assistant", "content": "..."}` — Agent 最终回复

3. **压缩摘要**（当 Context 过长时插入）
   - `{"role": "system", "content": "[上下文压缩提示: ...]"}` — 标记裁剪位置

#### 压缩策略

- **触发条件**：用户消息轮次 > `max_turns`（默认 20）
- **保留**：System Prompt + 最近 `max_turns` 轮的完整对话（含工具调用细节）
- **丢弃**：超出部分的早期消息（用户输入 + Agent 回复 + 工具调用中间过程）
- **标记**：在保留消息前插入一条 system 消息说明已裁剪

## 项目结构

```
0_agent/
├── src/
│   ├── __init__.py
│   ├── agent.py            # Agent Runtime（核心循环）
│   ├── llm.py              # LLM Client 封装
│   ├── config.py           # 配置管理
│   ├── context.py          # Context Manager
│   ├── session.py          # Session Manager
│   ├── cli.py              # CLI 交互入口
│   └── tools/
│       ├── __init__.py
│       ├── base.py         # Tool 基类 + ToolRegistry
│       ├── calculator.py   # 计算器工具
│       ├── search.py       # 搜索工具（mock）
│       └── weather.py      # 天气工具（mock）
├── tests/
│   ├── __init__.py
│   ├── test_agent.py       # Agent 循环测试（Mock LLM）
│   ├── test_context.py     # Context 管理 + 压缩测试
│   ├── test_session.py     # Session 管理 + 隔离测试
│   └── test_tools.py       # 工具注册 + 执行测试
├── requirements.txt
├── .env.example
└── README.md
```

## AI Prompt 与问题解决记录

### 核心 Prompt 策略

Agent 使用 OpenAI 原生 Function Calling 机制，无需手动构造复杂的 Prompt 工程：

1. **System Prompt**：定义 Agent 角色和工具使用指南
2. **Tool Schema 自动注入**：通过 `tools` 参数传入，LLM 自动理解参数语义
3. **对话历史全量传入**：无需额外的记忆召回 Prompt

### 问题与解决方案

| # | 问题 | 解决方案 |
|---|------|----------|
| 1 | Calculator 安全性 | 使用正则白名单过滤，仅允许数学字符，`eval` 时设置 `__builtins__={}` |
| 2 | LLM 工具调用可能存在幻觉参数（JSON 不合法） | `tool_call.arguments` 的 JSON 解析失败时降级为空 dict |
| 3 | Context 过长导致 API 成本高/超 Token 限制 | 基础压缩：超出 max_turns 时裁剪早期轮次 |
| 4 | 多 Session 切换后上下文丢失 | 每个 Session 持有独立 ContextManager，Session Manager 管理生命周期 |
| 5 | Agent 可能陷入工具调用死循环 | max_turns 限制 + 超出后友好降级提示 |
| 6 | API 调用瞬时失败 | 内置重试机制（可配置重试次数） |
