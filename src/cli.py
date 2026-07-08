"""CLI 交互界面。

基于 Rich 库的命令行 Agent 交互界面，支持:
- 自然语言对话
- 会话管理命令 (:new, :switch, :sessions, :delete)
- 工具列表查询 (:tools)
- 实时工具调用 Trace 展示
"""

import logging
import sys

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich import box

from src.agent import Agent, AgentCallbacks
from src.config import config
from src.llm import get_llm_client
from src.session import get_session_manager
from src.tools import ToolRegistry
from src.tools.calculator import calculator_tool
from src.tools.search import search_tool
from src.tools.weather import weather_tool

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stderr)],
)

logger = logging.getLogger("cli")

# Rich Console
console = Console()


def _create_tool_registry() -> ToolRegistry:
    """创建并注册所有工具的 ToolRegistry。"""
    registry = ToolRegistry()
    registry.register(calculator_tool)
    registry.register(search_tool)
    registry.register(weather_tool)
    return registry


class AgentCLI:
    """Agent CLI 交互界面。

    管理 CLI 的输入循环和显示逻辑。
    """

    def __init__(self):
        # 验证配置
        try:
            config.validate()
        except ValueError as e:
            console.print(f"[red]配置错误: {e}[/red]")
            console.print("[yellow]请复制 .env.example 为 .env 并填写 API Key[/yellow]")
            sys.exit(1)

        # 初始化核心组件
        self._registry = _create_tool_registry()
        self._llm = get_llm_client()
        self._session_mgr = get_session_manager()
        self._agent = Agent(tool_registry=self._registry, llm_client=self._llm)

        # 确保有一个默认 session
        self._session_mgr.ensure_current()

    def run(self) -> None:
        """启动 CLI 主循环。"""
        self._print_banner()

        while True:
            try:
                session = self._session_mgr.get_current()
                prompt = Text(f"\n[{session.id}] {session.name} > ", style="bold green")
                user_input = console.input(prompt).strip()

                if not user_input:
                    continue

                # 处理命令
                if user_input.startswith(":"):
                    self._handle_command(user_input)
                    continue

                # 正常对话
                self._handle_conversation(user_input)

            except KeyboardInterrupt:
                console.print("\n[yellow]使用 :quit 退出[/yellow]")
            except EOFError:
                console.print("\n[yellow]再见！[/yellow]")
                break

    def _handle_command(self, cmd: str) -> None:
        """处理 CLI 命令。"""
        parts = cmd.split(maxsplit=1)
        command = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        if command == ":quit" or command == ":q":
            console.print("[yellow]再见！[/yellow]")
            sys.exit(0)

        elif command == ":new":
            name = arg if arg else None
            session = self._session_mgr.create(name)
            console.print(f"[green]✓ 创建 Session: [[{session.id}]] {session.name}[/green]")

        elif command == ":switch":
            if not arg:
                console.print("[red]用法: :switch <id或名称>[/red]")
                return
            try:
                session = self._session_mgr.switch(arg)
                console.print(f"[green]✓ 切换到: [[{session.id}]] {session.name}[/green]")
            except ValueError as e:
                console.print(f"[red]{e}[/red]")

        elif command == ":sessions" or command == ":ls":
            self._list_sessions()

        elif command == ":delete":
            if not arg:
                console.print("[red]用法: :delete <session_id>[/red]")
                return
            if self._session_mgr.delete(arg):
                console.print(f"[green]✓ 已删除 Session: {arg}[/green]")
            else:
                console.print(f"[red]Session 不存在: {arg}[/red]")

        elif command == ":tools":
            self._list_tools()

        elif command == ":help" or command == ":h":
            self._print_help()

        else:
            console.print(f"[red]未知命令: {command}。输入 :help 查看帮助。[/red]")

    def _handle_conversation(self, user_input: str) -> None:
        """处理一次用户对话。"""
        session = self._session_mgr.get_current()
        if session is None:
            console.print("[red]没有活跃的 Session，请使用 :new 创建[/red]")
            return

        # 显示"思考中"状态
        status = console.status("[bold yellow]Agent 思考中...[/bold yellow]", spinner="dots")
        status.start()

        try:
            # 设置回调以实时展示
            callbacks = AgentCallbacks(
                on_thinking=lambda t: self._show_thinking(t),
                on_tool_call=self._on_tool_call,
                on_tool_result=self._on_tool_result,
                on_final_answer=lambda a: None,  # 最终答案在下方显示
            )

            # 运行 Agent
            result = self._agent.run(user_input, session.context, callbacks)

        finally:
            status.stop()

        # 显示最终回复
        console.print()
        console.print(
            Panel(
                Markdown(result),
                title=f"[bold blue]Agent[/bold blue]",
                border_style="blue",
            )
        )

    def _on_tool_call(self, name: str, args: dict) -> None:
        """工具调用时的回调。"""
        args_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
        console.print(f"  [bold magenta]🔧 {name}[/bold magenta]({args_str})")

    def _on_tool_result(self, _name: str, result: str) -> None:
        """工具返回结果时的回调。"""
        # 截断过长的结果
        display = result[:300] + "..." if len(result) > 300 else result
        console.print(f"  [dim]📋 {display}[/dim]")

    def _show_thinking(self, thinking: str) -> None:
        """显示思考过程。"""
        if thinking:
            display = thinking[:200] + "..." if len(thinking) > 200 else thinking
            console.print(f"  [dim italic]💭 {display}[/dim italic]")

    def _list_sessions(self) -> None:
        """列出所有 Session。"""
        sessions = self._session_mgr.list_sessions()
        if not sessions:
            console.print("[yellow]没有 Session[/yellow]")
            return

        current = self._session_mgr.get_current()
        table = Table(title="Sessions", box=box.SIMPLE)
        table.add_column("ID", style="cyan", width=4, justify="center")
        table.add_column("名称", style="green")
        table.add_column("轮次", justify="right")
        table.add_column("状态")

        for s in sessions:
            is_current = s == current
            marker = "[bold]◀ 当前[/bold]" if is_current else ""
            table.add_row(
                s.id,
                s.name,
                str(s.context.get_turn_count()),
                marker,
            )

        console.print(table)

    def _list_tools(self) -> None:
        """列出所有可用工具。"""
        table = Table(title="可用工具", box=box.SIMPLE)
        table.add_column("工具名", style="cyan")
        table.add_column("描述")

        for name in self._registry.list_names():
            tool = self._registry.get(name)
            if tool:
                table.add_row(name, tool.description)

        console.print(table)

    def _print_banner(self) -> None:
        """打印启动横幅。"""
        banner = Panel(
            "[bold cyan]Minimal Agent[/bold cyan] — 从零实现的最小可用 Agent\n\n"
            "[dim]"
            "  :new <name>    创建新 Session\n"
            "  :switch <id>   切换 Session\n"
            "  :sessions      列出所有 Session\n"
            "  :delete <id>   删除 Session\n"
            "  :tools         列出可用工具\n"
            "  :help          显示帮助\n"
            "  :quit          退出\n"
            "[/dim]",
            title="[bold]🚀 欢迎[/bold]",
            border_style="cyan",
        )
        console.print(banner)

    def _print_help(self) -> None:
        """打印帮助信息。"""
        help_text = """
        [bold]可用命令:[/bold]

        [cyan]:new <name>[/cyan]    创建新 Session（name 可选）
        [cyan]:switch <id>[/cyan]   切换到指定 Session
        [cyan]:sessions[/cyan]      列出所有 Session
        [cyan]:delete <id>[/cyan]   删除指定 Session
        [cyan]:tools[/cyan]         列出可用工具
        [cyan]:help[/cyan]          显示此帮助
        [cyan]:quit[/cyan]          退出程序

        [bold]直接输入文字即可与 Agent 对话。[/bold]
        """
        console.print(Panel(help_text, title="帮助"))


def main():
    """CLI 入口。"""
    cli = AgentCLI()
    cli.run()


if __name__ == "__main__":
    main()
