"""CLI entry point - interactive agent REPL."""

import asyncio
import json
import os
import sys

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from .agent_loop import AgentLoop
from .prompts.system_prompt import build_full_system_prompt


console = Console()


def print_tool_call(tool_name: str, tool_args: dict):
    """Display a tool call in the UI."""
    # Compact display
    if tool_name == "Read":
        detail = tool_args.get("file_path", "")
    elif tool_name == "Write":
        detail = tool_args.get("file_path", "")
    elif tool_name == "Edit":
        detail = tool_args.get("file_path", "")
    elif tool_name == "Bash":
        detail = tool_args.get("command", "")[:80]
    elif tool_name == "Glob":
        detail = tool_args.get("pattern", "")
    elif tool_name == "Grep":
        detail = tool_args.get("pattern", "")
    elif tool_name == "Agent":
        detail = tool_args.get("description", "")
    else:
        detail = json.dumps(tool_args)[:60]

    console.print(f"  [dim cyan]{tool_name}[/] {detail}")


def print_tool_result(tool_name: str, result: str):
    """Display a tool result (abbreviated)."""
    lines = result.split("\n")
    if len(lines) > 5:
        preview = "\n".join(lines[:3]) + f"\n  ... ({len(lines)} lines total)"
    else:
        preview = result

    if len(preview) > 300:
        preview = preview[:300] + "..."

    console.print(f"  [dim green]{preview}[/]")


class StreamPrinter:
    """Handles streaming text output."""

    def __init__(self):
        self._buffer = ""
        self._in_tool_phase = False

    def on_text(self, text: str):
        """Called for each text chunk during streaming."""
        sys.stdout.write(text)
        sys.stdout.flush()

    def on_tool_call(self, tool_name: str, tool_args: dict):
        """Called when a tool call starts."""
        if not self._in_tool_phase:
            sys.stdout.write("\n")
            self._in_tool_phase = True
        print_tool_call(tool_name, tool_args)

    def on_tool_result(self, tool_name: str, result: str):
        """Called when a tool returns."""
        print_tool_result(tool_name, result)
        self._in_tool_phase = False

    def reset(self):
        self._in_tool_phase = False


async def run_interactive():
    """Run the interactive REPL."""
    # Config from env
    api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    model = os.environ.get("MODEL", "anthropic/claude-sonnet-4")
    mode = os.environ.get("TOOL_MODE", "function_calling")  # "function_calling" or "xml"
    cwd = os.getcwd()

    # CLI args override
    if "--xml" in sys.argv:
        mode = "xml"
    if "--fc" in sys.argv:
        mode = "function_calling"

    if not api_key:
        console.print("[red]Error: Set OPENROUTER_API_KEY or OPENAI_API_KEY environment variable[/]")
        sys.exit(1)

    console.print(Panel(
        f"[bold]Open Agent SDK[/] v0.1.0\n"
        f"Model: [cyan]{model}[/]\n"
        f"Mode: [cyan]{mode}[/]\n"
        f"API: [dim]{base_url}[/]\n"
        f"CWD: [dim]{cwd}[/]",
        title="open-agent",
        border_style="blue",
    ))

    printer = StreamPrinter()

    agent = AgentLoop(
        api_key=api_key,
        base_url=base_url,
        model=model,
        cwd=cwd,
        mode=mode,
        system_prompt=build_full_system_prompt(cwd, mode=mode),
        stream=True,
        on_text=printer.on_text,
        on_tool_call=printer.on_tool_call,
        on_tool_result=printer.on_tool_result,
    )

    console.print("[dim]Type your message, or 'exit' to quit. Use Ctrl+C to interrupt.[/]\n")

    while True:
        try:
            user_input = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/]")
            break

        if not user_input.strip():
            continue
        if user_input.strip().lower() in ("exit", "quit", "/exit", "/quit"):
            console.print("[dim]Goodbye![/]")
            break

        printer.reset()
        console.print()

        try:
            result = await agent.run(user_input)
            # If streaming was used, text was already printed
            if not agent.stream and result:
                console.print(Markdown(result))
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted[/]")
        except Exception as e:
            console.print(f"\n[red]Error: {e}[/]")

        console.print(f"\n[dim]({agent.total_input_tokens} in / {agent.total_output_tokens} out tokens)[/]")


def main():
    """Entry point."""
    asyncio.run(run_interactive())


if __name__ == "__main__":
    main()
