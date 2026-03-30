"""Core tool implementations replicating Claude Code built-in tools."""

from .read import ReadTool
from .write import WriteTool
from .edit import EditTool
from .bash import BashTool
from .glob_tool import GlobTool
from .grep import GrepTool
from .agent import AgentTool

ALL_TOOLS = {
    "Read": ReadTool,
    "Write": WriteTool,
    "Edit": EditTool,
    "Bash": BashTool,
    "Glob": GlobTool,
    "Grep": GrepTool,
    "Agent": AgentTool,
}


def get_tool_definitions(tool_names: list[str] | None = None) -> list[dict]:
    """Get OpenAI-format tool definitions for specified tools (or all)."""
    names = tool_names or list(ALL_TOOLS.keys())
    definitions = []
    for name in names:
        if name in ALL_TOOLS:
            tool_cls = ALL_TOOLS[name]
            definitions.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool_cls.description,
                    "parameters": tool_cls.parameters,
                },
            })
    return definitions


def get_tool_executor(tool_name: str):
    """Get the executor class for a tool."""
    if tool_name in ALL_TOOLS:
        return ALL_TOOLS[tool_name]
    return None
