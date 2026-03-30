"""Bash tool - executes shell commands using project uv environment."""

import asyncio
import os
import re


class BashTool:
    description = (
        "Executes a given bash command in a persistent shell session with optional timeout.\n"
        "The command argument is required.\n"
        "You can specify an optional timeout in milliseconds (up to 600000ms / 10 minutes). "
        "If not specified, commands will timeout after 120000ms (2 minutes).\n"
        "If the output exceeds 30000 characters, output will be truncated.\n\n"
        "IMPORTANT: This project uses `uv` for Python environment management.\n"
        "- To run Python scripts: `uv run python script.py`\n"
        "- To install packages: `uv pip install package_name`\n"
        "- Do NOT use bare `python` or `python3` — always use `uv run python`.\n"
        "- Do NOT use bare `pip` — always use `uv pip`."
    )

    parameters = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The command to execute",
            },
            "timeout": {
                "type": "number",
                "description": "Optional timeout in milliseconds (max 600000)",
            },
            "description": {
                "type": "string",
                "description": "Clear, concise description of what this command does in 5-10 words",
            },
        },
        "required": ["command"],
    }

    # Pattern to detect bare python/python3/pip calls that should use uv
    _BARE_PYTHON_RE = re.compile(
        r'(?<![a-zA-Z0-9_/])(?:python3?|pip3?)\s',
    )

    @staticmethod
    async def execute(args: dict, cwd: str | None = None) -> str:
        command = args["command"]
        timeout_ms = min(args.get("timeout", 120000), 600000)
        timeout_s = timeout_ms / 1000

        env = os.environ.copy()

        # Find the project root (where pyproject.toml lives) for uv context
        # Walk up from cwd to find pyproject.toml
        project_root = None
        if cwd:
            check_dir = cwd
            for _ in range(10):  # max 10 levels up
                if os.path.isfile(os.path.join(check_dir, "pyproject.toml")):
                    project_root = check_dir
                    break
                parent = os.path.dirname(check_dir)
                if parent == check_dir:
                    break
                check_dir = parent

        # Set UV_PROJECT_ENVIRONMENT if we found a project root
        # This tells uv which environment to use even when cwd is a subdirectory
        if project_root:
            venv_path = os.path.join(project_root, ".venv")
            if os.path.isdir(venv_path):
                env["VIRTUAL_ENV"] = venv_path
                # Ensure .venv/bin is on PATH
                venv_bin = os.path.join(venv_path, "bin")
                path_parts = env.get("PATH", "").split(os.pathsep)
                if venv_bin not in path_parts:
                    path_parts.insert(0, venv_bin)
                    env["PATH"] = os.pathsep.join(path_parts)

        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=cwd,
                env=env,
            )

            try:
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.communicate()
                return f"Command timed out after {timeout_s}s\nPartial output may be available."

            output = stdout.decode("utf-8", errors="replace")

            # Truncate if too long
            if len(output) > 30000:
                output = output[:15000] + "\n\n... (truncated) ...\n\n" + output[-15000:]

            exit_code = proc.returncode
            if exit_code != 0:
                return f"{output}\n\nExit code: {exit_code}"

            return output if output else "(no output)"

        except Exception as e:
            return f"Error executing command: {e}"
