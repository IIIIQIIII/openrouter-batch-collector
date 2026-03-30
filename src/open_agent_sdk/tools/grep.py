"""Grep tool - content search powered by ripgrep or fallback to Python re."""

import asyncio
import os
import re
import shutil


class GrepTool:
    description = (
        "A powerful search tool built on ripgrep.\n"
        "Supports full regex syntax (e.g., 'log.*Error', 'function\\s+\\w+').\n"
        "Filter files with glob parameter (e.g., '*.js', '**/*.tsx').\n"
        "Output modes: 'content' shows matching lines, 'files_with_matches' shows only file paths (default), "
        "'count' shows match counts."
    )

    parameters = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "The regular expression pattern to search for in file contents",
            },
            "path": {
                "type": "string",
                "description": "File or directory to search in. Defaults to current working directory.",
            },
            "glob": {
                "type": "string",
                "description": "Glob pattern to filter files (e.g. '*.js', '*.{ts,tsx}')",
            },
            "output_mode": {
                "type": "string",
                "enum": ["content", "files_with_matches", "count"],
                "description": "Output mode: 'content', 'files_with_matches' (default), or 'count'",
            },
            "-i": {
                "type": "boolean",
                "description": "Case insensitive search",
            },
            "-n": {
                "type": "boolean",
                "description": "Show line numbers in output. Defaults to true.",
            },
            "-B": {
                "type": "number",
                "description": "Number of lines to show before each match",
            },
            "-A": {
                "type": "number",
                "description": "Number of lines to show after each match",
            },
            "-C": {
                "type": "number",
                "description": "Number of lines to show before and after each match",
            },
            "head_limit": {
                "type": "number",
                "description": "Limit output to first N lines/entries",
            },
        },
        "required": ["pattern"],
    }

    @staticmethod
    async def execute(args: dict, cwd: str | None = None) -> str:
        pattern = args["pattern"]
        search_path = args.get("path") or cwd or os.getcwd()
        output_mode = args.get("output_mode", "files_with_matches")
        case_insensitive = args.get("-i", False)
        show_line_numbers = args.get("-n", True)
        before_ctx = args.get("-B")
        after_ctx = args.get("-A")
        context = args.get("-C")
        head_limit = args.get("head_limit", 0)
        glob_filter = args.get("glob")

        # Try ripgrep first, fall back to Python
        rg_path = shutil.which("rg")
        if rg_path:
            return await GrepTool._execute_rg(
                pattern, search_path, output_mode, case_insensitive,
                show_line_numbers, before_ctx, after_ctx, context,
                head_limit, glob_filter,
            )
        else:
            return await GrepTool._execute_python(
                pattern, search_path, output_mode, case_insensitive,
                head_limit, glob_filter,
            )

    @staticmethod
    async def _execute_rg(
        pattern, search_path, output_mode, case_insensitive,
        show_line_numbers, before_ctx, after_ctx, context,
        head_limit, glob_filter,
    ) -> str:
        cmd = ["rg", "--no-heading"]

        if output_mode == "files_with_matches":
            cmd.append("--files-with-matches")
        elif output_mode == "count":
            cmd.append("--count")

        if case_insensitive:
            cmd.append("-i")
        if show_line_numbers and output_mode == "content":
            cmd.append("-n")
        if before_ctx and output_mode == "content":
            cmd.extend(["-B", str(int(before_ctx))])
        if after_ctx and output_mode == "content":
            cmd.extend(["-A", str(int(after_ctx))])
        if context and output_mode == "content":
            cmd.extend(["-C", str(int(context))])
        if glob_filter:
            cmd.extend(["--glob", glob_filter])

        cmd.extend(["--", pattern, search_path])

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30)
            output = stdout.decode("utf-8", errors="replace")

            if not output.strip():
                return f"No matches found for pattern: {pattern}"

            if head_limit and head_limit > 0:
                lines = output.strip().split("\n")
                output = "\n".join(lines[:int(head_limit)])

            # Truncate if too long
            if len(output) > 30000:
                output = output[:15000] + "\n\n... (truncated) ...\n\n" + output[-15000:]

            return output
        except asyncio.TimeoutError:
            return "Error: grep timed out after 30s"
        except Exception as e:
            return f"Error running ripgrep: {e}"

    @staticmethod
    async def _execute_python(
        pattern, search_path, output_mode, case_insensitive,
        head_limit, glob_filter,
    ) -> str:
        """Fallback Python-based grep when ripgrep is not available."""
        flags = re.IGNORECASE if case_insensitive else 0
        try:
            regex = re.compile(pattern, flags)
        except re.error as e:
            return f"Error: invalid regex pattern: {e}"

        results = []
        count = 0
        limit = int(head_limit) if head_limit else 0

        if os.path.isfile(search_path):
            files = [search_path]
        else:
            files = []
            for root, dirs, filenames in os.walk(search_path):
                # Skip hidden dirs and common ignore dirs
                dirs[:] = [d for d in dirs if not d.startswith(".") and d not in {"node_modules", "__pycache__", ".git"}]
                for fname in filenames:
                    if glob_filter:
                        import fnmatch
                        if not fnmatch.fnmatch(fname, glob_filter):
                            continue
                    files.append(os.path.join(root, fname))

        for fpath in files:
            try:
                with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                    for line_no, line in enumerate(f, 1):
                        if regex.search(line):
                            if output_mode == "files_with_matches":
                                results.append(fpath)
                                break
                            elif output_mode == "count":
                                count += 1
                            else:
                                results.append(f"{fpath}:{line_no}:{line.rstrip()}")
                            if limit and len(results) >= limit:
                                break
            except (PermissionError, IsADirectoryError, UnicodeDecodeError):
                continue
            if limit and len(results) >= limit:
                break

        if output_mode == "count":
            return f"Total matches: {count}"

        if not results:
            return f"No matches found for pattern: {pattern}"

        return "\n".join(results)
