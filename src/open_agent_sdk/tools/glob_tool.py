"""Glob tool - fast file pattern matching."""

import glob
import os


class GlobTool:
    description = (
        "Fast file pattern matching tool that works with any codebase size.\n"
        "Supports glob patterns like '**/*.js' or 'src/**/*.ts'.\n"
        "Returns matching file paths sorted by modification time.\n"
        "Use this tool when you need to find files by name patterns."
    )

    parameters = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "The glob pattern to match files against",
            },
            "path": {
                "type": "string",
                "description": "The directory to search in. If not specified, the current working directory will be used.",
            },
        },
        "required": ["pattern"],
    }

    @staticmethod
    async def execute(args: dict, cwd: str | None = None) -> str:
        pattern = args["pattern"]
        search_path = args.get("path") or cwd or os.getcwd()

        if not os.path.isdir(search_path):
            return f"Error: directory not found: {search_path}"

        full_pattern = os.path.join(search_path, pattern)

        try:
            matches = glob.glob(full_pattern, recursive=True)
        except Exception as e:
            return f"Error during glob: {e}"

        # Sort by modification time (newest first)
        try:
            matches.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        except Exception:
            matches.sort()

        if not matches:
            return f"No files matched pattern: {pattern} in {search_path}"

        result = f"Found {len(matches)} file(s):\n"
        for m in matches[:500]:  # Cap at 500 results
            result += f"{m}\n"
        if len(matches) > 500:
            result += f"\n... and {len(matches) - 500} more files"

        return result
