"""Read tool - reads files from the filesystem."""

import os


class ReadTool:
    description = (
        "Reads a file from the local filesystem. You can access any file directly by using this tool.\n"
        "The file_path parameter must be an absolute path, not a relative path.\n"
        "By default, it reads up to 2000 lines starting from the beginning of the file.\n"
        "You can optionally specify a line offset and limit for long files.\n"
        "Results are returned using cat -n format, with line numbers starting at 1.\n"
        "Any lines longer than 2000 characters will be truncated."
    )

    parameters = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "The absolute path to the file to read",
            },
            "offset": {
                "type": "number",
                "description": "The line number to start reading from. Only provide if the file is too large to read at once",
            },
            "limit": {
                "type": "number",
                "description": "The number of lines to read. Only provide if the file is too large to read at once.",
            },
        },
        "required": ["file_path"],
    }

    @staticmethod
    async def execute(args: dict) -> str:
        file_path = args["file_path"]
        offset = int(args.get("offset", 0))
        limit = int(args.get("limit", 2000))

        if not os.path.isabs(file_path):
            return f"Error: file_path must be an absolute path, got: {file_path}"

        if not os.path.exists(file_path):
            return f"Error: file not found: {file_path}"

        if os.path.isdir(file_path):
            return f"Error: {file_path} is a directory, not a file. Use Bash with 'ls' to list directory contents."

        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                all_lines = f.readlines()
        except PermissionError:
            return f"Error: permission denied reading {file_path}"
        except Exception as e:
            return f"Error reading file: {e}"

        total_lines = len(all_lines)

        # offset is 1-indexed line number; convert to 0-indexed
        start = max(0, offset - 1) if offset > 0 else 0
        end = min(total_lines, start + limit)
        selected = all_lines[start:end]

        # Format with line numbers (cat -n style)
        result_lines = []
        for i, line in enumerate(selected, start=start + 1):
            # Truncate long lines
            line = line.rstrip("\n")
            if len(line) > 2000:
                line = line[:2000] + "..."
            result_lines.append(f"     {i}\t{line}")

        # Add truncation notice if file was not fully shown
        if end < total_lines:
            result_lines.append(f"\n(File truncated: showing lines {start + 1}-{end} of {total_lines} total. Use offset to read more.)")

        return "\n".join(result_lines)
