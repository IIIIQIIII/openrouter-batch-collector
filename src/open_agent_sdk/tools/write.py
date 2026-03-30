"""Write tool - writes files to the filesystem."""

import os


class WriteTool:
    description = (
        "Writes a file to the local filesystem.\n"
        "This tool will overwrite the existing file if there is one at the provided path.\n"
        "ALWAYS prefer editing existing files in the codebase. NEVER write new files unless explicitly required."
    )

    parameters = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "The absolute path to the file to write (must be absolute, not relative)",
            },
            "content": {
                "type": "string",
                "description": "The content to write to the file",
            },
        },
        "required": ["file_path", "content"],
    }

    @staticmethod
    async def execute(args: dict) -> str:
        file_path = args["file_path"]
        content = args["content"]

        if not os.path.isabs(file_path):
            return f"Error: file_path must be an absolute path, got: {file_path}"

        # Create parent directories if needed
        parent = os.path.dirname(file_path)
        if parent and not os.path.exists(parent):
            try:
                os.makedirs(parent, exist_ok=True)
            except Exception as e:
                return f"Error creating directory {parent}: {e}"

        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(content)
            bytes_written = len(content.encode("utf-8"))
            return f"File created successfully at: {file_path} ({bytes_written} bytes)"
        except PermissionError:
            return f"Error: permission denied writing to {file_path}"
        except Exception as e:
            return f"Error writing file: {e}"
