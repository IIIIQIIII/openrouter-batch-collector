"""Edit tool - performs exact string replacements in files."""

import os


class EditTool:
    description = (
        "Performs exact string replacements in files.\n"
        "The edit will FAIL if old_string is not unique in the file. "
        "Either provide a larger string with more surrounding context to make it unique "
        "or use replace_all to change every instance of old_string.\n"
        "Use replace_all for replacing and renaming strings across the file."
    )

    parameters = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "The absolute path to the file to modify",
            },
            "old_string": {
                "type": "string",
                "description": "The text to replace",
            },
            "new_string": {
                "type": "string",
                "description": "The text to replace it with (must be different from old_string)",
            },
            "replace_all": {
                "type": "boolean",
                "default": False,
                "description": "Replace all occurrences of old_string (default false)",
            },
        },
        "required": ["file_path", "old_string", "new_string"],
    }

    @staticmethod
    async def execute(args: dict) -> str:
        file_path = args["file_path"]
        old_string = args["old_string"]
        new_string = args["new_string"]
        replace_all = args.get("replace_all", False)

        if not os.path.isabs(file_path):
            return f"Error: file_path must be an absolute path, got: {file_path}"

        if not os.path.exists(file_path):
            return f"Error: file not found: {file_path}"

        if old_string == new_string:
            return "Error: old_string and new_string must be different"

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
        except Exception as e:
            return f"Error reading file: {e}"

        count = content.count(old_string)

        if count == 0:
            return f"Error: old_string not found in {file_path}. Make sure the string matches exactly, including whitespace and indentation."

        if count > 1 and not replace_all:
            return (
                f"Error: old_string appears {count} times in {file_path}. "
                f"Provide more context to make it unique, or set replace_all=true."
            )

        if replace_all:
            new_content = content.replace(old_string, new_string)
            replacements = count
        else:
            new_content = content.replace(old_string, new_string, 1)
            replacements = 1

        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(new_content)
            return f"The file {file_path} has been updated successfully. ({replacements} replacement(s) made)"
        except Exception as e:
            return f"Error writing file: {e}"
