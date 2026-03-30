"""Trajectory collector - records agent conversations for training data export.

Outputs the same format as anthropic-openai-proxy's collector, enabling
direct cross-comparison of trajectories between Claude Agent SDK and
Open Agent SDK.
"""

import json
import os
import uuid
from datetime import datetime


class TrajectoryCollector:
    """Records agent loop conversations in OpenAI fine-tuning format."""

    def __init__(self, output_dir: str = "collected_data"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.conversations: list[dict] = []
        self._current: dict | None = None

    def start_conversation(self):
        """Start recording a new conversation."""
        conv_id = f"conv_{uuid.uuid4().hex[:16]}"
        self._current = {
            "conversation_id": conv_id,
            "tools": [],
            "messages": [],
            "metadata": {
                "model": "",
                "timestamp": datetime.now().isoformat(),
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "turns": 0,
            },
        }
        return conv_id

    def set_model(self, model: str):
        if self._current:
            self._current["metadata"]["model"] = model

    def set_tools(self, tool_definitions: list[dict]):
        """Record tool definitions (once per conversation)."""
        if self._current and not self._current["tools"]:
            self._current["tools"] = tool_definitions

    def add_system_message(self, content: str):
        if self._current:
            self._current["messages"].append({
                "role": "system",
                "content": content,
            })

    def add_user_message(self, content: str):
        if self._current:
            self._current["messages"].append({
                "role": "user",
                "content": content,
            })

    def add_assistant_message(self, content: str | None, tool_calls: list[dict] | None = None):
        """Record an assistant message with optional tool calls."""
        if not self._current:
            return
        msg = {"role": "assistant"}
        if content:
            msg["content"] = content
        else:
            msg["content"] = None
        if tool_calls:
            msg["tool_calls"] = tool_calls
        self._current["messages"].append(msg)
        self._current["metadata"]["turns"] += 1

    def add_tool_result(self, tool_call_id: str, content: str):
        if self._current:
            self._current["messages"].append({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": content,
            })

    def update_tokens(self, input_tokens: int, output_tokens: int):
        if self._current:
            self._current["metadata"]["total_input_tokens"] += input_tokens
            self._current["metadata"]["total_output_tokens"] += output_tokens

    def end_conversation(self) -> dict | None:
        """End the current conversation and add it to the collection."""
        if self._current is None:
            return None
        conv = self._current
        self._current = None
        self.conversations.append(conv)
        return conv

    def export_json(self, filename: str | None = None) -> str:
        """Export all conversations to a JSON file."""
        if not filename:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"training_data_{ts}.json"
        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.conversations, f, indent=2, ensure_ascii=False)
        return filepath

    def export_jsonl(self, filename: str | None = None) -> str:
        """Export all conversations to JSONL (one per line)."""
        if not filename:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"training_data_{ts}.jsonl"
        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            for conv in self.conversations:
                f.write(json.dumps(conv, ensure_ascii=False) + "\n")
        return filepath

    def stats(self) -> dict:
        total_msgs = sum(len(c["messages"]) for c in self.conversations)
        total_tool_calls = 0
        for c in self.conversations:
            for m in c["messages"]:
                if "tool_calls" in m and m["tool_calls"]:
                    total_tool_calls += len(m["tool_calls"])
        return {
            "conversations": len(self.conversations),
            "total_messages": total_msgs,
            "total_tool_calls": total_tool_calls,
        }
