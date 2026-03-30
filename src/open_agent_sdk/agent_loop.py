"""Core agent loop - handles the LLM <-> tool execution cycle.

Supports two tool calling modes:
- "function_calling": OpenAI API-level tool_calls (default)
- "xml": XML <tool_call>/<tool_response> in text (matching Claude Code local model format)
"""

import json
import os
import re
import time
from typing import AsyncIterator

import httpx

from .tools import get_tool_definitions, get_tool_executor
from .prompts.system_prompt import build_system_prompt
from .collector import TrajectoryCollector


# Regex for extracting XML tool calls from text
# Also match </tool_response> as closing tag (kimi-k2.5 sometimes confuses them)
_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_(?:call|response)>",
    re.DOTALL,
)

# Fallback regex for kimi-k2.5 native tool calling tokens:
#   <|tool_call_begin|> functions.ToolName:N <|tool_call_argument_begin|> {...} <|tool_call_end|>
_NATIVE_TOOL_CALL_RE = re.compile(
    r"<\|tool_call_begin\|>\s*functions\.(\w+):\d+\s*<\|tool_call_argument_begin\|>\s*(\{.*?\})\s*<\|tool_call_end\|>",
    re.DOTALL,
)

# Also match the section wrapper tokens for stripping
_NATIVE_SECTION_RE = re.compile(
    r"<\|tool_calls_section_begin\|>.*?<\|tool_calls_section_end\|>",
    re.DOTALL,
)


def _strip_tool_calls_from_text(text: str) -> str:
    """Remove tool call blocks from text, return the remaining text."""
    text = _TOOL_CALL_RE.sub("", text)
    text = _NATIVE_SECTION_RE.sub("", text)
    return text.strip()


def _parse_xml_tool_calls(text: str) -> tuple[list[dict], list[str]]:
    """Parse tool calls from assistant text output.

    Tries <tool_call> XML format first. If none found, falls back to
    kimi-k2.5 native <|tool_call_begin|> format.

    Returns:
        (tool_calls, errors): List of successfully parsed tool calls and list of error messages
    """
    # Primary: <tool_call>{"name": ..., "arguments": ...}</tool_call>
    matches = _TOOL_CALL_RE.findall(text)
    if matches:
        tool_calls = []
        errors = []
        for i, match in enumerate(matches):
            try:
                data = json.loads(match)
                # Support both "arguments" and "parameters" keys
                arguments = data.get("arguments") or data.get("parameters", {})
                tool_calls.append({
                    "name": data.get("name", ""),
                    "arguments": arguments,
                })
            except json.JSONDecodeError as e:
                # Record JSON parsing error for self-correction
                preview = match[:100] + ("..." if len(match) > 100 else "")

                # Check for brace/bracket mismatches first - most common issue
                open_braces = match.count('{')
                close_braces = match.count('}')
                open_brackets = match.count('[')
                close_brackets = match.count(']')

                suggestions = []

                # Provide specific guidance for brace/bracket mismatches
                if open_braces != close_braces:
                    diff = open_braces - close_braces
                    if diff > 0:
                        suggestions.append(f"Missing {diff} closing brace(s) '}}' - add them at the end of your JSON")
                    else:
                        suggestions.append(f"Extra {-diff} closing brace(s) '}}' - remove them")

                if open_brackets != close_brackets:
                    diff = open_brackets - close_brackets
                    if diff > 0:
                        suggestions.append(f"Missing {diff} closing bracket(s) ']' - add them at the end")
                    else:
                        suggestions.append(f"Extra {-diff} closing bracket(s) ']' - remove them")

                # If no obvious brace/bracket issues, provide other suggestions
                if not suggestions:
                    # Analyze which fields might be causing issues
                    field_analysis = []
                    try:
                        # Try to parse partial JSON to identify problematic fields
                        partial_data = json.loads(match[:e.pos] + "}")
                        # Check for potentially long fields
                        for key, val in partial_data.items():
                            if isinstance(val, str) and len(val) > 200:
                                field_analysis.append(f"'{key}' field is very long ({len(val)} chars)")
                            elif isinstance(val, dict):
                                for subkey, subval in val.items():
                                    if isinstance(subval, str) and len(subval) > 200:
                                        field_analysis.append(f"'{key}.{subkey}' field is very long ({len(subval)} chars)")
                    except:
                        pass

                    if field_analysis:
                        suggestions.append("Problematic fields: " + ", ".join(field_analysis))

                    suggestions.extend([
                        "Try breaking this into smaller tool calls",
                        "If using Bash with long scripts, use Write tool to create a file first"
                    ])

                error_msg = (
                    f"Tool call #{i+1} JSON parsing failed: {str(e)}\n"
                    f"The JSON appears to be incomplete or malformed.\n"
                    f"Preview: {preview}\n"
                    f"\nSuggestions:\n" + "\n".join(f"  - {s}" for s in suggestions)
                )
                errors.append(error_msg)
        if tool_calls or errors:
            return tool_calls, errors

    # Fallback: <|tool_call_begin|> functions.Read:0 <|tool_call_argument_begin|> {...} <|tool_call_end|>
    native_matches = _NATIVE_TOOL_CALL_RE.findall(text)
    if native_matches:
        tool_calls = []
        errors = []
        for tool_name, args_str in native_matches:
            try:
                args = json.loads(args_str)
                tool_calls.append({
                    "name": tool_name,
                    "arguments": args,
                })
            except json.JSONDecodeError as e:
                error_msg = f"Native tool call '{tool_name}' JSON parsing failed: {str(e)}"
                errors.append(error_msg)
        if tool_calls or errors:
            return tool_calls, errors

    return [], []


# Patterns that indicate the model is planning to use tools but forgot to include them
_INTENT_PATTERNS = re.compile(
    r"(?:I'll |I will |Let me |I'm going to |I need to |First,? I)"
    r".{0,40}"
    r"(?:read|writ|edit|search|find|look|explor|check|run|execut|creat|open|use |grep|glob)",
    re.IGNORECASE,
)

# Nudge message sent when model outputs text-only but appears to intend tool use
_NUDGE_MESSAGE = (
    "You described what you plan to do but did not include any tool calls. "
    "Please proceed and include the actual <tool_call> in your response. "
    "Do not just describe the action — execute it now."
)


def _format_tool_responses(tool_calls: list[dict], results: list[str]) -> str:
    """Format tool results as <tool_response> blocks for next user message."""
    parts = []
    for tc, result in zip(tool_calls, results):
        parts.append(f"<tool_response>\n{result}\n</tool_response>")
    return "\n".join(parts)


class AgentLoop:
    """
    The main agent loop replicating Claude Code's behavior:
    1. Send messages + tools to LLM
    2. If LLM returns tool_calls, execute them
    3. Append tool results and loop back to step 1
    4. If LLM returns text without tool_calls, we're done

    Supports mode="function_calling" (OpenAI API tools) or mode="xml" (text-based).
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://openrouter.ai/api/v1",
        model: str = "anthropic/claude-sonnet-4",
        cwd: str | None = None,
        max_turns: int = 50,
        tool_names: list[str] | None = None,
        system_prompt: str | None = None,
        append_system_prompt: str | None = None,
        verbose: bool = False,
        stream: bool = True,
        mode: str = "function_calling",
        on_text: callable = None,
        on_tool_call: callable = None,
        on_tool_result: callable = None,
        collector: TrajectoryCollector | None = None,
        reasoning: dict | None = None,
        provider: dict | None = None,
    ):
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url
        self.model = model
        self.cwd = cwd or os.getcwd()
        self.max_turns = max_turns
        self.tool_names = tool_names or ["Read", "Write", "Edit", "Bash", "Glob", "Grep", "Agent"]
        self.verbose = verbose
        self.stream = stream
        self.mode = mode  # "function_calling" or "xml"
        self.reasoning = reasoning  # OpenRouter reasoning config, e.g. {"effort": "low"}
        self.provider = provider  # OpenRouter provider preferences, e.g. {"order": ["Fireworks"]}

        # Build system prompt with correct mode
        base_prompt = system_prompt or build_system_prompt(
            self.cwd, mode=self.mode, tool_names=self.tool_names,
        )
        # Append additional prompt if provided (like data-analyst-agent's append mode)
        if append_system_prompt:
            self.system_prompt = base_prompt + "\n\n" + append_system_prompt
        else:
            self.system_prompt = base_prompt

        # Callbacks for UI integration
        self.on_text = on_text
        self.on_tool_call = on_tool_call
        self.on_tool_result = on_tool_result

        # Trajectory collector
        self.collector = collector

        # Conversation state
        self.messages: list[dict] = []
        # Only use API-level tool definitions in function_calling mode
        self.tools = get_tool_definitions(self.tool_names) if mode == "function_calling" else []
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.turn_count = 0

        # Files that have been read (for Edit safety check)
        self._read_files: set[str] = set()

    async def run(self, user_message: str) -> str:
        """Run the agent loop with a user message. Returns the final text response.

        Collector behavior:
        - If no active conversation, starts one (records system prompt, tools).
        - If already in an active conversation (multi-turn), just appends user message.
        - Does NOT auto-end conversation. Call end_conversation() explicitly,
          or use the context manager, for multi-turn pipelines.
        - For single-turn usage (test_core_tools), call end_conversation() after run().
        """
        if self.collector:
            if self.collector._current is None:
                # First run() — start fresh conversation
                self.collector.start_conversation()
                self.collector.set_model(self.model)
                if self.mode == "function_calling":
                    self.collector.set_tools(self.tools)
                self.collector.add_system_message(self.system_prompt)
            # Every run() adds the user message
            self.collector.add_user_message(user_message)

        self.messages.append({"role": "user", "content": user_message})

        if self.mode == "xml":
            result = await self._loop_xml()
        else:
            result = await self._loop_function_calling()

        return result

    def end_conversation(self):
        """Explicitly end the current collector conversation.

        Call this when you're done with a multi-turn session.
        For single-turn scripts, call after each run().
        """
        if self.collector:
            self.collector.end_conversation()

    async def run_sub_agent(self, prompt: str, description: str, cwd: str | None = None) -> str:
        """Spawn a sub-agent with its own message history."""
        sub_agent = AgentLoop(
            api_key=self.api_key,
            base_url=self.base_url,
            model=self.model,
            cwd=cwd or self.cwd,
            max_turns=self.max_turns,
            tool_names=[t for t in self.tool_names if t != "Agent"],
            verbose=self.verbose,
            stream=self.stream,
            mode=self.mode,
            on_text=self.on_text,
            on_tool_call=self.on_tool_call,
            on_tool_result=self.on_tool_result,
            reasoning=self.reasoning,
        )
        return await sub_agent.run(prompt)

    # =========================================================================
    # XML mode loop
    # =========================================================================

    async def _loop_xml(self) -> str:
        """Agent loop for XML tool calling mode.

        Message flow:
          system: [system prompt with tool descriptions + XML instruction]
          user: [user message]
          assistant: "text <tool_call>{...}</tool_call>"
          user: "<tool_response>...</tool_response>"
          assistant: "final answer"
        """
        final_text = ""
        nudge_count = 0
        max_nudges = 2  # Max times to nudge before accepting text-only response

        for turn in range(self.max_turns):
            self.turn_count += 1

            response = await self._call_llm_xml()
            if response is None:
                break

            content = response["content"]
            usage = response.get("usage", {})
            input_toks = usage.get("prompt_tokens", 0)
            output_toks = usage.get("completion_tokens", 0)
            self.total_input_tokens += input_toks
            self.total_output_tokens += output_toks
            if self.collector:
                self.collector.update_tokens(input_toks, output_toks)

            # Parse tool calls from text
            tool_calls, parse_errors = _parse_xml_tool_calls(content)

            # If there are parse errors but no successful tool calls, return errors for self-correction
            if parse_errors and not tool_calls:
                self.messages.append({"role": "assistant", "content": content})
                error_response = "\n\n".join([
                    "<tool_response>",
                    "ERROR: Tool call parsing failed",
                    "",
                    *parse_errors,
                    "</tool_response>"
                ])
                self.messages.append({"role": "user", "content": error_response})

                if self.on_text:
                    self.on_text(content + "\n")
                    self.on_text(f"[Parse Error] {parse_errors[0]}\n")

                if self.collector:
                    self.collector.add_assistant_message(content)
                    self.collector.add_user_message(error_response)
                continue

            if not tool_calls:
                # No tool calls — check if model is just announcing intent without acting
                if nudge_count < max_nudges and _INTENT_PATTERNS.search(content):
                    # Model said "I'll read..." but didn't include tool call — nudge it
                    nudge_count += 1
                    self.messages.append({"role": "assistant", "content": content})
                    self.messages.append({"role": "user", "content": _NUDGE_MESSAGE})
                    if self.on_text:
                        self.on_text(content + "\n")
                    if self.collector:
                        self.collector.add_assistant_message(content)
                        self.collector.add_user_message(_NUDGE_MESSAGE)
                    continue

                # Genuine final answer — done
                final_text = content
                self.messages.append({"role": "assistant", "content": content})
                if self.on_text and final_text:
                    self.on_text(final_text)
                if self.collector:
                    self.collector.add_assistant_message(final_text)
                break

            # Has tool calls — record the full assistant text (including XML tags)
            self.messages.append({"role": "assistant", "content": content})

            # Show text portion (without tool_call tags)
            display_text = _strip_tool_calls_from_text(content)
            if display_text and self.on_text:
                self.on_text(display_text + "\n")

            # Collector: record assistant with raw content
            if self.collector:
                self.collector.add_assistant_message(content)

            # Execute tool calls and collect results
            results = []
            for tc in tool_calls:
                tool_name = tc["name"]
                tool_args = tc["arguments"]

                if self.on_tool_call:
                    self.on_tool_call(tool_name, tool_args)

                result = await self._execute_tool(tool_name, tool_args)
                results.append(result)

                if self.on_tool_result:
                    self.on_tool_result(tool_name, result)

            # If there were some parse errors but also some successful tool calls,
            # append error messages to the tool responses
            if parse_errors:
                results.append("\n[WARNING] Some tool calls failed to parse:\n" + "\n".join(parse_errors))

            # Format tool responses as next user message
            tool_response_content = _format_tool_responses(tool_calls, results)
            self.messages.append({"role": "user", "content": tool_response_content})

            # Collector: record tool responses as user message
            if self.collector:
                self.collector.add_user_message(tool_response_content)

        return final_text

    async def _call_llm_xml(self) -> dict | None:
        """Call LLM in XML mode — no tools field, just messages."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                *self.messages,
            ],
            "stream": self.stream,
        }
        if self.reasoning:
            body["reasoning"] = self.reasoning
        if self.provider:
            body["provider"] = self.provider

        url = f"{self.base_url}/chat/completions"

        async with httpx.AsyncClient(timeout=300) as client:
            if self.stream:
                return await self._call_llm_xml_streaming(client, url, headers, body)
            else:
                resp = await client.post(url, json=body, headers=headers)
                if resp.status_code != 200:
                    if self.on_text:
                        self.on_text(f"\n[API Error {resp.status_code}]: {resp.text}\n")
                    return None
                data = resp.json()
                choice = data["choices"][0]
                return {
                    "content": choice["message"].get("content", "") or "",
                    "usage": data.get("usage", {}),
                }

    async def _call_llm_xml_streaming(self, client, url, headers, body) -> dict | None:
        """Streaming call for XML mode — accumulate text content only."""
        content_parts = []
        usage = {}

        async with client.stream("POST", url, json=body, headers=headers) as resp:
            if resp.status_code != 200:
                error_body = await resp.aread()
                if self.on_text:
                    self.on_text(f"\n[API Error {resp.status_code}]: {error_body.decode()}\n")
                return None

            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str.strip() == "[DONE]":
                    break

                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if "usage" in chunk:
                    usage = chunk["usage"]

                choices = chunk.get("choices", [])
                if not choices:
                    continue

                delta = choices[0].get("delta", {})
                if "content" in delta and delta["content"]:
                    content_parts.append(delta["content"])

        content = "".join(content_parts)
        return {
            "content": content,
            "usage": usage,
        }

    # =========================================================================
    # Function calling mode loop (original)
    # =========================================================================

    async def _loop_function_calling(self) -> str:
        """Agent loop for OpenAI function calling mode."""
        final_text = ""

        for turn in range(self.max_turns):
            self.turn_count += 1

            response = await self._call_llm_fc()
            if response is None:
                break

            message = response["message"]
            self.messages.append(message)

            # Update token counts
            usage = response.get("usage", {})
            input_toks = usage.get("prompt_tokens", 0)
            output_toks = usage.get("completion_tokens", 0)
            self.total_input_tokens += input_toks
            self.total_output_tokens += output_toks
            if self.collector:
                self.collector.update_tokens(input_toks, output_toks)

            # Check if there are tool calls
            tool_calls = message.get("tool_calls")
            if not tool_calls:
                final_text = message.get("content", "") or ""
                if self.on_text and final_text:
                    self.on_text(final_text)
                if self.collector:
                    self.collector.add_assistant_message(final_text)
                break

            # Extract any text content before tool calls
            text_content = message.get("content", "")
            if text_content and self.on_text:
                self.on_text(text_content)

            # Collector: record assistant message with tool calls
            if self.collector:
                self.collector.add_assistant_message(text_content or None, tool_calls)

            # Execute all tool calls
            for tc in tool_calls:
                tool_name = tc["function"]["name"]
                try:
                    tool_args = json.loads(tc["function"]["arguments"])
                except json.JSONDecodeError:
                    tool_args = {}

                if self.on_tool_call:
                    self.on_tool_call(tool_name, tool_args)

                result = await self._execute_tool(tool_name, tool_args)

                if self.on_tool_result:
                    self.on_tool_result(tool_name, result)

                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result,
                })

                if self.collector:
                    self.collector.add_tool_result(tc["id"], result)

        return final_text

    async def _call_llm_fc(self) -> dict | None:
        """Call LLM in function calling mode — with tools field."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                *self.messages,
            ],
            "tools": self.tools if self.tools else None,
            "stream": self.stream,
        }
        if self.reasoning:
            body["reasoning"] = self.reasoning
        if self.provider:
            body["provider"] = self.provider
        body = {k: v for k, v in body.items() if v is not None}

        url = f"{self.base_url}/chat/completions"

        async with httpx.AsyncClient(timeout=300) as client:
            if self.stream:
                return await self._call_llm_fc_streaming(client, url, headers, body)
            else:
                return await self._call_llm_fc_non_streaming(client, url, headers, body)

    async def _call_llm_fc_non_streaming(self, client, url, headers, body) -> dict | None:
        """Non-streaming function calling LLM call."""
        resp = await client.post(url, json=body, headers=headers)
        if resp.status_code != 200:
            if self.on_text:
                self.on_text(f"\n[API Error {resp.status_code}]: {resp.text}\n")
            return None

        data = resp.json()
        choice = data["choices"][0]
        return {
            "message": choice["message"],
            "usage": data.get("usage", {}),
        }

    async def _call_llm_fc_streaming(self, client, url, headers, body) -> dict | None:
        """Streaming function calling LLM call."""
        role = "assistant"
        content_parts = []
        tool_calls_acc = {}
        usage = {}

        async with client.stream("POST", url, json=body, headers=headers) as resp:
            if resp.status_code != 200:
                error_body = await resp.aread()
                if self.on_text:
                    self.on_text(f"\n[API Error {resp.status_code}]: {error_body.decode()}\n")
                return None

            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str.strip() == "[DONE]":
                    break

                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if "usage" in chunk:
                    usage = chunk["usage"]

                choices = chunk.get("choices", [])
                if not choices:
                    continue

                delta = choices[0].get("delta", {})

                if "content" in delta and delta["content"]:
                    content_parts.append(delta["content"])
                    if self.on_text:
                        self.on_text(delta["content"])

                if "tool_calls" in delta:
                    for tc_delta in delta["tool_calls"]:
                        idx = tc_delta["index"]
                        if idx not in tool_calls_acc:
                            tool_calls_acc[idx] = {
                                "id": tc_delta.get("id", f"call_{idx}"),
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            }
                        if "id" in tc_delta and tc_delta["id"]:
                            tool_calls_acc[idx]["id"] = tc_delta["id"]
                        fn = tc_delta.get("function", {})
                        if "name" in fn and fn["name"]:
                            tool_calls_acc[idx]["function"]["name"] = fn["name"]
                        if "arguments" in fn:
                            tool_calls_acc[idx]["function"]["arguments"] += fn["arguments"]

        content = "".join(content_parts) or None
        tool_calls = None
        if tool_calls_acc:
            tool_calls = [tool_calls_acc[i] for i in sorted(tool_calls_acc.keys())]

        message = {"role": role}
        if content:
            message["content"] = content
        if tool_calls:
            message["tool_calls"] = tool_calls
            if "content" not in message:
                message["content"] = None

        return {
            "message": message,
            "usage": usage,
        }

    # =========================================================================
    # Tool execution (shared by both modes)
    # =========================================================================

    async def _execute_tool(self, tool_name: str, tool_args: dict) -> str:
        """Execute a tool and return the result string."""
        executor = get_tool_executor(tool_name)
        if executor is None:
            return f"Error: unknown tool '{tool_name}'"

        # Track read files for Edit safety
        if tool_name == "Read":
            path = tool_args.get("file_path", "")
            if path:
                self._read_files.add(path)

        if tool_name == "Agent":
            return await executor.execute(tool_args, agent_loop=self, cwd=self.cwd)

        if tool_name == "Bash":
            return await executor.execute(tool_args, cwd=self.cwd)

        if tool_name in ("Glob", "Grep"):
            return await executor.execute(tool_args, cwd=self.cwd)

        return await executor.execute(tool_args)
