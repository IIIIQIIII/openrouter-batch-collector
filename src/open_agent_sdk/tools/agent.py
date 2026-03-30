"""Agent tool - spawns sub-agents for complex tasks."""


class AgentTool:
    description = (
        "Launch a new agent to handle complex, multi-step tasks autonomously.\n"
        "The Agent tool launches specialized sub-agents that autonomously handle complex tasks.\n"
        "Each agent runs with its own conversation context and tool access.\n"
        "Use this when a task requires multiple steps, extensive searching, or parallel work."
    )

    parameters = {
        "type": "object",
        "properties": {
            "description": {
                "type": "string",
                "description": "A short (3-5 word) description of the task",
            },
            "prompt": {
                "type": "string",
                "description": "The task for the agent to perform",
            },
        },
        "required": ["description", "prompt"],
    }

    @staticmethod
    async def execute(args: dict, agent_loop=None, cwd: str | None = None) -> str:
        """Execute a sub-agent. Requires the agent_loop to be passed in."""
        if agent_loop is None:
            return "Error: Agent tool requires an agent loop to spawn sub-agents"

        prompt = args["prompt"]
        description = args.get("description", "sub-agent task")

        try:
            result = await agent_loop.run_sub_agent(
                prompt=prompt,
                description=description,
                cwd=cwd,
            )
            return result
        except Exception as e:
            return f"Sub-agent error: {e}"
