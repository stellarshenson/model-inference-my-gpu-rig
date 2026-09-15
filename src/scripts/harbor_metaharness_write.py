"""Meta-Harness Terminal-Bench agent with a write_file tool (E30 agent benchmark, harness change of 2026-09-13).

The unmodified agent writes files only by typing keystrokes into its tmux terminal. In the E30 copier trial of
2026-09-13 22:05 the model wrote TypeScript sources as `cat > file <<'EOF'` heredocs, the terminal corrupted the heredoc
terminators, the sources were left inconsistent and the build never ran. This subclass adds one tool,
write_file(path, content), which copies the content into the container with the environment's upload_file, so file
contents never pass through the terminal. Everything else is the artifact's AgentHarness.

Second change (2026-09-14): the artifact sends no max_tokens, so in the write_file trial of 2026-09-13 23:41 a reply whose
thinking degenerated into repeated tokens ran until the 900 s client timeout and was retried up to five times (turn 17
took 105 minutes; 18 such requests took 195 of the 238 request-minutes). Every request now carries max_tokens and
presence_penalty, read from QBENCH_MAX_TOKENS and QBENCH_PRESENCE_PENALTY (qbench_agent.py sets them). A reply that
reaches max_tokens ends with finish_reason "length", which the artifact answers by asking for a shorter response.
Select with: harbor run --agent-import-path harbor_metaharness_write:WriteFileAgentHarness
(the artifact directory must be on PYTHONPATH, as qbench_agent.py sets it)
"""
import json
import os
import tempfile

import agent
from agent import AgentHarness

MAX_TOKENS = int(os.environ.get("QBENCH_MAX_TOKENS", "65536"))
PRESENCE_PENALTY = float(os.environ.get("QBENCH_PRESENCE_PENALTY", "1.0"))
_acompletion = agent.litellm.acompletion


async def _acompletion_limited(**kwargs):
    kwargs.setdefault("max_tokens", MAX_TOKENS)
    kwargs.setdefault("presence_penalty", PRESENCE_PENALTY)
    return await _acompletion(**kwargs)


# _call_llm_with_tools calls litellm.acompletion through the agent module, so the limits are added there
agent.litellm.acompletion = _acompletion_limited

WRITE_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": (
            "Create or overwrite a file with the given content. The content is copied into the container unchanged, "
            "without passing through the terminal, so use this tool instead of shell heredocs or echo to write files. "
            "Parent directories are created. The write_file calls of a response run before its execute_commands commands."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute path of the file to write"},
                "content": {"type": "string", "description": "Complete content of the file"},
            },
            "required": ["path", "content"],
        },
    },
}
# _call_llm_with_tools sends the module-level TOOLS list, so the tool is added to that list
agent.TOOLS.append(WRITE_FILE_TOOL)


class WriteFileAgentHarness(AgentHarness):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pending_writes: list[tuple[str, str]] = []

    @staticmethod
    def name() -> str:
        return "terminus-kira-env-bootstrap-write-file"

    def _parse_tool_calls(self, tool_calls):
        others, warnings = [], []
        for tool_call in tool_calls:
            function = tool_call.get("function", {})
            if function.get("name") != "write_file":
                others.append(tool_call)
                continue
            try:
                arguments = function.get("arguments", "{}")
                arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
            except json.JSONDecodeError:
                arguments = {}
            path, content = arguments.get("path"), arguments.get("content")
            if isinstance(path, str) and os.path.isabs(path) and isinstance(content, str):
                self._pending_writes.append((path, content))
            else:
                warnings.append("WARNINGS: write_file needs an absolute path and string content; nothing was written.")
        if tool_calls and not others:
            # a response with only write_file calls is valid; the parent would report it as having no tool calls
            commands, is_task_complete, feedback, analysis, plan, image_read = [], False, "", "", "", None
        else:
            commands, is_task_complete, feedback, analysis, plan, image_read = super()._parse_tool_calls(others)
        feedback = "\n".join(text for text in (*warnings, feedback) if text)
        return commands, is_task_complete, feedback, analysis, plan, image_read

    async def _flush_writes(self) -> str:
        lines = []
        for path, content in self._pending_writes:
            data = content.encode()
            with tempfile.NamedTemporaryFile("wb", delete=False) as f:
                f.write(data)
            # docker cp keeps the mode of the source file, and NamedTemporaryFile creates it as 0600
            os.chmod(f.name, 0o644)
            try:
                await self._session.environment.upload_file(f.name, path)
                lines.append(f"write_file: wrote {len(data)} bytes to {path}")
            except Exception as e:
                lines.append(f"write_file: failed to write {path}: {e}")
            finally:
                os.unlink(f.name)
        self._pending_writes = []
        return "\n".join(lines)

    async def _execute_commands(self, commands, session):
        written = await self._flush_writes()
        timeout_occurred, output = await super()._execute_commands(commands, session)
        return timeout_occurred, f"{written}\n{output}" if written else output

    async def _execute_image_read(self, image_read, chat, original_instruction):
        written = await self._flush_writes()
        result = await super()._execute_image_read(image_read, chat, original_instruction)
        return f"{written}\n{result}" if written else result
