"""Deep Agent graph for deployment."""

from __future__ import annotations

import contextlib
import os
from datetime import UTC, datetime
from pathlib import Path

from deepagents import create_deep_agent
from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.config import get_config
from langgraph.runtime import Runtime
from langgraph.types import Command
from langgraph_sdk.runtime import ServerRuntime
from langsmith import run_helpers
from langsmith.utils import tracing_is_enabled

from deep_agent.sandbox import get_or_create_sandbox

DEFAULT_MODEL = os.getenv("DEEP_AGENT_MODEL", "deepseek:deepseek-chat")

SYSTEM_PROMPT = """
You are a deep agent.

Workflow:
1. Write and maintain a todo list for non-trivial requests.
2. Delegate focused fact-finding to subagents when helpful.
3. Store intermediate drafts in files when the task is long.
4. Before finalizing, critique your work for risks, gaps, and missing constraints.
5. Return concise, actionable output.

- Prefer concrete evidence over assumptions.
- State unresolved uncertainty explicitly.
- Keep output compact unless the user asks for depth.
""".strip()


def _load_persona() -> str:
    try:
        return Path(__file__).with_name("AGENTS.md").read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""


PERSONA = _load_persona()
EFFECTIVE_SYSTEM_PROMPT = "\n\n".join(filter(None, (PERSONA, SYSTEM_PROMPT)))


@tool
def utc_now() -> str:
    """Return the current UTC timestamp in ISO format."""
    return datetime.now(tz=UTC).isoformat()


SUBAGENTS = [
    {
        **GENERAL_PURPOSE_SUBAGENT,
        "system_prompt": PERSONA + "\n\n" + GENERAL_PURPOSE_SUBAGENT["system_prompt"],
        "tools": [utc_now],
    },
    {
        "name": "researcher",
        "description": "Use for evidence collection and source-grounded fact finding.",
        "system_prompt": (
            PERSONA
            + "\n\n"
            + "You are a focused researcher. Gather evidence, list assumptions, and "
            "report contradictions clearly."
        ),
        "tools": [utc_now],
    },
    {
        "name": "critic",
        "description": "Use for adversarial review of drafts and plans.",
        "system_prompt": (
            PERSONA
            + "\n\n"
            + "You are a critical reviewer. Find weak logic, untested assumptions, and "
            "missing constraints."
        ),
        "tools": [utc_now],
    },
]


class UserQuestionTracingMiddleware(AgentMiddleware):
    """Attach the current user question to normal and resumed root traces."""

    def after_model(self, state: AgentState, runtime: Runtime) -> None:
        if not tracing_is_enabled():
            return
        root = run_helpers.get_current_run_tree()
        if root is None:
            return
        question = next(
            (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
            None,
        )
        if question is None:
            return
        while root.parent_run is not None:
            root = root.parent_run
        if root.parent_run_id is not None:
            # Some SDK versions retain parent IDs without retaining parent objects.
            try:
                callbacks = get_config().get("callbacks")
            except RuntimeError:
                return
            for handler in getattr(callbacks, "handlers", []):
                candidate = getattr(handler, "run_map", {}).get(str(root.trace_id))
                if candidate is not None:
                    root = candidate
                    break
            else:
                return
        content = question.content
        text = (
            content
            if isinstance(content, str)
            else "".join(
                block if isinstance(block, str) else block.get("text", "")
                for block in content
                if isinstance(block, str) or block.get("type") == "text"
            )
        )
        inputs = root.inputs
        command = inputs.get("input", inputs)
        is_resume = (
            command.resume is not None
            if isinstance(command, Command)
            else isinstance(command, dict) and "resume" in command
        )
        root.add_metadata({"user_question": text[:500], "hitl_resume": is_resume})

    async def aafter_model(self, state: AgentState, runtime: Runtime) -> None:
        self.after_model(state, runtime)

    def before_model(self, state: AgentState, runtime: Runtime) -> None:
        self.after_model(state, runtime)

    async def abefore_model(self, state: AgentState, runtime: Runtime) -> None:
        self.after_model(state, runtime)


def _build_agent(backend=None):
    return create_deep_agent(
        model=DEFAULT_MODEL,
        tools=[utc_now],
        backend=backend,
        system_prompt=EFFECTIVE_SYSTEM_PROMPT,
        subagents=SUBAGENTS,
        middleware=[UserQuestionTracingMiddleware()],
        # You can disable these if you want to run without interrupts
        interrupt_on={"execute": True, "write_file": True},
        name="deep_agent",
    )


RO_AGENT = _build_agent()


@contextlib.asynccontextmanager
async def get_agent(config: RunnableConfig, runtime: ServerRuntime):
    ert = runtime.execution_runtime
    if ert:
        thread_id = config.get("configurable", {}).get("thread_id", "default")
        backend = await get_or_create_sandbox(thread_id)
        yield _build_agent(backend=backend)
    else:
        yield RO_AGENT
