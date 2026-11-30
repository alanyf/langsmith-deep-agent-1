"""Deep Agent graph for deployment."""

from __future__ import annotations

import asyncio
import contextlib
import os
from datetime import UTC, datetime

import httpx
from deepagents import create_deep_agent
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph_sdk.runtime import ServerRuntime

from deep_agent.sandbox import get_or_create_sandbox

DEFAULT_MODEL = os.getenv("DEEP_AGENT_MODEL", "deepseek:deepseek-chat")
_web_client = httpx.AsyncClient(
    headers={"User-Agent": "deep-agent/0.1"}, timeout=10.0, follow_redirects=True
)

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


@tool
def utc_now() -> str:
    """Return the current UTC timestamp in ISO format."""
    return datetime.now(tz=UTC).isoformat()


@tool
async def web_fetch(url: str) -> str:
    """Fetch an HTTP or HTTPS source, returning up to 50,000 characters."""
    try:
        parsed_url = httpx.URL(url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.host:
            return "Error: URL must be an absolute HTTP or HTTPS URL."
        async with asyncio.timeout(10):
            async with _web_client.stream("GET", parsed_url) as response:
                response.raise_for_status()
                chunks = []
                remaining = 50_000
                async for chunk in response.aiter_text():
                    chunks.append(chunk[:remaining])
                    remaining -= len(chunks[-1])
                    if remaining == 0:
                        break
                return "".join(chunks)
    except httpx.InvalidURL as exc:
        return f"Error: Invalid URL: {exc}"
    except (httpx.HTTPError, TimeoutError) as exc:
        return f"Error: Web fetch failed ({type(exc).__name__}): {exc}"


SUBAGENTS = [
    {
        "name": "researcher",
        "description": "Use for evidence collection and source-grounded fact finding.",
        "system_prompt": (
            "You are a focused researcher. Gather evidence, list assumptions, and "
            "report contradictions clearly."
        ),
        "tools": [utc_now, web_fetch],
    },
    {
        "name": "critic",
        "description": "Use for adversarial review of drafts and plans.",
        "system_prompt": (
            "You are a critical reviewer. Find weak logic, untested assumptions, and "
            "missing constraints."
        ),
        "tools": [utc_now],
    },
]


def _build_agent(backend=None):
    return create_deep_agent(
        model=DEFAULT_MODEL,
        tools=[utc_now, web_fetch],
        backend=backend,
        system_prompt=SYSTEM_PROMPT,
        subagents=SUBAGENTS,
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
