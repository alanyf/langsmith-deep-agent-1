import os
import runpy
from pathlib import Path
from unittest.mock import AsyncMock, patch
from zipfile import ZipFile

import anyio
import pytest
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_deepseek import ChatDeepSeek
from langgraph.pregel import Pregel

with patch.dict(
    "os.environ", {"DEEPSEEK_API_KEY": os.getenv("DEEPSEEK_API_KEY") or "test-key"}
):
    from deep_agent.graph import (
        EFFECTIVE_SYSTEM_PROMPT,
        PERSONA,
        RO_AGENT,
        SUBAGENTS,
        SYSTEM_PROMPT,
    )


def test_graph_compiles() -> None:
    assert isinstance(RO_AGENT, Pregel)


def test_deepseek_model_initializes_without_network() -> None:
    with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-key"}):
        model = init_chat_model("deepseek:deepseek-chat")
    assert isinstance(model, ChatDeepSeek)


def test_subagents_configured() -> None:
    names = {item["name"] for item in SUBAGENTS}
    assert names == {"general-purpose", "researcher", "critic"}


def test_system_prompt_is_nonempty() -> None:
    assert len(SYSTEM_PROMPT.strip()) > 0


@pytest.mark.anyio
async def test_persona_reaches_model_before_workflow() -> None:
    response = ChatResult(
        generations=[ChatGeneration(message=AIMessage(content="你好。"))]
    )
    with patch.object(ChatDeepSeek, "_agenerate", new_callable=AsyncMock) as generate:
        generate.return_value = response
        await RO_AGENT.ainvoke({"messages": [{"role": "user", "content": "你是谁？"}]})
    prompt = generate.call_args.args[0][0].content
    assert EFFECTIVE_SYSTEM_PROMPT.startswith(PERSONA + "\n\n" + SYSTEM_PROMPT)
    assert prompt.startswith(EFFECTIVE_SYSTEM_PROMPT)
    for subagent in SUBAGENTS:
        assert subagent["system_prompt"].startswith(PERSONA + "\n\n")


def test_missing_persona_preserves_workflow() -> None:
    with (
        patch("pathlib.Path.read_text", side_effect=FileNotFoundError),
        patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-key"}),
    ):
        namespace = runpy.run_path(
            str(Path(__file__).parents[2] / "src/deep_agent/graph.py")
        )
    assert namespace["EFFECTIVE_SYSTEM_PROMPT"] == SYSTEM_PROMPT


@pytest.mark.anyio
async def test_persona_is_packaged(tmp_path: Path) -> None:
    await anyio.run_process(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path)],
        cwd=Path(__file__).parents[2],
    )
    with ZipFile(next(tmp_path.glob("*.whl"))) as wheel:
        assert wheel.read("deep_agent/AGENTS.md").decode("utf-8").strip() == PERSONA
