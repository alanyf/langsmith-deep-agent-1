import functools
import os
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from zipfile import ZipFile

import anyio
import pytest
from deepagents import create_deep_agent
from langchain.chat_models import init_chat_model
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_deepseek import ChatDeepSeek
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.pregel import Pregel
from langgraph.types import Command
from langsmith import Client, trace, tracing_context
from langsmith.run_trees import RunTree

from deep_agent.sandbox import LangSmithBackend

with patch.dict(
    "os.environ", {"DEEPSEEK_API_KEY": os.getenv("DEEPSEEK_API_KEY") or "test-key"}
):
    from deep_agent import graph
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
@pytest.mark.parametrize(
    ("inputs", "resume"),
    [
        ({"input": {"resume": {"decisions": [{"type": "approve"}]}}}, True),
        ({"resume": {"decisions": [{"type": "approve"}]}}, True),
        ({"input": Command(resume={"decisions": [{"type": "approve"}]})}, True),
        ({"messages": [{"role": "user", "content": "question"}]}, False),
    ],
)
@pytest.mark.parametrize("blocks", [False, True])
async def test_question_metadata_persists_in_root_patch(inputs, resume, blocks) -> None:
    client = MagicMock(spec=Client)
    question = "问题" * 300
    content = (
        [{"type": "text", "text": question}, {"type": "image_url", "image_url": {}}]
        if blocks
        else question
    )
    with (
        tracing_context(enabled=True, client=client),
        trace(
            "root", inputs=inputs, metadata={"existing": "kept"}, client=client
        ) as root,
        trace("child", client=client) as child,
    ):
        child.parent_run = root
        result = await graph.UserQuestionTracingMiddleware().aafter_model(
            {
                "messages": [
                    HumanMessage(content="old question"),
                    AIMessage(content="old answer"),
                    HumanMessage(content=content),
                    AIMessage(content="answer"),
                ]
            },
            None,
        )
    assert result is None
    patches = [
        call.kwargs
        for call in client.update_run.call_args_list
        if call.kwargs["run_id"] == root.id
    ]
    assert patches[-1]["extra"]["metadata"]["user_question"] == question[:500]
    assert patches[-1]["extra"]["metadata"]["hitl_resume"] is resume
    assert patches[-1]["extra"]["metadata"]["existing"] == "kept"


@pytest.mark.anyio
@pytest.mark.parametrize("case", ["disabled", "no_run", "no_human"])
async def test_question_tracing_noops(case) -> None:
    root = RunTree(name="root", inputs={"messages": []}, client=MagicMock(spec=Client))
    messages = [AIMessage(content="answer")]
    if case != "no_human":
        messages.insert(0, HumanMessage(content="question"))
    with (
        tracing_context(enabled=case != "disabled"),
        patch.object(
            graph.run_helpers,
            "get_current_run_tree",
            return_value=None if case == "no_run" else root,
        ),
    ):
        result = await graph.UserQuestionTracingMiddleware().aafter_model(
            {"messages": messages}, None
        )
    assert result is None
    assert "user_question" not in root.metadata
    assert "hitl_resume" not in root.metadata


class ApprovalModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("tool_name", "args"),
    [
        ("execute", {"command": "echo approved"}),
        ("write_file", {"file_path": "/answer.txt", "content": "approved"}),
    ],
)
async def test_approved_continuation_records_question(tool_name, args) -> None:
    sandbox = SimpleNamespace(
        name="test-sandbox",
        run=AsyncMock(
            return_value=SimpleNamespace(stdout="approved", stderr="", exit_code=0)
        ),
        write=AsyncMock(),
    )
    model = ApprovalModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": tool_name, "args": args, "id": "call-1"}],
            ),
            AIMessage(content="Done"),
        ]
    )
    with (
        patch.object(graph, "DEFAULT_MODEL", model),
        patch.object(
            graph,
            "create_deep_agent",
            functools.partial(create_deep_agent, checkpointer=InMemorySaver()),
        ),
    ):
        agent = graph._build_agent(backend=LangSmithBackend(sandbox))
    config = {"configurable": {"thread_id": "approval-test"}}
    question = "Please run the approved action"
    client = MagicMock(spec=Client)
    with tracing_context(enabled=True, client=client):
        initial = await agent.ainvoke(
            {"messages": [HumanMessage(content=question)]}, config
        )
        assert initial["__interrupt__"]
        sandbox.run.assert_not_awaited()
        sandbox.write.assert_not_awaited()
        command = Command(resume={"decisions": [{"type": "approve"}]})
        result = await agent.ainvoke(command, config)
    assert result["messages"][-1].content == "Done"
    assert any(isinstance(message, ToolMessage) for message in result["messages"])
    if tool_name == "execute":
        sandbox.run.assert_awaited_once()
        sandbox.write.assert_not_awaited()
    else:
        sandbox.write.assert_awaited_once_with("/answer.txt", b"approved")
        sandbox.run.assert_not_awaited()
    roots = [
        call.kwargs
        for call in client.create_run.call_args_list
        if call.kwargs.get("parent_run_id") is None
    ]
    assert len(roots) == 2
    initial_patches = [
        call.kwargs
        for call in client.update_run.call_args_list
        if call.kwargs["run_id"] == roots[0]["id"]
    ]
    assert initial_patches[-1]["extra"]["metadata"]["user_question"] == question
    assert initial_patches[-1]["extra"]["metadata"]["hitl_resume"] is False
    patches = [
        call.kwargs
        for call in client.update_run.call_args_list
        if call.kwargs["run_id"] == roots[-1]["id"]
    ]
    assert patches[-1]["extra"]["metadata"]["user_question"] == question
    assert patches[-1]["extra"]["metadata"]["hitl_resume"] is True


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
