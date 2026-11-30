import os
from unittest.mock import patch

import httpx
import pytest
from langchain.chat_models import init_chat_model
from langchain_deepseek import ChatDeepSeek
from langgraph.pregel import Pregel

with patch.dict(
    "os.environ", {"DEEPSEEK_API_KEY": os.getenv("DEEPSEEK_API_KEY") or "test-key"}
):
    from deep_agent import graph as graph_module
    from deep_agent.graph import RO_AGENT, SUBAGENTS, SYSTEM_PROMPT


def test_graph_compiles() -> None:
    assert isinstance(RO_AGENT, Pregel)


def test_deepseek_model_initializes_without_network() -> None:
    with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-key"}):
        model = init_chat_model("deepseek:deepseek-chat")
    assert isinstance(model, ChatDeepSeek)


def test_subagents_configured() -> None:
    names = {item["name"] for item in SUBAGENTS}
    assert names == {"researcher", "critic"}


def test_system_prompt_is_nonempty() -> None:
    assert len(SYSTEM_PROMPT.strip()) > 0


@pytest.mark.anyio
@pytest.mark.parametrize("agent", ["main", "researcher"])
async def test_agents_fetch_sources_in_app(agent: str) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/redirect":
            return httpx.Response(302, headers={"Location": "/source"})
        return httpx.Response(200, text="Source evidence")

    if agent == "main":
        fetch = RO_AGENT.nodes["tools"].bound.tools_by_name["web_fetch"]
    else:
        researcher = next(item for item in SUBAGENTS if item["name"] == agent)
        fetch = next(tool for tool in researcher["tools"] if tool.name == "web_fetch")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), follow_redirects=True
    ) as client:
        with patch.object(graph_module, "_web_client", client):
            assert await fetch.ainvoke({"url": "https://example.com/redirect"}) == (
                "Source evidence"
            )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com",
        "https:///",
        "http://example.com:invalid",
    ],
)
async def test_web_fetch_rejects_invalid_urls(url: str) -> None:
    def unexpected_request(request: httpx.Request) -> httpx.Response:
        pytest.fail("Invalid URLs must not make a network request")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(unexpected_request)
    ) as client:
        with patch.object(graph_module, "_web_client", client):
            result = await graph_module.web_fetch.ainvoke({"url": url})
    assert result.startswith("Error:")
    assert "URL" in result


@pytest.mark.anyio
async def test_web_fetch_caps_response_text() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="é" * 60_000)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        with patch.object(graph_module, "_web_client", client):
            result = await graph_module.web_fetch.ainvoke(
                {"url": "https://example.com"}
            )
    assert result == "é" * 50_000


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["timeout", "connection", "http"])
async def test_web_fetch_returns_request_errors(failure: str) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if failure == "timeout":
            raise httpx.ReadTimeout("Timed out", request=request)
        if failure == "connection":
            raise httpx.ConnectError("Connection failed", request=request)
        return httpx.Response(503)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        with patch.object(graph_module, "_web_client", client):
            result = await graph_module.web_fetch.ainvoke(
                {"url": "https://example.com"}
            )
    assert result.startswith("Error: Web fetch failed")
