"""Regression tests for langroid/langroid#1305.

With `allow_multiple_tools=False`, an LLM turn carrying SEVERAL OpenAI
tool-calls (which OpenAI returns by default) must be refused with the
"use ONE tool at a time" error sent back as a `tool` message for EVERY
`tool_call_id` -- which is what the sync path already did.

`handle_message_async` instead returned a single error document, so the
other calls were left unanswered: the next request carried the assistant's
`tool_calls` followed by a plain `user` message, which the OpenAI API
rejects ("An assistant message with 'tool_calls' must be followed by tool
messages responding to each 'tool_call_id'"), failing the task.

No API key and no network are needed: only the OpenAI HTTP endpoint is
faked, via `httpx.MockTransport`.
"""

import json
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Tuple

import httpx
import pytest

import langroid as lr
from langroid.agent.tool_message import ToolMessage
from langroid.language_models.mock_lm import MockLMConfig
from langroid.language_models.openai_gpt import OpenAIGPTConfig
from langroid.utils.configuration import Settings, temporary_settings

MULTI_TOOL_ERROR = "ERROR: Use ONE tool at a time!"

# the two parallel tool-calls of the first turn: both are VALID, so the only
# reason to refuse them is `allow_multiple_tools=False`.
FIRST_CALL_ID = "call_a"
SECOND_CALL_ID = "call_b"

PARALLEL_CALLS = [
    {
        "id": FIRST_CALL_ID,
        "type": "function",
        "function": {"name": "square", "arguments": '{"number": 3}'},
    },
    {
        "id": SECOND_CALL_ID,
        "type": "function",
        "function": {"name": "square", "arguments": '{"number": 4}'},
    },
]

Handler = Callable[[httpx.Request], httpx.Response]


class SquareTool(ToolMessage):
    request: str = "square"
    purpose: str = "To compute the square of a <number>"
    number: int

    def handle(self) -> str:
        return str(self.number**2)


def _completion(message: Dict[str, Any], finish_reason: str) -> httpx.Response:
    """A minimal OpenAI chat-completion response."""
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o-2024-08-06",
            "choices": [
                {"index": 0, "message": message, "finish_reason": finish_reason}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    )


def _parallel_calls_then_answer(requests: List[Dict[str, Any]]) -> Handler:
    """Fake OpenAI endpoint: two parallel calls first, then a final answer.

    Appends each decoded request body to `requests`, so a test can inspect
    what the agent sent back after refusing the parallel calls.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return _completion(
                {"role": "assistant", "content": None, "tool_calls": PARALLEL_CALLS},
                "tool_calls",
            )
        return _completion(
            {"role": "assistant", "content": "Sorry -- one at a time. DONE"},
            "stop",
        )

    return handler


def _parallel_calls_agent(requests: List[Dict[str, Any]]) -> lr.ChatAgent:
    """Agent refusing multiple tools, using the OpenAI tools API."""
    handler = _parallel_calls_then_answer(requests)
    clients: Tuple[httpx.Client, httpx.AsyncClient] = (
        httpx.Client(transport=httpx.MockTransport(handler)),
        httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    agent = lr.ChatAgent(
        lr.ChatAgentConfig(
            allow_multiple_tools=False,
            use_functions_api=True,  # OpenAI tool-calls, not JSON-in-text tools
            use_tools_api=True,
            use_tools=False,
            llm=OpenAIGPTConfig(
                # the transport is faked, so the model named here is never
                # reached and a global test setting may override it; the
                # assertions read the real request bodies either way.
                chat_model="gpt-4o",
                api_key="sk-test",
                stream=False,
                cache_config=None,
                use_cached_client=False,
                http_client_factory=lambda: clients,
            ),
        )
    )
    agent.enable_message(SquareTool)
    return agent


def _tool_answers(request_body: Dict[str, Any]) -> List[Tuple[str, str]]:
    """The (`tool_call_id`, content) pairs answered by `tool` messages."""
    return [
        (m["tool_call_id"], m.get("content"))
        for m in request_body["messages"]
        if m.get("role") == "tool" and m.get("tool_call_id") is not None
    ]


def _assert_both_calls_refused(request_body: Dict[str, Any]) -> None:
    """Both parallel calls are answered, and answered with the REFUSAL.

    Asserting the content matters: a build that simply ran both tools would
    also answer both ids (with "9" and "16"), so the ids alone do not pin the
    refusal.
    """
    assert _tool_answers(request_body) == [
        (FIRST_CALL_ID, MULTI_TOOL_ERROR),
        (SECOND_CALL_ID, MULTI_TOOL_ERROR),
    ]


def _llm_doc_with_parallel_calls(agent: lr.ChatAgent) -> lr.ChatDocument:
    """The agent's LLM response doc, carrying the two parallel tool-calls.

    Going through `llm_response` keeps the doc and the agent's pending
    tool-call bookkeeping in agreement, as they are in a real turn.
    """
    doc = agent.llm_response("What are the squares of 3 and 4?")
    assert doc is not None
    assert [tc.id for tc in doc.oai_tool_calls or []] == [
        FIRST_CALL_ID,
        SECOND_CALL_ID,
    ]
    return doc


def test_multiple_tool_calls_refused_per_call_id_sync() -> None:
    """Sync: the refusal answers every parallel `tool_call_id` (unchanged)."""
    requests: List[Dict[str, Any]] = []
    agent = _parallel_calls_agent(requests)
    task = lr.Task(agent, interactive=False)

    with temporary_settings(Settings(cache=False)):
        task.run("What are the squares of 3 and 4?", turns=3)

    assert len(requests) >= 2, "the agent never sent a second request"
    _assert_both_calls_refused(requests[1])


@pytest.mark.asyncio
async def test_multiple_tool_calls_refused_per_call_id_async() -> None:
    """Async: same as sync -- before the fix the calls were left unanswered."""
    requests: List[Dict[str, Any]] = []
    agent = _parallel_calls_agent(requests)
    task = lr.Task(agent, interactive=False)

    with temporary_settings(Settings(cache=False)):
        await task.run_async("What are the squares of 3 and 4?", turns=3)

    assert len(requests) >= 2, "the agent never sent a second request"
    # before the fix there were no `tool` answers at all -- the refusal went
    # back as a `user` message, and the OpenAI API rejects such a request.
    _assert_both_calls_refused(requests[1])
    roles = [m.get("role") for m in requests[1]["messages"]]
    assert "user" not in roles[2:], f"refusal sent as a user message: {roles}"


def test_handle_message_refusal_maps_onto_every_call_id() -> None:
    """`handle_message` maps the refusal onto every tool-call id (unchanged)."""
    requests: List[Dict[str, Any]] = []
    agent = _parallel_calls_agent(requests)

    with temporary_settings(Settings(cache=False)):
        doc = _llm_doc_with_parallel_calls(agent)
        result = agent.handle_message(doc)

    assert isinstance(result, OrderedDict)
    assert list(result.keys()) == [FIRST_CALL_ID, SECOND_CALL_ID]
    assert all(r == MULTI_TOOL_ERROR for r in result.values())


@pytest.mark.asyncio
async def test_handle_message_async_refusal_maps_onto_every_call_id() -> None:
    """`handle_message_async` must do the same -- the bug in #1305."""
    requests: List[Dict[str, Any]] = []
    agent = _parallel_calls_agent(requests)

    with temporary_settings(Settings(cache=False)):
        doc = _llm_doc_with_parallel_calls(agent)
        result = await agent.handle_message_async(doc)

    # before the fix: a single ChatDocument whose content was the error
    assert isinstance(result, OrderedDict)
    assert list(result.keys()) == [FIRST_CALL_ID, SECOND_CALL_ID]
    assert all(r == MULTI_TOOL_ERROR for r in result.values())


def _json_tools_agent() -> lr.ChatAgent:
    """Agent refusing multiple tools, using langroid JSON-in-text tools."""
    two_tools = (
        json.dumps({"request": "square", "number": 3})
        + "\n"
        + json.dumps({"request": "square", "number": 4})
    )
    agent = lr.ChatAgent(
        lr.ChatAgentConfig(
            allow_multiple_tools=False,
            use_tools=True,
            use_functions_api=False,
            llm=MockLMConfig(default_response=two_tools),
        )
    )
    agent.enable_message(SquareTool)
    return agent


@pytest.mark.asyncio
async def test_json_tools_refusal_sync_and_async_agree() -> None:
    """Without tool-call ids, sync and async must still return the same thing."""
    sync_agent = _json_tools_agent()
    async_agent = _json_tools_agent()

    with temporary_settings(Settings(cache=False)):
        sync_doc = sync_agent.llm_response("What are the squares of 3 and 4?")
        async_doc = async_agent.llm_response("What are the squares of 3 and 4?")
        assert sync_doc is not None and async_doc is not None
        sync_result = sync_agent.handle_message(sync_doc)
        async_result = await async_agent.handle_message_async(async_doc)

    sync_content = (
        sync_result.content if isinstance(sync_result, lr.ChatDocument) else sync_result
    )
    async_content = (
        async_result.content
        if isinstance(async_result, lr.ChatDocument)
        else async_result
    )
    assert isinstance(sync_content, str)
    assert MULTI_TOOL_ERROR in sync_content
    # before the fix the async result was a bare error document, while sync
    # returned one refusal per tool
    assert async_content == sync_content
    assert type(async_result) is type(sync_result)
