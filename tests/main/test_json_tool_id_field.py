"""Regression tests: a JSON tool's own `id` field is not an OpenAI tool_call_id.

`ToolMessage.id` is a placeholder for the OpenAI-API `tool_call_id`, stamped
from the LLM message's `tool_calls`. But a Langroid-native JSON tool can carry
a field literally named `id` -- `{"request": "num_tool", "number": 1,
"id": "aaa"}` -- which pydantic parses into that same placeholder.

`Agent._handle_message_final` used to treat any non-empty `id` as a
`tool_call_id` and return an id -> result map. With no OpenAI tool-calls to
match those ids against, `Agent.process_tool_results` then tripped its
"tool_calls cannot be None when id2result is not None!" assertion, crashing
the agent on the DEFAULT config, on both the sync and async paths. Follow-up
to langroid/langroid#1306.

No API key and no network are needed: these tests use no LLM at all.
"""

import asyncio
from collections import OrderedDict
from typing import List, Optional

import pytest

from langroid.agent.chat_agent import ChatAgent, ChatAgentConfig
from langroid.agent.chat_document import ChatDocMetaData, ChatDocument
from langroid.agent.tool_message import ToolMessage
from langroid.language_models.base import LLMFunctionCall, OpenAIToolCall
from langroid.mytypes import Entity
from langroid.utils.constants import DONE


class NumTool(ToolMessage):
    request: str = "num_tool"
    purpose: str = "To report a <number>"
    number: int

    def handle(self) -> str:
        return f"got {self.number}"


class DoneyTool(ToolMessage):
    request: str = "doney_tool"
    purpose: str = "To return a result that carries an orchestration string"

    def handle(self) -> str:
        return f"{DONE} here is my answer"


def _agent() -> ChatAgent:
    """A ChatAgent on the DEFAULT config, with no LLM (none is needed here)."""
    agent = ChatAgent(ChatAgentConfig(name="A", llm=None))
    agent.enable_message(NumTool)
    return agent


def _llm_doc(
    content: str, oai_tool_calls: Optional[List[OpenAIToolCall]] = None
) -> ChatDocument:
    return ChatDocument(
        content=content,
        oai_tool_calls=oai_tool_calls,
        metadata=ChatDocMetaData(source=Entity.LLM, sender=Entity.LLM),
    )


# Two Langroid-native JSON tools, each carrying a field named `id` that is NOT
# an OpenAI tool_call_id.
TWO_JSON_TOOLS = """
{"request": "num_tool", "number": 1, "id": "aaa"}
{"request": "num_tool", "number": 2, "id": "bbb"}
"""


def test_json_id_field_is_parsed_into_tool_id() -> None:
    """Guard the premise: the JSON `id` field does land in `ToolMessage.id`.

    If a future change stops parsing it, the tests below would pass for the
    wrong reason, so assert the hazard still exists.
    """
    agent = _agent()
    tools = agent.get_tool_messages(_llm_doc(TWO_JSON_TOOLS))
    assert [t.id for t in tools] == ["aaa", "bbb"]
    assert not agent.oai_tool_calls  # no OpenAI tool-calls pending on this agent


def test_json_tool_id_field_does_not_crash_sync() -> None:
    agent = _agent()
    response = agent.agent_response(_llm_doc(TWO_JSON_TOOLS))
    assert response is not None
    # results come back as one concatenated string, NOT an id -> result map
    assert response.oai_tool_id2result is None
    assert response.metadata.oai_tool_id is None
    assert "got 1" in response.content and "got 2" in response.content


def test_json_tool_id_field_does_not_crash_async() -> None:
    agent = _agent()
    response = asyncio.run(agent.agent_response_async(_llm_doc(TWO_JSON_TOOLS)))
    assert response is not None
    assert response.oai_tool_id2result is None
    assert response.metadata.oai_tool_id is None
    assert "got 1" in response.content and "got 2" in response.content


def _oai_tool_call(call_id: str, number: int) -> OpenAIToolCall:
    return OpenAIToolCall(
        id=call_id,
        function=LLMFunctionCall(name="num_tool", arguments={"number": number}),
    )


@pytest.mark.parametrize("use_async", [False, True])
def test_real_oai_tool_calls_still_get_id_map(use_async: bool) -> None:
    """Counter-check: the fix must not break GENUINE parallel tool-calls.

    When the ids ARE OpenAI tool_call_ids pending on this agent, each must
    still get its own result, so every `tool_call_id` is answered.
    """
    agent = _agent()
    calls = [_oai_tool_call("call_a", 1), _oai_tool_call("call_b", 2)]
    doc = _llm_doc("", oai_tool_calls=calls)
    # as `ChatAgent.llm_response` would do after its LLM returned these calls
    agent.oai_tool_calls = list(calls)
    agent.oai_tool_id2call = {tc.id: tc for tc in calls if tc.id is not None}

    if use_async:
        response = asyncio.run(agent.agent_response_async(doc))
    else:
        response = agent.agent_response(doc)

    assert response is not None
    assert response.oai_tool_id2result == OrderedDict(
        [("call_a", "got 1"), ("call_b", "got 2")]
    )


@pytest.mark.parametrize("use_async", [False, True])
def test_external_oai_tool_calls_keep_orch_safeguard(use_async: bool) -> None:
    """Counter-check: calls issued by ANOTHER agent keep their id -> result map.

    Such calls are pending nowhere locally, so a guard that only consulted
    `self.oai_tool_calls` would drop them to a concatenated string -- which
    bypasses the orchestration-string safeguard and can leak a bare `DONE`
    into the content, terminating the task early.
    """
    agent = ChatAgent(ChatAgentConfig(name="B", llm=None))
    agent.enable_message(DoneyTool)
    calls = [
        OpenAIToolCall(
            id=cid, function=LLMFunctionCall(name="doney_tool", arguments={})
        )
        for cid in ("ext_a", "ext_b")
    ]
    doc = _llm_doc("", oai_tool_calls=calls)
    assert not agent.oai_tool_calls  # the calls belong to the OTHER agent

    if use_async:
        response = asyncio.run(agent.agent_response_async(doc))
    else:
        response = agent.agent_response(doc)

    assert response is not None
    # the safeguard replaced both results, so no bare DONE reaches the content
    assert "ERROR" in response.content
    assert DONE not in response.content


def test_single_json_tool_with_id_field_unaffected() -> None:
    """A lone JSON tool carrying an `id` field returns its bare result."""
    agent = _agent()
    response = agent.agent_response(
        _llm_doc('{"request": "num_tool", "number": 7, "id": "zzz"}')
    )
    assert response is not None
    assert response.content == "got 7"
    assert response.oai_tool_id2result is None
