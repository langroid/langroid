"""
Dropping an assistant message that carries 2+ parallel OpenAI tool-calls must
remove exactly those calls from the agent's pending-call state.

Regression test for langroid#1317: `ChatAgent._drop_msg_update_tool_calls`
pre-computed an id -> index map and then popped by those indices, so each pop
shifted every later index: with 2 pending calls the second pop raised
`IndexError: pop index out of range`, and with 3+ it silently evicted the wrong
call first. Parallel tool-calls are what OpenAI models emit by default, so any
`clear_history` / `llm_response_forget` / `Task` restart landing on such a turn
crashed.

No API key and no network: the LLM is a `MockLM` subclass returning tool-calls.
"""

from typing import List, Optional, Union

import pytest

import langroid as lr
from langroid.agent.tool_message import ToolMessage
from langroid.language_models.base import (
    LLMFunctionCall,
    LLMMessage,
    LLMResponse,
    OpenAIJsonSchemaSpec,
    OpenAIToolCall,
    OpenAIToolSpec,
    Role,
    ToolChoiceTypes,
)
from langroid.language_models.mock_lm import MockLM, MockLMConfig


class NumTool(ToolMessage):
    request: str = "num_tool"
    purpose: str = "report a <number>"
    number: int


class ParallelToolLM(MockLM):
    """MockLM that returns `n_calls` parallel tool-calls on every turn."""

    def __init__(self, config: MockLMConfig = MockLMConfig(), n_calls: int = 2):
        super().__init__(config)
        self.n_calls = n_calls

    def _parallel_response(self) -> LLMResponse:
        calls = [
            OpenAIToolCall(
                id=f"call_{i}",
                function=LLMFunctionCall(name="num_tool", arguments={"number": i}),
            )
            for i in range(self.n_calls)
        ]
        return LLMResponse(message="", oai_tool_calls=calls)

    def chat(
        self,
        messages: Union[str, List[LLMMessage]],
        max_tokens: int = 200,
        tools: Optional[List[OpenAIToolSpec]] = None,
        tool_choice: ToolChoiceTypes | dict[str, str | dict[str, str]] = "auto",
        functions: Optional[List[lr.language_models.LLMFunctionSpec]] = None,
        function_call: str | dict[str, str] = "auto",
        response_format: Optional[OpenAIJsonSchemaSpec] = None,
    ) -> LLMResponse:
        return self._parallel_response()

    async def achat(
        self,
        messages: Union[str, List[LLMMessage]],
        max_tokens: int = 200,
        tools: Optional[List[OpenAIToolSpec]] = None,
        tool_choice: ToolChoiceTypes | dict[str, str | dict[str, str]] = "auto",
        functions: Optional[List[lr.language_models.LLMFunctionSpec]] = None,
        function_call: str | dict[str, str] = "auto",
        response_format: Optional[OpenAIJsonSchemaSpec] = None,
    ) -> LLMResponse:
        return self._parallel_response()


def _make_agent(n_calls: int = 2) -> lr.ChatAgent:
    agent = lr.ChatAgent(
        lr.ChatAgentConfig(
            llm=MockLMConfig(),
            use_functions_api=True,
            use_tools_api=True,
            use_tools=False,
        )
    )
    agent.llm = ParallelToolLM(MockLMConfig(), n_calls=n_calls)
    agent.enable_message(NumTool, handle=False)
    return agent


@pytest.mark.parametrize("n_calls", [2, 3, 5])
def test_clear_history_drops_all_parallel_tool_calls(n_calls: int) -> None:
    """clear_history(0) on a turn of n parallel tool-calls clears all of them."""
    agent = _make_agent(n_calls)
    agent.llm_response("give me numbers")
    assert len(agent.oai_tool_calls) == n_calls
    assert len(agent.oai_tool_id2call) == n_calls

    agent.clear_history(0)

    # post-conditions, not merely "did not raise"
    assert agent.oai_tool_calls == []
    assert agent.oai_tool_id2call == {}
    assert agent.message_history == []


def test_clear_history_keeps_unrelated_pending_call() -> None:
    """A pending call not in the dropped message survives the drop."""
    agent = _make_agent(2)
    agent.llm_response("give me numbers")

    other = OpenAIToolCall(
        id="call_other",
        function=LLMFunctionCall(name="num_tool", arguments={"number": 99}),
    )
    # a pending call from an earlier turn, ahead of the two being dropped
    agent.oai_tool_calls.insert(0, other)
    agent.oai_tool_id2call["call_other"] = other

    agent.clear_history(0)

    assert [t.id for t in agent.oai_tool_calls] == ["call_other"]
    assert list(agent.oai_tool_id2call) == ["call_other"]


def test_clear_history_does_not_evict_the_wrong_call_silently() -> None:
    """The failure mode that raises nothing: the WRONG call is evicted.

    `test_clear_history_keeps_unrelated_pending_call` puts the survivor
    *before* the dropped pair, so the old pop-by-index code died with
    `IndexError` there. Put two unrelated calls *after* the pair instead and
    the old code raises nothing at all: `pop(0)` removes `call_0`, `pop(1)`
    then removes `extra_a` -- and `call_1` survives as a phantom pending
    call. Only a post-condition on the surviving ids catches that.
    """
    agent = _make_agent(2)
    agent.llm_response("give me numbers")

    extras = [
        OpenAIToolCall(
            id=f"extra_{suffix}",
            function=LLMFunctionCall(name="num_tool", arguments={"number": n}),
        )
        for suffix, n in (("a", 101), ("b", 102))
    ]
    for extra in extras:
        agent.oai_tool_calls.append(extra)
        agent.oai_tool_id2call[extra.id or ""] = extra

    assert [t.id for t in agent.oai_tool_calls] == [
        "call_0",
        "call_1",
        "extra_a",
        "extra_b",
    ]

    agent.clear_history(0)

    assert [t.id for t in agent.oai_tool_calls] == ["extra_a", "extra_b"]
    assert sorted(agent.oai_tool_id2call) == ["extra_a", "extra_b"]


def test_llm_response_forget_with_parallel_tool_calls() -> None:
    """`llm_response_forget` (used by DocChatAgent/SQLChatAgent) does not crash."""
    agent = _make_agent(2)

    response = agent.llm_response_forget("give me numbers")

    assert response is not None
    # the user msg and the tool-call turn are both forgotten; only the
    # system msg (added on the first response) remains
    assert [m.role for m in agent.message_history] == [Role.SYSTEM]
    assert agent.oai_tool_calls == []
    assert agent.oai_tool_id2call == {}


def test_rerun_task_that_ended_on_parallel_tool_calls() -> None:
    """A done_if_tool Task ending on parallel tool-calls can be run again."""
    agent = _make_agent(2)
    task = lr.Task(agent, interactive=False, config=lr.TaskConfig(done_if_tool=True))

    first = task.run("give two numbers", turns=4)
    assert first is not None
    # the crash precondition: the run ended on the tool-calls turn, so both
    # calls are still pending when the next run restarts the agent
    assert [t.id for t in agent.oai_tool_calls] == ["call_0", "call_1"]

    # the restart path: Task.run -> reset_all_sub_tasks -> init_state
    # -> clear_history(0), which used to raise IndexError here
    second = task.run("again", turns=4)
    assert second is not None
    assert [t.id for t in agent.oai_tool_calls] == ["call_0", "call_1"]


@pytest.mark.asyncio
async def test_rerun_task_async_with_parallel_tool_calls() -> None:
    """Same restart path through the async Task runner."""
    agent = _make_agent(3)
    task = lr.Task(agent, interactive=False, config=lr.TaskConfig(done_if_tool=True))

    first = await task.run_async("give three numbers", turns=4)
    assert first is not None
    assert [t.id for t in agent.oai_tool_calls] == ["call_0", "call_1", "call_2"]

    second = await task.run_async("again", turns=4)
    assert second is not None
    assert [t.id for t in agent.oai_tool_calls] == ["call_0", "call_1", "call_2"]


def test_pending_tool_call_state_is_per_agent() -> None:
    """One agent's tool-calls must not land in another agent's pending state.

    `Agent.oai_tool_calls` / `Agent.oai_tool_id2call` are declared in the class
    body, and `oai_tool_id2call` is updated in place, so without a per-instance
    binding in `Agent.__init__` every agent in the process shared one dict --
    and `_drop_msg_update_tool_calls` could then resurrect a call belonging to a
    different agent.
    """
    agent_a = _make_agent(2)
    agent_b = _make_agent(2)

    agent_a.llm_response("give me numbers")

    assert len(agent_a.oai_tool_id2call) == 2
    assert agent_b.oai_tool_id2call == {}
    assert agent_b.oai_tool_calls == []

    # and the reverse direction, after b has its own calls
    agent_b.llm_response("you too")
    agent_b.clear_history(0)
    assert agent_b.oai_tool_id2call == {}
    assert len(agent_a.oai_tool_id2call) == 2
