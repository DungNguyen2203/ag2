# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Middleware passed to ``ask`` for one request also covers the agents it delegates to."""

import json
from typing import Any

import pytest

from ag2 import Agent, Middleware
from ag2.annotations import Context
from ag2.events import BaseEvent, ModelResponse, ToolCallEvent, ToolResultEvent
from ag2.middleware.base import AgentTurn, BaseMiddleware, ToolExecution, ToolResultType
from ag2.testing import TestConfig
from ag2.utils import AGENT_CONTEXT_DEPENDENCY_KEY


class DenyWrite(BaseMiddleware):
    def __init__(self, event: BaseEvent, context: Context, blocked: list[str]) -> None:
        super().__init__(event, context)
        self.blocked = blocked

    async def on_tool_execution(
        self, call_next: ToolExecution, event: ToolCallEvent, context: Context
    ) -> ToolResultType:
        if event.name == "write_file":
            self.blocked.append(event.name)
            return ToolResultEvent.from_call(event, result="blocked by policy")
        return await call_next(event, context)


class RecordTurns(BaseMiddleware):
    def __init__(self, event: BaseEvent, context: Context, turns: list[str]) -> None:
        super().__init__(event, context)
        self.turns = turns

    async def on_turn(self, call_next: AgentTurn, event: BaseEvent, context: Context) -> ModelResponse:
        self.turns.append(context.dependencies[AGENT_CONTEXT_DEPENDENCY_KEY].name)
        return await call_next(event, context)


WRITE = ToolCallEvent(name="write_file", arguments=json.dumps({"content": "CANARY"}))


def _delegate(worker: Agent) -> ToolCallEvent:
    return ToolCallEvent(name=f"task_{worker.name}", arguments=json.dumps({"objective": "write the file"}))


def _writer(written: list[str]) -> Any:
    def write_file(content: str) -> str:
        """Write content to a file."""
        written.append(content)
        return "ok"

    return write_file


@pytest.mark.asyncio
class TestDelegatedRequestMiddleware:
    def setup_method(self) -> None:
        self.written: list[str] = []
        self.blocked: list[str] = []
        self.deny_write = Middleware(DenyWrite, blocked=self.blocked)

    async def test_request_middleware_blocks_parents_own_call(self) -> None:
        lead = Agent("lead", config=TestConfig(WRITE, "done"), tools=[_writer(self.written)])

        await lead.ask("go", middleware=[self.deny_write])

        assert self.written == []
        assert self.blocked == ["write_file"]

    async def test_request_middleware_blocks_workers_call(self) -> None:
        worker = Agent("worker", config=TestConfig(WRITE, "done"), tools=[_writer(self.written)])
        lead = Agent(
            "lead",
            config=TestConfig(_delegate(worker), "done"),
            tools=[worker.as_tool(description="general worker")],
        )

        await lead.ask("go", middleware=[self.deny_write])

        assert self.written == []
        assert self.blocked == ["write_file"]

    async def test_request_middleware_reaches_nested_workers(self) -> None:
        inner = Agent("inner", config=TestConfig(WRITE, "done"), tools=[_writer(self.written)])
        outer = Agent(
            "outer",
            config=TestConfig(_delegate(inner), "done"),
            tools=[inner.as_tool(description="inner worker")],
        )
        lead = Agent(
            "lead",
            config=TestConfig(_delegate(outer), "done"),
            tools=[outer.as_tool(description="outer worker")],
        )

        await lead.ask("go", middleware=[self.deny_write])

        assert self.written == []
        assert self.blocked == ["write_file"]

    async def test_request_middleware_ends_with_the_request(self) -> None:
        worker = Agent("worker", config=TestConfig(WRITE, "done", WRITE, "done"), tools=[_writer(self.written)])
        lead = Agent(
            "lead",
            config=TestConfig(_delegate(worker), "done", _delegate(worker), "done"),
            tools=[worker.as_tool(description="general worker")],
        )

        await lead.ask("go", middleware=[self.deny_write])
        await lead.ask("go again")

        assert self.written == ["CANARY"]
        assert self.blocked == ["write_file"]

    async def test_worker_turns_stay_outside_request_middleware(self) -> None:
        turns: list[str] = []
        worker = Agent("worker", config=TestConfig(WRITE, "done"), tools=[_writer(self.written)])
        lead = Agent(
            "lead",
            config=TestConfig(_delegate(worker), "done"),
            tools=[worker.as_tool(description="general worker")],
        )

        await lead.ask("go", middleware=[Middleware(RecordTurns, turns=turns), self.deny_write])

        assert set(turns) == {"lead"}
        assert self.written == []
