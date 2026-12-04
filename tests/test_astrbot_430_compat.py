"""AstrBot v4.30+ runtime compatibility integration tests."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
from astrbot.core.agent.events import (
    RuntimeErrorInfo,
    RuntimeEvent,
    TurnFinished,
)
from astrbot.core.agent.runtime import (
    AgentInput,
    AgentPermissions,
    AgentSessionRef,
    InputReceipt,
    TurnResult,
    TurnStatus,
)
from astrbot.api.star import Context
from astrbot.core import agent_output
from astrbot.core.astr_agent_runtime.context import AstrAgentContext
from astrbot.core.astr_agent_runtime.tools.message_tools import SendMessageToUserTool
from astrbot.core.pipeline.process_stage.method.agent_sub_stages.internal import (
    InternalAgentSubStage,
)
from astrbot.core.platform.agent_wakeup_event import AgentWakeupEvent
from astrbot.core.platform.message_session import MessageSession
from astrbot.core.platform.message_type import MessageType
from astrbot.core.platform.platform_metadata import PlatformMetadata

from .. import bridge, silence
from ..main import MARK
from . import test_integration as base
from . import test_v0101_explicit_wake as wake
from .test_v0102_wake_warnings import adapter_event, delivery_hooks, env, pipeline

__all__ = ["env", "delivery_hooks"]


@pytest.mark.asyncio
async def test_present_turn_failed_silently_suppressed_for_jev_event(env):
    ev = base.event()
    send_mock = AsyncMock()
    ev.send = send_mock
    await env.admit(ev)
    assert ev.get_extra(MARK)
    assert env.plugin.rooms.get(ev.unified_msg_origin).pending

    class FailedTurn:
        id = "turn-fail-1"
        cancellation_requested = False

        def __init__(self, event):
            self.input = NS(event=event)

        async def events(self):
            yield RuntimeEvent(
                event_id="ev-1",
                session=AgentSessionRef("astrbot", "sess-1"),
                turn_id=self.id,
                created_at=datetime.now(UTC),
                payload=TurnFinished(
                    result=TurnResult(
                        status=TurnStatus.FAILED,
                        error=RuntimeErrorInfo(
                            code="provider_error",
                            message="upstream secret traceback",
                        ),
                    )
                ),
            )

    emitted = [
        chain async for chain in agent_output.present_turn(FailedTurn(ev), streaming=False)
    ]
    assert emitted == []
    assert ev.get_extra(MARK)["rejected"]
    assert ev.is_stopped()
    assert not env.plugin.rooms.get(ev.unified_msg_origin).pending
    send_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_present_turn_failed_still_emits_for_non_jev_event():
    ev = base.event()

    class FailedTurn:
        id = "turn-fail-2"
        cancellation_requested = False

        def __init__(self, event):
            self.input = NS(event=event)

        async def events(self):
            yield RuntimeEvent(
                event_id="ev-2",
                session=AgentSessionRef("astrbot", "sess-2"),
                turn_id=self.id,
                created_at=datetime.now(UTC),
                payload=TurnFinished(
                    result=TurnResult(
                        status=TurnStatus.FAILED,
                        error=RuntimeErrorInfo(
                            code="provider_error",
                            message="regular provider failure",
                        ),
                    )
                ),
            )

    emitted = [
        chain async for chain in agent_output.present_turn(FailedTurn(ev), streaming=False)
    ]
    assert len(emitted) == 1
    assert "regular provider failure" in emitted[0].get_plain_text()


@pytest.mark.asyncio
async def test_internal_stage_exception_suppressed_only_for_jev_event(env):
    jev_ev = base.event(mid="jev-err")
    jev_send = AsyncMock()
    jev_ev.send = jev_send
    await env.admit(jev_ev)

    stage = InternalAgentSubStage()
    stage.ctx = NS(astrbot_config={"agent": {"runtime": "missing"}}, agent_runtimes={})
    async for _ in stage.process(jev_ev, ""):
        pass
    jev_send.assert_not_awaited()
    assert jev_ev.get_extra(MARK)["rejected"]
    assert not env.plugin.rooms.get(jev_ev.unified_msg_origin).pending

    regular_ev = base.event(mid="reg-err")
    regular_ev.send = AsyncMock()
    async for _ in stage.process(regular_ev, ""):
        pass
    regular_ev.send.assert_awaited_once()
    assert "Agent runtime unavailable" in regular_ev.send.await_args.args[0].get_plain_text()


@pytest.mark.asyncio
async def test_persona_resolution_strict_430_three_tuple_signature(env):
    calls = []

    async def strict_430_resolve(*, umo, platform_name):
        calls.append((umo, platform_name))
        return ("persona-430", {"prompt": "4.30 严格签名人设"}, False)

    env.ctx.persona_manager = NS(resolve_selected_persona=strict_430_resolve)
    ev = base.event(mid="strict-persona")
    room = env.plugin.rooms.get(ev.unified_msg_origin)
    target = {"sender": "human", "content": "测试人设", "message_id": "strict-persona"}
    state, cid, _ = await bridge.build_snapshot(env.ctx, ev, room, target, env.cfg)
    assert calls == [(ev.unified_msg_origin, "aiocqhttp")]
    assert cid == env.cid
    assert "4.30 严格签名人设" in state["bot_persona"]


@pytest.mark.asyncio
async def test_send_message_to_user_tool_with_real_astr_agent_context(env):
    wake.configure(env)
    wake.judge_result(env, "reply")
    event, bot = adapter_event("at")
    event.role = "admin"
    env.ctx.send_message = AsyncMock(return_value=True)

    entered, release = asyncio.Event(), asyncio.Event()
    running = asyncio.create_task(
        pipeline(env, event, "模型回复正文", adapter=True, generation_gate=(entered, release))
    )
    try:
        await asyncio.wait_for(entered.wait(), 4)
        native_context = Context.__new__(Context)
        native_context.__dict__.update(vars(env.ctx))
        agent_ctx = AstrAgentContext(
            context=native_context,
            event=event,
            permissions=AgentPermissions.from_event(event),
            send_to_user=True,
        )
        run_ctx = NS(context=agent_ctx)
        tool = SendMessageToUserTool()

        same_res = await tool.call(
            run_ctx,
            messages=[{"type": "plain", "text": "同会话工具输出"}],
        )
        assert "Message sent" in same_res

        cross_res = await tool.call(
            run_ctx,
            session="test:GroupMessage:111111111",
            messages=[{"type": "plain", "text": "跨会话越界消息"}],
        )
        assert "autonomous_cross_session_send" in cross_res
    finally:
        release.set()
        await running

    assert env.ctx.send_message.await_count == 0
    assert bot.transport.await_count == 1
    payload = str(bot.transport.await_args.kwargs)
    assert "同会话工具输出" in payload
    assert "模型回复正文" in payload
    assert "跨会话越界消息" not in payload


@pytest.mark.asyncio
async def test_agent_wakeup_event_is_out_of_scope_for_jev(env):
    wake.configure(env)
    env.cfg.update(takeover_wake_messages=True, enable_private_chat=True)
    session = MessageSession(
        platform_name="test",
        message_type=MessageType.GROUP_MESSAGE,
        session_id="987654321",
    )
    wakeup = AgentWakeupEvent(
        context=env.ctx,
        session=session,
        platform_meta=PlatformMetadata("aiocqhttp", "test", "test"),
        prompt="定时任务提醒",
        source="cron",
        source_id="job-1",
    )
    assert not env.plugin._in_scope(wakeup)
    await env.plugin.capture_ignored(wakeup)
    await env.plugin.on_input(wakeup)
    await env.plugin.on_message(wakeup)
    assert not wakeup.is_stopped()
    assert not wakeup.get_extra(MARK)
    assert not wakeup.get_extra("_jev_takeover")
    env.plugin.client.evaluate.assert_not_awaited()


@pytest.mark.asyncio
async def test_native_busy_and_release_followups_via_430_agent_runtime(env):
    from astrbot.core.agent.runners.tool_loop_agent_runner import ToolLoopAgentRunner

    ev1 = base.event(mid="active-1")
    ev2 = base.event(mid="other-2")
    ticket = NS(consumed=False, resolved=asyncio.Event())
    runner = ToolLoopAgentRunner.__new__(ToolLoopAgentRunner)
    runner.run_context = NS(context=NS(event=ev1))
    runner._pending_follow_ups = [ticket]
    runner._steering_signal = asyncio.Event()
    runner._steering_signal.set()
    receipt = InputReceipt()
    session = NS(_runner=runner, _steering=[(ticket, receipt)])
    turn = NS(
        done=False,
        input=AgentInput(event=ev1, permissions=AgentPermissions.from_event(ev1)),
        session=session,
    )
    runtime = NS(
        active_turn=lambda umo: turn if umo == ev1.unified_msg_origin else None
    )
    env.ctx.agent = NS(_runtimes={"astrbot": runtime})

    assert bridge.native_busy(ev2) is True
    assert bridge.native_busy(ev1) is False
    assert silence.release_follow_ups(ev2) == 0
    assert not receipt.done()

    assert silence.release_follow_ups(ev1) == 1
    assert ticket.resolved.is_set() and ticket.consumed is False
    assert receipt.done() and (await receipt) is False
    assert not runner._pending_follow_ups
    assert not runner._steering_signal.is_set()
    assert not session._steering
