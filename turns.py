"""Running a model turn: context in, typed events out, results stored.

run_model drives the tool loop for one (mode, model) and fills an Outcome;
stream_reply wraps it as the SSE stream of docs/api.md and stores the reply,
with any agents it starts going to agent_threads.py; summarise_thread uses it
for the one-shot summary when a thread is marked done.
"""
import json
import logging
from collections.abc import AsyncIterator, Callable

import apptools
import capgate
import config
import context
import db
import models
import openrouter
import sharedtools
from agent_threads import AgentThreads
from outcome import Outcome, finish, payload
from sse import sse, with_progress
from streaming.events import AnyAgentEvent, Event, ProviderError, Status, TimeLimitReached
from streaming.loop import run_tool_loop

log = logging.getLogger("router")


async def _openrouter_refusal(model: str, ctx: context.Context) -> tuple[str | None, dict | None]:
    """Checked before any request to the model: the listed prompt price on the
    estimated request size plus a nominal 1k-token reply, against the caps."""
    info = await openrouter.model_info(model)
    spent = await db.run(db.spent_today_usd, "openrouter")
    est_in = (len(ctx.system) + len(json.dumps(ctx.messages))) // 4
    projected = openrouter.estimate_cost_usd(info, est_in, 1000)
    refusal = openrouter.check_caps(projected, spent)
    if refusal:
        log.warning("openrouter cap refusal model=%s projected=%.4f spent=%.4f", model, projected, spent)
    return refusal, info


async def run_model(out: Outcome, *, mode: str, model: str, ctx: context.Context,
                    run: apptools.RunContext | None, max_tokens: int) -> AsyncIterator[Event]:
    info = None
    if mode == "openrouter":
        refusal, info = await _openrouter_refusal(model, ctx)
        if refusal:
            out.error = refusal
            yield ProviderError(refusal)
            return

    # A thread summary (no run) gets no tools. Pro ignores `tools`: it reaches them over MCP,
    # so the shared ones aren't listed for it here.
    shared = await sharedtools.offer() if run is not None and mode != "pro" else []
    offered = {t.name for t in shared}

    async def execute(name: str, args: dict) -> tuple[str, bool]:
        if run is None:
            return f"Tools aren't available here: {name}", True
        done = await sharedtools.execute(name, args, offered, lambda n, a: apptools.execute(run, n, a))
        return done.text, done.is_error

    tools = [*(t for t in apptools.specs() if capgate.offered(t.name)), *shared] if run is not None else []
    events: AsyncIterator[Event] = run_tool_loop(
        models.provider_for(mode, run), ctx.messages, model=model, system=ctx.system,
        tools=tools, max_tokens=max_tokens, execute=execute,
        max_turns=config.LOOP_MAX_TURNS, max_seconds=config.LOOP_MAX_SECONDS)
    if mode == "local":
        events = with_progress(events, config.PROGRESS_HEARTBEAT_SECONDS, Status, label=model)
    async for ev in events:
        out.add(ev)
        yield ev
    if mode == "api":
        out.usd = models.claude_cost_usd(model, out.input_tokens, out.output_tokens)
    elif mode == "openrouter":
        out.usd = openrouter.estimate_cost_usd(info, out.input_tokens, out.output_tokens)


async def stream_reply(*, conv_id: int, thread_id: int | None, user_id: int, reply_id: int,
                       mode: str, model: str) -> AsyncIterator[str]:
    """The SSE stream for a turn whose user message and empty reply row
    already exist (db.start_turn / db.start_edit)."""
    yield sse("user_message", await db.run(db.get_message, user_id))
    yield sse("assistant_message", await db.run(db.get_message, reply_id))
    out = Outcome()
    agents = AgentThreads(conv_id, reply_id, out)
    kind = "main" if thread_id is None else "thread"
    try:
        build: Callable[..., context.Context] = (
            context.main_context if thread_id is None else context.thread_context)
        ctx = await db.run(build, conv_id if thread_id is None else thread_id)
        run = apptools.RunContext(conv_id, thread_id, reply_id)
        async for ev in run_model(out, mode=mode, model=model, ctx=ctx, run=run,
                                  max_tokens=config.MAX_TOKENS):
            if isinstance(ev, AnyAgentEvent):
                for chunk in agents.handle(ev):
                    yield chunk
                continue
            if isinstance(ev, ProviderError):
                for chunk in agents.end_all("stopped" if isinstance(ev, TimeLimitReached) else "failed",
                                            ev.message):
                    yield chunk
            named = payload(ev)
            if named:
                yield sse(*named)
        for chunk in agents.end_all("failed", "the reply ended before this agent did"):
            yield chunk
        if not out.error:
            yield sse("usage", {"input_tokens": out.input_tokens, "output_tokens": out.output_tokens,
                                "estimated": out.estimated, "ttft_ms": out.ttft_ms,
                                "elapsed_ms": out.elapsed_ms()})
    except Exception as e:
        log.exception("turn failed conv=%s msg=%s", conv_id, reply_id)
        out.error = f"{e.__class__.__name__}: {e}"
        for chunk in agents.end_all("failed", out.error):
            yield chunk
        yield sse("error", {"message": out.error, "quota": False})
    except BaseException:
        out.error = out.error or "interrupted"   # client gone: keep what arrived
        raise
    finally:
        agents.end_all("stopped", "interrupted")   # any left: the client is gone
        finish(out, kind=kind, conv_id=conv_id, thread_id=thread_id, message_id=reply_id,
               mode=mode, model=model)
    yield sse("done", {"user_message_id": user_id, "assistant_message_id": reply_id,
                       "status": "error" if out.error else "complete"})


class SummaryFailed(Exception):
    pass


async def summarise_thread(thread_id: int) -> str:
    """One model call: the thread's last-used model, else the conversation's."""
    thread = await db.run(db.get_thread_row, thread_id)
    conv = await db.run(db.get_conversation, thread["conversation_id"])
    path = await db.run(db.active_path, thread["conversation_id"], thread_id)
    replies = [m for m in path if m["role"] == "assistant" and m["status"] == "complete"]
    if not replies:
        raise db.Invalid("The thread has no reply yet; nothing to fold back")
    mode, model = replies[-1]["mode"] or conv["mode"], replies[-1]["model"] or conv["model"]
    refused = await models.refusal(mode, model)
    if refused:
        raise SummaryFailed(refused[1])
    ctx = await db.run(context.summary_request, thread_id)
    out = Outcome()
    try:
        async for _ in run_model(out, mode=mode, model=model, ctx=ctx, run=None,
                                 max_tokens=config.SUMMARY_MAX_TOKENS):
            pass
    except Exception as e:
        log.exception("thread summary failed thread=%s", thread_id)
        out.error = f"{e.__class__.__name__}: {e}"
    finally:
        finish(out, kind="summary", conv_id=thread["conversation_id"], thread_id=thread_id,
               message_id=None, mode=mode, model=model)
    if out.error:
        raise SummaryFailed(out.error)
    if not out.text.strip():
        raise SummaryFailed("the model returned an empty summary")
    return out.text.strip()
