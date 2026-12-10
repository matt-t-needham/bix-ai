"""Running a model turn: context in, typed events out, results stored.

run_model drives the tool loop for one (mode, model) and fills an Outcome;
stream_reply wraps it as the SSE stream of docs/api.md and stores the reply;
summarise_thread uses it for the one-shot summary when a thread is marked
done. Every call ends in finish(): the reply row (if any), a `spend` row and
one `turn` log line (format in docs/api.md's appendix).

finish() is synchronous on purpose: it also runs while a disconnected
client's stream is being cancelled, where an await would be cancelled too.
"""
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

import apptools
import config
import context
import db
import models
import openrouter
from sse import sse, with_progress
from streaming.events import (
    Event, ProviderError, Status, TextDelta, ThinkingDelta, ToolCall, ToolResult, TurnEnd, Usage,
)
from streaming.loop import run_tool_loop

log = logging.getLogger("router")
turn_log = logging.getLogger("turn")


@dataclass
class Outcome:
    text: str = ""
    error: str | None = None
    quota: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    estimated: bool = False
    ttft_ms: int = 0
    stop: str = ""
    usd: float = 0.0
    started: float = field(default_factory=time.monotonic)

    def elapsed_ms(self) -> int:
        return round((time.monotonic() - self.started) * 1000)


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

    async def execute(name: str, args: dict) -> tuple[str, bool]:
        if run is None:
            return f"Tools aren't available here: {name}", True
        return await apptools.execute(run, name, args)

    events: AsyncIterator[Event] = run_tool_loop(
        models.provider_for(mode, run), ctx.messages, model=model, system=ctx.system,
        tools=apptools.TOOLS, max_tokens=max_tokens, execute=execute,
        max_turns=config.LOOP_MAX_TURNS, max_seconds=config.LOOP_MAX_SECONDS)
    if mode == "local":
        events = with_progress(events, config.PROGRESS_HEARTBEAT_SECONDS, Status, label=model)
    async for ev in events:
        if isinstance(ev, TextDelta):
            if not out.text:
                out.ttft_ms = out.elapsed_ms()
            out.text += ev.text
        elif isinstance(ev, Usage):
            out.input_tokens, out.output_tokens, out.estimated = (
                ev.input_tokens, ev.output_tokens, ev.estimated)
        elif isinstance(ev, ProviderError):
            out.error, out.quota = ev.message, ev.quota
        elif isinstance(ev, TurnEnd):
            out.stop = ev.stop
        yield ev
    if mode == "api":
        out.usd = models.claude_cost_usd(model, out.input_tokens, out.output_tokens)
    elif mode == "openrouter":
        out.usd = openrouter.estimate_cost_usd(info, out.input_tokens, out.output_tokens)


def _log_value(v: object) -> str:
    return "-" if v is None else str(v)


def finish(out: Outcome, *, kind: str, conv_id: int, thread_id: int | None,
           message_id: int | None, mode: str, model: str) -> None:
    status = "error" if out.error else "complete"
    if message_id is not None:
        db.run_sync(db.finish_message, message_id, content=out.text, status=status,
                    error=out.error, input_tokens=out.input_tokens,
                    output_tokens=out.output_tokens, estimated=out.estimated)
    db.run_sync(db.record_spend, mode, model, out.input_tokens, out.output_tokens, out.usd)
    line = (f"kind={kind} conv={conv_id} thread={_log_value(thread_id)} msg={_log_value(message_id)} "
            f"mode={mode} model={model} status={status} in={out.input_tokens} "
            f"out={out.output_tokens} est={int(out.estimated)} ttft_ms={out.ttft_ms} "
            f"elapsed_ms={out.elapsed_ms()} usd={out.usd:.6f}")
    if out.error:
        err = " ".join(out.error.split()).replace('"', "'")[:300]
        turn_log.error('%s err="%s"', line, err)
    else:
        turn_log.info("%s", line)
        if out.stop == "max_tokens":
            log.warning("reply cut off at max_tokens conv=%s msg=%s", conv_id, message_id)


def _event_sse(ev: Event) -> str | None:
    if isinstance(ev, TextDelta):
        return sse("text", {"text": ev.text})
    if isinstance(ev, ThinkingDelta):
        return sse("thinking", {"text": ev.text})
    if isinstance(ev, Status):
        return sse("status", {"message": ev.message})
    if isinstance(ev, ToolCall):
        return sse("tool_call", {"id": ev.id, "name": ev.name, "input": ev.input})
    if isinstance(ev, ToolResult):
        return sse("tool_result", {"id": ev.id, "content": ev.content, "is_error": ev.is_error})
    if isinstance(ev, ProviderError):
        return sse("error", {"message": ev.message, "quota": ev.quota})
    return None   # Usage and TurnEnd are reported once, by stream_reply


async def stream_reply(*, conv_id: int, thread_id: int | None, user_id: int, reply_id: int,
                       mode: str, model: str) -> AsyncIterator[str]:
    """The SSE stream for a turn whose user message and empty reply row
    already exist (db.start_turn / db.start_edit)."""
    yield sse("user_message", await db.run(db.get_message, user_id))
    yield sse("assistant_message", await db.run(db.get_message, reply_id))
    out = Outcome()
    kind = "main" if thread_id is None else "thread"
    try:
        build: Callable[..., context.Context] = (
            context.main_context if thread_id is None else context.thread_context)
        ctx = await db.run(build, conv_id if thread_id is None else thread_id)
        run = apptools.RunContext(conv_id, thread_id, reply_id)
        async for ev in run_model(out, mode=mode, model=model, ctx=ctx, run=run,
                                  max_tokens=config.MAX_TOKENS):
            chunk = _event_sse(ev)
            if chunk:
                yield chunk
        if not out.error:
            yield sse("usage", {"input_tokens": out.input_tokens, "output_tokens": out.output_tokens,
                                "estimated": out.estimated, "ttft_ms": out.ttft_ms,
                                "elapsed_ms": out.elapsed_ms()})
    except Exception as e:
        log.exception("turn failed conv=%s msg=%s", conv_id, reply_id)
        out.error = f"{e.__class__.__name__}: {e}"
        yield sse("error", {"message": out.error, "quota": False})
    except BaseException:
        out.error = out.error or "interrupted"   # client gone: keep what arrived
        raise
    finally:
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
