"""What one model call came to, whoever made it: a reply, a thread's summary or
an agent. Collects the events, gives their SSE form, and stores the result.

Every call ends in finish(): the reply row (if any), a `spend` row and one
`turn` log line (format in docs/api.md's appendix). A finished reply to the
user then gets its question list, if it asks enough. It is synchronous on
purpose: it also runs while a disconnected client's stream is being
cancelled, where an await would be cancelled too.
"""
import logging
import time
from dataclasses import dataclass, field

import db
from streaming.events import (
    Event, ProviderError, Status, TextDelta, ThinkingDelta, ToolCall, ToolResult, TurnEnd, Usage,
)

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

    def add(self, ev: Event) -> None:
        if isinstance(ev, TextDelta):
            if not self.text:
                self.ttft_ms = self.elapsed_ms()
            self.text += ev.text
        elif isinstance(ev, Usage):
            self.input_tokens, self.output_tokens, self.estimated = (
                ev.input_tokens, ev.output_tokens, ev.estimated)
        elif isinstance(ev, ProviderError):
            self.error, self.quota = ev.message, ev.quota
        elif isinstance(ev, TurnEnd):
            self.stop = ev.stop


def payload(ev: Event) -> tuple[str, dict] | None:
    """The event's SSE name and data; None for those reported some other way
    (usage and the end of the turn once, by stream_reply; agents by agent_threads)."""
    if isinstance(ev, TextDelta):
        return "text", {"text": ev.text}
    if isinstance(ev, ThinkingDelta):
        return "thinking", {"text": ev.text}
    if isinstance(ev, Status):
        return "status", {"message": ev.message}
    if isinstance(ev, ToolCall):
        return "tool_call", {"id": ev.id, "name": ev.name, "input": ev.input}
    if isinstance(ev, ToolResult):
        return "tool_result", {"id": ev.id, "content": ev.content, "is_error": ev.is_error}
    if isinstance(ev, ProviderError):
        return "error", {"message": ev.message, "quota": ev.quota}
    return None


def _log_value(v: object) -> str:
    return "-" if v is None else str(v)


def finish(out: Outcome, *, kind: str, conv_id: int, thread_id: int | None,
           message_id: int | None, mode: str, model: str | None) -> None:
    """`model` is None only for an agent that never said anything."""
    status = "error" if out.error else "complete"
    if message_id is not None:
        db.run_sync(db.finish_message, message_id, content=out.text, status=status,
                    error=out.error, input_tokens=out.input_tokens,
                    output_tokens=out.output_tokens, estimated=out.estimated, model=model)
    db.run_sync(db.record_spend, mode, _log_value(model), out.input_tokens, out.output_tokens, out.usd)
    line = (f"kind={kind} conv={conv_id} thread={_log_value(thread_id)} msg={_log_value(message_id)} "
            f"mode={mode} model={_log_value(model)} status={status} in={out.input_tokens} "
            f"out={out.output_tokens} est={int(out.estimated)} ttft_ms={out.ttft_ms} "
            f"elapsed_ms={out.elapsed_ms()} usd={out.usd:.6f}")
    if out.error:
        err = " ".join(out.error.split()).replace('"', "'")[:300]
        turn_log.error('%s err="%s"', line, err)
    else:
        turn_log.info("%s", line)
        if out.stop == "max_tokens":
            log.warning("reply cut off at max_tokens conv=%s msg=%s", conv_id, message_id)
        if message_id is not None and kind != "agent":   # an agent doesn't ask the user
            db.run_sync(db.add_questions, message_id)
