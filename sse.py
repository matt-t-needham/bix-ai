"""Server-sent events: the wire format, plus two wrappers for long streams.

with_keepalive writes an SSE comment during long silences, because the
Cloudflare tunnel drops a stream after ~100 s idle; the write also surfaces a
client disconnect, so the inner generator's cleanup runs. with_progress
yields a visible heartbeat item instead, for a local model that spends
minutes evaluating the prompt before its first token."""
import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from typing import TypeVar

log = logging.getLogger("router")

T = TypeVar("T")


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def _quiet_aware(gen: AsyncIterator[T], interval: float,
                       on_quiet: Callable[[float | None, float], T]) -> AsyncIterator[T]:
    """Yield gen's items; after `interval` seconds without one, yield
    on_quiet(seconds since the last item or None if none yet, seconds since start)."""
    aiter = gen.__aiter__()
    pending: asyncio.Task | None = None
    start = time.monotonic()
    last: float | None = None
    try:
        while True:
            if pending is None:
                pending = asyncio.ensure_future(aiter.__anext__())
            done, _ = await asyncio.wait({pending}, timeout=interval)
            if not done:
                now = time.monotonic()
                yield on_quiet(None if last is None else now - last, now - start)
                continue
            task, pending = pending, None
            try:
                item = task.result()
            except StopAsyncIteration:
                return
            last = time.monotonic()
            yield item
    finally:
        if pending is not None and not pending.done():
            pending.cancel()
            try:
                await pending
            except (asyncio.CancelledError, StopAsyncIteration):
                pass   # the cancel we just asked for, or the stream ending as we cancelled
        aclose = getattr(aiter, "aclose", None)
        if aclose is not None:
            await aclose()


def with_keepalive(gen: AsyncIterator[str], interval: float) -> AsyncIterator[str]:
    return _quiet_aware(gen, interval, lambda _since, _total: ": keepalive\n\n")


def with_progress(gen: AsyncIterator[T], interval: float,
                  heartbeat: Callable[[str], T], label: str) -> AsyncIterator[T]:
    def on_quiet(since: float | None, total: float) -> T:
        if since is None:
            return heartbeat(f"{label} evaluating prompt… {round(total)}s, still working")
        return heartbeat(f"{label} still working, quiet for {round(since)}s")
    return _quiet_aware(gen, interval, on_quiet)
