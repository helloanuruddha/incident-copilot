"""One trace id per request, visible in every log line written while handling it.

The id lives in a context variable: it follows the request into the thread pool that runs `/ask`
and into the agent's graph nodes, so the LLM call, tool call and summary logs all carry it,
without passing it through every function.

    with trace("4bf92f3577b34da6a3ce929d0e0e4736"):
        logger.info("...")        # -> trace_id=4bf92f35... on this line

On Cloud Run the id comes from the `X-Cloud-Trace-Context` header that Google's front end adds
(`TRACE_ID/SPAN_ID;o=1`), so our logs match Cloud Run's own request log. Otherwise from
`X-Request-ID`, or a new random id.
"""

import re
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar

_trace_id: ContextVar[str | None] = ContextVar("trace_id", default=None)
_VALID_ID = re.compile(r"^[A-Za-z0-9-]{8,64}$")


def current_trace_id() -> str | None:
    return _trace_id.get()


def new_trace_id() -> str:
    return uuid.uuid4().hex


def trace_id_from_headers(headers: Mapping[str, str]) -> str:
    """The caller's trace id if it looks valid, else a new one (never trust a header blindly:
    it ends up in our logs)."""
    cloud = headers.get("x-cloud-trace-context", "").split("/", 1)[0]
    for candidate in (cloud, headers.get("x-request-id", "")):
        if _VALID_ID.match(candidate):
            return candidate
    return new_trace_id()


@contextmanager
def trace(trace_id: str | None = None) -> Iterator[str]:
    """Run the block with this trace id (a new one if None); restores the previous one."""
    value = trace_id or new_trace_id()
    token = _trace_id.set(value)
    try:
        yield value
    finally:
        _trace_id.reset(token)


@contextmanager
def ensure_trace() -> Iterator[str]:
    """Keep the current trace id (e.g. set by the request middleware), or start one (CLI,
    evals)."""
    existing = current_trace_id()
    if existing is not None:
        yield existing
    else:
        with trace() as value:
            yield value
