"""Ask Incident Copilot from the terminal: a thin client for `POST /ask`.

    uv run python cli.py "why is checkout failing?"
    uv run python cli.py --url https://<cloud-run-url> "what should I roll back?"
    uv run python cli.py --json "is auth healthy?"   # the raw response

Standard library only, so it also runs with a plain `python cli.py ...`.
"""

import argparse
import json
import os
import sys
import textwrap
import urllib.error
import urllib.request
from typing import Any

DEFAULT_URL = "http://localhost:8000"
WIDTH = 88


def ask(url: str, question: str, timeout: float) -> dict[str, Any]:
    """POST the question; raises `RuntimeError` with the server's message on failure."""
    request = urllib.request.Request(
        url.rstrip("/") + "/ask",
        data=json.dumps({"question": question}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body: dict[str, Any] = json.load(response)
            return body
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {_detail(exc.read())}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        reason = getattr(exc, "reason", exc)
        raise RuntimeError(f"could not reach {url}: {reason}") from exc


def _detail(raw: bytes) -> str:
    """FastAPI's error message: a string, or the first validation error."""
    try:
        detail = json.loads(raw).get("detail")
    except (ValueError, AttributeError):
        return raw.decode("utf-8", "replace")[:200]
    if isinstance(detail, list) and detail:
        return str(detail[0].get("msg", detail[0]))
    return str(detail)


def _wrap(text: str, indent: str = "  ", first: str | None = None) -> str:
    return textwrap.fill(
        text, WIDTH, initial_indent=first if first is not None else indent, subsequent_indent=indent
    )


def _money(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.5f}"


def format_answer(body: dict[str, Any]) -> str:
    """The response as plain text: answer, evidence, steps, tools, sources, cost."""
    lines: list[str] = []
    status = body["status"]
    if status == "answered":
        lines.append(f"ANSWER ({body.get('confidence') or '?'} confidence)")
        lines.append(_wrap(body["likely_cause"]))
    elif status == "refused":
        refused_by = body.get("routing", {}).get("refused_by")
        lines.append(f"REFUSED{f' by {refused_by}' if refused_by else ''}")
        lines.append(_wrap(body.get("message") or ""))
    else:
        lines.append("NOT ENOUGH INFORMATION")
        lines.append(_wrap(body.get("message") or ""))

    if body.get("evidence"):
        lines += ["", "EVIDENCE"]
        for item in body["evidence"]:
            cites = " ".join(f"[{source}]" for source in item["sources"])
            lines.append(_wrap(f"{item['claim']} {cites}", "    ", "  - "))
    if body.get("next_steps"):
        lines += ["", "NEXT STEPS"]
        for number, step in enumerate(body["next_steps"], 1):
            lines.append(_wrap(step, "     ", f"  {number}. "))
    if body.get("tools_called"):
        lines += ["", "TOOLS CALLED"]
        for tool in body["tools_called"]:
            args = ", ".join(f"{key}={value}" for key, value in tool["args"].items())
            result = tool["summary"] if tool["ok"] else f"ERROR {tool.get('error')}"
            lines.append(f"  [{tool['id']}] {tool['name']}({args}) -> {result}")
    if body.get("sources"):
        lines += ["", "SOURCES"]
        for source in body["sources"]:
            lines.append(f"  [{source['id']}] {source['title']} ({source['path']})")

    usage = body["usage"]
    lines += [
        "",
        f"{body['latency_ms'] / 1000:.1f} s | {_money(usage['cost_usd'])} | "
        f"{usage['llm_calls']} LLM calls | {len(body.get('tools_called', []))} tool calls | "
        f"trace {body['trace_id']}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask Incident Copilot a question.")
    parser.add_argument("question", nargs="+", help="the question (quotes optional)")
    parser.add_argument(
        "--url",
        default=os.environ.get("INCIDENT_COPILOT_URL", DEFAULT_URL),
        help=f"server URL (default: $INCIDENT_COPILOT_URL or {DEFAULT_URL})",
    )
    parser.add_argument("--json", action="store_true", help="print the raw JSON response")
    parser.add_argument("--timeout", type=float, default=90.0, help="seconds (default 90)")
    args = parser.parse_args(argv)

    question = " ".join(args.question)
    try:
        body = ask(args.url, question, args.timeout)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(body, indent=2) if args.json else format_answer(body))
    return 0


if __name__ == "__main__":
    sys.exit(main())
