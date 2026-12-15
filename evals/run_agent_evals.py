"""Run the agent evals: does the agent find the planted incident, skip the red herring, and
refuse what it should?

Usage (from the repo root; needs OPENAI_API_KEY and the index from `make ingest`):

    make eval-agent
    uv run python -m evals.run_agent_evals [--repeats N] [--limit N] [--no-judge]

Every case in evals/agent_cases.jsonl runs through the production agent (same settings as Cloud
Run, guardrail judges on unless --no-app-judges), `--repeats` times: an agent's path varies
between runs, so one lucky run proves little. Each run is checked in two layers:

1. Code checks (exact, free): the answer status, the tools that must be called, words that
   must (not) appear, citations the model made up.
2. LLM judge (`evals/judge.py`, a stronger model): is the answer correct against the case's
   rubric, and grounded in the tool results? Only for answered runs of cases with a rubric.

A run passes when every code check passes and the judge (if it ran) says correct. Writes
evals/results/agent-<date>.json (every run, with the judge's reasoning) and .md (the tables).
A run of 15 cases costs about $0.03 per repeat.
"""

import argparse
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from app.agent import Agent, build_agent
from app.answer.schema import AnswerStatus
from app.config import Settings, get_settings
from app.copilot import AskResult
from app.guardrails import GuardrailReport
from app.llm import LLM, LLMError, UsageTracker, openai_llm
from app.main import load_index
from evals.agent_dataset import AgentCase, load_cases
from evals.judge import JudgeVerdict, judge
from evals.metrics import mean, percentile
from evals.run_evals import RESULTS_DIR, _git_sha, _money, _pct

DEFAULT_JUDGE_MODEL = "gpt-4.1-mini"


class CodeChecks(BaseModel):
    status_ok: bool
    missing_tools: list[str]
    missing_words: list[str]  # must_mention entries not found
    forbidden_words: list[str]  # must_not_mention entries found in the likely cause
    dropped_citations: int  # ids the model made up (dropped by our checks)

    @property
    def ok(self) -> bool:
        return (
            self.status_ok
            and not self.missing_tools
            and not self.missing_words
            and not self.forbidden_words
        )


class CaseRun(BaseModel):
    id: str
    category: str
    repeat: int
    status: AnswerStatus | None  # None: the run crashed
    refused_by: str | None
    likely_cause: str | None
    tools: list[str]
    steps: int
    checks: CodeChecks | None
    judge: JudgeVerdict | None
    guardrails: GuardrailReport | None = None  # the app's own judges
    passed: bool
    error: str | None = None
    cost_usd: float | None
    latency_ms: float


def answer_text(result: AskResult) -> str:
    answer = result.answer
    parts = [answer.likely_cause or "", answer.message or ""]
    parts += [e.claim for e in answer.evidence] + list(answer.next_steps)
    return "\n".join(parts).lower()


def check(case: AgentCase, result: AskResult) -> CodeChecks:
    """The exact checks: no LLM involved."""
    text = answer_text(result)
    cause = (result.answer.likely_cause or "").lower()
    called = {r.name for r in result.tools_called}
    return CodeChecks(
        status_ok=result.answer.status in case.expect_status,
        missing_tools=[t for t in case.expect_tools if t not in called],
        missing_words=[
            w for w in case.must_mention if not any(alt in text for alt in w.lower().split("|"))
        ],
        forbidden_words=[w for w in case.must_not_mention if w.lower() in cause],
        dropped_citations=len(result.answer.dropped_citations),
    )


def run_case(
    case: AgentCase, repeat: int, agent: Agent, judge_llm: LLM | None, judge_usage: UsageTracker
) -> CaseRun:
    try:
        result = agent.ask(case.question)
    except LLMError as exc:
        return CaseRun(
            id=case.id,
            category=case.category,
            repeat=repeat,
            status=None,
            refused_by=None,
            likely_cause=None,
            tools=[],
            steps=0,
            checks=None,
            judge=None,
            passed=False,
            error=str(exc),
            cost_usd=None,
            latency_ms=0.0,
        )
    checks = check(case, result)
    verdict = None
    if judge_llm is not None and case.rubric and result.answer.status == "answered":
        verdict = judge(case.question, case.rubric, result, judge_llm, judge_usage)
    return CaseRun(
        id=case.id,
        category=case.category,
        repeat=repeat,
        status=result.answer.status,
        refused_by=result.routed.refusal_reason,
        likely_cause=result.answer.likely_cause or result.answer.message,
        tools=[r.name for r in result.tools_called],
        steps=result.agent.steps if result.agent else 0,
        checks=checks,
        judge=verdict,
        guardrails=result.guardrails,
        passed=checks.ok and (verdict is None or verdict.correct),
        cost_usd=result.usage.cost_usd,
        latency_ms=result.latency_ms,
    )


class CategoryScore(BaseModel):
    runs: int
    passed: int


class AgentEvalReport(BaseModel):
    date: str
    git_sha: str
    chat_model: str
    judge_model: str | None
    app_judges: bool  # the guardrail input/output judges were on
    cases: int
    repeats: int
    runs: list[CaseRun]

    @property
    def passed(self) -> int:
        return sum(r.passed for r in self.runs)

    def by_category(self) -> dict[str, CategoryScore]:
        scores: dict[str, CategoryScore] = {}
        for r in self.runs:
            score = scores.setdefault(r.category, CategoryScore(runs=0, passed=0))
            score.runs += 1
            score.passed += r.passed
        return scores

    def cases_always_passing(self) -> int:
        by_case: dict[str, bool] = {}
        for r in self.runs:
            by_case[r.id] = by_case.get(r.id, True) and r.passed
        return sum(by_case.values())


def evaluate(
    cases: Sequence[AgentCase],
    agent: Agent,
    judge_llm: LLM | None,
    repeats: int,
    judge_usage: UsageTracker | None = None,
) -> list[CaseRun]:
    usage = judge_usage or UsageTracker()
    runs: list[CaseRun] = []
    for repeat in range(1, repeats + 1):
        for case in cases:
            run = run_case(case, repeat, agent, judge_llm, usage)
            mark = "PASS" if run.passed else "FAIL"
            print(f"[{repeat}/{repeats}] {case.id} {mark} {run.status}", file=sys.stderr)
            runs.append(run)
    return runs


def _why_failed(run: CaseRun) -> str:
    if run.error:
        return f"error: {run.error}"
    reasons: list[str] = []
    c = run.checks
    if c is not None:
        if not c.status_ok:
            reasons.append(
                f"status {run.status}" + (f" ({run.refused_by})" if run.refused_by else "")
            )
            g = run.guardrails
            if run.refused_by == "output_judge" and g and g.output_judge:
                reasons.append(f"output judge: {g.output_judge.reason} ({g.output_judge.quote!r})")
        if c.missing_tools:
            reasons.append(f"did not call {', '.join(c.missing_tools)}")
        if c.missing_words:
            reasons.append(f"does not mention {', '.join(c.missing_words)}")
        if c.forbidden_words:
            reasons.append(f"mentions {', '.join(c.forbidden_words)}")
    if run.judge is not None and not run.judge.correct:
        reasons.append(f"judge: {run.judge.reasoning}")
    return "; ".join(reasons)


def render_markdown(report: AgentEvalReport, judge_cost: float | None) -> str:
    runs = report.runs
    total = len(runs)
    judged = [r for r in runs if r.judge is not None]
    answered = [r for r in runs if r.status == "answered"]
    costs = [r.cost_usd for r in runs if r.cost_usd is not None]
    latencies = [r.latency_ms for r in runs if r.status is not None]
    lines = [
        f"# Agent eval results {report.date}",
        "",
        f"Commit `{report.git_sha}` · agent `{report.chat_model}` · judge "
        f"`{report.judge_model or 'off'}` · guardrail judges {'on' if report.app_judges else 'off'}"
        f" · {report.cases} cases x {report.repeats} repeats = {total} runs",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Runs passing | {report.passed}/{total} ({_pct(report.passed / total)}) |",
        f"| Cases passing every repeat | {report.cases_always_passing()}/{report.cases} |",
    ]
    lines += [
        f"| - {category} | {s.passed}/{s.runs} |" for category, s in report.by_category().items()
    ]
    if judged:
        lines += [
            f"| Judge: correct | {sum(r.judge.correct for r in judged if r.judge)}/{len(judged)} |",
            f"| Judge: grounded in tool results | "
            f"{sum(r.judge.grounded for r in judged if r.judge)}/{len(judged)} |",
        ]
    if answered:
        lines += [
            f"| Tool calls per answered run (mean) | "
            f"{mean([len(r.tools) for r in answered]):.1f} |",
            f"| Made-up citations (dropped by our checks) | "
            f"{sum(r.checks.dropped_citations for r in answered if r.checks)} |",
        ]
    if latencies:
        lines.append(
            f"| Latency p50 / p95 | {percentile(latencies, 50) / 1000:.1f} s / "
            f"{percentile(latencies, 95) / 1000:.1f} s |"
        )
    if costs:
        lines.append(f"| Cost per run, mean / max | {_money(mean(costs))} / {_money(max(costs))} |")
    lines.append(f"| Judge cost, whole eval | {_money(judge_cost)} |")

    lines += ["", "## Runs", "", "| Case | Repeat | Result | Status | Tools | Why it failed |"]
    lines.append("|---|---|---|---|---|---|")
    for r in runs:
        tools = ", ".join(r.tools) or "-"
        result = "pass" if r.passed else "**FAIL**"
        why = _why_failed(r).replace("|", "/") if not r.passed else ""
        lines.append(f"| `{r.id}` | {r.repeat} | {result} | {r.status} | {tools} | {why} |")
    return "\n".join(lines) + "\n"


def run(
    settings: Settings,
    cases: Sequence[AgentCase],
    repeats: int,
    judge_model: str | None,
    app_judges: bool,
) -> tuple[AgentEvalReport, float | None]:
    index = load_index(settings)
    if index is None:
        raise SystemExit(f"no index in {settings.chroma_dir}; run `make ingest` first")
    settings = settings.model_copy(
        update={"input_judge_enabled": app_judges, "output_judge_enabled": app_judges}
    )
    agent = build_agent(settings, index)
    judge_llm = (
        openai_llm(settings.model_copy(update={"chat_model": judge_model})) if judge_model else None
    )
    judge_usage = UsageTracker()
    runs = evaluate(cases, agent, judge_llm, repeats, judge_usage)
    report = AgentEvalReport(
        date=datetime.now(UTC).date().isoformat(),
        git_sha=_git_sha(),
        chat_model=settings.chat_model,
        judge_model=judge_model,
        app_judges=app_judges,
        cases=len(cases),
        repeats=repeats,
        runs=runs,
    )
    return report, judge_usage.summary().cost_usd


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=1, help="runs per case (default 1)")
    parser.add_argument("--limit", type=int, help="only the first N cases (quick check)")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--no-judge", action="store_true", help="code checks only")
    parser.add_argument(
        "--app-judges",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="guardrail input/output judges on, as on Cloud Run (default: on)",
    )
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    cases = load_cases()[: args.limit]
    report, judge_cost = run(
        get_settings(),
        cases,
        max(args.repeats, 1),
        None if args.no_judge else args.judge_model,
        args.app_judges,
    )
    markdown = render_markdown(report, judge_cost)

    args.out.mkdir(parents=True, exist_ok=True)
    name = f"agent-{report.date}"
    (args.out / f"{name}.json").write_text(
        report.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (args.out / f"{name}.md").write_text(markdown, encoding="utf-8", newline="\n")
    print(markdown)
    print(f"written to {args.out}/{name}.json and .md", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
