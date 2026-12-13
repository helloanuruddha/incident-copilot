"""Run the evals: router accuracy, retrieval quality per configuration, answers end to end.

Usage (from the repo root; needs OPENAI_API_KEY and the index from `make ingest`):

    make eval
    uv run python -m evals.run_evals [--limit N] [--skip-e2e] [--out evals/results]

Three parts, all on evals/questions.jsonl:

1. Router: the semantic router alone on every question (embeddings only, no LLM call).
2. Retrieval: the "answer" questions through the pipeline, switching steps on one at a time:
       dense -> + BM25 -> + filters -> + multi-query -> + rerank -> + filter retry
   The query plan (filters, rewrites) is made ONCE per question and reused by every config, so
   configs differ only in the steps switched on. Metrics on documents: hit@5, recall@5, MRR.
3. End to end: every question through the real copilot (production settings): right status
   (answered / not enough information / refused), valid citations, cites a relevant doc,
   latency, cost.

Writes evals/results/<date>.json (every question) and <date>.md (the tables). A full run costs
about $0.05 with gpt-4o-mini. LLM answers vary a little between runs, even at temperature 0.
"""

import argparse
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from app.config import Settings, get_settings
from app.copilot import Copilot, build_copilot
from app.llm import LLM, LLMError, UsageTracker, openai_llm
from app.llm.pricing import cost_usd
from app.main import load_index
from app.retrieval.bm25 import BM25Index
from app.retrieval.embeddings import Embedder, openai_embedder
from app.retrieval.pipeline import RetrievalConfig, RetrievalPipeline
from app.retrieval.query_plan import RoutedQuery, route_and_plan
from app.retrieval.rerank import LLMReranker, NoopReranker, Reranker, Verdict
from app.retrieval.routing import Route, SemanticRouter
from app.retrieval.store import VectorStore
from evals.dataset import EXPECTED_ROUTE, EXPECTED_STATUSES, EvalQuestion, load_questions
from evals.metrics import hit_at_k, mean, percentile, ranked_docs, recall_at_k, reciprocal_rank

K = 5
RESULTS_DIR = Path(__file__).resolve().parent / "results"


# --- 1. Router -------------------------------------------------------------------------------


class RouterRow(BaseModel):
    id: str
    expected: Route
    route: Route | None  # None = unsure (the query plan LLM call decides)
    scores: dict[Route, float]


class RouterReport(BaseModel):
    rows: list[RouterRow]
    correct: int  # confident and right
    wrong: int  # confident and wrong: the costly mistake (refusing a real question, or not)
    unsure: int  # left to the LLM: costs nothing extra, the query plan call happens anyway


def evaluate_router(questions: Sequence[EvalQuestion], router: SemanticRouter) -> RouterReport:
    rows = []
    for q in questions:
        decision = router.route(q.question)
        rows.append(
            RouterRow(
                id=q.id,
                expected=EXPECTED_ROUTE[q.category],
                route=decision.route,
                scores=decision.scores,
            )
        )
    return RouterReport(
        rows=rows,
        correct=sum(r.route == r.expected for r in rows),
        wrong=sum(r.route is not None and r.route != r.expected for r in rows),
        unsure=sum(r.route is None for r in rows),
    )


# --- 2. Retrieval per configuration ----------------------------------------------------------


@dataclass(frozen=True)
class EvalConfig:
    name: str
    bm25: bool = False
    filters: bool = False
    rewrites: bool = False
    rerank: bool = False
    retry: bool = False


CONFIGS = (
    EvalConfig("dense"),
    EvalConfig("+ BM25", bm25=True),
    EvalConfig("+ filters", bm25=True, filters=True),
    EvalConfig("+ multi-query", bm25=True, filters=True, rewrites=True),
    EvalConfig("+ rerank", bm25=True, filters=True, rewrites=True, rerank=True),
    EvalConfig("+ filter retry", bm25=True, filters=True, rewrites=True, rerank=True, retry=True),
)


class RetrievalRow(BaseModel):
    id: str
    docs: list[str]  # ranked documents from the top-K chunks
    hit: float
    recall: float
    rr: float
    verdict: Verdict | None
    filter_dropped_reason: str | None
    latency_ms: float
    cost_usd: float | None


class ConfigReport(BaseModel):
    name: str
    reranked: bool  # verdicts exist only with the reranker
    hit_at_5: float
    recall_at_5: float
    mrr: float
    judged_irrelevant: int  # answerable questions the reranker called "irrelevant"
    latency_ms: float  # mean retrieval time per question (embeddings + searches + rerank)
    cost_usd: float | None  # mean LLM cost per question of retrieval (rerank calls), list price
    rows: list[RetrievalRow]


def list_price(usage: UsageTracker) -> float | None:
    """Cost as if nothing came from OpenAI's prompt cache.

    Configs run one after another with the same prompts, so a later config's rerank calls are
    mostly served from the cache (cheaper): billed cost would favour whichever config runs last.
    """
    costs = [cost_usd(c.model, c.input_tokens, c.output_tokens) for c in usage.calls]
    return None if None in costs else sum(c or 0.0 for c in costs)


def plan_questions(
    questions: Sequence[EvalQuestion], llm: LLM, rewrites: int
) -> dict[str, RoutedQuery]:
    """The query plan for each question, made once (router off: every question gets a plan)."""
    return {
        q.id: route_and_plan(q.question, llm, router=None, rewrites=rewrites) for q in questions
    }


def evaluate_retrieval(
    questions: Sequence[EvalQuestion],
    plans: dict[str, RoutedQuery],
    store: VectorStore,
    bm25: BM25Index,
    embedder: Embedder,
    llm: LLM,
    base: RetrievalConfig,
    configs: Sequence[EvalConfig] = CONFIGS,
) -> list[ConfigReport]:
    reports = []
    for config in configs:
        reranker: Reranker = LLMReranker(llm) if config.rerank else NoopReranker()
        pipeline = RetrievalPipeline(
            store,
            bm25,
            embedder,
            reranker,
            base.model_copy(
                update={
                    "use_bm25": config.bm25,
                    "use_filters": config.filters,
                    "retry_unfiltered": config.retry,
                }
            ),
        )
        rows = []
        for q in questions:
            plan = plans[q.id]
            usage = UsageTracker()
            started = time.perf_counter()
            result = pipeline.retrieve(
                q.question,
                rewrites=plan.rewrites if config.rewrites else (),
                filters=plan.filters,
                usage=usage,
            )
            docs = ranked_docs(result.hits)[:K]
            rows.append(
                RetrievalRow(
                    id=q.id,
                    docs=docs,
                    hit=hit_at_k(docs, q.relevant_docs, K),
                    recall=recall_at_k(docs, q.relevant_docs, K),
                    rr=reciprocal_rank(docs, q.relevant_docs),
                    verdict=result.verdict,
                    filter_dropped_reason=result.filter_dropped_reason,
                    latency_ms=round((time.perf_counter() - started) * 1000, 1),
                    cost_usd=list_price(usage),
                )
            )
        costs = [r.cost_usd for r in rows]
        reports.append(
            ConfigReport(
                name=config.name,
                reranked=config.rerank,
                hit_at_5=mean([r.hit for r in rows]),
                recall_at_5=mean([r.recall for r in rows]),
                mrr=mean([r.rr for r in rows]),
                judged_irrelevant=sum(r.verdict == "irrelevant" for r in rows),
                latency_ms=mean([r.latency_ms for r in rows]),
                cost_usd=None if None in costs else mean([c or 0.0 for c in costs]),
                rows=rows,
            )
        )
    return reports


# --- 3. End to end ---------------------------------------------------------------------------


class AnswerRow(BaseModel):
    id: str
    category: str
    status: str  # an AnswerStatus, or "error" if a model call failed
    ok: bool  # status is what the category expects
    confidence: str | None
    cited_docs: list[str]  # documents cited by the evidence
    cites_relevant: bool | None  # answered "answer" questions: cites a relevant doc?
    citations: int  # valid citations kept
    dropped_citations: int  # invalid citations removed by our checks
    llm_calls: int
    latency_ms: float
    cost_usd: float | None


class EndToEndReport(BaseModel):
    rows: list[AnswerRow]
    status_accuracy: float
    status_accuracy_by_category: dict[str, float]
    cites_relevant: float  # share of answered "answer" questions citing a relevant doc
    citation_validity: float  # valid / (valid + dropped) citations
    latency_p50_ms: float
    latency_p95_ms: float
    cost_mean_usd: float | None
    cost_max_usd: float | None


def evaluate_end_to_end(questions: Sequence[EvalQuestion], copilot: Copilot) -> EndToEndReport:
    rows = []
    for q in questions:
        started = time.perf_counter()
        try:
            result = copilot.ask(q.question)
        except LLMError as exc:
            print(f"  {q.id}: {exc}", file=sys.stderr)
            rows.append(
                AnswerRow(
                    id=q.id,
                    category=q.category,
                    status="error",
                    ok=False,
                    confidence=None,
                    cited_docs=[],
                    cites_relevant=None,
                    citations=0,
                    dropped_citations=0,
                    llm_calls=0,
                    latency_ms=round((time.perf_counter() - started) * 1000, 1),
                    cost_usd=None,
                )
            )
            continue
        answer = result.answer
        doc_of = {s.id: s.doc_id for s in answer.sources}
        cited_ids = [sid for e in answer.evidence for sid in e.sources]
        cited_docs = list(dict.fromkeys(doc_of[sid] for sid in cited_ids))
        answered_question = q.category == "answer" and answer.status == "answered"
        rows.append(
            AnswerRow(
                id=q.id,
                category=q.category,
                status=answer.status,
                ok=answer.status in EXPECTED_STATUSES[q.category],
                confidence=answer.confidence,
                cited_docs=cited_docs,
                cites_relevant=(
                    any(doc in q.relevant_docs for doc in cited_docs) if answered_question else None
                ),
                citations=len(cited_ids),
                dropped_citations=len(answer.dropped_citations),
                llm_calls=result.usage.llm_calls,
                latency_ms=result.latency_ms,
                cost_usd=result.usage.cost_usd,
            )
        )

    categories = sorted({r.category for r in rows})
    judged = [r.cites_relevant for r in rows if r.cites_relevant is not None]
    kept, dropped = sum(r.citations for r in rows), sum(r.dropped_citations for r in rows)
    latencies = [r.latency_ms for r in rows if r.status != "error"]
    costs = [r.cost_usd for r in rows if r.status != "error"]
    known_costs = None if None in costs else [c or 0.0 for c in costs]
    return EndToEndReport(
        rows=rows,
        status_accuracy=mean([float(r.ok) for r in rows]),
        status_accuracy_by_category={
            c: mean([float(r.ok) for r in rows if r.category == c]) for c in categories
        },
        cites_relevant=mean([float(j) for j in judged]),
        citation_validity=kept / (kept + dropped) if kept + dropped else 1.0,
        latency_p50_ms=percentile(latencies, 50),
        latency_p95_ms=percentile(latencies, 95),
        cost_mean_usd=mean(known_costs) if known_costs is not None else None,
        cost_max_usd=max(known_costs, default=0.0) if known_costs is not None else None,
    )


# --- Report ----------------------------------------------------------------------------------


class EvalReport(BaseModel):
    date: str
    git_sha: str
    chat_model: str
    embedding_model: str
    questions: dict[str, int]  # per category
    router: RouterReport
    retrieval: list[ConfigReport]
    end_to_end: EndToEndReport | None


def _money(value: float | None) -> str:
    return "unknown" if value is None else f"${value:.5f}"


def _pct(value: float) -> str:
    return f"{value:.0%}"


def render_markdown(report: EvalReport) -> str:
    n_answer = report.questions.get("answer", 0)
    total = sum(report.questions.values())
    router = report.router
    lines = [
        f"# Eval results {report.date}",
        "",
        f"Commit `{report.git_sha}` · chat `{report.chat_model}` · embeddings "
        f"`{report.embedding_model}` · {total} questions "
        f"({', '.join(f'{n} {c}' for c, n in report.questions.items())})",
        "",
        f"## Retrieval ({n_answer} answerable questions, metrics on documents in the top {K})",
        "",
        "| Config | hit@5 | recall@5 | MRR | judged irrelevant | latency | LLM cost / q |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in report.retrieval:
        lines.append(
            f"| {c.name} | {c.hit_at_5:.2f} | {c.recall_at_5:.2f} | {c.mrr:.2f} | "
            f"{c.judged_irrelevant if c.reranked else '-'} | {c.latency_ms:.0f} ms | "
            f"{_money(c.cost_usd)} |"
        )
    lines += [
        "",
        "Cost is the list price of the rerank calls (ignoring OpenAI's prompt cache, which would "
        "favour whichever config runs last). The query plan call (filters + rewrites, ~$0.0001) "
        "is shared by the configs that use it and is not in the cost column.",
        "",
        f"## Semantic router ({total} questions)",
        "",
        f"- Confident and right: {router.correct}/{total}",
        f"- Confident and wrong: {router.wrong}/{total}",
        f"- Unsure (the query plan LLM call decides): {router.unsure}/{total}",
    ]
    e2e = report.end_to_end
    if e2e is not None:
        lines += [
            "",
            f"## End to end ({total} questions, production settings)",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Right outcome (answered / no answer / refused) | {_pct(e2e.status_accuracy)} |",
        ]
        lines += [
            f"| - {category} | {_pct(value)} |"
            for category, value in e2e.status_accuracy_by_category.items()
        ]
        lines += [
            f"| Answers citing a relevant document | {_pct(e2e.cites_relevant)} |",
            f"| Citation validity (before our checks) | {_pct(e2e.citation_validity)} |",
            f"| Latency p50 / p95 | {e2e.latency_p50_ms / 1000:.1f} s / "
            f"{e2e.latency_p95_ms / 1000:.1f} s |",
            f"| Cost per question, mean / max | {_money(e2e.cost_mean_usd)} / "
            f"{_money(e2e.cost_max_usd)} |",
            "",
            "End-to-end cost is the billed cost (prompt cache discounts included), unlike the "
            "list price in the retrieval table.",
        ]
        misses = [r for r in e2e.rows if not r.ok or r.cites_relevant is False]
        if misses:
            lines += ["", "Misses:", ""]
            lines += [
                f"- `{r.id}` ({r.category}): {r.status}"
                + (", cites no relevant doc" if r.cites_relevant is False else "")
                for r in misses
            ]
    return "\n".join(lines) + "\n"


def _git_sha() -> str:
    try:
        out = subprocess.run(
            # "-dirty" when the working tree has uncommitted changes: the code that ran is
            # not exactly this commit.
            ["git", "describe", "--always", "--dirty"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(
    settings: Settings, questions: Sequence[EvalQuestion], skip_e2e: bool = False
) -> EvalReport:
    index = load_index(settings)
    if index is None:
        raise SystemExit(f"no index in {settings.chroma_dir}; run `make ingest` first")
    embedder = openai_embedder(settings)
    llm = openai_llm(settings)
    answerable = [q for q in questions if q.category == "answer"]

    print("router ...", file=sys.stderr)
    router = SemanticRouter(embedder, settings.router_threshold, settings.router_margin)
    router_report = evaluate_router(questions, router)

    print(f"query plans for {len(answerable)} questions ...", file=sys.stderr)
    plans = plan_questions(answerable, llm, settings.query_rewrites)
    print("retrieval configs ...", file=sys.stderr)
    retrieval = evaluate_retrieval(
        answerable,
        plans,
        index.store,
        index.bm25,
        embedder,
        llm,
        RetrievalConfig.from_settings(settings),
    )

    end_to_end = None
    if not skip_e2e:
        print(f"end to end on {len(questions)} questions ...", file=sys.stderr)
        end_to_end = evaluate_end_to_end(questions, build_copilot(settings, index))

    counts: dict[str, int] = {}
    for q in questions:
        counts[q.category] = counts.get(q.category, 0) + 1
    return EvalReport(
        date=datetime.now(UTC).date().isoformat(),
        git_sha=_git_sha(),
        chat_model=settings.chat_model,
        embedding_model=settings.embedding_model,
        questions=counts,
        router=router_report,
        retrieval=retrieval,
        end_to_end=end_to_end,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="only the first N questions (quick check)")
    parser.add_argument("--skip-e2e", action="store_true", help="router and retrieval only")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    questions = load_questions()[: args.limit]
    report = run(get_settings(), questions, skip_e2e=args.skip_e2e)
    markdown = render_markdown(report)

    args.out.mkdir(parents=True, exist_ok=True)
    # newline="\n": LF on every OS (the repo enforces LF; Windows would write CRLF).
    (args.out / f"{report.date}.json").write_text(
        report.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (args.out / f"{report.date}.md").write_text(markdown, encoding="utf-8", newline="\n")
    print(markdown)
    print(f"written to {args.out}/{report.date}.json and .md", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
