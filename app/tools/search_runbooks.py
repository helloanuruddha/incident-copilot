"""search_runbooks: the Phase 2 retrieval pipeline as a tool (runbooks and past incidents).

The agent writes the search query itself (e.g. "redis OOM command not allowed cart-cache"), so
there is no query plan here: the optional `service` becomes the metadata filter (that service
plus the cross-service runbooks). The pipeline still does hybrid search, fusion, rerank and the
unfiltered retry.
"""

from pydantic import Field

from app.retrieval.documents import DocType
from app.retrieval.pipeline import RetrievalPipeline
from app.retrieval.query_plan import Service
from app.retrieval.rerank import Verdict
from app.retrieval.store import MetadataFilter
from app.tools.base import Tool, ToolInput, ToolOutput

MAX_WORDS = 150  # per passage: enough to decide, small enough for several passages


class SearchRunbooksInput(ToolInput):
    query: str = Field(
        min_length=3,
        max_length=300,
        description="What to look for: symptoms, error names, metric names or an incident id.",
    )
    service: Service | None = Field(
        default=None, description="Prefer documents about this service (plus general runbooks)."
    )
    doc_type: DocType | None = Field(
        default=None, description="'runbook' (how to fix) or 'incident' (what happened before)."
    )


class Passage(ToolOutput):
    doc_id: str  # runbook file name or incident id
    chunk_id: str
    path: str  # e.g. "runbooks/checkout-5xx-errors.md"
    title: str
    doc_type: DocType
    service: str
    section: str
    text: str  # the section text, cut to MAX_WORDS words


class SearchRunbooksOutput(ToolOutput):
    passages: list[Passage]  # best first
    verdict: Verdict | None  # the reranker's view of the passages (None: not judged)

    def summary(self) -> str:
        found = "; ".join(f"{p.doc_id} > {p.section}" for p in self.passages) or "nothing"
        return found + (f" (verdict: {self.verdict})" if self.verdict else "")


def _cut(text: str, max_words: int) -> str:
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words]) + " ..."


class SearchRunbooksTool(Tool[SearchRunbooksInput, SearchRunbooksOutput]):
    name = "search_runbooks"
    description = (
        "Search the runbooks (how to diagnose and fix) and past incident notes (what happened "
        "before and how it was fixed). Returns the best matching sections and a verdict on "
        "whether they are relevant."
    )
    input_model = SearchRunbooksInput

    def __init__(self, pipeline: RetrievalPipeline) -> None:
        self._pipeline = pipeline

    def run(self, args: SearchRunbooksInput) -> SearchRunbooksOutput:
        filters = None
        if args.service is not None or args.doc_type is not None:
            filters = MetadataFilter(
                services=(args.service, "all") if args.service else None,
                doc_types=(args.doc_type,) if args.doc_type else None,
            )
        result = self._pipeline.retrieve(args.query, filters=filters)
        return SearchRunbooksOutput(
            passages=[
                Passage(
                    doc_id=hit.chunk.doc_id,
                    chunk_id=hit.chunk.chunk_id,
                    path=hit.chunk.source,
                    title=hit.chunk.title,
                    doc_type=hit.chunk.doc_type,
                    service=hit.chunk.service,
                    section=hit.chunk.section,
                    text=_cut(hit.chunk.content, MAX_WORDS),
                )
                for hit in result.hits
            ],
            verdict=result.verdict,
        )
