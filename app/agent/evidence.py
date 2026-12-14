"""Turn the agent's tool calls into citable evidence for the answer step.

    telemetry results (search_logs, get_error_rate, get_recent_deploys)  -> [T1], [T2], ...
        the id of the tool call itself; the answer prompt shows its JSON result
    search_runbooks passages, from every call, grouped by document        -> [S1], [S2], ...
        `Source`s like Phase 2's, so the API returns them the same way

Failed calls are not evidence, nor are searches the reranker judged "irrelevant". A document
found by several searches becomes one source.
"""

import json
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from app.answer.context import Source
from app.tools.base import ToolCallRecord
from app.tools.search_runbooks import SearchRunbooksOutput

MAX_SOURCES = 6


class CollectedEvidence(BaseModel):
    model_config = ConfigDict(frozen=True)

    tool_results: list[str]  # "[T1] get_error_rate(...)\n{json}" blocks for the prompt
    tool_ids: list[str]  # the T ids above: citable
    sources: list[Source]  # S1, S2, ...: citable, returned to the client

    @property
    def empty(self) -> bool:
        return not self.tool_results and not self.sources


def cut(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[:max_chars] + " ... [cut]"


def call_label(record: ToolCallRecord) -> str:
    args = ", ".join(f"{k}={json.dumps(v)}" for k, v in record.args.items())
    return f"{record.name}({args})"


def collect_evidence(records: Sequence[ToolCallRecord], max_chars: int) -> CollectedEvidence:
    tool_results: list[str] = []
    tool_ids: list[str] = []
    passages_by_doc: dict[str, list[tuple[str, str, str]]] = {}  # doc -> (chunk, section, text)
    docs: dict[str, Source] = {}

    for record in records:
        if not record.ok or record.output is None:
            continue
        if isinstance(record.output, SearchRunbooksOutput):
            if record.output.verdict == "irrelevant":  # the reranker found nothing useful
                continue
            for p in record.output.passages:
                if p.doc_id not in docs:
                    if len(docs) == MAX_SOURCES:
                        continue
                    docs[p.doc_id] = Source(
                        id=f"S{len(docs) + 1}",
                        doc_id=p.doc_id,
                        title=p.title,
                        doc_type=p.doc_type,
                        service=p.service,
                        path=p.path,
                        rank=len(docs) + 1,
                        sections=[],
                        chunk_ids=[],
                        hit_chunk_ids=[],
                        text="",
                    )
                    passages_by_doc[p.doc_id] = []
                seen = {chunk_id for chunk_id, _, _ in passages_by_doc[p.doc_id]}
                if p.chunk_id not in seen:
                    passages_by_doc[p.doc_id].append((p.chunk_id, p.section, p.text))
            continue
        tool_ids.append(record.id)
        output = cut(record.output.model_dump_json(), max_chars)
        tool_results.append(f"[{record.id}] {call_label(record)}\n{output}")

    sources = []
    for doc_id, source in docs.items():
        parts = passages_by_doc[doc_id]
        sections = list(dict.fromkeys(section for _, section, _ in parts))
        chunk_ids = [chunk_id for chunk_id, _, _ in parts]
        text = "\n\n".join(f"## {section}\n{body}" for _, section, body in parts)
        sources.append(
            source.model_copy(
                update={
                    "sections": sections,
                    "chunk_ids": chunk_ids,
                    "hit_chunk_ids": chunk_ids,
                    "text": text,
                }
            )
        )
    return CollectedEvidence(tool_results=tool_results, tool_ids=tool_ids, sources=sources)


def format_documents(sources: Sequence[Source]) -> str:
    return "\n\n".join(
        f"[{s.id}] {s.title} ({s.doc_type}, service: {s.service})\n{s.text}" for s in sources
    )
