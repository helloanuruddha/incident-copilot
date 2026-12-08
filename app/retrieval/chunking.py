"""Heading-aware Markdown chunking.

Strategy:
1. Split the document body on `##` headings. Each section becomes one chunk; `###` sub-headings
   stay inside their parent section. Text before the first `##` becomes an "Overview" section.
2. A section shorter than `min_words` (e.g. "Escalation: Identity on-call.") is merged into the
   previous section as a `###` sub-heading (into the next one if it is the first section), so
   search does not return near-empty chunks.
3. If a section is longer than `max_words`, split it on paragraph boundaries into pieces of at
   most `max_words`, repeating about `overlap_words` from the end of the previous piece.
4. Each chunk's `text` (what gets embedded and searched) starts with a short header: the title
   path ("Payments service high latency > Diagnosis") plus service, type and tags. A section like
   "Mitigation" means little on its own; the header says what it is about.

Sizes are counted in words (simple, deterministic, no tokenizer needed); 1 word ≈ 1.3 tokens.
"""

import hashlib
import re
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.retrieval.documents import DocType, Document

_H1 = re.compile(r"^#\s+(.+?)\s*#*\s*$")
_H2 = re.compile(r"^##\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")

OVERVIEW_SECTION = "Overview"


class ChunkingConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_words: int = Field(default=350, ge=20)
    overlap_words: int = Field(default=50, ge=0)
    min_words: int = Field(default=20, ge=0)  # 0 disables merging of tiny sections

    @model_validator(mode="after")
    def _check_sizes(self) -> "ChunkingConfig":
        if self.overlap_words >= self.max_words:
            raise ValueError("overlap_words must be smaller than max_words")
        if self.min_words >= self.max_words:
            raise ValueError("min_words must be smaller than max_words")
        return self


class Chunk(BaseModel):
    """A searchable piece of a document."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    source: str
    title: str
    section: str  # section heading, e.g. "Diagnosis"
    heading_path: str  # e.g. "Payments service high latency > Diagnosis"
    chunk_index: int  # position of this chunk within its document
    part: int  # 1-based piece number when a long section was split, else 1
    service: str
    doc_type: DocType
    tags: tuple[str, ...]
    content: str  # the section text itself
    text: str  # header + content; this is what gets embedded and searched


class _Section(BaseModel):
    heading: str
    content: str


def _split_sections(body: str) -> tuple[str | None, list[_Section]]:
    """Return (H1 title if any, sections split on `##`). Headings inside code fences are ignored."""
    title: str | None = None
    sections: list[_Section] = []
    heading = OVERVIEW_SECTION
    buffer: list[str] = []
    in_fence = False

    def flush() -> None:
        content = "\n".join(buffer).strip()
        if content:
            sections.append(_Section(heading=heading, content=content))
        buffer.clear()

    for line in body.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
            buffer.append(line)
            continue
        if not in_fence:
            if title is None and not sections and not any(b.strip() for b in buffer):
                h1 = _H1.match(line)
                if h1:
                    title = h1.group(1)
                    continue
            h2 = _H2.match(line)
            if h2:
                flush()
                heading = h2.group(1)
                continue
        buffer.append(line)
    flush()
    return title, sections


def _merge_tiny(sections: list[_Section], min_words: int) -> list[_Section]:
    """Merge sections under `min_words` into a neighbour, keeping their heading as `###`."""
    merged: list[_Section] = []
    carry = ""  # tiny leading sections waiting to be prepended to the next one
    for section in sections:
        content = f"{carry}\n\n{section.content}".strip() if carry else section.content
        carry = ""
        if len(content.split()) >= min_words:
            merged.append(_Section(heading=section.heading, content=content))
        elif merged:
            previous = merged[-1]
            merged[-1] = _Section(
                heading=previous.heading,
                content=f"{previous.content}\n\n### {section.heading}\n\n{content}",
            )
        else:
            carry = f"### {section.heading}\n\n{content}"
    if carry:  # every section was tiny: keep what we have as one section
        merged.append(_Section(heading=sections[0].heading, content=carry))
    return merged


def _split_long(content: str, config: ChunkingConfig) -> list[str]:
    """Split text into pieces of at most `max_words`, on paragraph boundaries where possible."""
    if len(content.split()) <= config.max_words:
        return [content]

    # Paragraphs; a paragraph longer than max_words is cut into word windows.
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", content):
        words = paragraph.split()
        if not words:
            continue
        if len(words) <= config.max_words:
            units.append(paragraph.strip())
        else:
            step = config.max_words - config.overlap_words
            for start in range(0, len(words), step):
                units.append(" ".join(words[start : start + config.max_words]))
                if start + config.max_words >= len(words):
                    break

    pieces: list[str] = []
    current: list[str] = []
    for unit in units:
        candidate = [*current, unit]
        if current and _word_count(candidate) > config.max_words:
            pieces.append("\n\n".join(current))
            current = [*_overlap_tail(current, config.overlap_words), unit]
            if _word_count(current) > config.max_words:  # overlap would overflow; drop it
                current = [unit]
        else:
            current = candidate
    if current:
        pieces.append("\n\n".join(current))
    return pieces


def _word_count(units: Iterable[str]) -> int:
    return sum(len(unit.split()) for unit in units)


def _overlap_tail(units: list[str], overlap_words: int) -> list[str]:
    """The last whole paragraphs of `units` whose total size is at most `overlap_words`."""
    tail: list[str] = []
    for unit in reversed(units):
        if _word_count([*tail, unit]) > overlap_words:
            break
        tail.insert(0, unit)
    return tail


def _chunk_id(source: str, doc_id: str, chunk_index: int, part: int, text: str) -> str:
    """Hash of everything stored about a chunk, so ANY change gives a new id.

    Ingest only re-embeds chunks whose id it has not seen. `text` holds the header (title path,
    service, type, tags, incident id) plus the content, so a front-matter-only change (e.g. a
    new `service`) also gives a new id; otherwise Chroma would keep the old metadata.
    """
    key = "\x1f".join([source, doc_id, str(chunk_index), str(part), text])
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _header(document: Document, heading_path: str) -> str:
    meta = f"Service: {document.service} | Type: {document.doc_type}"
    if document.doc_type == "incident":
        # The id (INC-2026-031) is only in the H1, which is not part of any chunk; put it in the
        # header so searching for the id finds the incident itself.
        meta = f"Incident: {document.doc_id} | {meta}"
    if document.tags:
        meta += f" | Tags: {', '.join(document.tags)}"
    return f"{heading_path}\n{meta}"


def chunk_document(document: Document, config: ChunkingConfig | None = None) -> list[Chunk]:
    """Split one document into chunks."""
    config = config or ChunkingConfig()
    _, sections = _split_sections(document.body)
    if config.min_words:
        sections = _merge_tiny(sections, config.min_words)

    chunks: list[Chunk] = []
    for section in sections:
        heading_path = f"{document.title} > {section.heading}"
        for part, content in enumerate(_split_long(section.content, config), start=1):
            chunk_index = len(chunks)
            text = f"{_header(document, heading_path)}\n\n{content}"
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(document.source, document.doc_id, chunk_index, part, text),
                    doc_id=document.doc_id,
                    source=document.source,
                    title=document.title,
                    section=section.heading,
                    heading_path=heading_path,
                    chunk_index=chunk_index,
                    part=part,
                    service=document.service,
                    doc_type=document.doc_type,
                    tags=document.tags,
                    content=content,
                    text=text,
                )
            )
    return chunks


def chunk_documents(
    documents: Iterable[Document], config: ChunkingConfig | None = None
) -> list[Chunk]:
    """Chunk many documents. Raises if two chunks get the same id (would break upserts)."""
    chunks = [chunk for doc in documents for chunk in chunk_document(doc, config)]
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in seen:
            raise ValueError(f"duplicate chunk id {chunk.chunk_id} in {chunk.source}")
        seen.add(chunk.chunk_id)
    return chunks
