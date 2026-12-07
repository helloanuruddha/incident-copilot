"""Load knowledge-base documents (runbooks, incident notes) from Markdown with YAML front matter.

Example file:

    ---
    title: Payments service high latency
    service: payments
    type: runbook
    tags: [latency, database]
    ---

    # Payments service high latency
    ...
"""

from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

DocType = Literal["runbook", "incident"]

FRONT_MATTER_DELIMITER = "---"


class DocumentError(ValueError):
    """A document could not be parsed or has invalid front matter."""


def _scalar_to_str(value: object) -> object:
    """YAML turns `true` into bool and `401` into int; give them back as text."""
    if isinstance(value, bool):  # check bool first: bool is a subclass of int
        return str(value).lower()
    if isinstance(value, int | float):
        return str(value)
    return value


class FrontMatter(BaseModel):
    """Validated front matter. Unknown keys are kept in `extra`."""

    model_config = ConfigDict(extra="allow")

    title: str = Field(min_length=1)
    service: str = Field(min_length=1)
    type: DocType
    tags: list[str] = Field(default_factory=list)
    id: str | None = None
    date: str | None = None
    severity: str | None = None

    @field_validator("date", mode="before")
    @classmethod
    def _date_to_str(cls, value: object) -> object:
        # YAML parses `2026-08-14` as a date; keep it as an ISO string.
        return value.isoformat() if isinstance(value, date) else value

    @field_validator("tags", mode="before")
    @classmethod
    def _scalar_tags_to_str(cls, value: object) -> object:
        # YAML parses tags like `401` or `true` as int/bool; tags are always text.
        if isinstance(value, list):
            return [_scalar_to_str(v) for v in value]
        return value

    @field_validator("service")
    @classmethod
    def _lower_service(cls, value: str) -> str:
        return value.strip().lower()


class Document(BaseModel):
    """One knowledge-base document."""

    model_config = ConfigDict(frozen=True)

    doc_id: str  # incident id (e.g. INC-2026-031) or the file name without extension
    source: str  # path relative to the data root, with forward slashes
    title: str
    service: str  # a service name, or "all" for cross-service runbooks
    doc_type: DocType
    tags: tuple[str, ...] = ()
    date: str | None = None
    severity: str | None = None
    body: str  # Markdown without the front matter


def split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Split a Markdown string into (front matter dict, body)."""
    lines = text.lstrip("﻿").splitlines()
    if not lines or lines[0].strip() != FRONT_MATTER_DELIMITER:
        raise DocumentError("missing front matter (file must start with '---')")
    try:
        end = next(
            i for i, line in enumerate(lines[1:], start=1) if line.strip() == FRONT_MATTER_DELIMITER
        )
    except StopIteration:
        raise DocumentError("front matter is not closed with '---'") from None

    try:
        meta = yaml.safe_load("\n".join(lines[1:end])) or {}
    except yaml.YAMLError as exc:
        raise DocumentError(f"invalid YAML in front matter: {exc}") from exc
    if not isinstance(meta, dict):
        raise DocumentError("front matter must be a YAML mapping")

    body = "\n".join(lines[end + 1 :]).strip() + "\n"
    return meta, body


def parse_document(text: str, source: str) -> Document:
    """Parse one Markdown document. `source` is its path relative to the data root."""
    try:
        meta, body = split_front_matter(text)
        front = FrontMatter.model_validate(meta)
    except (DocumentError, ValidationError) as exc:
        raise DocumentError(f"{source}: {exc}") from exc

    return Document(
        doc_id=front.id or Path(source).stem,
        source=source,
        title=front.title,
        service=front.service,
        doc_type=front.type,
        tags=tuple(tag.strip().lower() for tag in front.tags),
        date=front.date,
        severity=front.severity,
        body=body,
    )


def load_documents(
    root: Path, subdirs: tuple[str, ...] = ("runbooks", "incidents")
) -> list[Document]:
    """Load every `*.md` file under `root/<subdir>/`, sorted by path for stable output."""
    documents: list[Document] = []
    for subdir in subdirs:
        folder = root / subdir
        if not folder.is_dir():
            raise DocumentError(f"folder not found: {folder}")
        for path in sorted(folder.glob("*.md")):
            source = path.relative_to(root).as_posix()
            documents.append(parse_document(path.read_text(encoding="utf-8"), source))

    ids = [doc.doc_id for doc in documents]
    duplicates = sorted({doc_id for doc_id in ids if ids.count(doc_id) > 1})
    if duplicates:
        raise DocumentError(f"duplicate document ids: {', '.join(duplicates)}")
    return documents
