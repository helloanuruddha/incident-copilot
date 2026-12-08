import itertools
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.retrieval.chunking import ChunkingConfig, chunk_document, chunk_documents
from app.retrieval.documents import Document, load_documents

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
NO_MERGE = ChunkingConfig(min_words=0)  # structural tests use tiny sections on purpose


def make_doc(body: str, source: str = "runbooks/test.md") -> Document:
    return Document(
        doc_id="test",
        source=source,
        title="Payments latency",
        service="payments",
        doc_type="runbook",
        tags=("latency", "database"),
        body=body,
    )


BODY = """# Payments latency

Short intro.

## Diagnosis

Check the pool.

### Sub step

Look at db_ms.

## Mitigation

Roll back.
"""


def test_splits_on_h2_and_keeps_h3_inside_section() -> None:
    chunks = chunk_document(make_doc(BODY), NO_MERGE)

    assert [c.section for c in chunks] == ["Overview", "Diagnosis", "Mitigation"]
    diagnosis = chunks[1]
    assert "### Sub step" in diagnosis.content
    assert "Look at db_ms." in diagnosis.content
    assert [c.chunk_index for c in chunks] == [0, 1, 2]


def test_h1_title_is_not_part_of_any_chunk_content() -> None:
    chunks = chunk_document(make_doc(BODY), NO_MERGE)
    assert all("# Payments latency" not in c.content for c in chunks)
    assert chunks[0].content == "Short intro."


def test_chunk_text_has_heading_path_and_metadata_header() -> None:
    chunk = chunk_document(make_doc(BODY), NO_MERGE)[1]

    assert chunk.heading_path == "Payments latency > Diagnosis"
    assert chunk.text.startswith(
        "Payments latency > Diagnosis\n"
        "Service: payments | Type: runbook | Tags: latency, database\n\n"
    )
    assert chunk.text.endswith(chunk.content)


def test_incident_chunks_carry_the_incident_id_in_the_header() -> None:
    incident = make_doc(BODY).model_copy(update={"doc_id": "INC-2026-031", "doc_type": "incident"})
    chunk = chunk_document(incident, NO_MERGE)[1]
    assert chunk.text.startswith(
        "Payments latency > Diagnosis\nIncident: INC-2026-031 | Service: payments | Type: incident"
    )


def test_headings_inside_code_fences_do_not_split() -> None:
    body = "## Steps\n\n```bash\n## not a heading\necho hi\n```\n\nDone.\n"
    chunks = chunk_document(make_doc(body), NO_MERGE)

    assert len(chunks) == 1
    assert "## not a heading" in chunks[0].content


def test_empty_sections_are_skipped() -> None:
    chunks = chunk_document(make_doc("## Empty\n\n## Full\n\nText.\n"), NO_MERGE)
    assert [c.section for c in chunks] == ["Full"]


def words(n: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_tiny_section_is_merged_into_previous_as_subheading() -> None:
    body = f"## Diagnosis\n\n{words(30)}\n\n## Escalation\n\nIdentity on-call.\n"
    chunks = chunk_document(make_doc(body), ChunkingConfig(min_words=20))

    assert [c.section for c in chunks] == ["Diagnosis"]
    assert chunks[0].content.endswith("### Escalation\n\nIdentity on-call.")


def test_tiny_first_section_is_merged_into_next() -> None:
    body = f"Short intro.\n\n## Diagnosis\n\n{words(30)}\n"
    chunks = chunk_document(make_doc(body), ChunkingConfig(min_words=20))

    assert [c.section for c in chunks] == ["Diagnosis"]
    assert chunks[0].content.startswith("### Overview\n\nShort intro.\n\n")


def test_consecutive_tiny_sections_all_merge_and_nothing_is_lost() -> None:
    body = f"## A\n\n{words(25)}\n\n## B\n\nbee.\n\n## C\n\nsee.\n\n## D\n\n{words(25, 'd')}\n"
    chunks = chunk_document(make_doc(body), ChunkingConfig(min_words=20))

    assert [c.section for c in chunks] == ["A", "D"]
    assert "### B\n\nbee." in chunks[0].content
    assert "### C\n\nsee." in chunks[0].content


def test_document_with_only_tiny_sections_keeps_one_chunk() -> None:
    chunks = chunk_document(make_doc("## A\n\naa.\n\n## B\n\nbb.\n"), ChunkingConfig(min_words=20))

    assert len(chunks) == 1
    assert chunks[0].section == "A"
    assert "aa." in chunks[0].content
    assert "bb." in chunks[0].content


def test_long_section_is_split_with_overlap_and_size_limit() -> None:
    paragraphs = [" ".join(f"p{i}w{j}" for j in range(15)) for i in range(10)]  # 10 x 15 words
    body = "## Long\n\n" + "\n\n".join(paragraphs)
    config = ChunkingConfig(max_words=40, overlap_words=15)

    chunks = chunk_document(make_doc(body), config)

    assert len(chunks) > 1
    assert all(len(c.content.split()) <= 40 for c in chunks)
    assert [c.part for c in chunks] == list(range(1, len(chunks) + 1))
    # Each piece (after the first) starts with the last paragraph of the previous piece.
    for prev, cur in itertools.pairwise(chunks):
        assert cur.content.split("\n\n")[0] == prev.content.split("\n\n")[-1]
    # Nothing is lost.
    all_text = "\n\n".join(c.content for c in chunks)
    assert all(p in all_text for p in paragraphs)


def test_very_long_paragraph_is_cut_into_word_windows() -> None:
    words = [f"w{i}" for i in range(100)]
    body = "## One\n\n" + " ".join(words)
    chunks = chunk_document(make_doc(body), ChunkingConfig(max_words=30, overlap_words=5))

    assert all(len(c.content.split()) <= 30 for c in chunks)
    covered = {w for c in chunks for w in c.content.split()}
    assert covered == set(words)


def test_chunk_ids_are_stable_and_change_with_content() -> None:
    first = chunk_document(make_doc(BODY), NO_MERGE)
    again = chunk_document(make_doc(BODY), NO_MERGE)
    changed = chunk_document(make_doc(BODY.replace("Roll back.", "Roll back now.")), NO_MERGE)

    assert [c.chunk_id for c in first] == [c.chunk_id for c in again]
    assert first[0].chunk_id == changed[0].chunk_id  # unchanged section keeps its id
    assert first[2].chunk_id != changed[2].chunk_id  # edited section gets a new id


@pytest.mark.parametrize(
    "update",
    [{"service": "checkout"}, {"tags": ("other",)}, {"doc_type": "incident"}, {"title": "New"}],
)
def test_chunk_ids_change_with_metadata(update: dict[str, object]) -> None:
    # Same body, different front matter: every chunk must get a new id, or ingest would keep
    # the old metadata in Chroma.
    before = chunk_document(make_doc(BODY), NO_MERGE)
    after = chunk_document(make_doc(BODY).model_copy(update=update), NO_MERGE)
    assert not {c.chunk_id for c in before} & {c.chunk_id for c in after}


def test_chunk_ids_change_when_position_changes() -> None:
    before = chunk_document(make_doc(BODY), NO_MERGE)
    # A section added at the end leaves the earlier chunks (and their ids) alone ...
    appended = chunk_document(make_doc(BODY + "\n## Extra\n\nA new last section.\n"), NO_MERGE)
    assert [c.chunk_id for c in appended[: len(before)]] == [c.chunk_id for c in before]

    # ... but one inserted before them shifts their chunk_index, so their ids change.
    body = BODY.replace("## ", "## New\n\nInserted.\n\n## ", 1)
    same_content = {c.content: c for c in chunk_document(make_doc(body), NO_MERGE)}
    moved = [c for c in before[1:] if c.content in same_content]
    assert moved  # these sections are unchanged but now sit one position later
    assert all(same_content[c.content].chunk_index == c.chunk_index + 1 for c in moved)
    assert all(same_content[c.content].chunk_id != c.chunk_id for c in moved)


def test_config_rejects_overlap_not_smaller_than_max() -> None:
    with pytest.raises(ValidationError, match="overlap_words must be smaller"):
        ChunkingConfig(max_words=50, overlap_words=50)


def test_config_rejects_min_not_smaller_than_max() -> None:
    with pytest.raises(ValidationError, match="min_words must be smaller"):
        ChunkingConfig(max_words=50, overlap_words=10, min_words=50)


def test_sample_data_chunks() -> None:
    chunks = chunk_documents(load_documents(DATA_DIR))

    assert 40 <= len(chunks) <= 150
    assert all(len(c.content.split()) >= ChunkingConfig().min_words for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert all(c.content.strip() for c in chunks)
    assert all(len(c.content.split()) <= ChunkingConfig().max_words for c in chunks)
    by_doc = {c.doc_id for c in chunks}
    assert "INC-2026-031" in by_doc
    assert "payments-high-latency" in by_doc
