from pathlib import Path

import pytest

from app.retrieval.documents import DocumentError, load_documents, parse_document

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

RUNBOOK = """---
title: Payments service high latency
service: Payments
type: runbook
tags: [Latency, database]
---

# Payments service high latency

## Diagnosis

Check the pool.
"""

INCIDENT = """---
id: INC-2026-031
title: Payments latency after pool regression
service: payments
type: incident
date: 2026-08-14
severity: SEV2
---

Body.
"""


def test_parse_runbook_uses_file_stem_as_id_and_normalises_fields() -> None:
    doc = parse_document(RUNBOOK, "runbooks/payments-high-latency.md")

    assert doc.doc_id == "payments-high-latency"
    assert doc.title == "Payments service high latency"
    assert doc.service == "payments"
    assert doc.doc_type == "runbook"
    assert doc.tags == ("latency", "database")
    assert doc.body.startswith("# Payments service high latency")
    assert "---" not in doc.body


def test_parse_incident_uses_front_matter_id_and_keeps_date_as_string() -> None:
    doc = parse_document(INCIDENT, "incidents/INC-2026-031-whatever.md")

    assert doc.doc_id == "INC-2026-031"
    assert doc.date == "2026-08-14"
    assert doc.severity == "SEV2"
    assert doc.tags == ()


def test_parse_turns_numeric_and_boolean_tags_into_text() -> None:
    text = RUNBOOK.replace("tags: [Latency, database]", "tags: [jwt, 401, 1.5, true]")
    doc = parse_document(text, "runbooks/x.md")
    assert doc.tags == ("jwt", "401", "1.5", "true")


def test_parse_ignores_utf8_bom() -> None:
    doc = parse_document("﻿" + RUNBOOK, "runbooks/x.md")
    assert doc.title == "Payments service high latency"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("# No front matter\n", "missing front matter"),
        ("---\ntitle: x\n", "not closed"),
        ("---\n- a\n- b\n---\nbody\n", "must be a YAML mapping"),
        ("---\ntitle: [unclosed\n---\nbody\n", "invalid YAML"),
        ("---\ntitle: x\nservice: payments\ntype: wiki\n---\nbody\n", "type"),
        ("---\nservice: payments\ntype: runbook\n---\nbody\n", "title"),
    ],
)
def test_parse_rejects_bad_documents(text: str, message: str) -> None:
    with pytest.raises(DocumentError, match=message) as exc_info:
        parse_document(text, "runbooks/bad.md")
    assert "runbooks/bad.md" in str(exc_info.value)


def test_load_documents_rejects_duplicate_ids(tmp_path: Path) -> None:
    (tmp_path / "runbooks").mkdir()
    (tmp_path / "incidents").mkdir()
    (tmp_path / "incidents" / "a.md").write_text(INCIDENT, encoding="utf-8")
    (tmp_path / "incidents" / "b.md").write_text(INCIDENT, encoding="utf-8")

    with pytest.raises(DocumentError, match="duplicate document ids: INC-2026-031"):
        load_documents(tmp_path)


def test_load_documents_requires_folders(tmp_path: Path) -> None:
    with pytest.raises(DocumentError, match="folder not found"):
        load_documents(tmp_path)


def test_sample_data_loads() -> None:
    docs = load_documents(DATA_DIR)

    assert len(docs) == 14
    assert sum(d.doc_type == "runbook" for d in docs) == 9
    assert sum(d.doc_type == "incident" for d in docs) == 5
    services = {d.service for d in docs}
    assert services == {"payments", "checkout", "auth", "notifications", "all"}
    assert all(d.doc_id.startswith("INC-") for d in docs if d.doc_type == "incident")
