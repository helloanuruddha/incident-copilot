"""The agent's tools, on the committed fake telemetry and the fake-embedder knowledge base."""

from datetime import UTC, datetime, timedelta

import pytest

from app.retrieval.pipeline import RetrievalPipeline
from app.retrieval.rerank import NoopReranker
from app.tools import FileTelemetrySource, ToolError, build_tools
from app.tools.base import Window
from app.tools.get_error_rate import GetErrorRateInput, GetErrorRateTool
from app.tools.get_recent_deploys import GetRecentDeploysInput, GetRecentDeploysTool
from app.tools.search_logs import MAX_GROUPS, SearchLogsInput, SearchLogsTool
from app.tools.search_runbooks import MAX_WORDS, SearchRunbooksInput, SearchRunbooksTool
from tests.conftest import DATA_DIR, KnowledgeBase


@pytest.fixture(scope="module")
def source() -> FileTelemetrySource:
    return FileTelemetrySource.from_folder(DATA_DIR / "fake_telemetry")


@pytest.fixture
def pipeline(knowledge_base: KnowledgeBase) -> RetrievalPipeline:
    return RetrievalPipeline(
        knowledge_base.store, knowledge_base.bm25, knowledge_base.embedder, NoopReranker()
    )


# --- base ------------------------------------------------------------------------------------


def test_window_last() -> None:
    now = datetime(2026, 12, 12, 15, 0, tzinfo=UTC)
    window = Window.last(now, 30)
    assert (window.start, window.end) == (now - timedelta(minutes=30), now)


def test_invoke_turns_bad_arguments_into_a_tool_error(source: FileTelemetrySource) -> None:
    tool = SearchLogsTool(source)
    with pytest.raises(ToolError, match="service"):
        tool.invoke({"service": "search"})  # not a known service
    with pytest.raises(ToolError, match="since_minutes"):
        tool.invoke({"since_minutes": 10_000})
    with pytest.raises(ToolError, match="rm_rf"):
        tool.invoke({"rm_rf": True})  # unknown arguments are rejected, not ignored


def test_build_tools_has_the_four_tools(
    source: FileTelemetrySource, pipeline: RetrievalPipeline
) -> None:
    tools = build_tools(source, pipeline)
    assert [t.name for t in tools] == [
        "search_logs",
        "get_error_rate",
        "get_recent_deploys",
        "search_runbooks",
    ]
    for tool in tools:
        assert tool.description
        schema = tool.input_model.model_json_schema()
        assert schema["additionalProperties"] is False  # strict arguments for the model


# --- search_logs -----------------------------------------------------------------------------


def test_search_logs_finds_the_oom_errors_grouped(source: FileTelemetrySource) -> None:
    out = SearchLogsTool(source).invoke({"service": "checkout", "query": "oom"})

    assert out.window.end == source.now()
    assert out.matches > 100
    top = out.groups[0]
    assert top.level == "ERROR" and "OOM command not allowed" in top.message
    assert top.count == out.matches  # every OOM line is one group
    assert top.example_fields["upstream"] == "cart-cache"
    assert top.first_ts < top.last_ts
    assert len(out.latest) == 10
    assert [e.ts for e in out.latest] == sorted((e.ts for e in out.latest), reverse=True)


def test_search_logs_matches_field_values(source: FileTelemetrySource) -> None:
    out = SearchLogsTool(source).run(
        SearchLogsInput(query="upstream=cart-cache", min_level="WARNING", since_minutes=120)
    )
    messages = {g.message for g in out.groups}
    assert "cart-cache memory high" in messages
    assert any("OOM" in m for m in messages)


def test_search_logs_min_level_and_window(source: FileTelemetrySource) -> None:
    tool = SearchLogsTool(source)
    errors = tool.run(SearchLogsInput(min_level="ERROR", since_minutes=360))
    assert errors.matches > 0 and all(g.level == "ERROR" for g in errors.groups)
    early = tool.run(SearchLogsInput(service="checkout", min_level="ERROR", since_minutes=30))
    assert early.matches > 0  # the incident is in the last 30 minutes
    everything = tool.run(SearchLogsInput(min_level="INFO", since_minutes=360, limit=50))
    assert len(everything.groups) <= MAX_GROUPS and len(everything.latest) == 50


def test_search_logs_finds_the_bad_deploy_startup_line(source: FileTelemetrySource) -> None:
    out = SearchLogsTool(source).run(
        SearchLogsInput(service="checkout", min_level="INFO", query="startup")
    )
    assert out.matches == 1
    assert out.latest[0].fields["cart_cache_mode"] == "full_cart"


# --- get_error_rate --------------------------------------------------------------------------


def test_error_rate_shows_checkout_far_above_baseline(source: FileTelemetrySource) -> None:
    out = GetErrorRateTool(source).invoke({"service": "checkout"})

    assert out.baseline_error_rate is not None and out.baseline_error_rate < 0.01
    assert out.current_error_rate is not None and out.current_error_rate > 0.05
    assert out.max_error_rate is not None and out.max_error_rate > 0.1
    assert out.current_p99_latency_ms is not None and out.baseline_p99_latency_ms is not None
    assert out.current_p99_latency_ms > out.baseline_p99_latency_ms
    assert len(out.series) == 12  # 60 minutes in 5-minute buckets
    assert out.series[0].ts == out.window.start
    ratios = [b.extra["cart_cache_memory_used_ratio"] for b in out.series]
    assert ratios[0] < 0.6 and ratios[-1] > 0.95


def test_error_rate_payments_is_normal(source: FileTelemetrySource) -> None:
    out = GetErrorRateTool(source).run(
        GetErrorRateInput(service="payments", since_minutes=120, bucket_minutes=30)
    )
    assert len(out.series) == 4
    assert out.max_error_rate is not None and out.max_error_rate < 0.02
    assert "payments_db_pool_in_use" in out.series[0].extra


def test_error_rate_needs_a_service(source: FileTelemetrySource) -> None:
    with pytest.raises(ToolError, match="service"):
        GetErrorRateTool(source).invoke({})


# --- get_recent_deploys ----------------------------------------------------------------------


def test_recent_deploys_newest_first_with_minutes_ago(source: FileTelemetrySource) -> None:
    out = GetRecentDeploysTool(source).invoke({})  # default: last 2 hours, all services

    assert [(d.service, d.version, d.minutes_ago) for d in out.deploys] == [
        ("checkout", "v3.8.0", 50),
        ("payments", "v2.15.1", 80),
    ]
    assert out.deploys[0].previous_version == "v3.7.2"


def test_recent_deploys_by_service_and_range(source: FileTelemetrySource) -> None:
    tool = GetRecentDeploysTool(source)
    auth = tool.run(GetRecentDeploysInput(service="auth", since_minutes=2880))
    assert auth.deploys and all(d.service == "auth" for d in auth.deploys)
    assert tool.run(GetRecentDeploysInput(service="auth", since_minutes=60)).deploys == []


# --- search_runbooks -------------------------------------------------------------------------


def test_search_runbooks_finds_the_checkout_runbook(pipeline: RetrievalPipeline) -> None:
    out = SearchRunbooksTool(pipeline).invoke(
        {"query": "OOM command not allowed cart-cache redis", "service": "checkout"}
    )
    assert out.verdict is None  # NoopReranker: not judged
    assert out.passages and out.passages[0].doc_id == "checkout-5xx-errors"
    assert all(p.service in ("checkout", "all") for p in out.passages)
    assert all(len(p.text.split()) <= MAX_WORDS + 1 for p in out.passages)


def test_search_runbooks_doc_type_filter(pipeline: RetrievalPipeline) -> None:
    out = SearchRunbooksTool(pipeline).run(
        SearchRunbooksInput(query="connection pool too small after deploy", doc_type="incident")
    )
    assert out.passages and all(p.doc_type == "incident" for p in out.passages)
    assert out.passages[0].doc_id == "INC-2026-031"
