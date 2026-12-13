from datetime import timedelta
from pathlib import Path

import pytest

from app.tools.telemetry import MetricPoint, Telemetry, load_telemetry, write_telemetry
from scripts.generate_fake_data import (
    BAD_DEPLOY_MINUTES_AGO,
    CACHE_OOM,
    DEFAULT_NOW,
    DEFAULT_SEED,
    SERVICES,
    WINDOW,
    generate,
)
from tests.conftest import DATA_DIR


@pytest.fixture(scope="module")
def telemetry() -> Telemetry:
    return generate()


def series(telemetry: Telemetry, service: str) -> list[MetricPoint]:
    return [m for m in telemetry.metrics if m.service == service]


# --- files -----------------------------------------------------------------------------------


def test_same_seed_same_data(telemetry: Telemetry) -> None:
    assert generate() == telemetry
    assert generate(seed=DEFAULT_SEED + 1) != telemetry


def test_committed_files_match_the_generator(telemetry: Telemetry) -> None:
    # Fails if the generator changed but data/fake_telemetry was not regenerated (or vice versa).
    assert load_telemetry(DATA_DIR / "fake_telemetry") == telemetry


def test_write_then_load_round_trips_with_lf(telemetry: Telemetry, tmp_path: Path) -> None:
    write_telemetry(telemetry, tmp_path)
    assert load_telemetry(tmp_path) == telemetry
    assert b"\r\n" not in (tmp_path / "logs.jsonl").read_bytes()


# --- shape -----------------------------------------------------------------------------------


def test_everything_is_inside_the_window_and_sorted(telemetry: Telemetry) -> None:
    meta = telemetry.meta
    assert (meta.now, meta.start, meta.seed) == (DEFAULT_NOW, DEFAULT_NOW - WINDOW, DEFAULT_SEED)
    for items in (telemetry.logs, telemetry.metrics, telemetry.deploys):
        stamps = [item.ts for item in items]
        assert stamps == sorted(stamps)
    assert all(meta.start <= e.ts < meta.now for e in telemetry.logs)
    assert all(meta.start <= m.ts < meta.now for m in telemetry.metrics)
    assert all(d.ts <= meta.now for d in telemetry.deploys)


def test_one_metric_point_per_service_per_minute(telemetry: Telemetry) -> None:
    minutes = int(WINDOW.total_seconds() // 60)
    for service in SERVICES:
        points = series(telemetry, service)
        assert len(points) == minutes
        assert len({p.ts for p in points}) == minutes
    assert {e.service for e in telemetry.logs} == set(SERVICES)


def test_deploys_chain_versions_per_service(telemetry: Telemetry) -> None:
    last: dict[str, str] = {}
    for deploy in telemetry.deploys:
        if deploy.service in last:
            assert deploy.previous_version == last[deploy.service], deploy.id
        last[deploy.service] = deploy.version
    assert len({d.id for d in telemetry.deploys}) == len(telemetry.deploys)


# --- the planted incident --------------------------------------------------------------------


def test_bad_checkout_deploy_comes_before_the_errors(telemetry: Telemetry) -> None:
    bad = next(d for d in telemetry.deploys if d.version == "v3.8.0")
    assert bad.service == "checkout"
    assert bad.ts == telemetry.meta.now - timedelta(minutes=BAD_DEPLOY_MINUTES_AGO)

    startup = next(e for e in telemetry.logs if e.message == "startup" and e.service == "checkout")
    assert startup.fields["version"] == "v3.8.0" and startup.ts > bad.ts

    oom = [e for e in telemetry.logs if "OOM command not allowed" in e.message]
    assert oom and all(e.service == "checkout" and e.level == "ERROR" for e in oom)
    assert all(e.fields["upstream"] == "cart-cache" and e.fields["status"] == 500 for e in oom)
    assert min(e.ts for e in oom) > bad.ts
    warnings = [e for e in telemetry.logs if e.message == "cart-cache memory high"]
    assert warnings and max(w.ts for w in warnings) < min(e.ts for e in oom) + timedelta(minutes=1)


def test_checkout_metrics_show_the_cache_filling_then_errors(telemetry: Telemetry) -> None:
    bad_at = telemetry.meta.now - timedelta(minutes=BAD_DEPLOY_MINUTES_AGO)
    checkout = series(telemetry, "checkout")
    before = [p for p in checkout if p.ts < bad_at]
    last_15 = checkout[-15:]

    assert all(p.error_rate < 0.02 for p in before)
    assert all(p.extra["cart_cache_memory_used_ratio"] < 0.6 for p in before)
    assert all(p.extra["cart_cache_memory_used_ratio"] >= CACHE_OOM for p in last_15)
    assert all(p.error_rate > 0.05 for p in last_15)
    first_spike = next(p.ts for p in checkout if p.error_rate > 0.05)
    assert first_spike > bad_at


def test_red_herring_payments_deploy_stays_healthy(telemetry: Telemetry) -> None:
    herring = next(d for d in telemetry.deploys if d.version == "v2.15.1")
    assert herring.service == "payments" and herring.ts < telemetry.meta.now - timedelta(
        minutes=BAD_DEPLOY_MINUTES_AGO
    )
    after = [p for p in series(telemetry, "payments") if p.ts >= herring.ts]
    assert after and all(p.error_rate < 0.02 and p.p99_latency_ms < 600 for p in after)


def test_other_services_have_no_error_spike(telemetry: Telemetry) -> None:
    for service in ("payments", "auth", "notifications"):
        assert all(p.error_rate < 0.02 for p in series(telemetry, service)), service
    errors = [e for e in telemetry.logs if e.level == "ERROR"]
    assert {e.service for e in errors} == {"checkout"}
