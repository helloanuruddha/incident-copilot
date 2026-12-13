"""Generate the fake telemetry (logs, metrics, deploys) in data/fake_telemetry/.

Usage (from the repo root; no API key needed):

    make fake-data
    uv run python -m scripts.generate_fake_data [--out data/fake_telemetry]

Deterministic: the same seed and "now" always give the same files, and a unit test checks that the
committed files match. Change this script -> run it again -> commit the new files.

Six hours of logs and per-minute metrics for payments, checkout, auth and notifications, plus two
days of deploys. Normal traffic with a little noise, and ONE planted incident for the agent:

    now - 80 min  payments v2.15.1 deploy (PayFlow SDK bump)  red herring: payments stays healthy
    now - 50 min  checkout v3.8.0 deploy ("cache full cart objects", cart TTL 1 h -> 24 h)
                  cart_cache_memory_used_ratio climbs from ~0.55 to 1.0 in ~12 minutes
    ratio > 0.85  WARNING "cart-cache memory high"
    ratio >= 0.95 Redis rejects writes: ERROR "OOM command not allowed ..." (upstream=cart-cache),
                  checkout error_rate ~0.3% -> ~12%, p99 latency up
    now           an engineer asks "why is checkout failing?"

Expected answer: the checkout v3.8.0 deploy filled the Redis cart-cache (runbook "Checkout 5xx
errors"); roll back to v3.7.2 and flush expired carts. No past incident note covers this, so the
agent has to combine the runbook with the telemetry.
"""

import argparse
import random
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from app.config import get_settings
from app.retrieval.query_plan import Service
from app.tools.telemetry import (
    Deploy,
    FieldValue,
    LogEvent,
    LogLevel,
    MetricPoint,
    Telemetry,
    TelemetryMeta,
    write_telemetry,
)

DEFAULT_SEED = 7
DEFAULT_NOW = datetime(2026, 12, 12, 15, 0, tzinfo=UTC)
WINDOW = timedelta(hours=6)
SERVICES: tuple[Service, ...] = ("payments", "checkout", "auth", "notifications")

# The planted incident (minutes before "now").
BAD_DEPLOY_MINUTES_AGO = 50
RAMP_MINUTES = 12  # cart-cache goes from baseline to full in this long
CACHE_BASELINE = 0.55
CACHE_WARN = 0.85
CACHE_OOM = 0.95  # above this Redis rejects writes (runbook: "Above 0.95 ...")

# (minutes ago, service, version, previous version, author, description). Fictional people.
DEPLOY_HISTORY: tuple[tuple[int, Service, str, str, str, str], ...] = (
    (2760, "auth", "v5.3.0", "v5.2.4", "lena", "add login audit fields"),
    (2580, "notifications", "v1.9.2", "v1.9.1", "tom", "fix SMS template escaping"),
    (2400, "payments", "v2.14.3", "v2.14.2", "priya", "retry refund webhooks"),
    (2050, "checkout", "v3.7.1", "v3.7.0", "marco", "fix promo code rounding"),
    (1700, "auth", "v5.3.1", "v5.3.0", "lena", "bump JWT library"),
    (1450, "notifications", "v1.10.0", "v1.9.2", "tom", "batch email sends"),
    (1300, "payments", "v2.15.0", "v2.14.3", "priya", "add 3-D Secure fallback"),
    (900, "checkout", "v3.7.2", "v3.7.1", "marco", "order page copy changes"),
    (420, "auth", "v5.3.2", "v5.3.1", "sam", "log rate-limit decisions"),
    (80, "payments", "v2.15.1", "v2.15.0", "priya", "bump PayFlow SDK to 4.2.1"),
    (
        BAD_DEPLOY_MINUTES_AGO,
        "checkout",
        "v3.8.0",
        "v3.7.2",
        "marco",
        "cache full cart objects in cart-cache",
    ),
)

# Config each service logs on its "startup" line, per version (the INC-2026-031 action item).
STARTUP_FIELDS: dict[tuple[Service, str], dict[str, FieldValue]] = {
    ("payments", "v2.15.1"): {"db_pool_max": 50, "payflow_sdk": "4.2.1"},
    ("checkout", "v3.8.0"): {"cart_cache_mode": "full_cart", "cart_ttl_s": 86400},
}


# Normal values per service: requests per second, error rate, p99 latency (ms).
BASELINES: dict[Service, tuple[float, float, float]] = {
    "payments": (42.0, 0.004, 320.0),
    "checkout": (38.0, 0.003, 450.0),
    "auth": (120.0, 0.002, 90.0),
    "notifications": (15.0, 0.005, 800.0),
}


class Generator:
    def __init__(self, seed: int, now: datetime) -> None:
        self.rng = random.Random(seed)
        self.seed = seed
        self.now = now
        self.start = now - WINDOW
        self.bad_deploy_at = now - timedelta(minutes=BAD_DEPLOY_MINUTES_AGO)

    # --- the planted incident -------------------------------------------------------------

    def cache_ratio(self, ts: datetime) -> float:
        """cart_cache_memory_used_ratio at `ts`, without noise."""
        if ts < self.bad_deploy_at:
            return CACHE_BASELINE
        minutes = (ts - self.bad_deploy_at).total_seconds() / 60
        return min(1.0, CACHE_BASELINE + (1.0 - CACHE_BASELINE) * minutes / RAMP_MINUTES)

    def in_incident(self, ts: datetime) -> bool:
        return self.cache_ratio(ts) >= CACHE_OOM

    # --- helpers --------------------------------------------------------------------------

    def noisy(self, value: float, spread: float) -> float:
        return max(0.0, value * (1 + self.rng.gauss(0, spread)))

    def trace_id(self) -> str:
        return f"{self.rng.getrandbits(64):016x}"

    def log(
        self, ts: datetime, service: Service, level: LogLevel, message: str, **fields: FieldValue
    ) -> LogEvent:
        return LogEvent(
            ts=ts,
            service=service,
            level=level,
            message=message,
            trace_id=self.trace_id(),
            fields=fields,
        )

    # --- metrics --------------------------------------------------------------------------

    def metrics(self) -> list[MetricPoint]:
        points = []
        minutes = int(WINDOW.total_seconds() // 60)
        for i in range(minutes):
            ts = self.start + timedelta(minutes=i)
            for service in SERVICES:
                points.append(self.metric_point(ts, service))
        return points

    def metric_point(self, ts: datetime, service: Service) -> MetricPoint:
        rps, error_rate, p99 = BASELINES[service]
        rps, error_rate, p99 = (
            self.noisy(rps, 0.05),
            self.noisy(error_rate, 0.3),
            self.noisy(p99, 0.08),
        )
        extra: dict[str, float] = {}
        incident = self.in_incident(ts)
        if service == "checkout":
            ratio = self.cache_ratio(ts)
            ratio = min(1.0, ratio + self.rng.uniform(-0.01, 0.01 if ratio < 0.99 else 0.0))
            extra["cart_cache_memory_used_ratio"] = round(ratio, 4)
            if incident:
                error_rate = self.noisy(0.12, 0.12)
                p99 = self.noisy(900.0, 0.1)
        elif service == "payments":
            if incident:
                rps *= 0.9  # fewer orders get through checkout to payments
            extra["payments_db_pool_in_use"] = float(round(self.noisy(12, 0.15)))
            extra["payments_db_pool_max"] = 50.0
        elif service == "auth":
            extra["auth_login_success_ratio"] = round(min(1.0, self.noisy(0.96, 0.01)), 4)
        else:
            extra["notify_queue_depth"] = float(round(self.noisy(200, 0.2)))
        return MetricPoint(
            ts=ts,
            service=service,
            rps=round(rps, 1),
            error_rate=round(min(1.0, error_rate), 4),
            p99_latency_ms=round(p99, 1),
            extra=extra,
        )

    # --- logs -----------------------------------------------------------------------------

    def logs(self, deploys: Sequence[Deploy]) -> list[LogEvent]:
        events: list[LogEvent] = []
        for service in SERVICES:
            ts = self.start + timedelta(seconds=self.rng.uniform(0, 60))
            while ts < self.now:
                events.append(self.background_event(ts, service))
                ts += timedelta(seconds=self.rng.expovariate(1 / 60))  # ~1 line per minute
        for deploy in deploys:
            if deploy.ts >= self.start:
                events.append(self.startup_event(deploy))
        events += self.incident_events()
        events = [e for e in events if self.start <= e.ts < self.now]
        return sorted(events, key=lambda e: (e.ts, e.service, e.message))

    def at_ms(self, ts: datetime) -> datetime:
        return ts.replace(microsecond=ts.microsecond // 1000 * 1000)

    def background_event(self, ts: datetime, service: Service) -> LogEvent:
        ts = self.at_ms(ts)
        roll = self.rng.random()
        latency = round(self.noisy(BASELINES[service][2] / 2, 0.3))
        if service == "payments":
            if roll < 0.85:
                db_ms, payflow_ms = round(self.noisy(25, 0.3)), round(self.noisy(120, 0.3))
                return self.log(
                    ts,
                    service,
                    "INFO",
                    "payment authorised",
                    status=200,
                    latency_ms=db_ms + payflow_ms + 15,
                    db_ms=db_ms,
                    payflow_ms=payflow_ms,
                )
            if roll < 0.95:
                code = self.rng.choice(["insufficient_funds", "do_not_honor", "expired_card"])
                return self.log(
                    ts,
                    service,
                    "INFO",
                    "payment declined",
                    status=402,
                    decline_code=code,
                    latency_ms=latency,
                )
            return self.log(
                ts,
                service,
                "WARNING",
                "PayFlow request retried",
                attempt=2,
                payflow_ms=round(self.noisy(2500, 0.2)),
            )
        if service == "checkout":
            if roll < 0.95:
                return self.log(
                    ts,
                    service,
                    "INFO",
                    "order placed",
                    status=200,
                    latency_ms=latency,
                    path="/checkout/orders",
                )
            return self.log(
                ts,
                service,
                "WARNING",
                "payments call slow",
                upstream="payments",
                latency_ms=round(self.noisy(1800, 0.2)),
            )
        if service == "auth":
            if roll < 0.9:
                return self.log(
                    ts,
                    service,
                    "INFO",
                    "login",
                    event="login",
                    result="success",
                    latency_ms=latency,
                )
            if roll < 0.98:
                return self.log(
                    ts,
                    service,
                    "WARNING",
                    "login failed",
                    event="login",
                    result="invalid_credentials",
                    status=401,
                )
            return self.log(
                ts,
                service,
                "WARNING",
                "token rejected",
                error_type="TokenValidationError",
                token_error="expired",
                status=401,
            )
        channel = self.rng.choice(["email", "sms"])
        if roll < 0.9:
            return self.log(
                ts,
                service,
                "INFO",
                f"{channel} sent",
                channel=channel,
                provider_ms=round(self.noisy(350, 0.3)),
            )
        return self.log(
            ts,
            service,
            "WARNING",
            "send retried",
            channel="email",
            smtp_code=451,
            attempt=2,
        )

    def startup_event(self, deploy: Deploy) -> LogEvent:
        ts = deploy.ts + timedelta(seconds=40)  # new instances start after the rollout begins
        fields: dict[str, FieldValue] = {"version": deploy.version}
        fields.update(STARTUP_FIELDS.get((deploy.service, deploy.version), {}))
        return self.log(ts, deploy.service, "INFO", "startup", **fields)

    def incident_events(self) -> list[LogEvent]:
        events = []
        minutes = int(WINDOW.total_seconds() // 60)
        for i in range(minutes):
            minute = self.start + timedelta(minutes=i)
            ratio = self.cache_ratio(minute)
            if CACHE_WARN <= ratio < CACHE_OOM:
                events.append(
                    self.log(
                        self.at_ms(minute + timedelta(seconds=self.rng.uniform(0, 60))),
                        "checkout",
                        "WARNING",
                        "cart-cache memory high",
                        upstream="cart-cache",
                        memory_used_ratio=round(ratio, 3),
                    )
                )
            if ratio >= CACHE_OOM:
                for _ in range(self.rng.randint(3, 7)):
                    ts = self.at_ms(minute + timedelta(seconds=self.rng.uniform(0, 60)))
                    events.append(
                        self.log(
                            ts,
                            "checkout",
                            "ERROR",
                            "cart-cache write failed: OOM command not allowed when used "
                            "memory > 'maxmemory'",
                            status=500,
                            upstream="cart-cache",
                            error_type="RedisOOMError",
                            path="/checkout/orders",
                            latency_ms=round(self.noisy(650, 0.3)),
                        )
                    )
        return events

    # --- deploys --------------------------------------------------------------------------

    def deploys(self) -> list[Deploy]:
        history = sorted(DEPLOY_HISTORY, key=lambda d: -d[0])
        return [
            Deploy(
                id=f"dep-{i:04d}",
                ts=self.now - timedelta(minutes=minutes_ago),
                service=service,
                version=version,
                previous_version=previous,
                author=author,
                description=description,
            )
            for i, (minutes_ago, service, version, previous, author, description) in enumerate(
                history, start=1
            )
        ]

    def telemetry(self) -> Telemetry:
        deploys = self.deploys()
        metrics = self.metrics()  # metrics before logs: fixed order of random draws
        return Telemetry(
            meta=TelemetryMeta(now=self.now, start=self.start, seed=self.seed),
            logs=self.logs(deploys),
            metrics=metrics,
            deploys=deploys,
        )


def generate(seed: int = DEFAULT_SEED, now: datetime = DEFAULT_NOW) -> Telemetry:
    return Generator(seed, now).telemetry()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=get_settings().data_dir / "fake_telemetry")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    telemetry = generate(args.seed)
    write_telemetry(telemetry, args.out)
    print(
        f"{len(telemetry.logs)} log lines, {len(telemetry.metrics)} metric points, "
        f"{len(telemetry.deploys)} deploys written to {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
