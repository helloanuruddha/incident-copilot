"""get_error_rate: a service's error rate and latency over time, compared with before.

Per-minute points would be 60+ rows per hour, so they are averaged into buckets (default 5
minutes). The output also gives a baseline (the same length of time just before the window) so
the model can tell "high" from "normal" without knowing the service.
"""

from collections.abc import Sequence
from statistics import fmean

from pydantic import AwareDatetime, Field

from app.retrieval.query_plan import Service
from app.tools.base import Tool, ToolInput, ToolOutput, Window
from app.tools.source import TelemetrySource
from app.tools.telemetry import MetricPoint

CURRENT_MINUTES = 5  # "current" = mean of the last few minutes


class GetErrorRateInput(ToolInput):
    service: Service
    since_minutes: int = Field(default=60, ge=5, le=180, description="Look back this far.")
    bucket_minutes: int = Field(
        default=5, ge=1, le=60, description="Average the per-minute points over this many."
    )


class MetricBucket(ToolOutput):
    ts: AwareDatetime  # bucket start
    error_rate: float  # mean share of requests answered with 5xx
    p99_latency_ms: float  # worst minute in the bucket
    rps: float  # mean requests per second
    extra: dict[str, float]  # mean of each service-specific metric


class GetErrorRateOutput(ToolOutput):
    service: Service
    window: Window
    baseline_error_rate: float | None  # mean over the same length before the window
    current_error_rate: float | None  # mean over the last CURRENT_MINUTES minutes
    max_error_rate: float | None
    baseline_p99_latency_ms: float | None
    current_p99_latency_ms: float | None
    series: list[MetricBucket]  # oldest first

    def summary(self) -> str:
        def pct(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.1%}"

        def ms(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.0f} ms"

        return (
            f"{self.service}: error rate {pct(self.current_error_rate)} now, "
            f"{pct(self.baseline_error_rate)} before, max {pct(self.max_error_rate)}; "
            f"p99 {ms(self.current_p99_latency_ms)} now, {ms(self.baseline_p99_latency_ms)} before"
        )


def _bucket(points: Sequence[MetricPoint], ts: AwareDatetime) -> MetricBucket:
    keys = sorted({key for p in points for key in p.extra})
    return MetricBucket(
        ts=ts,
        error_rate=round(fmean(p.error_rate for p in points), 4),
        p99_latency_ms=round(max(p.p99_latency_ms for p in points), 1),
        rps=round(fmean(p.rps for p in points), 1),
        extra={
            key: round(fmean(p.extra[key] for p in points if key in p.extra), 4) for key in keys
        },
    )


def _mean(values: Sequence[float], digits: int) -> float | None:
    return round(fmean(values), digits) if values else None


class GetErrorRateTool(Tool[GetErrorRateInput, GetErrorRateOutput]):
    name = "get_error_rate"
    description = (
        "Metrics for one service: 5xx error rate, p99 latency, requests per second and "
        "service-specific gauges (e.g. cart_cache_memory_used_ratio, payments_db_pool_in_use), "
        "averaged into time buckets, with a baseline from just before the window and the "
        "current value. Use it to see whether and when a service got worse."
    )
    input_model = GetErrorRateInput

    def __init__(self, source: TelemetrySource) -> None:
        self._source = source

    def run(self, args: GetErrorRateInput) -> GetErrorRateOutput:
        window = Window.last(self._source.now(), args.since_minutes)
        points = self._source.metrics(args.service, window.start, window.end)
        length = window.end - window.start
        before = self._source.metrics(args.service, window.start - length, window.start)
        current = points[-CURRENT_MINUTES:]

        series = [
            _bucket(points[i : i + args.bucket_minutes], points[i].ts)
            for i in range(0, len(points), args.bucket_minutes)
        ]
        return GetErrorRateOutput(
            service=args.service,
            window=window,
            baseline_error_rate=_mean([p.error_rate for p in before], 4),
            current_error_rate=_mean([p.error_rate for p in current], 4),
            max_error_rate=max((p.error_rate for p in points), default=None),
            baseline_p99_latency_ms=_mean([p.p99_latency_ms for p in before], 1),
            current_p99_latency_ms=_mean([p.p99_latency_ms for p in current], 1),
            series=series,
        )
