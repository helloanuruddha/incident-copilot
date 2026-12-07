---
id: INC-2026-058
title: Payment failures during PayFlow degradation
service: payments
type: incident
date: 2026-11-03
severity: SEV2
tags: [payflow, external, timeouts, errors, latency]
---

# INC-2026-058: Payment failures during PayFlow degradation

## Summary

For 55 minutes, PayFlow (our card processor) was degraded in its EU region. `payments` p99
latency hit 10 s and 12% of payments failed with `PayFlowTimeout`. Long timeouts also held
database connections, so the pool filled up and even non-PayFlow endpoints slowed down.

## Timeline (UTC)

- 19:30 — `payflow_ms` p99 rises from 400 ms to 9 s.
- 19:34 — `payments_p99_latency_high` and `payments_error_rate_high` fire.
- 19:40 — On-call confirms `db_ms` normal, `payflow_ms` high; PayFlow status page shows
  "degraded performance".
- 19:46 — `payflow_short_timeout` enabled (10 s → 3 s). Pool usage drops.
- 20:25 — PayFlow recovers.

## Root cause

External: PayFlow EU region degradation. Our side made it worse: a database transaction was
open while waiting for PayFlow, so each slow PayFlow call also held a database connection.

## Action items

- Do not hold a database transaction while calling PayFlow. **Done (v2.12.0).**
- Default PayFlow timeout lowered to 5 s. **Done.**
- Runbook for third-party provider degradation. **Done.**
