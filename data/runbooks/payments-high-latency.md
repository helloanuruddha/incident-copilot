---
title: Payments service high latency
service: payments
type: runbook
tags: [latency, p99, database, connection-pool, payflow]
---

# Payments service high latency

## When to use

- Alert `payments_p99_latency_high` fires (p99 > 1500 ms for 5 minutes).
- Checkout reports slow "Pay now" responses or timeouts calling `payments`.

## Impact

Slow payments block checkout. Above ~5 s p99, `checkout` starts timing out and users see
"Payment could not be completed". Revenue impact is immediate.

## Diagnosis

1. **Check for a recent deploy or config change.** Look at deploys to `payments` in the last
   2 hours. Most latency incidents in this service started within 30 minutes of a deploy
   (see INC-2026-031).
2. **Split latency by dependency.** In the logs, `payments` writes `db_ms` and `payflow_ms` on
   every `payment.authorize` line.
   - High `db_ms` → go to step 3.
   - High `payflow_ms` → follow [Third-party payment provider degraded](third-party-provider-outage.md).
3. **Look for connection pool waits.** Search logs for `pool timeout` or
   `waiting for connection`. Check the metric `payments_db_pool_in_use` against
   `payments_db_pool_max`. If in-use is pinned at max, the pool is exhausted: follow
   [Database connection pool exhaustion](database-connection-pool-exhaustion.md).
4. **Check the database itself.** If the pool is not saturated but `db_ms` is high, look for slow
   queries on `payments-db` (lock waits, missing index after a migration).
5. **Check traffic.** A 2× jump in requests per second with flat latency elsewhere points to load,
   not a bug. Consider scaling out.

## Mitigation

- If a deploy correlates with the start: **roll back first, investigate later**
  ([Rolling back a bad deploy](bad-deploy-rollback.md)).
- If the pool is exhausted and no deploy is involved: temporarily raise `DB_POOL_MAX`
  (default 50) and scale out by one instance.
- If PayFlow is slow: enable the `payflow_short_timeout` flag so requests fail fast instead of
  piling up.

## Escalation

Payments on-call → database on-call if `payments-db` CPU > 80% or replication lag > 30 s.
