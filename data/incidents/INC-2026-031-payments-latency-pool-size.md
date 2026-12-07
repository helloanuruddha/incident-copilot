---
id: INC-2026-031
title: Payments latency after connection pool size regression
service: payments
type: incident
date: 2026-08-14
severity: SEV2
tags: [latency, connection-pool, deploy, config-change, database]
---

# INC-2026-031: Payments latency after connection pool size regression

## Summary

For 47 minutes, `payments` p99 latency rose from ~300 ms to ~6 s and about 4% of checkouts
failed with timeouts. Cause: release `payments v2.14.0` moved database settings to a new config
library whose default for `DB_POOL_MAX` was 5 instead of our 50. Rolling back to `v2.13.2`
fixed it.

## Timeline (UTC)

- 13:02 — `payments v2.14.0` deployed ("migrate config loading to settings lib").
- 13:09 — `payments_p99_latency_high` fires.
- 13:15 — On-call sees high `db_ms` but normal database CPU; first suspects PayFlow.
- 13:28 — Logs show many `PoolTimeoutError: timed out waiting for connection (pool max=5)`.
- 13:41 — Decision to roll back.
- 13:49 — `v2.13.2` live; latency back to normal by 13:56.

## Root cause

The new settings library read `DB_POOL_MAX` only from a renamed env var
(`PAYMENTS_DB_POOL_MAX`). Our deployment still set the old name, so the library default (5)
was used. With 5 connections per instance, requests queued for a connection.

## What went well

- Rollback was fast once the cause was suspected.

## What went wrong

- 13 minutes lost suspecting PayFlow; `db_ms` was high but the database was healthy — the
  classic sign of pool waiting, not slow queries.
- No check compared effective config before and after the deploy.

## Action items

- Log effective pool size at startup (`db_pool_max=` on the `startup` log line). **Done.**
- Add metric `payments_db_pool_max`. **Done.**
- Add a "pool exhaustion" section to the latency runbook. **Done.**
