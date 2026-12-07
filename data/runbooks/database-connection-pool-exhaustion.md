---
title: Database connection pool exhaustion
service: all
type: runbook
tags: [database, postgres, connection-pool, latency, timeouts]
---

# Database connection pool exhaustion

## When to use

- Logs show `PoolTimeoutError`, `pool timeout` or `waiting for connection`.
- Metric `<service>_db_pool_in_use` is pinned at `<service>_db_pool_max`.
- Latency rises sharply while database CPU stays normal.

## Background

Each service instance keeps a pool of Postgres connections (`DB_POOL_MAX`). When all
connections are busy, new requests wait up to `DB_POOL_TIMEOUT_MS` and then fail. Pool
exhaustion shows up first as **high latency**, then as errors.

## Common causes

1. **Pool made smaller by a config change or deploy.** The most common cause here
   (see INC-2026-031: `DB_POOL_MAX` dropped from 50 to 5 by a bad default).
2. **Slow queries holding connections longer** (missing index, lock contention).
3. **Connection leak** — code path that does not return connections (look for growing
   `pool_in_use` with flat traffic).
4. **Traffic spike** beyond what the pool can serve.

## Diagnosis

1. Compare `db_pool_max` now with yesterday. If it changed, find the deploy/config change.
2. Check `db_query_ms` p99. If high, find slow queries on the database.
3. Check `pool_in_use` against requests per second. In-use growing while RPS is flat = leak.

## Mitigation

- Config change: roll back the change or set `DB_POOL_MAX` back to its previous value.
- Slow queries: kill long-running queries, add the missing index.
- Leak: restart instances (temporary), then fix the code.
- Spike: scale out, but check the database `max_connections` first — instances × pool size
  must stay below it.

## Escalation

Service on-call → database on-call if the database itself is unhealthy.
