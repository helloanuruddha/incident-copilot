---
title: Auth login failures
service: auth
type: runbook
tags: [login, errors, redis, session-store, rate-limit]
---

# Auth login failures

## When to use

- Alert `auth_login_success_ratio_low` fires (success ratio < 85% for 10 minutes).
- Spike in support tickets about "can't log in" or being logged out.

## Diagnosis

1. **Wrong password vs system error.** Group `auth` logs for `event=login` by `result`.
   - Mostly `invalid_credentials` from few IPs → likely credential stuffing; check
     `auth_rate_limited_total` and the WAF.
   - `session_store_error` → Redis `session-store`; go to step 2.
   - `db_error` → `auth-db`; check connections and slow queries.
2. **Session store.** Look for `READONLY`, `connection reset` or evictions. Check
   `session_store_evicted_keys_total`. Evictions mean sessions are being dropped and users are
   logged out (see INC-2026-063).
3. **Recent deploys / config.** Check deploys and config changes to `auth` and to Redis
   (`maxmemory`, `maxmemory-policy`).

## Mitigation

- Credential stuffing: tighten the per-IP login rate limit (`LOGIN_RATE_PER_IP`), enable the
  WAF challenge rule.
- Session store evictions: raise `maxmemory` or scale the Redis node; make sure the policy is
  `volatile-lru`, never `allkeys-lru` (that evicts non-expiring keys too).
- Deploy-related: roll back.

## Escalation

Identity on-call. Security on-call for suspected credential stuffing.
