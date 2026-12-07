---
title: Checkout 5xx errors
service: checkout
type: runbook
tags: [errors, 5xx, upstream, cart-cache, redis]
---

# Checkout 5xx errors

## When to use

- Alert `checkout_5xx_rate_high` fires (> 1% for 5 minutes).
- Users report "Something went wrong" on the order page.

## Background

`checkout` is mostly an orchestrator. Most of its 5xx responses are caused by an upstream:
`payments`, `auth` or the Redis `cart-cache`. The log field `upstream` tells you which one failed.

## Diagnosis

1. **Find the failing upstream.** Search `checkout` logs for `status>=500` and group by
   `upstream`.
   - `upstream=payments` → check the payments dashboards; follow
     [Payments service high latency](payments-high-latency.md) or
     [Payments error rate spike](payments-error-rate-spike.md).
   - `upstream=auth` → follow [Auth login failures](auth-login-failures.md) or
     [Auth token validation errors](auth-token-validation-errors.md).
   - `upstream=cart-cache` → go to step 2.
   - No upstream set → a bug in checkout itself; check recent deploys.
2. **Cart cache.** Look for `redis: connection refused` or `OOM command not allowed`. Check
   `cart_cache_memory_used_ratio`. Above 0.95 Redis starts rejecting writes.
3. **Recent deploys.** Check deploys to `checkout` in the last 2 hours.

## Mitigation

- Upstream problem: mitigate the upstream; checkout recovers by itself.
- Cart cache full: flush expired carts with the `cart-cache-cleanup` job, then scale the cache.
- Checkout bug after deploy: roll back.

## Escalation

Checkout on-call; loop in the owning team of the failing upstream.
