---
title: Payments error rate spike
service: payments
type: runbook
tags: [errors, 5xx, declines, payflow, idempotency]
---

# Payments error rate spike

## When to use

- Alert `payments_error_rate_high` fires (5xx rate > 2% for 5 minutes).
- A sudden rise in failed payments reported by support.

## First: is it errors or declines?

Card **declines** (HTTP 402, `decline_code` set) are normal business outcomes and are **not**
counted in the error rate. A spike in declines alone usually means a fraud rule or an issuer
problem, not a service fault. Only continue if 5xx responses are rising.

## Diagnosis

1. **Group errors by type.** Search `payments` logs for `level=ERROR` in the alert window and
   group by `error_type`. Common types:
   - `PayFlowTimeout` / `PayFlowUnavailable` → external provider; see
     [Third-party payment provider degraded](third-party-provider-outage.md).
   - `PoolTimeoutError` → database pool; see
     [Database connection pool exhaustion](database-connection-pool-exhaustion.md).
   - `TokenValidationError` → `auth` problem; see [Auth token validation errors](auth-token-validation-errors.md).
   - `IdempotencyConflict` → usually a client retry storm from `checkout`.
2. **Correlate with deploys** to `payments`, `checkout` and `auth` in the last 2 hours.
3. **Check one instance vs all.** If errors come from a single instance, restart it and watch.

## Mitigation

- Deploy-related: roll back ([Rolling back a bad deploy](bad-deploy-rollback.md)).
- Retry storm from `checkout`: ask checkout on-call to enable `checkout_payment_retry_backoff`.
- Never replay failed captures by hand; the reconciliation job handles them every 15 minutes.

## Escalation

Payments on-call. If customer charges may be duplicated, page the payments engineering lead
immediately.
