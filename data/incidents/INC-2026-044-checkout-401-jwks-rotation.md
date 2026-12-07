---
id: INC-2026-044
title: Checkout 401 errors after signing key rotation
service: checkout
type: incident
date: 2026-09-22
severity: SEV2
tags: [auth, jwt, jwks, key-rotation, 401, checkout]
---

# INC-2026-044: Checkout 401 errors after signing key rotation

## Summary

For 32 minutes, about 30% of checkout requests failed with 401. `auth` started signing tokens
with a new key that `checkout` and `payments` did not yet have in their cached JWKS. The key
had been published only 5 minutes before use instead of 24 hours.

## Timeline (UTC)

- 09:00 — Scheduled key rotation; new key published to JWKS.
- 09:05 — `auth` starts signing with the new key (manual run skipped the waiting step).
- 09:07 — `checkout_5xx_rate_high` does **not** fire (401 is 4xx); support tickets start.
- 09:21 — On-call sees `TokenValidationError token_error=unknown_kid` in checkout logs.
- 09:30 — JWKS cache refreshed on `checkout` and `payments`.
- 09:37 — Error rate back to normal.

## Root cause

The rotation was run by hand with `--skip-wait` during a test and the flag was left in the
scheduled job. Services cache the JWKS for 1 hour, so they rejected tokens signed with the
unknown key.

## Action items

- Remove `--skip-wait`; rotation job refuses to sign with a key published < 24 h ago. **Done.**
- Alert on 401 rate for `checkout`, not only 5xx. **Done.**
- Services refresh the JWKS once when they see an unknown `kid`. **In progress.**
