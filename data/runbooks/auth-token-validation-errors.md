---
title: Auth token validation errors
service: auth
type: runbook
tags: [jwt, jwks, key-rotation, 401, token]
---

# Auth token validation errors

## When to use

- Other services (`checkout`, `payments`) return many **401** responses with
  `TokenValidationError`.
- Alert `token_validation_failures_high` fires.

## Background

`auth` signs JWTs with a key from its JWKS (`/.well-known/jwks.json`). Other services cache the
JWKS for 1 hour. Keys are rotated weekly; the new key is published 24 hours before it is used
for signing.

## Diagnosis

1. **Which error?** Group failing services' logs by `token_error`:
   - `unknown_kid` → the service's cached JWKS does not have the signing key. Usually a
     rotation that skipped the 24-hour pre-publish window (see INC-2026-044).
   - `expired` → clock skew or very long requests; check NTP on the hosts.
   - `bad_signature` → wrong key or a token from another environment.
2. **Check recent key rotations** and deploys to `auth`.
3. **Fetch the JWKS** from `auth` and compare the `kid` values with the `kid` in failing tokens.

## Mitigation

- `unknown_kid`: force the services to refresh the JWKS cache (call the `/admin/jwks/refresh`
  endpoint on each service, or restart them). If needed, switch `auth` back to signing with the
  previous key.
- Clock skew: fix NTP; temporarily allow 60 s leeway (`JWT_LEEWAY_SECONDS`).

## Escalation

Identity on-call.
