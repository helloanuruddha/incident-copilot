---
id: INC-2026-063
title: Users logged out by session store evictions
service: auth
type: incident
date: 2026-11-19
severity: SEV3
tags: [auth, redis, session-store, evictions, login]
---

# INC-2026-063: Users logged out by session store evictions

## Summary

Over about 3 hours, many users were logged out randomly and login success ratio dropped to
78%. The Redis `session-store` reached `maxmemory`, and because its policy had been changed to
`allkeys-lru`, it evicted active sessions and the login rate-limit counters.

## Timeline (UTC)

- 08:00 — Redis config change: `maxmemory-policy` set to `allkeys-lru` (meant for a different
  cluster).
- 10:30 — Traffic peak; memory reaches `maxmemory`; evictions start.
- 10:52 — `auth_login_success_ratio_low` fires.
- 11:20 — On-call finds `session_store_evicted_keys_total` rising and `session_store_error`
  results on login.
- 11:35 — Policy reverted to `volatile-lru`; `maxmemory` raised from 2 GB to 4 GB.
- 11:40 — Login success ratio recovers.

## Root cause

A config change meant for the `cart-cache` cluster was applied to `session-store`. With
`allkeys-lru`, Redis evicted any key, including active sessions.

## Action items

- Redis config changes go through the same review and deploy pipeline as code. **Done.**
- Alert on any evictions on `session-store`. **Done.**
