---
title: Rolling back a bad deploy
service: all
type: runbook
tags: [deploy, rollback, release, config-change]
---

# Rolling back a bad deploy

## When to use

An incident started within ~60 minutes of a deploy or config change to the affected service
or one of its dependencies.

## Rule

**Roll back first, investigate later.** If a deploy correlates with the start of an incident
and rolling back is safe, roll back without waiting for root cause.

## How to decide

1. List deploys to the affected service and its dependencies in the last 2 hours
   (version, time, author, change summary).
2. Compare the incident start time with each deploy time. A start within 0–30 minutes after a
   deploy is a strong signal.
3. Check the change summary for risky changes: config defaults, connection settings, timeouts,
   database migrations, dependency upgrades.

## When NOT to roll back blindly

- The deploy included a **database migration** that is not backward compatible. Talk to the
  service owner first.
- The previous version has a known security issue.

## Steps

1. Announce in the incident channel: "Rolling back `<service>` from `<new>` to `<previous>`".
2. Use the deploy tool's rollback to the previous version (the assistant only suggests this;
   a human runs it).
3. Watch latency and error rate for 10 minutes.
4. If metrics recover, keep the rollback and open a follow-up ticket for the fix.

## Escalation

Service on-call. The deploy author should join the incident channel.
