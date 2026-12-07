---
id: INC-2026-052
title: Order emails delayed by MailRelay throttling
service: notifications
type: incident
date: 2026-10-10
severity: SEV3
tags: [notifications, queue, smtp, rate-limit, marketing]
---

# INC-2026-052: Order emails delayed by MailRelay throttling

## Summary

Order confirmation emails were delayed by up to 2 hours. A marketing campaign enqueued 250k
emails on the same queue as transactional messages. MailRelay throttled us (SMTP `421`), and our
retries made the throttling worse.

## Timeline (UTC)

- 16:00 — Campaign starts; `notify_queue_depth` rises to 240k.
- 16:12 — `notify_queue_depth_high` fires.
- 16:20 — Send failures with `421 4.7.0 Try again later` from MailRelay.
- 16:45 — `EMAIL_SEND_RATE` lowered from 200/s to 80/s; failures drop.
- 17:10 — `marketing` binding paused; order emails flow again.
- 18:05 — Backlog cleared.

## Root cause

Marketing and transactional emails shared one queue with no priority, and the send rate was
above MailRelay's limit for our plan (100/s).

## Action items

- Separate `transactional` and `marketing` queues; transactional consumers always run first. **Done.**
- Set `EMAIL_SEND_RATE` to 90/s. **Done.**
- Marketing campaigns must be scheduled with the notifications team. **Done.**
