---
title: Notifications queue backlog
service: notifications
type: runbook
tags: [queue, rabbitmq, backlog, smtp, sms, rate-limit]
---

# Notifications queue backlog

## When to use

- Alert `notify_queue_depth_high` fires (> 10,000 messages for 10 minutes).
- Customers report missing or late order confirmation emails or SMS.

## Diagnosis

1. **Is the consumer running?** Check that `notifications` workers are up and
   `notify_consumer_count` > 0. Zero consumers means workers crashed; check their logs.
2. **Is it slow sending or failing sending?** Compare `notify_sent_total` and
   `notify_send_failures_total` by `channel` (`email`, `sms`).
   - Failures with `421` / `451` SMTP codes or `rate limited` → MailRelay is throttling us
     (see INC-2026-052).
   - SMS failures with `429` → TextHub rate limit.
3. **Is it a traffic spike?** Marketing campaigns can enqueue 100k+ messages at once. Check
   `notify_enqueued_total` by `source`.

## Mitigation

- Throttling by provider: lower `EMAIL_SEND_RATE` to the provider's limit so retries stop making
  it worse; ask the provider for a temporary limit raise.
- Campaign spike: pause the `marketing` queue binding so transactional messages (orders,
  password resets) go first.
- Crashed workers: restart; if they crash on one message, move it to the dead-letter queue.

Do **not** purge the queue: messages are order confirmations and password resets.

## Escalation

Notifications on-call. Inform customer support if delay > 30 minutes.
