---
title: Third-party payment provider degraded
service: payments
type: runbook
tags: [payflow, external, provider, timeouts, latency]
---

# Third-party payment provider degraded

## When to use

- `payments` logs show high `payflow_ms` or `PayFlowTimeout` / `PayFlowUnavailable` errors.
- PayFlow's status page reports degraded performance.

## Diagnosis

1. **Confirm it is PayFlow, not us.** `payflow_ms` p99 high while `db_ms` is normal. Errors
   spread across all `payments` instances.
2. **Check PayFlow's status page** and the `#vendor-payflow` channel.
3. **Check our side of the network.** If only one region is affected, it may be our egress
   (NAT gateway) rather than PayFlow.

## Mitigation

- Enable `payflow_short_timeout` (3 s instead of 10 s) so requests fail fast and do not hold
  database connections and threads while waiting.
- If PayFlow is fully down for more than 15 minutes, enable `payments_queue_mode`: orders are
  accepted and payment is captured later (only up to the configured risk limit).
- Open a ticket with PayFlow support with request IDs and timestamps.

## Escalation

Payments on-call → payments engineering lead if queue mode is enabled.
