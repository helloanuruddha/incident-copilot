# Sample data

All services, people, vendors and incidents here are **fictional**. They exist so the
assistant has realistic material to retrieve from.

## Services

| Service | What it does | Depends on |
| --- | --- | --- |
| `payments` | Authorises and captures card payments | Postgres (`payments-db`), PayFlow (external card processor), `auth` |
| `checkout` | Builds the order and calls `payments` | `payments`, `auth`, Redis (`cart-cache`) |
| `auth` | Login, issues and validates JWTs | Postgres (`auth-db`), Redis (`session-store`) |
| `notifications` | Sends order emails and SMS from a queue | RabbitMQ (`notify-queue`), MailRelay (external SMTP), TextHub (external SMS) |

## Layout

- `runbooks/` — how to diagnose and fix a class of problem. Front matter: `title`, `service`, `type: runbook`, `tags`.
- `incidents/` — past incident notes (postmortems). Front matter: `id`, `title`, `service`, `type: incident`, `date`, `severity`, `tags`.
- `fake_telemetry/` — generated logs, metrics and deploys (Phase 3).
