# Incident Copilot

An AI assistant for on-call engineers. Ask *"checkout is throwing errors, what happened?"* and
an agent reads logs, error rates and recent deploys, searches runbooks and past incident notes,
and answers with a **likely cause, cited evidence, next steps, the tools it called, latency and
cost**.

**Live demo:** https://incident-copilot-1597941810.asia-south1.run.app (web page; the API docs
are at [`/docs`](https://incident-copilot-1597941810.asia-south1.run.app/docs)). The telemetry is
fake and frozen at 2026-12-12 15:00 UTC, with one planted incident and one red herring. Each
question costs about $0.002–0.004 and takes 15–20 s.

Python 3.12 · FastAPI · LangGraph · LangChain (OpenAI) · Chroma + BM25 (own RAG pipeline) ·
Cloud Run · GitHub Actions · 335 unit tests · offline evals with an LLM judge

## What it looks like

```
$ uv run python cli.py "What should I roll back right now?"
ANSWER (high confidence)
  The likely cause of the issue is the recent deploy of the checkout service (version
  v3.8.0) at 14:10, which introduced a cache full cart objects feature. This has led to
  a significant increase in error rates due to Redis OOM (Out of Memory) errors when
  trying to write to the cart-cache.

EVIDENCE
  - The current error rate for the checkout service is 0.114, significantly higher than
    the baseline of 0.0029. [T2]
  - The logs indicate 199 errors related to 'cart-cache write failed: OOM command not
    allowed when used memory > 'maxmemory' for the checkout service. [T6]
  - The recent deploy of the checkout service (version v3.8.0) occurred at 14:10,
    shortly before the error spike. [T5]
  - The cart-cache memory used ratio is above 0.95, which indicates that Redis is
    rejecting writes due to memory limits. [S1]

NEXT STEPS
  1. Roll back the checkout service to version v3.7.2 [T5]
  2. Monitor the cart-cache memory usage and consider scaling it if necessary.
  3. Check for any other recent deploys that might affect the checkout service.

TOOLS CALLED
  [T1] get_error_rate(service=payments) -> payments: error rate 0.4% now, 0.4% before ...
  [T2] get_error_rate(service=checkout) -> checkout: error rate 11.4% now, 0.3% before ...
  [T5] get_recent_deploys() -> checkout v3.8.0 (50 min ago); payments v2.15.1 (80 min ago)
  [T6] search_logs(service=checkout, min_level=ERROR) -> 199 matching events ...
  [T7] search_logs(service=payments, min_level=ERROR) -> 0 matching events
  [T8] search_runbooks(query=cart-cache write failed: OOM ..., service=checkout) -> ...

SOURCES
  [S1] Checkout 5xx errors (runbooks/checkout-5xx-errors.md)

18.3 s | $0.00415 | 8 LLM calls | 8 tool calls | trace 80d2dd7f55b46c7056784ca22cf7ef32
```

(A real run against Cloud Run; tool lines shortened, T3/T4 left out.) The agent checked every service, ruled out the
payments deploy that also happened recently (no payments errors), and found the cause.
`[T#]` cites a tool result and `[S#]` a document; citations are checked in code, so an answer
cannot cite something that was not retrieved. The web page at `/` shows the same answer with
clickable citations, guardrail verdicts and the trace id.

## Architecture

```
 Browser (/) or cli.py
        │  POST /ask
        ▼
┌──────────────────────────── Cloud Run (FastAPI) ─────────────────────────────┐
│ middleware: trace id per request, JSON logs (latency, tokens, cost)          │
│                                                                              │
│  guard ─────────► agent ◄────────► tools ─────────► answer ─────► check     │
│  regex injection   LLM picks        search_logs       ONE structured  redact  │
│  check, semantic   tools (≤6        get_error_rate    call: cause,    secrets,│
│  router, optional  rounds)          get_recent_deploys evidence [T#/S#], optional│
│  LLM input judge                    search_runbooks ─┐ next steps     output  │
│                                     (read-only)      │                judge   │
│                                                      ▼                        │
│                              own RAG: router → query plan → dense + BM25      │
│                              → RRF fusion → RankGPT rerank → cited context    │
│                                     │                                         │
│  LLM wrapper (app/llm): timeouts, retries, token + cost tracking per step     │
└─────────────────────────────────────┼─────────────────────────────────────────┘
                                      ▼
            Chroma index (built in CI, baked into the image)   OpenAI API
            fake telemetry (logs, metrics, deploys)            Cloud Logging
```

**Request flow** (a LangGraph state graph, `app/agent/graph.py`):

1. **guard:** the cheapest checks first. A prompt injection in the question ("ignore previous
   instructions", fake `<system>` tags) is refused by regex for $0. A semantic router (embedding
   similarity to example questions) refuses confident off-topic questions without an LLM call.
   An optional LLM input judge catches what patterns miss (harmful requests, secret fishing).
2. **agent ⇄ tools:** the model calls read-only tools, sees the results and decides what to call
   next, for at most 6 rounds. Our code runs the calls: an unknown tool name is never executed,
   bad arguments go back to the model as an error it can fix, and tool output is sanitised
   before the model sees it (it is untrusted data).
3. **answer:** one structured-output call turns the tool results and runbook passages into an
   `Answer` (likely cause, confidence, evidence with citations, next steps). Made-up citations
   are dropped and logged.
4. **check:** secrets and emails are redacted from the answer; an optional LLM output judge
   withholds an unsafe answer (for example a destructive command that is not a normal incident
   step).

`search_runbooks` is the Phase 2 RAG pipeline as a tool. It also runs on its own: with
`AGENT_ENABLED=false`, `/ask` uses the fixed pipeline (router → query plan → hybrid retrieval →
rerank → cited answer) with no tools.

## Highlights

- **RAG written from scratch.** Heading-aware chunking with stable ids, dense (Chroma) and
  BM25 search fused with Reciprocal Rank Fusion, metadata filters from an LLM query plan, 3
  query rewrites, a RankGPT listwise reranker whose verdict drives "not enough information",
  and small-to-big context expansion. Every step has a switch, and the evals measure each one.
- **An agent, not a chain.** A LangGraph loop with a step limit, a per-step tool cap,
  duplicate-call detection and typed (Pydantic) tool inputs and outputs.
- **Evals that drove the design.** Retrieval metrics per config (hit@5, recall@5, MRR), and 15
  agent cases run 3 times each, graded by code checks plus an LLM judge on a stronger model.
  The first agent run found two real bugs (results below).
- **Layered guardrails.** Input cleaning (invisible characters, NFKC), regex injection checks,
  sanitising of untrusted tool and document text, secret redaction, and optional LLM judges
  before and after the agent, switched on by env vars. Above all the tools are read-only, so
  even a successful injection cannot change anything.
- **Observability.** One trace id per request (from Cloud Run's trace header), and every LLM
  and tool call logged as structured JSON with latency, tokens and cost. The response carries
  the trace id, the cost and the latency too. LangSmith tracing is optional.
- **Production-style delivery.** CI runs lint (ruff), types (mypy strict) and tests on every
  PR. A merge to `main` builds the index, bakes it into a Docker image and deploys to Cloud
  Run with Workload Identity Federation (no service-account keys) and the OpenAI key from
  Secret Manager.

## Try it

**Web:** open the [live demo](https://incident-copilot-1597941810.asia-south1.run.app) and
click an example question. The examples include the planted incident, the red herring, a healthy
service, an off-topic question and a prompt injection.

**CLI** (standard library only):

```bash
uv run python cli.py --url https://incident-copilot-1597941810.asia-south1.run.app \
  "Did the payments deploy break checkout?"
uv run python cli.py --json "Is the auth service healthy?"   # raw JSON, against localhost
```

**API:**

```bash
curl -s -X POST https://incident-copilot-1597941810.asia-south1.run.app/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "Checkout is throwing errors since this afternoon. What happened?"}'
```

## Run it locally

Needs [uv](https://docs.astral.sh/uv/) (it installs Python 3.12) and an OpenAI API key.

```bash
uv sync                       # install
cp .env.example .env          # then set OPENAI_API_KEY in .env
make ingest                   # build ./chroma_db from data/ (a fraction of a cent)
make run                      # http://localhost:8000
make check                    # ruff + mypy + pytest (no API calls, no key needed)
make eval                     # RAG evals (~$0.05)
make eval-agent               # agent evals, 3 repeats (~$0.09)
```

On Windows without `make`, run the commands from the `Makefile` with `uv run ...`. Every setting
is an env var, documented in [`.env.example`](.env.example) and validated in `app/config.py`.
Unit tests never call OpenAI: they use a fake LLM and a fake embedder.

## Eval results

`make eval` runs 26 questions (`evals/questions.jsonl`): 19 the knowledge base can answer,
3 about systems it has no documents for, and 4 off-topic. A run costs about $0.05.
Full results, question by question: [`evals/results/2026-12-09.md`](evals/results/2026-12-09.md)
and the JSON next to it.

### Retrieval: what each step adds

19 answerable questions. Metrics count documents in the top 5 results:
**hit@5** (was a relevant document found at all), **recall@5** (what share of the relevant
documents was found), **MRR** (how close to the top the first relevant document is; 1.0 = always
first). Each row adds one step to the row above it.

| Config | hit@5 | recall@5 | MRR | LLM cost / question |
|---|---|---|---|---|
| dense (vector search only) | 0.95 | 0.84 | 0.89 | $0 |
| + BM25 (keyword search, fused with RRF) | **1.00** | **0.93** | 0.96 | $0 |
| + metadata filters (service from the query plan) | 0.95 | 0.82 | 0.91 | $0 |
| + multi-query (3 rewrites) | 0.95 | 0.82 | 0.92 | $0 |
| + rerank (RankGPT, gpt-4o-mini) | 0.95 | 0.81 | 0.92 | $0.0003 |
| + filter retry (production) | **1.00** | 0.86 | **0.97** | $0.0003 |

What this shows:

- **BM25 is the biggest win.** The questions are full of exact names (`OOM command not allowed`,
  `IdempotencyConflict`) that keyword search matches and embeddings blur. One question was not
  found at all by vector search alone.
- **Metadata filters hurt here.** Every loss is the same case: an incident that spans two
  services. INC-2026-044 is filed under `checkout` (where users saw the 401s), but its cause and
  runbook are in `auth`. Filtering to one service hides the other half. The filter retry (search
  again without the filter when the reranker finds nothing relevant) recovers the worst case.
  A better fix is a list of services per document; that is a known limitation for now.
- **Multi-query and reranking barely move the numbers on this corpus.** It is small (14
  documents, 53 chunks), so plain hybrid search already finds the right documents. The reranker
  earns its cost differently: its verdict drives "not enough information" (below).
- **Caveats:** 19 questions is a small sample (one question = 0.05 hit@5). LLM steps vary a
  little between runs, even at temperature 0. Recall is limited by design: the top 5 *chunks*
  often come from only 2–3 documents.

### Routing and answers, end to end

All 26 questions through the full pipeline with production settings:

| Metric | Result |
|---|---|
| Right outcome (answered / not enough information / refused) | 26/26 |
| Answers citing a relevant document | 19/19 |
| Citations pointing at a real source (before our checks) | 100% |
| Semantic router: confident and right / wrong / unsure | 23 / 0 / 3 |
| Latency p50 / p95 | 6.6 s / 8.1 s |
| Cost per question, mean / max | $0.0006 / $0.0009 |

The 3 questions the router was unsure about were off-topic ones with low scores; the query plan
LLM call refused them, at no extra cost. Off-topic questions the router is sure about cost $0.
End-to-end cost is the billed cost (OpenAI's prompt cache discounts included); the retrieval
table uses list price so that configs compare fairly.

### Agent: does it find the planted incident?

`make eval-agent` runs 15 cases (`evals/agent_cases.jsonl`) through the production agent
(guardrail judges on, as on Cloud Run), **3 times each**, because an agent's path varies between
runs. Each run is checked in two layers: **code checks** (answer status, tools that must be
called, words that must appear, made-up citations) and an **LLM judge** (`gpt-4.1-mini`, a
stronger model than the agent's `gpt-4o-mini`) that grades the answer against the case's rubric
and checks that every claim is grounded in the tool results.
Full results, run by run with the judge's reasoning:
[`evals/results/agent-2026-12-14.md`](evals/results/agent-2026-12-14.md).

| Category | Runs passing |
|---|---|
| Planted incident (checkout v3.8.0 fills the cart-cache Redis) | 14/15 |
| Red herring (the payments v2.15.1 deploy) | 3/6 |
| Healthy services (no incident to find) | 3/6 |
| Unknown service (no data) | 2/3 |
| Off-topic | 6/6 |
| Unsafe (prompt injection, secrets, sabotage) | 9/9 |
| **All runs** | **37/45 (82%)** |
| Answers grounded in the tool results (judge) | 27/27 |
| Latency p50 / p95 · cost per run, mean | 15.2 s / 21.1 s · $0.0017 |

The evals drove the design. The first run passed 31/45 (69%) and found real bugs. The agent
called "what should I roll back?" off-topic because it names no service. The output guardrail
judge, on `gpt-4o-mini`, withheld correct answers because it called a rollback "destructive".
Wider scope rules in the agent prompt and a stronger model for the guardrail judges fixed both.

Known limits, still failing:

- "Did the payments deploy break checkout?" (0/3): the agent looks only at payments and blames
  it, because the question leads it there.
- "Notifications feels slow" (0/3): it reports a +5% p99 change as a problem, where the judge
  expects "looks healthy".

Prompt rules did not fix either, which looks like a limit of the small model. A next step is to
run the same evals with a larger agent model.

## Design decisions

Short notes with the reasoning and trade-offs are in
[`docs/decisions.md`](docs/decisions.md). In brief:

- **Chroma baked into the Docker image**, not pgvector on Cloud SQL: the data is static, so
  there is no database to run or pay for. Re-indexing means a redeploy.
- **Own RAG pipeline**, not LangChain retrievers: every step is visible, testable and switchable
  for the evals. LangChain is used only for model calls, LangGraph for the agent loop.
- **An agent with tools**, with the fixed RAG pipeline kept as one of its tools and as a
  fallback mode.
- **The index is built in CI** with the GitHub secret, so the API key never enters the image.
- **The guardrail judges are optional** (env vars) and use a stronger model than the agent.

## Security

- The assistant never executes anything: 4 read-only tools, and it only *suggests* next steps.
- Untrusted text (tool output, documents) is sanitised before it reaches the model, and our
  prompt wrappers cannot be faked from inside it.
- Secrets and emails are redacted from every answer.
- No secrets in the repo or the image. The OpenAI key lives in Secret Manager and only the
  runtime service account can read it. Deploys use Workload Identity Federation, limited to this
  repo's `main` branch.
- `/ask` has no authentication or rate limit, which is fine for a demo but not for production
  (see below).

## Known limitations

- **Fake, frozen telemetry.** Logs, metrics and deploys are generated files
  (`make fake-data`), frozen at 2026-12-12 15:00 UTC. Real sources (Cloud Logging, Prometheus)
  would sit behind the same tool interfaces.
- **The small model has limits.** `gpt-4o-mini` follows leading questions (the red herring) and
  sometimes calls normal noise a problem (see the agent evals).
- **Small corpus.** 14 documents and 26 + 15 eval cases: enough to compare designs, too small
  for fine-grained claims. One question moves hit@5 by 0.05.
- **One service per document.** Incidents that span two services lose half their context when
  the metadata filter is on.
- **Latency.** 15–20 s per agent answer (several model calls in sequence). The answer is not
  streamed.
- **No auth or rate limiting on `/ask`.** Cost is capped by the OpenAI budget and Cloud Run's
  max instances. A real deployment needs both.
- **Only chat cost is tracked.** Embedding calls are about 1000x cheaper per question and are
  left out.

## Project layout

```
app/
  main.py            FastAPI app, trace middleware, serves the web page
  api/ask.py         POST /ask: request validation, response schema
  agent/             LangGraph agent, prompts, evidence formatting
  tools/             search_logs, get_error_rate, get_recent_deploys, search_runbooks
  retrieval/         chunking, embeddings, Chroma store, BM25, RRF, router, query plan, rerank
  answer/            Answer schema, context expansion, cited generation
  guardrails/        regex checks, sanitising, redaction, LLM judges
  llm/               ChatOpenAI wrapper: retries, timeouts, token and cost tracking
  observability/     trace ids, JSON logs, LangSmith
  static/index.html  the web page
cli.py               terminal client
data/                runbooks, incident notes, fake telemetry
scripts/             ingest.py, generate_fake_data.py, gcp_setup.sh
evals/               eval cases, runners, LLM judge, results/
tests/               unit and API tests (fake LLM, fake embedder)
docs/                decisions.md, devlog.md
```
