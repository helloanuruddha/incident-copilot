# incident-copilot
AI incident assistant: RAG over runbooks + tool-calling agent over logs, metrics and deploys. FastAPI · Chroma · Cloud Run.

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
