# Design decisions

Short notes on the choices that shaped the project: the context, what was decided, why, and
what it costs. Newest understanding, not a history (the history is in `devlog.md`).

## 1. Chroma baked into the Docker image, not pgvector on Cloud SQL

**Context.** The knowledge base is 14 Markdown documents (about 50 chunks). It changes only when
the repo changes. The app runs on Cloud Run with min instances 0 on a free-trial budget.

**Decision.** Use embedded Chroma (SQLite files on disk). CI builds the index and the
Dockerfile copies it into the image. The store sits behind a small `VectorStore` protocol, so a
`PgVectorStore` can replace it later.

**Why.** No database server: nothing to run, secure, back up or pay for while idle. Search is a
local file read, with no network hop. Each container gets its own copy-on-write copy, so
instances never interfere. The startup check against `manifest.json` (embedding model,
dimensions) fails a deploy that would search with the wrong model.

**Trade-off.** Changing the data means a rebuild and redeploy; there is no live ingest. The
image is larger. It does not scale to a large or often-changing corpus, or to many writers.
That is when pgvector on Cloud SQL (or a managed vector DB) is the right call, which is why the
store is behind an interface.

## 2. Own RAG pipeline, not LangChain retrievers

**Context.** The corpus is small and structured (front matter with service and type) and full of
exact terms (`PoolTimeoutError`, `INC-2026-031`). The questions are vague symptoms.

**Decision.** Write chunking, hybrid retrieval, fusion, reranking and context expansion
ourselves. Use LangChain only for model calls (`ChatOpenAI`, `OpenAIEmbeddings`, structured
output) and LangGraph for the agent loop. BM25 scoring uses the small `bm25s` library with our
own tokenizer.

**Why.** Every step is visible, unit-tested with fakes, and has a switch, so the evals can
measure what each step adds. That measurement changed the design: BM25 turned out to be the
biggest win, and metadata filters hurt until a retry without the filter was added. With a
framework retriever those numbers are much harder to get, and much harder to explain in an
interview.

**Trade-off.** More code to own and maintain, and no free upgrades when the framework adds new
retrievers. Fine for a small pipeline; for a team, a framework's shared vocabulary is worth
something.

## 3. An agent with tools, keeping the fixed pipeline as a tool and a fallback

**Context.** An incident question needs several kinds of evidence: error rates, logs, deploys
and runbooks. Which ones, and in what order, depends on the question.

**Decision.** A LangGraph loop in which the model chooses read-only tool calls, for at most 6
rounds and 4 calls per round, followed by **one** separate structured-output call that writes
the cited answer. The Phase 2 RAG pipeline became the `search_runbooks` tool, and
`AGENT_ENABLED=false` still serves it alone.

**Why.** A fixed chain cannot decide to check checkout's own logs before blaming the payments
deploy. Separating "gather evidence" from "write the answer" keeps the answer format strict
(the same schema and citation checks as Phase 2) and makes the agent's part easy to test with
a fake LLM.

**Trade-off.** Slower (15–20 s against about 7 s) and less predictable: the same question can
take different paths, which is why the agent evals run each case 3 times. The step and call
caps bound the cost (mean $0.0017, max about $0.005 per question).

## 4. Build the index in CI, never with the API key in the image

**Context.** Building the index needs the OpenAI API key (for embeddings).

**Decision.** The deploy workflow runs `scripts/ingest.py` with the key from GitHub secrets,
*before* `docker build`. The Dockerfile only copies the finished `chroma_db/`. At runtime, the
key comes from Secret Manager, readable only by the runtime service account. GitHub deploys
with Workload Identity Federation, limited to this repo's `main` branch.

**Why.** The key never enters a build argument, an image layer or the service's plain env vars.
No long-lived service-account key exists anywhere. A missing index fails the build, so a broken
index cannot be deployed.

**Trade-off.** Every deploy re-embeds the corpus (a fraction of a cent here). With a large
corpus you would cache the index by data hash instead.

## 5. Hybrid routing: a semantic router first, the LLM only when it is unsure

**Context.** Off-topic questions ("banana bread recipe") should be cheap to refuse, but a
keyword list is brittle.

**Decision.** Embed about 15 example questions per route. Accept the router's decision only
when its top score clears a threshold *and* beats the runner-up by a margin; both are tuned on
the eval set. When it is unsure, the decision goes to the LLM call that happens anyway (the
query plan, or the agent, which may reply `OUT_OF_SCOPE`).

**Why.** Confident off-topic questions cost one embedding call and no LLM call. Unsure ones add
no extra LLM call. On the eval set the router was confident and right 23 times, wrong 0 times
and unsure 3 times.

**Trade-off.** The thresholds depend on the embedding model and must be retuned if it changes.
The examples need care: the agent evals showed that questions naming no service ("what should I
roll back?") must count as in scope.

## 6. Layered guardrails, with the LLM judges optional and on a stronger model

**Context.** Questions, tool output and documents can all carry prompt injections. An LLM
judge adds safety but also latency, cost and its own false positives.

**Decision.** Cheap layers always run: input cleaning, regex injection checks, sanitising
untrusted text before it reaches the model, and secret redaction. The LLM input and output
judges are switched on by env vars (on in Cloud Run, off by default) and run only after the
free checks pass. They use `gpt-4.1-mini`, a stronger model than the agent's. An output flag
counts only if the judge quotes the offending words exactly.

**Why.** The real safety is structural: the tools are read-only and the assistant only
suggests steps, so even a successful injection cannot change anything. The judges catch what
patterns cannot (harmful intent, secret fishing). The evals showed that the judge on the
agent's own model withheld correct answers ("rollback is destructive"). The stronger model and
the quote check fixed it.

**Trade-off.** About $0.0003 and 1–2 s per judge call. A judge is another model to evaluate: it
has its own tests and eval cases.

## 7. Fake telemetry with a planted incident and a red herring

**Context.** A demo needs logs, metrics and deploys that tell a story, and evals need a known
right answer.

**Decision.** `scripts/generate_fake_data.py` writes deterministic files frozen at
2026-12-12 15:00 UTC. checkout v3.8.0 (14:10) fills the cart-cache Redis and causes OOM errors.
A payments deploy (13:40) is a red herring with no effect. The tools read the files through a
`TelemetrySource` interface.

**Why.** Reproducible demos and evals: "does it find the planted incident and ignore the red
herring?" has one right answer. A frozen "now" keeps relative times ("50 min ago") stable.

**Trade-off.** It is not live data. A real deployment would add a source that reads Cloud
Logging and metrics behind the same interface (a planned stretch goal).
