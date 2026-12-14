# Incident Copilot — Project Plan

> Context file for development with Claude Code. Imported from `CLAUDE.md` with `@PLAN.md`.
> Tick tasks off as they are done.

## Goal

Build a small, deployed, well-tested portfolio project by **31 December 2026** that shows
senior backend skills plus AI engineering (RAG, tool calling, agents, observability).

**What it does:** an engineer asks a question such as *"why is the payments service slow?"*.
The assistant searches runbooks and past incident notes (RAG), calls tools to read recent
logs, metrics and deploys, and answers with a **likely cause, evidence, next steps and sources**.

## Stack

- Python 3.12 (pinned with `uv`; the local machine has a newer Python, `uv` manages 3.12),
  FastAPI, Pydantic, pydantic-settings
- **OpenAI** for chat and embeddings (small, cheap models; names set via env vars, e.g.
  `text-embedding-3-small` for embeddings)
- **LangChain** (`langchain-openai`) for model calls, **LangGraph** for the agent loop
- Our own thin wrapper in `app/llm/` around `ChatOpenAI`: model selection, timeouts, retries,
  and a callback that logs tokens and cost
- **RAG pipeline written from scratch**: chunking, embedding, indexing and retrieval are our own
  code (no LangChain text splitters or vector store integrations); BM25 scoring uses the
  small `bm25s` library with our own tokenizer
- Chroma as the vector store (`chromadb`, embedded, persisted to a local folder), behind a
  `VectorStore` interface so pgvector can be added later
- GitHub Actions, Google Cloud Run, Artifact Registry, Cloud Logging
- Docker is used only to build the deploy image (in CI); not needed locally
- Tooling: `uv`, ruff, mypy, pytest, Makefile
- UI: a single static HTML page served by FastAPI at `/`, plus a small CLI

## Architecture

```
Engineer (web page at / or CLI)
   │  POST /ask
   ▼
┌──────────────── Cloud Run service (FastAPI) ────────────────┐
│  /ask endpoint ──► Agent (LangGraph) ──► LLM wrapper ───────┼──► OpenAI API
│  (validates input)  (plans, calls       (ChatOpenAI +       │
│                      tools, answers)     retries, timeouts, │
│                      │        │          cost callback)     │
│                      ▼        ▼             ▼               │
│                 Retrieval   Tools        Tracing            │
│                 (own RAG:   (logs, error  (trace ID,        │
│                  chunks,     rate,         latency, cost)   │
│                  embeddings) deploys)                       │
└──────────────────────┼────────┼─────────────┼───────────────┘
                       ▼        ▼             ▼
                  Chroma index Fake         Cloud Logging
                  (runbooks,   telemetry    (+ optional LangSmith)
                   incidents;  (logs, metrics, deploys)
                   built in CI,
                   baked into
                   the image)
```

- Every request goes through the agent loop.
- Every model call goes through `app/llm/`, so retries, cost tracking and model switching live in one place.
- The vector store sits behind `app/retrieval/store.py`:
  ```python
  class VectorStore(Protocol):
      def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None: ...
      def search(
          self, query_embedding: Sequence[float], k: int = 5, filters: MetadataFilter | None = None
      ) -> list[Hit]: ...
      def delete(self, chunk_ids: Sequence[str]) -> None: ...
      def ids(self) -> set[str]: ...
      def count(self) -> int: ...
  ```
  The store never embeds: callers pass embeddings in (ingest batches the API calls).
  `MetadataFilter` is our own type (services, doc_types), translated to Chroma's `where`.
  `ChromaStore` is the implementation now; `PgVectorStore` is an optional stretch goal.
- Embeddings sit behind `app/retrieval/embeddings.py` (`Embedder` protocol: embed methods plus
  `model` and `dimensions` for the index manifest). Production uses LangChain `OpenAIEmbeddings`
  (batching, retries, timeouts) wrapped in `LangChainEmbedder`, with
  `check_embedding_ctx_length=False` so tiktoken never downloads files at runtime.
  `FakeEmbedder` is a deterministic hashed bag-of-words for tests.
- **Cost tracking covers chat calls only.** Embedding cost is ~1000x smaller per question
  (and a fraction of a cent for the whole index), so it is not tracked; the README says so.
- **Chroma on Cloud Run:** Chroma only stores data in its own SQLite files (it cannot use Cloud
  SQL). The sample data is static, so the index is built once and shipped inside the image. The
  Dockerfile copies it with `--chown=appuser`, because Chroma may try to write to its SQLite
  files; each container writes to its own copy-on-write layer, so containers never affect each
  other or the image. No database server, no extra cost.
- **Embedding model consistency:** the same embedding model must be used to build the index and
  to embed questions at runtime. The model name is stored with the index and checked at startup.

## Indexing (local and CI)

- `scripts/ingest.py` reads `data/runbooks/` and `data/incidents/`, chunks, embeds with OpenAI
  and writes the Chroma index to a folder (default `./chroma_db`, set by `CHROMA_DIR`).
- **Local:** `make ingest` builds `./chroma_db` using `OPENAI_API_KEY` from `.env`. Run it once,
  and again whenever the sample data changes. `make run` starts the app against `./chroma_db`.
- **CI:** the deploy workflow runs `scripts/ingest.py` with `OPENAI_API_KEY` from GitHub secrets,
  then the Dockerfile copies the built `chroma_db/` into the image. The API key never enters the
  Docker build or the image.

## RAG design (Phase 2)

The corpus is small (14 docs, ~100 chunks), structured (front matter: `service`, `type`, `tags`)
and full of exact terms (`PoolTimeoutError`, `INC-2026-031`), while questions are vague symptoms.
So the design leans on routing, metadata filters, hybrid search and query rewriting. Every step
can be switched off in settings, and the evals measure what each one adds.

```
question
 ① Router (hybrid)  — semantic router first; LLM logical routing only when it is unsure
      confident out-of-scope ──► refuse (no LLM call)
 ② Query plan       — ONE LLM call, structured output: service, doc types, intent,
                      in_scope (used when ① was unsure), 3 rewrites
 ③ Retrieve         — for the question + each rewrite: dense (Chroma) top 20 + BM25 top 20,
                      both with the same metadata filter
 ④ Fuse             — Reciprocal Rank Fusion (RRF) → top ~15
 ⑤ Rerank           — RankGPT-style listwise rerank, one LLM call → top 5 + relevance verdict
 ⑥ Corrective check — nothing relevant → answer "not enough information" (CRAG-lite)
 ⑦ Expand           — small-to-big: add parent section / doc context, dedupe, token budget
 ⑧ Generate         — structured answer with [S#] citations; citations validated in code
```

- **Routing (hybrid: semantic → logical):**
  - *Semantic router:* embed ~15 example questions per route (`incident`, `out_of_scope`); route a
    question by cosine similarity. Accept the route only if the top score ≥ `ROUTER_THRESHOLD`
    and beats the runner-up by `ROUTER_MARGIN`. Thresholds are tuned with the eval set.
  - *Confident `out_of_scope`* → polite refusal, no LLM call.
  - *Confident `incident`* → continue to ②.
  - *Unsure* → the LLM decides: the query plan call (②) includes an `in_scope` field. This
    fallback adds no extra LLM call.
  - *Logical routing* (in ②, always): the LLM picks `service` and `doc_types` as `Literal` fields,
    so it cannot invent a service name.
- **Query construction:** the query plan becomes a metadata filter for both Chroma and BM25,
  e.g. `service in [payments, all]` (`all` = cross-service runbooks). If a filtered search returns
  fewer than 3 hits, retry without the filter.
- **Query translation:** multi-query (3 rewrites) + RAG-Fusion (RRF). No HyDE, no step-back.
  Decomposition is left to the Phase 3 agent (multiple tool calls).
- **Indexing:** heading-aware chunking (split on `##`, then by size with ~15% overlap); each chunk
  starts with its title path (`Payments service high latency > Diagnosis`) plus service/tags;
  stable chunk IDs (hash) so ingest upserts and removes stale chunks; a BM25 index (`bm25s`,
  our tokenizer) built from the same chunks; `manifest.json` (embedding model, dims, chunk
  settings, data hash) checked at startup.
- **Retrieval:** hybrid search (dense + BM25 via `bm25s`) fused with RRF; **RankGPT** listwise rerank
  with a small OpenAI model behind a `Reranker` interface (`NoopReranker` for tests/baseline).
  Active RAG (retrieve again when needed) comes in Phase 3 via the LangGraph agent.
- **Generation:** `with_structured_output` (strict) → `likely_cause`, `confidence`,
  `evidence[]` (claim + source ids), `next_steps[]`; `sources[]` is filled by our code from the
  retrieved chunks, never by the LLM. Invalid citations are dropped and logged. Phase 2 answers
  come from documents only; Phase 3 adds evidence from logs, metrics and deploys.
- **Cost per question:** 3 LLM calls (query plan, rerank, answer) + a few embedding calls;
  confident out-of-scope questions cost one embedding call only.
- **Evals:** hit@5, recall@5, MRR, latency and cost per config (dense → + BM25 → + filters →
  + multi-query → + rerank), router accuracy and refusal rate, citation validity. If the corpus is
  too easy to show differences, add 10–15 distractor docs and say so in the README.

## Repo structure

```
incident-copilot/
├── app/
│   ├── main.py            # FastAPI app, routes, serves the web page
│   ├── config.py          # settings from env vars (pydantic-settings)
│   ├── api/               # request/response schemas, endpoints
│   ├── retrieval/         # documents, chunking, embeddings, store (Chroma), bm25, fusion,
│   │                      # routing (semantic + query plan), rerank (RankGPT), pipeline
│   ├── answer/            # answer prompt, Answer schema, citation validation
│   ├── agent/             # LangGraph agent, prompts, tool registry
│   ├── tools/             # search_logs, get_error_rate, get_recent_deploys
│   ├── llm/               # ChatOpenAI wrapper: retries, timeouts, cost callback
│   ├── observability/     # structured logging, tracing
│   └── static/            # index.html (minimal UI)
├── cli.py                 # small CLI that calls /ask
├── data/
│   ├── runbooks/          # sample markdown runbooks
│   ├── incidents/         # sample past incident notes
│   └── fake_telemetry/    # generated logs, metrics, deploy history
├── scripts/               # ingest.py, generate_fake_data.py
├── evals/                 # questions.jsonl + run_evals.py + results/ (committed)
├── tests/                 # unit + API tests (pytest)
├── docs/                  # architecture, decisions.md, devlog.md
├── .github/workflows/     # ci.yml, deploy.yml, evals.yml
├── chroma_db/             # local Chroma index (git-ignored; rebuilt by scripts/ingest.py)
├── Dockerfile             # copies the pre-built chroma_db/ and starts the API
├── Makefile               # make run / test / lint / ingest / eval / deploy
├── pyproject.toml
├── uv.lock
└── README.md
```

## Conventions

- **Branches:** `feat/...`, `fix/...`, `chore/...`; one GitHub issue per task; PR into `main`.
- **Commits:** Conventional Commits (`feat: add vector search endpoint`), small and focused.
- **Before every commit:** `make lint test` (ruff, mypy, pytest) must pass.
- **Tests:** every new module gets a unit test next to the change. Tools and the agent loop are
  tested with a fake LLM / fake embeddings (no real API calls in unit tests).
- **Config:** everything from env vars via `app/config.py`; no secrets in the repo (`.env.example` only).
- **Types:** type hints everywhere; Pydantic models for all API and tool inputs/outputs.
- **Safety:** the assistant never executes commands; it only reads data and suggests steps.
- **Devlog:** after each work session add one line to `docs/devlog.md` (what was done, what was learned).

## Environments

| Environment | Where | Data | Purpose |
| --- | --- | --- | --- |
| Local | `uv` venv + `uvicorn`, Chroma in `./chroma_db` (built by `make ingest`) | Sample runbooks + fake telemetry | Daily development |
| Cloud | Cloud Run, Chroma index built in CI and baked into the image | Same sample data | Live demo link for CV |

- GCP project: `project-7b67b979-c414-4fb4-848` (stored as a GitHub Actions variable, not hard-coded).
- Region: `asia-south1` by default (change via a GitHub Actions variable).

## CI/CD (GitHub Actions)

- **On pull request:** lint, type check, unit tests.
- **On merge to `main`:** run `scripts/ingest.py` (OpenAI key from GitHub secrets) → build Docker
  image with the index inside → push to Artifact Registry → deploy to Cloud Run.
- **Auth to GCP:** Workload Identity Federation (no service-account key stored in GitHub). The
  WIF provider only accepts this repo on `refs/heads/main`.
- **Manual workflow:** run the eval suite, commit scores to `evals/results/`.
- **Secrets / variables:** `OPENAI_API_KEY` (GitHub secret, used only by the ingest step);
  `GCP_PROJECT_ID`, `GCP_REGION`, `GCP_WIF_PROVIDER`, `GCP_DEPLOYER_SA`, `GCP_RUNTIME_SA` (variables).
- **OpenAI key at runtime:** stored in **Secret Manager** (`openai-api-key`) and passed to Cloud Run
  with `--set-secrets OPENAI_API_KEY=openai-api-key:latest`. Only the runtime service account
  (`incident-copilot-run`) can read it; the deployer only references it by name. The key is never
  a plain env var in the service config and never in the Docker image. One key is used for both
  CI ingest and runtime; revoke it after testing.
- **Service accounts:** `github-deployer` (deploys; Cloud Run Admin, Artifact Registry Writer,
  may act as the runtime SA only) and `incident-copilot-run` (runs the app; Logs Writer, Secret
  Accessor on `openai-api-key` only). Setup is scripted in `scripts/gcp_setup.sh`.

## Observability

- Own tracing: one trace ID per request; every LLM call and tool call logged as structured JSON
  (latency, tokens, cost) to stdout → Cloud Logging.
- Optional LangSmith tracing, switched on by env vars (`LANGSMITH_TRACING`, `LANGSMITH_API_KEY`).

## Cost control

- GCP Free Trial ($300 credit, 90 days). Set a **budget alert** on day one.
- Cloud Run min instances = 0.
- No database server: Chroma ships inside the image, so there is no Cloud SQL cost.
- Small, cheap OpenAI models; the API key is revoked after testing/demo.

## Build plan

Each phase ends with something working and deployed. If behind schedule, cut scope, not quality.

### Phase 1: skeleton, deployed

- [x] Repo, `pyproject.toml` (`uv`, Python 3.12), ruff + mypy + pytest, Makefile
- [x] FastAPI app with `/health` and settings from env vars
- [x] Dockerfile (Python slim image, non-root user, `uvicorn` entrypoint)
- [x] `.env.example`, `.gitignore` (incl. `chroma_db/`, `.env`)
- [x] GitHub Actions: lint and test on pull requests
- [x] GCP: Artifact Registry, Cloud Run service, WIF, budget alert
- [x] Deploy pipeline on merge to `main`; `/health` live on Cloud Run
- [x] Write 8–10 sample runbooks and 5 past incident notes (Markdown) for 3–4 fictional services
      (e.g. payments, checkout, auth, notifications)

### Phase 2: retrieval and answers

See "RAG design (Phase 2)" above. One PR per item, each branched from `main`.

- [x] Documents + chunking: front matter parsing, heading-aware chunks with title path, stable IDs,
      tiny sections (< 20 words) merged into their neighbour
- [x] `Embedder` interface (OpenAI + fake) and `VectorStore` protocol + `ChromaStore`, with unit tests
- [x] BM25 index (`bm25s` library, own tokenizer + filters) + own Reciprocal Rank Fusion, with unit tests
- [x] `scripts/ingest.py` + `make ingest` + `manifest.json`; CI ingest step before `docker build`;
      Dockerfile copies the index (owned by the app user); startup checks the manifest;
      bump GitHub Actions versions (Node 20 deprecation)
- [x] LLM wrapper (`ChatOpenAI`) with timeouts, retries, token and cost callback
- [x] Hybrid router (semantic router with threshold + margin → LLM fallback) and query plan
      (logical routing, metadata filter, 3 rewrites)
- [x] RankGPT reranker + relevance verdict (CRAG-lite), retrieval pipeline (steps ③-⑥) with
      a switch per step for the evals
- [x] Generation: structured `Answer` (`likely_cause`, `confidence`, `evidence[]`, `next_steps[]`,
      `sources[]`), citation validation, `POST /ask`
- [x] Evals: `evals/questions.jsonl` (~20 questions incl. out-of-scope) + `run_evals.py`
      (hit@5, recall@5, MRR, router accuracy, latency, cost per config); results table in README

### Phase 3: tools and agent

- [x] `scripts/generate_fake_data.py`: realistic logs, error rates, deploy history for the services, with one planted incident
- [x] Tools: `search_logs`, `get_error_rate`, `get_recent_deploys`, `search_runbooks` — typed schemas + unit tests
- [x] LangGraph agent: model calls tools, reads results, answers; cap steps (e.g. 6); handle tool errors
- [ ] Tracing: one trace ID per request; log every LLM call and tool call with latency and cost; optional LangSmith
- [ ] Guardrails: validate input, never execute anything; extend the Phase 2 router's
      out-of-scope refusal to the agent (e.g. prompt-injection in retrieved text or tool output)
- [x] Response includes `tools_called[]`
- [ ] Add agent cases to the eval set (does it find the planted incident?)
- [ ] Stretch (only if time allows): live errors. Tools read telemetry through a
      `TelemetrySource` interface (files now, like `VectorStore`); add a protected
      `POST /simulate/{scenario}` endpoint (`oom`, `rate_limit`, `pool_timeout`, `all`) that writes
      realistic error logs to Cloud Logging, and a `CloudLoggingSource` so `search_logs` reads
      them live (runtime SA needs Logs Viewer). Metrics and deploys may stay file-based.

### Phase 4: polish and present

- [ ] Minimal UI: static HTML page at `/` (answer, sources, tools called, latency, cost) + CLI
- [ ] README: problem, architecture diagram, how to run, design decisions, eval results, limitations
- [ ] `docs/decisions.md`: 4–5 short notes (Chroma baked into the image vs pgvector/Cloud SQL,
      own RAG vs LangChain retrievers, agent vs fixed pipeline, index built in CI, etc.)
- [ ] Stretch (only if time allows): `PgVectorStore` implementation + docker-compose for local Postgres
- [ ] Record a 3–5 minute demo video
- [ ] Pin the repo on GitHub; add live link + video to CV and LinkedIn

## Definition of done

- [ ] Live Cloud Run URL answers a question about the planted incident correctly
- [ ] Unit tests for retrieval, every tool and the agent's step limit; CI green on `main`
- [ ] Eval results in the README: retrieval hit rate and number of agent cases passing
- [ ] Every response shows its sources and the tools it called
- [ ] Latency and cost per request visible in the logs
- [ ] README explains the architecture, trade-offs and known limitations honestly
- [ ] I can explain any part of it in 2 minutes without looking at the code
