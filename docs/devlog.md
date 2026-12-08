# Devlog

- 2026-12-07: Plan finalised (OpenAI + LangChain/LangGraph, own RAG, Chroma baked into image). Phase 1 skeleton: uv, FastAPI `/health`, ruff/mypy/pytest, Dockerfile, CI. Learned: Chroma can't use Cloud SQL, so copy the baked index to /tmp at startup.
- 2026-12-07: First deploy live on Cloud Run (/health OK). WIF provider restricted to main. Learned: stacked PRs merge into their base branch, not main — retarget before merging.
- 2026-12-07: Phase 2 design agreed (hybrid router, multi-query + RRF, own BM25, RankGPT, CRAG-lite). Part (a): front matter parsing + heading-aware chunking (53 chunks). Learned: YAML parses tags like 401 as int — validate and coerce front matter.
- 2026-12-07: Part (b): Embedder protocol (LangChain OpenAIEmbeddings wrapper + offline FakeEmbedder), VectorStore + ChromaStore (cosine, own MetadataFilter). Learned: Chroma 1.5 needs >=2 items in $and and supports list metadata; LangChain's tiktoken length check downloads files at runtime, so it is disabled.
- 2026-12-08: Part (c): BM25 via `bm25s` with our own tokenizer (compound identifiers kept whole + split, light plural stemming) and shared `MetadataFilter`; own Reciprocal Rank Fusion (weights, per-list dedupe, deterministic ties). Learned: the incident id only lived in the H1, so it is now in each incident chunk's header to make `INC-2026-031` searchable.
