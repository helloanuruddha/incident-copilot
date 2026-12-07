# Devlog

- 2026-12-07: Plan finalised (OpenAI + LangChain/LangGraph, own RAG, Chroma baked into image). Phase 1 skeleton: uv, FastAPI `/health`, ruff/mypy/pytest, Dockerfile, CI. Learned: Chroma can't use Cloud SQL, so copy the baked index to /tmp at startup.
- 2026-12-07: First deploy live on Cloud Run (/health OK). WIF provider restricted to main. Learned: stacked PRs merge into their base branch, not main — retarget before merging.
