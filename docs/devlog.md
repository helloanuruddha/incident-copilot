# Devlog

- 2026-12-07: Plan finalised (OpenAI + LangChain/LangGraph, own RAG, Chroma baked into image). Phase 1 skeleton: uv, FastAPI `/health`, ruff/mypy/pytest, Dockerfile, CI. Learned: Chroma can't use Cloud SQL, so copy the baked index to /tmp at startup.
