# CLAUDE.md

@PLAN.md

## Working rules for Claude Code

- Follow the Conventions section in `PLAN.md` (branches, Conventional Commits, `make lint test` before commits).
- Work on a branch (`feat/`, `fix/`, `chore/`), never commit directly to `main`.
- Tick tasks in `PLAN.md` when they are done, and add one line to `docs/devlog.md` per work session.
- Use `uv` for everything Python (`uv sync`, `uv run ...`); Python 3.12.
- Unit tests never call OpenAI: use fake LLM / fake embedder.
- Never put secrets in the repo; config comes from env vars via `app/config.py`.
- This is a Windows machine: prefer Makefile targets that also work from Git Bash.
