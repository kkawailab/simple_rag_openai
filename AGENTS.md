# Repository Guidelines

## Project Structure & Module Organization
- `app.py` hosts the FastAPI service, retrieval helpers, and OpenAI calls; place new utilities near the existing sections.
- `docs/` stores ingestible knowledge sources (`.md/.txt/.pdf`). The index is rebuilt on each launch.
- `index.json` is generated at runtime and may be deleted to trigger a rebuild—never hand-edit it.
- `requirements.txt` tracks runtime dependencies; update it whenever you add new imports to `app.py`.
- Keep optional prompt templates or sample payloads inside `docs/` to keep the root lean.

## Build, Test, and Development Commands
- `python -m venv .venv && source .venv/bin/activate` — create and activate the project virtual environment.
- `pip install -r requirements.txt` — install runtime dependencies.
- `cp .env.example .env` — scaffold local secrets; fill in `OPENAI_API_KEY`.
- `uvicorn app:app --reload --port 8000` — run the API with hot reload for development.
- `python app.py` — minimal blocking run (rebuilds the index before serving).
- `curl -X POST http://localhost:8000/ask -d '{"question":"..."}' -H 'Content-Type: application/json'` — smoke-test the `/ask` endpoint.

## Coding Style & Naming Conventions
- Follow PEP 8 with 4-space indentation and descriptive snake_case identifiers.
- Reuse the existing module-level constants pattern for configuration (`RAG_*` env vars).
- Keep external calls (OpenAI client, filesystem) wrapped in small functions for easier substitution during testing.
- Document any new formatting or linting tools (e.g., `ruff`, `black`) before enforcing them repo-wide.

## Testing Guidelines
- No automated tests ship today; add `pytest` cases under `tests/` when the codebase grows.
- Prioritize coverage for retrieval edge cases, index rebuilds, and OpenAI error handling (mock the client).
- For manual checks, drop a known markdown file into `docs/`, run the server, and confirm responses cite the file.

## Commit & Pull Request Guidelines
- Write present-tense, imperative commit subjects (`Add batch embed guard`) and keep diffs focused.
- Reference issue IDs in the subject or body when applicable (`Fix chunk overlap (#12)`).
- PR descriptions should cover the change, testing performed, and any response deltas (attach sample output when relevant).

## Configuration & Security Tips
- Keep `.env` out of version control; share secrets through secure channels only.
- Regenerate the index after modifying `docs/` or relevant environment variables to avoid stale embeddings.
- When rotating API keys, purge cached `index.json` if embeddings were created with different models.
