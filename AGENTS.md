# Rules for worker agents
- Python 3.12 project, src layout (`src/indicdocai`). Tests: `pytest -q`. Lint: `ruff check src tests`.
- Only edit the files your brief lists. Never touch other files, `.needlepoint/`, `docs/reports/` (except where told), `.env*`.
- No new runtime dependencies unless the brief allows it. Keep existing public function signatures working unless told.
- This is a POC: no auth, CORS, rate limiting or secrets work.
- Add/adjust tests for every behaviour change. Report files changed, decisions and anything unsure.
