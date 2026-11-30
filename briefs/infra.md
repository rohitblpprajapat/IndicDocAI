## Goal
Make containers able to run real models, add CI, fix benchmark summary aggregation.

## Context
Read docker/*, pyproject.toml, scripts/run_e2e_benchmark.py, tests/test_e2e_benchmark.py, docs/reports/smoke_e2e_v5/ (summary says 5/5 failed with null metrics, but e2e_results.jsonl has failed:false and real CER/F1).

## Do
Files you own: docker/Dockerfile.api, docker/Dockerfile.worker (new), docker/Dockerfile.ui, docker/docker-compose.yml, docker/nginx.conf (new), .dockerignore (new), .github/workflows/ci.yml (new), scripts/run_e2e_benchmark.py, tests/test_e2e_benchmark.py, docs/reports/smoke_e2e_v5/e2e_summary.json and e2e_report.md (regenerate only). Don't touch other files.

1. Find and fix why the summary disagrees with the results. Add `--summarize-only <results.jsonl>` that rebuilds summary + report from an existing jsonl; regenerate the v5 summary/report with it. Test aggregation on a small fixture.
2. Worker Dockerfile on an nvidia/cuda runtime base with Python 3.12, installing .[ocr,vlm] extras (check pyproject extra names). Compose worker gets deploy.resources.reservations.devices for an nvidia GPU. API image stays slim. Both: non-root user, non-editable install.
3. Compose: healthchecks for postgres (pg_isready), redis (redis-cli ping), api (/health via python urllib); depends_on with condition: service_healthy; api runs `alembic upgrade head` before uvicorn. env_file: `.env` with `required: false` plus `.env.example`.
4. Dockerfile.ui: `npm ci` without `|| true`, multi-stage build serving static files via nginx:1.27-alpine (proxy /api to the api service if the UI uses a /api prefix—check vite.config.ts); pin node:22-alpine.
5. CI: python 3.12, pip install -e .[dev], ruff check src tests, pytest -q; mypy step with continue-on-error: true; ui job: npm ci, npx tsc --noEmit, npm run build.

## Verify
Run on Windows from the repo root with the existing venv: `.venv\Scripts\python -m pytest ...` (set PYTHONIOENCODING=utf-8). No pip installs, no network. `pytest -q tests/test_e2e_benchmark.py`; `docker compose -f docker/docker-compose.yml config` if docker exists (else skip); yaml.safe_load the workflow and compose files.

## Done when
Report the cause of the summary bug and files changed.
