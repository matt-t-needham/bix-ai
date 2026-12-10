# Multi-stage build with a pre-deploy test gate.
#
#   frontend — typechecks, tests and builds frontend/ (Vite) into /fe/dist
#   base     — runtime deps + source (shared by test and runtime)
#   test     — adds pytest and runs the suite; a failure here FAILS the build.
#              It also needs the frontend stage's marker, so `--target test`
#              gates on both suites.
#   runtime  — the lean production image; depends on `test` via COPY --from so a
#              normal `docker compose build ai-router` is forced to run the tests
#              first, and takes the built dist from `frontend`. pytest and node
#              are NOT present in the final image.

# ── Frontend ──────────────────────────────────────────────────────────────────
FROM node:22-alpine AS frontend
WORKDIR /fe
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run typecheck && npm test && npm run build && touch /fe/.frontend-passed

FROM python:3.12-slim AS base
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir pip==26.2.2 && pip install --no-cache-dir -r requirements.txt
COPY . .
RUN mkdir -p logs data

# ── Test gate ─────────────────────────────────────────────────────────────────
FROM base AS test
COPY --from=frontend /fe/.frontend-passed /app/.frontend-passed
RUN pip install --no-cache-dir pytest==8.3.4
RUN python -m pytest -q
RUN touch /app/.tests-passed

# ── Runtime ───────────────────────────────────────────────────────────────────
FROM base AS runtime
# This COPY makes `runtime` depend on `test`, so the build cannot succeed unless
# the test stage (and therefore the suite) passed. The marker file is inert.
COPY --from=test /app/.tests-passed /app/.tests-passed
COPY --from=frontend /fe/dist /app/frontend/dist
# Build identity for GET /version. Declared this late in the stage on purpose:
# a new sha only invalidates these cheap trailing layers, never the pip/test ones.
ARG GIT_SHA=unknown
ARG BUILT_AT=unknown
ENV GIT_SHA=${GIT_SHA} \
    BUILT_AT=${BUILT_AT}
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')" || exit 1
# One worker: Pro runs' MCP tokens live in this process (apptools._runs).
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
