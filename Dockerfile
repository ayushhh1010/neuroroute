# NeuroRoute demo server (API + built React app) for a GPU-less host such as Render's free plan.
# Runs the "hosted" profile: every tier is a free-tier API (Gemini / Groq), no Ollama.
#
#   docker build -t neuroroute .
#   docker run -p 10000:10000 -e GROQ_API_KEY -e GEMINI_API_KEY neuroroute
#
# The BM25 corpus is not in git (39 MB). The corpus stage rebuilds it from HotpotQA, checks it
# against the hash of the corpus the evaluation used (data/corpus.sha256), and prebuilds the
# index, so a 0.1-CPU / 512 MB instance loads it in seconds instead of building it at start-up.

# ---- 1. React app -------------------------------------------------------------------------
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# ---- shared Python base -------------------------------------------------------------------
FROM python:3.11-slim-bookworm AS base
COPY --from=ghcr.io/astral-sh/uv:0.9.7 /uv /bin/uv
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app

# ---- 2. corpus + prebuilt BM25 index (build-time only; the eval group stays out of the image) --
# The corpus download (~7 min) comes before any project source, so code or docs edits reuse it.
FROM base AS corpus
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --group eval --no-install-project
COPY eval/build_sets.py ./eval/
COPY data/corpus.sha256 ./data/
RUN uv run --no-sync python eval/build_sets.py --corpus-only
COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --group eval \
 && uv run --no-sync python -m neuroroute.retrieve.bm25 data/corpus.jsonl

# ---- 3. runtime ---------------------------------------------------------------------------
FROM base AS runtime
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev
COPY configs ./configs
COPY models ./models
COPY --from=corpus /app/data/corpus.jsonl /app/data/corpus.bm25.joblib ./data/
COPY --from=web /web/dist ./web/dist
RUN useradd --create-home --uid 10001 app && mkdir -p /app/.cache && chown -R app /app/.cache
USER app
ENV NEUROROUTE_ROOT=/app \
    NEUROROUTE_PROFILE=hosted \
    PORT=10000 \
    PATH=/app/.venv/bin:$PATH
EXPOSE 10000
CMD ["neuroroute-server"]
