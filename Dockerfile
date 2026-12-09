# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

# Shared libraries required by opencv-python (a pipecat[webrtc] dependency)
# that the slim image lacks.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libatomic1 libgl1 libglib2.0-0 libxcb1 \
        tesseract-ocr tesseract-ocr-eng tesseract-ocr-spa tesseract-ocr-por \
        git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# System libraries required by headless Chrome (Playwright E2E).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libnss3 libnspr4 libatk1.0-0 libatk-bridge2.0-0 libcups2 libdrm2 \
        libxkbcommon0 libatspi2.0-0 libxcomposite1 libxdamage1 libxfixes3 \
        libxrandr2 libgbm1 libasound2 libpango-1.0-0 libcairo2 libxext6 \
        libxi6 libxtst6 fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock ./
# The dev group is installed on purpose: this image is the supported test bed,
# not a slim production artifact (compose bind-mounts ./tests into it and the
# container half of `make test` runs here). Building --no-dev used to leave
# pytest/ruff/pyright present only as a side effect of the playwright step
# below, which pulls the full group because it omits --no-dev -- so the test
# tooling was undeclared and one `uv sync --no-dev` away from vanishing.
RUN uv sync --frozen --no-install-project --extra emotion

# Pin both the NLTK data commit and the punkt_tab SHA-256 in its package index.
ENV NLTK_DATA=/usr/local/share/nltk_data
ADD --checksum=sha256:e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106 https://raw.githubusercontent.com/nltk/nltk_data/4f15a3d89eefe9748ec1c05be495d91289197155/packages/tokenizers/punkt_tab.zip /tmp/punkt_tab.zip
RUN /app/.venv/bin/python -m zipfile -e /tmp/punkt_tab.zip "$NLTK_DATA/tokenizers" \
    && chmod -R a+rX "$NLTK_DATA" \
    && rm /tmp/punkt_tab.zip \
    && /app/.venv/bin/python -c 'import nltk, os; nltk.data.path[:] = [os.environ["NLTK_DATA"]]; assert nltk.sent_tokenize("Dr. Smith left. She returned.") == ["Dr. Smith left.", "She returned."]'

COPY . .
RUN uv sync --frozen --extra emotion
# Keep the built manifest identity outside Compose's live manifest mounts.
RUN sha256sum pyproject.toml uv.lock > /usr/local/share/therapy-image-manifests.sha256

# Real Google Chrome: Chromium has no Google API keys, so FCM/Web Push
# registration fails (AC-8a/8b).
RUN uv run --frozen playwright install --with-deps chrome

EXPOSE 8000
# The watchdog supervises uvicorn: restarts it on crash AND on a hung event
# loop (health probe failures) — docker restart policies only cover exits.
# --frozen, not --locked: the server must boot from the lock as-is. pyproject
# and uv.lock are bind-mounted read-only, and a staleness check here would
# take the SUT down over a lock a developer had not regenerated yet. The
# check targets in the Makefile use --locked, where a loud failure is wanted.
CMD ["uv", "run", "--frozen", "python", "scripts/watchdog.py"]
