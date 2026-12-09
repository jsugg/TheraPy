FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV UV_NO_CACHE=1
WORKDIR /probe

RUN uv pip install --system aiortc==1.14.0 aioice==0.10.2 cryptography==49.0.0 pyopenssl==26.3.0

COPY relay_probe.py /probe/relay_probe.py
COPY pwa_proxy.py /probe/pwa_proxy.py
COPY turn_edge.py /probe/turn_edge.py

CMD ["python", "-c", "import time; time.sleep(86400)"]
