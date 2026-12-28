# API i aplikacja. Dane podłącza się z zewnątrz: -v ./data:/app/data:ro
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.10.2 /uv /bin/uv
WORKDIR /app
ENV PATH=/app/.venv/bin:$PATH UV_LINK_MODE=copy MPLCONFIGDIR=/tmp/matplotlib

# biblioteki osobno: zmiana kodu nie instaluje ich od nowa
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-default-groups --group app --no-install-project --no-cache

COPY . .
RUN uv sync --locked --no-default-groups --group app --no-cache && useradd --create-home app
USER app
EXPOSE 8000 8501
CMD ["streamlit", "run", "src/fxstable/app/dashboard.py", "--server.address=0.0.0.0", "--server.headless=true"]
