FROM python:3.13-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY assaybench ./assaybench
COPY tasks ./tasks
COPY tests ./tests
COPY data ./data

RUN pip install --no-cache-dir -e ".[dev,anthropic]"

# The snapshot is committed, so this image runs the full loop with no network.
CMD ["assaybench", "run", "--agent", "react", "--model", "fake:deterministic", \
     "--tasks", "all", "--seed", "0"]
