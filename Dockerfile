FROM python:3.11-slim
WORKDIR /code
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY src ./src
COPY serve ./serve
COPY artifacts ./artifacts
CMD ["sh", "-c", "uvicorn serve.app:app --host 0.0.0.0 --port ${PORT:-8000}"]