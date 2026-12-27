FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY preplens ./preplens

# Run as a non-root user
RUN useradd -m appuser && mkdir -p /app/chroma_db && chown -R appuser /app
USER appuser

# Download the embedding model at build time so the first request is not slow
RUN python -c "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction; DefaultEmbeddingFunction()(['warm-up'])"

EXPOSE 8000
CMD ["uvicorn", "preplens.api:app", "--host", "0.0.0.0", "--port", "8000"]
