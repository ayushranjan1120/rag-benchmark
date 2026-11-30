FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/opt/hf STORE_BACKEND=azure
WORKDIR /app
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN grep -viE '^(locust|pytest)' requirements.txt > /tmp/r.txt && pip install -r /tmp/r.txt
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('BAAI/bge-base-en-v1.5'); CrossEncoder('BAAI/bge-reranker-base')"
COPY src ./src
COPY tools ./tools
COPY web ./web
COPY eval/corpus ./eval/corpus
COPY eval/qa.json ./eval/qa.json
RUN mkdir -p eval/results obsidian_vault/02-Benchmarks && useradd -m app && chown -R app /app
USER app
EXPOSE 8000
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
