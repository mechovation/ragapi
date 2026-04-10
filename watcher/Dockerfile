FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir watchdog httpx pymupdf pandas
COPY watcher.py .
CMD ["python", "watcher.py"]
