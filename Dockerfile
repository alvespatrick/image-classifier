# CPU image (works everywhere). For GPU, see comment at the bottom.
FROM python:3.12-slim

WORKDIR /app

# System deps sometimes needed by torch wheels / image codecs
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple

COPY src/ ./src/

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1

RUN mkdir -p /app/data /app/models

# CIFAR-10 is downloaded on first run into /app/data
CMD ["python", "src/main.py", \
     "--data_path", "/app/data", \
     "--model_path", "/app/models/cifar_net.pt", \
     "--num_workers", "2"]

# GPU alternative (build with this base instead of python:3.12-slim):
# FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
# Then: pip install -r requirements.txt  (without the cpu index-url)
