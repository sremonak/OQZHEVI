# OQZHEVI Hugging Face Space — free CPU Docker space.
# HF routes traffic to port 8080 (required).
FROM python:3.11-slim

WORKDIR /app

# CPU-only torch keeps the image smaller and free-tier friendly.
RUN pip install --no-cache-dir torch \
    --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" httpx \
    tokenizers numpy

# Source (app/, oqzhevi/, config/) — .dockerignore keeps bulk out.
COPY . /app

# Owner uploads checkpoint_latest.pt into the Space files (README card
# documents the one-time step). Missing file => honest 503
# "MODEL NOT TRAINED YET", never a third-party fallback.
ENV OQZHEVI_CHECKPOINT=/app/checkpoint_latest.pt

EXPOSE 8080
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
