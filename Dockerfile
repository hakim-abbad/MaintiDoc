# Image unique des services Python de MaintiDoc : API, serveur MCP, Streamlit, bot, MLflow.
# Chaque service de compose.yaml lance une commande différente sur cette même image :
# une seule construction, des versions identiques partout.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# tesseract-ocr-fra : OCR de secours pour les pages scannées ; git : commit affiché par /version.
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-fra git \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dépendances d'abord (couche mise en cache tant que requirements.txt ne change pas).
# torch : version CPU (l'inférence lourde est faite par Ollama). fastembed sans ses
# dépendances, à cause d'une contrainte huggingface-hub incompatible (voir README).
COPY requirements.txt .
RUN grep -v -E '^(torch|fastembed)==' requirements.txt > /tmp/requirements-docker.txt \
 && pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 \
 && pip install -r /tmp/requirements-docker.txt \
 && pip install onnxruntime==1.32.0 py_rust_stemmers==0.1.8 mmh3==5.3.2 loguru==0.8.0 \
 && pip install --no-deps fastembed==0.9.1

COPY scripts scripts
COPY prompts prompts
COPY data/corpus/sources.csv data/corpus/sources.csv

# Le code tourne sans les droits root.
RUN useradd --create-home --uid 1000 maintidoc \
 && mkdir -p data extraits .modeles mlruns \
 && chown -R maintidoc:maintidoc /app
USER maintidoc

ARG COMMIT=inconnu
ENV MAINTIDOC_COMMIT=$COMMIT

EXPOSE 8000 8501 23000 5000
CMD ["python", "-m", "uvicorn", "api:app", "--app-dir", "scripts", "--host", "0.0.0.0", "--port", "8000"]
