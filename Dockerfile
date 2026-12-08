# Reproducible environment for the underwriting pilot (prototype, not production).
#   docker build -t uw-pilot .
#   docker run --rm -p 8501:8501 uw-pilot                       # Streamlit UI
#   docker run --rm -p 8000:8000 uw-pilot \
#       python -m uvicorn api.app:app --host 0.0.0.0 --port 8000  # API
#   docker run --rm -v "%cd%/data/raw:/app/data/raw" uw-pilot \
#       python -m experiments.final.run_all                     # final experiments
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# OCR is optional: tesseract lets scanned pieces be read.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-fra \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install -r requirements.txt scipy pytest pillow pytesseract

COPY . .

# Demo passwords must be overridden at run time (-e AURELIA_UW_PASSWORD=...).
EXPOSE 8501 8000
CMD ["python", "-m", "streamlit", "run", "streamlit/app.py", \
     "--server.address=0.0.0.0", "--server.port=8501"]
