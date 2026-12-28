FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

COPY requirements.txt ./
COPY ml/requirements-render.txt ./ml/requirements-render.txt

RUN pip install --no-cache-dir -r requirements.txt -r ml/requirements-render.txt

COPY . .

# Reproducibly train the UCI SMS spam pipeline inside the container image
RUN python -m ml.train --save-report

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
