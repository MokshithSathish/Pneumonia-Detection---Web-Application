FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PORT=8080
ENV PIP_DEFAULT_TIMEOUT=300

COPY requirements-cloud.txt .

RUN pip install --no-cache-dir --upgrade pip

RUN pip install --no-cache-dir --timeout 300 --retries 10 -r requirements-cloud.txt

COPY . .

EXPOSE 8080

CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 1 --timeout 180 app:app"]