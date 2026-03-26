FROM python:3.10-slim

RUN apt-get update && apt-get install -y git curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN dvc init --no-scm && \
    dvc remote add -d minio s3://dvc-artifacts && \
    dvc remote modify minio endpointurl http://minio:9000 && \
    dvc remote modify minio access_key_id minioadmin && \
    dvc remote modify minio secret_access_key minioadmin

EXPOSE 80

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "80"]