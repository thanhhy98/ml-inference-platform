FROM python:3.12-slim

WORKDIR /app

COPY model/requirements.txt model-requirements.txt
RUN pip install --no-cache-dir -r model-requirements.txt fastapi uvicorn prometheus-client
COPY app.py .
COPY model/ ./model/

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8008"]