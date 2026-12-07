FROM python:3.11-slim
WORKDIR /workspace
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN mkdir -p data/raw data/processed models
CMD ["uvicorn","app.api.main:app","--host","0.0.0.0","--port","8000"]
