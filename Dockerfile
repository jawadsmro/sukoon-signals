FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir pandas pyarrow numpy scikit-learn scipy joblib requests fastapi uvicorn pydantic
COPY src ./src
COPY conftest.py .
# Models are trained at build time from the public datasets so the image
# is self-contained; no user text is ever baked in or stored.
RUN python -m src.ingest && python -m src.train
EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
