FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt pyproject.toml ./
COPY src ./src
COPY scripts ./scripts
RUN pip install --no-cache-dir -r requirements.txt -e . \
    && python scripts/download_data.py
EXPOSE 8000
CMD ["uvicorn", "recommender.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
