# MLflow tracking server + model registry, with the PostgreSQL driver.
# Keep the version equal to the client version the app image installs.
FROM python:3.11-slim
RUN pip install --no-cache-dir "mlflow==3.18.0" "psycopg2-binary>=2.9"
EXPOSE 5000
