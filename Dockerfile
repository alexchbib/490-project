FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/outputs/corridor_study_nov28/selected_model.joblib \
    CORRIDORS_CONFIG=/app/config/beirut_corridors.json \
    SPATIAL_REPORT_PATH=/app/outputs/spatial_inference/report.json \
    EXTERNAL_VAL_PATH=/app/outputs/external_validation/validation_report.json \
    MAP_DIR=/app/outputs/beirut_corridor_map

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY traffic_sensing/ ./traffic_sensing/
COPY config/beirut_corridors.json ./config/beirut_corridors.json
COPY outputs/corridor_study_nov28/selected_model.joblib ./outputs/corridor_study_nov28/selected_model.joblib
COPY outputs/spatial_inference/report.json ./outputs/spatial_inference/report.json
COPY outputs/external_validation/validation_report.json ./outputs/external_validation/validation_report.json
COPY outputs/beirut_corridor_map/ ./outputs/beirut_corridor_map/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "traffic_sensing.api:app", "--host", "0.0.0.0", "--port", "8000"]
