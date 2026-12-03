# Python 3.13 and requirements-demo.txt match the environment that trained the Dec 2 Stage B model
# (numpy 2.5.4 has no Python 3.11 build).
FROM python:3.13.7-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MODEL_PATH=/app/models/selected_model.joblib \
    CORRIDORS_CONFIG=/app/config/beirut_corridors.json \
    SPATIAL_REPORT_PATH=/app/results/stage_c/report.json \
    EXTERNAL_VAL_PATH=/app/outputs/external_validation/validation_report.json \
    MAP_DIR=/app/serving/beirut_corridor_map

COPY requirements.txt requirements-demo.txt ./
RUN pip install --no-cache-dir -r requirements-demo.txt

COPY traffic_sensing/ ./traffic_sensing/
COPY config/beirut_corridors.json ./config/beirut_corridors.json
COPY config/spatial_benchmark_folds.json ./config/spatial_benchmark_folds.json
COPY output/beirut_graph.graphml ./output/beirut_graph.graphml
COPY map_viewer/dist/vendor/ ./map_viewer/dist/vendor/
# Published Stage B aggregates: the reference the archived scheduling decision must reproduce.
COPY results/stage_b/policy_comparison.csv ./results/stage_b/policy_comparison.csv
# Shipped serving artifacts: final Stage B model, committed Stage C report, ready-built map.
COPY models/ ./models/
COPY results/stage_c/report.json ./results/stage_c/report.json
COPY serving/ ./serving/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "traffic_sensing.api:app", "--host", "0.0.0.0", "--port", "8000"]
