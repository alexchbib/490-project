#!/bin/sh
# Fast start: build and serve the shipped final model and ready-built map. No retraining, no data
# download, zero provider requests. Equivalent to: docker compose up --build
set -eu

cd "$(dirname "$0")/.."
docker compose up --build
