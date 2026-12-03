#!/bin/sh
# Reproduction route (criterion #13): rebuild the serving artifacts from the pinned collection archive
# with the shipped model, inside the same Docker image, and compare them with serving/. No retraining
# and zero provider requests. Needs read access to the repository's data-collection branch.
# Add --retrain to also rerun the Stage B study and Stage C evaluation into outputs/regenerated/retrain/.
set -eu

cd "$(dirname "$0")/.."
data_ref=1003d900a5d03f786a4ff360489bf00a7ea14a2e
archive_root=outputs/demo_reference
archive_path=data/beirut_corridors_live

if ! git cat-file -e "$data_ref:$archive_path" 2>/dev/null; then
    git fetch origin data-collection
fi
if ! git cat-file -e "$data_ref:$archive_path" 2>/dev/null; then
    echo "The pinned archive is unavailable. Use an authorized copy with prepare_demo --data-dir." >&2
    exit 1
fi

mkdir -p "$archive_root"
archive_file=$(mktemp)
trap 'rm -f "$archive_file"' EXIT
git archive --format=tar --output="$archive_file" "$data_ref" "$archive_path"
tar -xf "$archive_file" -C "$archive_root"

docker compose build
docker compose run --rm beirut-traffic-api python -m traffic_sensing.prepare_demo \
    --data-dir "$archive_root/$archive_path" --output outputs/regenerated "$@"
echo "Comparison written to outputs/regenerated/serving_comparison.json"
