#!/bin/sh
# Reproduction route (criterion #13): rebuild the serving artifacts from the pinned collection archive
# (map, archived decision, held-out sweep picker) with the shipped model, inside the same Docker image,
# and compare them with serving/. No retraining
# and zero provider requests. Needs a git clone that includes the public data-collection branch.
# serving/ was built in this Docker image (the reference platform). A native Windows run can differ in
# unmonitored_roads.geojson only: 2 of 14,504 roads list a different one of two tied reference legs,
# because math libraries round the bearing weight differently in the last bit.
# Add --retrain to also rerun the Stage B study and Stage C evaluation into outputs/regenerated/retrain/.
set -eu

cd "$(dirname "$0")/.."
data_ref=1003d900a5d03f786a4ff360489bf00a7ea14a2e
archive_root=outputs/demo_reference
archive_path=data/beirut_corridors_live

archive_unavailable() {
    cat >&2 <<EOF
The pinned collection archive is unavailable (branch data-collection, commit $data_ref).
It is read from this repository's git history, so this script needs a git clone (not a ZIP download)
that includes the public data-collection branch (a plain clone does; check your network if the fetch failed).
Alternatively, with a copy of the archive folder, run:
  docker compose run --rm beirut-traffic-api python -m traffic_sensing.prepare_demo \\
      --data-dir outputs/<archive folder> --output outputs/regenerated
EOF
    exit 1
}

if ! git cat-file -e "$data_ref:$archive_path" 2>/dev/null; then
    # Do not let set -e stop on a failed fetch: explain what is missing instead.
    git fetch origin data-collection || echo "git fetch of data-collection failed (see the message above)." >&2
fi
git cat-file -e "$data_ref:$archive_path" 2>/dev/null || archive_unavailable

mkdir -p "$archive_root"
archive_file=$(mktemp)
trap 'rm -f "$archive_file"' EXIT
git archive --format=tar --output="$archive_file" "$data_ref" "$archive_path"
tar -xf "$archive_file" -C "$archive_root"

docker compose build
docker compose run --rm beirut-traffic-api python -m traffic_sensing.prepare_demo \
    --data-dir "$archive_root/$archive_path" --output outputs/regenerated "$@"
echo "Comparison written to outputs/regenerated/serving_comparison.json"
