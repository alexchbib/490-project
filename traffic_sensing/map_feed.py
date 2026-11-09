"""Publish latest usable local traffic captures to the static viewer; no network calls."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from .collected import normalize_traffic, read_capture, timestamp

DEFAULT_FEED = Path(__file__).resolve().parent.parent / "map_viewer/dist/data/latest.geojson"


def build_feed(captures):
    areas, skipped = {}, []
    for metadata_path in sorted(Path(captures).glob("*.metadata.json")):
        path = metadata_path.with_name(metadata_path.name.replace(".metadata.json", ".json"))
        if not path.exists():
            continue
        try:
            raw, metadata, started, available = read_capture(path)
            if metadata.get("actor", "").replace("/", "~") != "romy~google-maps-traffic-scraper":
                continue
            if metadata.get("status") not in (None, "SUCCEEDED"):
                continue
            rows, _ = normalize_traffic(raw, metadata)
            if not rows:
                skipped.append({"capture": path.name, "reason": "No usable intervals"})
                continue
            area = rows[0]["action_id"]
            order = (started, available, path.name)
            if area not in areas or order > areas[area]["order"]:
                areas[area] = {"order": order, "rows": rows}
        except (ValueError, KeyError, TypeError, OSError) as error:
            skipped.append({"capture": path.name, "reason": str(error)[:300]})
    if not areas:
        raise ValueError("No usable local traffic capture found; no existing map feed was replaced")
    latest, ambiguous = {}, set()
    for area in areas.values():
        for row in area["rows"]:
            key = row["interval_id"]
            order = (timestamp(row["capture_at"]), timestamp(row["available_at"]))
            old = latest.get(key)
            if old is None or order > old[0]:
                latest[key] = (order, row)
                ambiguous.discard(key)
            elif order == old[0] and old[1]["speed_level"] != row["speed_level"]:
                ambiguous.add(key)
    features = []
    for key, (_, row) in sorted(latest.items()):
        if key in ambiguous:
            continue
        features.append({"type": "Feature", "id": key, "geometry": json.loads(row["geometry"]),
            "properties": {"name": key, "speed_level": row["speed_level"],
                "collected_at": row["capture_at"], "available_at": row["available_at"],
                "direction": row["direction"], "source": row["source"], "action_id": row["action_id"]}})
    if not features:
        raise ValueError("All usable intervals conflict; no existing map feed was replaced")
    metadata = {"source": "Local Apify traffic captures", "area_count": len(areas),
                "interval_count": len(features), "provider_observation_time_verified": False,
                "latest_collection_at": max(row["capture_at"] for _, row in latest.values()),
                "skipped_captures": skipped,
                "note": "Collection times are not source observation times. Latest usable snapshot per area; no traffic is predicted."}
    payload = {"type": "FeatureCollection", "metadata": metadata, "features": features}
    revision = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    payload["metadata"]["revision"] = revision
    payload["metadata"]["published_at"] = datetime.now(timezone.utc).isoformat()
    return payload


def publish_latest(captures=Path("outputs/captures"), output=DEFAULT_FEED):
    payload = build_feed(captures)
    output = Path(output)
    if output.exists():
        try:
            old = json.loads(output.read_text())
            if old.get("metadata", {}).get("revision") == payload["metadata"]["revision"]:
                return old
        except (ValueError, OSError):
            pass
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=output.parent, prefix=".latest-", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            json.dump(payload, file, indent=2)
        os.replace(temporary, output)  # Readers see either the complete old or new feed.
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, default=Path("outputs/captures"))
    parser.add_argument("--output", type=Path, default=DEFAULT_FEED)
    args = parser.parse_args()
    try:
        feed = publish_latest(args.captures, args.output)
    except (ValueError, OSError) as error:
        parser.exit(1, str(error) + "\n")
    print(f"Published {len(feed['features'])} intervals from {feed['metadata']['area_count']} areas to {args.output.resolve()}")


if __name__ == "__main__":
    main()
