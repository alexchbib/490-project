"""Prepare region/candidate files locally. Never starts or schedules collection."""
import argparse
import csv
import json
from pathlib import Path
from .region import DEFAULT_REGION, candidate_tiles, load_region, tile_xy

VIEW_REGION = Path(__file__).resolve().parent.parent / "map_viewer/dist/data/region.geojson"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", type=Path, default=DEFAULT_REGION)
    parser.add_argument("--zoom", type=int, choices=range(10, 19), default=17)
    parser.add_argument("--output", type=Path, default=Path("outputs/region_plan"))
    parser.add_argument("--viewer-region", type=Path, default=VIEW_REGION)
    args = parser.parse_args()
    data = load_region(args.region)
    tiles = candidate_tiles(data, args.zoom)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "candidate_tiles.csv").open("w", newline="") as file:
        fields = [k for k in tiles[0] if k != "bounds"]
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(tiles)
    seeds = []
    for feature in data["features"]:
        if feature.get("properties", {}).get("role") != "landmark":
            continue
        lon, lat = feature["geometry"]["coordinates"]
        x, y = tile_xy(lat, lon, args.zoom)
        seeds.append({"area": feature["id"], "name": feature["properties"]["name"],
                      "tile_id": f"{args.zoom}/{x}/{y}",
                      "actor_input": {"lat": str(lat), "lon": str(lon), "zoom": args.zoom, "radius": 0, "seconds": -1}})
    summary = {"region": data["metadata"]["name"], "zoom": args.zoom,
        "candidate_tile_count": len(tiles), "full_grid_sweep_tile_units": len(tiles),
        "landmark_seed_tiles": len({s["tile_id"] for s in seeds}), "seeds": seeds,
        "executed": False,
        "limitations": ["Draft planning envelope, not an exact administrative/coastline boundary",
            "Candidate grid is not optimized or filtered to roads; it can include sea/empty tiles",
            "A seed is one tile near a named place, not coverage of that entire neighborhood",
            "Actual tile costs, road coverage and freshness require measured captures"]}
    (args.output / "plan.json").write_text(json.dumps(summary, indent=2))
    args.viewer_region.parent.mkdir(parents=True, exist_ok=True)
    args.viewer_region.write_text(json.dumps(data, indent=2))
    print(f"Prepared {len(tiles)} candidate tiles at zoom {args.zoom}; no collection started.")
    print(f"Landmark pilot: {summary['landmark_seed_tiles']} distinct single tiles, not full regional coverage.")
    print(f"Plan: {(args.output / 'plan.json').resolve()}")


if __name__ == "__main__":
    main()
