"""Prepare B10 graph-cell refresh examples from versioned reference observations."""
import argparse
import json
from pathlib import Path

import pandas as pd

from .graph_features import FEATURE_SETS, build_examples
from .graph_replay import load_dataset, utc
from .region import DEFAULT_REGION, load_region
from .road_graph import DEFAULT_GRAPH, load_road_graph


def shared_weather(path=None):
    if path is None:
        return []
    rows = pd.read_csv(path).to_dict("records")
    for row in rows:
        if row.get("city") != "Beirut" or row.get("country") != "Lebanon" or utc(row["valid_at"]) > utc(row["available_at"]):
            raise ValueError("Shared weather must be normalized current Beirut/Lebanon observations")
    return rows


def prepare(dataset, output, cells_per_edge=1, weather=()):
    examples, report = build_examples(dataset, cells_per_edge, weather)
    fields = ["graph_version", "interval_id", "section_id" if report["observation_unit"] == "road_section" else "edge_id", "cell_index", "decision_at", "label_available_at",
              "cached_at", "cached_available_at", "cache_offset", "refresh_needed", "sample_weight"] + FEATURE_SETS["weather"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    frame = pd.DataFrame(examples, columns=fields)
    frame.to_csv(output / "examples.csv", index=False)
    report["changed_fraction"] = float(frame.refresh_needed.mean()) if len(frame) else None
    report["weather_missing_fraction"] = float(frame.weather_missing.mean()) if len(frame) else None
    report["observed_local_days"] = int(pd.to_datetime(frame.decision_at, utc=True).dt.tz_convert("Asia/Beirut").dt.date.nunique()) if len(frame) else 0
    (output / "report.json").write_text(json.dumps(report, indent=2))
    return frame, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--region", type=Path, default=DEFAULT_REGION)
    parser.add_argument("--weather", type=Path, help="Normalized shared Beirut weather CSV")
    parser.add_argument("--cells-per-edge", "--cells-per-unit", dest="cells_per_edge", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("outputs/graph_examples"))
    args = parser.parse_args()
    try:
        dataset = load_dataset(load_road_graph(args.graph), load_region(args.region), args.dataset)
        _, report = prepare(dataset, args.output, args.cells_per_edge, shared_weather(args.weather))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Graph preparation failed: {error}\n")
    print(f"Prepared {report['examples']} examples across {report['observed_local_days']} days; {report['data_mode']}.")


if __name__ == "__main__":
    main()
