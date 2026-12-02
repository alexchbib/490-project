"""Build the demo artifacts offline from the pinned reference archive or an authorized local copy."""

import argparse
from pathlib import Path

from .corridor_audit import audit_saved_routes
from .corridor_map_export import export_corridor_map
from .corridor_study import DEFAULT_CORRIDORS_CONFIG, run_corridor_study
from .road_graph import DEFAULT_GRAPH
from .spatial_inference import run_spatial_inference


DEMO_DATA_REF = "1003d900a5d03f786a4ff360489bf00a7ea14a2e"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--git-ref", default=DEMO_DATA_REF)
    source.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    git_ref = None if args.data_dir else args.git_ref
    inputs = {"config_path": DEFAULT_CORRIDORS_CONFIG, "data_dir": args.data_dir, "git_ref": git_ref}
    audit = args.output / "demo_audit" / "routes.csv"
    spatial = args.output / "spatial_inference"
    try:
        print("Auditing saved route geometry", flush=True)
        audit_saved_routes(DEFAULT_CORRIDORS_CONFIG, DEFAULT_GRAPH, audit, data_dir=args.data_dir, git_ref=git_ref)
        print("Training and replaying the Stage B scheduler", flush=True)
        run_corridor_study(**inputs, output_dir=args.output / "corridor_study", route_audit=audit)
        print("Evaluating Stage C estimators", flush=True)
        run_spatial_inference(**inputs, output_dir=spatial, route_audit_path=audit)
        print("Exporting the interactive map", flush=True)
        export_corridor_map(**inputs, output_dir=args.output / "beirut_corridor_map",
                            spatial_report=spatial / "report.json", route_audit=audit,
                            policy_comparison=args.output / "corridor_study" / "policy_comparison.csv")
    except (OSError, ValueError) as error:
        parser.error(f"{error}. Fetch the pinned collection archive or supply an authorized local copy with --data-dir.")


if __name__ == "__main__":
    main()
