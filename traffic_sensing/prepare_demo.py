"""Regenerate the serving artifacts offline, without retraining, and compare them with the shipped ones.

Default (no training, zero provider requests):
  route-geometry audit -> archived Stage B decision with the final model (models/selected_model.joblib)
  -> interactive map using the committed Stage C report (results/stage_c/report.json).
  -> held-out sweep picker (every test sweep x budget, ML vs fixed rotation, with ground truth).
The map is written to <output>/beirut_corridor_map and compared with serving/beirut_corridor_map;
the sweep picker is written to <output>/sweep_picker.json and compared with serving/sweep_picker.json.

--retrain additionally reruns the Stage B study and the Stage C evaluation into <output>/retrain/.
Serving never uses that retrained model: retraining is not bit-identical across machines.
"""

import argparse
import json
from pathlib import Path
import sys

from .corridor_audit import audit_saved_routes
from .corridor_map_export import export_corridor_map
from .corridor_study import DEFAULT_CORRIDORS_CONFIG, run_corridor_study
from .road_graph import DEFAULT_GRAPH
from .scheduling_decision import DEFAULT_PUBLISHED, export_scheduling_decision
from .spatial_inference import run_spatial_inference
from .sweep_picker import export_sweep_picker

DEMO_DATA_REF = "1003d900a5d03f786a4ff360489bf00a7ea14a2e"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = REPO_ROOT / "models" / "selected_model.joblib"
DEFAULT_SPATIAL_REPORT = REPO_ROOT / "results" / "stage_c" / "report.json"
SHIPPED_MAP = REPO_ROOT / "serving" / "beirut_corridor_map"
SHIPPED_SWEEPS = REPO_ROOT / "serving" / "sweep_picker.json"
COMPARED_FILES = ("snapshots.json", "scheduling_decision.json", "latest_corridors.geojson",
                  "unmonitored_roads.geojson", "index.html")
# Fields that record where inputs were read from, not what was computed.
PROVENANCE_FIELDS = ("data_source", "published_reference")


def compare_file(new: Path, old: Path) -> str:
    """JSON documents compared without provenance fields; other files as text with any line endings."""
    if not new.is_file() or not old.is_file():
        return "missing"
    if new.suffix in (".json", ".geojson"):
        new_doc = json.loads(new.read_text(encoding="utf-8"))
        old_doc = json.loads(old.read_text(encoding="utf-8"))
        for field in PROVENANCE_FIELDS:
            new_doc.pop(field, None)
            old_doc.pop(field, None)
        same = new_doc == old_doc
    else:
        # Same text regardless of the platform's line endings (git checks serving/ out with LF).
        same = new.read_bytes().replace(b"\r\n", b"\n") == old.read_bytes().replace(b"\r\n", b"\n")
    return "identical" if same else "different"


def compare_serving_artifacts(regenerated: Path, shipped: Path) -> dict[str, str]:
    """File-by-file comparison of a regenerated map directory with the shipped one."""
    return {name: compare_file(Path(regenerated) / name, Path(shipped) / name) for name in COMPARED_FILES}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--git-ref", default=DEMO_DATA_REF)
    source.add_argument("--data-dir", type=Path, help="Authorized local copy of the pinned archive")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Stage B model used for the decision")
    parser.add_argument("--published", type=Path, default=DEFAULT_PUBLISHED,
                        help="Published Stage B policy comparison the decision must reproduce")
    parser.add_argument("--spatial-report", type=Path, default=DEFAULT_SPATIAL_REPORT)
    parser.add_argument("--compare-with", type=Path, default=SHIPPED_MAP,
                        help="Shipped map directory to compare the regenerated one with")
    parser.add_argument("--compare-sweeps", type=Path, default=SHIPPED_SWEEPS,
                        help="Shipped sweep picker file to compare the regenerated one with")
    parser.add_argument("--no-compare", action="store_true")
    parser.add_argument("--retrain", action="store_true",
                        help="Also rerun the Stage B study and Stage C evaluation into <output>/retrain/ "
                             "(not used for serving)")
    args = parser.parse_args(argv)

    git_ref = None if args.data_dir else args.git_ref
    inputs = {"config_path": DEFAULT_CORRIDORS_CONFIG, "data_dir": args.data_dir, "git_ref": git_ref}
    audit = args.output / "demo_audit" / "routes.csv"
    map_dir = args.output / "beirut_corridor_map"
    try:
        print("Auditing saved route geometry", flush=True)
        audit_saved_routes(DEFAULT_CORRIDORS_CONFIG, DEFAULT_GRAPH, audit, data_dir=args.data_dir, git_ref=git_ref)
        if args.retrain:
            retrain = args.output / "retrain"
            print(f"Retraining Stage B into {retrain / 'corridor_study'} (not used for serving)", flush=True)
            run_corridor_study(**inputs, output_dir=retrain / "corridor_study", route_audit=audit)
            print(f"Re-evaluating Stage C into {retrain / 'spatial_inference'} (not used for serving)", flush=True)
            run_spatial_inference(**inputs, output_dir=retrain / "spatial_inference", route_audit_path=audit)
        print(f"Exporting the archived Stage B decision with {args.model}", flush=True)
        decision = args.output / "scheduling_decision.json"
        try:
            export_scheduling_decision(
                **inputs, route_audit=audit, model_path=args.model,
                published_policy_comparison=args.published, output_path=decision,
            )
        except (OSError, ValueError) as error:
            print(f"No archived decision exported ({error}); the map will say so.", flush=True)
            decision = None
        print("Exporting the interactive map", flush=True)
        export_corridor_map(**inputs, output_dir=map_dir, spatial_report=args.spatial_report, route_audit=audit,
                            policy_comparison=args.published, scheduling_decision=decision)
    except (OSError, ValueError) as error:
        parser.error(f"{error}. Fetch the pinned collection archive or supply an authorized local copy with --data-dir.")
    sweeps = args.output / "sweep_picker.json"
    print(f"Exporting the held-out sweep picker with {args.model}", flush=True)
    try:
        export_sweep_picker(**inputs, route_audit=audit, model_path=args.model,
                            published_policy_comparison=args.published, output_path=sweeps)
    except ValueError as error:
        print(f"Sweep picker not written: {error}", flush=True)

    if args.no_compare:
        return 0
    comparison = compare_serving_artifacts(map_dir, args.compare_with)
    comparison["sweep_picker.json"] = compare_file(sweeps, args.compare_sweeps)
    (args.output / "serving_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(f"Comparison with {args.compare_with}:", flush=True)
    for name, status in comparison.items():
        print(f"  {name}: {status}", flush=True)
    return 0 if all(status == "identical" for status in comparison.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
