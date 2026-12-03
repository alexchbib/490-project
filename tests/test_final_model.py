"""The shipped final Stage B model, its manifest, the ready-built serving map and the no-retrain default."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock
import warnings

import joblib

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "selected_model.joblib"
MANIFEST = ROOT / "models" / "selected_model.json"
SERVING_MAP = ROOT / "serving" / "beirut_corridor_map"
BUDGETS = ("0.1", "0.2", "0.35", "0.5", "0.75", "1.0")
OPERATING_POLICIES = {"optimized_ml", "optimized_fixed", "peak_hour", "optimized_oldest_first", "historical_change"}


def manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def demo_pins() -> dict[str, str]:
    pins = {}
    for line in (ROOT / "requirements-demo.txt").read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\s*([A-Za-z0-9_.-]+)==([^\s#]+)", line)
        if match:
            pins[match.group(1).lower()] = match.group(2)
    return pins


class ShippedModelTest(unittest.TestCase):
    def test_checksum_matches_manifest(self) -> None:
        self.assertEqual(manifest()["file"], MODEL.name)
        self.assertEqual(hashlib.sha256(MODEL.read_bytes()).hexdigest(), manifest()["sha256"])

    def test_bundle_metadata_matches_manifest_and_config(self) -> None:
        bundle = joblib.load(MODEL)
        expected = manifest()
        for key in ("candidate_id", "model_family", "feature_set", "train_before", "test_from",
                    "corridors_version", "graph_version"):
            self.assertEqual(bundle[key], expected[key], key)
        config = json.loads((ROOT / "config" / "beirut_corridors.json").read_text(encoding="utf-8"))
        self.assertEqual(bundle["corridors_version"], config["corridors_version"])
        self.assertEqual(bundle["graph_version"], config["graph_version"])

    def test_demo_requirements_pin_the_training_versions(self) -> None:
        pins = demo_pins()
        for package, version in manifest()["trained_with"].items():
            if package == "python":
                continue
            self.assertEqual(pins.get(package), version, package)
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn(f"FROM python:{manifest()['trained_with']['python']}-slim", dockerfile)

    def test_loads_without_warnings_in_the_pinned_environment(self) -> None:
        installed = {package: importlib.metadata.version(package)
                     for package in manifest()["trained_with"] if package != "python"}
        mismatched = {p: v for p, v in installed.items() if v != manifest()["trained_with"][p]}
        if mismatched:
            self.skipTest(f"environment differs from requirements-demo.txt: {mismatched}")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            bundle = joblib.load(MODEL)
        self.assertEqual(type(bundle["estimator"]).__name__, "HistGradientBoostingClassifier")


class ServingArtifactsTest(unittest.TestCase):
    def test_archived_decision_uses_the_shipped_model_at_every_budget(self) -> None:
        decision = json.loads((SERVING_MAP / "scheduling_decision.json").read_text(encoding="utf-8"))
        self.assertEqual(decision["stage_b_model"]["sha256"], manifest()["sha256"])
        self.assertEqual(decision["stage_b_model"]["candidate_id"], manifest()["candidate_id"])
        self.assertEqual(decision["default_policy"], "optimized_ml")
        self.assertEqual(set(decision["decisions"]), set(BUDGETS))
        for budget in BUDGETS:
            self.assertEqual(set(decision["decisions"][budget]), OPERATING_POLICIES, budget)

    def test_shipped_map_files_exist_and_carry_no_local_paths(self) -> None:
        from traffic_sensing.prepare_demo import COMPARED_FILES
        for name in COMPARED_FILES:
            text = (SERVING_MAP / name).read_text(encoding="utf-8")
            self.assertNotRegex(text, r"[A-Za-z]:[\\/]+Users|/home/|/Users/", name)

    def test_exported_paths_are_repository_relative(self) -> None:
        from traffic_sensing.scheduling_decision import repo_relative
        self.assertEqual(repo_relative(ROOT / "results" / "stage_b" / "policy_comparison.csv"),
                         "results/stage_b/policy_comparison.csv")
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(repo_relative(Path(tmp) / "archive"), "archive")

    def test_docker_image_serves_the_shipped_artifacts(self) -> None:
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        for line in ("MODEL_PATH=/app/models/selected_model.joblib", "MAP_DIR=/app/serving/beirut_corridor_map",
                     "SPATIAL_REPORT_PATH=/app/results/stage_c/report.json", "COPY models/ ./models/",
                     "COPY serving/ ./serving/"):
            self.assertIn(line, dockerfile)
        ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
        self.assertNotIn("models/", ignored)
        self.assertNotIn("serving/", ignored)
        self.assertIn("!results/stage_c/report.json", ignored)

    def test_api_defaults_point_at_the_shipped_artifacts(self) -> None:
        overridden = [name for name in ("MODEL_PATH", "MAP_DIR", "SPATIAL_REPORT_PATH") if name in os.environ]
        if overridden:
            self.skipTest(f"overridden by the environment: {overridden}")
        from traffic_sensing import api
        self.assertEqual(api.DEFAULT_MODEL_PATH, MODEL)
        self.assertEqual(api.DEFAULT_MAP_DIR, SERVING_MAP)
        self.assertEqual(api.DEFAULT_SPATIAL_REPORT, ROOT / "results" / "stage_c" / "report.json")
        self.assertEqual(api.model_manifest_check(MODEL, api.file_sha256(MODEL))["status"], "matches_manifest")
        self.assertEqual(api.model_manifest_check(MODEL, "0" * 64)["status"], "differs_from_manifest")


class PrepareDemoTest(unittest.TestCase):
    def run_prepare(self, *extra: str) -> dict[str, mock.MagicMock]:
        from traffic_sensing import prepare_demo
        names = ("audit_saved_routes", "run_corridor_study", "run_spatial_inference",
                 "export_scheduling_decision", "export_corridor_map", "export_sweep_picker")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.multiple(
                prepare_demo, **{name: mock.DEFAULT for name in names}) as mocks:
            self.output = Path(tmp)
            self.assertEqual(prepare_demo.main(["--data-dir", tmp, "--output", tmp, "--no-compare", *extra]), 0)
        return mocks

    def test_default_does_not_retrain_and_uses_the_shipped_model(self) -> None:
        mocks = self.run_prepare()
        mocks["run_corridor_study"].assert_not_called()
        mocks["run_spatial_inference"].assert_not_called()
        self.assertEqual(mocks["export_scheduling_decision"].call_args.kwargs["model_path"], MODEL)
        self.assertEqual(mocks["export_corridor_map"].call_args.kwargs["spatial_report"],
                         ROOT / "results" / "stage_c" / "report.json")
        self.assertEqual(mocks["export_sweep_picker"].call_args.kwargs["model_path"], MODEL)

    def test_retrain_writes_elsewhere_and_serving_keeps_the_shipped_model(self) -> None:
        mocks = self.run_prepare("--retrain")
        study_dir = mocks["run_corridor_study"].call_args.kwargs["output_dir"]
        spatial_dir = mocks["run_spatial_inference"].call_args.kwargs["output_dir"]
        self.assertEqual(study_dir, self.output / "retrain" / "corridor_study")
        self.assertEqual(spatial_dir, self.output / "retrain" / "spatial_inference")
        self.assertEqual(mocks["export_scheduling_decision"].call_args.kwargs["model_path"], MODEL)

    def test_comparison_ignores_provenance_only(self) -> None:
        from traffic_sensing.prepare_demo import COMPARED_FILES, compare_serving_artifacts
        with tempfile.TemporaryDirectory() as tmp:
            new, old = Path(tmp) / "new", Path(tmp) / "old"
            new.mkdir(), old.mkdir()
            for name in COMPARED_FILES:
                (new / name).write_text("{}" if name.endswith("json") else "<html></html>", encoding="utf-8")
                (old / name).write_text("{}" if name.endswith("json") else "<html></html>", encoding="utf-8")
            (new / "scheduling_decision.json").write_text(json.dumps({"data_source": "a", "x": 1}), encoding="utf-8")
            (old / "scheduling_decision.json").write_text(json.dumps({"data_source": "b", "x": 1}), encoding="utf-8")
            self.assertEqual(set(compare_serving_artifacts(new, old).values()), {"identical"})
            (new / "index.html").write_bytes(b"<html>\r\n</html>\r\n")
            (old / "index.html").write_bytes(b"<html>\n</html>\n")
            self.assertEqual(compare_serving_artifacts(new, old)["index.html"], "identical")
            (new / "snapshots.json").write_text(json.dumps({"x": 2}), encoding="utf-8")
            (old / "index.html").unlink()
            result = compare_serving_artifacts(new, old)
            self.assertEqual(result["snapshots.json"], "different")
            self.assertEqual(result["index.html"], "missing")


if __name__ == "__main__":
    unittest.main()
