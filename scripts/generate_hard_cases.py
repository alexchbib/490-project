"""Run the API checks used in the hard-case report and write the observed results."""

from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    (
        "test_predict_refresh_and_schedule",
        "Three candidates, two available calls",
        "HTTP 200, two selected, one deferred.",
    ),
    (
        "test_repeated_requests_and_failure_recovery",
        "Stale probe, then fresh probe and malformed request",
        "Abstain on the 61-minute-old probe and infer from the fresh probe. "
        "Return HTTP 422 on malformed input, with `/health` still returning HTTP 200.",
    ),
    (
        "test_startup_refuses_model_graph_mismatch",
        "Saved model declares a different road graph version",
        "Refuse API startup with a nonzero exit and a graph-version error.",
    ),
)


def main() -> int:
    sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
    from test_api_server import ApiServerTests

    tests = [ApiServerTests(method) for method, _, _ in CASES]
    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(tests))
    failures = {test.id() for test, _ in result.failures + result.errors}
    skipped = {test.id() for test, _ in result.skipped}
    lines = [
        "# API hard-case checks",
        "",
        "Generated from local Uvicorn integration tests with controlled inputs and a test model. "
        "These checks measure API behavior. They use no collection archive or live provider requests.",
        "",
        "| Case | Expected | Observed | Result |",
        "| --- | --- | --- | --- |",
    ]
    all_observed = True
    for test, (_, name, expected) in zip(tests, CASES):
        observed = getattr(test, "observed", None)
        if test.id() in failures:
            status = "Fail"
        elif test.id() in skipped or observed is None:
            status = "Unverified"
        else:
            status = "Pass"
        all_observed &= status == "Pass"
        lines.append(f"| {name} | {expected} | {observed or 'See test runner output.'} | {status} |")

    lines += ["", "Regenerate from the repository root with `python3 scripts/generate_hard_cases.py`.", ""]
    output = ROOT / "docs" / "HARD_CASES.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output.relative_to(ROOT)}")
    return 0 if result.wasSuccessful() and all_observed else 1


if __name__ == "__main__":
    raise SystemExit(main())
