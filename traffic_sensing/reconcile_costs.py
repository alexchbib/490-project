"""Reconcile local captures/expense manifests with evidenced final USD charges. Offline only."""
import argparse
import csv
import json
from pathlib import Path

from .cost_accounting import capture_manifest, expense_report, validate_manifest
from .route_candidates import write_csv


def apply_csv(manifest, path, mode):
    lookup = {row["expense_id"]: row for row in manifest["expenses"]}
    seen = set()
    with Path(path).open(newline="") as file:
        for update in csv.DictReader(file):
            key = update["expense_id"]
            if key not in lookup or key in seen:
                raise ValueError("Charge/purpose CSV has an unknown or duplicate expense ID")
            seen.add(key)
            row = lookup[key]
            if mode == "purpose":
                row["purpose"] = update["purpose"]
            else:
                if not update.get("final_usd", "").strip():
                    continue  # An untouched template is missing evidence, never a zero charge.
                if update.get("currency") != "USD" or update.get("includes_all_components") not in {"true", "false"}:
                    raise ValueError("Final charges require USD currency and true/false includes_all_components")
                if row.get("final_usd") is not None:
                    raise ValueError("Expense already has a final charge; make a reviewed manifest revision explicitly")
                row.update(final_usd=update["final_usd"], final_evidence=update["final_evidence"],
                           includes_all_components=update["includes_all_components"] == "true",
                           credits_usd=update.get("credits_usd") or "0")
    return validate_manifest(manifest)


def reconcile(manifest, output, charges=None, purposes=None, coverage_complete=False):
    manifest = validate_manifest(manifest)
    if purposes:
        manifest = apply_csv(manifest, purposes, "purpose")
    if charges:
        manifest = apply_csv(manifest, charges, "charge")
    if coverage_complete:
        manifest["coverage_complete"] = True
    report = expense_report(manifest)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "expenses.json").write_text(json.dumps(manifest, indent=2))
    (output / "report.json").write_text(json.dumps(report, indent=2))
    fields = ["expense_id", "provider", "run_id", "incurred_at", "kind", "purpose", "status", "reserved_usd",
              "reported_usd", "final_usd", "credits_usd", "includes_all_components", "final_evidence"]
    write_csv(output / "expenses.csv", fields, [{key: row.get(key) for key in fields} for row in manifest["expenses"]])
    write_csv(output / "final_charges_template.csv", ["expense_id", "currency", "final_usd", "credits_usd", "includes_all_components", "final_evidence"],
        [{"expense_id": row["expense_id"], "currency": "USD", "final_usd": "", "credits_usd": "0",
          "includes_all_components": "false", "final_evidence": ""} for row in manifest["expenses"]])
    write_csv(output / "purpose_assignments_template.csv", ["expense_id", "purpose"],
              [{"expense_id": row["expense_id"], "purpose": row["purpose"]} for row in manifest["expenses"]])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--captures", type=Path)
    source.add_argument("--manifest", type=Path, help="Previous expenses.json or reviewed manifest including separate overhead")
    parser.add_argument("--final-charges", type=Path, help="Filled final_charges_template.csv; USD amounts before credits")
    parser.add_argument("--purposes", type=Path, help="Filled purpose_assignments_template.csv")
    parser.add_argument("--coverage-complete", action="store_true", help="Declare all applicable expenses/components for this scope have been included")
    parser.add_argument("--output", type=Path, default=Path("outputs/cost_reconciliation"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory; saved ledgers are not overwritten")
    try:
        manifest = capture_manifest(args.captures) if args.captures else json.loads(args.manifest.read_text())
        report = reconcile(manifest, args.output, args.final_charges, args.purposes, args.coverage_complete)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Cost reconciliation failed: {error}\n")
    total = report["all_expenses"]
    print(f"{total['expense_count']} distinct expenses; {total['unreconciled_expense_count']} unreconciled; "
          f"{report['unassigned_expense_count']} purpose-unassigned.")
    print(f"Known preliminary subtotal: ${total['known_preliminary_usd']}; complete final gross: {total['reconciled_gross_usd']}.")
    print(f"Saved {args.output}. Offline only; no provider requests or reservation releases.")


if __name__ == "__main__":
    main()
