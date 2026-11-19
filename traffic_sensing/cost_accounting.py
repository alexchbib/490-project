"""Offline USD expense reconciliation. Reservations and preliminary usage are not bills."""
from collections import Counter
from copy import deepcopy
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path

from .observation_time import as_utc

KINDS = {"traffic", "weather", "compute", "transfer", "storage", "other"}
PURPOSES = {"operating", "reference", "unassigned"}
TERMINAL = {"SUCCEEDED", "FAILED", "TIMED-OUT", "ABORTED", "CANCELLED", "SETTLED"}


def money(value, optional=False):
    if optional and value in (None, ""):
        return None
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError("USD amounts require finite nonnegative decimal values") from None
    if not amount.is_finite() or amount < 0:
        raise ValueError("USD amounts require finite nonnegative decimal values")
    return amount


def validate_manifest(raw):
    if (raw.get("schema_version") != 1 or raw.get("currency") != "USD"
            or raw.get("data_mode") != "recorded_expenses" or type(raw.get("coverage_complete", False)) is not bool):
        raise ValueError("Expense manifest requires schema 1, USD, recorded_expenses and explicit boolean coverage")
    rows, ids, runs = [], set(), set()
    for source in raw["expenses"]:
        row = deepcopy(source)
        key = row.get("expense_id")
        if not isinstance(key, str) or not key.strip() or key in ids:
            raise ValueError("Expense IDs must be nonempty and unique")
        if row.get("kind") not in KINDS or row.get("purpose") not in PURPOSES:
            raise ValueError("Expense kind/purpose is invalid")
        if not isinstance(row.get("provider"), str) or not row["provider"].strip():
            raise ValueError("Expense provider is required")
        if row.get("run_id"):
            run = (row["provider"], row["run_id"])
            if run in runs:
                raise ValueError("One aggregate expense per provider/run; do not add included components again")
            runs.add(run)
        row["incurred_at"] = as_utc(row["incurred_at"]).isoformat()
        for field in ("reserved_usd", "reported_usd", "final_usd"):
            value = money(row.get(field), optional=True)
            row[field] = str(value) if value is not None else None
        credits = money(row.get("credits_usd", "0"))
        row["credits_usd"] = str(credits)
        complete = row.get("includes_all_components", False)
        if type(complete) is not bool:
            raise ValueError("includes_all_components must be an explicit boolean")
        row["includes_all_components"] = complete
        if complete and row.get("status") not in TERMINAL:
            raise ValueError("A running/uncertain expense cannot have complete final charges")
        if row["final_usd"] is not None:
            if not isinstance(row.get("final_evidence"), str) or not row["final_evidence"].strip():
                raise ValueError("Final charges need invoice/provider evidence")
            if credits > money(row["final_usd"]):
                raise ValueError("Credits cannot exceed this expense's final gross charge")
        elif credits or complete:
            raise ValueError("Credits/completeness require an evidenced final charge")
        ids.add(key)
        rows.append(row)
    return {**deepcopy(raw), "coverage_complete": raw.get("coverage_complete", False), "expenses": rows}


def totals(rows, coverage_complete=False):
    def subtotal(field):
        return sum((money(row[field]) for row in rows if row.get(field) is not None), Decimal(0))
    missing = sum(row.get("final_usd") is None or not row.get("includes_all_components") for row in rows)
    complete = bool(coverage_complete and missing == 0)
    gross = subtotal("final_usd")
    credits = sum((money(row.get("credits_usd", "0")) for row in rows if row.get("final_usd") is not None), Decimal(0))
    breaches = [row["expense_id"] for row in rows if row.get("final_usd") is not None and row.get("reserved_usd") is not None
                and money(row["final_usd"]) > money(row["reserved_usd"])]
    return {"expense_count": len(rows), "unreconciled_expense_count": missing,
            "known_reserved_usd": str(subtotal("reserved_usd")),
            "expenses_without_reservation": sum(row.get("reserved_usd") is None for row in rows),
            "known_preliminary_usd": str(subtotal("reported_usd")),
            "expenses_without_preliminary_usage": sum(row.get("reported_usd") is None for row in rows),
            "known_final_gross_subtotal_usd": str(gross), "known_credits_subtotal_usd": str(credits),
            "known_net_paid_subtotal_usd": str(gross - credits), "reconciliation_complete": complete,
            "reconciled_gross_usd": str(gross) if complete else None,
            "reconciled_net_paid_usd": str(gross - credits) if complete else None,
            "reservation_breaches": breaches,
            "note": "Subtotals may be incomplete. Final evidence and charge-scope completeness are user-supplied, not independently verified. No reservation is released."}


def expense_report(manifest):
    manifest = validate_manifest(manifest)
    rows = manifest["expenses"]
    unassigned = any(row["purpose"] == "unassigned" for row in rows)
    return {"schema_version": 1, "currency": "USD", "data_mode": "recorded_expenses",
            "coverage_complete": manifest["coverage_complete"], "unassigned_expense_count": sum(
                row["purpose"] == "unassigned" for row in rows),
            "budget_control_note": "Collection journals control reservations, including unattempted planned requests. Expense reconciliation neither releases nor expands them; capture-only totals are not a daily budget ledger.",
            "all_expenses": totals(rows, manifest["coverage_complete"]),
            "by_purpose": {purpose: totals([row for row in rows if row["purpose"] == purpose],
                manifest["coverage_complete"] and not unassigned) for purpose in sorted(PURPOSES)},
            "by_kind": {kind: totals([row for row in rows if row["kind"] == kind], manifest["coverage_complete"])
                        for kind in sorted(KINDS)},
            "status_counts": dict(Counter(row.get("status", "UNKNOWN") for row in rows))}


def capture_manifest(captures):
    """Import sidecars only; never open tokens, refresh provider APIs or retry jobs."""
    rows = {}
    for path in sorted(Path(captures).glob("*.metadata.json")):
        meta = json.loads(path.read_text())
        if not meta.get("request_started_at"):
            raise ValueError(f"Capture lacks an attempt timestamp: {path.name}")
        run_id = meta.get("run_id")
        key = "apify:" + str(run_id) if run_id else "uncertain:" + hashlib.sha256(str(path.resolve()).encode()).hexdigest()
        actor = meta.get("actor", "").replace("/", "~")
        row = {"expense_id": key, "provider": "apify", "run_id": run_id,
               "kind": "traffic" if actor == "romy~google-maps-traffic-scraper" else
                       "weather" if actor == "epctex~weather-scraper" else "other",
               "purpose": meta.get("cost_purpose", "unassigned"), "incurred_at": meta["request_started_at"],
               "status": meta.get("status", "UNKNOWN"), "reserved_usd": meta.get("max_charge_usd"),
               "reported_usd": meta.get("reported_usage_usd"), "final_usd": None,
               "includes_all_components": False, "credits_usd": "0", "source_files": [str(path.resolve())]}
        if key in rows:
            existing = rows[key]
            for field in ("kind", "purpose", "incurred_at", "reserved_usd", "reported_usd", "status"):
                if existing[field] != row[field]:
                    raise ValueError(f"Conflicting sidecars for {key}; resolve snapshots explicitly before reconciliation")
            existing["source_files"].extend(row["source_files"])
        else:
            rows[key] = row
    return validate_manifest({"schema_version": 1, "currency": "USD", "data_mode": "recorded_expenses",
                              "coverage_complete": False, "expenses": list(rows.values())})


def replay_expenses(dataset, events):
    """Counterfactual policy expense allocation; never equate resource units with USD."""
    manifest = dataset.get("expense_manifest")
    if manifest is None or dataset["raw"]["data_mode"] == "synthetic_fixture":
        return {"cost_evaluation_mode": "synthetic_units_only" if dataset["raw"]["data_mode"] == "synthetic_fixture" else "USD_expenses_not_supplied",
                "reconciled_selected_gross_usd": None, "reconciled_selected_net_paid_usd": None,
                "known_selected_preliminary_usd": None, "selected_expenses_unreconciled": len(events),
                "expense_reconciliation_complete": False}, []
    lookup = {row["expense_id"]: row for row in manifest["expenses"]}
    ids, rows = set(), []
    for event in events:
        response = dataset["responses"].get((as_utc(event["requested_at"]), event["query_id"]))
        key = response.get("expense_id") if response else None
        if key in ids:
            raise ValueError("A selected provider run cannot be charged twice within one replay")
        if key is None:
            row = {"expense_id": "unpriced:" + event["requested_at"] + ":" + event["query_id"],
                   "kind": "traffic", "purpose": "operating", "provider": "unknown", "incurred_at": event["requested_at"],
                   "status": event["status"], "final_usd": None, "reported_usd": None, "reserved_usd": None,
                   "includes_all_components": False, "credits_usd": "0"}
        else:
            row = deepcopy(lookup[key])
            ids.add(key)
        rows.append(row)
    for key in dataset.get("shared_expense_ids", []):
        if key in ids:
            raise ValueError("Shared expense is already charged as a selected action")
        ids.add(key)
        rows.append(deepcopy(lookup[key]))
    summary = totals(rows, manifest["coverage_complete"])
    return {"cost_evaluation_mode": "counterfactual_replay_of_recorded_charges",
            "reconciled_selected_gross_usd": summary["reconciled_gross_usd"],
            "reconciled_selected_net_paid_usd": summary["reconciled_net_paid_usd"],
            "known_selected_preliminary_usd": summary["known_preliminary_usd"],
            "selected_expenses_unreconciled": summary["unreconciled_expense_count"],
            "expense_reconciliation_complete": summary["reconciliation_complete"]}, rows
