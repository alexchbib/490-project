"""Explicit, capped Actor execution with a persisted run ID and no automatic retries."""
from datetime import datetime, timezone
import json
import re
import socket
import ssl
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, quote
from urllib.request import Request, urlopen
from .network import verified_context


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def api_request(path, token, payload=None):
    request = Request("https://api.apify.com/v2/" + path,
        data=None if payload is None else json.dumps(payload).encode(),
        method="GET" if payload is None else "POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    with urlopen(request, timeout=45, context=verified_context()) as response:
        return json.load(response)


def error_details(error, token):
    """Preserve useful network/provider errors without writing credentials to logs."""
    reason = error.reason if isinstance(error, URLError) else error
    details = {"kind": "client_error", "message": str(reason)}
    if isinstance(error, HTTPError):
        details.update(kind="http_error", http_status=error.code)
        try:
            body = json.loads(error.read(8192).decode("utf-8", errors="replace"))
            provider = body.get("error", {})
            if isinstance(provider, dict):
                details["message"] = str(provider.get("message", reason))
                details["provider_error_type"] = str(provider.get("type", "unknown"))
        except (ValueError, AttributeError, OSError):
            pass
        details["hint"] = "Check the provider error and Apify Console before retrying."
    elif isinstance(reason, ssl.SSLCertVerificationError):
        details.update(kind="tls_certificate", hint="Python could not verify the TLS certificate. "
                       "Install/update project dependencies, including certifi; keep HTTPS verification enabled.")
    elif isinstance(reason, socket.gaierror):
        details.update(kind="dns_error", hint="Could not resolve api.apify.com; check network/DNS access.")
    elif isinstance(reason, TimeoutError):
        details.update(kind="timeout", hint="A timeout does not establish whether an Actor run started.")
    for key, value in list(details.items()):
        if isinstance(value, str):
            if token:
                value = value.replace(token, "[REDACTED]")
            value = re.sub(r"apify_api_[A-Za-z0-9_-]+", "[REDACTED]", value)
            value = re.sub(r"(?i)(bearer\s+)[^\s\"'<>]+", r"\1[REDACTED]", value)
            value = re.sub(r"(?i)([?&]token=)[^&\s]+", r"\1[REDACTED]", value)
            details[key] = " ".join(value.split())[:1000]
    return details


def run_dataset(actor, payload, output, token, max_charge_usd=.05, run_timeout=120, context=None):
    """Per-run provider cap; NOT a global daily budget or finalized invoice."""
    if max_charge_usd <= 0 or run_timeout <= 0:
        raise ValueError("Charge cap and timeout must be positive")
    context = context or {}
    if (set(context) - {"cost_purpose", "campaign_version", "campaign_job_id", "scheduled_at"}
            or any(not isinstance(value, str) or not value for value in context.values())
            or context.get("cost_purpose", "unassigned") not in {"operating", "reference", "unassigned"}):
        raise ValueError("Invalid acquisition context; only explicit campaign/cost provenance is allowed")
    output = Path(output)
    metadata_path = output.with_suffix(".metadata.json")
    if output.exists() or metadata_path.exists():
        raise ValueError("Output or run metadata exists; choose a new capture path")
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"actor": actor, "input": payload, "request_started_at": utc_now(),
                **context,
                "max_charge_usd": max_charge_usd, "status": "STARTING",
                "source_observed_at": None, "source_observation_time_verified": False,
                "timing_note": "Collection/availability times do not establish provider observation time."}

    def save():
        metadata_path.write_text(json.dumps(metadata, indent=2))

    save()
    phase = "start_run"
    try:
        options = urlencode({"maxTotalChargeUsd": max_charge_usd, "timeout": run_timeout,
                             "restartOnError": "false"})
        run = api_request(f"acts/{quote(actor, safe='~')}/runs?{options}", token, payload)["data"]
        metadata["run_id"], metadata["status"] = run["id"], run["status"]
        save()
        terminal = {"SUCCEEDED", "FAILED", "TIMED-OUT", "ABORTED"}
        phase = "poll_run"
        for _ in range(run_timeout // 30 + 6):
            if run["status"] in terminal:
                break
            run = api_request(f"actor-runs/{run['id']}?waitForFinish=30", token)["data"]
            metadata["status"] = run["status"]
            save()
        metadata.update({"status": run["status"], "dataset_id": run.get("defaultDatasetId"),
                         "reported_usage_usd": run.get("usageTotalUsd"),
                         "charged_event_counts": run.get("chargedEventCounts", {}),
                         "billing_note": "Completion figures can be preliminary; reconcile in Console."})
        save()
        if run["status"] != "SUCCEEDED":
            raise RuntimeError(f"Actor status {run['status']}; inspect saved run ID")
        dataset = run.get("defaultDatasetId")
        if not dataset:
            raise RuntimeError("Successful run returned no Dataset ID")
        items = []
        phase = "download_dataset"
        while True:
            batch = api_request(f"datasets/{dataset}/items?format=json&offset={len(items)}&limit=1000", token)
            if not isinstance(batch, list):
                raise ValueError("Dataset response is not an item array")
            items.extend(batch)
            if len(batch) < 1000:
                break
        metadata["response_received_at"] = utc_now()
        metadata["dataset_items"] = len(items)
        output.write_text(json.dumps(items, indent=2))
        if actor.replace("/", "~") == "romy~google-maps-traffic-scraper":
            from .collected import normalize_traffic
            _, validation = normalize_traffic(items, metadata)
            metadata["traffic_normalization"] = validation
        metadata["available_at"] = utc_now()
        metadata["availability_basis"] = ("Dataset persisted and traffic adapter validated; direction/source review remains separate"
                                           if "traffic_normalization" in metadata else
                                           "Dataset persisted; source-specific validation remains separate")
        save()
        return metadata
    except Exception as error:
        metadata["client_error_type"] = type(error).__name__
        metadata["client_error_at"] = utc_now()
        details = error_details(error, token)
        metadata["client_error"] = details
        metadata["request_phase"] = phase
        save()
        label = f"HTTP {details['http_status']}" if "http_status" in details else details["kind"]
        raise RuntimeError(f"Collection failed during {phase}: {label}: {details['message']}. "
                           f"{details.get('hint', '')} Inspect {metadata_path}. "
                           "No automatic retry; a run may still be active.") from None
