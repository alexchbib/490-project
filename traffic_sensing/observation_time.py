"""Explicit observation clocks. Unknown source time never becomes fetch time."""
from datetime import datetime, timezone

CLOCK_FIELDS = ("request_started_at", "response_received_at", "source_observed_at", "source_updated_at",
                "source_observation_time_verified", "source_time_evidence", "available_at")


def as_utc(value):
    parsed = value if isinstance(value, datetime) else datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Observation timestamps must include a timezone")
    return parsed.astimezone(timezone.utc)


def clocks(row, collected=None):
    """Validate/normalize explicit clocks; legacy collected time remains a labeled proxy.

    An explicit source timestamp is usable for age only with verified semantics and
    recorded evidence. A dataset update time is kept separately, never used as age.
    """
    available = as_utc(row["available_at"])
    captured = as_utc(collected if collected is not None else row.get("collected_at", row.get("capture_at", row.get("collection_started_at"))))
    request = row.get("request_started_at", row.get("collection_started_at"))
    received = row.get("response_received_at")
    request = as_utc(request) if request is not None else None
    received = as_utc(received) if received is not None else None
    if (captured > available or request is not None and request > captured
            or received is not None and (captured > received or received > available)):
        raise ValueError("Invalid request/collection/response/availability clock order")
    verified = row.get("source_observation_time_verified", False)
    if type(verified) is not bool:
        raise ValueError("Source time verification must be an explicit boolean")
    source = row.get("source_observed_at")
    source = as_utc(source) if source is not None else None
    updated = row.get("source_updated_at")
    updated = as_utc(updated) if updated is not None else None
    if any(value is not None and value > (received or available) for value in (source, updated)):
        raise ValueError("Source time is after receipt/availability")
    evidence = row.get("source_time_evidence")
    if verified and (source is None or not isinstance(evidence, str) or not evidence.strip()):
        raise ValueError("Verified source observation time requires a timestamp and semantics evidence")
    return {"request_started_at": request.isoformat() if request else None,
            "response_received_at": received.isoformat() if received else None,
            "source_observed_at": source.isoformat() if source else None,
            "source_updated_at": updated.isoformat() if updated else None,
            "source_observation_time_verified": verified, "source_time_evidence": evidence,
            "available_at": available.isoformat()}


def freshness_at(row):
    if row.get("source_observation_time_verified") is True and row.get("source_observed_at"):
        return as_utc(row["source_observed_at"])
    return as_utc(row.get("collected_at", row.get("capture_at", row.get("collection_started_at"))))


def time_basis(row):
    return "source_observation" if row.get("source_observation_time_verified") is True else "collection_proxy"


def capture_clocks(metadata, properties, collection_metadata=None):
    """Extract only fields named by a reviewed sidecar contract, never guess source fields.

    source_time_contract: {field, scope: feature_properties|collection_metadata,
    meaning: observation|dataset_update, evidence}. Current Actor has no contract.
    """
    received = metadata["response_received_at"]
    row = {"request_started_at": metadata["request_started_at"], "response_received_at": received,
           "available_at": metadata.get("available_at", received), "source_observed_at": None,
           "source_updated_at": None, "source_observation_time_verified": False}
    contract = metadata.get("source_time_contract")
    if contract is not None:
        if (not isinstance(contract, dict) or contract.get("scope") not in {"feature_properties", "collection_metadata"}
                or contract.get("meaning") not in {"observation", "dataset_update"}
                or not isinstance(contract.get("field"), str) or not contract["field"]
                or not isinstance(contract.get("evidence"), str) or not contract["evidence"].strip()):
            raise ValueError("Source time contract needs field, scope, meaning and semantics evidence")
        source = properties if contract["scope"] == "feature_properties" else collection_metadata or {}
        value = source.get(contract["field"])
        if value is not None:
            row["source_time_evidence"] = contract["evidence"]
            if contract["meaning"] == "observation":
                row.update(source_observed_at=value, source_observation_time_verified=True)
            else:
                row["source_updated_at"] = value
    return clocks(row, received)
