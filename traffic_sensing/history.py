"""Small, smoothed interval profiles built exclusively from already collected history."""
import math
import numpy as np
import pandas as pd
from .collected import timestamp
from .observation_time import freshness_at

HISTORY_FEATURES = ["historical_busy_rate", "historical_change_risk", "history_support_days"]
HISTORY_SETTINGS = {"lookback_days": 28, "minimum_prior_days": 3,
                    "hour_bucket_size": 2, "maximum_pair_gap_minutes": 90,
                    "busy_prior_days": 3, "change_prior_minutes": 120}


def historical_features(records, cached, decision):
    """Same interval, similar local time and weekday/weekend; no raw interval-ID input.

    Freeze the available history at the cached observation's availability time.
    Intermediate reference readings hidden by a simulated sparse schedule therefore
    cannot improve its features. Exclude the decision's current local day, and cap
    lookback. Profiles are local computations; this function never collects data.
    """
    empty = {"historical_busy_rate": np.nan, "historical_change_risk": np.nan,
             "history_support_days": 0}
    decision = timestamp(decision)
    cutoff = min(decision, timestamp(cached["available_at"]))
    local = decision.tz_convert("Asia/Beirut")
    day = local.normalize()
    lower = day - pd.DateOffset(days=HISTORY_SETTINGS["lookback_days"])
    bucket = local.hour // HISTORY_SETTINGS["hour_bucket_size"]
    weekend = local.dayofweek >= 5
    known, conflicts = {}, set()
    for row in records:
        captured, available = timestamp(freshness_at(row)), timestamp(row["available_at"])
        when = captured.tz_convert("Asia/Beirut")
        if available > cutoff or not lower <= when < day:
            continue
        key = captured.isoformat()
        if key in conflicts:
            continue
        if key in known and known[key][1] != row["speed_level"]:
            del known[key]
            conflicts.add(key)
            continue
        known[key] = (when, row["speed_level"])
    days = {}
    for when, level in sorted(known.values()):
        days.setdefault(when.date(), []).append((when, level))
    if len(days) < HISTORY_SETTINGS["minimum_prior_days"]:
        return empty
    matched = []
    daily_busy, matching_busy = [], []
    all_changes = all_minutes = matching_changes = matching_minutes = 0.
    for observations in days.values():
        daily_busy.append(np.mean([level != 1 for _, level in observations]))
        selected = [(when, level) for when, level in observations
                    if when.hour // HISTORY_SETTINGS["hour_bucket_size"] == bucket
                    and (when.dayofweek >= 5) == weekend]
        if selected:
            matching_busy.append(np.mean([level != 1 for _, level in selected]))
            matched.append(observations[0][0].date())
        for (before, old), (after, new) in zip(observations, observations[1:]):
            minutes = (after - before).total_seconds() / 60
            if not 0 < minutes <= HISTORY_SETTINGS["maximum_pair_gap_minutes"]:
                continue
            changed = int(old != new)
            all_changes += changed
            all_minutes += minutes
            if after.hour // HISTORY_SETTINGS["hour_bucket_size"] == bucket and (after.dayofweek >= 5) == weekend:
                matching_changes += changed
                matching_minutes += minutes
    prior_days = HISTORY_SETTINGS["busy_prior_days"]
    busy = (sum(matching_busy) + prior_days * np.mean(daily_busy)) / (len(matching_busy) + prior_days)
    risk = np.nan
    if all_minutes:
        prior_minutes = HISTORY_SETTINGS["change_prior_minutes"]
        rate = (matching_changes + prior_minutes * all_changes / all_minutes) / (matching_minutes + prior_minutes)
        age = max(0., (decision - timestamp(freshness_at(cached))).total_seconds() / 60)
        # Exposure-adjusted observed-change index, not a claimed traffic forecast.
        risk = -math.expm1(-rate * min(age, 24 * 60))
    return {"historical_busy_rate": float(busy), "historical_change_risk": float(risk),
            "history_support_days": len(matched)}
