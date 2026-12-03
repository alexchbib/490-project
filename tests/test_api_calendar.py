"""/predict/schedule and /predict/refresh derive calendar features from decision_at (Asia/Beirut)."""

import json
import math
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from traffic_sensing import api
from traffic_sensing.api import TrafficInferenceService, beirut_calendar
from traffic_sensing.corridor_study import compute_single_leg_feature_row

CALENDAR_MODEL_FEATURES = ["age_minutes", "hour_sin", "hour_cos", "day_of_week", "is_weekend"]
CALENDAR_KEYS = ("hour_beirut", "day_of_week", "is_weekend")


def _calendar_model(path: Path) -> None:
    """A tiny model whose output depends on every calendar feature."""
    rng = np.random.default_rng(3)
    hours = rng.uniform(0, 24, 400)
    days = rng.integers(0, 7, 400)
    frame = pd.DataFrame({
        "age_minutes": rng.uniform(0, 300, 400),
        "hour_sin": np.sin(2 * np.pi * hours / 24), "hour_cos": np.cos(2 * np.pi * hours / 24),
        "day_of_week": days.astype(float), "is_weekend": (days >= 5).astype(float),
    })
    labels = ((frame["is_weekend"] == 1) ^ (frame["hour_cos"] < 0)).astype(int)
    estimator = LogisticRegression().fit(frame[CALENDAR_MODEL_FEATURES], labels)
    joblib.dump({"estimator": estimator, "features": CALENDAR_MODEL_FEATURES, "candidate_id": "calendar_test"}, path)


class ApiCalendarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        root = Path(directory.name)
        _calendar_model(root / "model.joblib")
        cls.service = TrafficInferenceService(
            model_path=root / "model.joblib", spatial_report_path=root / "none.json",
            external_val_path=root / "none.json", map_dir=root / "no_map",
        )
        previous = api._service_holder["instance"]
        api._service_holder["instance"] = cls.service
        cls.addClassCleanup(api._service_holder.__setitem__, "instance", previous)
        cls.client = TestClient(api.app)
        legs = [leg["leg_id"] for c in cls.service.corridors[:6] for leg in c["legs"]]
        cls.legs = [
            {"leg_id": lid, "age_minutes": 15.0 + 7 * i, "last_delay_ratio": 1.1 + 0.05 * (i % 9), "last_tier": i % 3}
            for i, lid in enumerate(legs)
        ]

    def schedule(self, decision_at, legs=None, **extra):
        body = {"budget_calls": 4, "legs": self.legs if legs is None else legs, **extra}
        if decision_at is not None:
            body["decision_at"] = decision_at
        return self.client.post("/predict/schedule", json=body)

    def calendar(self, decision_at):
        response = self.schedule(decision_at)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["calendar_features"]

    def test_sunday_versus_weekday(self):
        sunday = self.calendar("2026-11-29T09:00:00+02:00")
        monday = self.calendar("2026-11-30T09:00:00+02:00")
        self.assertEqual((sunday["day_of_week"], sunday["is_weekend"]), (6, 1))
        self.assertEqual((monday["day_of_week"], monday["is_weekend"]), (0, 0))
        self.assertEqual(sunday["hour_beirut"], monday["hour_beirut"])
        self.assertEqual(sunday["source"], "decision_at")
        weekend_probs = [r["refresh_probability"] for r in self.schedule("2026-11-29T09:00:00+02:00").json()["selected_to_poll"]]
        weekday_probs = [r["refresh_probability"] for r in self.schedule("2026-11-30T09:00:00+02:00").json()["selected_to_poll"]]
        self.assertNotEqual(weekend_probs, weekday_probs, "the weekday feature must reach the model")

    def test_beirut_midnight_and_date_transition(self):
        # Saturday 22:30 UTC is already Sunday 00:30 in Beirut (UTC+2 in winter).
        just_after = self.calendar("2026-11-28T22:30:00Z")
        self.assertEqual((just_after["hour_beirut"], just_after["day_of_week"], just_after["is_weekend"]), (0.5, 6, 1))
        last_minute = self.calendar("2026-11-29T21:59:00Z")
        self.assertEqual((last_minute["day_of_week"], last_minute["is_weekend"]), (6, 1))
        self.assertAlmostEqual(last_minute["hour_beirut"], 23 + 59 / 60, places=4)
        monday = self.calendar("2026-11-29T22:00:00Z")
        self.assertEqual((monday["hour_beirut"], monday["day_of_week"], monday["is_weekend"]), (0.0, 0, 0))
        self.assertTrue(monday["decision_at_beirut"].startswith("2026-11-30T00:00:00"))
        # Summer time (UTC+3): Saturday 21:30 UTC is Sunday 00:30 in Beirut.
        summer = self.calendar("2026-07-04T21:30:00Z")
        self.assertEqual((summer["hour_beirut"], summer["day_of_week"], summer["is_weekend"]), (0.5, 6, 1))

    def test_same_instant_with_different_utc_offsets(self):
        instants = ("2026-12-02T08:07:00+02:00", "2026-12-02T06:07:00Z", "2026-12-02T01:07:00-05:00",
                    "2026-12-02T11:37:00+05:30")
        responses = [self.schedule(at).json() for at in instants]
        for response in responses[1:]:
            self.assertEqual(response["calendar_features"], responses[0]["calendar_features"])
            self.assertEqual(response["selected_to_poll"], responses[0]["selected_to_poll"])
            self.assertEqual(response["deferred_to_cache"], responses[0]["deferred_to_cache"])
        self.assertEqual(responses[0]["calendar_features"]["day_of_week"], 2)
        self.assertAlmostEqual(responses[0]["calendar_features"]["hour_beirut"], 8 + 7 / 60, places=4)

    def test_contradictory_calendar_fields_are_rejected(self):
        at = "2026-11-29T09:00:00+02:00"  # Sunday 09:00 Beirut
        for field, value in (("day_of_week", 2), ("is_weekend", 0), ("hour_beirut", 10.0), ("hour_beirut", 7.0)):
            with self.subTest(field=field, value=value):
                legs = [{**self.legs[0], field: value}, *self.legs[1:]]
                response = self.schedule(at, legs=legs)
                self.assertEqual(response.status_code, 422, response.text)
                conflicts = response.json()["detail"]["conflicts"]
                self.assertEqual([(c["index"], c["field"]) for c in conflicts], [(0, field)])
        # Matching values, and an hour that carries seconds, are accepted.
        legs = [{**self.legs[0], "hour_beirut": 9.0 + 30 / 3600, "day_of_week": 6, "is_weekend": 1}, *self.legs[1:]]
        self.assertEqual(self.schedule(at, legs=legs).status_code, 200)
        # Without decision_at the server clock is the decision time, so a stale hour cannot slip in.
        now_hour = beirut_calendar(pd.Timestamp.now(tz="UTC"))["hour_beirut"]
        stale = [{**self.legs[0], "hour_beirut": (now_hour + 12) % 24}, *self.legs[1:]]
        response = self.schedule(None, legs=stale)
        self.assertEqual(response.status_code, 422)
        self.assertIn("server_clock", response.json()["detail"]["message"])
        self.assertEqual(self.schedule(None).json()["calendar_features"]["source"], "server_clock")

    def test_refresh_calendar_sources(self):
        base = {"age_minutes": 30.0, "last_delay_ratio": 1.3}
        derived = self.client.post("/predict/refresh", json={**base, "decision_at": "2026-11-29T09:00:00+02:00"})
        self.assertEqual(derived.status_code, 200, derived.text)
        self.assertEqual(derived.json()["calendar_features"]["source"], "decision_at")
        self.assertEqual(derived.json()["calendar_features"]["is_weekend"], 1)
        contradiction = self.client.post("/predict/refresh", json={
            **base, "decision_at": "2026-11-29T09:00:00+02:00", "day_of_week": 1,
        })
        self.assertEqual(contradiction.status_code, 422)
        self.assertEqual(self.client.post("/predict/refresh", json=base).status_code, 422)
        caller = self.client.post("/predict/refresh", json={**base, "hour_beirut": 9.0, "day_of_week": 6})
        self.assertEqual(caller.json()["calendar_features"],
                         {"hour_beirut": 9.0, "day_of_week": 6, "is_weekend": 1, "source": "caller_fields",
                          "decision_at_beirut": None})
        self.assertEqual(self.client.post("/predict/refresh", json={**base, "hour_beirut": 9.0, "is_weekend": 1}
                                          ).status_code, 422)
        self.assertEqual(derived.json()["refresh_probability"], caller.json()["refresh_probability"])

    def test_repeated_identical_calls_give_identical_decisions(self):
        def call():
            return self.schedule("2026-12-02T08:07:00+02:00", last_sentinel_at="2026-12-02T05:07:00+02:00").json()

        first = call()
        self.assertIsNotNone(first["sentinel_selected"])
        for _ in range(5):
            self.assertEqual(json.dumps(call(), sort_keys=True), json.dumps(first, sort_keys=True))

    def test_calendar_matches_replay_feature_rows(self):
        """The API's hour/day encoding equals the one the Stage B replay feeds the model."""
        cached = {"req_ts": pd.Timestamp("2026-11-29T05:00:00Z"), "avail_ts": pd.Timestamp("2026-11-29T05:01:00Z"),
                  "delay_ratio": 1.2, "live_speed_kph": 30.0, "tier": 1}
        weather = {"rain_condition": 0.0, "rain_onset": 0.0, "weather_age_minutes": math.nan, "weather_missing": 1.0}
        for at in ("2026-11-29T06:07:42Z", "2026-11-29T21:59:00Z", "2026-11-29T22:00:00Z", "2026-07-04T21:30:00Z"):
            with self.subTest(at=at):
                ts = pd.Timestamp(at)
                replay = compute_single_leg_feature_row([], {**cached, "req_ts": ts - pd.Timedelta(hours=1),
                                                             "avail_ts": ts - pd.Timedelta(minutes=59)},
                                                        None, ts, weather)
                item = api.LegScheduleItem(leg_id=self.legs[0]["leg_id"], age_minutes=60.0, last_delay_ratio=1.2)
                row = self.service._build_feature_row(item, beirut_calendar(ts))
                for feature in ("hour_sin", "hour_cos", "day_of_week", "is_weekend"):
                    self.assertEqual(row[feature], replay[feature], feature)


if __name__ == "__main__":
    unittest.main()
