from copy import deepcopy
from datetime import timedelta
import json
import unittest

import test_collected as collected_fixtures
import test_graph_replay as replay_fixtures
import test_map_matching as matching_fixtures
import test_map_feed as feed_fixtures
from traffic_sensing.collected import normalize_traffic
from traffic_sensing.graph_features import build_examples, cell_records, features, SCHEMA_VERSION
from traffic_sensing.graph_replay import Cache, evaluate, partition, replay, utc
from traffic_sensing.map_feed import build_feed
from traffic_sensing.map_matching import GeometryMatcher
from traffic_sensing.match_traffic import apply_reviews, export_matches, load_records, match_records, summarize
from traffic_sensing.observation_time import capture_clocks, clocks, freshness_at


class ObservationTimeTests(unittest.TestCase):
    def fixture(self, kind=replay_fixtures.GraphReplayTests):
        instance = kind()
        instance.setUp()
        self.addCleanup(instance.doCleanups)
        return instance

    def metadata(self):
        meta = collected_fixtures.metadata()
        meta["available_at"] = "2026-10-25T09:01:10Z"
        meta["source_time_contract"] = {"scope": "feature_properties", "field": "measurement_time",
            "meaning": "observation", "evidence": "Synthetic fixture defines this field as physical observation time"}
        return meta

    def test_unknown_time_stays_unknown_without_reviewed_semantics(self):
        feature = collected_fixtures.feature()
        feature["properties"]["measurement_time"] = "2026-10-25T08:00:00Z"
        rows, _ = normalize_traffic([feature], collected_fixtures.metadata())
        row = rows[0]
        self.assertIsNone(row["source_observed_at"])
        self.assertFalse(row["source_observation_time_verified"])
        self.assertEqual(row["capture_at"], "2026-10-25T09:01:00+00:00")
        self.assertEqual(row["request_started_at"], "2026-10-25T09:00:00+00:00")

    def test_verified_source_receipt_and_validation_clocks_remain_separate(self):
        feature = collected_fixtures.feature()
        feature["properties"]["measurement_time"] = "2026-10-25T08:50:00Z"
        rows, _ = normalize_traffic([feature], self.metadata())
        row = rows[0]
        self.assertEqual(row["source_observed_at"], "2026-10-25T08:50:00+00:00")
        self.assertEqual(row["response_received_at"], "2026-10-25T09:01:00+00:00")
        self.assertEqual(row["available_at"], "2026-10-25T09:01:10+00:00")
        self.assertEqual(freshness_at(row), utc("2026-10-25T08:50:00Z"))

    def test_duplicate_geometry_uses_latest_verified_source_time_and_equal_time_conflicts_withhold(self):
        older, newer = collected_fixtures.feature(4), collected_fixtures.feature(1)
        older["properties"]["measurement_time"] = "2026-10-25T08:40:00Z"
        newer["properties"]["measurement_time"] = "2026-10-25T08:50:00Z"
        for pair in ([older, newer], [newer, older]):
            rows, _ = normalize_traffic(pair, self.metadata())
            self.assertEqual(rows[0]["speed_level"], 1)
            self.assertEqual(rows[0]["source_observed_at"], "2026-10-25T08:50:00+00:00")
        older["properties"]["measurement_time"] = newer["properties"]["measurement_time"]
        self.assertEqual(normalize_traffic([older, newer], self.metadata())[0], [])

    def test_dataset_update_is_not_an_observation_time_and_missing_fields_remain_unknown(self):
        meta = self.metadata()
        meta["source_time_contract"]["meaning"] = "dataset_update"
        row = capture_clocks(meta, {"measurement_time": "2026-10-25T08:50:00Z"})
        self.assertIsNone(row["source_observed_at"])
        self.assertFalse(row["source_observation_time_verified"])
        self.assertEqual(row["source_updated_at"], "2026-10-25T08:50:00+00:00")
        self.assertIsNone(capture_clocks(self.metadata(), {})["source_observed_at"])
        meta = self.metadata()
        meta["source_time_contract"]["scope"] = "collection_metadata"
        self.assertTrue(capture_clocks(meta, {}, {"measurement_time": "2026-10-25T08:50:00Z"})["source_observation_time_verified"])

    def test_invalid_time_order_future_source_and_unsupported_verification_are_refused(self):
        meta = self.metadata()
        for value in ("2026-10-25T10:00:00Z", "2026-10-25T08:50:00", "invalid"):
            with self.subTest(value=value), self.assertRaises((ValueError, TypeError)):
                capture_clocks(meta, {"measurement_time": value})
        for edit in ({"available_at": "2026-10-25T09:00:00Z"},
                     {"request_started_at": "2026-10-25T10:00:00Z"}):
            with self.assertRaises(ValueError):
                capture_clocks({**meta, **edit}, {})
        with self.assertRaises(ValueError):
            clocks({"collected_at": "2026-10-25T09:00:00Z", "available_at": "2026-10-25T09:01:00Z",
                    "source_observed_at": "2026-10-25T08:50:00Z", "source_observation_time_verified": True})

    def source_row(self, fixture, source_minutes=-10, collected_minutes=0, level=4):
        row = fixture.load(fixture.raw())["responses"][(fixture.at, "a")]["observations"][0]
        return {**row, "collected_at": fixture.at + timedelta(minutes=collected_minutes),
                "available_at": fixture.at + timedelta(minutes=collected_minutes+1), "raw_speed_level": level,
                "source_observed_at": (fixture.at + timedelta(minutes=source_minutes)).isoformat(),
                "source_observation_time_verified": True, "source_time_evidence": "Synthetic known source clock"}

    def test_repeat_fetch_and_delayed_older_source_do_not_refresh_or_rollback_cache(self):
        fixture = self.fixture()
        old = self.source_row(fixture)
        repeated = self.source_row(fixture, collected_minutes=10)
        newer = self.source_row(fixture, source_minutes=-5, collected_minutes=5, level=1)
        cache = Cache({0: 100.})
        at = fixture.at + timedelta(minutes=12)
        cache.reveal([old, newer, repeated], at)
        self.assertEqual(cache.ranges(0)[0][2:], (1, fixture.at - timedelta(minutes=5)))
        cache = Cache({0: 100.})
        cache.reveal([old, repeated], at)
        self.assertEqual(cache.ranges(0)[0][3], fixture.at - timedelta(minutes=10))
        self.assertEqual(cache.details(0)[0]["collected_at"], old["collected_at"])
        contradictory = dict(repeated, raw_speed_level=1)
        cache.reveal([contradictory], at)
        self.assertIsNone(cache.ranges(0)[0][2])

    def test_feature_age_uses_source_clock_and_metrics_do_not_relabel_collection_age(self):
        fixture = self.fixture()
        row = self.source_row(fixture, source_minutes=-90)
        records, _ = cell_records([row], "fixture")
        at = fixture.at + timedelta(minutes=2)
        self.assertEqual(features(records, records[0], at)["age_minutes"], 92)
        cache = Cache({0: 100.})
        cache.reveal([row], at)
        metrics = evaluate(cache, [], at)
        self.assertEqual(metrics["mean_collection_age_minutes"], 2)
        self.assertEqual(metrics["collected_within_60min_fraction"], 1)
        self.assertEqual(metrics["source_observed_within_60min_fraction"], 0)
        self.assertEqual(metrics["freshness_within_60min_fraction"], 0)
        self.assertGreater(SCHEMA_VERSION, 1)

    def test_training_decision_precedes_download_and_cannot_use_data_arriving_during_request(self):
        first, _ = normalize_traffic([collected_fixtures.feature()], collected_fixtures.metadata())
        later, _ = normalize_traffic([collected_fixtures.feature(4)], collected_fixtures.metadata(
            start="2026-10-25T09:15:00Z", available="2026-10-25T09:16:00Z"))
        weather = [{"valid_at": "2026-10-25T09:14:00Z", "available_at": "2026-10-25T09:15:30Z",
                    "rain_condition": 1}]
        examples = collected_fixtures.build_examples(first + later, weather)
        self.assertEqual(examples[0]["decision_at"], "2026-10-25T09:15:00+00:00")
        self.assertEqual(examples[0]["weather_missing"], 1)
        fixture = self.fixture()
        raw = fixture.raw(rounds=2)
        for checkpoint in raw["reference_checkpoints"]:
            for row in checkpoint["observations"]:
                row["request_started_at"] = (utc(row["collected_at"]) - timedelta(minutes=2)).isoformat()
        raw["reference_checkpoints"][0]["observations"][0]["available_at"] = (fixture.at + timedelta(minutes=11)).isoformat()
        examples, _ = build_examples(fixture.load(raw))
        self.assertFalse(any(row["edge_id"] == 0 for row in examples))

    def test_replay_retains_source_clocks_but_rejects_unavailable_observations(self):
        fixture = self.fixture()
        raw = fixture.raw(rounds=1, actions=fixture.raw()["actions"][:1])
        row = raw["responses"][0]["observations"][0]
        row.update(source_observed_at=(fixture.at - timedelta(minutes=90)).isoformat(),
                   source_observation_time_verified=True, source_time_evidence="Synthetic measurement clock")
        result = replay(fixture.load(raw), 1, "fixed_rotation")
        timing = result["final_cache"]["0"][0]
        self.assertEqual(timing["source_observed_at"], row["source_observed_at"])
        self.assertEqual(timing["freshness_basis"], "source_observation")
        cache = Cache({0: 100.})
        observation = fixture.load(raw)["responses"][(fixture.at, "a")]["observations"][0]
        with self.assertRaisesRegex(ValueError, "Unavailable"):
            cache.reveal([observation], fixture.at)

    def test_matching_export_preserves_all_four_clocks_without_establishing_direction(self):
        fixture = self.fixture(matching_fixtures.MapMatchingTests)
        network = fixture.network(edges=[(0, 1)])
        record = fixture.record([(20, 0), (80, 0)])
        record.update(collected_at="2026-11-09T09:01:00+00:00", request_started_at=record["collection_started_at"],
                      response_received_at="2026-11-09T09:01:00+00:00", source_observed_at="2026-11-09T08:50:00+00:00",
                      source_observation_time_verified=True, source_time_evidence="Synthetic reviewed clock")
        matcher = GeometryMatcher(network)
        version, segments, rejected = match_records(matcher, [record])
        self.assertTrue(all(not s["usable_directed_observation"] for s in segments))
        segments = apply_reviews(segments, version, fixture.review(version, segments))
        report = summarize(network, fixture.region, matcher.settings, version, segments, rejected, {})
        output = fixture.root / "matched"
        export_matches(network, fixture.region, matcher, report, segments, output, plot=False)
        saved = json.loads((output / "directed_observations.json").read_text())["observations"][0]
        for key in ("source_observed_at", "request_started_at", "response_received_at", "available_at"):
            self.assertEqual(saved[key], record[key])

    def test_live_feed_keeps_fresher_source_and_withholds_same_source_conflicts(self):
        fixture = self.fixture()
        paths = []
        for name, time, source, level in [("old", "09:00", "08:50", 4), ("new", "09:10", "08:40", 1)]:
            path = feed_fixtures.capture(fixture.root, name, f"2026-10-25T{time}:00Z")
            meta_path = path.with_suffix(".metadata.json")
            meta = json.loads(meta_path.read_text())
            meta["source_time_contract"] = self.metadata()["source_time_contract"]
            meta_path.write_text(json.dumps(meta))
            raw = json.loads(path.read_text())
            raw[0]["features"][0]["properties"].update(measurement_time=f"2026-10-25T{source}:00Z", speed_level=level)
            path.write_text(json.dumps(raw))
            paths.append(path)
        properties = build_feed(fixture.root)["features"][0]["properties"]
        self.assertEqual(properties["speed_level"], 4)
        self.assertEqual(properties["source_observed_at"], "2026-10-25T08:50:00+00:00")
        raw = json.loads(paths[1].read_text())
        raw[0]["features"][0]["properties"]["measurement_time"] = "2026-10-25T08:50:00Z"
        paths[1].write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError, "conflict"):
            build_feed(fixture.root)


if __name__ == "__main__":
    unittest.main()
