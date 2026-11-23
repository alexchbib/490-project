from copy import deepcopy
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import test_monitoring_sections as section_fixtures
from test_road_graph import fixture_region
from traffic_sensing.apify_fetch import ACTORS
from traffic_sensing.course_study import run_study
from traffic_sensing.graph_features import build_examples
from traffic_sensing.graph_replay import replay, validate_dataset
from traffic_sensing.monitoring_evaluation import reference_changes
from traffic_sensing.monitoring_units import support_catalog
from traffic_sensing.match_traffic import capture_features
from traffic_sensing.project_monthly_cost import project
from traffic_sensing.region import tile_bounds, tile_xy
from traffic_sensing.section_dataset import build_dataset


class SectionPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        helper = section_fixtures.MonitoringSectionsTests()
        helper.root = self.root
        from traffic_sensing.map_matching import LocalMetres
        helper.metric = LocalMetres(35.5, 33.9)
        self.network, _, _ = helper.build()
        self.region = fixture_region()
        self.catalog = support_catalog(self.network, "road_section")

    def captures(self, days=1):
        section = self.catalog[0]
        point = section["geometry"].interpolate(.5, normalized=True)
        x, y = tile_xy(point.y, point.x, 16)
        w, s, e, n = bounds = tile_bounds(x, y, 16)
        actor_input = {"lat": str((s+n)/2), "lon": str((w+e)/2), "zoom": 16, "radius": 0, "seconds": -1}
        patch = {"patch_id": "patch", "actor_input": actor_input, "bounds": list(bounds), "tile_units": 1}
        reviews, directories = [], []
        beginning = datetime(2026, 11, 18, 6, tzinfo=timezone.utc)
        for day in range(days):
            for step in range(6):
                at = beginning + timedelta(days=day, minutes=step*15)
                ready, collected = at+timedelta(seconds=6), at+timedelta(seconds=5)
                directory = self.root / f"batch-{day}-{step}"
                folder = directory / "captures"
                folder.mkdir(parents=True)
                run = f"fixture-{day}-{step}"
                path = folder / "traffic.json"
                level = 4 if step%3 == 2 else 1
                raw = [{"type": "FeatureCollection", "metadata": {"center_lat": float(actor_input['lat']),
                    "center_lon": float(actor_input['lon']), "zoom": 16, "tile_radius": 0,
                    "seconds_in_week": -1, "tiles_fetched": 1}, "features": [{"type": "Feature",
                    "geometry": {"type": "LineString", "coordinates": list(section["geometry"].coords)},
                    "properties": {"speed_level": level, "tile_x": x, "tile_y": y}}]}]
                path.write_text(json.dumps(raw))
                meta = {"actor": ACTORS['traffic'], "status": "SUCCEEDED", "input": actor_input,
                    "run_id": run, "request_started_at": at.isoformat(), "response_received_at": collected.isoformat(),
                    "available_at": ready.isoformat(), "max_charge_usd": .05, "reported_usage_usd": .0001}
                path.with_suffix('.metadata.json').write_text(json.dumps(meta))
                source = capture_features(path)[0][0]['properties']
                (directory/'plan.json').write_text(json.dumps({"requests": [patch]}))
                (directory/'execution.json').write_text(json.dumps({"attempts": [{"status": "SUCCEEDED",
                    "patch_id": "patch", "output": str(path)}]}))
                directories.append(directory)
                reviews.append({"graph_version": self.network.graph_version, "match_version": "fixture-matches",
                    "run_id": run, "section_id": 0, "section_key": section["section_key"],
                    "interval_id": source['interval_id'],
                    "direction": "unspecified", "reviewer": "synthetic fixture", "match_evidence": "Fixture explicitly assigns source to this section",
                    "source_observation_time_verified": False,
                    "segment_id": run+":fragment", "source_payload_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "section_start_m": 0, "section_end_m": section["matching_length_m"],
                    "section_geometry_length_m": section["matching_length_m"], "raw_speed_level": level,
                    "collected_at": collected.isoformat(), "available_at": ready.isoformat(),
                    "request_started_at": at.isoformat(), "response_received_at": collected.isoformat()})
        review_path = self.root/'section_observations.json'
        review_path.write_text(json.dumps({"graph_version": self.network.graph_version, "observation_unit": "road_section",
            "direction": "unspecified", "match_version": "fixture-matches", "observations": reviews}))
        return directories, review_path

    def test_builder_preserves_sections_partial_support_and_physical_cost_units(self):
        directories, reviews = self.captures()
        raw, report = build_dataset(self.network, self.region, directories, [reviews,reviews])
        self.assertEqual(report['reviewed_fragments'],6)
        self.assertEqual(report['network_requests'],0)
        dataset = validate_dataset(self.network, self.region, raw)
        self.assertEqual(len(dataset['weights']),5)  # Opposing arcs count once.
        self.assertTrue(all('edge_id' not in row for response in raw['responses'] for row in response['observations']))
        result = replay(dataset,6,'fixed_rotation')
        self.assertEqual(result['summary']['reserved_units'],6)
        self.assertEqual(result['summary']['attempt_status_counts'],{'SUCCEEDED':6})
        self.assertIsNone(result['summary']['reconciled_selected_gross_usd'])
        examples, preparation = build_examples(dataset,cells_per_edge=3)
        self.assertTrue(examples)
        self.assertEqual(preparation['observation_unit'],'road_section')
        self.assertTrue(all('section_id' in row and 'edge_id' not in row for row in examples))
        for response in raw['responses']:
            for row in response['observations']: row['edge_id']=0
        with self.assertRaisesRegex(ValueError,'no directed edge'):
            validate_dataset(self.network,self.region,raw)

    def test_builder_refuses_wrong_provenance_and_conflicting_duplicate_reviews(self):
        directories, reviews = self.captures()
        payload=json.loads(reviews.read_text())
        payload['observations'][0]['source_payload_sha256']='not-the-source'
        reviews.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError,'raw-capture provenance'):
            build_dataset(self.network,self.region,directories,[reviews])

    def test_missing_reference_slot_is_unknown_and_duplicate_patch_runs_are_refused(self):
        directories,reviews=self.captures()
        raw,_=build_dataset(self.network,self.region,directories,[reviews])
        missing=raw['reference_checkpoints'][2]
        missing['observations']=[]  # Declared attempted support remains, so this is a real gap.
        dataset=validate_dataset(self.network,self.region,raw)
        self.assertGreater(reference_changes(dataset)['continuity_breaks'],0)
        raw['responses'].append(deepcopy(raw['responses'][0]))
        with self.assertRaisesRegex(ValueError,'duplicate request identity'):
            validate_dataset(self.network,self.region,raw)

    def test_review_cannot_change_source_categories(self):
        directories,reviews=self.captures()
        payload=json.loads(reviews.read_text())
        payload['observations'][0]['raw_speed_level']=3
        reviews.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError,'category/interval'):
            build_dataset(self.network,self.region,directories,[reviews])

    def test_missing_unrelated_section_sample_does_not_invent_a_continuity_break(self):
        directories,reviews=self.captures()
        raw,_=build_dataset(self.network,self.region,directories,[reviews])
        dataset=validate_dataset(self.network,self.region,raw)
        before=reference_changes(dataset)
        at=min(dataset['checkpoints'])+timedelta(seconds=1)
        dataset['checkpoints'][at]=[]
        dataset['checkpoint_scope'][at]={1}  # A different patch sampled another road.
        after=reference_changes(dataset)
        self.assertEqual(before['events'],after['events'])
        self.assertGreater(len(after['events']),0)

    def test_end_to_end_section_training_replay_map_and_monthly_projection(self):
        directories,reviews=self.captures(days=14)
        raw,_=build_dataset(self.network,self.region,directories,[reviews])
        dataset=validate_dataset(self.network,self.region,raw)
        out=self.root/'study'
        report=run_study(self.network,self.region,dataset,out,'2026-11-25T00:00:00+02:00',
            '2026-11-28T00:00:00+02:00',budgets=(0,3,6),cells_per_edge=3,plot=False)
        self.assertEqual(report['observation_unit'],'road_section')
        self.assertTrue(report['model']['data_sufficient_for_selection'])
        saved_map=json.loads((out/'map/study.json').read_text())
        self.assertEqual(saved_map['observation_unit'],'road_section')
        self.assertTrue(all('edge_id' not in r['properties'] for r in saved_map['roads']['features']))
        projected,daily=project(out,'0.001')
        full=next(r for r in projected['results'] if r['policy']=='fixed_rotation' and r['budget_units']==24)
        self.assertEqual(Decimal(full['projected_month_tile_charge_usd']),Decimal('.18'))
        self.assertEqual(full['observed_scheduled_days'],4)
        self.assertFalse(projected['all_in_bill_verified'])
        self.assertIsNone(full['projected_month_start_charge_usd'])
        self.assertEqual(projected['network_requests'],0)


if __name__=='__main__': unittest.main()
