"""The monthly Mapbox guard has one value, shared by the collector and the collection workflow."""

import inspect
from pathlib import Path
import re
import unittest

from traffic_sensing import corridor_collector
from traffic_sensing.corridor_collector import MAPBOX_MONTHLY_REQUEST_CAP, collect_snapshot

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "collect_beirut_corridors.yml"
MAPBOX_FREE_MONTHLY_REQUESTS = 100_000


class CollectionCapTests(unittest.TestCase):
    def test_cap_is_below_the_free_tier(self):
        self.assertEqual(MAPBOX_MONTHLY_REQUEST_CAP, 90_000)
        self.assertLess(MAPBOX_MONTHLY_REQUEST_CAP, MAPBOX_FREE_MONTHLY_REQUESTS)

    def test_collector_defaults_use_the_shared_cap(self):
        default = inspect.signature(collect_snapshot).parameters["max_monthly_requests"].default
        self.assertEqual(default, MAPBOX_MONTHLY_REQUEST_CAP)
        source = inspect.getsource(corridor_collector.main)
        self.assertIn('"--max-monthly-requests", type=int, default=MAPBOX_MONTHLY_REQUEST_CAP', source)

    def test_workflow_passes_the_same_cap_exactly_once(self):
        text = WORKFLOW.read_text(encoding="utf-8")
        args_lines = [line for line in re.findall(r'^\s*ARGS="([^"]*)"', text, flags=re.MULTILINE)
                      if "--provider" in line]
        self.assertEqual(len(args_lines), 1)
        tokens = args_lines[0].split()
        self.assertEqual(" ".join(tokens).count("--max-monthly-requests"), 1)
        self.assertEqual(tokens.count("--max-monthly-requests"), 1)
        value = tokens[tokens.index("--max-monthly-requests") + 1]
        self.assertEqual(value, str(MAPBOX_MONTHLY_REQUEST_CAP))

    def test_workflow_command_line_uses_only_collector_options(self):
        """Catches glued tokens such as '90000--max-charge-usd' that a value regex would miss."""
        args = re.search(r'^\s*ARGS="([^"]*)"', WORKFLOW.read_text(encoding="utf-8"), flags=re.MULTILINE).group(1)
        options = set(re.findall(r'add_argument\("(--[a-z-]+)"', inspect.getsource(corridor_collector.main)))
        flags = [token for token in args.split() if token.startswith("--")]
        self.assertTrue(flags)
        self.assertEqual([f for f in flags if f not in options], [])
        self.assertEqual([t for t in args.split() if re.search(r"\d--", t)], [])

    def test_full_schedule_fits_a_31_day_month_under_the_cap(self):
        # 26 runs/day x 61 corridors (one request each) is the documented full schedule.
        self.assertLessEqual(26 * 61 * 31, MAPBOX_MONTHLY_REQUEST_CAP)


if __name__ == "__main__":
    unittest.main()
