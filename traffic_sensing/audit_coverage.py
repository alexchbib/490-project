"""Compare spatial coverage of saved areas at equal tile allowances. No HTTP or ML."""
import argparse
import csv
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .recommend_collected import choose_areas
from .region import DEFAULT_REGION, contains, load_region, on_segment


def geometry_intersects_region(geometry, ring):
    """True if any line segment touches the polygon, including edge crossings."""
    lines = [geometry["coordinates"]] if geometry["type"] == "LineString" else geometry["coordinates"]
    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    for line in lines:
        if any(contains(point, ring) for point in line):
            return True
        for a, b in zip(line, line[1:]):
            for c, d in zip(ring, ring[1:]):
                if (on_segment(a, c, d) or on_segment(b, c, d)
                        or on_segment(c, a, b) or on_segment(d, a, b)):
                    return True
                if cross(a, b, c) * cross(a, b, d) < 0 and cross(c, d, a) * cross(c, d, b) < 0:
                    return True
    return False


def load_actions(path, region, zoom=16):
    frame = pd.read_csv(path)
    ring = next(f["geometry"]["coordinates"][0] for f in region["features"]
                if f.get("properties", {}).get("role") == "monitoring_extent")
    retained, included = [], {}
    for row in frame.to_dict("records"):
        payload = json.loads(row["actor_input"])
        if payload["zoom"] != zoom:
            continue  # Geometry detail changes with zoom: compare one resolution.
        interval = row["interval_id"]
        if interval not in included:
            included[interval] = geometry_intersects_region(json.loads(row["geometry"]), ring)
        retained.append({**row, "keep": included[interval]})
    if not retained:
        raise ValueError(f"No captured areas at zoom {zoom}; prepare captures first")
    actions = []
    for action_id, group in pd.DataFrame(retained).groupby("action_id"):
        # A later snapshot replaces that area's previous geometry set.
        latest = group.loc[pd.to_datetime(group.capture_at, utc=True) == pd.to_datetime(group.capture_at, utc=True).max()]
        first = latest.iloc[0]
        actions.append({"action_id": action_id, "expected_tiles": int(first.expected_tiles),
            "actor_input": json.loads(first.actor_input), "capture_at": first.capture_at,
            "intervals": sorted(set(latest.loc[latest.keep, "interval_id"]))})
    return sorted(actions, key=lambda action: (action["capture_at"], action["action_id"]))


def covered(actions):
    return set().union(*(set(action["intervals"]) for action in actions)) if actions else set()


def order_selection(actions, allowance):
    selected = []
    for action in actions:
        if action["expected_tiles"] <= allowance:
            selected.append(action)
            allowance -= action["expected_tiles"]
    return selected


def compare(actions, budgets, trials=100, seed=42):
    if trials < 1:
        raise ValueError("Random trials must be positive")
    universe = covered(actions)
    if not universe:
        raise ValueError("No observed geometry intersects the target region")
    rows, selections = [], {}
    priorities = dict.fromkeys(universe, 1.)  # Static geography, no learned probabilities.
    for budget in budgets:
        if not isinstance(budget, int) or budget < 0:
            raise ValueError("Tile budgets must be nonnegative integers")
        selected, remaining = choose_areas(actions, priorities, budget)
        selections[str(budget)] = [{key: value for key, value in action.items() if key != "intervals"}
                                   for action in selected]
        count = len(covered(selected))
        ordered = order_selection(actions, budget)
        rng = random.Random(seed)
        random_counts, random_tiles = [], []
        for _ in range(trials):
            permutation = rng.sample(actions, len(actions))
            sampled = order_selection(permutation, budget)
            random_counts.append(len(covered(sampled)))
            random_tiles.append(sum(a["expected_tiles"] for a in sampled))
        rows.append({"allowed_tiles": budget, "greedy_tiles": budget - remaining,
            "greedy_areas": len(selected), "greedy_geometry_count": count,
            "greedy_known_geometry_fraction": count / len(universe),
            "capture_order_tiles": sum(a["expected_tiles"] for a in ordered),
            "capture_order_geometry_count": len(covered(ordered)),
            "random_mean_tiles": sum(random_tiles) / trials,
            "random_mean_geometry_count": sum(random_counts) / trials,
            "random_min_geometry_count": min(random_counts),
            "random_max_geometry_count": max(random_counts)})
    return rows, selections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("outputs/collected"))
    parser.add_argument("--region", type=Path, default=DEFAULT_REGION)
    parser.add_argument("--zoom", type=int, default=16)
    parser.add_argument("--budgets", nargs="+", type=int, default=[25, 50, 100, 200, 400, 825])
    parser.add_argument("--random-trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/coverage_audit"))
    args = parser.parse_args()
    try:
        actions = load_actions(args.data / "traffic_intervals.csv", load_region(args.region), args.zoom)
        rows, selections = compare(actions, sorted(set(args.budgets)), args.random_trials, args.seed)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "coverage_by_budget.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    universe = covered(actions)
    summary = {"zoom": args.zoom, "candidate_areas": len(actions),
        "observed_geometry_count": len(universe),
        "all_areas_tile_units": sum(a["expected_tiles"] for a in actions),
        "summed_area_geometry_memberships": sum(len(a["intervals"]) for a in actions),
        "capture_time_min": min(a["capture_at"] for a in actions),
        "capture_time_max": max(a["capture_at"] for a in actions),
        "random_trials": args.random_trials, "seed": args.seed, "executed": False,
        "target": "Union of observed exact-geometry intervals intersecting the draft polygon at one zoom",
        "results": rows, "selected_areas_by_budget": selections,
        "limitations": ["Descriptive spatial audit of saved captures, not a held-out monitoring evaluation",
            "100% means all observed geometry in this audit, not every Beirut road",
            "Exact geometry identities can fragment/overlap physical roads; no verified direction or map matching",
            "Geometry snapshots have different times; future area footprints may change",
            "Greedy coverage is a heuristic, not a proof of optimality",
            "Random ranges reflect random subset choices, not confidence intervals for future traffic",
            "Actual tile use is reported separately from allowance; dollar savings are not estimated"]}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    figure, axis = plt.subplots(figsize=(8.5, 5))
    budgets = [row["allowed_tiles"] for row in rows]
    axis.plot(budgets, [100 * row["greedy_known_geometry_fraction"] for row in rows], "o-", label="Greedy coverage")
    axis.plot(budgets, [100 * row["random_mean_geometry_count"] / len(universe) for row in rows], "o--", label="Random areas (mean)")
    axis.plot(budgets, [100 * row["capture_order_geometry_count"] / len(universe) for row in rows], "o:", label="Capture order")
    axis.set(xlabel="Allowed fetched tile units per snapshot", ylabel="Observed geometry retained (%)",
             title="Spatial audit of saved Beirut captures — no traffic accuracy claim", ylim=(0, 103))
    axis.legend()
    axis.grid(alpha=.25)
    figure.tight_layout()
    figure.savefig(args.output / "coverage_by_budget.png", dpi=160)
    plt.close(figure)
    print(f"Audited {len(actions)} areas and {len(universe)} observed geometries at zoom {args.zoom}; no collection.")
    for row in rows:
        print(f"Allowance {row['allowed_tiles']}: greedy {row['greedy_known_geometry_fraction']:.1%} "
              f"of known geometry using {row['greedy_tiles']} tiles / {row['greedy_areas']} areas; "
              f"random mean {row['random_mean_geometry_count'] / len(universe):.1%}.")
    print(f"Report and plot: {args.output.resolve()}")


if __name__ == "__main__":
    main()
