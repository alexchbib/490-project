"""Run: python3 -m traffic_sensing.experiment --output outputs/demo"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/traffic-sensing-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, average_precision_score

from .core import (FEATURES, Monitor, allowance, coverage_pool, make_network,
                   query_priorities)
from .data import ReplayCollector, synthetic_reference


def neighbor_indices(edges):
    return [[j for j, other in enumerate(edges)
             if j != i and set(edge) & set(other)] for i, edge in enumerate(edges)]


def training_examples(times, rain, reference, queries, neighbors, seed):
    """Generate stale states with random query histories in the specified period.

    Targets use the hidden reference, as supervised labels may. Features never do.
    Build targets BEFORE revealing the current step's selected observations.
    """
    rng = np.random.default_rng(seed)
    state = Monitor(reference.shape[1])
    collector = ReplayCollector(reference)
    features, targets = [], []
    for step, timestamp in enumerate(times):
        x = state.features(step, timestamp, rain[step], neighbors)
        known = np.isfinite(state.value)
        if known.any():
            features.append(x[known])
            targets.append((reference[step, known] != state.value[known]).astype(int))
        # Vary training histories so that the model sees multiple staleness levels.
        if step % 96 == 0:
            refresh_probability = rng.uniform(.2, 1.)
        if rng.random() < refresh_probability:
            selected = rng.choice(len(queries), size=int(rng.integers(1, 4)), replace=False)
            observed = {}
            for index in selected:
                observed.update(collector.collect(queries[index], step))
            state.reveal(step, observed)
    return np.concatenate(features), np.concatenate(targets)


def changed_probability(model, features):
    if 1 not in model.classes_:
        return np.zeros(len(features))
    return model.predict_proba(features)[:, list(model.classes_).index(1)]


def simulate(times, rain, collector, edge_count, pool, neighbors, budget,
             adaptive=False, model=None, seed=0):
    """Policy execution: deliberately takes NO reference array.

    Each yielded snapshot is evaluated outside this function. Synthetic requests
    succeed immediately at unit cost; failure/latency must be modeled for deployment.
    """
    state = Monitor(edge_count)
    cursor = 0
    sentinel_hour = -1
    rng = np.random.default_rng(seed)
    for step, timestamp in enumerate(times):
        quota = allowance(step % 96, budget, 96)
        if adaptive:
            features = state.features(step, timestamp, rain[step], neighbors)
            probability = changed_probability(model, features)
            unknown = state.updated < 0
            age = np.where(unknown, 192, step - state.updated)
            # Equal road importance. Small age bonus plus occasional sentinel checks
            # prevent purely confidence-driven starvation. No hard freshness guarantee.
            priority = probability + .05 * np.minimum(age / 24, 1)
            priority[unknown] = 1.05
            selected = []
            # First available allowance in each hour funds a random sentinel.
            # This also works when pacing gives zero allowance at the hour boundary.
            if quota and step // 4 != sentinel_hour:
                selected.append(pool[int(rng.integers(len(pool)))])
                priority[list(selected[0].edges)] = 0
                sentinel_hour = step // 4
            remaining = [q for q in pool if q not in selected]
            selected += query_priorities(remaining, priority, quota - len(selected))
        else:
            selected = [pool[(cursor + j) % len(pool)] for j in range(quota)]
            cursor = (cursor + quota) % len(pool)
        observations = {}
        for query in selected:
            observations.update(collector.collect(query, step))
        state.reveal(step, observations)
        yield step, selected, state.value.copy(), state.updated.copy()


def evaluate(times, rain, reference, pool, neighbors, budget, adaptive, model, seed):
    rows, events, snapshots, freshness = [], [], [], []
    for step, selected, cached, updated in simulate(
            times, rain, ReplayCollector(reference), reference.shape[1], pool,
            neighbors, budget, adaptive, model, seed):
        known = np.isfinite(cached)
        # Unknown information counts as unavailable/outdated, never as correct.
        changed = (~known) | (cached != reference[step])
        fresh = known & ((step - updated) <= 6)  # 90 minutes on this 15-minute grid.
        rows.append({"timestamp": times[step], "day": times[step].date(),
                     "queries": len(selected), "outdated_rate": changed.mean(),
                     "unknown_rate": (~known).mean(), "fresh_90min": fresh.mean(),
                     "known_category_mae": (np.abs(cached[known] - reference[step, known]).mean()
                                            if known.any() else np.nan)})
        for query in selected:
            events.append({"timestamp": times[step], "query_id": query.id,
                           "origin": query.origin, "destination": query.destination,
                           "observed_edges": len(query.edges)})
        snapshots.append(cached)
        freshness.append(np.where(known, step - updated, np.nan))
    return pd.DataFrame(rows), events, np.array(snapshots), np.array(freshness)


def draw_network(graph, edges, pool, path, title):
    counts = np.zeros(len(edges))
    for query in pool:
        counts[list(query.edges)] += 1
    fig, ax = plt.subplots(figsize=(7, 6))
    nx.draw_networkx_nodes(graph, nx.get_node_attributes(graph, "pos"), ax=ax, node_size=350)
    nx.draw_networkx_labels(graph, nx.get_node_attributes(graph, "pos"), ax=ax)
    nx.draw_networkx_edges(
        graph, nx.get_node_attributes(graph, "pos"), edgelist=edges,
        edge_color=counts, edge_cmap=plt.cm.viridis, edge_vmin=0,
        edge_vmax=max(1, counts.max()), width=2, arrowsize=14,
        connectionstyle="arc3,rad=0.13", ax=ax)
    # FancyArrowPatch lists do not themselves implement ScalarMappable.
    scalar = plt.cm.ScalarMappable(norm=plt.Normalize(0, max(1, counts.max())), cmap="viridis")
    fig.colorbar(scalar, ax=ax, label="Number of candidate queries covering directed edge")
    ax.set_title(title + "\nSynthetic network — not Beirut")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budgets", type=int, nargs="+", default=[48, 96, 192])
    parser.add_argument("--pool-size", type=int, default=16)
    parser.add_argument("--train-days", type=int, default=7)
    parser.add_argument("--validation-days", type=int, default=2)
    parser.add_argument("--test-days", type=int, default=3)
    args = parser.parse_args()
    graph, edges, queries = make_network()
    if min(args.train_days, args.validation_days, args.test_days) < 1:
        parser.error("Every chronological partition must contain at least one day")
    if not 1 <= args.pool_size <= len(queries):
        parser.error("Invalid pool size")
    if any(b < 1 or b > args.pool_size * 96 for b in args.budgets):
        parser.error("Budgets must be positive and at most pool-size * 96")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    days = args.train_days + args.validation_days + args.test_days
    times, rain, reference = synthetic_reference(len(edges), days, args.seed)
    neighbors = neighbor_indices(edges)
    weights = np.ones(len(edges))
    optimized = coverage_pool(queries, args.pool_size, weights)
    rng = np.random.default_rng(args.seed)
    arbitrary = [queries[i] for i in rng.choice(len(queries), args.pool_size, replace=False)]
    pd.DataFrame([{"query_id": q.id, "origin": q.origin, "destination": q.destination,
                   "edge_ids": " ".join(map(str, q.edges)), "pool": name,
                   "unit_cost": 1}
                  for name, pool in [("arbitrary", arbitrary), ("optimized", optimized)]
                  for q in pool]).to_csv(output / "candidate_queries.csv", index=False)
    pd.DataFrame([{"edge_id": i, "source": u, "destination": v}
                  for i, (u, v) in enumerate(edges)]).to_csv(output / "roads.csv", index=False)
    train_end = args.train_days * 96
    validation_end = train_end + args.validation_days * 96
    x, y = training_examples(times[:train_end], rain[:train_end], reference[:train_end],
                             queries, neighbors, args.seed + 1)
    model = RandomForestClassifier(n_estimators=100, max_depth=10,
                                    min_samples_leaf=25, random_state=args.seed, n_jobs=-1)
    model.fit(x, y)
    vx, vy = training_examples(times[train_end:validation_end], rain[train_end:validation_end],
                               reference[train_end:validation_end], queries, neighbors, args.seed + 2)
    vp = changed_probability(model, vx)
    validation = {"brier_score": float(brier_score_loss(vy, vp)),
                  "constant_train_prevalence_brier": float(brier_score_loss(vy, np.full(len(vy), y.mean()))),
                  "average_precision": float(average_precision_score(vy, vp)),
                  "positive_prevalence": float(vy.mean()),
                  "note": "Random-history validation; deployed policy states can differ."}
    dump(model, output / "refresh_classifier.joblib")
    pd.DataFrame({"feature": FEATURES, "importance": model.feature_importances_}).sort_values(
        "importance", ascending=False).to_csv(output / "feature_importance.csv", index=False)
    test_times, test_rain, truth = times[validation_end:], rain[validation_end:], reference[validation_end:]
    summaries, daily, all_steps, all_events = [], [], [], []
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    demo = None
    demo_budget = sorted(args.budgets)[len(args.budgets) // 2]
    for pool_name, pool in [("arbitrary", arbitrary), ("optimized", optimized)]:
        for adaptive in [False, True]:
            policy = f"{pool_name}_{'adaptive' if adaptive else 'fixed'}"
            series = []
            for budget in sorted(args.budgets):
                steps, events, snapshots, ages = evaluate(test_times, test_rain, truth, pool,
                    neighbors, budget, adaptive, model, args.seed + 3)
                steps["policy"], steps["budget"] = policy, budget
                all_steps.append(steps)
                all_events.extend([{**e, "policy": policy, "budget": budget} for e in events])
                metrics = ["outdated_rate", "unknown_rate", "fresh_90min", "known_category_mae"]
                result = {"policy": policy, "daily_budget": budget,
                          "total_queries": int(steps.queries.sum()),
                          **{key: float(steps[key].mean()) for key in metrics}}
                summaries.append(result)
                series.append(result)
                per_day = steps.groupby("day")[metrics + ["queries"]].mean().reset_index()
                per_day["queries"] = steps.groupby("day").queries.sum().values
                per_day["policy"], per_day["daily_budget"] = policy, budget
                daily.append(per_day)
                if pool_name == "optimized" and adaptive and budget == demo_budget:
                    demo = snapshots, ages
            for ax, metric, title in zip(axes.flat,
                    ["outdated_rate", "fresh_90min", "unknown_rate", "known_category_mae"],
                    ["Outdated or unknown: lower is better", "Observed within 90 min: higher is better",
                     "Never observed: lower is better", "Category MAE on known edges only"]):
                ax.plot([s["daily_budget"] for s in series], [s[metric] for s in series],
                        marker="o", label=policy)
                ax.set_title(title)
                ax.set_xlabel("Successful unit-cost queries per day")
                ax.grid(alpha=.25)
    axes[0, 0].legend(fontsize=8)
    figure.suptitle("SYNTHETIC experiment — held-out days, identical query budgets")
    figure.tight_layout()
    figure.savefig(output / "budget_tradeoff.png", dpi=150)
    plt.close(figure)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / "summary.csv", index=False)
    pd.concat(daily).to_csv(output / "daily_metrics.csv", index=False)
    pd.concat(all_steps).to_csv(output / "step_metrics.csv", index=False)
    pd.DataFrame(all_events).to_csv(output / "query_log.csv", index=False)
    draw_network(graph, edges, arbitrary, output / "arbitrary_endpoints.png", "Arbitrary endpoint pool")
    draw_network(graph, edges, optimized, output / "optimized_endpoints.png", "Coverage-selected endpoint pool")
    snapshots, ages = demo
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    axes[0].imshow((~np.isfinite(snapshots) | (snapshots != truth)).T,
                   aspect="auto", interpolation="nearest", cmap="Reds", vmin=0, vmax=1)
    axes[0].set_ylabel("Directed edge ID")
    axes[0].set_title("Outdated / unknown observations (red), optimized adaptive")
    image = axes[1].imshow(ages.T * 15, aspect="auto", interpolation="nearest", cmap="viridis")
    axes[1].set_ylabel("Directed edge ID")
    axes[1].set_xlabel("15-minute steps in held-out test period")
    fig.colorbar(image, ax=axes[1], label="Observation age (minutes); blank = unknown")
    fig.suptitle(f"SYNTHETIC traffic — budget {demo_budget}/day")
    fig.tight_layout()
    fig.savefig(output / "freshness_and_errors.png", dpi=150)
    plt.close(fig)
    # Selecting an illustrative edge for display uses the evaluator, never the policy.
    edge = int(np.sum(truth[1:] != truth[:-1], axis=0).argmax())
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.step(test_times, truth[:, edge], where="post", label="Hidden reference", alpha=.7)
    ax.step(test_times, snapshots[:, edge], where="post", label="Last collected observation")
    mask = ages[:, edge] == 0
    ax.scatter(test_times[mask], truth[mask, edge], s=15, color="black", label="Observed by selected query")
    ax.set_yticks([0, 1, 2], ["Normal", "Slow", "Jam"])
    ax.set_title(f"SYNTHETIC directed edge {edges[edge]} — no congestion prediction")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output / "route_timeline.png", dpi=150)
    plt.close(fig)
    metadata = {"synthetic": True, "seed": args.seed, "features": FEATURES,
                "train_days": args.train_days, "validation_days": args.validation_days,
                "test_days": args.test_days, "budgets": args.budgets,
                "validation": validation,
                "pool_directed_edge_coverage": {name: len(set(e for q in pool for e in q.edges))
                    for name, pool in [("arbitrary", arbitrary), ("optimized", optimized)]},
                "assumptions": ["Toy graph, not Beirut", "One query reveals categories on its path",
                    "All queries cost one unit and succeed instantly", "Fixed returned paths",
                    "Unknown values count as outdated", "No prediction of congestion",
                    "No claim of global or real-world optimality"]}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nSynthetic artifacts saved to {output.resolve()}")
    print(f"Validation Brier score: {validation['brier_score']:.3f}; constant baseline: "
          f"{validation['constant_train_prevalence_brier']:.3f}")


if __name__ == "__main__":
    main()
