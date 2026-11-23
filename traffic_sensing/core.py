"""Acquisition geometry and scheduling. No access to hidden reference traffic."""
from dataclasses import dataclass
import networkx as nx
import numpy as np


@dataclass(frozen=True)
class Query:
    id: str
    origin: int
    destination: int
    edges: tuple[int, ...]


def make_network(size=4):
    """Toy grid, NOT actual Beirut roads. Opposing directions are separate edges."""
    graph = nx.DiGraph()
    for row in range(size):
        for col in range(size):
            node = row * size + col
            graph.add_node(node, pos=(col, -row))
            for dr, dc in [(0, 1), (1, 0)]:
                nr, nc = row + dr, col + dc
                if nr < size and nc < size:
                    other = nr * size + nc
                    graph.add_edge(node, other)
                    graph.add_edge(other, node)
    edges = list(graph.edges)
    lookup = {edge: index for index, edge in enumerate(edges)}
    queries = []
    for origin in graph.nodes:
        for destination in graph.nodes:
            if origin == destination:
                continue
            path = nx.shortest_path(graph, origin, destination)
            if len(path) < 3:
                continue
            covered = tuple(lookup[pair] for pair in zip(path, path[1:]))
            queries.append(Query(f"{origin}->{destination}", origin, destination, covered))
    return graph, edges, queries


def coverage_pool(queries, count, weights):
    """Greedy static endpoint selection; unit query costs, no traffic inputs."""
    remaining = list(queries)
    selected, covered = [], set()
    while remaining and len(selected) < count:
        best = max(remaining, key=lambda q: sum(weights[e] for e in q.edges if e not in covered))
        selected.append(best)
        covered.update(best.edges)
        remaining.remove(best)
    return selected


def allowance(step_in_day, daily_budget, steps_per_day):
    """Pace an integer daily budget; remainder is distributed through the day."""
    return ((step_in_day + 1) * daily_budget // steps_per_day
            - step_in_day * daily_budget // steps_per_day)


class Monitor:
    def __init__(self, edge_count):
        self.value = np.full(edge_count, np.nan)
        self.previous = np.full(edge_count, np.nan)
        self.updated = np.full(edge_count, -1, dtype=int)

    def reveal(self, step, observations):
        """Only collected observations enter the state; never pass the reference row."""
        for edge, value in observations.items():
            self.previous[edge] = self.value[edge]
            self.value[edge] = value
            self.updated[edge] = step

    def features(self, step, timestamp, rain, neighbors):
        known = self.updated >= 0
        age = np.where(known, step - self.updated, 192)
        delta = np.nan_to_num(self.value - self.previous, nan=0.0)
        nearby = []
        for indices in neighbors:
            # Only last collected observations. Hidden neighboring values are inaccessible.
            valid = [i for i in indices if np.isfinite(self.value[i])]
            nearby.append(float(np.mean(self.value[valid])) if valid else -1.0)
        hour = timestamp.hour + timestamp.minute / 60
        n = len(self.value)
        return np.column_stack([
            age, np.nan_to_num(self.value, nan=-1), delta, known.astype(float),
            np.full(n, np.sin(2 * np.pi * hour / 24)),
            np.full(n, np.cos(2 * np.pi * hour / 24)),
            np.full(n, timestamp.dayofweek), np.full(n, rain), nearby,
        ])


FEATURES = ["age_steps", "last_category", "last_observed_change", "has_observation",
            "hour_sin", "hour_cos", "day_of_week", "rain", "last_neighbor_category"]


def query_priorities(pool, priority, count):
    """Greedy weighted maximum coverage; count overlapping directed edges once."""
    selected, covered = [], set()
    remaining = list(pool)
    while remaining and len(selected) < count:
        best = max(remaining, key=lambda q: sum(priority[e] for e in q.edges if e not in covered))
        if sum(priority[e] for e in best.edges if e not in covered) <= 0:
            break
        selected.append(best)
        covered.update(best.edges)
        remaining.remove(best)
    return selected
