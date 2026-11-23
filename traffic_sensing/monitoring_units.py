"""Shared identity helpers: a road section is never a directed traffic label."""


def observation_id(row):
    return row["section_id"] if "section_id" in row else row["edge_id"]


def action_units(action):
    return action.get("expected_section_ids", action.get("expected_edge_ids", []))


def support_catalog(network, unit="directed_edge"):
    if unit == "directed_edge":
        return {key: dict(network.graph.edges[location]) for key, location in network.edge_index.items()}
    if unit != "road_section":
        raise ValueError("Unknown monitoring observation unit")
    from .map_matching import SectionMatcher
    matcher = SectionMatcher(network)
    return {key: {**network.graph.edges[network.edge_index[group["representative"]]],
                  "geometry": group["geometry"], "member_edge_ids": group["members"],
                  "matching_length_m": matcher.by_id[group["representative"]].length}
            for key, group in matcher.sections.items()}
