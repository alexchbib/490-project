"""Shared fixed-grid traffic patches and partial expected graph coverage. No requests."""
import math
from numbers import Integral

from shapely.geometry import LineString, box
from shapely.strtree import STRtree

from .region import tile_bounds, tile_xy


def line_tiles(geometry, zoom):
    """Intersect every polyline segment with tile boxes, including boundary touches.

    Sampling vertices alone misses cells crossed by a long straight segment. Source
    geometry and tile boxes are both lon/lat; no metric buffer is implied here.
    """
    if isinstance(zoom, bool) or not isinstance(zoom, Integral) or not 10 <= zoom <= 18:
        raise ValueError("Zoom must be an integer between 10 and 18")
    if geometry.geom_type != "LineString" or geometry.is_empty or not geometry.is_valid:
        raise ValueError("A corridor needs a valid nonempty LineString")
    found, n = set(), 2 ** zoom
    for a, b in zip(geometry.coords, list(geometry.coords)[1:]):
        ax, ay = tile_xy(a[1], a[0], zoom)
        bx, by = tile_xy(b[1], b[0], zoom)
        left, right = max(0, min(ax, bx) - 1), min(n - 1, max(ax, bx) + 1)
        top, bottom = max(0, min(ay, by) - 1), min(n - 1, max(ay, by) + 1)
        if (right - left + 1) * (bottom - top + 1) > 50000:
            raise ValueError("Corridor segment is too large for this planner")
        segment = LineString([a, b])
        for x in range(left, right + 1):
            for y in range(top, bottom + 1):
                if segment.intersects(box(*tile_bounds(x, y, zoom))):
                    found.add((x, y))
    return found


def validate_grid(zoom, radius):
    if type(zoom) is not int or not 10 <= zoom <= 18 or type(radius) is not int or not 0 <= radius <= 5:
        raise ValueError("Patch grid requires integer zoom 10–18 and radius 0–5")


def patch_key(x, y, radius):
    side = 2 * radius + 1
    return x // side, y // side


def patch_descriptor(key, zoom, radius):
    side = 2 * radius + 1
    x, y = key[0] * side + radius, key[1] * side + radius
    if x - radius < 0 or y - radius < 0 or x + radius >= 2 ** zoom or y + radius >= 2 ** zoom:
        raise ValueError("A requested patch crosses Web Mercator bounds")
    left, _, _, north = tile_bounds(x - radius, y - radius, zoom)
    _, south, right, _ = tile_bounds(x + radius, y + radius, zoom)
    return {"patch_id": f"{zoom}_{x}_{y}_r{radius}", "center_tile": [x, y],
            "bounds": [left, south, right, north], "tile_units": side ** 2}


def union_ranges(ranges):
    merged = []
    for start, end in sorted(ranges):
        if end <= start:
            continue
        if merged and start <= merged[-1][1] + 1e-12:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def range_size(ranges):
    return math.fsum(end - start for start, end in union_ranges(ranges))


def fractions_in_box(line, bounds):
    """Clip each straight segment, preserving fraction identity even on looping roads.

    Fractions use the same lon/lat polyline parameter as the saved graph map. Their
    share of source length is a planning approximation, not confirmed observation.
    """
    region, offset, result = box(*bounds), 0., []
    total = line.length
    for a, b in zip(line.coords, list(line.coords)[1:]):
        segment = LineString([a, b])
        length = segment.length
        clipped = segment.intersection(region)
        if length and clipped.geom_type == "LineString" and clipped.length:
            start = segment.project(clipped.boundary.geoms[0])
            end = segment.project(clipped.boundary.geoms[-1])
            result.append(((offset + min(start, end)) / total, (offset + max(start, end)) / total))
        offset += length
    return union_ranges(result)


def build_patch_catalog(network, routes, weights, zoom=16, radius=2):
    """All corridor patches plus potential target support, including off-route roads."""
    validate_grid(zoom, radius)
    edge_tiles, query_keys, keys = {}, {}, set()
    for query in routes:
        needed = set()
        for edge in query["expected_edge_ids"]:
            if edge not in edge_tiles:
                edge_tiles[edge] = line_tiles(network.graph.edges[network.edge_index[edge]]["geometry"], zoom)
            needed.update(patch_key(x, y, radius) for x, y in edge_tiles[edge])
        query_keys[query["query_id"]] = needed
        keys.update(needed)
    edges = sorted(weights)
    geometries = [network.graph.edges[network.edge_index[edge]]["geometry"] for edge in edges]
    tree = STRtree(geometries)
    patches, query_patches = {}, {}
    for key in sorted(keys):
        patch = patch_descriptor(key, zoom, radius)
        support = {}
        for index in tree.query(box(*patch["bounds"]), predicate="intersects"):
            pieces = fractions_in_box(geometries[index], patch["bounds"])
            if pieces:
                support[edges[index]] = pieces
        patches[patch["patch_id"]] = {**patch, "expected_support": support}
    for query_id, needed in query_keys.items():
        query_patches[query_id] = {patch_descriptor(key, zoom, radius)["patch_id"] for key in needed}
    return patches, query_patches
