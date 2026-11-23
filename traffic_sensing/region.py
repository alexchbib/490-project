"""Editable monitoring geometry and standard Web Mercator candidate tiles. No HTTP."""
import json
import math
from pathlib import Path

DEFAULT_REGION = Path(__file__).resolve().parent.parent / "config/greater_beirut.geojson"


def load_region(path=DEFAULT_REGION):
    data = json.loads(Path(path).read_text())
    polygons = [f for f in data["features"] if f.get("properties", {}).get("role") == "monitoring_extent"]
    if len(polygons) != 1 or polygons[0]["geometry"]["type"] != "Polygon":
        raise ValueError("Region must have exactly one monitoring-extent Polygon")
    rings = polygons[0]["geometry"]["coordinates"]
    if len(rings) != 1 or len(rings[0]) < 4 or rings[0][0] != rings[0][-1]:
        raise ValueError("Region requires one closed polygon ring without holes")
    return data


def landmark(area, path=DEFAULT_REGION):
    for feature in load_region(path)["features"]:
        if feature.get("id") == area and feature.get("properties", {}).get("role") == "landmark":
            lon, lat = feature["geometry"]["coordinates"]
            return lat, lon
    raise ValueError(f"Unknown named area: {area}")


def tile_xy(latitude, longitude, zoom):
    if not isinstance(zoom, int) or not 0 <= zoom <= 22:
        raise ValueError("Zoom must be an integer between 0 and 22")
    if not -85.05112878 <= latitude <= 85.05112878 or not -180 <= longitude <= 180:
        raise ValueError("Coordinates outside Web Mercator bounds")
    n = 2 ** zoom
    x = math.floor((longitude + 180) / 360 * n)
    y = math.floor((1 - math.asinh(math.tan(math.radians(latitude))) / math.pi) / 2 * n)
    return max(0, min(n - 1, x)), max(0, min(n - 1, y))


def tile_bounds(x, y, zoom):
    n = 2 ** zoom
    lat = lambda row: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * row / n))))
    return x / n * 360 - 180, lat(y + 1), (x + 1) / n * 360 - 180, lat(y)


def on_segment(point, a, b):
    cross = (point[0] - a[0]) * (b[1] - a[1]) - (point[1] - a[1]) * (b[0] - a[0])
    return abs(cross) <= 1e-12 and min(a[0], b[0]) - 1e-12 <= point[0] <= max(a[0], b[0]) + 1e-12 and min(a[1], b[1]) - 1e-12 <= point[1] <= max(a[1], b[1]) + 1e-12


def contains(point, ring):
    inside = False
    for a, b in zip(ring, ring[1:]):
        if on_segment(point, a, b):
            return True
        if (a[1] > point[1]) != (b[1] > point[1]):
            crossing = a[0] + (point[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if point[0] < crossing:
                inside = not inside
    return inside


def intersects_tile(bounds, ring):
    west, south, east, north = bounds
    corners = [(west, south), (east, south), (east, north), (west, north), (west, south)]
    if any(contains(p, ring) for p in corners[:-1]) or any(west <= p[0] <= east and south <= p[1] <= north for p in ring):
        return True
    def orientation(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    for a, b in zip(ring, ring[1:]):
        for c, d in zip(corners, corners[1:]):
            if any([on_segment(c, a, b), on_segment(d, a, b), on_segment(a, c, d), on_segment(b, c, d)]):
                return True
            if orientation(a, b, c) * orientation(a, b, d) < 0 and orientation(c, d, a) * orientation(c, d, b) < 0:
                return True
    return False


def candidate_tiles(data, zoom=17):
    ring = next(f["geometry"]["coordinates"][0] for f in data["features"]
                if f.get("properties", {}).get("role") == "monitoring_extent")
    west, east = min(p[0] for p in ring), max(p[0] for p in ring)
    south, north = min(p[1] for p in ring), max(p[1] for p in ring)
    left, top = tile_xy(north, west, zoom)
    right, bottom = tile_xy(south, east, zoom)
    if (right - left + 1) * (bottom - top + 1) > 50000:
        raise ValueError("Planning grid too large; reduce zoom or monitoring extent")
    tiles = []
    for x in range(left, right + 1):
        for y in range(top, bottom + 1):
            bounds = tile_bounds(x, y, zoom)
            if not intersects_tile(bounds, ring):
                continue
            w, s, e, n = bounds
            tiles.append({"tile_id": f"{zoom}/{x}/{y}", "tile_x": x, "tile_y": y, "zoom": zoom,
                          "latitude": (s + n) / 2, "longitude": (w + e) / 2,
                          "radius": 0, "expected_tile_units": 1, "bounds": bounds})
    return tiles
