"""Conservative local geometry matching; geometric alignment does not verify traffic direction."""
from dataclasses import asdict, dataclass
import math

from shapely import from_wkt
from shapely.geometry import LineString, Point
from shapely.ops import substring
from shapely.strtree import STRtree


@dataclass(frozen=True)
class MatchSettings:
    distance_m: float = 12.
    angle_degrees: float = 25.
    ambiguity_margin_m: float = 3.
    segment_m: float = 15.
    endpoint_tolerance_m: float = 30.

    def validate(self):
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.distance_m <= 0 or self.segment_m <= 0 or not 0 < self.angle_degrees < 90:
            raise ValueError("Distance/segment length must be positive and angle strictly between 0 and 90")
        if self.ambiguity_margin_m > self.distance_m:
            raise ValueError("Ambiguity margin cannot exceed the distance tolerance")


class LocalMetres:
    """Local equirectangular coordinates, explicitly bounded to a 100 km radius.

    This approximate local calculation avoids a new projection dependency. It is
    neither EPSG:3857 metres nor a claim of survey accuracy. Settings are tolerances.
    """
    radius_m = 6371008.8

    def __init__(self, longitude, latitude):
        self.longitude, self.latitude = longitude, latitude
        self.scale_x = self.radius_m * math.cos(math.radians(latitude)) * math.pi / 180
        self.scale_y = self.radius_m * math.pi / 180
        if abs(latitude) > 70:
            raise ValueError("Local matcher requires a region between 70°S and 70°N")

    def xy(self, coordinate):
        if (len(coordinate) != 2 or any(isinstance(c, bool) or not isinstance(c, (int, float))
                                      or not math.isfinite(c) for c in coordinate)
                or not -180 <= coordinate[0] <= 180 or not -90 <= coordinate[1] <= 90):
            raise ValueError("Expected finite 2D longitude/latitude coordinates")
        point = ((coordinate[0] - self.longitude) * self.scale_x,
                 (coordinate[1] - self.latitude) * self.scale_y)
        if math.hypot(*point) > 100000:
            raise ValueError("Geometry outside the local matcher's 100 km extent")
        return point

    def lonlat(self, coordinate):
        return [coordinate[0] / self.scale_x + self.longitude,
                coordinate[1] / self.scale_y + self.latitude]

    def line(self, coordinates):
        result = LineString([self.xy(point) for point in coordinates])
        if result.is_empty or not result.is_valid or result.length <= 0:
            raise ValueError("Geometry must have positive line length")
        return result


class GeometryMatcher:
    algorithm = "local_geometry_fragment_candidates_v1"
    observation_unit = "directed_edge"

    def __init__(self, network, settings=None):
        self.network, self.settings = network, settings or MatchSettings()
        self.settings.validate()
        nodes = list(network.graph.nodes.values())
        self.projection = LocalMetres(sum(node["lon"] for node in nodes) / len(nodes),
                                      sum(node["lat"] for node in nodes) / len(nodes))
        self.edge_ids, self.lines, self.orientation = [], [], {}
        for edge_id, (u, v, key) in sorted(network.edge_index.items()):
            line = self.projection.line(network.graph.edges[u, v, key]["geometry"].coords)
            a, b = Point(line.coords[0]), Point(line.coords[-1])
            pu = Point(self.projection.xy((network.graph.nodes[u]["lon"], network.graph.nodes[u]["lat"])))
            pv = Point(self.projection.xy((network.graph.nodes[v]["lon"], network.graph.nodes[v]["lat"])))
            forward, reverse = max(a.distance(pu), b.distance(pv)), max(a.distance(pv), b.distance(pu))
            if u != v and min(forward, reverse) <= self.settings.endpoint_tolerance_m and abs(forward - reverse) > 1e-6:
                orientation = "u_to_v" if forward < reverse else "reversed_to_u_to_v"
                if reverse < forward:
                    line = LineString(list(line.coords)[::-1])
            else:
                orientation = "topology_orientation_unverified"
            self.orientation[edge_id] = orientation
            self.edge_ids.append(edge_id)
            self.lines.append(line)
        self.tree = STRtree(self.lines)
        self.by_id = dict(zip(self.edge_ids, self.lines))

    def candidates(self, piece):
        settings = self.settings
        samples = [piece.interpolate(fraction, normalized=True) for fraction in (0., .5, 1.)]
        a, b = piece.coords[0], piece.coords[-1]
        dx, dy = b[0] - a[0], b[1] - a[1]
        if math.hypot(dx, dy) < .01:
            return []
        result = []
        for index in self.tree.query(piece.buffer(settings.distance_m)):
            line, edge_id = self.lines[index], self.edge_ids[index]
            distances = [point.distance(line) for point in samples]
            if max(distances) > settings.distance_m:
                continue
            positions = [line.project(point) for point in samples]
            center = positions[1]
            before, after = line.interpolate(max(0., center - 1)), line.interpolate(min(line.length, center + 1))
            ex, ey = after.x - before.x, after.y - before.y
            denominator = math.hypot(dx, dy) * math.hypot(ex, ey)
            if denominator <= 0:
                continue
            # Axial angle deliberately ignores source coordinate orientation.
            angle = math.degrees(math.acos(min(1., abs((dx * ex + dy * ey) / denominator))))
            start, end = min(positions), max(positions)
            if angle > settings.angle_degrees or end - start < .5 * piece.length:
                continue
            u, v, _ = self.network.edge_index[edge_id]
            result.append({"edge_id": edge_id, "u": u, "v": v,
                "name": self.network.graph.edges[self.network.edge_index[edge_id]].get("name", ""),
                "highway": self.network.graph.edges[self.network.edge_index[edge_id]].get("highway", "unknown"),
                "mean_distance_m": sum(distances) / len(distances), "max_distance_m": max(distances),
                "axial_angle_degrees": angle, "edge_start_m": start, "edge_end_m": end,
                "edge_geometry_length_m": line.length, "topology_orientation": self.orientation[edge_id]})
        return sorted(result, key=lambda row: (row["mean_distance_m"], row["edge_id"]))

    def match(self, geometry):
        if not isinstance(geometry, dict) or geometry.get("type") not in {"LineString", "MultiLineString"}:
            raise ValueError("Only LineString/MultiLineString traffic geometry is supported")
        parts = [geometry["coordinates"]] if geometry["type"] == "LineString" else geometry["coordinates"]
        if not isinstance(parts, (list, tuple)) or not parts:
            raise ValueError("Traffic geometry must contain line parts")
        # Validate all parts before emitting any result, including wrong-city coordinates.
        lines = [self.projection.line(points) for points in parts]
        result = []
        for part_index, line in enumerate(lines):
            count = math.ceil(line.length / self.settings.segment_m)
            if count > 10000:
                raise ValueError("Traffic interval has too many segments for this local matcher")
            for piece_index in range(count):
                start = piece_index * line.length / count
                end = (piece_index + 1) * line.length / count
                piece = substring(line, start, end)
                candidates = self.candidates(piece)
                near = [row for row in candidates if row["mean_distance_m"] <=
                        candidates[0]["mean_distance_m"] + self.settings.ambiguity_margin_m] if candidates else []
                status = self.candidate_status(near)
                result.append({"part_index": part_index, "piece_index": piece_index,
                    "source_start_m": start, "source_end_m": end, "source_length_m": piece.length,
                    "geometry": {"type": "LineString", "coordinates": [self.projection.lonlat(p) for p in piece.coords]},
                    "spatial_status": status, "near_candidate_edge_ids": [row["edge_id"] for row in near],
                    "candidates": candidates, "edge_id": None, "usable_directed_observation": False,
                    "review_status": "pending", **self.observation_fields()})
        return result

    def candidate_status(self, near):
        if not near:
            return "unmatched"
        if len(near) == 1:
            return "spatial_candidate_direction_unverified"
        if len({frozenset((row["u"], row["v"])) for row in near}) == 1:
            return ("ambiguous_direction" if len({(row["u"], row["v"]) for row in near}) > 1
                    else "ambiguous_parallel_edges")
        return "ambiguous_roads"

    def observation_fields(self):
        return {"observation_unit": self.observation_unit}


class SectionMatcher(GeometryMatcher):
    """Match unspecified-direction observations to explicitly identified OSM sections.

    Opposing arcs share a section only when the graph exporter declared the same
    provenance/geometry identity. Nearby or parallel roads are never merged.
    """
    algorithm = "undirected_osm_section_candidates_v1"
    observation_unit = "road_section"

    def __init__(self, network, settings=None):
        super().__init__(network, settings)
        groups = {}
        for edge_id, location in sorted(network.edge_index.items()):
            attrs = network.graph.edges[location]
            if not all(key in attrs for key in ("section_id", "section_key", "section_geometry", "osm_way_ids")):
                raise ValueError("Road-section matching requires an original monitoring snapshot with explicit section identities")
            section_id = int(attrs["section_id"])
            canonical = from_wkt(attrs["section_geometry"])
            if canonical.geom_type != "LineString" or canonical.is_empty:
                raise ValueError("Section requires original line geometry")
            arc = attrs["geometry"]
            coordinates = tuple(canonical.coords)
            if tuple(arc.coords) not in (coordinates, coordinates[::-1]):
                raise ValueError("Section member geometry differs from the original section")
            identity = (attrs["section_key"], coordinates, attrs["osm_way_ids"], frozenset(location[:2]))
            if section_id in groups and groups[section_id]["identity"] != identity:
                raise ValueError("Section ID reused across different roads or geometries")
            group = groups.setdefault(section_id, {"identity": identity, "geometry": canonical,
                "representative": edge_id, "members": [], "section_key": attrs["section_key"],
                "osm_way_ids": attrs["osm_way_ids"]})
            group["members"].append(edge_id)
        self.sections = groups
        self.section_by_edge = {g["representative"]: section_id for section_id, g in groups.items()}
        self.edge_ids = [g["representative"] for _, g in sorted(groups.items())]
        self.lines = [self.projection.line(g["geometry"].coords) for _, g in sorted(groups.items())]
        self.tree = STRtree(self.lines)
        self.by_id = dict(zip(self.edge_ids, self.lines))

    def candidates(self, piece):
        result = [c for c in super().candidates(piece)
                  if c["edge_end_m"] - c["edge_start_m"] <= piece.length + 2 * self.settings.distance_m]
        for candidate in result:
            group_id = self.section_by_edge[candidate["edge_id"]]
            group = self.sections[group_id]
            candidate.update(section_id=group_id, section_key=group["section_key"],
                osm_way_ids=group["osm_way_ids"], member_edge_ids=group["members"], direction="unspecified",
                section_start_m=candidate["edge_start_m"], section_end_m=candidate["edge_end_m"],
                section_geometry_length_m=candidate["edge_geometry_length_m"],
                topology_orientation="not_applicable_undirected_section")
        return result

    def candidate_status(self, near):
        return "unmatched" if not near else "spatial_section_candidate" if len(near) == 1 else "ambiguous_sections"

    def observation_fields(self):
        return {"observation_unit": self.observation_unit, "section_id": None,
                "usable_section_observation": False, "direction": "unspecified"}


def union_length(ranges):
    """Length of overlapping projected edge fragments, counted once."""
    total, last = 0., None
    for start, end in sorted(ranges):
        if last is None or start > last:
            total += end - start
        else:
            total += max(0., end - last)
        last = max(end, last if last is not None else end)
    return total
