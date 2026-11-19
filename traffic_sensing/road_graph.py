"""Load a versioned, directed road snapshot without downloading or pruning roads."""
from dataclasses import dataclass
import hashlib
from io import BytesIO
import math
from pathlib import Path
from xml.etree.ElementTree import ParseError

import networkx as nx
from shapely import from_wkt
from shapely.errors import GEOSException

DEFAULT_GRAPH = Path(__file__).resolve().parent.parent / "output/beirut_graph.graphml"
GRAPH_SCHEMA_VERSION = 1


def finite_number(value, label, positive=False):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be numeric") from None
    if not math.isfinite(number) or positive and number <= 0:
        raise ValueError(f"{label} must be finite" + (" and positive" if positive else ""))
    return number


def nonnegative_id(value, label):
    try:
        number = int(str(value))
    except (ValueError, TypeError):
        raise ValueError(f"{label} must be a nonnegative integer") from None
    if number < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return number


def boolean_tag(value, label):
    normalized = str(value).lower().strip()
    if normalized in {"true", "yes", "1"}:
        return True
    if normalized in {"false", "no", "0"}:
        return False
    raise ValueError(f"{label} must be an explicit boolean")


@dataclass(frozen=True)
class RoadNetwork:
    graph: nx.MultiDiGraph
    graph_version: str
    source_path: Path
    source_sha256: str
    edge_index: dict

    def edge_location(self, graph_version, edge_id):
        """Resolve an observation reference; never accept another snapshot's ID."""
        if graph_version != self.graph_version:
            raise ValueError("Graph version mismatch; observations must be rematched to this snapshot")
        return self.edge_index[nonnegative_id(edge_id, "edge_id")]


def load_road_graph(path=DEFAULT_GRAPH, expected_version=None):
    """The byte hash identifies the input snapshot, not a permanent OSM road ID.

    Read once so the bytes hashed and parsed cannot come from different snapshots.
    Preserve parallel edges, self-loops, disconnected roads and isolated nodes.
    Source lengths/times are static attributes, not measured current traffic.
    """
    path = Path(path)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    version = "road-graph-" + digest
    if expected_version is not None and version != expected_version:
        raise ValueError("Graph version mismatch; the source file changed since the manifest was produced")
    try:
        graph = nx.read_graphml(BytesIO(raw), node_type=int, edge_key_type=int, force_multigraph=True)
    except (nx.NetworkXError, ValueError, ParseError) as error:
        raise ValueError(f"Invalid integer-node GraphML snapshot: {error}") from None
    if not graph.is_directed():
        raise ValueError("Road snapshot must be directed; directions cannot be inferred")
    if str(graph.graph.get("crs", "")).upper().strip() != "EPSG:4326":
        raise ValueError("Road snapshot must declare EPSG:4326 longitude/latitude geometry")
    if not graph.number_of_nodes() or not graph.number_of_edges():
        raise ValueError("Road snapshot must contain nodes and edges")
    for node, attributes in graph.nodes(data=True):
        lon = finite_number(attributes.get("lon", attributes.get("x")), f"Node {node} longitude")
        lat = finite_number(attributes.get("lat", attributes.get("y")), f"Node {node} latitude")
        if not -180 <= lon <= 180 or not -90 <= lat <= 90:
            raise ValueError(f"Node {node} coordinates are outside WGS84 bounds")
        attributes.update(lon=lon, lat=lat, x=lon, y=lat)
    index = {}
    for u, v, key, attributes in graph.edges(keys=True, data=True):
        edge_id = nonnegative_id(attributes.get("edge_id"), f"Edge {u}/{v}/{key} edge_id")
        if edge_id in index:
            raise ValueError(f"Duplicate edge_id {edge_id}; parallel edges need distinct identities")
        for field, endpoint in (("u", u), ("v", v)):
            if field in attributes and str(attributes[field]) != str(endpoint):
                raise ValueError(f"Edge {edge_id} {field} attribute disagrees with graph topology")
        length = finite_number(attributes.get("length_m"), f"Edge {edge_id} length_m", positive=True)
        try:
            geometry = from_wkt(attributes["geometry"])
        except (KeyError, TypeError, ValueError, GEOSException) as error:
            # Shapely parse errors vary by version; never invent a straight road.
            raise ValueError(f"Edge {edge_id} requires valid WKT geometry: {type(error).__name__}") from None
        if geometry is None or geometry.geom_type != "LineString" or geometry.is_empty or not geometry.is_valid:
            raise ValueError(f"Edge {edge_id} requires a nonempty valid LineString")
        if geometry.has_z or any(len(p) != 2 or not -180 <= p[0] <= 180 or not -90 <= p[1] <= 90
                                 or not all(math.isfinite(c) for c in p) for p in geometry.coords):
            raise ValueError(f"Edge {edge_id} geometry requires finite 2D WGS84 coordinates")
        attributes.update(edge_id=edge_id, u=u, v=v, length_m=length, length=length,
                          geometry=geometry, graph_version=version)
        for field in ("free_flow_speed_kph", "free_flow_time_sec"):
            if field in attributes:
                attributes[field] = finite_number(attributes[field], f"Edge {edge_id} {field}", positive=True)
        for field in ("is_bridge", "is_tunnel"):
            if field in attributes:
                attributes[field] = boolean_tag(attributes[field], f"Edge {edge_id} {field}")
        if "routing_allowed" in attributes:
            attributes["routing_allowed"] = boolean_tag(attributes["routing_allowed"], f"Edge {edge_id} routing_allowed")
        index[edge_id] = (u, v, key)
    graph.graph.update(graph_version=version, graph_schema_version=GRAPH_SCHEMA_VERSION)
    return RoadNetwork(nx.freeze(graph), version, path.resolve(), digest, index)


def routing_view(network, largest_strong_component=False):
    """A read-only routing view; the original monitoring graph is never reduced."""
    graph = nx.subgraph_view(network.graph, filter_edge=lambda u, v, k:
                             network.graph.edges[u, v, k].get("routing_allowed", True))
    if not largest_strong_component:
        return graph
    nodes = max(nx.strongly_connected_components(graph), key=lambda group: (len(group), -min(group)))
    return graph.subgraph(nodes)


def haversine_m(a, b):
    lon1, lat1, lon2, lat2 = map(math.radians, (*a, *b))
    value = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * math.asin(min(1., math.sqrt(value)))
