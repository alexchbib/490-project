"""Optional official Routes API transport. The demo never calls this module.

This fetches a route response; it does NOT yet map its geometry to your road graph.
Use GOOGLE_MAPS_API_KEY in the environment. Never commit keys or raw URLs with keys.
"""
import json
import os
from urllib.request import Request, urlopen
from .network import verified_context


def fetch_traffic_route(origin, destination, timeout=30):
    """Coordinates are (latitude, longitude). One call can incur provider charges.

    Output includes actual geometry and interval categories, not exact segment
    travel times. Check coverage, billing, and permitted retention before collection.
    Network errors propagate; the caller must log attempts and apply bounded retries.
    """
    key = os.environ.get("GOOGLE_MAPS_API_KEY")
    if not key:
        raise RuntimeError("Set GOOGLE_MAPS_API_KEY before requesting live data")

    def waypoint(coordinates):
        latitude, longitude = coordinates
        if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
            raise ValueError("Invalid latitude/longitude")
        return {"location": {"latLng": {"latitude": latitude, "longitude": longitude}}}

    payload = {"origin": waypoint(origin), "destination": waypoint(destination),
               "travelMode": "DRIVE", "routingPreference": "TRAFFIC_AWARE",
               "extraComputations": ["TRAFFIC_ON_POLYLINE"],
               "polylineQuality": "HIGH_QUALITY"}
    request = Request("https://routes.googleapis.com/directions/v2:computeRoutes",
        data=json.dumps(payload).encode(), method="POST", headers={
            "Content-Type": "application/json", "X-Goog-Api-Key": key,
            "X-Goog-FieldMask": "routes.duration,routes.distanceMeters,"
                "routes.polyline.encodedPolyline,routes.travelAdvisory.speedReadingIntervals"})
    with urlopen(request, timeout=timeout, context=verified_context()) as response:
        result = json.load(response)
    if not result.get("routes"):
        raise RuntimeError("Provider returned no route; do not mark intended roads as observed")
    return result
