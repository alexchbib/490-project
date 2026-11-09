"""Dry-run traffic/weather capture plans; --execute starts an actual capped run."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from .apify_runtime import run_dataset
from .region import DEFAULT_REGION, landmark

ACTORS = {"traffic": "romy~google-maps-traffic-scraper", "weather": "epctex~weather-scraper"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=ACTORS, default="traffic")
    parser.add_argument("--latitude", type=float)
    parser.add_argument("--longitude", type=float)
    parser.add_argument("--area", help="Named traffic area, e.g. khalde or ain-el-mreisseh")
    parser.add_argument("--region-file", type=Path, default=DEFAULT_REGION)
    parser.add_argument("--zoom", type=int, choices=range(10, 21), default=17)
    parser.add_argument("--radius", type=int, choices=range(0, 6), default=0)
    parser.add_argument("--location", default="Beirut, Lebanon")
    parser.add_argument("--max-charge-usd", type=float, default=.05)
    parser.add_argument("--run-timeout", type=int, default=120)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true", help="Start an actual potentially billable run")
    args = parser.parse_args()
    if args.area:
        if args.source != "traffic" or args.latitude is not None or args.longitude is not None:
            parser.error("Use --area for traffic without explicit latitude/longitude")
        try:
            args.latitude, args.longitude = landmark(args.area, args.region_file)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    else:
        args.latitude = 33.8938 if args.latitude is None else args.latitude
        args.longitude = 35.5018 if args.longitude is None else args.longitude
    if not -90 <= args.latitude <= 90 or not -180 <= args.longitude <= 180:
        parser.error("Invalid latitude/longitude")
    if args.max_charge_usd <= 0 or args.run_timeout < 1:
        parser.error("Charge cap and timeout must be positive")
    if args.source == "traffic":
        payload = {"lat": str(args.latitude), "lon": str(args.longitude), "zoom": args.zoom,
                   "radius": args.radius, "seconds": -1}
        units = {"expected_tiles": (2 * args.radius + 1) ** 2}
    else:
        payload = {"locations": [args.location], "timeFrame": "today", "units": "metric",
                   "maxItems": 1, "proxyConfiguration": {"useApifyProxy": True}}
        units = {"maximum_locations": 1, "note": "One location can produce multiple result rows."}
    actor = ACTORS[args.source]
    print(json.dumps({"actor": actor, "input": payload, **units,
                      "per_run_cap_usd": args.max_charge_usd}, indent=2))
    if not args.execute:
        print("Dry run only. No request or charge. Use --execute after setting APIFY_TOKEN.")
        return
    token = os.environ.get("APIFY_TOKEN")
    if not token:
        parser.error("Set APIFY_TOKEN privately in the environment")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or Path(f"outputs/captures/{args.source}_{stamp}.json")
    try:
        metadata = run_dataset(actor, payload, output, token, args.max_charge_usd, args.run_timeout)
    except (RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved {metadata['dataset_items']} rows to {output.resolve()}")
    print("Keep this capture and its metadata sidecar for reproducible feature joins.")
    if args.source == "traffic":
        # Publishing is a local-file step. A failure here must not restart collection.
        from .map_feed import publish_latest
        try:
            feed = publish_latest(output.parent)
            print(f"Updated the local map feed with {len(feed['features'])} intervals.")
        except (ValueError, OSError) as error:
            print(f"Capture succeeded, but map publication failed: {error}. "
                  "Run python3 -m traffic_sensing.map_feed to retry publication without scraping.")


if __name__ == "__main__":
    main()
