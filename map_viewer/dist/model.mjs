// Source-specific category normalization. Never infer road congestion from business data.
export function category(properties = {}) {
  if (properties.speed_level !== undefined && properties.speed_level !== null) {
    const level = Number(properties.speed_level);
    return ({1:"low",2:"medium",3:"medium",4:"high",6:"closed"})[level] || "unknown";
  }
  const value = properties.congestion ?? properties.traffic_category;
  return ({NORMAL:"low",SLOW:"medium",TRAFFIC_JAM:"high",TRAFFIC_JAM_HEAVY:"high",
           low:"low",medium:"medium",high:"high",closed:"closed"})[value] || "unknown";
}

function lineValid(line) {
  return Array.isArray(line) && line.length >= 2 && line.every(p =>
    Array.isArray(p) && p.length >= 2 && Number.isFinite(p[0]) && Number.isFinite(p[1]) &&
    p[0] >= -180 && p[0] <= 180 && p[1] >= -90 && p[1] <= 90);
}

export function normalize(input) {
  const features = [];
  let ignored = 0;
  function visit(item) {
    if (Array.isArray(item)) { item.forEach(visit); return; }
    if (!item || typeof item !== "object") { ignored++; return; }
    if (item.type === "FeatureCollection" && Array.isArray(item.features)) {
      item.features.forEach(visit); return;
    }
    if (item.type === "Feature") {
      const geometry = item.geometry;
      const valid = geometry?.type === "LineString" ? lineValid(geometry.coordinates) :
        geometry?.type === "MultiLineString" && Array.isArray(geometry.coordinates) &&
        geometry.coordinates.length > 0 && geometry.coordinates.every(lineValid);
      if (!valid) { ignored++; return; }
      features.push({...item, properties: item.properties || {}}); return;
    }
    // Explicit common dataset wrappers; do not interpret arbitrary arrays as geometry.
    if (item.geojson) { visit(item.geojson); return; }
    if (item.data?.type === "FeatureCollection") { visit(item.data); return; }
    ignored++;
  }
  visit(input);
  if (!features.length) throw new Error("No valid road LineString features found. Business/place exports cannot supply traffic lines.");
  return {type:"FeatureCollection", features, ignored};
}

export function observationState(properties, override, now, staleMinutes) {
  const timestamp = override || properties.observed_at || properties.observedAt;
  const parsed = timestamp ? Date.parse(timestamp) : NaN;
  const age = Number.isFinite(parsed) ? (now - parsed) / 60000 : null;
  const unknownTime = age === null || age < 0;
  return {age: unknownTime ? null : age, unknownTime,
          stale: !unknownTime && age > staleMinutes, timestamp: timestamp || null};
}

export const palette = {low:"#ffffff",medium:"#facc15",high:"#f05252",closed:"#c084fc",unknown:"#8c9aa8"};
