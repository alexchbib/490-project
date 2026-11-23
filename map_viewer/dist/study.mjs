import {normalize, category, palette, observationState} from "./model.mjs";

export function studyStyle(feature, asOf, staleMinutes) {
  const state=observationState(feature.properties,"",Date.parse(asOf),staleMinutes);
  return {color:state.stale||state.unknownTime?palette.unknown:palette[category(feature.properties)],weight:5,
    dashArray:state.stale||state.unknownTime?"7 5":null};
}

export function validateStudy(raw) {
  if (raw?.schema_version !== 1 || !["synthetic_fixture","recorded_reviewed"].includes(raw.data_mode)
      || typeof raw.graph_version !== "string" || !Number.isFinite(Date.parse(raw.as_of)))
    throw new Error("Invalid versioned study export");
  for (const name of ["roads","observations","routes","endpoints"]) {
    if(raw[name]?.type !== "FeatureCollection" || !Array.isArray(raw[name].features))
      throw new Error(`Missing study layer: ${name}`);
    if(raw[name].features.some(feature=>feature.properties?.graph_version !== raw.graph_version))
      throw new Error("Study contains mixed graph versions");
    if(name!=="endpoints" && raw[name].features.length)normalize(raw[name]);
  }
  for(const feature of raw.observations.features) {
    if(![1,2,3,4,6].includes(feature.properties.speed_level)
       || !Number.isFinite(Date.parse(feature.properties.collected_at))
       || Date.parse(feature.properties.collected_at)>Date.parse(raw.as_of))
      throw new Error("Study observation category/time is invalid");
    const p=feature.properties;
    if(p.source_observation_time_verified===true && (!p.source_time_evidence
       || !Number.isFinite(Date.parse(p.source_observed_at))
       || Date.parse(p.source_observed_at)>Date.parse(p.response_received_at||p.collected_at)))
      throw new Error("Invalid verified source observation time");
    if(p.available_at && (!Number.isFinite(Date.parse(p.available_at))
       || Date.parse(p.available_at)>Date.parse(raw.as_of)))throw new Error("Study observation is unavailable");
  }
  for(const feature of raw.endpoints.features) {
    const p=feature.geometry?.coordinates;
    if(feature.geometry?.type!=="Point" || !Array.isArray(p) || p.length!==2 || !p.every(Number.isFinite)
       || p[0]<-180 || p[0]>180 || p[1]<-90 || p[1]>90)throw new Error("Invalid study endpoint");
  }
  return raw;
}
