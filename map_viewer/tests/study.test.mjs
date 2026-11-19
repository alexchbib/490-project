import test from "node:test";
import assert from "node:assert/strict";
import {validateStudy,studyStyle} from "../dist/study.mjs";
import {palette} from "../dist/model.mjs";

const fixture=()=>{
  const line={type:"Feature",geometry:{type:"LineString",coordinates:[[35.5,33.9],[35.501,33.9]]},properties:{graph_version:"graph-a"}};
  const fc=features=>({type:"FeatureCollection",features});
  return {schema_version:1,data_mode:"synthetic_fixture",graph_version:"graph-a",as_of:"2026-11-09T09:05:00Z",
    roads:fc([line]),routes:fc([]),endpoints:fc([]),observations:fc([{...line,properties:{...line.properties,speed_level:1,collected_at:"2026-11-09T09:00:00Z"}}])};
};
test("study preserves explicit synthetic mode, unknown graph and separate source observations",()=>{
  const study=validateStudy(fixture());
  assert.equal(study.data_mode,"synthetic_fixture");
  assert.equal(study.roads.features[0].properties.speed_level,undefined);
  assert.equal(study.observations.features[0].properties.speed_level,1);
});
test("mixed graph versions, future observations and invalid endpoint geometry are refused",()=>{
  for(const edit of [s=>s.observations.features[0].properties.graph_version="other",
    s=>s.observations.features[0].properties.collected_at="2026-11-09T10:00:00Z",
    s=>s.endpoints.features.push({type:"Feature",properties:{graph_version:"graph-a"},geometry:{type:"Point",coordinates:[200,100]}})]){
    const study=fixture();edit(study);assert.throws(()=>validateStudy(study));
  }
});
test("white is observed low congestion and stale observations turn grey at replay time",()=>{
  const study=fixture(), feature=study.observations.features[0];
  assert.equal(studyStyle(feature,study.as_of,30).color,palette.low);
  assert.equal(studyStyle(feature,study.as_of,1).color,palette.unknown);
  feature.properties.speed_level=4;
  assert.equal(studyStyle(feature,study.as_of,30).color,palette.high);
});
test("study uses verified source age and rejects future or unsupported source clocks",()=>{
  const study=fixture(), feature=study.observations.features[0];
  Object.assign(feature.properties,{source_observation_time_verified:true,source_time_evidence:"Synthetic semantics",
    source_observed_at:"2026-11-09T07:00:00Z",response_received_at:feature.properties.collected_at,
    available_at:"2026-11-09T09:01:00Z"});
  validateStudy(study);
  assert.equal(studyStyle(feature,study.as_of,30).color,palette.unknown);
  feature.properties.source_observed_at="2026-11-09T09:04:00Z";
  assert.throws(()=>validateStudy(study),/source observation time/);
});
