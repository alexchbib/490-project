import test from "node:test";
import assert from "node:assert/strict";
import {normalize,category,observationState} from "../dist/model.mjs";
const line={type:"Feature",geometry:{type:"LineString",coordinates:[[35.5,33.89],[35.51,33.90]]},properties:{speed_level:1}};
test("distinguishes actor speed levels from zero-based model categories",()=>{
  assert.equal(category({speed_level:1}),"low");
  assert.equal(category({speed_level:2}),"medium");
  assert.equal(category({speed_level:3}),"medium");
  assert.equal(category({speed_level:4}),"high");
  assert.equal(category({speed_level:6}),"closed");
  assert.equal(category({speed_level:0}),"unknown");
});
test("accepts FeatureCollections in Apify dataset arrays",()=>{
  assert.equal(normalize([{type:"FeatureCollection",features:[line]}]).features.length,1);
});
test("rejects place exports and invalid coordinates",()=>{
  assert.throws(()=>normalize([{title:"Cafe",location:{lat:33.89,lng:35.5}}]),/No valid road/);
  assert.throws(()=>normalize({...line,geometry:{type:"LineString",coordinates:[[999,999],[0,0]]}}),/No valid road/);
});
test("missing timestamp is unknown, never treated as newly observed",()=>{
  assert.equal(observationState({},"",Date.now(),30).unknownTime,true);
  assert.equal(observationState({observed_at:"2999-01-01"},"",Date.now(),30).unknownTime,true);
});
test("observation ages drive stale status",()=>{
  const s=observationState({observed_at:"2026-10-25T09:00:00Z"},"",Date.parse("2026-10-25T10:00:00Z"),30);
  assert.equal(s.age,60);assert.equal(s.stale,true);
});
