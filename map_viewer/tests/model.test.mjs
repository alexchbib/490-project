import test from "node:test";
import assert from "node:assert/strict";
import {normalize,category,observationState,viewClock} from "../dist/model.mjs";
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
test("a new fetch cannot reset a verified old source observation",()=>{
  const now=Date.parse("2026-11-12T10:00:00Z");
  const properties={source_observation_time_verified:true,source_time_evidence:"Synthetic source semantics",
    source_observed_at:"2026-11-12T08:00:00Z",collected_at:"2026-11-12T09:59:00Z",
    response_received_at:"2026-11-12T09:59:00Z",available_at:"2026-11-12T09:59:10Z"};
  const s=observationState(properties,"",now,30);
  assert.equal(s.age,120);assert.equal(s.stale,true);assert.equal(s.basis,"source_observation");
  const proxy=observationState({...properties,source_observation_time_verified:false},"",now,30);
  assert.equal(proxy.age,1);assert.equal(proxy.basis,"collection_proxy");
  assert.equal(observationState(properties,"",Date.parse("2026-11-12T09:59:05Z"),30).unknownTime,true);
});

test("snapshot inspection shows saved conditions without changing timestamps or current-time freshness",()=>{
  const now=Date.parse("2026-11-17T15:00:00Z");
  const properties={speed_level:4,collected_at:"2026-11-17T13:19:00Z",available_at:"2026-11-17T13:19:05Z"};
  const features=[{properties}];
  const original=JSON.stringify(features);
  const clock=viewClock(features,"snapshot",now);
  assert.equal(clock,Date.parse(properties.available_at));
  assert.equal(observationState(properties,"",clock,30).stale,false);
  assert.equal(observationState(properties,"",viewClock(features,"live",now),30).stale,true);
  assert.equal(category(properties),"high");
  assert.equal(JSON.stringify(features),original);
  const future={...properties,available_at:"2026-11-18T13:19:05Z"};
  const futureClock=viewClock([{properties:future}],"snapshot",now);
  assert.equal(futureClock,now);
  assert.equal(observationState(future,"",futureClock,30).unknownTime,true);
});

test("snapshot clock retains verified source age and unknown-time states",()=>{
  const now=Date.parse("2026-11-17T15:00:00Z");
  const properties={source_observed_at:"2026-11-17T11:00:00Z",source_observation_time_verified:true,
    source_time_evidence:"fixture source contract",collected_at:"2026-11-17T13:00:00Z",available_at:"2026-11-17T13:00:05Z"};
  assert.equal(observationState(properties,"",viewClock([{properties}],"snapshot",now),30).stale,true);
  assert.equal(observationState({},"",viewClock([{properties:{}}],"snapshot",now),30).unknownTime,true);
});
