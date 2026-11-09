import test from "node:test";
import assert from "node:assert/strict";
import {createFeedLoader} from "../dist/feed.mjs";

const snapshot=revision=>({type:"FeatureCollection",metadata:{revision},features:[{
  type:"Feature",geometry:{type:"LineString",coordinates:[[35.5,33.89],[35.51,33.9]]},properties:{speed_level:4}
}]});

test("polls only local files without cache and applies changed revisions",async()=>{
  let raw=snapshot("a"), applied=0;
  const fetcher=async(url,options)=>{
    assert.equal(url,"./data/latest.geojson");assert.equal(options.cache,"no-store");
    return {ok:true,json:async()=>raw};
  };
  const loader=createFeedLoader(fetcher,()=>applied++,error=>assert.fail(error.message));
  loader.start();await loader.poll();await loader.poll();
  assert.equal(applied,1);
  raw=snapshot("b");await loader.poll();assert.equal(applied,2);
});

test("failed local refresh keeps last successfully applied data",async()=>{
  let failed=false, last=null, errors=0;
  const loader=createFeedLoader(async()=>failed?{ok:false,status:404}:{ok:true,json:async()=>snapshot("a")},
    data=>last=data,()=>errors++);
  loader.start();await loader.poll();const previous=last;
  failed=true;await loader.poll();
  assert.equal(last,previous);assert.equal(errors,1);
});

test("pausing for a manual import discards an in-flight local response",async()=>{
  let resolve, applied=0;
  const loader=createFeedLoader(()=>new Promise(done=>resolve=done),()=>applied++,()=>{});
  loader.start();const polling=loader.poll();loader.pause();
  resolve({ok:true,json:async()=>snapshot("a")});await polling;
  assert.equal(applied,0);assert.equal(loader.enabled,false);
});

test("paused loaders do not fetch and can resume",async()=>{
  let fetched=0,applied=0;
  const loader=createFeedLoader(async()=>{fetched++;return {ok:true,json:async()=>snapshot("a")};},()=>applied++,()=>{});
  await loader.poll();assert.equal(fetched,0);
  loader.start();await loader.poll();loader.pause();await loader.poll();
  assert.equal(fetched,1);
  loader.start();await loader.poll();assert.equal(applied,2);
});
