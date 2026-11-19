import {normalize, category, observationState, palette, viewClock} from "./model.mjs";
import {createFeedLoader} from "./feed.mjs";
import {validateStudy,studyStyle} from "./study.mjs";

const $ = id => document.getElementById(id);
if (!window.L) throw new Error("Leaflet failed to load; verify vendor files.");
const map = L.map("map",{preferCanvas:true}).setView([33.8938,35.5018],13);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom:19, attribution:'&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
}).addTo(map);
let layer, data, sample = true, sourceMode = "sample", feedMetadata = {};
let regionBounds = null;
let studyLayers=[], studyControl=null,activeStudy=null;
function clearStudy(){
  studyLayers.forEach(group=>group.remove()); studyLayers=[];
  if(studyControl){studyControl.remove();studyControl=null;}
  activeStudy=null;$("observed").disabled=false;$("filter").disabled=false;
  $("view-time").disabled=false;
  $("study-status").textContent="";
}

async function loadRegion() {
  try {
    const response=await fetch("./data/region.geojson",{cache:"no-store"});
    if(!response.ok)throw new Error("Region file unavailable");
    const region=await response.json();
    const outline=L.geoJSON(region,{
      style:{color:"#67d6dc",weight:2,dashArray:"6 5",fillOpacity:.035},
      pointToLayer:(_,latlng)=>L.circleMarker(latlng,{radius:5,color:"#67d6dc",weight:2,fillOpacity:.75}),
      onEachFeature:(feature,line)=>{
        const label=document.createElement("span");
        label.textContent=feature.properties?.name || "Target region";
        line.bindTooltip(label);
      }
    }).addTo(map);
    regionBounds=outline.getBounds();
    if(!regionBounds.isValid())throw new Error("Empty region geometry");
    $("fit-region").disabled=false;
    $("fit-region").addEventListener("click",()=>map.fitBounds(regionBounds,{padding:[30,30]}));
    $("region-status").textContent="Draft target: seaside · Khalde · end of Dbayeh · Sin el Fil / Hazmieh / Baabda. Outline shows intended scope; colored roads show collected conditions.";
    map.fitBounds(regionBounds,{padding:[30,30]});
  } catch(error) {
    $("region-status").textContent="Target boundary unavailable. Collected observations remain accessible.";
  }
}

function localTime(value) {
  const time = new Date(value);
  if (!Number.isFinite(time.getTime())) return "unknown";
  return new Intl.DateTimeFormat("en-GB", {timeZone:"Asia/Beirut",day:"2-digit",month:"short",
    hour:"2-digit",minute:"2-digit"}).format(time);
}

function pauseFeed() {
  loader.pause(); $("automatic").checked=false;
  $("feed-status").textContent="Automatic loading paused.";
}

function popup(feature, state, condition, snapshot = false) {
  const div = document.createElement("div"); div.className="popup";
  const title = document.createElement("strong");
  title.textContent = String(feature.properties.name || feature.id || "Collected road interval");
  div.append(title);
  const labels = {low:"Very little congestion",medium:"Some congestion",high:"High congestion",closed:"Road closed",unknown:"Category unknown"};
  for (const text of [labels[condition],
       state.unknownTime ? "Observation time unknown or unavailable" : `${state.basis==="collection_proxy"?"Collected (source time unknown)":"Observed"} ${Math.round(state.age)} min ${snapshot ? "before snapshot" : "ago"}${state.stale ? " · STALE" : ""}`,
       feature.properties.collected_at ? `Collected ${localTime(feature.properties.collected_at)} Beirut time; source observation time may differ.` : null,
       sample ? "Illustrative geometry and categories; not a real road observation." : snapshot ? "Saved conditions at the displayed snapshot time · not live traffic" : "Collected condition · no congestion prediction"].filter(Boolean)) {
    const p=document.createElement("p"); p.textContent=text; div.append(p);
  }
  return div;
}

function render(fit = false) {
  if(sourceMode==="study"){
    if(activeStudy){
      activeStudy.observations.setStyle(feature=>studyStyle(feature,activeStudy.asOf,Number($("stale").value)));
      $("aged").textContent=activeStudy.features.filter(f=>observationState(f.properties,"",Date.parse(activeStudy.asOf),Number($("stale").value)).stale).length;
      const bounds=activeStudy.observations.getBounds().isValid()?activeStudy.observations.getBounds():activeStudy.roads.getBounds();
      if(fit&&bounds.isValid())map.fitBounds(bounds,{padding:[30,30]});
    }return;
  }
  if (!data) return;
  const snapshot = $("view-time").value === "snapshot";
  const override = snapshot ? "" : $("observed").value;
  $("observed").disabled=snapshot;
  const now = viewClock(data.features, $("view-time").value), minutes = Number($("stale").value);
  $("view-time-status").textContent = snapshot
    ? `SAVED SNAPSHOT · ${localTime(now)} Beirut time. Colors show captured conditions; this is not live traffic. Freshness uses source time when verified, otherwise collection time.`
    : "Current-time view: observations older than the selected freshness threshold appear grey.";
  let staleCount=0, unknownCount=0;
  for (const f of data.features) {
    const s=observationState(f.properties,override,now,minutes);
    staleCount += Number(s.stale); unknownCount += Number(s.unknownTime);
  }
  $("count").textContent=data.features.length;
  $("aged").textContent=staleCount; $("untimed").textContent=unknownCount;
  if (layer) layer.remove();
  layer=L.geoJSON(data, {
    style: f => {
      const s=observationState(f.properties,override,now,minutes);
      const c=category(f.properties);
      return {color: s.stale || s.unknownTime ? palette.unknown : palette[c],weight:5,opacity:s.stale ? .55 : .95,
              dashArray:s.unknownTime || s.stale ? "7 5" : null};
    },
    filter:f => {
      const selected=$("filter").value;
      return selected === "all" || (selected === "stale"
        ? observationState(f.properties,override,now,minutes).stale : category(f.properties) === selected);
    },
    onEachFeature:(f,line) => line.bindPopup(popup(f,observationState(f.properties,override,now,minutes),category(f.properties),snapshot))
  }).addTo(map);
  if (fit && layer.getBounds().isValid()) map.fitBounds(layer.getBounds(),{padding:[35,35],maxZoom:16});
  $("source").textContent=sample ? "ILLUSTRATIVE SAMPLE · not live traffic or surveyed roads" :
    sourceMode === "feed" ? `Local capture · collected ${localTime(feedMetadata.latest_collection_at)} Beirut time. Source observation time unverified for ${data.features.filter(f=>!(f.properties.source_observation_time_verified===true && f.properties.source_time_evidence && Number.isFinite(Date.parse(f.properties.source_observed_at)))).length} features.` :
    `Imported snapshot · ${unknownCount} features without a known observation time`;
  $("mode").textContent=sample ? "Illustrative geometry · no live traffic" :
    snapshot ? `SAVED SNAPSHOT · ${localTime(now)} Beirut time · not live traffic` :
    sourceMode === "feed" ? "Latest local captures · no automatic scraping" : "Imported snapshot · no automatic scraping";
}

function loadSample(pause = true) {
  clearStudy();
  if (pause) pauseFeed();
  sample=true; sourceMode="sample"; $("observed").value=""; $("filter").value="all"; $("view-time").value="live";
  // Deliberately illustrative line geometry, NOT surveyed Beirut roads.
  const lines=[
    [[35.477,33.902],[35.485,33.903],[35.493,33.903]],
    [[35.493,33.903],[35.501,33.902],[35.511,33.899]],
    [[35.477,33.896],[35.486,33.896],[35.493,33.895]],
    [[35.493,33.895],[35.502,33.894],[35.512,33.891]],
    [[35.480,33.888],[35.490,33.887],[35.500,33.886]],
    [[35.500,33.886],[35.510,33.884],[35.520,33.882]],
    [[35.486,33.896],[35.488,33.892],[35.490,33.887]],
    [[35.501,33.902],[35.502,33.894],[35.500,33.886]],
  ];
  data=normalize({type:"FeatureCollection",features:lines.map((coordinates,i)=>({type:"Feature",
    id:`sample-${i}`,geometry:{type:"LineString",coordinates},
    properties:{name:`Illustrative interval ${i+1}`,speed_level:[1,2,3,4,1,2,6,1][i],
                observed_at:new Date(Date.now() - (i===7 ? 60 : i*2)*60000).toISOString()}}))});
  $("message").textContent="Illustrative sample. Load local captures or import a traffic GeoJSON file.";
  render(true);
}

$("file").addEventListener("change",async event=>{
  const file=event.target.files[0]; if(!file)return;
  pauseFeed();
  try {
    if(file.size>30*1024*1024)throw new Error("Choose an export smaller than 30 MB for this prototype.");
    const imported=normalize(JSON.parse(await file.text()));
    clearStudy();
    data=imported; sample=false; sourceMode="manual"; $("observed").value=""; $("filter").value="all";
    $("message").textContent=`Loaded ${file.name}. ${imported.ignored} unsupported records ignored.`;
    render(true);
  } catch(error) { $("message").textContent=error.message; }
  event.target.value="";
});
const loader=createFeedLoader(window.fetch.bind(window), (imported, metadata)=>{
  clearStudy();
  const fit=sourceMode !== "feed" && !regionBounds;
  data=imported; sample=false; sourceMode="feed"; feedMetadata=metadata;
  $("observed").value="";
  $("message").textContent=`Loaded ${data.features.length} collected intervals from ${metadata.area_count ?? "unknown"} areas.`;
  render(fit);
}, error=>{
  $("feed-status").textContent=`${error.message}. Keeping the displayed data; waiting for local captures.`;
}, ()=>{
  $("feed-status").textContent=`Local files checked ${localTime(Date.now())} Beirut time. Checks every 10 seconds; no Apify requests.`;
});

function startFeed() {
  $("automatic").checked=true;
  $("feed-status").textContent="Checking local captures…";
  loader.start(); loader.poll();
}
$("latest").addEventListener("click",startFeed);
$("automatic").addEventListener("change",()=>$("automatic").checked ? startFeed() : pauseFeed());
$("demo").addEventListener("click",()=>loadSample());
$("fit").addEventListener("click",()=>render(true));
for(const id of ["observed","filter","stale","view-time"])$(id).addEventListener("change",()=>render());
setInterval(()=>render(),60000);
setInterval(()=>loader.poll(),10000);
loadSample(false);
startFeed();
loadRegion();

$("study-file").addEventListener("change",async event=>{
  const file=event.target.files[0];if(!file)return;
  try{
    if(file.size>50*1024*1024)throw new Error("Choose a study export below 50 MB.");
    const study=validateStudy(JSON.parse(await file.text()));
    pauseFeed();clearStudy();if(layer)layer.remove();sourceMode="study";
    const bind=(feature,line)=>{
      const div=document.createElement("div");
      for(const value of [feature.properties.role ? `${feature.properties.role}: ${feature.properties.query_id}` :
        feature.properties.query_id || (feature.properties.section_id !== undefined ? `Section ${feature.properties.section_id}` : `Road ${feature.properties.edge_id}`), feature.properties.state,
        feature.properties.speed_level ? `Source condition: ${({low:"Very little congestion",medium:"Some congestion",high:"High congestion",closed:"Road closed"})[category(feature.properties)]}` : null,
        feature.properties.collected_at ? `Collected ${localTime(feature.properties.collected_at)} · replay snapshot ${localTime(study.as_of)}` : null,
        feature.properties.source_observation_time_verified ? `Source observed ${localTime(feature.properties.source_observed_at)}` : "Source observation time unknown · age uses collection proxy",
        study.data_mode==="synthetic_fixture" ? "Synthetic traffic fixture on real road geometry" : "Reviewed recorded source observation"]){
        if(value){const p=document.createElement("p");p.textContent=value;div.append(p);}
      }line.bindPopup(div);
    };
    const roads=L.geoJSON(study.roads,{style:{color:palette.unknown,weight:1,opacity:.45},onEachFeature:bind}).addTo(map);
    const observations=L.geoJSON(study.observations,{style:feature=>studyStyle(feature,study.as_of,Number($("stale").value)),onEachFeature:bind}).addTo(map);
    const routes=L.geoJSON(study.routes,{style:{color:"#46a3ed",weight:2,dashArray:"5 5",opacity:.6},onEachFeature:bind});
    const endpoints=L.geoJSON(study.endpoints,{pointToLayer:(feature,latlng)=>L.circleMarker(latlng,{
      radius:feature.properties.role==="A"?5:3,color:feature.properties.role==="A"?"#46a3ed":"#e6a746",fillOpacity:.8}),onEachFeature:bind}).addTo(map);
    studyLayers=[roads,observations,routes,endpoints];
    activeStudy={observations,roads,asOf:study.as_of,features:study.observations.features};
    $("observed").disabled=true;$("filter").disabled=true;
    $("view-time").disabled=true;
    $("view-time-status").textContent=`Saved graph study uses its recorded clock: ${localTime(study.as_of)} Beirut time.`;
    studyControl=L.control.layers(null,{"Target roads / unknown state":roads,"Retained source observations":observations,
      "Expected paths (not observations)":routes,"A/B endpoints":endpoints}).addTo(map);
    $("mode").textContent=study.data_mode==="synthetic_fixture"?"SYNTHETIC REPLAY · real road geometry":"Recorded replay snapshot · not live";
    $("source").textContent=`${study.data_mode} · ${localTime(study.as_of)} Beirut time · model ${study.model_candidate}`;
    $("study-status").textContent=`Reserved ${study.usage.reserved_units}/${study.usage.budget_units} ${study.cost_unit}. `+
      `Unknown target length: ${(100*study.snapshot_metrics.policy_unknown_fraction).toFixed(1)}%. Grey is unknown/stale; white is observed low congestion.`;
    $("count").textContent=study.observations.features.length;$("aged").textContent=study.observations.features.filter(f=>
      observationState(f.properties,"",Date.parse(study.as_of),Number($("stale").value)).stale).length;
    $("untimed").textContent=study.observations.features.filter(f=>!f.properties.source_observation_time_verified).length;
    $("message").textContent=study.note;
    if(roads.getBounds().isValid())map.fitBounds(roads.getBounds(),{padding:[30,30]});
  }catch(error){$("message").textContent=error.message;}
  event.target.value="";
});
