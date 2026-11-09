import {normalize, category, observationState, palette} from "./model.mjs";
import {createFeedLoader} from "./feed.mjs";

const $ = id => document.getElementById(id);
if (!window.L) throw new Error("Leaflet failed to load; verify vendor files.");
const map = L.map("map").setView([33.8938,35.5018],13);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom:19, attribution:'&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
}).addTo(map);
let layer, data, sample = true, sourceMode = "sample", feedMetadata = {};
let regionBounds = null;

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
    $("region-status").textContent="Draft target: seaside · Khalde · Nahr el Kalb · Sin el Fil / Hazmieh / Baabda. Outline shows intended scope; colored roads show collected conditions.";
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

function popup(feature, state, condition) {
  const div = document.createElement("div"); div.className="popup";
  const title = document.createElement("strong");
  title.textContent = String(feature.properties.name || feature.id || "Collected road interval");
  div.append(title);
  const labels = {low:"Very little congestion",medium:"Some congestion",high:"High congestion",closed:"Road closed",unknown:"Category unknown"};
  for (const text of [labels[condition],
       state.unknownTime ? "Observation time unknown" : `Observed ${Math.round(state.age)} min ago${state.stale ? " · STALE" : ""}`,
       feature.properties.collected_at ? `Collected ${localTime(feature.properties.collected_at)} Beirut time; source observation time may differ.` : null,
       sample ? "Illustrative geometry and categories; not a real road observation." : "Collected condition · no congestion prediction"].filter(Boolean)) {
    const p=document.createElement("p"); p.textContent=text; div.append(p);
  }
  return div;
}

function render(fit = false) {
  if (!data) return;
  const override = $("observed").value;
  const now = Date.now(), minutes = Number($("stale").value);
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
      return {color: s.stale ? palette.unknown : palette[c],weight:5,opacity:s.stale ? .55 : .95,
              dashArray:s.unknownTime || s.stale ? "7 5" : null};
    },
    filter:f => {
      const selected=$("filter").value;
      return selected === "all" || (selected === "stale"
        ? observationState(f.properties,override,now,minutes).stale : category(f.properties) === selected);
    },
    onEachFeature:(f,line) => line.bindPopup(popup(f,observationState(f.properties,override,now,minutes),category(f.properties)))
  }).addTo(map);
  if (fit && layer.getBounds().isValid()) map.fitBounds(layer.getBounds(),{padding:[35,35],maxZoom:16});
  $("source").textContent=sample ? "ILLUSTRATIVE SAMPLE · not live traffic or surveyed roads" :
    sourceMode === "feed" ? `Local capture · collected ${localTime(feedMetadata.latest_collection_at)} Beirut time. Source observation time unknown for ${unknownCount} features.` :
    `Imported snapshot · ${unknownCount} features without a known observation time`;
  $("mode").textContent=sample ? "Illustrative geometry · no live traffic" :
    sourceMode === "feed" ? "Latest local captures · no automatic scraping" : "Imported snapshot · no automatic scraping";
}

function loadSample(pause = true) {
  if (pause) pauseFeed();
  sample=true; sourceMode="sample"; $("observed").value=""; $("filter").value="all";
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
    data=imported; sample=false; sourceMode="manual"; $("observed").value=""; $("filter").value="all";
    $("message").textContent=`Loaded ${file.name}. ${imported.ignored} unsupported records ignored.`;
    render(true);
  } catch(error) { $("message").textContent=error.message; }
  event.target.value="";
});
const loader=createFeedLoader(window.fetch.bind(window), (imported, metadata)=>{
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
for(const id of ["observed","filter","stale"])$(id).addEventListener("change",()=>render());
setInterval(()=>render(),60000);
setInterval(()=>loader.poll(),10000);
loadSample(false);
startFeed();
loadRegion();
