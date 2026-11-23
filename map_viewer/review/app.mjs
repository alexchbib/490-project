import {reviewsCsv, validateReview} from './model.mjs';
const $ = id => document.getElementById(id);
const option = (select, value, label) => {const o = document.createElement('option'); o.value = value; o.textContent = label; select.append(o);};
const showJson = value => {const el = document.createElement('pre'); el.textContent = JSON.stringify(value, null, 2); $('details').append(el);};
const map = L.map('map', {preferCanvas: true}).setView([33.79, 35.48], 16);
const basemap = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {maxZoom: 20, attribution: '© OpenStreetMap contributors'});
L.control.layers({}, {'Optional OSM background': basemap}, {collapsed: false}).addTo(map);
const graph = L.geoJSON(null, {style: {color: '#9ba7b3', weight: 3, opacity: .7}}).addTo(map);
const cache = L.geoJSON(null, {style: {color: '#008c91', weight: 3, dashArray: '6 5'}, onEachFeature: (f, l) => {const d = document.createElement('pre'); d.textContent = JSON.stringify(f.properties, null, 2); l.bindPopup(d);}});
const candidates = L.geoJSON(null, {style: {color: '#2868b2', weight: 6, opacity: .7}}).addTo(map);
const chosen = L.geoJSON(null, {style: {color: '#6f30b7', weight: 5}}).addTo(map);
const sources = L.geoJSON(null, {style: {color: '#ee8a18', weight: 5, opacity: .65}, onEachFeature: (f, l) => l.on('click', () => selectFragment(f.properties.segment_id))}).addTo(map);
const selected = L.geoJSON(null, {style: {color: '#ff9c18', weight: 8}}).addTo(map);
const arrows = L.layerGroup().addTo(map);
let data, current, visible = [], drafts = {}, storageKey, roads, sectionMode = false;
function filtered() {
  visible = data.features.filter(f => (!$('capture').value || f.properties.run_id === $('capture').value)
    && (!$('status').value || f.properties.spatial_status === $('status').value));
  $('fragment').replaceChildren();
  visible.forEach((f, i) => option($('fragment'), f.properties.segment_id, `${i + 1}. ${f.properties.spatial_status} · ${f.properties.segment_id.slice(-14)}`));
  sources.clearLayers().addData(visible);
  if (visible.length) selectFragment(visible[0].properties.segment_id);
  else {current = null; selected.clearLayers(); candidates.clearLayers(); chosen.clearLayers(); arrows.clearLayers(); $('details').textContent = 'No fragments in this filter.';}
}
function highlightEdge() {
  chosen.clearLayers(); arrows.clearLayers();
  const candidate = current?.properties.candidates.find(c => String(sectionMode ? c.section_id : c.edge_id) === $('edge').value);
  const road = candidate && roads.get(candidate.edge_id);
  if (!$('edge').value || !road) return;
  chosen.addData(road);
  if (sectionMode || road.properties.topology_orientation === 'topology_orientation_unverified') return;
  const coords = road.geometry.coordinates;
  // Place one arrow near the middle of the oriented polyline (longitude/latitude bearing).
  const i = Math.max(1, Math.floor(coords.length / 2));
  const [a, b] = [coords[i - 1], coords[i]];
  const angle = Math.atan2((b[0] - a[0]) * Math.cos(b[1] * Math.PI / 180), b[1] - a[1]) * 180 / Math.PI;
  const span = document.createElement('div'); span.textContent = '↑'; span.style.transform = `rotate(${angle}deg)`;
  const icon = L.divIcon({className: 'arrow', html: span, iconSize: [26, 30], iconAnchor: [13, 15]});
  L.marker([(a[1] + b[1]) / 2, (a[0] + b[0]) / 2], {icon, interactive: false}).addTo(arrows);
}
function selectFragment(id) {
  current = data.features.find(f => f.properties.segment_id === id);
  if (!current) return;
  $('fragment').value = id;
  const p = current.properties;
  selected.clearLayers().addData(current);
  candidates.clearLayers().addData(p.candidates.map(c => roads.get(c.edge_id)).filter(Boolean));
  map.fitBounds(selected.getBounds().pad(1), {maxZoom: 19});
  $('details').replaceChildren();
  showJson({segment_id: p.segment_id, raw_speed_level: p.raw_speed_level, spatial_status: p.spatial_status,
    observation_unit: p.observation_unit ?? 'directed_edge', direction: p.direction,
    collected_at_beirut: new Date(p.collected_at).toLocaleString('en-GB', {timeZone: 'Asia/Beirut'}),
    source_observed_at: p.source_observed_at ?? 'Unknown', available_at: p.available_at,
    diagnostic: p.diagnostic ?? null});
  $('edge').replaceChildren(); option($('edge'), '', 'Choose candidate');
  for (const c of p.candidates) {
    option($('edge'), String(sectionMode ? c.section_id : c.edge_id), sectionMode ? `Section ${c.section_id} · unspecified direction` : `${c.edge_id} · ${c.u} → ${c.v}`);
    const item = document.createElement('div'); item.className = 'candidate';
    item.textContent = `${sectionMode ? `Section ${c.section_id}; OSM ways ${c.osm_way_ids}` : `Edge ${c.edge_id}: ${c.u} → ${c.v}`}; ${c.name || 'Unnamed'}. Mean offset ${c.mean_distance_m.toFixed(1)}m; max ${c.max_distance_m.toFixed(1)}m; angle ${c.axial_angle_degrees.toFixed(1)}°. ${c.topology_orientation}`;
    $('details').append(item);
  }
  const draft = drafts[id];
  $('decision').value = draft?.decision ?? p.review_status ?? 'pending';
  $('edge').value = String(sectionMode ? (draft?.section_id ?? p.section_id ?? '') : (draft?.edge_id ?? p.edge_id ?? ''));
  $('reviewer').value = draft?.reviewer ?? p.reviewer ?? $('reviewer').value;
  $('evidence').value = sectionMode ? (draft?.match_evidence ?? p.match_evidence ?? '') : (draft?.direction_evidence ?? p.direction_evidence ?? '');
  $('message').textContent = '';
  highlightEdge();
}
$('capture').onchange = filtered; $('status').onchange = filtered;
$('fragment').onchange = () => selectFragment($('fragment').value);
for (const [name, step] of [['previous', -1], ['next', 1]]) $(name).onclick = () => {
  if (!current || !visible.length) return;
  const index = visible.findIndex(f => f === current);
  selectFragment(visible[(index + step + visible.length) % visible.length].properties.segment_id);
};
$('fit').onclick = () => {if (sources.getBounds().isValid()) map.fitBounds(sources.getBounds().pad(.15));};
$('cache-toggle').onchange = () => $('cache-toggle').checked ? cache.addTo(map) : map.removeLayer(cache);
$('edge').onchange = highlightEdge;
$('review').onsubmit = event => {
  event.preventDefault(); if (!current) return;
  const p = current.properties;
  const review = {match_version: p.match_version, segment_id: p.segment_id, decision: $('decision').value,
    edge_id: sectionMode ? '' : $('edge').value, reviewer: $('reviewer').value,
    direction_evidence: sectionMode ? '' : $('evidence').value,
    section_id: sectionMode ? $('edge').value : '', match_evidence: sectionMode ? $('evidence').value : ''};
  try {
    validateReview(p, review); drafts[p.segment_id] = review;
    try {localStorage.setItem(storageKey, JSON.stringify(drafts)); $('message').textContent = 'Saved in this browser. Download CSV to keep a copy.';}
    catch { $('message').textContent = 'Browser storage unavailable. Download CSV before leaving this page.'; }
  } catch (e) {$('message').textContent = e.message;}
};
$('download').onclick = () => {
  try {
    const url = URL.createObjectURL(new Blob([reviewsCsv(data.features, drafts)], {type: 'text/csv;charset=utf-8'}));
    const a = document.createElement('a'); a.href = url; a.download = 'reviews.csv'; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (e) {$('message').textContent = e.message;}
};
try {
  const response = await fetch('./data.json'); if (!response.ok) throw new Error(`HTTP ${response.status}`);
  data = await response.json();
  sectionMode = data.summary.observation_unit === 'road_section';
  if (sectionMode) {
    $('intro').textContent = 'Saved pilot captures. Orange = source fragments; blue = candidate road sections; grey = original monitoring geometry. Colours do not represent congestion.';
    document.querySelector('#decision option[value="accept"]').textContent = 'Accept section match';
    $('candidate-label').textContent = 'Candidate road section';
    $('candidate-hint').textContent = 'Select a section to highlight its original geometry. Traffic direction remains unspecified.';
    $('evidence-label').textContent = 'Spatial match evidence';
    $('evidence').placeholder = 'Explain why this source fragment belongs to this road section rather than another nearby road.';
    $('evidence-hint').textContent = 'Review spatial alignment and parallel roads or road levels. Accepting does not assert traffic in either graph direction.';
  }
  storageKey = `traffic-matching-review:${data.summary.match_version}`;
  try {drafts = JSON.parse(localStorage.getItem(storageKey) || '{}');} catch {drafts = {};}
  roads = new Map(data.roads.map(f => [f.properties.edge_id, f]));
  graph.addData(data.roads); cache.addData(data.cached_ways);
  $('summary').textContent = `${data.summary.fragments} fragments · ${Object.entries(data.summary.status_counts).map(([s, n]) => `${n} ${s}`).join(' · ')}. ${sectionMode ? 'Road-section mode: review spatial identity; traffic direction stays unspecified.' : 'Confirmed traffic direction requires review evidence.'}`;
  option($('capture'), '', 'All captures');
  const runs = new Map(data.features.map(f => [f.properties.run_id, f.properties.collected_at]));
  [...runs].sort((a, b) => a[1].localeCompare(b[1])).forEach(([run, time]) => option($('capture'), run,
    `${new Date(time).toLocaleString('en-GB', {timeZone: 'Asia/Beirut'})} Beirut · ${run}`));
  Object.keys(data.summary.status_counts).forEach(s => option($('status'), s, s));
  filtered(); $('fit').click();
} catch (e) {$('summary').textContent = `Could not load review: ${e.message}. Serve this folder with python3 -m http.server.`;}
