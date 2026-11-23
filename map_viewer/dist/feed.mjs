// Loader is separate from Leaflet so refresh, failure, and pause behavior are testable.
import {normalize} from "./model.mjs";

export function createFeedLoader(fetcher, onData, onError, onChecked = () => {}) {
  let generation = 0, enabled = false, revision = null, active = false;
  async function poll() {
    if (!enabled || active) return;
    const requestedGeneration = generation;
    active = true;
    try {
      const response = await fetcher("./data/latest.geojson", {cache:"no-store"});
      if (!response.ok) throw new Error(response.status === 404 ? "No local feed yet" : `Local feed HTTP ${response.status}`);
      const raw = await response.json();
      const normalized = normalize(raw);
      if (!enabled || requestedGeneration !== generation) return;
      const nextRevision = raw.metadata?.revision || JSON.stringify(raw);
      if (nextRevision !== revision) {
        onData(normalized, raw.metadata || {});
        revision = nextRevision;
      }
      onChecked();
    } catch (error) {
      if (enabled && requestedGeneration === generation) onError(error);
    } finally { active = false; }
  }
  return {poll,
    start() { enabled = true; generation++; revision = null; },
    pause() { enabled = false; generation++; },
    get enabled() { return enabled; }};
}
