# Traffic observation clocks

Traffic records now preserve separate clocks through capture normalization, corridor
import, reviewed graph matching, replay/cache, feature preparation and map exports:

| Field | Meaning |
| --- | --- |
| `request_started_at` | Client began the request |
| `response_received_at` | Full raw dataset received |
| `available_at` | Persisted/adapter-validated data could be consumed |
| `source_observed_at` | Source measurement timestamp, only when its meaning is reviewed |
| `source_updated_at` | Optional dataset update timestamp; never substituted for measurement time |

New live capture code records availability after persistence and traffic adapter
validation. Direction and source semantics still require their separate review.
Old sidecars without `available_at` use receipt as the documented legacy availability
proxy; reprocessing cannot reconstruct their actual validation latency. Old graph
events without explicit receipt retain their declared `collected_at` as a collection
proxy. No source measurement time is manufactured from any client timestamp.

All explicit timestamps require timezone offsets and are normalized to UTC. The
clock validator enforces request ≤ collection ≤ receipt ≤ availability where the
fields exist. A source measurement can precede request start and cannot follow
receipt. Future/naive/invalid clocks and unsupported verification flags are rejected.

## Reviewed source-time adapter contract

The current traffic Actor has no independently verified measurement-time field.
Its normalized `source_observed_at` remains null by default. Arbitrary payload
fields named `timestamp`, `updatedAt`, etc. are not guessed to be measurement times.

Once a source field's meaning is independently established, its saved sidecar can
carry this explicit adapter contract (illustrative field, not an Actor capability):

```json
{
  "source_time_contract": {
    "scope": "feature_properties",
    "field": "measurement_time",
    "meaning": "observation",
    "evidence": "Describe the provider specification or independent verification"
  }
}
```

Supported scopes are `feature_properties` and `collection_metadata`. Meaning can be
`observation` or `dataset_update`. The latter populates `source_updated_at` only.
A missing field remains unknown. The program validates the contract structure and
clock order; it cannot verify that the supplied evidence is true. Preserve original
capture provenance and regenerate matching reviews after changing source metadata.

Normalized/reviewed graph events carrying a verified source time must also provide
`source_observation_time_verified: true` and nonempty `source_time_evidence`.
The same rule is enforced for source-timed study imports in the viewer.

## Freshness and cache ordering

Cache ranking, refresh age and model age use verified source measurement time when
available. Otherwise they use the declared collection clock and label that basis
`collection_proxy`. The map distinguishes observed age from collected age; verified
old source data becomes grey at the stale threshold despite a recent fetch.

Repeated fetches with the same source time do not reset source age. Older source
returns do not replace newer source observations. Conflicting categories on the
same source-time support become unknown. Unavailable observations never enter the
policy cache, and the viewer does not treat future availability as usable.
Training examples use the target request start as their decision time when supplied;
weather or traffic arriving during that request cannot leak into the decision.

Replay still reports collection age separately. Additional metrics distinguish the
fraction with verified source clocks, source-observed freshness within 60 minutes,
and freshness using the explicitly mixed source/proxy basis. No proxy metric proves
physical road-condition freshness. Missing reference data stays missing.

## Model compatibility and reproduction

The changed meaning of age is versioned: graph feature schema **2**, legacy
geometry feature schema **3**. Old `selected.joblib` files are refused for inference
by the version guards. Regenerate examples and retrain into a new output directory;
do not relabel the schema number on an old artifact.

```bash
python3 -m traffic_sensing.course_study \
  --dataset PATH_TO_REVIEWED_EVENTS.json \
  --train-before ISO_TRAIN_CUTOFF --test-from ISO_TEST_CUTOFF \
  --weather PATH_TO_NORMALIZED_BEIRUT_WEATHER.csv \
  --output outputs/my_source_aware_real_study
```

Existing synthetic reports remain historical synthetic artifacts; they were not
overwritten or promoted to real evidence. No paid captures were performed to
implement these changes.
