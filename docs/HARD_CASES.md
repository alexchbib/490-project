# API hard-case checks

Generated from local Uvicorn integration tests with controlled inputs and a test model. These checks measure API behavior. They use no collection archive or live provider requests.

| Case | Expected | Observed | Result |
| --- | --- | --- | --- |
| Three candidates, two available calls | HTTP 200, two selected, one deferred. | HTTP 200, 2 selected, 1 deferred. | Pass |
| Stale probe, then fresh probe and malformed request | Abstain on the 61-minute-old probe and infer from the fresh probe. Return HTTP 422 on malformed input, with `/health` still returning HTTP 200. | `NO_USABLE_PROBES` with no estimate, then `INFERRED` with a fresh probe. Malformed request returned HTTP 422. `/health` returned HTTP 200. | Pass |
| Saved model declares a different road graph version | Refuse API startup with a nonzero exit and a graph-version error. | Uvicorn exited with code 3 and reported `Incompatible graph_version`. | Pass |

Regenerate from the repository root with `python3 scripts/generate_hard_cases.py`.
