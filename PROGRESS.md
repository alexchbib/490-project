# EECE 490 submission progress

Working base is main at 29382c0. The experimental archive is 47e2aff6063b3d39de8fa21381a0cc8449d371c4. Changes are uncommitted.

## Completed

- Replayed the pinned geometry audit and Stage A/B/C benchmarks. Native and Docker preparation completed. Docker served the map and passed representative, stale and unsupported-road requests.
- Compared six spatial methods and replayed two schedulers at five budgets using physically separated fleets. Aggregate results and the sparse-fleet stress test are in `results/combined/`.
- This checkpoint completed the README’s missing combined-replay section, corrected 50% fixed freshness to 51.25%, and removed links to unwritten documents. Verified every budget-table row against both aggregate CSVs and resolved all 40 local README links.

- Completed the [technical audit and reproduction record](docs/SUBMISSION_REVIEW.md), linked from the evidence index. It covers nine checks, exact and approximate rerun agreement, reverse-edge overlap and evidence gaps for all 13 research criteria.

- Completed the [presentation correction plan](docs/PRESENTATION_CORRECTIONS.md) for nine timed slides, all 20 existing PowerPoint slides and the academic report.

## Final verification

The [evidence index](results/README.md) includes commands and expected results for both combined simulations. All 23 focused Python tests, 254 full-suite Python tests and 20 JavaScript tests passed on the final code. Logs are under ignored `outputs/submission_*.log`. The combined submission files matched the saved generated artifacts byte for byte. Local submission links resolve, the graph hash matches the freeze and `git diff --check` passes. Raw data and models remain in ignored outputs. Docker verification comes from the earlier container run.

Requested verification is complete. The working tree is uncommitted. The [presentation and report correction plan](docs/PRESENTATION_CORRECTIONS.md) is ready for the team's separate editing pass.
