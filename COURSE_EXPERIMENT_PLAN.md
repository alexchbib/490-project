# Intro ML experiment: how much traffic collection is enough?

There is no assigned operating budget. Treat it as an experimental variable and
find the lowest tested cost that achieves a stated monitoring-quality requirement.
Keep acquisition spending for the experiment bounded separately: an unconstrained
research question does not authorize unlimited paid reference collection.

**Research question:** Can a model predicting when cached traffic needs refreshing
maintain comparable monitoring quality with fewer queries than fixed polling?

The model never predicts congestion from weather. Returned traffic categories supply
the observations; weather and past observations help predict the need to reacquire them.

## The smallest useful experiment

1. Fix the Greater Beirut evaluation extent and the road intervals being evaluated.
2. Collect a repeated reference series independently of the evaluated policies.
3. Build labels indicating whether a cached category differs from a later collected category.
4. Train a small classifier on earlier dates; validate on subsequent dates.
5. Replay simple and learned collection policies on later held-out reference dates.
6. Repeat at several tile allowances and plot monitoring quality versus actual cost.

A practical allowance grid is 10%, 25%, 50%, 75%, and 100% of the tile allowance of
the full fixed-polling reference schedule. These are experimental settings, not
claims that any particular one will suffice. Compare policies at the same allowance
and decision opportunities, and report actual use when a policy leaves allowance unused.

## Keep geographic scope honest

All policies must share the same target, including the seaside, north, south and east.
An unobserved or omitted target interval is unknown; excluding it from the denominator
would make smaller subsets appear artificially successful. Spatial selection can
reduce overlap, but cannot count abandoned neighborhoods as an optimization success.

The existing audit's four patches retain 71.6% of previously observed in-region
geometry. That is evidence about spatial redundancy, not sufficient evidence of
whole-region monitoring. A graph or neural network is not a prerequisite for the
course experiment. Existing geometry IDs can support a prototype if their limitations
are stated; verified stable road matching improves the strength of all-road claims.

If repeated full-region reference capture exceeds the acquisition resources, train
and test timing on a geographically balanced subset. Report that as subset evidence,
alongside the full-region spatial audit. Do not extrapolate its error rates to all
Beirut without full-region validation. Even a full sweep observes only what the
source supplies; geographic grid coverage is not every-road coverage.

## One model, three feature groups

Use the existing small, regularized random forest as the first learned classifier,
with the constant prior as a baseline. Avoid a large model search.

- Core: observation age, last category, recent observed change, hour and day of week.
- History: prior-day category/change statistics computed only from available past data.
- Weather: cached rain condition/onset, weather age and a missing-weather flag.

Compare core, core plus history, and core plus history plus weather on validation
dates. Keep weather acquisition equal in the timing comparison, or report its cost
separately. History requires actual repeated days; weather effectiveness requires
variation, not merely adding a column. Do not fabricate missing input data. The
current one-evening dataset supports neither a history-effect nor a weather-effect claim.

The current trainer's learned-candidate floors are 7 training days and 3 validation
days plus target-count requirements. Later reference dates are needed for final
testing. These are conservative implementation choices, not universal ML laws or
guarantees. Its present constant-prior selection must be reported as such.

## Three policies are sufficient to start

| Policy | Area selection | Refresh timing |
| --- | --- | --- |
| Fixed baseline | All candidates on a rotation | Fixed schedule |
| Age baseline | Same candidate pool | Oldest observation first |
| Learned policy | Same candidate pool | Predicted refresh benefit per tile |

For a query q at time t, a simple priority is the sum of predicted change
probabilities over its newly covered target intervals, divided by its tile cost.
Recompute marginal value after choosing an area so overlaps are not counted twice.
Budget limits remain explicit. Add a budgeted oldest-area/sentinel allowance if
needed to avoid permanent neglect; use the same stated safeguards across comparisons.
Report when the budget cannot support the requested geographic coverage or age target.

Spatial pool selection can be a separate small ablation using the existing audit.
Keep the final evaluation target unchanged when comparing pools. An exact optimizer
is optional course work; greedy selection alone supports a clearly labeled heuristic.

## Decide what counts as enough

There is no unique optimal budget without a monitoring-quality requirement.
Choose and document it before consulting final test results. For example, explore
whether at least 95% of target intervals can have a collection age below 30 minutes,
while the fraction unknown or disagreeing with the reference is below 5% at reference
checkpoints. Those thresholds are illustrative assumptions, not established Beirut
requirements. Plot sensitivity to stricter and looser requirements or show the
cost/quality knee when no application-specific threshold is available.

Select an operating point on validation dates and report its cost and quality once
on final test dates. Report the cheapest tested setting meeting the requirement;
do not claim a globally optimal budget over all possible schedules.

Use these measures:

- Primary: unknown/disagreeing target fraction at reference checkpoints; observed
  coverage and collection-age distribution.
- Cost: actual tile units and reconciled dollars, including failures and shared weather.
- Model diagnostic: Brier score/calibration for refresh probabilities.
- Optional: delay for changes visible in the reference series.

The provider's physical observation time remains unverified; collection age is
only a proxy. A sampled reference cannot reveal every event between its samples.
Reference acquisition is a common experimental expense and must be disclosed,
separate from virtual policy budgets during offline replay. This offline approach
lets one reference series test many budgets without another paid collection per policy.

## Next implementation, in order

1. Verify a small sample of returned road geometries/categories and define the target.
2. Pick a feasible reference sampling plan and estimate its separate acquisition cost.
3. Add replay for the real tile-area captures: policies see only selected observations;
   hidden reference observations are used only for evaluation. First verify fixed
   and oldest-first policies and their budget accounting.
4. Acquire repeated reference traffic and shared weather, prepare labels and train.
5. Add learned priorities to the same replay, run the allowance grid, and export plots.

Persistent production scheduling, elaborate daily ledgers, GNNs, reinforcement
learning, and an exact global solver are optional extensions. A bounded reference
collector, correct offline budget accounting, simple classifier, honest temporal
validation, and clear comparison plots are sufficient for a focused Intro ML project.

**Final deliverable:** a map demonstration, a documented dataset, chronological
model results, and quality-versus-budget curves showing whether and where adaptive
refreshing provides a useful tradeoff.
