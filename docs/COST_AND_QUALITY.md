# Reconciled costs and monitoring evaluation

This implements the second agreed step: expense reconciliation and monitoring
evaluation. It makes no provider calls, changes no scraping allowance, and does not
collect the repeated real reference data required for Beirut performance claims.

## Separate reservations, preliminary usage and final expenses

The collector's existing journals retain their budget reservations for failed,
missing and uncertain attempts. The new expense record is independent. Final
charges never automatically release reservations, trigger retries or fund another
run. Capture-only reservation subtotals omit unattempted planned requests and are
not a global daily budget ledger.

Start by importing saved sidecars:

```bash
python3 -m traffic_sensing.reconcile_costs \
  --captures outputs/captures --output outputs/my_cost_inventory
```

The command writes:

| File | Purpose |
| --- | --- |
| `expenses.json` | Canonical distinct-run expense manifest |
| `expenses.csv` | Human-readable reservation/preliminary/final columns |
| `report.json` | Overall, operating/reference/unassigned and expense-kind totals |
| `final_charges_template.csv` | Blank final amounts and evidence to reconcile |
| `purpose_assignments_template.csv` | Assign operating or reference use |

Amounts use decimal USD arithmetic. Duplicate identical sidecars for the same
provider/run are counted once; conflicting snapshots are refused for explicit
review. Attempts with no run ID remain separate uncertain expenses. Missing usage
and blank template values remain missing, not zero. Actor inputs and credentials
are not copied into the ledger.

The initial local inventory contains 36 distinct attempts, all without evidenced
final charges and all purpose-unassigned. The preliminary known subtotal is about
$0.005877; it is not a final bill or complete experiment cost. The saved local
example is `outputs/cost_reconciliation_v1/`.

## Supply final charges and scope

Using provider billing records, fill the generated templates. For example:

```csv
expense_id,currency,final_usd,credits_usd,includes_all_components,final_evidence
apify:YOUR_RUN_ID,USD,0.012,0,true,Describe the final billing record and included charges
```

The amount is illustrative. `final_usd` is gross cost before account/promotional
credits; `credits_usd` is separately disclosed. A final value needs evidence even
if it is zero. Complete final charges require a terminal attempt status. A partial
component subtotal can be recorded with `includes_all_components=false` but remains
unreconciled. The program cannot independently verify the truth of supplied evidence.

Set each expense purpose to `operating`, `reference` or `unassigned`. Weather is
identified as a kind of expense separately from its purpose. A reference-weather
run remains an experimental expense in the actual collection ledger.

```bash
python3 -m traffic_sensing.reconcile_costs \
  --manifest outputs/my_cost_inventory/expenses.json \
  --final-charges PATH_TO_FILLED_CHARGES.csv \
  --purposes PATH_TO_FILLED_PURPOSES.csv \
  --output outputs/my_reconciled_expenses
```

Add `--coverage-complete` only when the manifest includes every applicable expense
and component for the stated scope. Without that declaration, or with missing final
components, complete final totals stay null. Unassigned expenses prevent complete
operating/reference totals even when the overall invoice subtotal is known.

For applicable separately billed compute, proxies, transfer, storage or other
overhead, add distinct entries to a reviewed copy of the manifest. Never add them
again when already included in a run's aggregate final charge. Exactly one aggregate
expense per provider/run is allowed. Standalone overhead can have a null `run_id`,
its own stable `expense_id`, kind, purpose, incurred timestamp and evidenced terminal
status such as `SETTLED`. Supported kinds are `traffic`, `weather`, `compute`,
`transfer`, `storage`, and `other`. File formats require USD; no exchange rate is
guessed. Previously saved ledgers are not overwritten.

## Recorded replay expense links

A recorded reviewed event dataset can embed `expense_manifest`, or receive the
manifest through `--expenses`. Link each actual acquisition response once:

```json
{
  "query_id": "YOUR_TILE_PATCH_ACTION",
  "requested_at": "2026-11-12T09:00:00Z",
  "available_at": "2026-11-12T09:01:00Z",
  "status": "SUCCEEDED",
  "expense_id": "apify:YOUR_RUN_ID",
  "provider": "apify",
  "provider_run_id": "YOUR_RUN_ID",
  "observations": []
}
```

This illustrates extra fields, not a complete event dataset. The provider, run ID
and incurred timestamp must agree with the linked manifest entry. Unknown IDs,
duplicate run links and action/shared-cost double counting are rejected. Deduplicated
tile acquisitions are the actions; route aliases must not create duplicate charges.
Reference observations still need their separate matching/direction provenance.

The top-level `shared_expense_ids` list declares weather or other fixed expense
entries to include once in each policy's counterfactual operation. Course phases
filter these shared entries by incurred timestamp. They are not multiplied by road,
route or decision count. The declared shared acquisition schedule applies to each
compared policy; a weather-versus-no-weather study is a separate next step.

Each replay allocates only its selected actual-action charges plus the declared
shared entries. Unselected action charges are excluded from its virtual operating
cost. Missing response/expense links remain unpriced; pending and failed attempts
retain their resource reservations. Known final prices can be used post hoc even
when their traffic response was unavailable; billing evidence never enters policy
features or selection.

**These are counterfactual allocations of recorded charges, not additional invoices.**
Reference collection is the actual experiment expense. Reusing that evidence to
price multiple policies does not mean every policy was deployed or paid separately.
Cost transfer to a different acquisition schedule remains an experimental assumption.
Do not sum policy allocation rows to estimate the provider bill.

Synthetic datasets cannot be assigned recorded USD expenses. Their costs stay in
the explicitly synthetic resource unit, and all reconciled USD fields remain null.

## Freshness and reference-visible detection

The existing unknown/disagreement measures retain the full target and reference-gap
bounds. The evaluator adds a declared freshness window, default **30 minutes**:

- `fresh_target_fraction`: target road length within the window, using verified
  source observation time or the explicitly labeled collection proxy.
- `source_fresh_target_fraction`: only the fraction with verified fresh source time.
- Collection-age and older 60-minute metrics remain separately available.

Unknown roads stay in the denominator. Full-source physical freshness is not proven
by recent collection when source observation time is unavailable. A known stale
category can still agree with the reference; agreement and freshness are separate.

Detection events are category changes between consecutive supported reference
snapshots on fixed edge fractions. First support is not an event. Missing/conflicting
reference support or a gap exceeding **60 minutes** breaks continuity; the gap limit
is configurable. Repeated identical source times with contradictory categories do
not create an event. Physical onset/end between snapshots is not inferred.

For each event portion, the evaluator examines only observations actually delivered
to that policy. A matching cached category predating the last old reference cannot
detect a new event. Categories, partial support, source ordering, batch conflicts
and observation availability are respected. Event fractions are defined by common
reference geometry; partial detection does not turn an entire road into success.

| Status | Meaning |
| --- | --- |
| `detected` | Matching new observation became available during the reference episode |
| `observed_before_reference` | Matching new information was available before the first new reference snapshot; reported separately without a negative delay |
| `missed_before_next_change` | No detection before a later observed category change ended the episode |
| `right_censored_undetected` | Undetected when the replay horizon or reference continuity ended; cannot assert what happened afterward |

Delay is availability minus the first new reference snapshot, not collection-start
time. Weighted mean/p95 delay includes only detected portions with nonnegative
delay. Missed, early and censored portions remain visible separately. No changes or
no scored detections produce null ratios/delays rather than perfect zero-delay
performance. Changed length sums over episodes and can exceed unique road length;
event fragment counts are not independent statistical samples.

## Run the evaluation

```bash
python3 -m traffic_sensing.replay_graph \
  --dataset PATH_TO_REVIEWED_EVENTS.json \
  --expenses outputs/my_reconciled_expenses/expenses.json \
  --freshness-minutes 30 --maximum-reference-gap-minutes 60 \
  --budgets 0 100 250 --output outputs/my_evaluated_replay
```

The same flags are available in `course_study`, with its required chronological
cutoffs. Optional `--minimum-fresh-fraction` adds a validation requirement, and
`--require-reconciled-cost` refuses an operating point without complete selected
expense evidence. When every feasible validation point has reconciled prices, the
cheapest gross-USD point is selected before final testing. Otherwise the default
resource-allowance selection remains explicitly labeled as lacking a USD result.

Additional outputs in both workflows:

| File | Purpose |
| --- | --- |
| `quality_vs_cost.csv` | Coverage, error, freshness, detection, reservations and expense completeness together |
| `quality_vs_cost.png` | Quality versus reconciled gross USD when available for every compared curve point; otherwise labeled reserved resource units |
| `detection_events.csv` | Reference episode, partial support, detection time, delay and censoring status |
| `policy_expenses.csv` | Selected and shared expense allocations, labeled by policy/allowance/phase |
| `expense_manifest.json`, `expense_reconciliation.json` | Original actual collection expense scope/totals when supplied |

The course report includes the new evidence table. The synthetic smoke study is
`outputs/course_study_cost_quality_v1/`; its dollars remain unknown and its results
do not establish real Beirut quality or savings. All outputs are local and ignored
by Git, and no paid collection ran during implementation.
