# Literature and product review: budget-constrained Beirut traffic collection

Reviewed 11 November 2026. This is a focused review of primary research and vendor
documentation, checked against the current repository and its saved experiments.
It is not a systematic review, a popularity ranking, or a measured vendor benchmark.
No collection, provider switch, model change, or backlog expansion was performed.

**Assessment:** the project has a defensible research direction and a useful offline
implementation. It has not demonstrated performance on par with, or better than,
established systems. The missing evidence is repeated real observations, verified
source semantics, and quality-versus-actual-cost results. A more complex model does
not resolve those gaps.

## 1. Define the comparison correctly

There are three different tasks:

| Task | Output | Current project role |
| --- | --- | --- |
| Acquisition | Source traffic observations | Apify tile collection and normalization |
| Refresh scheduling | Which observation to reacquire, and when | Graph coverage selection plus a small change-probability classifier |
| Traffic estimation | Estimated traffic where observations are unavailable | Outside the currently agreed ML task |

The supplied one-page proposal has no bibliography or literature-review section.
It originally proposed a GNN to reconstruct missing travel times, zero paid API
expenditure, fixed peak-hour and uniform polling baselines, and always-on operation.
The later user instructions narrowed ML to refresh decisions. The current code
therefore does not fulfill every original proposal claim: it supports bounded paid
acquisition and offline scheduling experiments, and does not implement that GNN or
an end-to-end learned live dispatcher. This review treats the later instructions
as the intended scope.

The appropriate research question is:

> Can selecting acquisition areas or A→B queries on a directed road graph, together
> with learned refresh priorities, maintain a stated level of observed traffic
> freshness and category agreement with fewer billable resources than simple polling?

Scraping infrastructure products help obtain responses. Traffic providers supply
traffic information. Neither role is automatically an alternative implementation
of our scheduling model. Comparisons must evaluate those layers separately.

## 2. Closest literature and its limitations

| Primary reference | What it establishes | Relevance and transfer limits |
| --- | --- | --- |
| Cho and Garcia-Molina (2003), [Effective Page Refresh Policies for Web Crawlers](https://oak.cs.ucla.edu/~cho/papers/cho-tods03.pdf), ACM TODS 28(4), 390–426 | Formalizes cached-data freshness and age, and studies refresh allocation under a Poisson change model. Simply polling in proportion to change rate is not universally best. | Strong foundation for the objective. Independent page-change assumptions do not represent correlated road congestion or shared tile acquisitions. Its optimality results do not certify our heuristic. |
| Han et al. (2019), [Predictive Crawling for Commercial Web Content](https://research.google/pubs/predictive-crawling-for-commercial-web-content/), WWW, 627–637 | Uses learned price-change predictability to conserve crawling resources; explicitly addresses partial observations, feedback loops, and cold starts. | Very close conceptual precedent: learn when to reacquire changing data. Prices and traffic differ, and its results cannot establish Beirut savings. Our independent reference collection addresses part of the feedback problem; real adaptive operation remains unvalidated. |
| Kolobov, Peres, Lubetzky and Horvitz (2019), [Optimal Freshness Crawl Under Politeness Constraints](https://www.microsoft.com/en-us/research/publication/optimal-freshness-crawl-under-politeness-constraints/), SIGIR | Allocates limited requests while accounting for page importance and per-host rate limits; evaluated using a large crawl dataset. | Supports explicit importance weights and separate spending/rate constraints. The mathematical model differs from overlapping, variable-cost traffic patches; a quota cap alone is not a scheduling solution. |
| Upadhyay et al. (AAAI 2020; preprint 2019), [Learning to Crawl](https://arxiv.org/abs/1905.12781) | Learns unknown change rates from partial, binary observations and analyzes exploration and regret under its stochastic model. | Explains why only observing queried roads creates a learning problem. Traffic categories can change and return to their original category between samples; equality does not prove that no event occurred. The paper’s guarantees do not transfer directly. |
| Busa-Fekete et al. (2025), [A Scalable Crawling Algorithm Utilizing Noisy Change-Indicating Signals](https://arxiv.org/html/2502.02430v3), WWW | Incorporates imperfect change signals with controlled crawl rates. Appendix F reports roughly 10–20% refresh-bandwidth savings on affected hosts with signals, at equal or improved freshness. | Closest recent analogy for weather/alerts as imperfect scheduling inputs. Its signal and change assumptions differ from weather and traffic, and its reported percentage is not a forecast of our savings. |
| Yates et al. (2021), [Age of Information: An Introduction and Survey](https://arxiv.org/abs/2007.08564), IEEE JSAC 39(5) | Surveys information freshness measured from the generation time of the latest available update. | Motivates freshness distributions and latency accounting. Our collection timestamp is only a proxy when the source’s physical observation time is unknown. A successful recent fetch can still contain old information. |
| Li, Mehr and Horowitz (2023), [Submodularity of Optimal Sensor Placement for Traffic Networks](https://doi.org/10.1016/j.trb.2023.02.008), Transportation Research Part B 171, 29–43 | Establishes monotone submodular structure for several traffic sensor-placement formulations and studies scalable greedy approximation. | Supports graph-based, overlap-aware selection. Fixed sensor placement is different from recurring scraper requests, provider-chosen routes, uncertain returns and shared billing. Their guarantees require their stated formulation. |
| Krause, Singh and Guestrin (2008), [Near-Optimal Sensor Placements in Gaussian Processes](https://www.jmlr.org/papers/v9/krause08a.html), JMLR 9, 235–284 | Studies information-based sensor selection with approximation guarantees under a Gaussian-process formulation. | Explains why redundant observations should have diminishing value. Our classifier and length-coverage objective do not estimate GP information gain or reconstruct unseen traffic. |
| Li, Yu, Shahabi and Liu (ICLR 2018), [Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting](https://arxiv.org/abs/1707.01926) | Models spatial and temporal dependencies for traffic forecasting on a directed graph. | Relevant background for the original reconstruction proposal. Its prediction task and datasets differ from refresh scheduling; its forecasting error is not comparable to our Brier score. It is not evidence that we need a GNN. |

**Synthesis and recommendation:** our contribution would be an evaluated Beirut
application combining graph acquisition coverage, actual backend costs and adaptive
refreshing. Neither learning when to crawl nor greedy graph coverage is new by
itself. The useful claim is an experimentally measured improvement under clearly
stated local constraints, rather than a novel general-purpose optimizer.

## 3. Established products and frameworks

These are relevant, established examples chosen for functional fit. Vendor
documentation establishes advertised interfaces and semantics, not independent
accuracy, cheapest operation, or a ranking of market popularity.

| Product | Useful capability | Limitations for this project | Assessment relative to our system |
| --- | --- | --- | --- |
| [Apify traffic Actor currently used](https://apify.com/romy/google-maps-traffic-scraper) | Returns traffic categories and road geometries through tile patches. Documents `seconds=-1` as current mode; nonnegative seconds select recurring weekly patterns, not dated archives. | Internal-source dependency; direction, source observation time and measurement validity still need verification. Tile presence does not guarantee every road is observed. Weekly patterns cannot replace a dated training/reference series. | An acquisition component we already use. It does not replace our graph selection or demonstrate a better refresh policy. |
| [Google Routes traffic polylines](https://developers.google.com/maps/documentation/routes/traffic_on_polylines) | Returns traffic categories along the actual computed route, fitting an ordered A→B action. Traffic-aware polylines have a higher billing category than basic polylines. | Covers returned routes; requested endpoints do not guarantee the intended road path. Categories are not per-edge measured travel times. Storage, display and ML use need separate permission review. | A closer technical fit to endpoint optimization if access and permitted use are suitable; no Beirut evaluation was performed. |
| [TomTom Traffic API](https://docs.tomtom.com/traffic-api/documentation/tomtom-maps/v1/traffic-flow/flow-segment-data) | Documents current/free-flow speeds, travel times, confidence, closure information and optional OpenLR referencing. | Lebanon is absent from the current [Orbis Traffic API coverage table](https://docs.tomtom.com/traffic-api/documentation/tomtom-orbis-maps/v2/product-information/market-coverage). Its [routing table](https://docs.tomtom.com/routing-api/documentation/tomtom-orbis-maps/v2/product-information/market-coverage) lists Lebanon routing but leaves real-time traffic blank. | A richer observation interface benchmark, but not a confirmed Beirut live-traffic alternative. Routing coverage alone would be misleading. |
| [HERE Traffic API v7](https://docs.here.com/traffic-api/docs/flow) | Provides flow speeds, jam factor, confidence and source-update information. Documents confidence ranges distinguishing real-time, historical and speed-limit-derived information. | Lebanon is not listed in the checked [Traffic API coverage table](https://docs.here.com/traffic-api/docs/traffic-here-traffic-api-v7-coverage-information). Confidence semantics are provider-specific and should not be interpreted as a universal accuracy probability. | An instructive source-quality design, with Beirut availability unestablished. A fresh response with historical fallback should not be counted as a fresh live measurement. |
| [Zyte API](https://docs.zyte.com/zyte-api/usage/extract) | Managed HTTP/browser acquisition and structured extraction; documents model-version pinning and different extraction paths. | General extraction is not verified traffic interpretation. [Error documentation](https://docs.zyte.com/zyte-api/usage/errors) explains that API success can coexist with target errors, failed browser actions or extraction mismatches. | Useful infrastructure practices. It does not establish a superior Beirut sensing scheduler or correct source semantics. |
| [Bright Data Scraper API](https://docs.brightdata.com/api-reference/scrapers/management-apis/monitor-progress) | Asynchronous snapshot IDs, progress states and later result retrieval. | Starting a job and obtaining usable, timely observations are separate events. The documented workflow does not establish road-level Beirut traffic support or a budget-aware refresh policy. | A relevant job-lifecycle pattern; no evidence here that replacing our collector improves monitoring quality. |
| [Scrapy AutoThrottle](https://docs.scrapy.org/en/latest/topics/autothrottle.html) and [persistent jobs](https://docs.scrapy.org/en/latest/topics/jobs.html) | Latency-aware throttling, bounded concurrency, persistent queues and duplicate filtering. | Throttling optimizes request pressure rather than the value of road observations. Job persistence has shutdown/version limitations. | Good collector engineering patterns. They can complement a scheduler; they do not learn which roads need refreshing. |
| [Apify weather Actor](https://apify.com/epctex/weather-scraper) | Structured Weather.com outputs; supports explicit location IDs and URLs. | Search selects the first location match, which its documentation says is not guaranteed correct. Outputs can be current or daily/forecast records. Weather’s scheduling value still requires an ablation. | Share a verified Beirut weather record across roads and retain availability/missingness; avoid a weather scrape per route. |

The reviewed APIs expose useful practices, but their published materials do not
provide a common Beirut dataset or measurement protocol for a direct accuracy or
cost comparison with our project. No cross-vendor performance winner can be named
from these sources.

### Source-use feasibility

Google Maps Platform’s current terms restrict extraction, caching and certain
non-Google-map uses, and explicitly restrict using Google Maps Content to train,
test, validate or fine-tune ML/AI models. A refresh classifier still needs its data
use assessed; changing the prediction target does not establish permission.
The applicable agreement and any explicit permission must be determined before
using that source for a real ML study. A third-party Actor listing is not proof
of those rights. This is a source-feasibility finding, not a determination of the
team’s legal position. See [Google Maps Platform terms, §3.2.3](https://cloud.google.com/maps-platform/terms).

## 4. What our current evidence actually shows

The following are repository results, not statements from external publications:

| Dimension | Evidence | Defensible conclusion |
| --- | --- | --- |
| Probability model | Saved synthetic test Brier: 0.2099 for the six-feature forest versus 0.2447 for the constant prior | The forest improves probability predictions in this fixture. This is not Beirut accuracy or measured spending savings. |
| Scheduling | At allowance 8 synthetic units per sampled day, reference-supported unknown/disagreement is 55.0% learned versus 52.7% oldest-first; at 16 it is 44.8% versus 45.4% | Learned scheduling does not consistently outperform the age baseline. Different queried actions also encounter different failures. A single fixture does not establish significance. |
| Full-target monitoring | At the largest demo allowance, about 96.6% of target length remains unknown to the learned policy | The small demonstration cannot support a citywide monitoring claim. The full denominator appropriately exposes this. |
| Candidate paths | Expanded 1,870-route pool includes 41.66% of exported target directed length in expected paths | Selecting more routes from this fixed pool cannot include roads absent from every path. Tile responses can include extra roads, but that must be measured separately. |
| Source matching | The 500-interval pilot has candidates for about 87.6% of source length, with zero reviewed directed observations | Candidate overlap is not matching accuracy. Direction and parallel-road ambiguity remain unresolved. |
| Geography | Existing export has 20,237 target edges and omits the agreed northern extent near Nahr el Kalb | Full exported-target metrics still do not establish coverage of every intended Beirut road. |
| Weather/history | Demo weather is entirely missing; real traffic inventory spans one date | Neither a weather benefit nor a reliable historical-pattern benefit has been established. |
| Billing | Planned caps, requested tile counts and incomplete reported usage are tracked separately | Budget discipline exists, but a cap is not an estimated bill and there is no demonstrated optimal USD budget. |
| Deployment | Real bounded collectors and a viewer exist; learned graph selection is exercised in replay | A validated continuous learned collection loop has not been demonstrated. |

Evidence files: [saved course report](../outputs/course_study_final/COURSE_REPORT.md),
[model metrics](../outputs/course_study_final/model/metrics.json),
[study results](../outputs/course_study_final/report.json),
[expanded pool](../outputs/expanded_route_candidates/summary.json),
[matching notes](GRAPH_MATCHING.md), and [graph audit notes](GRAPH_FOUNDATION.md).
Generated outputs are local ignored artifacts and may not exist on another checkout.

The strongest implemented practices are explicit unknown values, graph-versioned
identities, conservative directional matching, availability-aware replay, chronological
validation, independent policy caches, and charging failed/uncertain attempts against
the reservation. These are methodological strengths; they are not evidence that the
system surpasses a commercial provider.

## 5. Best practices to apply to the existing approach

The points below are recommendations derived from the review and repository audit,
not claims that every cited paper or vendor prescribes this exact implementation.

1. **Optimize the monitoring objective.** Measure unknown or incorrect road-length
   fraction, freshness-window coverage and detection delay against reference
   observations. Use Brier score as a probability diagnostic, alongside reliability
   plots. Lower Brier does not alone prove better calibration or a better collection
   policy; see [scikit-learn’s calibration guidance](https://scikit-learn.org/stable/modules/calibration.html).
   Do not interpret it as a percentage accuracy. Category numbers also do not
   justify travel-time MAE/RMSE without actual time measurements.

2. **Use the real acquisition unit during spatial optimization.** Our selector
   currently uses additive route costs; its adapter later deduplicates tile patches.
   For the tile source, compare candidate actions using marginal additional patches
   and their measured resource costs. For a route source, use that source’s route
   billing and actual returned path. Keep A/B IDs as acquisition intent; only
   successful returned, matched support updates the map. Static OSM shortest paths
   are expected paths, not guarantees of provider observations.

3. **Treat backend failure and delay as lost value.** Our present score approximates
   road length × probability of a stale category divided by action cost. A useful
   refinement, if observations support it, is expected reduction in monitoring loss
   after accounting for successful useful return and response delay, per marginal
   cost. High uncertainty near probability 0.5 is not automatically more valuable
   than a probability 0.95 that the cache is wrong. Avoid adding estimated factors
   without enough data to validate them.

4. **Prevent adaptive collection from hiding its own mistakes.** Collect a common
   reference schedule independently of evaluated policies, then replay each policy
   using only its selected observations. Retain budgeted sentinels/exploration in
   live operation. Keep safeguards equal across comparisons or ablate them: our
   learned policy’s sentinel and age override are part of its algorithm, so gains
   cannot automatically be attributed solely to the forest. Skipped observations
   are missing labels, not unchanged traffic.

5. **Choose the reference cadence for the events of interest.** A congestion event
   that appears and disappears between reference snapshots cannot be scored as
   detected or missed from those snapshots alone. Match cadence and sampling
   windows to the intended freshness/detection claim; disclose blind intervals.
   Start with a spatially balanced, feasible subset and label it as subset evidence.

6. **Keep source confidence and three clocks separate.** Record source observation
   time when supplied, collection time and availability time. Distinguish measured,
   historical/fallback, ambiguous and unknown data. Collection success must not
   reset the apparent age of an unchanged old source measurement. Where source
   observation time is unavailable, label the metric collection age.

7. **Retain the small model and earn every extra feature.** Compare fixed polling,
   oldest-first, a simple smoothed age/time/category change-rate baseline and the
   existing regularized forest. A logistic model is a reasonable compact alternative,
   not a requirement to enlarge model search. Compare core, history and weather on
   the same dates and include weather acquisition expense. Rain must improve
   scheduling decisions on held-out data to justify its collection cost.

8. **Respect temporal and spatial dependence.** Train on earlier dates, tune on
   later validation dates, and evaluate once on subsequent dates. Keep cache variants
   of a common target together. Use paired day/block uncertainty estimates for policy
   differences rather than treating thousands of neighboring fragments as independent.
   Check performance by geography, road class, rain and peak/off-peak conditions.
   A few observed days cannot validate all seasons or rare incidents.

9. **Make operating cost complete and auditable.** Reconcile provider charges and
   expose traffic, shared weather, failed attempts, retries, run/compute/transfer
   overhead and any applicable storage costs. Report independent reference collection
   as an experimental expense separately from policy operation. Distinguish credits
   from sustainable unit costs. Keep time, tile, request and dollar units separate.

10. **Use durable jobs and bounded recovery.** Persist provider run IDs before waiting;
    inspect existing jobs after timeouts before starting replacements. Retry eligible
    transient retrieval failures with bounded backoff, deadline and allowance checks.
    Do not blindly retry an uncertain job-start operation that may already be running.
    Pin Actor build/schema where practical, validate response semantics, and monitor
    missing/empty outputs. [Apify’s run interface](https://docs.apify.com/api/v2/actors-runs-post)
    documents asynchronous status, build selection, cost caps and webhooks. These
    controls complement an application ledger; they do not select useful roads.

11. **Choose a cost/quality operating point before the final test.** Plot tested
    allowances against common quality measures. Choose the cheapest tested feasible
    point on validation dates and report its held-out outcome. If none qualifies,
    report infeasibility. There is no uniquely best budget without a quality target,
    and no global-optimality claim from the current greedy heuristic. A fixed-pool
    spatial approximation result would still not guarantee whole-system optimality.

## 6. Recommended position for the course project

Keep the directed graph, optimized source/destination candidates, actual acquisition
footprints, simple refresh classifier, budgeted sentinel and honest unknown map.
For a tile backend, make shared patch costs the quantity used to judge endpoint
selection; for a route backend, judge actual returned routes. Improve evidence and
cost alignment before considering more complex model families.

The immediate priorities are already within the existing project scope: establish
usable source rights and direction semantics; repair/audit the agreed geography;
obtain repeated independent real reference and weather observations; then run the
controlled spatial/timing/feature comparisons with reconciled costs. Current offline
results should remain labeled synthetic throughout.

A result strong enough for an Intro ML report would state the tested geographic
subset and dates, the baseline and model, the observed quality, actual billable
resources, and uncertainty. For example, a future result could report fewer traffic
tile units at comparable freshness on held-out days. The percentage must come from
that experiment. Savings reported for web crawlers or other cities must not be
presented as this project’s savings.
