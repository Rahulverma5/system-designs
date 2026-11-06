# Google Maps ETA & Routing — ML System Design Interview Script

> **Prompt:** *"Design the ETA prediction and routing for a navigation app like Google Maps."*
> **Round style: Google ML System Design.** Graded on the end-to-end system: streaming location data → features → model → routing under latency → re-checking during navigation → evaluation and rollout. Medium depth.
> For depth: [README.md](README.md) · diagrams: [offline](offline.svg) · [online](online.svg) · [deployment](deployment.svg).

## 0. Game plan
| Block | Min | What to land |
|---|---|---|
| Clarify + scale | 7 | ~12k avg / ~40k peak QPS + re-checks; ~150 ms; ~10⁸ segments |
| Formulation + data | 8 | regression of travel time per supersegment; labels from traces; map matching; privacy |
| Architecture + model | 15 | traffic pipeline → graph model → routing engine → ranking → navigation loop |
| Evaluation | 7 | % error, bad-ETA share by slice, shadow, A/B |
| Serving + monitoring | 8 | in-memory graph, batching, caching, fallbacks, per-city rollout |

**Opener (30 s):**
> "Three parts. First, a streaming pipeline that map-matches anonymized GPS to roads and aggregates live speeds every few minutes. Second, an ETA model that predicts travel time for supersegments, chains of road segments, using a graph neural network over live, historical and neighboring traffic, plus a historical fallback. Third, a routing engine that searches a preprocessed in-memory graph for candidates, then ranks them on ETA and learned driver preferences. During navigation I re-check every few minutes and re-route if needed."

## 1. Clarify
| Question | Assumed answer |
|---|---|
| Modes? | Driving (others are separate models) |
| Output? | Best route + 2 alternates, ETA, traffic colors |
| Latency? | ~150 ms p99 per request |
| Freshness? | Live speeds within minutes; closures within minutes |
| Privacy? | Aggregated, anonymized traces only |

## 2. Scale
- 1B route requests/day / 86,400 ≈ **12k QPS** (peak ~40k), plus ~1B navigation re-checks/day → roughly double.
- ~10⁸ segments → in-memory graph per regional shard.
- Probes ≈ 10⁵–10⁶ GPS points/s → streaming map matching.

## 3. ML formulation
- **Task:** regression. Predict the traversal time of supersegment *s*, starting at time *t* (the time you'll reach it).
- **Label:** actual traversal time from matched traces.
- **Loss:** robust (Huber-like) because of outliers; possibly predict quantiles for an ETA range.
- **Offline metric:** MAPE and the share of trips with a bad ETA. **Online:** route ETA error at arrival, route acceptance.
- **Routing preference:** learned by inverse RL from chosen routes (a different problem: learn edge costs).

## 4. Data & labels
- Map matching (HMM / Viterbi) to snap GPS to segments; drop stops, parking and jumps.
- Labels are naturally abundant on busy roads and sparse on rural ones → priors and graph smoothing.
- **Splits:** by time (the future), and by city to test generalization.
- **Leakage:** don't use speeds observed *after* the prediction time.
- **Privacy:** aggregation thresholds; trim trip starts and ends.

## 5. Features
- Live speed (last 5–15 min), historical time-of-week profile, static road features, neighboring traffic, incidents, calendar / weather.
- **Storage:** live speeds in Bigtable (minutes), historical profiles in the feature store (daily), static features with the graph snapshot.

## 6. Model
| Version | Model | Why |
|---|---|---|
| Baseline | historical profile blended with live speed | cheap, strong, permanent fallback |
| v1 | GBDT per segment on live + historical + static features | better than the blend |
| v2 | graph neural network over each supersegment's road graph | uses neighboring congestion |
| v3 | multi-horizon outputs + uncertainty | ETA for when you'll arrive; ranges |

## 7. Architecture
```
probes → Pub/Sub → Dataflow (map matching, aggregation, privacy) → Bigtable live speeds + BigQuery history
request → context → routing engine (in-memory, preprocessed) → candidates → constraints
        → split into supersegments → batched ETA model → route ETA → rank (ETA + preferences) → response
navigation session → re-check every few min → re-route → log actual arrival → labels
```

## 8. Evaluation
- Offline: MAPE, bad-ETA share by city, road class, time and trip length; error vs the baseline.
- Shadow mode, then A/B (ETA error at arrival, acceptance, re-route rate), city-by-city.

## 9. Production
- In-memory graph sharded by region; batched model calls; cache supersegment ETAs for a minute.
- Fallbacks: model → historical + live; no live data → historical; graph stale → last snapshot.
- Watch the herding feedback loop: don't send everyone to the same detour.

## 10. Monitoring
- ETA error per city (daily), live-speed freshness and coverage, fallback rate, p99, map-matching success.
- Retrain triggers: error drift per city, seasonal shifts, new road networks.

## Drill follow-ups
| Probe | Short answer |
|---|---|
| Why supersegments? | Shared traffic → stable units; fewer predictions per route. |
| Rural roads with no data? | Historical and road-class priors; the graph model borrows from neighbors. |
| A crash just happened. | Incident + live speed in minutes; re-check during navigation; re-route. |
| Routing in ms on 10⁸ segments? | Preprocessed shortcuts (contraction hierarchies), in RAM, sharded by region. |
| Everyone takes the same detour. | Spread alternates, cap re-routes, model induced traffic. |

**Final checklist:** Requirements → Scale → Objective → Data → Features → Model → Architecture → Evaluation → Serving → Monitoring.
