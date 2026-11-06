# Google Maps ETA & Routing — System Design

> Given an origin and destination, return the best routes and an accurate arrival time, using live traffic, and keep updating them during navigation.
> **Depth:** medium. General mechanisms with a few headline public facts:
> - Google's *Maps 101* post: ETAs accurate for 97%+ of trips.
> - DeepMind's graph-network ETA model (CIKM 2021): 40%+ fewer bad ETAs in cities like Sydney.
> - Google's route-preference paper (inverse RL, 2024): +16–24% route quality.
>
> Everything else is labeled as an assumption.

| Offline: traces, road graph & models | Online: one route request → ETA | Deployment (GCP + AWS) |
|---|---|---|
| ![offline](offline.svg) | ![online](online.svg) | ![deployment](deployment.svg) |

---

## 1. 30-second summary

> "Maps ETA has three parts.
> 1. **A traffic pipeline.** Anonymized location traces are snapped to road segments (map matching) and aggregated into live speeds every few minutes, alongside historical time-of-week speed profiles.
> 2. **An ETA model.** Roads are grouped into **supersegments**, chains of ~20 segments with shared traffic, and a **graph neural network** predicts each one's travel time from live speeds, historical patterns and neighboring roads. A route's ETA is the sum of its supersegments plus turn delays.
> 3. **A routing engine.** Fast shortest-path search on a preprocessed, in-memory road graph generates candidate routes. They're ranked by ETA plus learned driver preferences (inverse RL) and an eco option.
>
> During navigation the ETA is re-checked every few minutes, with re-routing if traffic changes. The hard parts are noisy GPS, privacy, predicting traffic for when you'll *reach* a road, and serving at high QPS."

---

## 2. Requirements

**Functional:**
- Routes for driving (plus other modes): best route + alternates, ETA, traffic colors, incidents.
- Live re-routing during navigation.
- Respect user preferences (avoid tolls, highways) and constraints (closures, vehicle type).
- An API for businesses (delivery, ride-hailing).

**Non-functional:**
| Property | Target (illustrative) |
|---|---|
| Latency | ~150 ms p99 per route request |
| Freshness | Live speeds within a few minutes; closures within minutes |
| Accuracy | Small share of "bad" ETAs (e.g. off by more than x%) across cities |
| Privacy | Only aggregated, anonymized location data; no individual traces in features |
| Availability | Fall back to historical-speed ETAs if live data or the model fails |

---

## 3. Scale & back-of-envelope

*Assumptions.*

| Quantity | Estimate | Implication |
|---|---|---|
| Users | ~1B+ monthly; ~100M+ navigation sessions/day | — |
| Route requests | ~1B/day → ~12k QPS average, ~40k peak (plus re-checks) | Stateless routing servers scaled per region |
| Re-checks | 100M sessions × 20-minute trips × 1 re-check / 2 min ≈ 1B/day | Doubles the load → cache supersegment ETAs |
| Road graph | ~10⁸ segments | Fits in RAM per region shard (tens of GB) → in-memory graph search |
| Supersegments | 1M+ (Google's public number) | One model call per supersegment on a route, batched |
| Probes | ~100M devices × 1 point / few sec | ~10⁵–10⁶ points/s → streaming map matching |

**Takeaway:** graph search must be in-memory and preprocessed; ETA predictions are cheap per call but very frequent, so batch and cache them.

---

## 4. Offline components

**Data sources**
- Anonymized, aggregated location traces from users who opted in.
- The road graph: segments, lanes, limits, turn restrictions, from authoritative data, imagery and edits.
- Historical traffic per segment by time of week.
- Incidents (users + official feeds) and context (holidays, weather, events).
- Completed trips (ground truth).

**Map matching & labels**
- **Map matching** snaps noisy GPS to the most likely road path (an HMM / Viterbi over candidate segments).
- Matched traces are **aggregated into speeds** per segment every few minutes.
- **Supersegments** group ~20 adjacent segments (50–100 m each) with shared traffic into one prediction unit.
- **Label** = actual traversal time.
- **Cleaning:** drop stops, parking and GPS jumps.
- **Privacy:** aggregate across many users, trim trip starts and ends.

**Features**
- Live speeds (last few minutes) and historical time-of-week profiles.
- Static road features: length, lanes, class, limits, lights.
- **Graph neighborhood:** traffic upstream and downstream.
- Incidents and context.

**ETA models**
- **Baseline:** blend historical and live speed. Strong and cheap; it stays as the fallback.
- **Graph neural network** over each supersegment's road graph: message passing lets congestion on connected roads inform the prediction.
- Predict for the **time you'll reach** each supersegment, not just now.
- Robust losses (outliers are common) and stable training (adaptive learning-rate schedules); regular retrains.
- Route ETA = Σ supersegment times + turn / junction delays.

**Routing models**
- **Candidate generation:** shortest-path search on a preprocessed graph (e.g. contraction hierarchies), with live, time-dependent edge weights.
- **Learned preferences:** inverse RL learns which routes drivers actually prefer from real trips; Google reports +16–24% route quality.
- Eco-friendly routes as a second objective; constraints (closures, tolls, vehicle); road-quality preferences.

**Eval & release**
- Absolute % error and the share of "bad ETAs", sliced by city, road class, time and trip length.
- Live A/B tests (ETA accuracy, route acceptance, re-route rate).
- Shadow mode; city-by-city rollout with fast rollback.

---

## 5. Online components (one request)

| Step | What | Why |
|---|---|---|
| 1. Edge | DNS → global LB → Cloud Armor → API gateway (keys and quotas for the Routes API) | Nearest region; abuse protection |
| 2. Context (~10 ms) | Geocoded points, mode, departure time, preferences, vehicle, live traffic snapshot | Defines the routing problem |
| 3. Candidate routes (~50 ms) | Fastest path + alternates + preference-cost + eco + constraint-aware, time-dependent | Several good options to compare |
| 4. Constraints | Closures, turn restrictions, vehicle limits, preferences, access | Only valid routes |
| 5. Supersegment ETA (~40 ms) | Split routes into supersegments; batched graph-net predictions; fallback to historical + live | Accurate times per piece |
| 6. Route ETA | Σ supersegment times + turn / junction delays; uncertainty range | Whole-route arrival time |
| 7. Rank routes | ETA + learned preferences + simplicity + eco; distinct alternates | Best route ≠ just fastest |
| 8. Response | Best + alternates, arrival time, traffic colors, incidents, turn-by-turn steps | What the user sees |
| 9. Navigation session | Re-check ETA every few minutes, re-route if a better route appears, off-route recompute; log actual arrival | Keeps the ETA honest; produces labels |

**Fallbacks:**
- Model down → historical + live speed blend.
- No live data → historical profile.
- Graph stale → last snapshot.
- Overload → fewer alternates.

---

## 6. Deployment (cloud view)

- **Edge:** Cloud DNS, Global LB, Cloud Armor, **API gateway** (Apigee: keys, quotas, billing for the Routes API), Cloud CDN (map tiles).
- **Serving (GKE, multi-region):**
  - Directions frontend → route candidate service → ETA service → ranking; navigation-session service; trip logger.
  - **Routing engine** on memory-optimized machines holding the preprocessed graph.
  - **ETA model serving** (CPU or TPU, batched).
  - Preference and eco models precomputed as edge costs.
  - **Stores:** Spanner (authoritative map data), Bigtable (live speeds, incidents), Memorystore (sessions, hot ETAs), Cloud Storage (graph snapshots, models), feature store (historical profiles).
- **Probes & live traffic:** Pub/Sub → Dataflow (map matching, speed aggregation, privacy thresholds) → Bigtable (minutes) + BigQuery (history); incident ingestion.
- **Map data plane:** sources and edits, imagery extraction, road-graph builder, closures stream, supersegment builder, graph preprocessing → publish snapshot.
- **Training:** TPU training of ETA models, batch inverse-RL preference learning, Model Registry, CI/CD, Vertex AI Pipelines with city-by-city rollout.
- **Ops:** ETA error per city, live-speed freshness, p99; location privacy; multi-region with a historical-ETA fallback.

| GCP | AWS |
|---|---|
| Apigee (API gateway) | API Gateway |
| GKE / Compute Engine (memory-optimized) | EKS / EC2 memory-optimized |
| Spanner / Bigtable / Memorystore | Aurora / DynamoDB / ElastiCache |
| Pub/Sub / Dataflow / BigQuery | Kinesis or MSK / Managed Flink / Redshift or Athena |
| TPU / Vertex AI | Trainium or GPU / SageMaker |
| Cloud CDN | CloudFront |

---

## 7. Key design decisions & trade-offs

| Decision | Choice | Why | Cost |
|---|---|---|---|
| Prediction unit | **Supersegments** (~20 segments) | Captures shared traffic; fewer, more stable predictions | Building and maintaining segment groupings |
| Model | **Graph neural network** | Congestion propagates along connected roads | More complex than per-segment regression; needs training stability |
| Fallback | **Historical + live blend** always available | Robustness when data or the model fails | Lower accuracy during the fallback |
| Routing | **Preprocessed in-memory graph search** | ms-level search on ~10⁸ segments | Re-preprocessing on graph changes; RAM cost |
| Route choice | **ETA + learned preferences** | Drivers don't always want the fastest route | Harder to explain; needs offline IRL training |
| Time dependence | **Predict for arrival time at each segment** | Traffic changes during the trip | Multi-horizon prediction is harder |
| Privacy | **Aggregate-only features** | User trust and regulation | Less signal on low-traffic roads |

---

## 8. Failure modes & mitigations

| Failure | Mitigation |
|---|---|
| Sparse data on rural roads | Historical profiles, road-class priors, neighbor information via the graph model |
| Sudden incidents | Fast incident ingestion, re-check during navigation, re-routing |
| GPS noise / wrong matching | HMM map matching, outlier filtering |
| Feedback loop: everyone re-routed onto the same side street | Spread alternates, model the induced traffic, cap re-routing |
| Model regression in one city | Per-city evaluation, shadow mode, city-by-city rollout, fast rollback |
| Stale road graph | Closures stream in minutes; regular graph rebuilds |
| Privacy risk | Aggregation thresholds, trip-end trimming, retention limits |

---

## 9. Metrics

- **ETA:** mean absolute % error, share of bad ETAs (off by more than x%), error at arrival vs at start.
- **Routing:** route acceptance, re-route rate, actual vs predicted travel time, user reports.
- **Data:** live-speed coverage and freshness, map-matching success rate.
- **System:** p99 latency, cache hit rate, fallback rate.

---

## 10. Likely interview questions

1. **Design ETA prediction for Maps.** Map matching → speeds → supersegments → graph model → route sum; fallback; per-city eval.
2. **Why a graph neural network?** Traffic on connected roads affects each other; message passing uses that.
3. **How do you handle a crash that just happened?** Incident ingestion + live speeds in minutes + re-check during navigation.
4. **How do you route at scale in ms?** Preprocessed in-memory graph (shortcuts), sharded by region, time-dependent weights.
5. **How do you protect privacy?** Aggregate-only features, anonymization, trip-end trimming, thresholds.
6. **How do you evaluate?** % error and bad-ETA share by slice, shadow mode, A/B on accuracy and acceptance.
7. **Fastest route vs preferred route?** Learn preferences from real trips (inverse RL) and rank on ETA + preference.

---

## 11. References

- Google Maps 101: How AI helps predict traffic and determine routes — https://blog.google/products/maps/google-maps-101-how-ai-helps-predict-traffic-and-determine-routes/
- DeepMind: Traffic prediction with advanced Graph Neural Networks — https://deepmind.google/discover/blog/traffic-prediction-with-advanced-graph-neural-networks/
- Derrow-Pinion et al., *ETA Prediction with Graph Neural Networks in Google Maps* (CIKM 2021) — https://arxiv.org/abs/2108.11482
- Barnes et al., *Massively Scalable Inverse Reinforcement Learning in Google Maps* (2024) — https://arxiv.org/abs/2305.11290
