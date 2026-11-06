# Google Maps ETA & Routing — Interview Cheatsheet

> Use **in the room**. [ml-interview.md](ml-interview.md) is for revision; [README.md](README.md) for depth. Round: Google ML System Design.
> Ties to your own work: GPS/IMU fusion and map matching at Netradyne. Use it as your story.

## Part A — One-page spoken version

| Min | Do | Checkpoint question |
|---|---|---|
| 0–5 | Clarify: driving, ETA + routes, freshness, privacy | "Should I focus on ETA prediction, routing, or both?" |
| 5–8 | Scale | "Does ~1B route requests a day sound right?" |
| 8–12 | Formulation: supersegment travel-time regression | — |
| 12–20 | **Draw pipeline + request path + navigation loop** | "Deep dive on the data pipeline or on the model?" |
| 20–35 | **Deep dives** | — |
| 35–45 | Evaluation, serving, monitoring | "Anything to revisit?" |

**Must-say lines**
- "The ground truth comes from anonymized GPS traces, after map matching snaps them to roads and they're aggregated. Only aggregates are used, for privacy."
- "I predict per supersegment, a chain of ~20 road segments with shared traffic. A route's ETA is the sum plus turn delays."
- "A graph model uses traffic on connected roads. A historical + live blend is always available as a fallback."
- "Predict for the time I'll *reach* each road, not the current time."
- "Routing searches a preprocessed in-memory graph, then ranks routes on ETA plus learned driver preferences."
- "During navigation I re-check every few minutes and re-route. Actual arrival times become labels."

**Draw this**
```
GPS probes → stream → map matching → live speeds (minutes) + history
request → routing engine (in-memory) → candidates → constraints → supersegments → batched ETA model → rank → response
navigation: re-check / re-route → actual arrival → labels → retrain → per-city rollout
```

**Numbers card**
| Number | Derivation |
|---|---|
| 12k QPS | 1B requests / 86,400 |
| ~1B re-checks/day | 100M sessions × ~10 re-checks |
| ~10⁸ segments | road network → tens of GB in RAM per shard |
| 150 ms | 10 context + 50 routes + 5 constraints + 40 ETA + 10 rank + ~35 network |

**Generic version:** "ETA for a delivery / ride-hailing app". Same pipeline; add pickup / drop-off dwell times.

## Part B — Deep-dive drills

### Deep dive 1: from GPS traces to labels (map matching + aggregation)
**Derive:**
1. **HMM map matching:** hidden state = road segment; observation = GPS point.
   - Emission ∝ exp(−d²/2σ²), where d is the distance from the point to the segment.
   - Transition ∝ exp(−|route distance − straight-line distance| / β).
   - **Viterbi** finds the most likely segment sequence.
2. **Speeds:** for each segment and time bucket, aggregate the traversal times of matched traces. Use a robust statistic (median), and require a minimum number of distinct users (privacy threshold).
3. **Labels:** a supersegment's traversal time = the time between entering and leaving it, for each trip.
4. **Cleaning:** drop stops (parking, deliveries), GPS jumps, non-car speeds.
5. **Sparse roads:** fall back to the historical profile → road-class prior.

| Level | Probe | Answer |
|---|---|---|
| 1 | Why not use GPS speed directly? | Noisy and ambiguous across parallel roads; map matching resolves that. |
| 2 | A highway and its parallel service road? | Transition probabilities favour connected, plausible paths; heading helps. |
| 3 | How does privacy limit you? | Min-user thresholds hide low-traffic roads → priors + the graph model fill the gaps. |

**60-second answer:** "I snap GPS to roads with an HMM. Emissions come from distance to the segment, transitions from route-plausibility, and Viterbi finds the path. Then I aggregate traversal times per segment per few minutes with a robust median and minimum-user thresholds. Labels are supersegment traversal times. Low-data roads fall back to historical and road-class priors."

### Deep dive 2: the ETA model and serving
**Derive:**
1. **Unit:** a supersegment (~20 segments). Inputs per segment: live speed, historical profile, static features. The graph edges are road connections.
2. **Graph neural network:** each segment's embedding is updated from its neighbors for k rounds (message passing), so congestion downstream affects upstream predictions. Then a readout → supersegment travel time.
3. **Loss:** Huber, robust to outliers. Optionally quantiles for an ETA range.
4. **Time dependence:** the input is the predicted *arrival time* at that supersegment. Iterate along the route: t₀ → predict s₁ → t₁ = t₀ + T₁ → predict s₂ at t₁ → …
5. **Route ETA** = Σ Tᵢ + turn / junction delays.
6. **Serving:** batch all supersegments of all candidate routes in one call; cache per (supersegment, time bucket) for ~1 minute; fall back to historical + live.
7. **Evaluation:** MAPE + bad-ETA share by city / road class / time; shadow; city-by-city rollout.

| Level | Probe | Answer |
|---|---|---|
| 1 | Why not just historical speed? | It misses today's incidents and events. Live + model fix that. |
| 2 | Why a graph model over per-segment GBDT? | Congestion propagates along roads; neighbors carry signal. |
| 3 | The model is great in Sydney, bad in a new city. | Per-city evaluation, fine-tune or fall back per city, roll out city by city. |

**60-second answer:** "I predict per supersegment with a graph model over live, historical and static features, so neighboring congestion informs each prediction. Each supersegment is evaluated at the time I'll reach it, chained along the route. All supersegments are batched in one call, cached briefly, with a historical-blend fallback. I evaluate per city and roll out city by city."

**Fundamentals they may pivot to:** HMM / Viterbi · Huber vs MSE · MAPE pitfalls · Dijkstra / A* / contraction hierarchies · GNN message passing · time-series leakage.
