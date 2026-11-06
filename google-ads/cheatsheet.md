# Google Search Ads — Interview Cheatsheet

> Use this **in the room**; [ml-interview.md](ml-interview.md) is for revision and [README.md](README.md) for depth.
> Round: **Google ML System Design** (45 min). Goal: framing → diagram by ~min 15 → two deep dives you steer toward.

---

## Part A — One-page spoken version

### Minute plan
| Min | Do | Checkpoint question to the interviewer |
|---|---|---|
| 0–5 | Clarify scope, latency, correctness | "Should I cover bidding and the auction, or focus on CTR prediction and serving?" |
| 5–8 | Scale numbers (derive aloud) | "Do these numbers match what you have in mind?" |
| 8–12 | Formulation + labels | "I'd like to go deeper on calibration later. OK?" |
| 12–20 | **Draw the 3 loops** | "Which loop do you want me to zoom into?" |
| 20–35 | **Deep dive 1 + 2** (below) | "Want more math here, or move to evaluation?" |
| 35–42 | Evaluation + rollout + monitoring | — |
| 42–45 | Trade-offs, what's next | "Anything you'd like me to revisit?" |

### Must-say lines (one line each, in your own words)
**Clarify**
- "Ads run in parallel with organic search, so they must never slow it down. I'll budget ~60 ms p99 and fail open to *no ads*."
- "Money is involved, so billing must be exactly-once and invalid clicks must never be charged."

**Scale**
- "~10B queries a day is ~115k QPS on average, ~250k at peak. Scoring ~1k candidates each means ~100M+ predictions per second, so batching on accelerators and a small distilled model are mandatory."

**Formulation**
- "The core model predicts P(click | query, ad, slot, context) with log loss. The output has to be a **calibrated probability**, because the auction multiplies it by the bid."
- "A conversion model feeds auto-bidding: bid ≈ target CPA × P(conversion). Its labels arrive days later."

**Data**
- "Every impression logs the served prediction, slot, price, model version and features. Clicks are joined to impressions **exactly once**, and that same join feeds billing and training."
- "Negatives are downsampled and re-weighted, so calibration survives."

**Architecture (draw this)**
```
QUERY:   GFE → mixer → retrieve (keywords · semantic ANN) ~10k → eligibility (targeting · budget · policy) ~1k
         → batched TPU predict → bidding → Ad Rank auction → creatives → response + impression log
EVENTS:  click server → Pub/Sub → exactly-once join → invalid-traffic filter → budget counters → ledger + labels
TRAIN:   stream → continuous training (warm start) → gates → auction simulation → canary → serving
```

**Model**
- "Start with logistic regression with FTRL on hashed crosses, then move to a DNN with embeddings, crosses and attention over query/ad text. Distill a big teacher into the serving model. Train **continuously**, because CTR drifts by the hour."

**Evaluation**
- "Log loss and **calibration per slice**, then **auction simulation** on replayed logs, because a score change moves everyone's price. Then A/B, plus months-long holdbacks to catch ad blindness."

**Serving / monitoring**
- "Each stage has its own deadline. Fallback to a lite model, then organic only. Shadow → canary with calibration and churn gates → auto-rollback. Calibration bias is checked per slice every hour."

### Numbers card (know how each is derived)
| Number | Derivation |
|---|---|
| 115k QPS | 10B / 86,400 |
| ~250k peak | ~2–3× average |
| 100M+ predictions/s | 115k × ~1k candidates |
| ~20 TB/day logs | 10B × ~2 KB |
| ~7k clicks/s | ~2% of ~30B impressions/day ÷ 86,400 |
| 60 ms | 5 query understanding + 10 retrieval + 3 eligibility + 15 predict + 8 bid/auction/creative + ~19 slack |

### Generic version (if the prompt is "design ad click prediction" with no product named)
Say the same funnel without Google names: "keyword + semantic retrieval", "a stream joiner", "a strongly consistent campaign DB", "accelerator-backed model servers". Bring up public work only as support: "Google's ad-click papers describe online learning with FTRL."

---

## Part B — Deep-dive drills

### Deep dive 1: pCTR calibration and training

**Why they go here:** it's the most important correctness property of the whole system.

**Derive at the whiteboard:**
1. Expected revenue for an ad ≈ bid × pCTR. If pCTR is 10% high for one advertiser, that advertiser wins too often and is mispriced. **AUC is blind to this**, because AUC only measures ordering.
2. Calibration bias = Σ p̂ / Σ y − 1, computed per slice (advertiser, query class, device, slot).
3. **Negative downsampling correction:** if negatives are kept at rate *w* and the model trained on that sample predicts *q*, then
   $$p = \frac{q}{q + (1-q)/w}$$
   Alternatively, weight each kept negative by 1/*w* during training.
4. **Position:** model the click as P(click) ≈ P(seen | slot) × P(click | seen, ad). This gives slot-independent quality that the auction can compare across positions.
5. **Fixes for miscalibration:** isotonic regression or Platt scaling on a fresh holdout, or a per-slice calibration layer; also monitor drift.

**Escalating probes:**
| Level | Probe | Answer |
|---|---|---|
| 1 | Why log loss and not accuracy? | It's a proper scoring rule: it rewards correct probabilities, not just correct ordering. |
| 2 | Calibrated overall but biased per advertiser. Why? | Slice drift, sparse slices, or sampling differences. Fix with a per-slice correction plus hierarchical shrinkage. |
| 2 | The data drifts hourly. How do you train? | Continuous training with warm starts and progressive validation (score each example before training on it). |
| 3 | A retrain changes predictions 5% per ad with the same data. Why does it matter, and how do you fix it? | Advertisers see unstable prices and A/B tests get noisy. Use smooth activations (SmeLU), ensembles and warm starts, and track churn. |
| 3 | The calibration layer fixes slices but hurts log loss on the head. | Shrink the slice correction toward the global one, in proportion to slice size. |

**Traps:**
- Saying "maximize AUC".
- Forgetting the downsampling correction.
- Recomputing features at training time instead of using the served ones (skew).

**60-second answer:** "The price depends on the absolute probability, so I optimize log loss and gate every release on per-slice calibration. Training data is downsampled, so I re-weight or apply the closed-form correction. Position is a separate factor so quality is comparable across slots. Training is continuous because of drift, and I watch churn so advertisers see stable predictions."

### Deep dive 2: exactly-once join, budgets and billing

**Why they go here:** it's the system-design core. Distributed correctness with money on the line.

**Derive at the whiteboard:**
1. The impression ID is embedded in the click URL (the click ID), so every click carries its impression ID.
2. The joiner looks up the impression (stored in a low-latency store with a TTL equal to the max click delay) and emits the joined event.
3. **Exactly-once = at-least-once retries + idempotent dedup.** Keep a replicated registry of already-joined click IDs, written with a consensus or transaction (Google's Photon uses a Paxos-backed ID registry), so two datacenters can't both join the same click.
4. **Late or missing impressions:** retry with backoff; after the wait window, send the click to a dead-letter path for repair.
5. **Budgets:** per-campaign spend counters in memory (sharded). Each region gets a **leased slice** of the remaining budget to spend locally, reconciled asynchronously against the ledger. Overspend is bounded by the lease size.
6. **Ledger:** append-only, keyed by click ID, in a strongly consistent DB (Spanner / F1). Invoices are computed from the ledger, never from counters.
7. **Invalid traffic:** filtered before the ledger (real time), plus offline detection that issues refunds and removes the training labels.

**Escalating probes:**
| Level | Probe | Answer |
|---|---|---|
| 1 | Why not just batch-join nightly? | Budgets, fraud detection and model freshness need seconds to minutes. |
| 2 | A datacenter dies mid-join. | Another one replays from the durable log; the ID registry prevents double-joining. |
| 2 | A campaign is at 99% of its budget with 5k clicks/s across regions. | Leases shrink as remaining budget falls; serving throttles via pacing; reconcile frequently. |
| 3 | What consistency do counters need vs the ledger? | Counters: eventual, with bounded error. Ledger: strong and idempotent. |
| 3 | How do you prove billing correctness? | Reconcile impressions ↔ clicks ↔ ledger daily; alert on unjoined clicks and on ledger-vs-counter divergence. |

**Traps:**
- "Use Kafka exactly-once" with no dedup or idempotency story across regions.
- Billing from counters.
- Forgetting refunds.

**60-second answer:** "Clicks carry the impression ID. A stream joiner looks up the impression and writes the joined event idempotently. A consensus-backed registry of joined click IDs makes it exactly-once across datacenters. Budgets use fast regional counters with leased spend, reconciled to a strongly consistent, append-only ledger. Invoices come only from the ledger, and invalid clicks are filtered before it, with refunds later."

### Fundamentals they may pivot to
Bias vs variance · why log loss is proper · how FTRL encourages sparsity · GSP vs VCG pricing · the delayed-feedback bias in conversion rate · how ANN (product quantization) trades recall for speed.
