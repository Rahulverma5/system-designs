# YouTube Recommendations — Interview Cheatsheet

> Use this **in the room**; [ml-interview.md](ml-interview.md) is for revision and [README.md](README.md) for depth.
> Round: **Google ML System Design** (45 min). Goal: framing → funnel diagram by ~min 15 → two deep dives you steer toward.

---

## Part A — One-page spoken version

### Minute plan
| Min | Do | Checkpoint question to the interviewer |
|---|---|---|
| 0–5 | Clarify surface, objective, constraints | "Home feed, logged-in, optimizing long-term satisfaction rather than clicks. Agree?" |
| 5–8 | Scale numbers (derive aloud) | "Is ~1B daily users the right ballpark?" |
| 8–12 | Formulation: funnel + objectives | "I'll come back to how I pick the objective. OK?" |
| 12–20 | **Draw the funnel + 3 loops** | "Retrieval or ranking first for the deep dive?" |
| 20–35 | **Deep dive 1 + 2** (below) | "More math, or move to serving?" |
| 35–42 | Evaluation + serving + monitoring | — |
| 42–45 | Trade-offs, next steps | "Anything to revisit?" |

### Must-say lines
**Clarify**
- "Home feed for logged-in users. The output is ~25 videos within ~150 ms p99. New uploads must be recommendable within hours, and a 'Not interested' click should change the feed within seconds."
- "The objective is long-term satisfaction, not CTR. CTR rewards clickbait."

**Scale**
- "~1B DAU × ~20 requests ≈ 230k QPS, ~600k at peak. The corpus is billions of videos, so we can never score everything. Scoring ~500 per request at peak is ~250M scorings per second, which is why there's a cheap pre-ranker in front of the heavy one."

**Formulation**
- "It's a funnel. Retrieval (recall) picks ~10k from several sources, filters cut to ~2k, a pre-ranker to ~500, a multi-task ranker scores those, a value model combines the scores, and a re-ranker builds the final page."
- "The ranker predicts click, watch time, like, dislike, share and satisfaction. The value model weights them. The weights are tuned with long-term A/B tests, not learned end to end, because the long-term outcome is too delayed to train on."

**Data**
- "Log impressions with position and the served scores. Label watches with satisfaction weighting. Surveys are sparse, so a satisfaction model imputes a score for every watch."
- "Two biases: popular videos are over-sampled as in-batch negatives (fix with logQ correction), and top positions get clicks regardless of quality (fix with a position tower used only in training)."

**Architecture (draw this)**
```
REQUEST: LB → orchestrator → features (wide-column store) → retrieval [two-tower ANN · generative (semantic IDs)
         · subscriptions · fresh · trending] ~10k → filters ~2k → pre-rank ~500 → MMoE (TPU) → value → re-rank → ~25
STREAM:  events → pub/sub → stream processor → feature store (seconds)
TRAIN:   logs → label joins → continuous training → eval → canary → serving
```

**Model**
- "Baseline: popular + co-watch. Then a two-tower retriever plus a ranker. Then a multi-task MMoE with a value model. Then content-based semantic IDs for cold start, plus a generative retriever. An LLM is costly, so precompute it for head videos."

**Evaluation**
- "Recall@K per source; AUC, normalized entropy and calibration per head; slices for new users and new videos. Online: valued watch time and survey satisfaction, with weeks-long holdbacks for retention."

**Serving / monitoring**
- "Per-source deadlines and hedged calls. If the ranker times out, serve the pre-ranker order. Batched TPU inference, multi-region, canary with auto-rollback on guardrails like dislikes and latency."

### Numbers card
| Number | Derivation |
|---|---|
| 230k QPS | 1B × 20 / 86,400 |
| ~600k peak | ~2.5× |
| 250M scorings/s | 500 × 500k |
| ~120 TB/day impressions | 20B requests × 30 items × 200 B |
| ~50 TB watch history | 1B users × 1,000 events × 50 B |
| ~0.5 TB embeddings | 1B × 256 dims × 2 B |
| 150 ms | 15 features + 40 retrieval + 5 filter + 10 pre-rank + 40 rank + 10 re-rank + 30 network |

### Generic version (e.g. "recommendations for a short-video app")
Same funnel. Swap "valued watch time" for completion + skip + replay signals, and swap the generative retriever for a "content-embedding retriever for new uploads". Mention YouTube's work only as support.

---

## Part B — Deep-dive drills

### Deep dive 1: retrieval and cold start

**Why they go here:** candidate generation at billion scale, plus "how does a new video get shown?".

**Derive at the whiteboard:**
1. **Two-tower:** score s(u,v) = ⟨f(u), g(v)⟩. Train with in-batch softmax:
   $$\mathcal{L} = -\log \frac{e^{s(u,v^+)}}{\sum_{v\in B} e^{s(u,v)}}$$
2. **Sampling bias:** popular videos appear in batches more often, so they're over-penalized as negatives. Correct each logit with s' = s − log Q(v), where Q(v) is the video's in-batch probability, estimated by streaming frequency counts.
3. **Serving:** precompute g(v) for all videos into a sharded ANN index (product quantization, as in ScaNN). Compute f(u) per request and take the top-K.
4. **Cold start:** a new video has no interactions, so g(v) must come from **content**: title, transcript, frames, audio → a content embedding.
   - **Semantic IDs:** residual-quantize the content embedding into hierarchical tokens. Similar videos share prefixes, so a new video borrows learned parameters.
   - **Path to "recommendable within an hour":** upload → embed + tokenize → ANN upsert → fresh-content retrieval source + exploration slots → early signals → normal sources.
5. **Generative retrieval:** an LLM generates the next semantic IDs from the user's history. It's strong on the tail and on cold start, but costly, so precompute recs for head seed videos daily.

**Escalating probes:**
| Level | Probe | Answer |
|---|---|---|
| 1 | Why two-tower and not a cross model for retrieval? | Towers factorize, so video embeddings are precomputed and ANN works. Cross models can't be indexed. |
| 2 | Why does logQ correction work? | The in-batch softmax approximates the full softmax with a biased sampler. Subtracting log Q gives the importance-sampling correction. |
| 2 | Recall is low for niche interests. | Mixed negatives (in-batch + uniform), multiple interest embeddings per user, more retrieval sources. |
| 3 | Semantic-ID collisions? | Add a disambiguation token or look up the full ID; collisions mainly affect the finest level. |
| 3 | How do you know a retrieval source is worth its cost? | Its marginal recall@K on watched items not covered by the other sources, and an ablation A/B. |

**Traps:**
- A single retrieval source.
- Proposing a content model without saying how new videos reach users (exploration).
- Forgetting the ANN index-update path.

**60-second answer:** "Retrieval is a two-tower model with in-batch softmax and logQ correction, served through ANN over precomputed video embeddings. For cold start, the video side is built from content, and semantic IDs let a new video share parameters with similar ones. A new upload is embedded and indexed at upload time, gets exploration traffic from a fresh-content source, and graduates once it has signal. The generative retriever adds tail coverage, precomputed for head seed videos."

### Deep dive 2: the objective and the value model

**Why they go here:** "what do you optimize?" is the product judgment question.

**Derive at the whiteboard:**
1. **CTR → clickbait. Raw watch time → long, low-value content.** So target *valued* watch time: watch time weighted by predicted satisfaction (survey-based).
2. **Expected watch time via weighted logistic regression:** weight positives by watch time *T*. The learned odds = Σ Tᵢ / (N − k), which approximates E[T](1 + P) ≈ E[T] when the click probability *P* is small (Covington 2016).
3. **MMoE:** y_k = h_k(Σᵢ g_k(x)ᵢ fᵢ(x)), with shared experts fᵢ and per-task softmax gates g_k. This reduces negative transfer between click and satisfaction tasks.
4. **Position tower:** a shallow tower over position and device whose output is added to the logit at training time and dropped at serving.
5. **Value model:** V = Σ wᵢ p̂ᵢ, with negative weights on dislike and dismiss. Tune w with long-term A/B tests and surrogate metrics that predict retention.
6. **Negative feedback:** a not-to-recommend loss, plus a serving-time filter, so "Not interested" takes effect immediately.

**Escalating probes:**
| Level | Probe | Answer |
|---|---|---|
| 1 | Why not just optimize watch time? | It rewards long, low-value videos; weight by satisfaction and penalize negatives. |
| 2 | Surveys are biased: who answers? | Model response propensity, re-weight, and calibrate the satisfaction model on held-out surveys. |
| 2 | Why not learn the value weights end to end? | The long-term target is delayed and noisy. A/B tests on retention set them, with surrogates for faster iteration. |
| 3 | Shared-bottom vs MMoE vs separate models? | Shared-bottom suffers negative transfer; separate models cost more and lose shared signal; MMoE gates trade off. |
| 3 | How do you know the feed is responsive? | Simulate "Not interested" and measure the score change for similar items; track it online. |

**Traps:**
- Saying "maximize engagement" with no satisfaction story.
- Calibration ignored in the value model (heads must be calibrated to be summed).

**60-second answer:** "Clicks and raw watch time are proxies that can be gamed, so the target is valued watch time: watch time weighted by a satisfaction model trained on sampled surveys. An MMoE ranker predicts each outcome with calibrated heads, a position tower absorbs bias during training, and a value model combines them with weights tuned by long-term A/B tests. Negative feedback has its own loss and an immediate filter."

### Fundamentals they may pivot to
Softmax vs sampled softmax · ANN recall vs latency · calibration · the exploration–exploitation trade-off · off-policy correction (importance weights) · the A/B novelty effect.
