# Amazon Product Recommendations — Interview Cheatsheet

> Use this **in the room**; [ml-interview.md](ml-interview.md) is for revision and [README.md](README.md) for depth.
> Round: **Amazon ML / Science Application** (45–60 min). Goal: customer → metric tree → formulation alternatives → labels and bias → models → off-policy evaluation and A/B. The system is only a sketch. Weave in Leadership Principles.

---

## Part A — One-page spoken version

### Minute plan
| Min | Do | Checkpoint question to the interviewer |
|---|---|---|
| 0–7 | Seed vs feed; what's wrong today; metric tree | "Detail-page 'bought together', or the homepage feed?" |
| 7–12 | Formulation alternatives → choice | "I'll use multiple sources, a multi-task ranker and a bandit for widget order. OK to go into the sources first?" |
| 12–24 | **Item-to-item similarity + complements** (deep dive 1) | "Want the similarity math, or the label design?" |
| 24–34 | Ranker, labels, exposure bias | "Should I derive the loss?" |
| 34–44 | **Off-policy evaluation + A/B** (deep dive 2) | — |
| 44–50 | Sketch, monitoring, next experiments | "Anything to revisit?" |

### Must-say lines
**Customer**
- "Recs have no query. Intent comes from the seed item, the session and the history. Success is **incremental** purchases per visit, site-wide, so I catch cannibalization of search."
- "Never recommend what they just bought, unless it's a consumable that's due."

**Formulation**
- "Substitutes (co-view, 'similar items') and complements (co-buy, 'bought together') are different problems. Complements need type-level reasoning: camera → memory card, not camera → another camera."
- "Homepage: several candidate sources, then a multi-task ranker, a value model, and a contextual bandit that orders the widgets."

**Labels**
- "Purchase attributed to the widget within a window, graded with add-to-cart and click. Only shown items have labels, so I log propensities and explore."

**Model**
- "Baseline: item-to-item CF with lift. Then type-level complements, then two-tower and sequential sources, then a multi-task ranker with IPW, then a Thompson-sampling bandit for widgets. Each step has a stop condition and an ablation."

**Evaluation**
- "Offline: hit rate and NDCG on the next purchase with a temporal split, plus judged complement precision. Then off-policy evaluation (IPS or doubly robust) on logged traffic, then a customer-randomized A/B with a widget-removal arm for incrementality."

**System (sketch only)**
```
detail page: seed → precomputed tables (daily) → stock filter → widget
homepage:   customer + session → 6 sources ~2k → filters → pre-rank ~300 → multi-task ranker
            → value → bandit orders widgets → log (widget, slot, item, propensity)
```

**Leadership Principles to use (one line each)**
- **Customer Obsession:** no "you bought a TV, here are TVs".
- **Dive Deep:** error buckets.
- **Invent and Simplify:** type-first complements.
- **Frugality:** precomputed tables.

### Numbers card
| Number | Derivation | Use |
|---|---|---|
| ~115k QPS | 10B page views / 86,400 | homepage needs live scoring; detail pages use tables |
| ~60 GB | 50M items × 100 neighbors × 12 B | item-to-item table fits a KV store |
| ~35M scorings/s | 300 items × 115k QPS | batched ranker; pre-ranker needed |
| ~16M visits/arm | 16·(σ/μ)²/δ² with σ/μ = 3, δ = 0.3% | the A/B runs ≥ 2 weeks |

### Generic version ("design recommendations for an e-commerce site")
Same flow. Say "co-purchase similarity" instead of Amazon's item-to-item CF and "an A/B platform" instead of Weblab. Cite the 2003 item-to-item paper and P-Companion as public work.

---

## Part B — Deep-dive drills

### Deep dive 1: item-to-item similarity and complements

**Why they go here:** it's the canonical Amazon algorithm, and a strong candidate derives it and fixes its flaws.

**Derive at the whiteboard:**
1. **Counts:** for items A, B, let N_A = buyers of A, N_AB = buyers of both, N = all customers.
2. **Raw co-count fails:** bestsellers co-occur with everything.
3. **Normalize:**
   - **Lift** = P(B | A) / P(B) = N_AB · N / (N_A · N_B).
   - **PMI** = log lift.
   - **Cosine** = N_AB / √(N_A · N_B).
   - Amazon's "differential probability" is the lift idea: A's buyers buy B more than average customers.
4. **Small-count noise:** lift explodes for rare pairs. Shrink, e.g. lift · N_AB / (N_AB + κ), or require a significance test (binomial / χ² vs expected count).
5. **Heavy buyers:** one customer with 5,000 orders creates millions of pairs. Down-weight each customer's contribution, e.g. 1 / log(1 + n_items).
6. **Compute:** for each customer, for each pair of their items, accumulate counts. The cost is Σ_c n_c², so cap n_c. Offline, it depends on purchases, not on the number of customers; serving is a lookup.
7. **Complements vs substitutes:** co-view → substitutes; co-buy → complements. Add a **type-level** step: predict complementary types (camera → card, tripod), then pick the best items per type. That gives precision and diversity.

**Escalating probes:**
| Level | Probe | Answer |
|---|---|---|
| 1 | Why not just count co-purchases? | Popularity dominates → normalize by expected count (lift / PMI / cosine). |
| 2 | Lift is huge for rare pairs. | Shrinkage or significance thresholds; minimum support. |
| 2 | How do you scale to 300M items? | Sparse pair counting per customer with caps; only the head gets CF; the tail uses content / type models. |
| 3 | A phone + gift card is a frequent co-buy. Complement? | No. Use type compatibility and human-judged precision; separate promo-driven co-buys. |
| 3 | A new item has no co-buys. | Content embedding → nearest items' complement types; exploration slots. |

**Traps:**
- Raw counts.
- Ignoring heavy buyers.
- Mixing substitutes into "bought together".

**60-second answer:** "For each item pair I compare how often A's buyers buy B with how often anyone buys B; that's lift, Amazon's differential probability. I shrink it for small counts and down-weight heavy buyers. It's computed offline from purchases and served as a daily lookup table. For 'bought together' I add a type-level complement step, so a camera gets memory cards and tripods, not other cameras."

### Deep dive 2: exposure bias, bandits and off-policy evaluation

**Why they go here:** recs only see feedback on what they showed. A strong candidate knows how to learn from and evaluate on logged data.

**Derive at the whiteboard:**
1. **Logged data:** (x_i, a_i, r_i, π₀(a_i | x_i)): context, shown item or widget, reward, logging propensity.
2. **IPS estimate of a new policy π:** V̂ = (1/n) Σ [π(a_i | x_i) / π₀(a_i | x_i)] · r_i. Unbiased if π₀ > 0 wherever π > 0 (overlap).
3. **Variance:** large weights where π₀ is small → clip weights (bias ↑, variance ↓) or **SNIPS** (divide by Σ w_i).
4. **Doubly robust:** V̂_DR = (1/n) Σ [r̂(x_i, π) + w_i (r_i − r̂(x_i, a_i))]. Unbiased if either the propensities or the reward model are right; lower variance.
5. **Bandit for widgets (Thompson sampling):** keep a posterior per widget (Beta(α, β) for click / purchase, or Bayesian linear for context). Sample θ̃ and show argmax. Update α += r, β += 1 − r. Uncertainty drives exploration, and propensities can be computed by Monte Carlo.
6. **Training with IPW:** weight logged examples by 1/π₀ (clipped) so the ranker learns relevance, not the old policy's choices.

**Escalating probes:**
| Level | Probe | Answer |
|---|---|---|
| 1 | Why can't you just train on clicks? | Only shown items are clickable; the model learns the old policy's bias. |
| 2 | Prove IPS is unbiased. | E_{a~π₀}[π/π₀ · r] = Σ_a π₀ · (π/π₀) · r = E_{a~π}[r]. |
| 2 | Deterministic logging policy? | No overlap → IPS undefined → add exploration (ε or Thompson) to get propensities. |
| 3 | IPS and A/B disagree. | Overlap violations, wrong propensities, reward-definition mismatch, non-stationarity; trust the A/B, then fix the logging. |
| 3 | Thompson sampling vs UCB vs ε-greedy? | TS is good with delayed / batched updates and is easy with Beta posteriors; UCB is deterministic (propensities 0/1); ε-greedy is simple but wastes exploration. |

**Traps:**
- Forgetting the overlap assumption.
- No propensity logging.
- Calling attributed sales "incremental".

**60-second answer:** "Logged data only covers what the old policy showed, so I log propensities and keep some exploration. To evaluate a new policy offline I use inverse propensity scoring, made stable with clipping or self-normalization, or a doubly robust estimator with a reward model. For widget ordering I use Thompson sampling: uncertainty drives exploration and I get propensities for free. The A/B then has a widget-removal arm to measure true incrementality."

### Backup deep dive: buy-again (repurchase timing)
Model time-to-repurchase per (customer, consumable type) with a hazard / survival model: h(t) = P(buy at t | not bought before t). Features: personal past intervals, type median cycle, pack size. Recommend when the hazard peaks. Evaluate with time-dependent AUC / C-index. Treat censoring correctly (customers who haven't repurchased yet).

### Fundamentals they may pivot to
Matrix factorization (ALS) · implicit-feedback weighting · sampled softmax · NDCG / HR · MMR diversity · Beta-Bernoulli posterior · survival analysis basics · CUPED.
