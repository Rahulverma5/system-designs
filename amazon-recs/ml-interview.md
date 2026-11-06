# Amazon Product Recommendations — ML / Science Application Interview Script

> **Prompt:** *"Improve the 'Frequently bought together' and homepage recommendations on Amazon."* (Variant: "Design recommendations for an e-commerce homepage.")
> **Round style: Amazon ML / Science Application.** The grade is on:
> - framing the customer problem
> - defining labels you can defend (attribution, exposure bias)
> - choosing and deriving models
> - evaluating rigorously, including off-policy
> - iterating
>
> The system is only a sketch. For depth, see [README.md](README.md), [cheatsheet.md](cheatsheet.md) and the diagrams: [offline](offline.svg) · [online](online.svg) · [deployment](deployment.svg).

---

## 0. Game plan

| Block | Min | What to land |
|---|---|---|
| Customer problem + metrics | 7 | seed (detail page) vs feed (homepage); metric tree with **incrementality** and cannibalization |
| Formulation + data + labels | 12 | candidate generation + ranking + widget bandit; attributed labels; exposure bias; substitutes vs complements |
| Models + losses | 12 | item-to-item CF baseline → two-tower / sequential → multi-task ranker → bandit; derivations; ablations |
| Evaluation + experiment design | 10 | temporal offline eval; **off-policy (IPS / DR)**; error analysis; A/B with holdout incrementality |
| Deployment + iteration | 4 | precomputed tables vs live scoring; monitoring; next experiments |

**What the interviewer grades:**
1. **Customer Obsession:** recs that help customers find what they need, not just clicks; no "you bought a TV, here are TVs".
2. **Framing:** distinguishing substitutes vs complements and seed vs feed.
3. **Label rigor:** attribution windows, exposure / selection bias, delayed purchases.
4. **Modeling:** a baseline first; know why item-to-item CF scales; justify each added model.
5. **Evaluation:** off-policy estimators, incrementality, cannibalization.
6. **Dive Deep / Are Right, A Lot:** error analysis by failure type.

**Spoken opener (30 s):**
> "Recommendations have no query, so intent comes from the seed item, the session and the history.
> - On the detail page I'd separate **substitutes** ('similar items', from co-views) from **complements** ('bought together', from co-buys with type-level reasoning).
> - On the homepage, a multi-task ranker scores candidates from item-to-item CF, a two-tower model, a sequential session model and buy-again. A contextual bandit orders the widgets.
> - Labels are purchases attributed to the widget. Only shown items get labels, so I'd log propensities, explore, and use off-policy evaluation before the A/B.
> - Success is **incremental** purchases per visit, not widget clicks.
>
> Which surface matters most?"

---

## 1. Customer problem and business goal

| Question | Assumed answer |
|---|---|
| Which surface? | Detail-page "Frequently bought together" (seed-based) and the homepage feed (customer-based). |
| What's wrong today? | FBT shows noisy co-buys (unrelated items) and substitutes; the homepage repeats recently bought items. |
| Success? | More purchases per visit that are **incremental**; fewer returns; customers find add-ons they need. |
| Constraints? | Detail page <20 ms (tables); homepage ~120 ms; Weblab for launches. |
| Privacy? | Honor personalization opt-out and history deletion; suppress sensitive categories. |

**Metric tree:**
```
Customer value ─► incremental purchases (OPS) per visit             ← north star (site-wide)
                   ├─ widget engagement: CTR, add-to-cart, attributed purchases
                   ├─ quality: complement precision (judged), dismiss rate, return rate
                   └─ ecosystem: catalog coverage, new-item exposure, diversity
Guardrails: cannibalization of search purchases · latency · repeat-visit rate
```

**Hypotheses:**
- H1: type-level complements beat raw co-buy on FBT precision **and** purchases.
- H2: the session-aware sequential source raises homepage purchases for visitors with an active session.

---

## 2. Scale and constraints (only what shapes the science)

| Fact | Number (assumed) | Scientific consequence |
|---|---|---|
| Catalog | ~300M items; heavy-tailed sales | most items have few co-buys → CF only for the head; content / type models for the tail |
| Customers | hundreds of millions | user-based CF is too costly → **item-based** (offline cost depends on items and purchases, not customers) |
| Impressions | ~10B page views × ~80 items | abundant exposure data → exposure bias dominates, not volume |
| Purchase rate per widget impression | ≪ 1% | purchase label very sparse → multi-task with click / ATC |
| Latency | detail <20 ms; homepage ~120 ms | detail = precomputed tables; homepage ranker ~300 items |

---

## 3. ML formulation and metrics

**Options considered:**

| Formulation | Pros | Cons | Verdict |
|---|---|---|---|
| Association rules / item-to-item co-occurrence | cheap, explainable, robust head | popularity bias; no personalization; no tail | **baseline + FBT source** |
| Matrix factorization / two-tower | personalized; ANN-servable | ignores order; weak session intent | candidate source |
| Sequential next-item (transformer) | session intent, order | compute; short sessions | candidate source |
| Complement prediction (type → item) | precise add-ons, diverse | needs taxonomy | **FBT core** |
| Multi-task ranking | combines sources; value-aware | label bias | **ranker** |
| Contextual bandit over widgets | explore/exploit; many content teams | variance; non-stationary | **widget order** |

**Chosen:** sources → multi-task ranker → value model → bandit for widget order.

$$v(u,i) = \sum_t w_t\, \hat p_t(u,i) \;-\; w_{ret}\,\hat p_{return}(u,i)$$

**Offline metrics:**
- recall@K per source; HR@10 / NDCG@10 on the next purchase (temporal split)
- complement precision@K (human-judged)
- coverage, novelty
- IPS / DR estimated policy value

---

## 4. Data and labels

**Label design:**
- **Attributed purchase:** an item purchased within *W* (e.g. 24 h / same session) after a click on the widget. Graded: purchase 3 · ATC 2 · click 1 · impression 0.
- **FBT label:** co-purchase in the same order or within *k* days, **de-noised** by type compatibility (a phone + gift card is a co-buy but not a complement).
- **Human labels:** judged complement / substitute / unrelated for sampled (seed, item) pairs. Used for precision eval and to train a type-level complement classifier.

**Biases and fixes:**

| Problem | Why it hurts | Fix |
|---|---|---|
| **Exposure / selection bias** | only shown items can be clicked; the old policy decides what's shown | log propensities π₀(a\|x); IPW in training; exploration slots |
| **Position bias** | top slots get clicks | position feature (train-only) or IPW by slot |
| **Popularity bias** | bestsellers co-occur with everything | lift / PMI instead of raw counts; logQ correction in two-tower |
| **Heavy buyers** | resellers / power users create spurious pairs | down-weight each customer's pairs (e.g. 1/log(1 + basket count)) |
| **Attribution bias** | last-touch over-credits widgets | randomized holdouts for incrementality |
| **Delayed purchases** | the label arrives hours later | finalize after the window |
| **Repeat-purchase confusion** | consumables vs durables | per-type repurchase model; owned-durable filter |

**Splits:** temporal (train weeks 1–8, test week 9). For cold start, also a **held-out-items** split (items launched after the cutoff). **Leakage:** co-occurrence tables must be built from training-period data only.

---

## 5. Features and hypotheses

| Group | Example features | Hypothesis |
|---|---|---|
| Seed × item | co-buy lift, co-view lift, type-compatibility score, price ratio | complements share a type relation; price ratio < 1 for add-ons |
| Customer | category affinity, price band, Prime, recency of purchases | personalization helps the feed more than the seed lists |
| Session | last N viewed types, dwell, cart contents | short-term intent dominates within a visit |
| Item | stars, return rate, delivery speed, stock, age | customers buy trusted, fast items |
| Context | surface, device, hour, season | gift intents in Q4 |
| Source | which candidate source, its score, rank | calibrates across sources |

---

## 6. Models and losses

| Step | Model | Why | Stop if… |
|---|---|---|---|
| **Baseline** | item-to-item CF (lift) for FBT + bestsellers in type for the feed | strong, explainable | — |
| **1** | type-level complement model + item ranking within the type | fixes noisy co-buys; diversity | precision gain doesn't move purchases |
| **2** | two-tower + sequential sources | personal + session intent | recall@K saturates |
| **3** | multi-task ranker (MMoE) with IPW | sparse purchase borrows from clicks | gain < noise vs a GBDT ranker |
| **4** | contextual bandit for widget order | explore/exploit across widgets | non-stationarity swamps learning |

**Derivations to know:**
- **Item-to-item relatedness (lift / PMI):**
  $\text{lift}(A,B) = \frac{P(B \mid A)}{P(B)} = \frac{N_{AB}\,N}{N_A N_B}$, with $\text{PMI} = \log \text{lift}$.
  Shrink for small counts: $\frac{N_{AB}}{N_{AB} + \kappa}\cdot \text{lift}$. Amazon's "differential probability" is the same idea: buyers of A buy B more than average customers.
- **Two-tower with logQ:**
  $\mathcal{L} = -\log \frac{e^{s(u,i^+) - \log Q(i^+)}}{\sum_{j \in B} e^{s(u,j) - \log Q(j)}}$.
  This removes the popularity bias of in-batch negatives.
- **Sequential:** causal transformer, CE over the next item with sampled softmax.
- **Multi-task with IPW:**
  $\mathcal{L} = \sum_t w_t \sum \frac{1}{\pi_0(a\mid x)}\,\mathrm{BCE}(y_t, \hat p_t)$,
  with clipped weights.
- **Thompson sampling (widgets):** keep a posterior per widget (Beta for CTR, or Bayesian linear for contextual rewards). Sample $\tilde\theta$, show $\arg\max_w \tilde\theta_w^\top x$, update with the observed reward. Exploration comes from posterior uncertainty.

**Ablations:** raw co-buy vs type-level complements (judged precision, purchases); IPW on / off; the sequential source on / off for in-session visitors; diversity re-rank on / off (coverage vs purchases).

---

## 7. System sketch (only what constrains the science)

```
detail page: seed ─► precomputed tables (i2i, complements; daily batch) ─► stock filter ─► widget
homepage:   customer + session ─► 6 sources ~2k ─► filters ~1k ─► pre-rank ~300 ─► multi-task ranker
            ─► value ─► bandit orders widgets ─► page ─► log (widget, slot, item, propensity)
```

- Precomputation is why item-to-item CF won historically: offline cost scales with items and purchases, and serving is a lookup.
- Logging propensities is a science requirement, not an infrastructure nicety.
- Infra details: [README §7](README.md#7-deployment-architecture).

---

## 8. Evaluation, error analysis and experiment design

**Offline:**
- HR@10 / NDCG@10 on the next purchase (temporal)
- complement precision@5 (human-judged)
- coverage, novelty
- slices: new customers, new items, categories, consumables vs durables

**Off-policy evaluation (before A/B):**
- **IPS:** $\hat V(\pi) = \frac{1}{n}\sum \frac{\pi(a_i\mid x_i)}{\pi_0(a_i\mid x_i)} r_i$. Unbiased, but high variance.
- **SNIPS:** normalize by $\sum w_i$ (lower variance, slightly biased).
- **Doubly robust:** $\hat V_{DR} = \frac{1}{n}\sum\big[\hat r(x_i,\pi) + w_i\,(r_i - \hat r(x_i,a_i))\big]$. Unbiased if either the propensities or the reward model are correct.

**Error analysis (sample 200 bad recs):**

| Bucket | Example | Fix |
|---|---|---|
| Just-bought durable | TV → TVs | owned-durable filter; type cooldown |
| Substitute in FBT | tent → other tents | complement-type model |
| Noisy co-buy | phone → gift card | type compatibility; human-judged precision |
| Incompatible add-on | iPhone 15 → iPhone 14 case | attribute compatibility features |
| Stale / unavailable | out-of-stock items | live stock filter |

**A/B design (Weblab):**
- **Unit:** customer.
- **Primary metric:** **site-wide** purchases per visit, to catch cannibalization of search.
- **Incrementality:** an arm with the widget **removed** measures the widget's true lift vs attributed sales.
- **Power:** for purchases per visit with σ/μ ≈ 3 and MDE 0.3% relative: n ≈ 16·(σ/μ)²/δ² ≈ 16·9/(0.003)² ≈ **16M visits per arm**. Run ≥ 2 weeks for weekly cycles.
- **CUPED** with the pre-period purchase rate.
- **Guardrails:** returns, dismiss rate, latency, repeat visits.
- **Long-term holdout** for loyalty effects.

---

## 9. Production trade-offs that change the model

| Trade-off | Decision |
|---|---|
| Freshness vs cost | daily tables + live session source; tables are stale for one day but cheap |
| Exploration vs short-term sales | small exploration budget; bandit explores where uncertain |
| Personalization vs privacy | opt-out → non-personalized sources only; sensitive-category suppression |
| Diversity vs relevance | MMR λ tuned by A/B on purchases + coverage |

---

## 10. Monitoring, iteration and next experiments

- **Model / data:** CTR and purchase calibration per widget, table staleness, coverage, the share of recs that are owned durables (should be ~0), propensity drift.
- **Retrain triggers:** seasonality (Q4 gifting), new category launches, drift in calibration.
- **Next experiments:**
  1. Generative semantic-ID recommender for the long tail.
  2. LLM explanations for complements (trust + CTR).
  3. RL with long-term reward (repeat purchase) and off-policy correction.
  4. Incrementality-trained uplift ranker (rank by causal lift, not P(purchase)).

---

## Leadership Principles to weave in

| LP | Where |
|---|---|
| Customer Obsession | don't recommend what they just bought; incremental purchases, not clicks |
| Dive Deep | error buckets; heavy-buyer and popularity corrections |
| Are Right, A Lot | off-policy estimates before A/B; a pre-registered decision rule |
| Invent and Simplify | type-first complements instead of a bigger co-buy model |
| Frugality | precomputed tables for seed-based surfaces |

---

## Science deep-dive drills

| Probe | Short answer |
|---|---|
| Why item-based and not user-based CF? | Item relations are stable and few relative to customers; offline cost scales with purchases; serving is a lookup. |
| Lift vs cosine vs PMI? | All normalize popularity. Lift / PMI explode on rare pairs → shrink by count or use significance. |
| How do you know FBT is a complement? | Human-judged precision on samples; type-level compatibility; check that co-buy isn't driven by promotions. |
| IPS variance is huge. What now? | Clip, SNIPS, doubly robust, or more exploration where π₀ is small. |
| The widget's attributed sales went up, site-wide purchases flat. Why? | Cannibalization of other surfaces; measure incrementality with a removal arm. |
| How would you rank by causal effect? | Uplift modeling: predict P(buy \| shown) − P(buy \| not shown) using randomized exposure data. |

**Final checklist:** Customer → Scale (constraints) → Formulation → Data & labels → Features → Models & losses → System sketch → Evaluation & experiments → Trade-offs → Iteration.
