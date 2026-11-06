# Amazon Product Search — ML / Science Application Interview Script

> **Prompt:** *"Customers say search results on Amazon are often irrelevant. How would you improve search ranking?"*
> **Round style: Amazon ML / Science Application (Applied Scientist).** The grade is on scientific judgment:
> - framing a customer problem as an ML problem
> - choosing labels and losses you can defend
> - handling bias and noise in the data
> - evaluating rigorously (offline, error analysis, A/B design)
> - iterating like a scientist
>
> The system is sketched only as far as it constrains the science. Weave in Leadership Principles.
> For depth, see [README.md](README.md) and the diagrams: [offline](offline.svg) · [online](online.svg) · [deployment](deployment.svg).

---

## 0. Game plan

| Block | Min | What to land |
|---|---|---|
| Customer problem + metrics | 7 | work backwards from the customer; a metric tree from purchases per search to relevance; guardrails |
| Formulation + data + labels | 12 | ranking with graded labels; ESCI relevance; position / selection bias; delayed purchases; leakage |
| Models + losses | 12 | baseline → GBDT LambdaMART → multi-task DNN + distilled relevance cross-encoder; the loss math; ablations |
| Evaluation + experiment design | 10 | offline NDCG + slices; **error analysis**; interleaving; A/B unit, power, duration |
| Deployment + iteration | 4 | latency budget that shapes the model; monitoring; next experiments |

**What the interviewer grades (Amazon science application):**
1. **Customer Obsession:** the objective maps to what customers value, not just a proxy.
2. **Problem framing:** you consider alternatives and justify the formulation.
3. **Label and data rigor:** bias, noise, leakage, sampling.
4. **Modeling depth:** a baseline first, losses you can derive, ablations.
5. **Evaluation rigor:** offline ↔ online gap, error analysis, sound A/B design.
6. **Dive Deep / Are Right, A Lot:** quantify; state assumptions; know the failure modes.

**Spoken opener (30 s):**
> "Working backwards from the customer: they want to find the product they intend to buy, quickly. So my north star is purchases per search, constrained by relevance; a customer who sees irrelevant results stops trusting search.
> - I'd frame it as learning to rank with **graded labels** (purchase > add-to-cart > click), corrected for **position bias**, plus a separate **relevance** signal on the Exact/Substitute/Complement/Irrelevant scale. Relevance comes from human labels, scaled with an LLM judge and distilled into a small model.
> - Start with a strong baseline, then a GBDT ranker, then a multi-task deep ranker with a relevance gate.
> - Prove each step with offline NDCG, error analysis by query segment, interleaving and a Weblab A/B.
>
> First, let me check what 'irrelevant' means here."

---

## 1. Customer problem and business goal

| Question | Assumed answer |
|---|---|
| What does "irrelevant" mean, and where? | Mostly **tail and broad queries**, and attribute mismatches (wrong size, wrong brand, incompatible accessory). |
| Who is the customer? | The shopper (primary); sellers and advertisers are affected (secondary). |
| What does success look like? | More searches end in a purchase; fewer reformulations or abandoned searches; no drop in trust. |
| Scope? | Organic ranking of page 1 for keyword search; ads blending only as a relevance floor. |
| Constraints? | ~200 ms p99 total; the ranker gets ~50 ms; launches go through Weblab. |

**Metric tree (working backwards):**
```
Customer value ─► purchases (OPS) per search session          ← north star
                   ├─ relevance: share of Exact on page 1 (ESCI)  ← what the complaint is about
                   ├─ engagement: CTR, add-to-cart rate
                   └─ failure signals: reformulation rate, search exit rate, time to first ATC
Guardrails: return rate · ads relevance defects · latency p99 · seller diversity
```

**Hypothesis to test:** purchase-optimized ranking over-promotes popular, cheap items on specific queries. Adding a relevance constraint raises Exact@page-1 *without* losing purchases.

---

## 2. Scale and constraints (only what shapes the science)

| Fact | Number (assumed) | Scientific consequence |
|---|---|---|
| Catalog | ~300M ASINs | retrieval must be learned or approximate; the ranker sees ~500 candidates |
| Searches | ~2.6B/day | plenty of implicit labels → noise and bias matter more than volume |
| Purchases per search | ~10% (assumed) | the purchase label is sparse → multi-task learning with click / ATC |
| Query distribution | heavy head + long tail (most unique queries are seen rarely) | behavioral features fail on the tail → need content-based relevance |
| Human labels | ~100k–1M judgments affordable | too few to train on directly → LLM-judge + distillation |
| Ranker latency | ~50 ms for ~500 items | the cross-encoder can only run on the top ~100 or come from a cache |

---

## 3. ML formulation and metrics

**Options considered:**

| Formulation | Pros | Cons | Verdict |
|---|---|---|---|
| Pointwise P(purchase \| q, d) | simple, calibrated, composable | ignores list context; purchase sparse | use as one **head** |
| Pairwise / listwise LTR (LambdaMART) | optimizes ranking metric directly | needs graded labels; no calibration | **L1 ranker** |
| Multi-task (click, ATC, purchase, relevance) | shares signal from dense tasks to sparse | task conflict, weight tuning | **L2 ranker** |
| Relevance classification (ESCI) | targets the complaint directly; works on the tail | not a ranking of purchase intent | **gate + feature** |
| Contextual bandit / RL | handles exploration and feedback loops | high variance; hard to evaluate | later: exploration slots |

**Chosen:** multi-stage. Hybrid retrieval → GBDT L1 → multi-task L2 → blend:

$$s(q,d) = \mathbb{1}\big[p_{rel}(q,d) \ge \tau\big] \cdot \sum_i w_i\, \hat p_i(q,d)$$

This is equivalent to the constrained objective $\max \mathbb{E}[\text{purchase}]$ s.t. $\Pr(E \cup S \mid \text{page 1}) \ge \tau$. Choosing $w, \tau$ is choosing a point on the purchase-vs-relevance Pareto front (Amazon's multi-label LTR work); the A/B test picks it.

**Offline metrics:** NDCG@16 with purchase-graded gains; Exact@page-1 on judged queries; per-head AUC and calibration (ECE); recall@1k for retrieval.

---

## 4. Data and labels (the core of this round)

**Label design:**
- **Graded engagement gain:** purchase 3 · ATC 2 · click 1 · impressed 0. Alternatively gain ∝ log(1 + price) for OPS; that biases toward expensive items, so it needs checking.
- **Relevance:** ESCI = Exact / Substitute / Complement / Irrelevant. "iphone 15 case": an iPhone 15 case is E, an iPhone 14 case is S, a screen protector is C, a phone is I.
- **Scaling relevance labels:**
  - Humans label a stratified sample (head / torso / tail × category).
  - An **LLM judge** labels millions of pairs with a rationale; agreement with humans is measured per category.
  - **Distill** into a small cross-encoder (Amazon, COLING 2025).
  - Disagreements go back to humans (active learning).

**Biases and fixes:**

| Problem | Why it hurts | Fix |
|---|---|---|
| **Position bias** | top items get clicks regardless of relevance | click model $P(c) = \theta_k \cdot P(r)$; estimate $\theta_k$ from randomized swaps; **IPW** loss weights $1/\theta_k$ |
| **Selection bias** | only items the old ranker showed have labels | exploration slots with logged propensities; counterfactual eval |
| **Presentation bias** | price, badges, images drive clicks | include them as features; don't treat clicks as pure relevance |
| **Delayed labels** | purchases hours or days after search | attribution window; finalize after it closes, or model the delay |
| **Label noise** | accidental clicks; gift purchases unrelated to the query | graded gains; dwell thresholds; robust losses; human-relevance anchor |
| **Popularity bias** | head items dominate gradients | per-query normalization; sample queries uniformly, not impressions |

**Sampling and splits:**
- Sample **by query** (stratified head / torso / tail), not by impression. Otherwise the head dominates.
- Subsample impressed-only negatives and keep the weight.
- **Temporal split** (train weeks 1–8, validate 9, test 10) **and** a held-out-query split, to test generalization to new queries.
- **Leakage checks:** features must be point-in-time (sales rank *before* the search). Remove post-search signals. Avoid the same session in train and test.

---

## 5. Features and hypotheses

| Group | Example features | Hypothesis it tests |
|---|---|---|
| Text match | BM25 per field, embedding cosine, attribute-slot match (brand, size, color) | attribute mismatch drives "irrelevant" complaints |
| Type match | P(query product type) · 1[ASIN type matches] | wrong product type is the biggest relevance failure |
| Behavioral | query × ASIN CTR / CVR (Bayesian-smoothed), sales rank | the head is solved by engagement; the tail is not |
| Product quality | stars, review count, return rate, delivery speed | customers buy trusted, fast items among relevant ones |
| Price / deals | price vs query median, discount | price-sensitive queries ("cheap …") |
| Personalization | brand affinity, price band, past purchases | helps ambiguous queries ("shoes"), little on specific ones |

- **Smoothing:** $\widehat{CTR} = \frac{clicks + \alpha\, \mu_{type}}{impr + \alpha}$, so tail items borrow a product-type prior.
- **Feature importance** (SHAP / gain) and **ablations** by group show which hypothesis moved the metric.

---

## 6. Models and losses

| Step | Model | Why this step | What would make me stop here |
|---|---|---|---|
| **Baseline** | BM25F + sales rank | a reference to beat; strong on brand / SKU | — |
| **1** | GBDT LambdaMART (~200 features) | tabular, heterogeneous, fast; strong baseline in LTR | the tail stays weak → need text understanding |
| **2** | + dense two-tower / XMC retrieval | recall on paraphrases and the tail | ranking errors dominate, not recall |
| **3** | multi-task DNN (shared bottom / MMoE) | sparse purchase borrows from click / ATC; calibrated heads | gains vs GBDT < noise |
| **4** | + relevance cross-encoder distilled from an LLM | fixes the complaint directly, even with zero engagement | latency → cache / top-K only |

**Loss derivations to know:**
- **LambdaMART:** $\lambda_{ij} = \frac{-\sigma}{1+e^{\sigma(s_i - s_j)}}\,\lvert \Delta NDCG_{ij} \rvert$. This is the RankNet gradient scaled by how much swapping $i,j$ changes NDCG.
- **Multi-task with IPW:** $\mathcal{L} = \sum_t w_t \sum_{(q,d,k)} \tfrac{1}{\theta_k}\,\mathrm{BCE}(y_t, \hat p_t) + w_{rel}\,\mathrm{CE}_{ESCI}$. MMoE gates limit negative transfer between click (abundant, noisy) and purchase (sparse, valuable).
- **Two-tower (retrieval):** in-batch softmax with logQ correction, $-\log \frac{e^{s(q,d^+) - \log Q(d^+)}}{\sum_d e^{s(q,d) - \log Q(d)}}$. Amazon's KDD'19 variant is a 3-part hinge: purchased > impressed-not-purchased > random.
- **Distillation:** $\alpha\,\mathrm{CE}(y_{human}) + (1-\alpha)\,T^2\,\mathrm{KL}(p^{T}_{LLM} \,\|\, p^{T}_{student})$, plus rationale-guided auxiliary loss.

**Training details they probe:**
- **Imbalance:** query-level sampling plus re-weighting; focal loss is usually unnecessary with graded gains.
- **Regularization:** GBDT depth / shrinkage / min-child; DNN dropout, early stopping on temporal validation.
- **Cold start:** content features plus type priors; behavioral features marked missing.
- **Hyperparameters:** tuned on the validation week; final number reported once on the test week.

**Ablations:** IPW on / off · relevance gate on / off (purchases vs Exact@page-1) · drop behavioral features (tail) · dense retrieval on / off (recall) · LLM-distilled vs human-only relevance labels.

---

## 7. System sketch (only what constrains the science)

```
query ─► QU (type, attributes) ─► hybrid retrieval ~10k ─► filters ~3k ─► GBDT L1 ~500
      ─► L2 multi-task DNN (+ cross-encoder on top-K) ─► relevance gate + Σ wᵢpᵢ ─► page
      └─► impressions + positions + scores + features logged ─► labels for the next model
```

- **Constraints that shaped the models:** ~50 ms for L2 → cross-encoder only on the top ~100 (or cached); the L1 must be CPU-cheap → GBDT.
- **Logging requirement from the science:** positions, served scores and served features are needed for IPW, counterfactual evaluation and skew checks.
- Infra details: [README §8](README.md#8-deployment-architecture-cloud-services).

---

## 8. Evaluation, error analysis and experiment design

**Offline:**
- NDCG@16 (purchase-graded) and Exact@page-1 on a held-out judged set.
- Per-head AUC and calibration; recall@1k for retrieval.
- **Slices:** head / torso / tail, category, query intent (navigational / broad / spec), new ASINs.

**Error analysis (do this before proposing the next model):**

| Error bucket (sample 200 bad queries) | Example | Fix it suggests |
|---|---|---|
| Product-type mismatch | "iphone charger" → phone cases | better QU type classifier; type-match feature weight |
| Attribute mismatch | "size 10 women's" → men's size 8 | attribute extraction + slot-match features; filters |
| Accessory dominance | "camera" → camera bags (Complement) | ESCI gate demotes C on non-accessory queries |
| Popularity over intent | "sony headphones" → cheap generic | relevance gate; reduce behavioral weight on specific queries |
| Missing recall | the right item never retrieved | dense / XMC retrieval; query rewrites |

**Online experiment design (Weblab):**
- **Pre-check:** interleaving. It is very sensitive (Amazon reports orders of magnitude more than A/B), so use it as a gate.
- **Randomization unit:** customer (not query), to avoid within-user contamination. Analyze per-search metrics with the delta method or clustered SEs.
- **Power:** for a binary per-search conversion rate $p = 0.10$ and MDE $\delta = 0.5\%$ relative ($0.0005$ absolute):
  $n \approx \frac{16\,p(1-p)}{\delta^2} = \frac{16 \times 0.09}{2.5\times10^{-7}} \approx 5.8\text{M}$ searches per arm.
  Easy at Amazon's volume, so **duration is set by seasonality**: run ≥ 2 weeks to cover weekly cycles and novelty.
- **Variance reduction:** CUPED with pre-period customer purchase rate.
- **Decision rule:** ship if purchases per search are non-negative within the CI **and** Exact@page-1 goes up **and** guardrails hold (returns, exits, latency).
- **Long-term:** a holdout to catch trust effects (repeat-search rate).

**Offline up, online flat?** Possible causes:
- label mismatch (offline clicks, online purchases)
- position bias in the offline set
- features stale or missing online
- head-query saturation (gains only on the tail, which is a small share of traffic)
- the novelty effect

---

## 9. Production trade-offs that change the model

| Trade-off | Decision |
|---|---|
| Cross-encoder quality vs latency | distill smaller; top-K only; cache head (query, ASIN) scores |
| Model freshness vs stability | daily retrain with validation gates; watch for ranking churn on head queries |
| Personalization vs relevance | personalize only when query entropy is high (ambiguous queries) |
| Exploration vs short-term purchases | a small exploration budget with logged propensities → unbiased future data |
| LLM in the loop | offline labels and query hints, not per-item online scoring |

---

## 10. Monitoring, iteration and next experiments

- **Model health:** calibration of P(purchase) by slice, score-distribution drift, Exact@page-1 from weekly sampled judging, null / low-recall query rate.
- **Data health:** label rates per day, position-propensity stability, LLM-judge vs human agreement drift.
- **Retrain triggers:** calibration drift, seasonal shift (Prime Day, holidays), a new category launch, a new labeling source.
- **Next experiments (research roadmap):**
  1. Counterfactual LTR with learned propensities (vs fixed swap estimates).
  2. LLM query-attribute hints as features (Amazon reports +10.9 MAP offline).
  3. Generative retrieval with semantic IDs for the tail (as in YouTube's PLUM).
  4. Long-term objectives: repeat purchase, returns-adjusted value.

---

## Leadership Principles to weave in

| LP | Where it shows up |
|---|---|
| Customer Obsession | north star = purchases *with* relevance; relevance gate on ads |
| Dive Deep | error-analysis buckets; position-bias estimation |
| Are Right, A Lot | ablations and a pre-registered decision rule |
| Frugality | distill the LLM instead of serving it |
| Insist on the Highest Standards | human-audited labels; guardrails before launch |
| Think Big | roadmap toward generative retrieval and conversational search (Rufus) |

---

## Science deep-dive drills

| Probe | Short answer |
|---|---|
| Derive the IPW estimator and say why it's unbiased. | $\mathbb{E}[c/\theta_k] = \theta_k P(r)/\theta_k = P(r)$ under the examination hypothesis; variance blows up for small $\theta_k$ → clip. |
| Why does LambdaMART optimize NDCG when NDCG isn't differentiable? | The lambdas are RankNet gradients scaled by $\lvert\Delta NDCG\rvert$; empirically, they ascend NDCG. |
| Your LLM judge disagrees with humans 20% of the time. Now what? | Measure per-category agreement; calibrate; send disagreements to humans; use soft labels; don't distill where agreement is low. |
| How do you handle a query never seen before? | Content-based relevance (cross-encoder, type / attribute match), dense retrieval, type priors; no behavioral features. |
| NDCG went up 2%, the A/B is flat. Diagnose. | Check label mismatch, the slice of improvement (tail?), online feature parity, interleaving result, power / duration. |
| Click and purchase heads conflict. What do you do? | MMoE / PLE gates, loss re-weighting (uncertainty weighting), or a Pareto choice via A/B. |

**Final checklist:** Customer → Scale (constraints) → Formulation → Data & labels → Features → Models & losses → System sketch → Evaluation & experiments → Trade-offs → Iteration.
