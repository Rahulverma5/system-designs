# Amazon Fraud & Abuse Detection — Interview Cheatsheet

> Use this **in the room**; [ml-interview.md](ml-interview.md) is for revision and [README.md](README.md) for depth.
> Round: **Amazon ML / Science Application** (45–60 min). Goal: business loss → cost-sensitive decision → labels under delay and censoring → models → $-based evaluation and safe experiments. The system is only a sketch. Weave in Leadership Principles.

---

## Part A — One-page spoken version

### Minute plan
| Min | Do | Checkpoint question to the interviewer |
|---|---|---|
| 0–7 | Two customers (shoppers, losses); metric tree in $ | "Is the pain fraud losses or false declines?" |
| 7–12 | Formulation: expected-cost decision, not accuracy | "I'll treat it as choosing an action per order. OK?" |
| 12–24 | **Labels: delay + selection bias** (deep dive 1) | "Want me to go deeper on the holdout design?" |
| 24–34 | Models: GBDT → sequence → graph → calibrated ensemble | "Should I derive the calibration correction?" |
| 34–44 | **Thresholds, $ evaluation, experiment** (deep dive 2) | — |
| 44–50 | Sketch, monitoring, adversary | "Anything to revisit?" |

### Must-say lines
**Customer**
- "There are two customers: the good shopper, for whom a false decline is real harm, and the business, which takes the fraud loss. My north star is net value: fraud dollars prevented minus false-decline and friction costs."

**Formulation**
- "This is a decision: for each order, pick approve, step-up, review or cancel to minimize expected cost: p × dollars at risk plus the cost of friction. So I need **calibrated** probabilities, and the threshold moves with order value."

**Labels**
- "Chargebacks arrive 30–90 days late, so I train on matured cohorts. Blocked orders never get labels, so I keep a tiny random holdout and sample declines for investigators. Otherwise the model never learns the region it blocks."

**Model**
- "Rules plus a GBDT on velocity, account, order and device features for every order. That's fast, strong, and SHAP gives reason codes. Then a sequence model for takeover and graph embeddings for rings, run only on the risky few percent."

**Evaluation**
- "PR-AUC and recall at a fixed false-positive rate, but the decision metric is net dollars on matured data, sliced by new vs tenured customers. Champion/challenger randomized by identity cluster, with early proxy metrics and a final matured readout."

**System (sketch only)**
```
order → context + velocity + graph → rules → GBDT (all) → ensemble (risky ~2–10%)
      → expected-cost policy → approve / step-up / review / cancel → log (holdout flag, versions)
```

**Leadership Principles to use (one line each)**
- **Customer Obsession:** step-up before block.
- **Bias for Action:** emergency rules in minutes.
- **Earn Trust:** reason codes and appeals.
- **Dive Deep:** label taxonomy and error buckets.

### Numbers card
| Number | Derivation | Use |
|---|---|---|
| ~350 QPS avg | 30M orders / 86,400 | compute is small; labels and latency dominate |
| ~0.1% fraud | assumed base rate | PR-AUC, reweighting, calibration |
| 30–90 days | chargeback window | matured cohorts; proxies for speed |
| ~1.6M orders/arm | 16·p(1−p)/δ² with p = 0.001, δ = 0.0001 | volume is easy; maturity sets the duration |
| cancel iff p·amount > (1−p)·margin | expected cost | threshold moves with $ |

### Generic version ("design fraud detection for a payments / e-commerce company")
Same flow. Drop the Amazon names and say "investigator team" and "an A/B platform". Cite public GNN fraud work (e.g. AWS's SageMaker + Neptune reference) as supporting evidence.

---

## Part B — Deep-dive drills

### Deep dive 1: labels under delay and selection bias

**Why they go here:** it's the defining science problem in fraud. Weak candidates say "train on chargebacks".

**Derive at the whiteboard:**
1. **Label timeline:** order at t₀ → step-up result (minutes) → investigator decision (days) → chargeback (30–90 days). The label is "fraud by t₀ + W".
2. **Immaturity bias:** for orders younger than W, P(observed fraud) < P(true fraud). If you train on them as negatives, the model under-predicts.
   - Fix: only matured cohorts, **or** a maturity correction: weight observed positives by 1/F(age), where F(age) = share of eventual chargebacks that arrive by that age (estimated from history).
3. **Censoring by policy:** the observed label exists only if the order was approved. So the training distribution is P(x | approved), not P(x).
   - **Random holdout:** approve a tiny random share ε of would-decline orders (low-$ only). Gives unbiased labels in the declined region, weighted by 1/ε.
   - **Reject inference:** impute labels for declines, e.g. a parcelling or augmentation model. Weaker, biased.
   - **Investigator sampling** of declines: labels in days.
4. **Taxonomy:** separate payment fraud, takeover, promo / return abuse, friendly fraud. Mixing them confuses the features.
5. **Splits:** temporal and grouped by identity cluster (rings mustn't leak across train and test).

**Escalating probes:**
| Level | Probe | Answer |
|---|---|---|
| 1 | Why can't you train on last week's orders? | Their chargebacks haven't arrived; they look falsely clean. |
| 2 | How do you use recent data anyway? | Maturity weights 1/F(age), fast proxy labels, or a separate short-horizon head. |
| 2 | Why does the model get worse after each retrain? | Feedback loop: it only sees approved orders, so the declined region's labels vanish. Use a holdout. |
| 3 | The holdout costs real money. How big? | Low-$ orders only, ε ~ 0.1–1% of would-declines; size it from the variance you need on the declined-region estimate. |
| 3 | Friendly fraud vs real fraud? | Different heads; friendly fraud is handled by policy and evidence, not by blocking at checkout. |

**Traps:**
- Treating unlabeled as negative.
- Ignoring that the old policy censored the data.
- A random split.

**60-second answer:** "Labels mature over 30–90 days, so I train on matured cohorts, or weight recent positives by the inverse of the expected share that has arrived so far. The bigger issue is censoring: declined orders never get chargebacks, so a model trained only on approved orders forgets the region it blocks. I keep a small random holdout of low-dollar would-be declines and have investigators sample declines. That gives unbiased labels where it matters. Splits are temporal and grouped by identity cluster."

### Deep dive 2: thresholds, calibration and evaluation in dollars

**Why they go here:** it shows whether you can turn a model into a business decision.

**Derive at the whiteboard:**
1. **Costs:**
   - Approve a fraud: −amount.
   - Decline a good order: −margin (+ churn).
   - Step-up: friction cost f for good customers, and catches a share q of fraud.
   - Review: analyst cost c_r.
2. **Expected cost per action given p:**
   - E[approve] = p · A
   - E[cancel] = (1−p) · M
   - E[step-up] = p(1−q)A + (1−p)f
   - E[review] = c_r + small residuals
3. **Decision:** pick the min. **Approve vs cancel:** cancel iff p > M / (A + M). So high-$ orders get lower thresholds.
4. **Calibration is required:** after negative downsampling at rate r, the raw odds are inflated by 1/r. Correct with logit(p) = logit(p̂) + log r, then isotonic per segment on unsampled validation data. Check reliability by amount bucket.
5. **Capacity:** the review band is the top-N orders by expected $ saved per minute, where N = capacity.
6. **Evaluate:**
   - PR-AUC and recall@FPR for ranking quality.
   - **Net value** = Σ(prevented fraud $) − Σ(false-decline $) − friction − review cost, on matured data, for the full policy.
   - Compare policies, not just models.

**Escalating probes:**
| Level | Probe | Answer |
|---|---|---|
| 1 | Why not threshold at 0.5? | Costs are asymmetric and depend on amount; the optimum is M / (A + M). |
| 2 | Your model was trained on downsampled data. | Correct the logit by log r; recalibrate on unsampled data. |
| 2 | ROC-AUC 0.98 but losses up? | Ranking is fine; calibration or thresholds are wrong, or drift; check net $ by segment. |
| 3 | The review queue is full. | Capacity-constrained: rank by expected $ saved per minute; adjust the step-up band instead. |
| 3 | How do you evaluate a new policy before launch? | Off-policy on the holdout data (IPS over actions) + shadow mode; then champion/challenger. |

**Traps:**
- Accuracy.
- Uncalibrated scores in a cost formula.
- Evaluating the model and not the policy.

**60-second answer:** "Each action has an expected cost given the fraud probability: approving costs p × amount, cancelling costs (1−p) × margin, step-up costs residual fraud plus friction. I pick the cheapest, so the cancel threshold is margin / (amount + margin) and falls for expensive orders. That only works with calibrated probabilities, so I undo the downsampling bias and recalibrate per segment. Evaluation is net dollars of the whole policy on matured data, with review capacity as a constraint."

### Backup deep dive: graph features for rings
Build a heterogeneous graph (accounts, devices, cards, addresses, IPs). Simple features first: accounts per device, cluster size, shortest path to known-bad. Then R-GCN embeddings (relation-specific weights per edge type), inductive for new nodes. Validate on ring-type misses. Watch privacy, and hub nodes (shared office IPs) that link unrelated people.

### Fundamentals they may pivot to
Precision / recall / PR-AUC vs ROC-AUC · isotonic vs Platt calibration · class-weighting math · GBDT basics and SHAP · isolation forest · survival / censoring basics · R-GCN message passing.
