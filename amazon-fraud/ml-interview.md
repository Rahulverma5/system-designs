# Amazon Fraud & Abuse Detection — ML / Science Application Interview Script

> **Prompt:** *"Fraudulent orders are costing us money and our current rules block too many good customers. How would you use ML to fix this?"* (Variants: account takeover, return abuse, fake reviews.)
> **Round style: Amazon ML / Science Application.** The grade is on:
> - turning a business loss into a **cost-sensitive decision** problem
> - designing labels under **delay and selection bias**
> - modeling extreme imbalance
> - evaluating in dollars
> - experimenting safely against an adaptive adversary
>
> The system is only a sketch. For depth, see [README.md](README.md), [cheatsheet.md](cheatsheet.md) and the diagrams: [offline](offline.svg) · [online](online.svg) · [deployment](deployment.svg).

---

## 0. Game plan

| Block | Min | What to land |
|---|---|---|
| Customer problem + metrics | 7 | two customers (good shoppers, Amazon's loss); metric tree: fraud $ vs false-decline $ vs friction |
| Formulation + data + labels | 12 | decision = argmin expected cost; label taxonomy; **maturity + selection bias**; random holdout |
| Models + losses | 12 | rules → GBDT → ensemble with velocity + graph + sequence; cost-sensitive loss; calibration |
| Evaluation + experiment design | 10 | PR-AUC → $-based eval; error analysis; champion / challenger with cluster randomization and delayed readout |
| Deployment + iteration | 4 | tiered compute in 100 ms; fail-safe; emergency rules; drift |

**What the interviewer grades:**
1. **Customer Obsession:** false declines are a customer harm, not just a metric.
2. **Framing:** a decision with asymmetric costs, not "a classifier with 99.9% accuracy".
3. **Label rigor:** delay, censoring by the policy, taxonomy.
4. **Modeling:** a strong tabular baseline, then justified additions (graph for rings, sequences for takeover).
5. **Evaluation:** dollars, calibration, slices, adversarial robustness.
6. **Dive Deep / Are Right, A Lot:** error buckets and an honest experiment design.

**Spoken opener (30 s):**
> "I'd frame this as a cost-sensitive decision. For each order, pick the action — approve, step-up, review or cancel — that minimizes expected cost: probability of fraud times dollars at risk, plus the cost of friction to good customers.
> - That needs **calibrated** probabilities.
> - The labels are hard: chargebacks arrive months later, and blocked orders never get labeled. So I'd use matured cohorts, fast investigator labels, and a small random holdout.
> - Model: rules plus a GBDT on velocity, device and history features for everyone, then a heavier ensemble with graph embeddings for the risky few percent.
> - I'd evaluate in dollars saved minus dollars of friction, by segment.
>
> Is the pain mostly fraud losses or false declines?"

---

## 1. Customer problem and business goal

| Question | Assumed answer |
|---|---|
| What's wrong? | Rules miss organized fraud (rings) and block too many good customers, especially new ones. |
| Which abuse? | Payment fraud at checkout first; takeover and return abuse as extensions. |
| Who's the customer? | Good shoppers (friction, false declines) **and** Amazon / sellers (losses). |
| Constraints? | ~100 ms at checkout; never block checkout on outages; reason codes for every decision. |
| Capacity? | A fixed investigator team (~15k reviews/day, assumed). |

**Metric tree:**
```
Net value ─► fraud $ prevented − false-decline $ (lost margin + churn) − friction cost − review cost   ← north star
              ├─ fraud loss rate (bps of GMV, matured)
              ├─ false-decline rate on good customers (by segment: new, international, high-$)
              ├─ step-up rate and step-up pass rate
              └─ review precision and queue SLA
Guardrails: checkout latency · conversion rate · fairness of friction across segments
```

---

## 2. Scale and constraints (only what shapes the science)

| Fact | Number (assumed) | Scientific consequence |
|---|---|---|
| Orders | ~30M/day | plenty of negatives; positives scarce |
| Fraud rate | ~0.1% | accuracy is meaningless; PR-AUC / recall@FPR; reweighting |
| Label delay | 30–90 days | train on data months old → drift; need fast proxy labels |
| Declined share | ~0.02–0.3% | the policy censors exactly the risky region → holdout needed |
| Latency | ~100 ms | tiered models: GBDT for all, ensemble for few |
| Review capacity | ~15k/day | the review threshold is a capacity constraint, not a probability |

---

## 3. ML formulation and metrics

**Options considered:**

| Formulation | Pros | Cons | Verdict |
|---|---|---|---|
| Rules only | fast, explainable | brittle, high FPR, easy to probe | keep for policy + emergencies |
| Binary classifier + fixed threshold | simple | ignores $ and action costs | no |
| **Calibrated multi-head classifier + expected-cost policy** | ties to dollars; actions vary | needs calibration | **chosen** |
| Anomaly detection (unsupervised) | catches novel attacks | high FPR; not a probability | side signal → investigators |
| Graph / ring detection | catches coordinated fraud | infra, privacy | add once rings matter |
| RL / bandit for actions | learns friction trade-offs | risky, slow feedback | later, on step-up choice |

**Decision rule.** For action $a \in \{\text{approve, step-up, review, cancel}\}$, choose
$$a^* = \arg\min_a \; \underbrace{p\,L_{fraud}(a)}_{\text{residual fraud loss}} + \underbrace{(1-p)\,C_{good}(a)}_{\text{harm to good customers}} + \underbrace{C_{ops}(a)}_{\text{review / auth cost}}$$
- For approve vs cancel only: cancel iff $p \cdot \text{amount} > (1-p)\cdot \text{margin\_lost}$. The threshold **moves with order value**.
- **Offline metrics:** PR-AUC, recall at fixed FPR, calibration (ECE per segment), and **$ net value** on matured data.

---

## 4. Data and labels (the core of this round)

**Label taxonomy** (separate heads, separate costs): third-party payment fraud · account takeover · promo abuse · return / refund abuse · friendly fraud (customer disputes a real order).

**Biases and fixes:**

| Problem | Why it hurts | Fix |
|---|---|---|
| **Delayed labels** | recent orders look clean because disputes haven't arrived | train on **matured cohorts** (≥ chargeback window); survival-style "maturity" adjustment for recent data |
| **Selection bias (censoring)** | declined orders never get chargebacks → the model never learns the region it blocks | **random holdout** (approve a tiny share of would-decline, low-$ orders); reject inference; investigator review of a sample of declines |
| **Label noise** | friendly fraud labeled as fraud; missed fraud labeled good | taxonomy; reason codes; investigator adjudication |
| **Imbalance** | 0.1% positives | downsample negatives with weights; cost-weighted loss |
| **Adversarial drift** | attackers change tactics after a model ships | time-based validation on the *latest* matured month; fast proxy labels |
| **Leakage** | features computed after the order (e.g. later chargebacks on the same card) | point-in-time feature store |

**Splits:** strictly **temporal** (train months 1–6, validate month 7, test month 8, all matured). Also **group by identity cluster**, so the same ring isn't in train and test.

---

## 5. Features and hypotheses

| Group | Examples | Hypothesis |
|---|---|---|
| Velocity | orders / $ per card, device, address, IP over 1 m, 1 h, 1 d, 30 d | fraud is bursty and reuses infrastructure |
| Identity / graph | accounts per device, cluster size, distance to known-bad nodes, GNN embedding | rings share devices, cards, addresses |
| Account | age, tenure, past orders, past disputes, 2FA | tenure is the strongest protective signal |
| Order | amount, resale-friendly items (gift cards, electronics), freight forwarder | fraudsters buy liquid goods |
| Session / sequence | time from sign-up to order, password reset → address change → order | takeover has a signature sequence |
| Device / network | emulator, proxy, ASN, geo mismatch | automation and anonymization |

---

## 6. Models and losses

| Step | Model | Why | Stop if… |
|---|---|---|---|
| **Baseline** | existing rules | reference; keeps policy rules | — |
| **1** | GBDT on ~200 features (velocity, account, order, device) | strong tabular learner; fast; SHAP reason codes | rings and takeovers dominate the misses |
| **2** | + sequence model for takeover | captures ordered event patterns | gain < noise on matured data |
| **3** | + graph embeddings (GNN on the identity graph) as features + a ring classifier | coordinated fraud | privacy or latency issues → batch embeddings only |
| **4** | multi-head calibrated ensemble + expected-cost policy | different abuse types and actions | — |

**Losses and calibration:**
- **Weighted BCE** with downsampling correction: keep negatives at rate $r$, weight them $1/r$. Or correct the logit: $\text{logit}(p) = \text{logit}(\hat p) + \log r$.
- **Cost-sensitive weights:** weight positives by $ at risk, so a $2,000 miss counts more than a $20 one.
- **Focal loss** (optional): $-(1-p_t)^\gamma \log p_t$, which focuses on hard examples. Usually unnecessary with GBDT + weights.
- **Calibration:** isotonic per segment on a matured validation month. Check reliability by amount bucket.
- **GNN (R-GCN):** $h_v^{(l+1)} = \sigma\big(\sum_r \sum_{u \in N_r(v)} \tfrac{1}{c_{v,r}} W_r h_u^{(l)} + W_0 h_v^{(l)}\big)$. Relation-specific weights per edge type (shares-device, shares-card…).

**Ablations:** velocity features on / off (by attack type), graph embedding on / off (on ring vs non-ring fraud), holdout-trained vs non-holdout-trained model on the declined region, calibration on / off (net $ value).

---

## 7. System sketch (only what constrains the science)

```
order ─► context + velocity + graph lookup ─► rules ─► GBDT (all) ─► ensemble (risky ~2–10%)
      ─► expected-cost policy ─► approve / step-up / review / cancel
      └─► log features, scores, versions, holdout flag ─► labels: step-up (min), review (days), chargebacks (months)
```

- The tiers exist because of the ~100 ms budget.
- The holdout flag and versions are logged because the science (unbiased labels, policy evaluation) needs them.
- Infra details: [README §7](README.md#7-deployment-architecture).

---

## 8. Evaluation, error analysis and experiment design

**Offline:**
- PR-AUC and recall at FPR = 0.1% on the latest matured month.
- **Net $ value curve** vs threshold; calibration by segment and amount.
- Slices: new vs tenured, marketplace, payment type, high-$.

**Error analysis:**

| Bucket (sample misses and false declines) | Example | Fix |
|---|---|---|
| Ring members with clean individual history | 20 new accounts sharing 2 devices | graph features / ring classifier |
| Takeover of a tenured account | password reset → new address → laptop | sequence model; step-up on sensitive changes |
| False decline of new international customers | geo mismatch, new card | segment thresholds; step-up instead of cancel |
| Friendly fraud mislabeled | customer disputes a received order | label taxonomy; exclude from the payment-fraud head |
| Novel pattern | new gift-card scheme | anomaly detector → investigators → emergency rule |

**Experiment design (champion / challenger):**
- **Unit: identity cluster** (or account), not order. Fraudsters operate across orders and accounts; order-level randomization leaks.
- **Metrics:**
  - early: step-up fail rate, investigator-confirmed fraud, decline rate, conversion
  - final: matured fraud loss and false-decline cost after 60–90 days
- **Power** (binary fraud rate p = 0.001, detect a 10% relative drop, δ = 0.0001):
  $n \approx 16\,p(1-p)/\delta^2 \approx 16 \times 0.001 / 10^{-8} \approx 1.6\text{M}$ orders per arm.
  Volume is easy; **label maturity sets the duration**.
- **Safety:** cap the challenger's traffic share and its $ exposure; auto-stop on decline-rate spikes; keep the random holdout in both arms.
- **Adversary caveat:** attackers react to the challenger; effects can decay. Re-measure after rollout.

---

## 9. Production trade-offs that change the model

| Trade-off | Decision |
|---|---|
| Latency vs model power | GBDT for all; ensemble only for the risky tail; graph embeddings precomputed + inductive |
| Block vs step-up | step-up for the middle band: catches most fraud with little good-customer harm |
| Holdout cost vs label quality | small, low-$ holdout; worth it to avoid feedback-loop collapse |
| Rules vs models | rules for minutes-fast reactions; fold them into the model at retrain time |
| Outage | fail-safe policy by amount |

---

## 10. Monitoring, iteration and next experiments

- **Model / data:**
  - score drift
  - calibration on early proxy labels
  - recall on investigator-confirmed fraud
  - decline and step-up rates by segment
  - velocity-counter freshness
- **Retrain triggers:** a new attack pattern (anomaly spike + investigator confirmations), calibration drift, a monthly matured cohort.
- **Next experiments:**
  1. Bandit over step-up methods (OTP vs 3-D Secure vs none) to minimize friction.
  2. Temporal GNN on the identity graph.
  3. Uplift of step-up: does friction deter fraud or just good customers?
  4. LLM summaries for investigators (human decides).

---

## Leadership Principles to weave in

| LP | Where |
|---|---|
| Customer Obsession | false declines are customer harm; step-up before block |
| Dive Deep | error buckets; label taxonomy |
| Are Right, A Lot | expected-cost policy; matured-label evaluation |
| Bias for Action | emergency rules in minutes during attacks |
| Earn Trust | reason codes, appeals, fairness slices |

---

## Science deep-dive drills

| Probe | Short answer |
|---|---|
| Why is accuracy useless here? | At 0.1% fraud, "approve all" is 99.9% accurate. Use PR-AUC, recall@FPR, $ value. |
| You downsampled negatives. Are probabilities still valid? | No. Re-weight by 1/r, or correct the logit by log r, then recalibrate on unsampled validation data. |
| How do you learn about orders you always block? | Random holdout; reject inference; investigator sampling of declines. |
| Labels take 90 days. How do you catch a new attack next week? | Fast proxies (investigator, step-up fails), anomaly detection, emergency rules; retrain with partial labels and a maturity adjustment. |
| Why graph features? | Rings look clean individually; shared devices / cards / addresses expose them. |
| How do you pick the review threshold? | Capacity: sort by expected $ saved per review minute, take the top N that fit capacity. |

**Final checklist:** Customer → Scale (constraints) → Formulation → Data & labels → Features → Models & losses → System sketch → Evaluation & experiments → Trade-offs → Iteration.
