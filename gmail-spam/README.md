# Gmail Spam & Phishing Protection — System Design

> Decide for every incoming email whether to reject it, send it to spam, warn the user, or deliver it, within a fraction of a second, against adversaries who change tactics daily.
> **Depth:** medium. General mechanisms, with a few headline public facts:
> - Google says Gmail blocks **99.9%+** of spam, phishing and malware (Workspace product page).
> - Its **RETVec** text vectorizer improved spam detection by **38%**, cut false positives by **19.4%** and reduced TPU usage by **83%** (Google Security blog, 2023).
> - **Sender requirements** since Feb 2024: SPF/DKIM for all senders; SPF + DKIM + DMARC, one-click unsubscribe and a spam rate below 0.3% for bulk senders (5k+ messages/day).

| Offline: signals, labels & classifiers | Online: one email → decision | Deployment (GCP + AWS) |
|---|---|---|
| ![offline](offline.svg) | ![online](online.svg) | ![deployment](deployment.svg) |

**Clean single-page view** (the whole online path, the decision math and the feedback loops on one light page):

![online-clean](online-clean.svg)

---

## 1. 30-second summary

> "Spam filtering is layered defense with a fast feedback loop. Each layer catches what the previous one missed, cheapest first:
> 1. **At the connection:** IP reputation and rate limits.
> 2. **Authentication:** SPF, DKIM and DMARC prove the sender owns the domain.
> 3. **Parallel analyzers:** a robust text model (resilient to typos and look-alike characters), URL checks against Safe Browsing, attachment scanning with sandboxing for unknown files, and campaign matching against known bad clusters.
> 4. **Ensemble scoring:** an ensemble produces calibrated spam, phishing and malware probabilities, adjusted by the user's own preferences.
> 5. **Decision:** reject, spam, warn or deliver, with thresholds set for a **very low false-positive rate**, because losing a real email is worse than a spam getting through.
>
> User reports update sender reputation within minutes and become training labels. Models retrain often because spammers adapt."

---

## 2. Requirements

**Functional:**
- Classify every message as spam, phishing, malware, promotions or clean.
- Act on it: reject, spam folder, warning banner, tab, inbox.
- Support user feedback (report / rescue), Workspace admin rules, and sender feedback (Postmaster Tools).

**Non-functional:**
| Property | Target (illustrative) |
|---|---|
| Quality | Catch 99.9%+ of bad mail at a very low false-positive rate |
| Latency | Most mail decided in ~200 ms; unknown attachments may take seconds (sandbox) |
| Throughput | Billions of messages per day → ~10⁵ messages/s |
| Adaptivity | Reputation updates in minutes; model retrains frequently |
| Privacy | Automated processing; no routine human reading of user mail |
| Reliability | Queue and retry rather than drop mail; degrade to rules + reputation |

---

## 3. Scale & back-of-envelope

*Assumptions.*

| Quantity | Estimate | Implication |
|---|---|---|
| Messages | ~10–15B/day (incl. spam) → ~150k/s | Cheap layers first; reject most spam at connection time |
| Share that is spam | ~50%+ of incoming | Connection-level reputation saves most compute |
| Content-model calls | ~50k/s after early rejections | Batched on TPU; a small vectorizer matters for cost |
| Sandbox | small share of attachments (unknown, risky types) | Isolated VMs, asynchronous; hold the attachment, not the whole message |
| Reports | millions/day | Streaming aggregation per sender / campaign |

**Takeaway:** order the layers by **cost**. Most bad mail should never reach the expensive models.

---

## 4. Offline components

**Data & signals**
- Message content, headers and authentication results, sender reputation history.
- User feedback (report spam / phishing, not spam, unsubscribe).
- URL and file intelligence (Safe Browsing), sender compliance with the bulk-sender rules.

**Labels**
- **Aggregated user reports:** strong and timely when many users report the same campaign.
- Analyst labels for new phishing and malware; **spam traps** (addresses that only receive spam).
- **Label noise:** users mark wanted newsletters as spam, so weight labels by agreement and sender history.
- **Delayed labels:** a campaign is recognized hours later; re-label past copies and retrain.

**Features & representations**
- A **robust text vectorizer** (RETVec-style, ~200k params) that handles typos, look-alike and invisible characters, feeding a Transformer classifier.
- URL features: domain age, reputation, redirects, look-alikes.
- **Campaign similarity** (near-duplicate fingerprints across recipients).
- Attachment features: type, macros, nesting, sandbox behavior.
- Image text (OCR) and logo impersonation.

**Classifiers (layers)**
- **Rules & authentication:** failed DMARC, known-bad IPs.
- **Reputation models:** IP, domain and sender, updated within minutes.
- **Content model:** spam vs ham.
- **Phishing model:** brand impersonation, credential-harvesting links.
- **Malware:** scanning + sandbox.
- **Personalization:** what this user considers spam.

**Adversarial robustness**
- Character-level and adversarially trained models; fast retraining.
- **Campaign-level actions** (block the whole cluster); rate limits on new senders.
- Several independent layers; red-teaming with generated evasive variants.

**Eval & release**
- **Recall at a fixed low false-positive rate.** Slices: language, business vs consumer, bulk vs 1:1, new senders.
- Shadow scoring; live experiments (report rate, rescue rate, phishing click-through); sender-impact checks; staged rollout.

---

## 5. Online components (one email)

| Step | What | Why |
|---|---|---|
| 1. Edge | MX lookup → TCP load balancer (port 25) → network DDoS protection → SMTP frontend | Accept mail at scale, drop floods |
| 2. SMTP & authentication (~50 ms) | IP reputation, rate limits, PTR, **SPF / DKIM / DMARC**, TLS, bulk-sender rules | Cheapest strong signals; reject the worst at connection time |
| 3. Content & URL analysis | Text model, URL checks (Safe Browsing), attachments (sandbox if unknown), images, campaign match, sender history, in parallel | Catch what authentication can't (compromised but authenticated senders) |
| 4. Policy & rules | Workspace admin rules, allow / block lists, user filters, quarantine | Org and user overrides |
| 5. Ensemble scoring (~30 ms) | Calibrated P(spam), P(phishing), P(malware), category | One comparable score per class |
| 6. Personalize | This user's reports, contacts, newsletter preferences | Spam is partly subjective |
| 7. Decision | Reject / spam folder / inbox + warning / tab / inbox, with per-class thresholds | Different costs per mistake type |
| 8. Deliver | Store, label, banner, **click-time link re-check**, notify | Phishing pages can turn bad after delivery |
| 9. Feedback | Reports and rescues → Pub/Sub → Dataflow → Bigtable reputation in minutes + labels to BigQuery (badge ⑩ in `online.svg`); Postmaster Tools for senders | Closes the adversarial loop |

**Fallbacks:**
- Content model down → rules + reputation.
- Sandbox slow → hold the attachment.
- Store slow → queue and retry (never drop mail).
- Unknown file → warn rather than block.

---

## 6. Deployment (cloud view)

- **Edge:** Cloud DNS (MX, SPF / DKIM / DMARC records), TCP load balancer for SMTP, network DDoS protection, SMTP frontends; users read mail via the HTTPS LB.
- **Serving (GKE, multi-region):**
  - Mail ingest → content analyzers → scoring → decision & policy → delivery; event logger.
  - **TPU pools** for content and phishing models; an **isolated sandbox** (Compute Engine VMs) for unknown attachments; CPU models for reputation and rules.
  - **Stores:** Bigtable (reputation), Memorystore (campaign fingerprints, rate counters), Spanner (mailbox metadata), Cloud Storage (bodies, attachments), Safe Browsing lists, feature store.
- **Feedback & reputation:** Pub/Sub → Dataflow (aggregate reports per sender and campaign) → Bigtable reputation (minutes) + BigQuery; campaign clustering; Postmaster Tools.
- **Threat intel & policy plane:** Safe Browsing crawlers, malware analysis, analyst console, threat-update stream, spam traps, admin and sender policy → published to serving within minutes.
- **Training:** TPU training, adversarial data generation, Model Registry, CI/CD, Vertex AI Pipelines with shadow → rollout.

| GCP | AWS |
|---|---|
| TCP load balancer / SMTP frontends | Network Load Balancer / SES inbound |
| GKE | EKS |
| TPU / Vertex AI | Inferentia or GPU / SageMaker |
| Sandbox VMs | Isolated EC2 / Firecracker |
| Bigtable / Memorystore / Spanner / GCS | DynamoDB / ElastiCache / Aurora / S3 |
| Pub/Sub / Dataflow / BigQuery | Kinesis or MSK / Managed Flink / Redshift or Athena |
| Safe Browsing / threat intel | GuardDuty threat intel + partners |

---

## 7. Key design decisions & trade-offs

| Decision | Choice | Why | Cost |
|---|---|---|---|
| Architecture | **Layered, cheapest first** | Most spam rejected before expensive models | More components to keep consistent |
| Threshold | **Optimize recall at a fixed low false-positive rate** | Losing real mail is worse than missing spam | Some spam gets through |
| Text model | **Robust character-aware vectorizer** | Spammers obfuscate text | Custom tokenizer to maintain |
| Labels | **Aggregated reports + analysts + traps** | Volume + precision + unbiased spam | Report noise (newsletters) |
| Granularity | **Campaign-level actions** | One confirmation blocks thousands of copies | Must avoid over-grouping legitimate bulk mail |
| Personalization | **Per-user adjustments** | Spam is partly subjective | More state; harder evaluation |
| Attachments | **Sandbox only unknown / risky files** | Detonation is expensive and slow | Some delay for those messages |
| Senders | **Authentication + bulk-sender rules** | Makes spoofing and spam costlier at the source | Legitimate senders must comply |

---

## 8. Failure modes & mitigations

| Failure | Mitigation |
|---|---|
| False positive on important mail | Low-FPR thresholds, contacts and allow lists, "not spam" rescue feedback, shadow before rollout |
| New campaign evades filters | Campaign clustering + fast report aggregation + frequent retrains |
| Obfuscated text (typos, homoglyphs) | Robust character-aware vectorizer, adversarial training |
| Compromised legitimate account | Content and behavior signals, not just authentication; sudden volume spikes |
| Link turns malicious after delivery | Click-time link re-check, Safe Browsing updates |
| Report poisoning (fake "not spam" votes) | Weight by reporter reputation; rate-limit votes |
| Model outage | Rules + reputation fallback; queue rather than drop |

---

## 9. Metrics

- **Protection:** spam / phishing / malware catch rate, user report rate (missed spam), phishing click-through rate.
- **Precision:** false-positive rate, "not spam" rescue rate, legitimate-sender complaints.
- **Freshness:** time from first report to campaign block; reputation update lag.
- **System:** delivery latency p99, sandbox queue time, cost per message.

---

## 10. Likely interview questions

1. **Design a spam filter for an email provider at billions of messages a day.** Layered pipeline, cheapest first; ensemble; per-class thresholds; feedback loop.
2. **How do you choose the threshold?** Fix a very low false-positive rate (business choice) and maximize recall; tune per class and slice.
3. **Spammers keep changing their text.** Character-aware robust vectorizer, adversarial training, campaign clustering, frequent retrains.
4. **Labels are noisy (newsletters marked as spam).** Aggregate across users, weight by agreement and reputation, personalize instead of a global label.
5. **How do you detect phishing from an authenticated sender?** Content + URL + brand impersonation + behavior change; click-time link checks.
6. **How do you evaluate safely?** Shadow scoring, recall at fixed FPR by slice, live report / rescue rates, staged rollout.

---

## 11. References

- Google Security blog: *Improving Text Classification Resilience and Efficiency with RETVec* (2023) — https://security.googleblog.com/2023/11/improving-text-classification.html
- *RETVec: Resilient and Efficient Text Vectorizer* — https://arxiv.org/abs/2302.09207
- Gmail email sender guidelines — https://support.google.com/a/answer/81126
- *Gmail introduces new requirements to fight spam* (Google blog) — https://blog.google/products/gmail/gmail-security-authentication-spam-protection/
- Gmail security (99.9% claim) — https://workspace.google.com/products/gmail/
- Google Safe Browsing — https://developers.google.com/safe-browsing
- Workspace: rules to detect harmful attachments — https://support.google.com/a/answer/7676854
