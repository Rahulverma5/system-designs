"""Gmail spam & phishing protection diagrams (medium depth): offline, online, deployment."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pages import (AMBER, CYAN, BLUE, GREEN, EMER, ORANGE, ROSE, PINK, PURPLE, RED, CRIM, SKY, INDIGO, SLATE,  # noqa: E402
                   TEAL, VIOLET, WHITE, YEL, deployment_page, offline_page, online_page, write)

OUT = Path(__file__).resolve().parents[2] / "gmail-spam"


def offline():
    return offline_page(
        "Gmail spam & phishing protection — offline: signals, labels & classifiers",
        "Medium-depth view based on Google's public posts (RETVec, 2023), Gmail sender guidelines (2024) and Safe Browsing docs. "
        "Infra as GCP services, Google-internal equivalents in italics.",
        [
            ("DATA & SIGNALS", "radio", [
                ("mail", "Message content", "subject, body, links, attachments, images,", "language; processed automatically"),
                ("fingerprint", "Headers & authentication", "SPF, DKIM, DMARC results, sending IP,", "routing path, TLS"),
                ("server-cog", "Sender reputation", "history per IP / domain / sender: volume,", "complaint rate, authentication"),
                ("flag", "User feedback", "'Report spam', 'Not spam', 'Report phishing',", "unsubscribes, deletes without reading"),
                ("link", "URL & file intelligence", "Safe Browsing lists of phishing / malware sites,", "file hashes, sandbox results"),
                ("send", "Sender compliance", "bulk senders: authentication, one-click", "unsubscribe, spam rate < 0.3%"),
            ], ["Pub/Sub", "Dataflow", "BigQuery", "Cloud Storage"], "mail pipelines, Colossus"),
            ("LABELS", "tag", [
                ("users", "Aggregated user reports", "many users reporting the same campaign →", "a strong, timely label"),
                ("user-x", "Analyst labels", "security analysts label new phishing /", "malware campaigns"),
                ("inbox", "Spam traps", "addresses that never sign up → anything", "they receive is spam"),
                ("message-circle-warning", "Label noise", "users mark wanted newsletters as spam;", "weight by agreement + sender history"),
                ("clock", "Delayed labels", "campaign recognized hours later → re-label", "past messages, retrain quickly"),
                ("lock", "Privacy", "automated processing; aggregate signals;", "no routine human reading of mail"),
            ], ["Dataflow", "BigQuery"], "labeling tools"),
            ("FEATURES & REPRESENTATIONS", "brain-circuit", [
                ("scan-text", "Robust text vectorizer", "RETVec-style: resilient to typos, look-alike", "and invisible characters (~200k params)"),
                ("text-search", "Text classifier", "Transformer over subject + body", ""),
                ("link", "URL features", "domain age, reputation, redirects,", "look-alike brand domains"),
                ("network", "Campaign similarity", "near-duplicate fingerprints across many", "recipients → campaign clusters"),
                ("paperclip", "Attachment features", "file type, macros, archive nesting,", "sandbox behaviour"),
                ("image", "Image spam", "text inside images (OCR), logo", "impersonation"),
            ], ["TPU", "Vertex AI Feature Store", "Bigtable"], "Borg TPU jobs"),
            ("CLASSIFIERS", "sparkles", [
                ("shield-check", "Rules & authentication", "reject or flag failed DMARC, known-bad IPs,", "policy violations (cheap, first)"),
                ("server-cog", "Reputation models", "sender / IP / domain scores updated", "within minutes"),
                ("text-search", "Content model", "spam vs ham; Google reports RETVec gave +38%", "detection, −19.4% false positives"),
                ("shield-alert", "Phishing model", "brand impersonation, credential-harvest", "pages, urgency language"),
                ("bug", "Malware detection", "attachment scanning + sandbox detonation", "for unknown files"),
                ("user-round", "Personalization", "each user's own preferences (e.g. newsletters", "they consider spam)"),
            ], ["TPU pods", "TF / Keras", "Vertex AI Training"], "TPU training"),
            ("ADVERSARIAL ROBUSTNESS", "shield-alert", [
                ("scan-text", "Obfuscation resistance", "character-level models + adversarial training", "on typos, homoglyphs, hidden text"),
                ("refresh-cw", "Fast retraining", "spammers adapt in hours → frequent model", "and reputation updates"),
                ("network", "Campaign-level action", "block a whole cluster once a few", "copies are confirmed"),
                ("gauge", "Rate limiting", "throttle new / suspicious senders", "at connection time"),
                ("layers", "Defense in depth", "several independent layers, so one", "evasion is not enough"),
                ("swords", "Red-teaming", "generate evasive variants (incl. with", "LLMs) to test the filters"),
            ], ["TPU", "Vertex AI", "BigQuery"], "abuse-fighting teams"),
            ("EVAL & RELEASE", "rocket", [
                ("flask-conical", "Precision first", "false positives (lost real mail) are costly →", "recall at a fixed low false-positive rate"),
                ("message-circle-warning", "Slices", "languages, business vs consumer mail,", "bulk vs one-to-one, new senders"),
                ("eye-off", "Shadow scoring", "new model scores live traffic without", "acting; compare decisions"),
                ("split", "Live experiments", "report-spam rate, 'not spam' rescues,", "phishing click-through"),
                ("users", "Sender impact", "check that legitimate bulk senders are not", "suddenly blocked"),
                ("rocket", "Staged rollout", "canary → ramp; fast rollback", ""),
            ], ["Vertex AI Model Registry", "BigQuery", "Dataflow"], "experiment platform"),
        ],
        ["signals", "labels", "features · campaigns · labels", "scores", "models", "deploy → live mail"],
        ("ADVERSARIAL FEEDBACK LOOP", "refresh-cw", [
            ("flag", "User reports", ["reports and rescues arrive", "within minutes"]),
            ("server-cog", "Reputation updates", ["sender scores shift as", "complaints arrive"]),
            ("refresh-cw", "Frequent retrains", ["content models track new", "spam tactics"]),
            ("send", "Sender rules", ["authentication + unsubscribe", "rules raise the bar"]),
            ("swords", "Attackers adapt", ["new obfuscation and", "campaigns every day"]),
        ]),
        "Sources: Google Security blog on RETVec (2023), RETVec paper, Gmail email sender guidelines, Gmail 2024 sender-requirements post, "
        "Safe Browsing docs. Details beyond these are assumptions.",
    )


def online():
    return online_page({
        "title": "Gmail — online: one incoming email → inbox, spam or blocked",
        "sub": ["Connection checks → authentication → layered classifiers → decision,", "well under a second for most mail · numbers illustrative."],
        "legend": [(1, "SMTP accept → authenticate"), (2, "authenticated → analyzers"), (3, "signals → policy & rules"),
                   (4, "features → ensemble scoring"), (5, "scores → personalize"), (6, "adjusted → per-class decision"),
                   (7, "verdict → deliver"), (8, "delivered → feedback"), (9, "users report spam / rescue"),
                   (10, "reports → reputation (min)")],
        "feedback_bus": "reports → Pub/Sub → Dataflow → Bigtable reputation (minutes) · labels → BigQuery",
        "funnel": [("SMTP connections", "billions / day"), ("accepted", "after IP / rate checks"), ("authenticated", "SPF · DKIM · DMARC"),
                   ("scored", "spam · phish · malware"), ("decided", "inbox / spam / warn"), ("feedback", "reports → labels")],
        "frame": ("MAIL PROTECTION SERVING · GKE (BORG) · MULTI-REGION", "gcp:gke"),
        "surfaces": [("mail", "Gmail", ["consumer inbox,", "web + apps"]),
                     ("inbox", "Workspace", ["business mail with", "admin policies"]),
                     ("layers", "Tabs", ["Primary, Promotions,", "Updates, Spam"]),
                     ("mail-warning", "Warning banners", ["'this message seems", "dangerous'"]),
                     ("send", "Senders", ["Postmaster Tools,", "bounce codes"]),
                     ("smartphone", "IMAP / API clients", ["same decisions via", "other clients"])],
        "surfaces_foot": "web · Android · iOS · SMTP",
        "edge": [("MX", "Cloud DNS records"), ("LB", "TCP load balancer :25"), ("TLS", "encrypted transport"),
                 ("rate", "per-IP limits"), ("DDoS", "network protection"), ("web", "HTTPS LB for users"), ("route", "nearest region")],
        "edge_pills": [["Cloud DNS", "Cloud LB"], ["Cloud Armor"]],
        "edge_alt": ("aws:elastic-load-balancing", "Route 53 · NLB · Shield"),
        "row_a": (
            {"label": "SMTP & AUTHENTICATION", "icon": "fingerprint", "c1": CYAN, "c2": BLUE,
             "bullets": [("IP rep", "reject known-bad IPs"), ("rate", "throttle bursts"), ("PTR", "reverse DNS check"),
                         ("SPF", "sender IP allowed?"), ("DKIM", "signature valid?"), ("DMARC", "From domain aligned?"),
                         ("TLS", "encrypted?"), ("bulk", "sender rules met?")],
             "pills": ["Bigtable", "Memorystore"], "foot": "≈ 50 ms"},
            {"label": "CONTENT & URL ANALYSIS", "icon": "scan-text", "c1": ORANGE, "c2": ROSE,
             "tiles": [("text-search", "Text model", ["robust vectorizer +", "Transformer over", "subject + body"]),
                       ("link", "URL checks", ["Safe Browsing lists,", "domain reputation,", "look-alikes"]),
                       ("paperclip", "Attachments", ["type, macros, archives;", "unknown files →", "sandbox"]),
                       ("image", "Images", ["OCR text in images,", "logo impersonation"]),
                       ("network", "Campaign match", ["near-duplicate of a", "known campaign?"]),
                       ("server-cog", "Sender history", ["volume spikes,", "complaint rate"])],
             "foot": "analyzers run in parallel; most mail finishes in tens of ms · sandbox only for risky files"},
            {"label": "POLICY & RULES", "icon": "shield-check", "c1": RED, "c2": CRIM,
             "bullets": [("admin", "Workspace rules"), ("allow", "contacts, safe senders"), ("block", "user / admin blocks"),
                         ("quarantine", "admin review queue"), ("filters", "user filters"), ("legal", "compliance holds"),
                         ("unsub", "honoured unsubscribes"), ("cost", "≈ 5 ms")],
             "foot": "→ overrides + constraints"},
        ),
        "row_b": [
            {"label": "ENSEMBLE SCORING", "icon": "brain-circuit", "c1": PINK, "c2": PURPLE,
             "formula": ["z = Σₖ wₖ · logit(pₖ)  per class", "p = σ(a·z + b)   Platt-calibrated"],
             "bullets": [("spam", "P(spam)"), ("phish", "P(phishing)"), ("malware", "P(malware)"),
                         ("promo", "category: promotions?"), ("combine", "layers → calibrated scores"), ("serving", "batched on TPU / CPU")],
             "pills": ["Cloud TPU", "GKE (CPU)", "Bigtable"], "foot": "≈ 30 ms"},
            {"label": "PERSONALIZE", "icon": "user-round", "c1": VIOLET, "c2": PURPLE,
             "bullets": [("history", "this user's reports"), ("contacts", "known correspondents"), ("prefs", "newsletters wanted?"),
                         ("org", "Workspace org signals")],
             "formula": ["τᵤ = τ + Δ(user)", "Δ small, bounded:", "never overrides phish"],
             "pills": ["Bigtable", "Spanner"], "foot": "≈ 5 ms"},
            {"label": "DECISION", "icon": "scale", "c1": AMBER, "c2": "#f97316",
             "formula": ["phish ≥ τ_p → warn", "spam  ≥ τᵤ  → folder", "τ: recall @ FPR cap"],
             "bullets": [("reject", "at SMTP (worst)"), ("spam", "spam folder"), ("warn", "inbox + banner"),
                         ("tab", "Promotions / Updates"), ("inbox", "clean")],
             "pills": ["GKE", "Memorystore"], "foot": "per-class thresholds"},
            {"label": "DELIVER", "icon": "inbox", "c1": GREEN, "c2": EMER,
             "bullets": [("store", "mailbox + labels"), ("banner", "phishing warning"), ("links", "click-time re-check"),
                         ("notify", "push to apps"), ("log", "decision + scores")],
             "pills": ["Spanner", "GCS", "FCM"], "foot": "≈ 10 ms"},
        ],
        "row_c": [
            {"label": "USER FEEDBACK", "icon": "flag", "c1": TEAL, "c2": "#0ea5e9",
             "bullets": [("report", "'Report spam / phishing'"), ("rescue", "'Not spam'"), ("unsub", "one-click unsubscribe"),
                         ("aggregate", "votes per sender / campaign"), ("reputation", "→ scores in minutes"), ("labels", "→ training data")],
             "pills": ["Pub/Sub", "Dataflow"]},
            {"label": "SENDER FEEDBACK", "icon": "send", "c1": SKY, "c2": INDIGO,
             "bullets": [("postmaster", "spam rate, auth results"), ("codes", "SMTP rejection reasons"), ("rules", "bulk sender requirements"),
                         ("limit", "keep spam rate < 0.3%"), ("unsub", "honour within 2 days"), ("effect", "better senders → less spam")],
             "pills": ["BigQuery", "Pub/Sub"]},
            {"label": "LATENCY & FALLBACKS", "title": "≈ 200 ms p99 per message (sandbox excluded)",
             "segs": [(50, "auth", CYAN), (60, "analyze", ORANGE), (5, "", RED), (30, "score", PINK), (10, "", AMBER), (45, "store", SLATE)],
             "fallbacks": [("model down", "→ rules + reputation"), ("sandbox slow", "→ hold file"), ("store slow", "→ queue + retry"),
                           ("unknown file", "→ warn, not block")]},
        ],
        "right": [
            ("REPUTATION", "gcp:bigtable", CYAN, [("Bigtable", "IP / domain / sender scores"), ("counters", "volume, complaints"),
                                                  ("updates", "within minutes"), ("TTL", "decays over time")], ("aws:amazon-dynamodb", "DynamoDB")),
            ("URL & FILE INTEL", "shield-alert", ORANGE, [("Safe Browsing", "phishing / malware lists"), ("hashes", "known-bad files"),
                                                          ("sandbox", "detonate unknown files")], ("aws:amazon-guardduty", "GuardDuty")),
            ("MODEL SERVERS", "gcp:cloud-tpu", PINK, [("TPU", "content + phishing models"), ("CPU", "reputation, rules"),
                                                      ("batching", "many messages per call"), ("rollout", "canary by version")], ("aws:amazon-sagemaker-ai", "SageMaker · Inf2")),
            ("CAMPAIGN STORE", "gcp:memorystore", VIOLET, [("fingerprints", "recent campaigns"), ("verdicts", "known bad clusters"),
                                                           ("TTL", "hours to days")], ("aws:amazon-elasticache", "ElastiCache")),
            ("MAILBOX STORE", "gcp:cloud-spanner", AMBER, [("Spanner", "mailbox metadata, labels"), ("GCS", "bodies, attachments"),
                                                           ("encryption", "at rest + in transit")], ("aws:amazon-aurora", "Aurora + S3")),
            ("EXPERIMENTS", "split", GREEN, [("A/B", "per-user hashing"), ("guardrails", "false-positive rate"),
                                            ("monitoring", "Cloud Monitoring")], ("aws:amazon-cloudwatch", "AppConfig flags")),
        ],
        "arrows": {3: "signals", 4: "features", 5: "scores", 6: "adjusted", 7: "verdict", 8: "delivered", 9: "reports"},
    })


def deployment():
    return deployment_page({
        "title": "Gmail spam & phishing protection — deployment on Google Cloud",
        "sub": "Official GCP icons per service, AWS equivalent (≈) under each tile. Badges: ①–④ incoming mail path · ⑤–⑥ feedback → reputation · "
               "⑦ threat intel · ⑧ rules publish · ⑨ training · ⑩ deploy.",
        "edge": ("SENDERS, USERS & EDGE", "globe", WHITE, [
            ("send", "Sending servers", ["other mail providers,", "bulk senders, spammers"], None),
            ("gcp:cloud-dns", "Cloud DNS", ["MX records; SPF / DKIM /", "DMARC lookups"], ("aws:amazon-route-53", "Route 53")),
            ("gcp:cloud-load-balancing", "TCP load balancer", ["SMTP on port 25,", "per-IP limits"], ("aws:elastic-load-balancing", "Network Load Balancer")),
            ("gcp:cloud-armor", "Network protection", ["DDoS + connection floods;", "Cloud Armor for web"], ("aws:aws-shield", "AWS Shield")),
            ("mail", "SMTP frontends", ["accept connections, TLS,", "authentication checks"], ("aws:amazon-simple-email-service", "SES inbound")),
            ("smartphone", "Users (web / apps)", ["read mail via HTTPS LB;", "report spam / phishing"], None),
        ]),
        "serving": ("MAIL PROTECTION SERVING · GKE (BORG) · MULTI-REGION", "gcp:gke", [
            (0, 0, "gcp:cloud-spanner", "Spanner", ["mailbox metadata, labels,", "user settings"], ("aws:amazon-aurora", "Aurora / DynamoDB")),
            (1, 0, "gcp:memorystore", "Memorystore", ["campaign fingerprints,", "rate-limit counters"], ("aws:amazon-elasticache", "ElastiCache")),
            (0, 1, "shield-alert", "Safe Browsing lists", ["phishing / malware URLs,", "file hashes"], ("aws:amazon-guardduty", "GuardDuty threat intel")),
            (1, 1, "gcp:vertexai", "Feature Store", ["sender + domain features", "for scoring"], ("aws:amazon-sagemaker-ai", "SageMaker Feature Store")),
            (0, 2, "gcp:cloud-storage", "Cloud Storage", ["message bodies,", "attachments, models"], ("aws:amazon-simple-storage-service", "S3")),
            (1, 2, "gcp:bigtable", "Bigtable", ["IP / domain / sender", "reputation, complaints"], ("aws:amazon-dynamodb", "DynamoDB")),
        ], [
            ("gcp:cloud-tpu", "TPU pools: content models", ["text, phishing and image models; batched across",
                                                            "many messages · internal: Borg TPU"], ("aws:amazon-ec2", "EC2 Inf2 / GPU on EKS")),
            ("gcp:compute-engine", "Attachment sandbox", ["isolated VMs open unknown files and watch",
                                                          "behaviour; only for risky attachments"], ("aws:amazon-ec2", "isolated EC2 / Firecracker")),
            ("gcp:vertexai", "Reputation & rules models", ["light CPU models for sender reputation and",
                                                           "authentication-based rules"], ("aws:amazon-sagemaker-ai", "SageMaker endpoints")),
        ], [
            (5, 0, "workflow", "Mail ingest", ["SMTP accept, authentication,", "fan-out to analyzers"]),
            (4, 0, "scan-text", "Content analyzers", ["text, URLs, images,", "campaign match"]),
            (4, 1, "brain-circuit", "Scoring service", ["ensemble → spam / phish /", "malware scores"]),
            (5, 1, "scale", "Decision & policy", ["thresholds, admin rules,", "personalization"]),
            (4, 2, "inbox", "Delivery service", ["store, label, banner,", "notify apps"]),
            (5, 2, "radio", "Event logger", ["decision + scores +", "feedback → Pub/Sub"]),
        ]),
        "events": ("FEEDBACK & REPUTATION", "gcp:pubsub", YEL, [
            ("gcp:bigquery", "→ BigQuery", ["decisions + reports for", "training and analysis"], ("aws:amazon-redshift", "Redshift / Athena")),
            ("gcp:bigtable", "→ Bigtable reputation", ["sender scores updated", "within minutes"], ("aws:amazon-dynamodb", "DynamoDB")),
            ("gcp:dataflow", "Dataflow", ["aggregate reports per sender", "and campaign; cluster copies"], ("aws:amazon-managed-service-for-apache-flink", "Managed Flink")),
            ("gcp:pubsub", "Pub/Sub", ["delivery events, user", "reports, rescues"], ("aws:amazon-kinesis-data-streams", "Kinesis / MSK")),
            ("network", "Campaign clustering", ["near-duplicate grouping", "across recipients"], ("aws:amazon-emr", "EMR")),
            ("send", "Postmaster Tools", ["spam rate + auth stats", "back to senders"], ("aws:amazon-simple-email-service", "SES reputation dashboard")),
        ]),
        "plane": ("THREAT INTEL & POLICY PLANE", "shield-alert", PINK, [
            ("globe", "Safe Browsing crawlers", ["find phishing / malware", "sites on the web"], ("aws:amazon-guardduty", "GuardDuty / partners")),
            ("bug", "Malware analysis", ["static + dynamic analysis", "of new file families"], ("aws:aws-security-hub", "Security Hub + partners")),
            ("user-x", "Analyst console", ["review new campaigns,", "label, push blocks"], ("aws:amazon-sagemaker-ai", "SageMaker Ground Truth")),
            ("gcp:pubsub", "Threat updates", ["new bad URLs, hashes,", "senders → stream"], ("aws:amazon-simple-queue-service", "SQS")),
            ("inbox", "Spam traps", ["unused addresses that", "only receive spam"], ("aws:amazon-simple-email-service", "SES receipt rules")),
            ("shield-check", "Admin & sender policy", ["Workspace rules, bulk", "sender requirements"], ("aws:amazon-workmail", "WorkMail rules")),
        ]),
        "training": ("TRAINING & EVAL (TPU)", "gcp:cloud-tpu", ORANGE, [
            ("gcp:cloud-storage", "Training data", ["labelled messages (aggregated", "reports, analysts, traps)"], ("aws:amazon-simple-storage-service", "S3")),
            ("gcp:cloud-tpu", "TPU training", ["content + phishing models;", "frequent retrains"], ("aws:amazon-ec2", "EC2 Trn2 / GPU")),
            ("swords", "Adversarial data", ["obfuscated + generated", "variants for robustness"], ("aws:amazon-bedrock", "Bedrock (variant generation)")),
            ("gcp:vertexai", "Model Registry", ["versions + false-positive", "reports per slice"], ("aws:amazon-sagemaker-ai", "SageMaker Model Registry")),
            ("gcp:cloud-build", "CI/CD", ["Cloud Build + Artifact Registry", "+ canary deploys"], ("aws:aws-codepipeline", "CodePipeline + ECR")),
            ("gcp:vertexai", "Vertex AI Pipelines", ["data → train → shadow →", "rollout"], ("aws:amazon-sagemaker-ai", "SageMaker Pipelines")),
        ]),
        "ops": ("OPS, EXPERIMENTS & GOVERNANCE", "gcp:cloud-monitoring", SLATE, [
            ("gcp:cloud-monitoring", "Cloud Monitoring", ["spam caught, false-positive", "rate, delivery latency"], ("aws:amazon-cloudwatch", "CloudWatch")),
            ("gcp:trace", "Logging + Trace", ["per-message decision", "traces"], ("aws:aws-x-ray", "X-Ray")),
            ("split", "A/B experiments", ["per-user; report + rescue", "rates as guardrails"], None),
            ("gcp:data-loss-prevention-api", "Privacy", ["automated processing,", "retention, access controls"], ("aws:amazon-macie", "Macie")),
            ("gcp:identity-and-access-management", "Security", ["IAM, VPC-SC, CMEK,", "encryption at rest"], ("aws:aws-identity-and-access-management", "IAM + KMS")),
            ("refresh-cw", "Resilience", ["multi-region; queue mail", "rather than drop it"], ("aws:aws-global-accelerator", "multi-region")),
        ]),
        "labels": {"events": "decisions + reports", "counters": "reputation", "plane_up": "threat updates",
                   "gutter": "policy + blocklists → serving (minutes)", "examples": "labels", "deploy": "deploy models · rules"},
    })


if __name__ == "__main__":
    png = "/tmp/claude-1000/-home-rahul-projects/21dee9c8-0346-45b2-bb8a-d856b36b7bd4/scratchpad" if "--png" in sys.argv else None
    write(OUT, [("offline", offline(), 1440), ("online", online(), 1500), ("deployment", deployment(), 1520)], png)
