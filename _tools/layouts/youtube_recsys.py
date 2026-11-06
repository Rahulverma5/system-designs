"""YouTube recommendations diagrams, neon style: offline (data + training), online (serving funnel), deployment (GCP)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neon import DIM, MONO, TXT, Neon  # noqa: E402
from render_png import svg_to_png  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "youtube-recsys"

ORANGE, ROSE = "#fb923c", "#f43f5e"
VIOLET, PURPLE = "#c084fc", "#8b5cf6"
CYAN, BLUE = "#22d3ee", "#3b82f6"
GREEN, EMER = "#4ade80", "#10b981"
AMBER, ORG2 = "#f59e0b", "#f97316"
RED, CRIM = "#f87171", "#e11d48"
PINK = "#e879f9"
SKY, INDIGO = "#38bdf8", "#6366f1"
TEAL = "#2dd4bf"
YEL = "#facc15"
SLATE, SLATE2 = "#94a3b8", "#64748b"
WHITE = "#e5e7eb"


# --------------------------------------------------------------------------- offline
def offline():
    s = Neon(1900, 1440)
    s.text(24, 46, "YouTube recommendations — offline: data, models & training", 26, TXT, 700)
    s.text(24, 72, "From YouTube / Google DeepMind publications (2016–2025): Gemini-based LRM / PLUM with Semantic IDs, two-tower retrieval, "
                   "MMoE ranking. Infra as GCP services, Google-internal equivalents in italics.", 13.5, DIM)

    def col(x, y, label, icon, c1, c2, rows, pills, internal):
        s.card(x, y, 580, 510, c1, c2, label, icon)
        for j, (ic, t, l1, l2) in enumerate(rows):
            s.row(x + 16, y + 62 + j * 62, ic, t, [l1, l2], c1)
        s.pills(x + 16, y + 442, pills, c1, label="GCP")
        s.text(x + 16, y + 490, f"internal: {internal}", 11.5, DIM, italic=True)

    col(40, 110, "DATA & LOGGING", "radio", SLATE, "#60a5fa", [
        ("activity", "Engagement events", "impressions with position, clicks, watch time, % watched,",
         "Shorts swipes & skips, likes, shares, comments, subscribes"),
        ("thumbs-down", "Negative feedback", "dislike, 'Not interested', 'Don't recommend channel',",
         "fast skips, low survey ratings"),
        ("star", "Satisfaction surveys", "sampled in-app 1–5★ ratings after a watch",
         "→ ground truth for 'valued watch time'"),
        ("clapperboard", "Uploads & metadata", "video frames, audio, title, description, ASR transcript,",
         "captions, channel, upload time, language"),
        ("shield-check", "Quality / policy labels", "human raters: authoritative (news, science), borderline,",
         "age-appropriateness; policy removals"),
        ("search", "Context logs", "search queries, surface (Home / Watch Next / Shorts),",
         "device, locale, time of day"),
    ], ["Pub/Sub", "Dataflow", "BigQuery", "Cloud Storage"], "Flume / MillWheel, Dremel / Procella, Colossus")

    col(670, 110, "FEATURES & LABELS", "table-2", CYAN, BLUE, [
        ("workflow", "Streaming features", "session + recent-watch features updated within seconds",
         "(Dataflow streaming → Bigtable)"),
        ("history", "User history", "last ~100+ watches as a Semantic-ID sequence,",
         "subscriptions, topic affinities, search history"),
        ("git-merge", "Label joins", "join impressions ↔ watches ↔ surveys; wait for delayed labels;",
         "point-in-time-correct features (no leakage)"),
        ("star", "Satisfaction model", "predicts survey score for every watch (only a sample is",
         "surveyed) → 'valued watch time' training label"),
        ("eye-off", "Bias handling", "log position + surface for a position-bias tower;",
         "logQ correction so popular videos aren't over-sampled"),
        ("database", "Feature store", "one feature definition used offline and online",
         "→ no train / serve skew"),
    ], ["Dataflow", "Vertex AI Feature Store", "Bigtable", "BigQuery"], "Flume, Bigtable, Dremel")

    col(1300, 110, "CONTENT UNDERSTANDING", "brain-circuit", VIOLET, PURPLE, [
        ("film", "Multimodal encoder", "video frames + audio + title / description / transcript",
         "→ one content embedding per video"),
        ("hash", "Semantic IDs (RQ-VAE)", "residual-quantize the embedding into hierarchical tokens,",
         "e.g. A228 B204 C196 D413 — coarse topic → specific video"),
        ("layers", "SID-v2 tokenizer", "multi-resolution codebooks (2048 → 1024 → …) + co-watch",
         "contrastive loss so co-watched videos share prefixes"),
        ("sparkles", "Cold start", "a brand-new upload gets SIDs from content alone",
         "→ recommendable within hours, before any watches"),
        ("shield-ban", "Policy & quality classifiers", "borderline, authoritative, age-restricted,",
         "spam / clickbait scores used as features and filters"),
        ("refresh-cw", "Refresh cadence", "embed + tokenize every new upload continuously;",
         "retrain the tokenizer rarely (IDs must stay stable)"),
    ], ["TPU", "Vertex AI Pipelines", "Dataflow", "Cloud Storage"], "Borg TPU jobs, Colossus")

    col(40, 690, "RETRIEVAL MODELS", "sparkles", ORANGE, ROSE, [
        ("gem", "LRM / PLUM (Gemini-based)", "Gemini checkpoint (small MoE / Flash-class) → continued",
         "pre-training → fine-tune; generates video Semantic IDs"),
        ("message-square", "CPT stage 1: text ↔ SID", "'bilingual' model: SID → title / channel / topics and back",
         "(synthetic text–SID pairs)"),
        ("history", "CPT stage 2: watch sequences", "masked prediction over users' SID watch histories",
         "→ learns which videos are watched together"),
        ("target", "Fine-tune per surface", "prompt = user + context video + history → next SIDs",
         "(Home, Watch Next, Shorts, search, music)"),
        ("combine", "Two-tower retrieval", "user tower · video tower, in-batch softmax with",
         "logQ sampling-bias correction; ANN-servable"),
        ("thumbs-down", "Not-to-recommend loss", "learns from dislikes / dismissals, not only positives",
         "→ feed responds when users push back"),
    ], ["TPU v5p / Trillium", "JAX", "Vertex AI Training"], "Pathways on TPU pods")

    col(670, 690, "RANKING & VALUE MODELS", "list-ordered", PINK, PURPLE, [
        ("split", "Multitask MMoE ranker", "shared experts + per-task gates; predicts click, watch time,",
         "like, dislike, share, P(survey ≥ 4★), dismiss"),
        ("eye-off", "Shallow position tower", "absorbs position / selection bias during training;",
         "dropped at serving time"),
        ("combine", "Feature crosses (DCN-V2)", "explicit user × video × context crosses",
         "on top of embeddings + dense features"),
        ("hash", "Semantic-ID features", "SIDs replace random hashed video IDs → new and rare",
         "videos share parameters with similar content"),
        ("sliders-horizontal", "Value model", "weighted sum of task predictions → one score",
         "(valued watch time + satisfaction − negatives)"),
        ("dice-5", "RL & exploration", "off-policy REINFORCE, long-term surrogate rewards,",
         "neural-linear bandit exploration for fresh content"),
    ], ["TPU pods", "TF Recommenders / JAX", "Vertex AI Training"], "TFX on Borg / TPU")

    col(1300, 690, "EVAL & RELEASE", "rocket", GREEN, EMER, [
        ("flask-conical", "Offline eval", "retrieval recall@K; ranker AUC, normalized entropy,",
         "calibration; predicted satisfaction"),
        ("scan-search", "Counterfactual & responsiveness", "off-policy evaluation on logged data; simulate",
         "'Not interested' → does the feed actually change?"),
        ("shield-check", "Responsibility checks", "borderline exposure ↓, authoritative sources ↑ for news,",
         "teen well-being guardrails"),
        ("split", "Live A/B + long holdbacks", "watch time, DAU, survey satisfaction, retention;",
         "long-term holdback groups measured for weeks"),
        ("package", "Release artifacts", "model → registry; ScaNN index rebuild; LRM batch table",
         "(top ~20M videos daily → Bigtable)"),
        ("rocket", "Staged rollout", "canary → percentage ramp; auto-rollback on",
         "guardrail regressions"),
    ], ["Vertex AI Model Registry", "Vector Search", "Bigtable"], "A/B platform, Monarch")

    # flow
    s.conn("M620 365 H668", SLATE, "events", (644, 355))
    s.conn("M1250 365 H1298", CYAN, "features", (1274, 355))
    s.conn("M1590 620 C1590 662 330 646 330 688", VIOLET, "SIDs · embeddings · labels", (960, 657))
    s.conn("M620 945 H668", ORANGE, "SIDs", (644, 935))
    s.conn("M1250 945 H1298", PINK, "models", (1274, 935))
    s.conn("M1590 1200 V1248", GREEN, "deploy → live traffic", (1602, 1229), anchor="start")
    s.conn("M140 1248 V1224 H20 V365 H38", YEL, dashed=True)
    s.vtext(20, 800, "new logs → retrain", 12, "#e5e7eb")

    s.card(40, 1250, 1840, 150, YEL, AMBER, "CONTINUOUS TRAINING & FEEDBACK", "refresh-cw")
    fb = [("refresh-cw", "Ranker: continuous", ["trains on fresh logs; new weights", "pushed every few hours"]),
          ("gem", "LRM: fast CPT", ["continued pre-training on hours–days", "cadence, not months like general LLMs"]),
          ("flame", "Fresh-content funnel", ["new uploads get dedicated retrieval", "+ exploration traffic"]),
          ("dice-5", "Exploration pays off", ["exploring grows the creator corpus", "→ better long-term value"]),
          ("star", "Recalibrate value", ["surveys + negative feedback re-tune", "the value-model weights"])]
    for i, (ic, t, d) in enumerate(fb):
        s.tile(56 + i * 365, 1300, 350, 84, ic, t, d, YEL)
    s.text(24, 1428, "Sources: PLUM (arXiv 2510.07784), LRM talk (AI Engineer 2025), MMoE ranking (RecSys 2019), sampling-bias two-tower (RecSys 2019), "
                     "negative feedback (RecSys 2023), surrogates (KDD 2022), exploration (WSDM 2024). Counts and cadences are approximate.", 11.5, DIM)
    return s.render()


# --------------------------------------------------------------------------- online
def online():
    s = Neon(1900, 1470)
    s.text(24, 46, "YouTube recommendations — online: serving one Home feed request", 26, TXT, 700)
    s.text(24, 72, "Retrieve → filter → rank → re-rank in ≈150 ms p99 (illustrative).", 13.5, DIM)
    s.text(24, 92, "Microservices on GKE (Borg); models on TPU.", 13.5, DIM)

    # funnel
    s.card(560, 100, 1316, 205, SLATE, SLATE2, "FUNNEL · ILLUSTRATIVE COUNTS", "list-filter")
    stages = [("corpus", "~10B+ videos", SLATE, 112), ("candidates", "~10k", ORANGE, 92), ("after filters", "~2k", RED, 76),
              ("pre-ranked", "~500", AMBER, 62), ("ranked + valued", "~500 scored", PINK, 50), ("shown", "~20–40", GREEN, 38)]
    for i, (name, cnt, c, h) in enumerate(stages):
        x = 590 + i * 212
        s.parts.append(f'<rect x="{x}" y="{218 - h / 2}" width="200" height="{h}" rx="10" fill="{c}" fill-opacity="0.16" '
                       f'stroke="{c}" stroke-width="1.6" filter="url(#gS)"/>')
        s.text(x + 100, 224, cnt, 15, TXT, 700, anchor="middle")
        s.text(x + 100, 292, name, 12, DIM, 500, anchor="middle")
        if i < 5:
            s.conn(f"M{x + 202} 218 H{x + 210}", c)

    s.frame(270, 330, 1230, 1120, AMBER, "SERVING · GKE (BORG) · MULTI-REGION", "server-cog")

    # surfaces + edge
    s.card(24, 340, 222, 680, WHITE, SLATE, "SURFACES", "monitor-play")
    surf = [("house", "Home", ["personalized feed", "on app open"]), ("play", "Watch Next", ["seeded by the", "current video"]),
            ("clapperboard", "Shorts", ["vertical feed;", "swipe / skip signals"]), ("search", "Search", ["query relevance +", "personalization"]),
            ("bell", "Subscriptions", ["subs feed +", "notifications"]), ("music", "YouTube Music", ["songs, mixes,", "radio"])]
    for i, (ic, t, d) in enumerate(surf):
        s.row(40, 400 + i * 98, ic, t, d, WHITE)
    s.text(40, 1000, "Web · Android · iOS · TV", 11.5, DIM)
    s.card(24, 1060, 222, 390, SKY, SLATE, "EDGE", "router")
    s.bullets(40, 1120, [("DNS", "Cloud DNS, anycast"), ("LB", "global HTTPS LB (GFE)"), ("WAF", "Cloud Armor"),
                         ("CDN", "thumbnails, video"), ("proto", "gRPC, HTTP/2, QUIC"), ("auth", "OAuth tokens"),
                         ("route", "nearest healthy region")], SKY, gap=26)

    # row A
    s.card(290, 350, 270, 360, CYAN, BLUE, "REQUEST CONTEXT", "user-round")
    s.bullets(306, 410, [("user", "id, locale, age band"), ("device", "app, OS, network"), ("surface", "Home / Watch Next / Shorts"),
                         ("seed", "current video (Watch Next)"), ("history", "last ~100 SIDs + % watched"),
                         ("session", "last swipes / skips (live)"), ("subs", "subscribed channels"), ("time", "hour, weekday")], CYAN, gap=24)
    s.pills(306, 618, ["Bigtable", "Memorystore", "Spanner"], CYAN)
    s.text(306, 676, "feature fetch ≈ 10–15 ms", 11.5, DIM)

    s.card(600, 350, 580, 360, ORANGE, ROSE, "CANDIDATE GENERATION", "sparkles")
    cands = [("sparkles", "Generative (LRM)", ["Gemini-based PLUM model", "beam-decodes Semantic IDs", "→ videos (TPU)"]),
             ("combine", "Two-tower ANN", ["user embedding →", "ScaNN top-K over", "video embeddings"]),
             ("table-2", "LRM batch table", ["seed video → recs,", "precomputed daily", "(Bigtable lookup)"]),
             ("bell", "Subscriptions", ["new uploads from", "subscribed channels"]),
             ("flame", "Fresh & explore", ["new-upload funnel +", "bandit exploration"]),
             ("trending-up", "Co-watch & trending", ["co-visitation graph,", "local & trending lists"])]
    for i, (ic, t, d) in enumerate(cands):
        s.tile(616 + (i % 3) * 188, 400 + (i // 3) * 128, 176, 118, ic, t, d, ORANGE)
    s.text(616, 680, "6 sources in parallel → ~10k merged & deduped · ≈ 30–40 ms", 12, DIM)

    s.card(1220, 350, 260, 360, RED, CRIM, "FILTERS", "shield-ban")
    s.bullets(1236, 410, [("dedupe", "across sources"), ("seen", "recently watched"), ("policy", "removed, age-gated"),
                          ("rights", "geo / copyright blocks"), ("user", "'not interested'"), ("borderline", "no proactive recs"),
                          ("quality", "spam / clickbait"), ("cost", "≈ 5 ms, mostly rules")], RED, gap=24)
    s.pills(1236, 618, ["Policy service"], RED)
    s.text(1236, 676, "~10k → ~2k", 11.5, DIM)

    # row B
    s.card(290, 770, 230, 360, AMBER, ORG2, "PRE-RANKER", "list-filter")
    s.bullets(306, 830, [("model", "light MLP / dot-product"), ("in", "~2k candidates"), ("out", "top ~500"),
                         ("cost", "µs per item"), ("goal", "approximate the ranker"), ("trained", "distilled from ranker")], AMBER, gap=24)
    s.pills(306, 1040, ["TPU / CPU"], AMBER)
    s.text(306, 1096, "≈ 10 ms", 11.5, DIM)

    s.card(560, 770, 440, 360, PINK, PURPLE, "HEAVY RANKER · MMOE", "brain-circuit")
    s.bullets(576, 830, [("inputs", "user × video × context, SIDs, history"), ("experts", "shared MLP experts + per-task gates"),
                         ("crosses", "DCN-V2 feature-cross layers"), ("bias", "position tower (training only)"),
                         ("serving", "~500 items in one batched TPU call"), ("updates", "continuous training, frequent pushes")], PINK, gap=24)
    s.pills(576, 985, ["click", "watch time", "like", "dislike"], PINK, label="HEADS")
    s.pills(628, 1012, ["share", "survey ★", "dismiss"], PINK)
    s.pills(576, 1052, ["TPU serving"], PINK)
    s.text(576, 1106, "≈ 40 ms p99", 11.5, DIM)

    s.card(1040, 770, 220, 360, VIOLET, PURPLE, "VALUE MODEL", "sliders-horizontal")
    s.text(1056, 836, "score = Σ wᵢ · pᵢ", 14, VIOLET, 700, font=MONO)
    s.bullets(1056, 872, [("+", "valued watch time"), ("+", "pred. satisfaction"), ("−", "dislike / dismiss"),
                          ("×", "authoritative boost"), ("×", "borderline demote"), ("w", "set via A/B tests")], VIOLET, gap=24)
    s.text(1056, 1096, "≈ 2 ms", 11.5, DIM)

    s.card(1290, 770, 190, 360, GREEN, EMER, "RE-RANK", "layout-grid")
    s.bullets(1306, 830, [("diverse", "topics, channels"), ("format", "Shorts shelf mix"), ("explore", "reserved slots"),
                          ("fresh", "boost new uploads"), ("ads", "slots → Ads"), ("page", "~20–40 items")], GREEN, gap=24)
    s.text(1306, 1096, "≈ 5 ms", 11.5, DIM)

    # row C
    s.card(290, 1180, 590, 250, TEAL, "#0ea5e9", "RESPONSE & LOGGING", "radio")
    s.bullets(306, 1240, [("response", "ranked video IDs + metadata → client renders the feed"),
                          ("media", "thumbnails / previews from Cloud CDN (Google Global Cache)"),
                          ("impressions", "every shown item + position + scores + model version → Pub/Sub"),
                          ("feedback", "watch / skip / like / survey → Dataflow → Bigtable in seconds"),
                          ("training", "the same logs become the next training examples")], TEAL, gap=26)
    s.pills(306, 1384, ["Pub/Sub", "Dataflow", "BigQuery", "Cloud CDN"], TEAL)

    s.card(920, 1180, 560, 250, SLATE, SLATE2, "LATENCY BUDGET & FALLBACKS", "timer")
    s.text(936, 1236, "≈ 150 ms p99 end-to-end (illustrative)", 12.5, TXT, 600)
    segs = [(15, "features", CYAN), (40, "retrieval", ORANGE), (5, "", RED), (10, "pre", AMBER), (40, "rank", PINK),
            (10, "re-rank", GREEN), (30, "network", SLATE)]
    bx = 936
    for k, (ms, lab, c) in enumerate(segs):
        w = 528 * ms / 150
        s.parts.append(f'<rect x="{bx:.1f}" y="1248" width="{w - 2:.1f}" height="16" rx="3" fill="{c}" fill-opacity="0.85"/>')
        if lab:  # alternate rows so short segments don't collide
            s.text(bx + 2, 1280 + (k % 2) * 13, f"{lab} {ms}", 10.5, c)
        bx += w
    s.bullets(936, 1314, [("ranker timeout", "→ pre-ranker order"), ("LRM down", "→ ANN + batch table")], SLATE, gap=24)
    s.bullets(1206, 1314, [("store miss", "→ cached popular"), ("logged-out", "→ context + popular")], SLATE, gap=24)
    s.pills(936, 1384, ["Cloud Monitoring", "Cloud Trace"], SLATE)

    # right column: shared services
    right = [
        (340, 190, "ONLINE FEATURES", "database", CYAN, [("Bigtable", "watch history (SIDs), features"), ("Spanner", "users, subscriptions, metadata"),
                                                        ("Memorystore", "hot caches, popular lists"), ("Feature Store", "Vertex AI, offline = online defs")]),
        (560, 150, "ANN INDEX", "layers", ORANGE, [("Vector Search", "Vertex AI (ScaNN)"), ("shards", "by embedding space"),
                                                   ("updates", "streaming upserts, new uploads")]),
        (740, 190, "MODEL SERVERS", "cpu", PINK, [("TPU pools", "GKE node pools / Vertex AI"), ("LRM", "beam search over SIDs"),
                                                  ("ranker", "dynamic batching"), ("rollout", "canary by model version"),
                                                  ("scale", "autoscale on QPS / queue depth")]),
        (960, 140, "LRM BATCH TABLE", "table-2", VIOLET, [("daily", "top ~20M videos by views"), ("key", "seed video → rec list"),
                                                          ("serve", "Bigtable lookup, no TPU")]),
        (1130, 150, "EXPERIMENTS", "split", GREEN, [("A/B", "layered, per-user hashing"), ("guardrails", "satisfaction, latency"),
                                                    ("holdbacks", "long-term effects")]),
        (1310, 140, "MONITORING", "chart-line", SLATE, [("metrics", "QPS, p99, TPU util (Monarch)"), ("quality", "CTR, watch, survey drift"),
                                                        ("alerts", "SLO burn → page on-call")]),
    ]
    for y, h, lab, ic, c, items in right:
        s.card(1540, y, 336, h, c, SLATE2, lab, ic)
        s.bullets(1556, y + 60, items, c, gap=22)
        s.conn(f"M1520 {y + 40} H1538", c)
    s.conn("M1520 360 V1440", SLATE, dashed=True, end=False)
    s.vtext(1520, 1120, "gRPC to shared services", 12, "#cbd5e1")

    # flow
    s.conn("M246 430 H288", WHITE); s.badge(267, 408, 1)
    s.conn("M560 430 H598", CYAN); s.badge(579, 408, 2)
    s.conn("M1180 520 H1218", ORANGE, "~10k", (1199, 545)); s.badge(1199, 498, 3)
    s.conn("M1350 710 V740 H405 V768", RED, "~2k candidates", (880, 734)); s.badge(760, 740, 4)
    s.conn("M520 950 H558", AMBER, "~500", (539, 975)); s.badge(539, 928, 5)
    s.conn("M1000 950 H1038", PINK, "preds", (1019, 975)); s.badge(1019, 928, 6)
    s.conn("M1260 950 H1288", VIOLET); s.badge(1274, 928, 7)
    s.conn("M1385 1130 V1155 H585 V1178", GREEN, "~25 shown", (980, 1150)); s.badge(760, 1155, 8)
    s.conn("M290 1300 H248", TEAL, dashed=True); s.badge(269, 1278, 9)
    return s.render()


# --------------------------------------------------------------------------- deployment
def deployment():
    s = Neon(1900, 1340)
    s.text(24, 46, "YouTube recommendations — deployment on Google Cloud", 26, TXT, 700)
    s.text(24, 72, "Official GCP icons per service, with the AWS equivalent (≈) under each tile. Google-internal equivalents in tile text. "
                   "Badges: ①–③ request · ④ model calls · ⑤–⑥ event data · ⑦ training · ⑧ deploy.", 13.5, DIM)
    xs = [44 + i * 284 for i in range(6)]
    W, TH = 264, 112

    def band(y, h, label, icon, color, tiles):
        s.frame(24, y, 1736, h, color, label, icon)
        for i, (ic, title, lines, alt) in enumerate(tiles):
            s.tile(xs[i], y + 26, W, TH, ic, title, lines, color, alt)

    band(110, 160, "EDGE & CLIENTS", "globe", WHITE, [
        ("smartphone", "Clients", ["Web · Android · iOS · TV apps", "batch events, render feed"], None),
        ("gcp:cloud-dns", "Cloud DNS", ["anycast; geo-routes to the", "nearest healthy region"], ("aws:amazon-route-53", "Route 53")),
        ("gcp:cloud-load-balancing", "Global HTTPS LB", ["GFE: TLS termination, L7", "routing, health-based failover"],
         ("aws:elastic-load-balancing", "ALB + Global Accelerator")),
        ("gcp:cloud-armor", "Cloud Armor", ["WAF, DDoS protection,", "bot + rate limiting"], ("aws:aws-waf", "AWS WAF + Shield")),
        ("gcp:cloud-api-gateway", "API layer", ["OAuth / IAM auth, quotas,", "routes to recs service (gRPC)"], ("aws:amazon-api-gateway", "API Gateway")),
        ("gcp:cloud-cdn", "Cloud CDN / GGC", ["thumbnails + video from edge", "& ISP caches (Google Global Cache)"], ("aws:amazon-cloudfront", "CloudFront")),
    ])
    for i in range(4):
        s.conn(f"M{xs[i] + W} 192 H{xs[i + 1] - 2}", WHITE)
    s.badge(xs[1] - 10, 172, 1)

    s.frame(24, 300, 1736, 430, AMBER, "ONLINE SERVING · GKE (BORG) · MULTI-REGION", "gcp:gke")
    s.text(xs[0], 340, "DATA STORES", 11, SKY, 700, font=MONO, ls=1)
    s.text(xs[2], 340, "MODEL SERVING (TPU)", 11, PINK, 700, font=MONO, ls=1)
    s.text(xs[4], 340, "MICROSERVICES ON GKE · HPA  (≈ EKS)", 11, AMBER, 700, font=MONO, ls=1)
    rows = [350, 477, 604]
    stores = [
        (0, 0, "gcp:cloud-spanner", "Spanner", ["users, subscriptions, video", "metadata; global, consistent"], ("aws:amazon-aurora", "Aurora DSQL")),
        (1, 0, "gcp:memorystore", "Memorystore (Redis)", ["hot features, popular lists,", "request-level caches"], ("aws:amazon-elasticache", "ElastiCache")),
        (0, 1, "gcp:vertexai", "Vertex AI Feature Store", ["curated online features;", "same defs as offline"], ("aws:amazon-sagemaker-ai", "SageMaker Feature Store")),
        (1, 1, "shield-ban", "Policy service", ["video status: removed, age-", "gate, geo / copyright blocks"], None),
        (0, 2, "gcp:cloud-storage", "Cloud Storage", ["model artifacts, embeddings,", "index snapshots (Colossus)"], ("aws:amazon-simple-storage-service", "S3")),
        (1, 2, "gcp:bigtable", "Bigtable", ["watch history (SID seqs), user", "features, LRM batch tables"], ("aws:amazon-dynamodb", "DynamoDB")),
    ]
    for c, r, ic, t, d, alt in stores:
        s.tile(xs[c], rows[r], W, TH, ic, t, d, SKY, alt)
    mw = xs[3] + W - xs[2]
    models = [("gcp:cloud-tpu", "TPU node pools (GKE)", ["LRM / PLUM decode: beam search over Semantic IDs",
                                                        "heavy ranker: batched inference · internal: Borg TPU cells"],
               ("aws:amazon-ec2", "EC2 Inf2 / GPU node groups on EKS")),
              ("gcp:vertexai", "Model servers", ["TF Serving / JetStream-style servers; dynamic batching,",
                                                 "warm replicas, versioned canary rollout"], ("aws:amazon-sagemaker-ai", "SageMaker endpoints")),
              ("gcp:vertexai", "Vertex AI Vector Search", ["ScaNN ANN over video embeddings; sharded,",
                                                           "streaming upserts so new uploads are retrievable"],
               ("aws:amazon-opensearch-service", "OpenSearch k-NN"))]
    for r, (ic, t, d, alt) in enumerate(models):
        s.tile(xs[2], rows[r], mw, TH, ic, t, d, PINK, alt)
    micro = [
        (5, 0, "workflow", "Recs orchestrator", ["fan-out, latency budget,", "fallbacks; autoscale on QPS"]),
        (4, 0, "shuffle", "Candidate services", ["one per source (LRM, ANN,", "subs, fresh, trending)"]),
        (5, 1, "database", "Feature service", ["batch-gets user + video", "features (Bigtable / Redis)"]),
        (4, 1, "list-ordered", "Ranking service", ["pre-rank + heavy rank via", "TPU model servers"]),
        (4, 2, "layout-grid", "Re-rank & assembly", ["diversity, freshness, policy", "filters, ads slots"]),
        (5, 2, "radio", "Impression logger", ["async: shown items + scores", "+ model version → Pub/Sub"]),
    ]
    for c, r, ic, t, d in micro:
        s.tile(xs[c], rows[r], W, TH, ic, t, d, AMBER)
    s.conn(f"M{xs[4] + W // 2} 248 V286 H{xs[5] + W // 2} V{rows[0] - 2}", WHITE); s.badge(xs[4] + W // 2 + 22, 272, 2)
    s.conn(f"M{xs[5]} {rows[0] + 56} H{xs[4] + W + 2}", AMBER); s.badge(xs[5] - 10, rows[0] + 34, 3)
    s.conn(f"M{xs[4]} {rows[0] + 56} H{xs[3] + W + 2}", PINK)
    s.conn(f"M{xs[4]} {rows[1] + 56} H{xs[3] + W + 2}", PINK); s.badge(xs[4] - 10, rows[1] + 84, 4)
    s.conn(f"M{xs[4]} {rows[2] + 56} H{xs[3] + W + 2}", ORANGE)

    band(760, 160, "STREAMING & CONTENT PIPELINE", "gcp:dataflow", YEL, [
        ("gcp:bigquery", "→ BigQuery", ["raw logs warehouse, label", "joins (Dremel / Procella)"], ("aws:amazon-redshift", "Redshift / Athena")),
        ("gcp:bigtable", "→ Bigtable features", ["real-time user features", "visible to serving in seconds"], ("aws:amazon-dynamodb", "DynamoDB")),
        ("gcp:dataflow", "Dataflow (streaming)", ["sessionize, join, aggregate;", "exactly-once (Flume/MillWheel)"],
         ("aws:amazon-managed-service-for-apache-flink", "Managed Flink")),
        ("gcp:pubsub", "Pub/Sub", ["durable event bus; topic per", "event type; at-least-once"], ("aws:amazon-kinesis-data-streams", "Kinesis / MSK")),
        ("activity", "Client events", ["watch, skip, like, survey,", "impressions (batched upload)"], None),
        ("clapperboard", "Upload pipeline", ["GCS → Transcoder → embed", "+ Semantic-ID jobs (TPU)"], ("aws:aws-elemental-mediaconvert", "S3 + MediaConvert")),
    ])
    for i in (4, 3, 2):
        s.conn(f"M{xs[i]} 842 H{xs[i - 1] + W + 2}", YEL)
    s.conn(f"M{xs[2] + 40} 898 V910 H{xs[0] + 200} V900", YEL)
    s.conn(f"M{xs[5] + W // 2} {rows[2] + TH} V744 H{xs[3] + W // 2} V784", AMBER, "impressions", (xs[4] + 132, 736)); s.badge(xs[4] + 40, 744, 5)
    s.conn(f"M{xs[1] + W // 2} 786 V{rows[2] + TH + 2}", YEL, "features in seconds", (xs[1] + W // 2 + 10, 750), anchor="start")
    s.badge(xs[1] + W // 2 - 22, 752, 6)

    band(950, 160, "TRAINING & BATCH (TPU)", "gcp:cloud-tpu", ORANGE, [
        ("gcp:cloud-storage", "Training data", ["BigQuery → TFRecord / ArrayRecord", "on GCS; point-in-time features"], ("aws:amazon-simple-storage-service", "S3")),
        ("gcp:cloud-tpu", "TPU pods", ["v5p / Trillium slices; JAX / TF;", "LRM CPT + ranker training (Pathways)"], ("aws:amazon-ec2", "EC2 Trn2 (Trainium)")),
        ("gcp:vertexai", "Vertex AI Model Registry", ["versioned models, eval reports,", "approval gates"], ("aws:amazon-sagemaker-ai", "SageMaker Model Registry")),
        ("gcp:vertexai", "Batch prediction", ["LRM seed → recs for top ~20M", "videos daily → Bigtable"], ("aws:amazon-sagemaker-ai", "SageMaker Batch Transform")),
        ("gcp:cloud-build", "CI/CD", ["Cloud Build + Artifact Registry", "(Docker) + Cloud Deploy canary"], ("aws:aws-codepipeline", "CodePipeline + ECR")),
        ("gcp:vertexai", "Vertex AI Pipelines", ["TFX / Kubeflow DAGs orchestrate", "data → train → eval → push"], ("aws:amazon-sagemaker-ai", "SageMaker Pipelines")),
    ])
    for i in (0, 1, 2, 3):
        s.conn(f"M{xs[i] + W} 1032 H{xs[i + 1] - 2}", ORANGE)
    s.badge(xs[1] - 10, 1012, 7)
    s.conn(f"M{xs[0] + 248} 902 V{976}", YEL, "examples", (xs[0] + 256, 945), anchor="start")
    s.conn(f"M1760 1032 H1812 V520 H1762", GREEN)
    s.vtext(1830, 780, "deploy models · indexes · batch tables", 12, "#d1fae5")
    s.badge(1812, 1000, 8)

    band(1140, 160, "OPS, EXPERIMENTS & GOVERNANCE", "gcp:cloud-monitoring", SLATE, [
        ("gcp:cloud-monitoring", "Cloud Monitoring", ["QPS, p99 latency, errors, TPU", "utilization (Monarch)"], ("aws:amazon-cloudwatch", "CloudWatch")),
        ("gcp:trace", "Cloud Logging + Trace", ["per-request traces across the", "fan-out (Dapper)"], ("aws:aws-x-ray", "CloudWatch Logs + X-Ray")),
        ("split", "A/B experiments", ["layered experiments, guardrail", "metrics, long-term holdbacks"], None),
        ("gcp:gke", "SLOs & autoscaling", ["HPA on QPS / latency; TPU pool", "autoscale; load shedding"], ("aws:aws-auto-scaling", "Auto Scaling + Karpenter")),
        ("gcp:identity-and-access-management", "Security", ["IAM, VPC Service Controls,", "CMEK; least-privilege SAs"],
         ("aws:aws-identity-and-access-management", "IAM + KMS + PrivateLink")),
        ("refresh-cw", "Resilience", ["multi-region active-active;", "degrade to cached recs on failure"], ("aws:aws-global-accelerator", "multi-region + Global Accelerator")),
    ])
    return s.render()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, fn, h in (("offline", offline, 1440), ("online", online, 1470), ("deployment", deployment, 1340)):
        svg = fn()
        (OUT / f"{name}.svg").write_text(svg)
        print(OUT / f"{name}.svg")
        if "--png" in sys.argv:
            svg_to_png(svg, OUT / f"{name}.png", 1900, h)
