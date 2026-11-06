"""Amazon product search diagrams, neon style: offline (data + training), online (serving funnel), deployment (AWS)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neon import DIM, MONO, TXT, Neon  # noqa: E402
from render_png import svg_to_png  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "amazon-search"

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
    s.text(24, 46, "Amazon product search — offline: data, models & training", 26, TXT, 700)
    s.text(24, 72, "From Amazon Science publications (2016–2025): semantic two-tower matching, PECOS XMC, ESCI relevance, COSMO, "
                   "multi-objective LTR, LLM-distilled relevance. Infra as AWS services; internal names in italics.", 13.5, DIM)

    def col(x, y, label, icon, c1, c2, rows, pills, internal):
        s.card(x, y, 580, 510, c1, c2, label, icon)
        for j, (ic, t, l1, l2) in enumerate(rows):
            s.row(x + 16, y + 62 + j * 62, ic, t, [l1, l2], c1)
        s.pills(x + 16, y + 442, pills, c1, label="AWS")
        s.text(x + 16, y + 490, f"internal: {internal}", 11.5, DIM, italic=True)

    col(40, 110, "DATA & LOGGING", "radio", SLATE, "#60a5fa", [
        ("search", "Search logs", "query, marketplace, impressions with position, clicks,",
         "add-to-cart, purchases, dwell, reformulations, search exits"),
        ("package", "Catalog (ASINs)", "title, bullets, description, attributes, images, brand,",
         "browse node, parent / child variants"),
        ("tag", "Offers & inventory", "price, Prime eligibility, delivery promise per zip, in-stock,",
         "seller — changes every few minutes"),
        ("star", "Reviews & returns", "star rating, review count + text, Q&A,",
         "return / defect rates"),
        ("clipboard-check", "Human relevance labels", "ESCI judgments: Exact / Substitute / Complement / Irrelevant",
         "(public sample: 130k queries, 2.6M labels, EN / ES / JP)"),
        ("message-square", "Conversational logs", "Rufus questions, follow-ups, clicked products,",
         "thumbs up / down on answers"),
    ], ["Kinesis", "Firehose", "S3", "Glue Catalog"], "service-owned logs → S3 data lake (details not public)")

    col(670, 110, "FEATURES & LABELS", "table-2", CYAN, BLUE, [
        ("git-merge", "Engagement labels", "graded gain per (query, ASIN): purchase > add-to-cart",
         "> click > impressed-only; joined after delayed purchases"),
        ("eye-off", "Position-bias correction", "propensities from result randomization → inverse-propensity",
         "weights; position as a train-only feature"),
        ("chart-column", "Behavioral aggregates", "query × ASIN CTR / conversion over 7 / 30 / 90 days,",
         "smoothed with Bayesian priors for the tail"),
        ("sparkles", "LLM relevance labels", "LLM judges (query, product) + writes a rationale",
         "→ ESCI-style labels at scale; humans audit samples"),
        ("timer", "Real-time features", "price, stock, delivery speed for the user's zip;",
         "session clicks (streaming)"),
        ("database", "Feature store", "one feature definition used offline and online",
         "→ no train / serve skew; point-in-time joins"),
    ], ["EMR (Spark)", "Managed Flink", "SageMaker Feature Store", "Redshift"], "Spark / Redshift on the data lake (assumed)")

    col(1300, 110, "CATALOG & QUERY UNDERSTANDING", "brain-circuit", VIOLET, PURPLE, [
        ("scan-text", "Attribute extraction", "NER / LLM fills brand, color, size, material from",
         "titles, bullets and images → structured, filterable fields"),
        ("folder-tree", "Product-type classifier", "maps queries and ASINs to product types / browse nodes",
         "('iphone 15 case' → CELLULAR_PHONE_CASE)"),
        ("network", "COSMO knowledge graph", "LLM-mined commonsense from query→purchase + co-buy:",
         "'winter camping' → needs 'sleeping bag, stove'"),
        ("spell-check", "Spelling & rewrites", "spell correction, synonyms, unit normalization;",
         "rewrites mined from session reformulations"),
        ("layers", "Variant grouping", "parent / child ASINs (size, color); dedupe near-",
         "duplicate listings from different sellers"),
        ("languages", "Multilingual", "per-marketplace models + cross-lingual encoders",
         "(code-mixed queries, e.g. Hinglish on amazon.in)"),
    ], ["SageMaker", "Bedrock (batch)", "Neptune (KG)", "Trainium"], "COSMO-LM serving (SIGMOD 2024)")

    col(40, 690, "RETRIEVAL MODELS", "sparkles", ORANGE, ROSE, [
        ("combine", "Semantic two-tower", "query tower · product tower; 3-part hinge loss: purchased /",
         "impressed-not-bought / random (KDD 2019)"),
        ("list-tree", "XMC: PECOS / XR-Transformer", "query → products as extreme multi-label ranking;",
         "tree of label clusters over millions of ASINs"),
        ("text-search", "Lexical index (BM25F)", "inverted index on title, brand, bullets, backend keywords",
         "+ attribute fields; per-field weights"),
        ("history", "Behavioral matching", "query → products bought for this or similar queries",
         "(log-mined table; strongest for head queries)"),
        ("brain", "LLM-based encoders", "bigger encoders for long, natural-language queries",
         "('gift for a 10 year old who likes space')"),
        ("shuffle", "Hard-negative mining", "impressed-not-purchased + ANN neighbors that are",
         "labeled Irrelevant; refreshed every round"),
    ], ["SageMaker Training", "Trainium (trn1)", "P5 (H100)", "PyTorch"], "PECOS (open-sourced 2021)")

    col(670, 690, "RANKING MODELS", "list-ordered", PINK, PURPLE, [
        ("trees", "L1 ranker: GBDT LambdaMART", "hundreds of cheap features; optimizes NDCG",
         "with purchase-weighted gains"),
        ("split", "L2 multi-objective DNN", "heads: relevance (ESCI), P(click), P(add-to-cart),",
         "P(purchase), P(return); shared bottom + task towers"),
        ("brain-circuit", "Relevance cross-encoder", "small BERT-style model distilled from LLM",
         "judgments + rationales (COLING 2025)"),
        ("sliders-horizontal", "Objective trade-offs", "multi-label LTR: scalarization or ε-constraints,",
         "e.g. max purchases s.t. relevance ≥ bar"),
        ("user-round", "Personalization", "recent views, purchase history, price band,",
         "Prime status, brand affinity as features"),
        ("wand-sparkles", "Query-hint re-rank", "LLM turns the query into attribute-value hints",
         "in parallel with retrieval (amazon.science 2025)"),
    ], ["LightGBM / XGBoost", "PyTorch", "SageMaker", "Inferentia2"], "A9 ranking framework (SIGIR 2016)")

    col(1300, 690, "EVAL & RELEASE", "rocket", GREEN, EMER, [
        ("flask-conical", "Offline eval", "NDCG@K, recall@K for retrieval, share of Exact",
         "on page 1 (ESCI), calibration of P(purchase)"),
        ("users", "Human audits", "side-by-side judgments on sampled head / torso / tail",
         "queries; defect rate per product category"),
        ("shuffle", "Interleaving", "team-draft interleaving of old vs new ranker:",
         "orders of magnitude more sensitive than A/B; a gate"),
        ("split", "Weblab A/B", "purchases & revenue per search, search exit rate,",
         "reformulation rate; latency guardrails"),
        ("package", "Release artifacts", "models → registry; re-embed all ASINs → ANN rebuild;",
         "versioned feature schema"),
        ("rocket", "Staged rollout", "one marketplace / 1% → ramp; auto-rollback",
         "on guardrail regressions; freeze before Prime Day"),
    ], ["SageMaker Model Registry", "SageMaker Pipelines", "CodePipeline"], "Weblab, Apollo deployments")

    # flow
    s.conn("M620 365 H668", SLATE, "events", (644, 355))
    s.conn("M1250 365 H1298", CYAN, "features", (1274, 355))
    s.conn("M1590 620 C1590 662 330 646 330 688", VIOLET, "attributes · types · KG · labels", (960, 657))
    s.conn("M620 945 H668", ORANGE, "cands", (644, 935))
    s.conn("M1250 945 H1298", PINK, "models", (1274, 935))
    s.conn("M1590 1200 V1248", GREEN, "deploy → live traffic", (1602, 1229), anchor="start")
    s.conn("M140 1248 V1224 H20 V365 H38", YEL, dashed=True)
    s.vtext(20, 800, "new logs → retrain", 12, "#e5e7eb")

    s.card(40, 1250, 1840, 150, YEL, AMBER, "CONTINUOUS TRAINING & FEEDBACK", "refresh-cw")
    fb = [("refresh-cw", "Rankers: frequent", ["retrain on fresh logs daily–weekly;", "seasonal features (holidays)"]),
          ("zap", "Index: near-real-time", ["price, stock, new ASINs indexed", "in minutes via change streams"]),
          ("package", "Cold start", ["new ASINs ranked by content +", "semantic embeddings, not history"]),
          ("calendar-clock", "Peak readiness", ["Prime Day: pre-warm caches, pre-", "scale, freeze risky launches"]),
          ("flame", "Break the loop", ["exploration slots so new / tail", "products can earn engagement"])]
    for i, (ic, t, d) in enumerate(fb):
        s.tile(56 + i * 365, 1300, 350, 84, ic, t, d, YEL)
    s.text(24, 1428, "Sources: Semantic Product Search (KDD 2019), PECOS (JMLR 2022), ESCI (arXiv 2206.06588), COSMO (SIGMOD 2024), MLLTR (2023), "
                     "Rationale-guided distillation (COLING 2025), Joy of Ranking (SIGIR 2016). Cadences are assumptions.", 11.5, DIM)
    return s.render()


# --------------------------------------------------------------------------- online
def online():
    s = Neon(1900, 1470)
    s.text(24, 46, "Amazon product search — online: serving one query", 26, TXT, 700)
    s.text(24, 72, "Understand → match → filter → rank → blend in ≈ 200 ms p99 (illustrative).", 13.5, DIM)
    s.text(24, 92, "Stateless services on EKS / EC2; models on Inferentia2 / GPU.", 13.5, DIM)

    s.card(560, 100, 1316, 205, SLATE, SLATE2, "FUNNEL · ILLUSTRATIVE COUNTS", "list-filter")
    stages = [("catalog / marketplace", "~100M+ ASINs", SLATE, 112), ("matched", "~10k", ORANGE, 92),
              ("after filters", "~3k", RED, 76), ("L1 ranked", "~500", AMBER, 62), ("L2 scored", "~500 scored", PINK, 50),
              ("page 1", "~16–60 + ads", GREEN, 38)]
    for i, (name, cnt, c, h) in enumerate(stages):
        x = 590 + i * 212
        s.parts.append(f'<rect x="{x}" y="{218 - h / 2}" width="200" height="{h}" rx="10" fill="{c}" fill-opacity="0.16" '
                       f'stroke="{c}" stroke-width="1.6" filter="url(#gS)"/>')
        s.text(x + 100, 224, cnt, 15, TXT, 700, anchor="middle")
        s.text(x + 100, 292, name, 12, DIM, 500, anchor="middle")
        if i < 5:
            s.conn(f"M{x + 202} 218 H{x + 210}", c)

    s.frame(270, 330, 1230, 1120, AMBER, "SEARCH SERVING · EKS / EC2 · MULTI-AZ, PER REGION", "server-cog")

    s.card(24, 340, 222, 680, WHITE, SLATE, "SURFACES", "monitor-play")
    surf = [("search", "Search bar", ["keyword query +", "facets, sort"]), ("keyboard", "Autocomplete", ["prefix → suggested", "queries (separate svc)"]),
            ("message-square", "Rufus", ["conversational;", "calls search as a tool"]), ("mic", "Voice (Alexa)", ["spoken query →", "ASR → same stack"]),
            ("image", "Visual search", ["Lens: photo →", "image embedding"]), ("layout-grid", "Browse", ["category pages", "(no query)"])]
    for i, (ic, t, d) in enumerate(surf):
        s.row(40, 400 + i * 98, ic, t, d, WHITE)
    s.text(40, 1000, "Web · iOS · Android · Alexa", 11.5, DIM)
    s.card(24, 1060, 222, 390, SKY, SLATE, "EDGE", "router")
    s.bullets(40, 1120, [("DNS", "Route 53, latency routing"), ("CDN", "CloudFront: images"), ("WAF", "AWS WAF + Shield"),
                         ("LB", "ALB, health checks"), ("proto", "HTTPS / HTTP2"), ("auth", "session cookie"),
                         ("route", "marketplace region")], SKY, gap=26)

    # row A
    s.card(290, 350, 270, 360, CYAN, BLUE, "QUERY UNDERSTANDING", "scan-text")
    s.bullets(306, 410, [("normalize", "case, units, '15in' → 15 inch"), ("spell", "'iphne' → iphone"),
                         ("type", "→ product type, browse node"), ("attrs", "brand, color, size slots"),
                         ("intent", "navigational / broad / spec"), ("rewrite", "synonyms, COSMO intents"),
                         ("context", "zip, Prime, device, locale"), ("cache", "head queries → cached")], CYAN, gap=24)
    s.pills(306, 618, ["ElastiCache", "DynamoDB"], CYAN)
    s.text(306, 676, "≈ 10–20 ms (small models, CPU)", 11.5, DIM)

    s.card(600, 350, 580, 360, ORANGE, ROSE, "MATCHING (CANDIDATE GENERATION)", "sparkles")
    cands = [("text-search", "Lexical BM25F", ["inverted index on", "title, brand, bullets,", "attribute fields"]),
             ("combine", "Semantic ANN", ["query embedding →", "HNSW top-K over", "product embeddings"]),
             ("list-tree", "XMC (PECOS)", ["query → label-tree", "beam search →", "likely ASINs"]),
             ("history", "Behavioral", ["query → products", "bought for it (log-", "mined lookup)"]),
             ("repeat", "Personal / re-buy", ["past purchases and", "views matching the", "product type"]),
             ("megaphone", "Sponsored (Ads)", ["ad candidates from", "a separate ads", "retrieval + auction"])]
    for i, (ic, t, d) in enumerate(cands):
        s.tile(616 + (i % 3) * 188, 400 + (i // 3) * 128, 176, 118, ic, t, d, ORANGE)
    s.text(616, 680, "sources in parallel per index shard → ~10k merged & deduped · ≈ 30–50 ms", 12, DIM)

    s.card(1220, 350, 260, 360, RED, CRIM, "FILTERS", "filter")
    s.bullets(1236, 410, [("variants", "collapse to parent ASIN"), ("stock", "buyable, in stock"), ("ship", "deliverable to zip"),
                          ("facets", "user: Prime, price, brand"), ("policy", "restricted / adult gate"),
                          ("compliance", "recalls, blocked ASINs"), ("quality", "suppressed listings"), ("cost", "≈ 5 ms, rules + bitsets")], RED, gap=24)
    s.pills(1236, 618, ["Offer service"], RED)
    s.text(1236, 676, "~10k → ~3k", 11.5, DIM)

    # row B
    s.card(290, 770, 230, 360, AMBER, ORG2, "L1 RANKER", "list-filter")
    s.bullets(306, 830, [("model", "GBDT (LambdaMART)"), ("in", "~3k candidates"), ("out", "top ~500"),
                         ("cost", "µs per item, CPU"), ("features", "text match, sales, stars"), ("runs", "on index shards")], AMBER, gap=24)
    s.pills(306, 1040, ["CPU (Graviton)"], AMBER)
    s.text(306, 1096, "≈ 10–15 ms", 11.5, DIM)

    s.card(560, 770, 440, 360, PINK, PURPLE, "L2 RANKER · MULTI-OBJECTIVE", "brain-circuit")
    s.bullets(576, 830, [("inputs", "query × product × user × context"), ("relevance", "cross-encoder distilled from LLM"),
                         ("towers", "shared bottom + per-task heads"), ("bias", "position feature (train only)"),
                         ("serving", "~500 items, one batched call"), ("price", "price, deals, delivery speed, stars")], PINK, gap=24)
    s.pills(576, 985, ["relevance", "click", "add-to-cart"], PINK, label="HEADS")
    s.pills(628, 1012, ["purchase", "return"], PINK)
    s.pills(576, 1052, ["Inferentia2 / GPU"], PINK)
    s.text(576, 1106, "≈ 40–60 ms p99", 11.5, DIM)

    s.card(1040, 770, 220, 360, VIOLET, PURPLE, "BLENDED SCORE", "sliders-horizontal")
    s.text(1056, 836, "s = 1[rel ≥ τ]·Σ wᵢpᵢ", 13, VIOLET, 700, font=MONO)
    s.bullets(1056, 872, [("gate", "drop Irrelevant"), ("+", "P(purchase) × value"), ("+", "P(click), P(ATC)"),
                          ("−", "P(return), defects"), ("×", "delivery speed"), ("w", "tuned via Weblab")], VIOLET, gap=24)
    s.text(1056, 1096, "≈ 2 ms", 11.5, DIM)

    s.card(1290, 770, 190, 360, GREEN, EMER, "PAGE ASSEMBLY", "layout-grid")
    s.bullets(1306, 830, [("ads", "sponsored slots"), ("widgets", "editorial, video"), ("diverse", "brands, types"),
                          ("facets", "counts, filters"), ("badges", "Best Seller etc."), ("page", "~16–60 items")], GREEN, gap=24)
    s.text(1306, 1096, "≈ 5–10 ms", 11.5, DIM)

    # row C
    s.card(290, 1180, 590, 250, TEAL, "#0ea5e9", "RESPONSE & LOGGING", "radio")
    s.bullets(306, 1240, [("response", "ranked ASINs + offer, price, badges → client renders grid"),
                          ("media", "product images from CloudFront edge caches"),
                          ("impressions", "query, ASINs, positions, scores, model versions → Kinesis"),
                          ("feedback", "click / add-to-cart / purchase joined to the search session"),
                          ("training", "the same logs become the next training examples")], TEAL, gap=26)
    s.pills(306, 1384, ["Kinesis", "Managed Flink", "S3", "CloudFront"], TEAL)

    s.card(920, 1180, 560, 250, SLATE, SLATE2, "LATENCY BUDGET & FALLBACKS", "timer")
    s.text(936, 1236, "≈ 200 ms p99 server-side (illustrative)", 12.5, TXT, 600)
    segs = [(15, "QU", CYAN), (45, "matching", ORANGE), (5, "", RED), (15, "L1", AMBER), (55, "L2", PINK),
            (10, "page", GREEN), (55, "offers + network", SLATE)]
    total = sum(m for m, _, _ in segs)
    bx = 936
    for k, (ms, lab, c) in enumerate(segs):
        w = 528 * ms / total
        s.parts.append(f'<rect x="{bx:.1f}" y="1248" width="{w - 2:.1f}" height="16" rx="3" fill="{c}" fill-opacity="0.85"/>')
        if lab:
            s.text(bx + 2, 1280 + (k % 2) * 13, f"{lab} {ms}", 10.5, c)
        bx += w
    s.bullets(936, 1314, [("L2 timeout", "→ L1 order"), ("ANN down", "→ lexical + behavioral")], SLATE, gap=24)
    s.bullets(1206, 1314, [("shard slow", "→ partial results"), ("overload", "→ cached head queries")], SLATE, gap=24)
    s.pills(936, 1384, ["CloudWatch", "X-Ray"], SLATE)

    right = [
        (340, 190, "ONLINE FEATURES", "database", CYAN, [("DynamoDB", "catalog, user history"), ("ElastiCache", "query cache, hot features"),
                                                        ("Feature Store", "SageMaker, offline = online"), ("Offer svc", "price, stock, delivery by zip")]),
        (560, 150, "SEARCH INDEX", "layers", ORANGE, [("shards", "doc-partitioned, replicated"), ("lexical", "inverted index + BM25F"),
                                                      ("vector", "HNSW / FAISS, same shards")]),
        (740, 190, "MODEL SERVERS", "cpu", PINK, [("Inf2 / GPU", "SageMaker / Triton"), ("L2 + cross-enc.", "dynamic batching"),
                                                  ("LLM tier", "Trainium: hints, Rufus"), ("rollout", "canary by model version"),
                                                  ("scale", "pre-scaled for Prime Day")]),
        (960, 140, "SPONSORED PRODUCTS", "megaphone", VIOLET, [("auction", "bid × relevance × pCTR"), ("slots", "top, middle, bottom"),
                                                               ("gate", "relevance floor for ads")]),
        (1130, 150, "EXPERIMENTS", "split", GREEN, [("Weblab", "per-customer treatment"), ("guardrails", "latency, exits, revenue"),
                                                    ("holdouts", "long-term effects")]),
        (1310, 140, "MONITORING", "chart-line", SLATE, [("metrics", "QPS, p99, errors (CloudWatch)"), ("quality", "null / low-recall rates"),
                                                        ("alerts", "SLO burn → page on-call")]),
    ]
    for y, h, lab, ic, c, items in right:
        s.card(1540, y, 336, h, c, SLATE2, lab, ic)
        s.bullets(1556, y + 60, items, c, gap=22)
        s.conn(f"M1520 {y + 40} H1538", c)
    s.conn("M1520 360 V1440", SLATE, dashed=True, end=False)
    s.vtext(1520, 1120, "RPC to shared services", 12, "#cbd5e1")

    s.conn("M246 430 H288", WHITE); s.badge(267, 408, 1)
    s.conn("M560 430 H598", CYAN); s.badge(579, 408, 2)
    s.conn("M1180 520 H1218", ORANGE, "~10k", (1199, 545)); s.badge(1199, 498, 3)
    s.conn("M1350 710 V740 H405 V768", RED, "~3k candidates", (880, 734)); s.badge(760, 740, 4)
    s.conn("M520 950 H558", AMBER, "~500", (539, 975)); s.badge(539, 928, 5)
    s.conn("M1000 950 H1038", PINK, "preds", (1019, 975)); s.badge(1019, 928, 6)
    s.conn("M1260 950 H1288", VIOLET); s.badge(1274, 928, 7)
    s.conn("M1385 1130 V1155 H585 V1178", GREEN, "page 1 + ads", (980, 1150)); s.badge(760, 1155, 8)
    s.conn("M290 1300 H248", TEAL, dashed=True); s.badge(269, 1278, 9)
    return s.render()


# --------------------------------------------------------------------------- deployment
def deployment():
    s = Neon(1900, 1340)
    s.text(24, 46, "Amazon product search — deployment on AWS", 26, TXT, 700)
    s.text(24, 72, "Official AWS icons per service, with the GCP equivalent (≈) under each tile. Amazon runs in-house equivalents. "
                   "Badges: ①–③ request · ④ index & model calls · ⑤–⑥ event data · ⑦ training · ⑧ deploy.", 13.5, DIM)
    xs = [44 + i * 284 for i in range(6)]
    W, TH = 264, 112

    def band(y, h, label, icon, color, tiles):
        s.frame(24, y, 1736, h, color, label, icon)
        for i, (ic, title, lines, alt) in enumerate(tiles):
            s.tile(xs[i], y + 26, W, TH, ic, title, lines, color, alt)

    band(110, 160, "EDGE & CLIENTS", "globe", WHITE, [
        ("smartphone", "Clients", ["Web · iOS · Android · Alexa;", "debounced autocomplete"], None),
        ("aws:amazon-route-53", "Route 53", ["latency-based routing to the", "marketplace's home region"], ("gcp:cloud-dns", "Cloud DNS")),
        ("aws:amazon-cloudfront", "CloudFront", ["TLS at edge, static assets,", "origin shield"], ("gcp:cloud-cdn", "Cloud CDN")),
        ("aws:aws-waf", "AWS WAF + Shield", ["bot / scraper control, rate", "limits, DDoS protection"], ("gcp:cloud-armor", "Cloud Armor")),
        ("aws:elastic-load-balancing", "Application LB", ["L7 routing to search fleet,", "health checks, multi-AZ"], ("gcp:cloud-load-balancing", "Cloud Load Balancing")),
        ("aws:amazon-simple-storage-service", "Image CDN origin", ["S3 → CloudFront; resized", "product images"], ("gcp:cloud-storage", "Cloud Storage + CDN")),
    ])
    for i in range(4):
        s.conn(f"M{xs[i] + W} 192 H{xs[i + 1] - 2}", WHITE)
    s.badge(xs[1] - 10, 172, 1)

    s.frame(24, 300, 1736, 430, AMBER, "SEARCH SERVING · EKS / EC2 · MULTI-AZ, PER REGION", "aws:amazon-elastic-kubernetes-service")
    s.text(xs[0], 340, "DATA STORES & SERVICES", 11, SKY, 700, font=MONO, ls=1)
    s.text(xs[2], 340, "INDEX & MODEL SERVING", 11, PINK, 700, font=MONO, ls=1)
    s.text(xs[4], 340, "MICROSERVICES ON EKS · HPA  (≈ GKE)", 11, AMBER, 700, font=MONO, ls=1)
    rows = [350, 477, 604]
    stores = [
        (0, 0, "aws:amazon-dynamodb", "DynamoDB", ["catalog attributes, user history,", "behavioral tables; single-digit ms"], ("gcp:bigtable", "Bigtable")),
        (1, 0, "aws:amazon-elasticache", "ElastiCache (Redis)", ["query-result cache for head", "queries, hot features"], ("gcp:memorystore", "Memorystore")),
        (0, 1, "aws:amazon-sagemaker-ai", "SageMaker Feature Store", ["online features; same", "definitions as offline"], ("gcp:vertexai", "Vertex AI Feature Store")),
        (1, 1, "truck", "Offer & delivery service", ["price, buy box, stock, delivery", "promise for the user's zip"], None),
        (0, 2, "aws:amazon-simple-storage-service", "S3", ["model artifacts, index snapshots,", "embeddings for all ASINs"], ("gcp:cloud-storage", "Cloud Storage")),
        (1, 2, "megaphone", "Sponsored Products svc", ["ad retrieval + auction; returns", "ad candidates with bids"], None),
    ]
    for c, r, ic, t, d, alt in stores:
        s.tile(xs[c], rows[r], W, TH, ic, t, d, SKY, alt)
    mw = xs[3] + W - xs[2]
    models = [("aws:amazon-opensearch-service", "Search index cluster", ["doc-sharded inverted index + HNSW vectors, replicated; L1 GBDT on shards",
                                                                    "Amazon's engine is in-house · AWS analog: OpenSearch (lexical + k-NN)"],
               ("gcp:vertexai", "Vertex AI Vector Search + Elastic on GKE")),
              ("aws:amazon-sagemaker-ai", "Ranker model servers", ["L2 multi-objective DNN + relevance cross-encoder on Inf2 / GPU;",
                                                                   "Triton, dynamic batching, warm replicas, versioned canary"],
               ("gcp:vertexai", "Vertex AI endpoints (GPU)")),
              ("aws:aws-neuron", "LLM tier (Trainium / Inferentia2)", ["query hints + Rufus planner / answers; NxDI + vLLM, Medusa-style",
                                                                       "parallel decoding; multi-node over EFA for the largest model"],
               ("gcp:cloud-tpu", "TPU serving (JetStream / vLLM)"))]
    for r, (ic, t, d, alt) in enumerate(models):
        s.tile(xs[2], rows[r], mw, TH, ic, t, d, PINK, alt)
    micro = [
        (5, 0, "workflow", "Search orchestrator", ["fan-out, latency budget,", "fallbacks; autoscale on QPS"]),
        (4, 0, "scan-text", "Query understanding", ["spell, type, attributes,", "rewrites (CPU models)"]),
        (5, 1, "shuffle", "Retrieval fan-out", ["scatter to index shards,", "gather + merge + dedupe"]),
        (4, 1, "list-ordered", "Ranking service", ["features → L2 model servers", "→ blended score"]),
        (4, 2, "layout-grid", "Page assembly", ["ads blend, widgets, facets,", "badges, variant collapse"]),
        (5, 2, "radio", "Impression logger", ["async: query, ASINs, positions,", "scores, versions → Kinesis"]),
    ]
    for c, r, ic, t, d in micro:
        s.tile(xs[c], rows[r], W, TH, ic, t, d, AMBER)
    s.conn(f"M{xs[4] + W // 2} 248 V286 H{xs[5] + W // 2} V{rows[0] - 2}", WHITE); s.badge(xs[4] + W // 2 + 22, 272, 2)
    s.conn(f"M{xs[5]} {rows[0] + 56} H{xs[4] + W + 2}", AMBER); s.badge(xs[5] - 10, rows[0] + 34, 3)
    s.conn(f"M{xs[4]} {rows[0] + 56} H{xs[3] + W + 2}", PINK)
    s.conn(f"M{xs[4]} {rows[1] + 56} H{xs[3] + W + 2}", PINK); s.badge(xs[4] - 10, rows[1] + 84, 4)
    s.conn(f"M{xs[4]} {rows[2] + 56} H{xs[3] + W + 2}", ORANGE)

    band(760, 160, "STREAMING & CATALOG PIPELINE", "aws:amazon-kinesis-data-streams", YEL, [
        ("aws:amazon-redshift", "→ S3 lake / Redshift", ["raw logs (Parquet), session", "joins, delayed-purchase labels"], ("gcp:bigquery", "BigQuery")),
        ("aws:amazon-dynamodb", "→ online features", ["session + offer features", "visible to serving in seconds"], ("gcp:bigtable", "Bigtable")),
        ("aws:amazon-managed-service-for-apache-flink", "Managed Flink", ["sessionize, join impressions ↔", "clicks ↔ purchases; aggregates"], ("gcp:dataflow", "Dataflow")),
        ("aws:amazon-kinesis-data-streams", "Kinesis Data Streams", ["durable event bus; stream per", "event type; Firehose → S3"], ("gcp:pubsub", "Pub/Sub")),
        ("activity", "Client events", ["impressions, clicks, add-to-", "cart, purchases (batched)"], None),
        ("aws:amazon-eventbridge", "Catalog & offer changes", ["EventBridge / SQS → index", "updater: minutes to searchable"], ("gcp:eventarc", "Eventarc + Pub/Sub")),
    ])
    for i in (4, 3, 2):
        s.conn(f"M{xs[i]} 842 H{xs[i - 1] + W + 2}", YEL)
    s.conn(f"M{xs[2] + 40} 898 V910 H{xs[0] + 200} V900", YEL)
    s.conn(f"M{xs[5] + W // 2} {rows[2] + TH} V744 H{xs[3] + W // 2} V784", AMBER, "impressions", (xs[4] + 132, 736)); s.badge(xs[4] + 40, 744, 5)
    s.conn(f"M{xs[1] + W // 2} 786 V{rows[2] + TH + 2}", YEL, "features in seconds", (xs[1] + W // 2 + 10, 750), anchor="start")
    s.badge(xs[1] + W // 2 - 22, 752, 6)

    band(950, 160, "TRAINING & BATCH", "aws:aws-neuron", ORANGE, [
        ("aws:amazon-emr", "Training data", ["EMR Spark → Parquet on S3;", "point-in-time features + labels"], ("gcp:dataproc", "Dataproc")),
        ("aws:amazon-sagemaker-ai", "SageMaker Training", ["Trainium (trn1) / P5 clusters;", "two-tower, XMC, L2, LLM tuning"], ("gcp:cloud-tpu", "TPU / GPU on Vertex AI")),
        ("aws:amazon-sagemaker-ai", "Model Registry", ["versioned models, eval reports,", "approval gates"], ("gcp:vertexai", "Vertex AI Model Registry")),
        ("aws:amazon-bedrock", "Batch jobs", ["re-embed all ASINs → ANN build;", "LLM relevance labels (batch)"], ("gcp:vertexai", "Vertex AI Batch Prediction")),
        ("aws:aws-codepipeline", "CI/CD", ["CodePipeline + ECR (Docker);", "canary deploys (internal: Apollo)"], ("gcp:cloud-build", "Cloud Build + Deploy")),
        ("aws:amazon-sagemaker-ai", "SageMaker Pipelines", ["DAGs: data → train → eval", "→ register → deploy"], ("gcp:vertexai", "Vertex AI Pipelines")),
    ])
    for i in (0, 1, 2, 3):
        s.conn(f"M{xs[i] + W} 1032 H{xs[i + 1] - 2}", ORANGE)
    s.badge(xs[1] - 10, 1012, 7)
    s.conn(f"M{xs[0] + 248} 902 V{976}", YEL, "examples", (xs[0] + 256, 945), anchor="start")
    s.conn(f"M1760 1032 H1812 V520 H1762", GREEN)
    s.vtext(1830, 780, "deploy models · indexes · tables", 12, "#d1fae5")
    s.badge(1812, 1000, 8)

    band(1140, 160, "OPS, EXPERIMENTS & GOVERNANCE", "aws:amazon-cloudwatch", SLATE, [
        ("aws:amazon-cloudwatch", "CloudWatch", ["QPS, p99 per stage, errors,", "null-result rate, chip util."], ("gcp:cloud-monitoring", "Cloud Monitoring")),
        ("aws:aws-x-ray", "X-Ray + logs", ["per-request traces across the", "shard fan-out"], ("gcp:trace", "Cloud Trace")),
        ("split", "Weblab A/B", ["per-customer treatments,", "guardrail metrics, holdouts"], None),
        ("aws:aws-auto-scaling", "Scaling & Prime Day", ["HPA / Karpenter; pre-scale", "fleets, load-shed non-critical"], ("gcp:gke", "GKE autoscaler")),
        ("aws:aws-identity-and-access-management", "Security", ["IAM roles, VPC endpoints,", "KMS encryption, least privilege"], ("gcp:identity-and-access-management", "IAM + VPC-SC")),
        ("refresh-cw", "Resilience", ["multi-AZ, cell-based fleets;", "degrade to lexical + cache"], None),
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
