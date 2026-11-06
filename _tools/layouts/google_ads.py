"""Google Search Ads diagrams, neon style: offline (logs → models), online (query → auction), deployment (GCP + AWS)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neon import DIM, MONO, TXT, Neon  # noqa: E402
from render_png import svg_to_png  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "google-ads"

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
    s.text(24, 46, "Google Search Ads — offline: logs, labels & models", 26, TXT, 700)
    s.text(24, 72, "From Google papers (Ad Click Prediction 2013, Factory Floor 2022), Google Ads Help and 2025 announcements (AI Max, "
                   "Smart Bidding Exploration, Gemini ads safety). Infra as GCP services, Google-internal equivalents in italics.", 13.5, DIM)

    def col(x, y, label, icon, c1, c2, rows, pills, internal):
        s.card(x, y, 580, 510, c1, c2, label, icon)
        for j, (ic, t, l1, l2) in enumerate(rows):
            s.row(x + 16, y + 62 + j * 62, ic, t, [l1, l2], c1)
        s.pills(x + 16, y + 442, pills, c1, label="GCP")
        s.text(x + 16, y + 490, f"internal: {internal}", 11.5, DIM, italic=True)

    col(40, 110, "DATA & LOGS", "radio", SLATE, "#60a5fa", [
        ("search", "Query & impression logs", "every ad request: query, context, matched ads, positions,",
         "served pCTR / bids / prices + model version"),
        ("mouse-pointer-click", "Click logs", "click-server events with a click ID (gclid),",
         "joined back to the impression that produced them"),
        ("target", "Conversions", "Google tag, offline CRM imports, enhanced conversions",
         "(hashed first-party data); arrive hours to weeks later"),
        ("megaphone", "Advertiser data", "campaigns, keywords + match types, ads / assets,",
         "bids, budgets, targets (tCPA / tROAS), negatives"),
        ("globe", "Landing pages", "crawled advertiser pages → relevance, load speed,",
         "mobile usability, policy signals"),
        ("shield-check", "Policy & quality labels", "human + Gemini policy reviews, appeals, invalid-",
         "traffic labels from the ad-traffic-quality team"),
    ], ["Pub/Sub", "Dataflow", "BigQuery", "Cloud Storage"], "Photon, Mesa / Napa, F1 (on Spanner), Colossus")

    col(670, 110, "JOINS & LABELS", "git-merge", CYAN, BLUE, [
        ("git-merge", "Impression ↔ click join", "exactly-once, low-latency stream join across",
         "datacenters (Photon) → click labels within seconds"),
        ("clock", "Delayed conversion labels", "attribution windows up to 90 days; model the delay",
         "instead of treating 'not yet converted' as negative"),
        ("shield-ban", "Invalid-traffic filtering", "remove bot / fraudulent clicks before they become",
         "training labels or advertiser charges"),
        ("share-2", "Attribution", "data-driven attribution splits conversion credit",
         "across the clicks / touchpoints on the path"),
        ("lock", "Consent & privacy", "consent mode → modeled conversions where users",
         "decline; aggregation, no raw PII in features"),
        ("scale", "Sampling with weights", "downsample non-clicks, re-weight by 1/rate;",
         "100B+ examples while keeping calibration intact"),
    ], ["Dataflow", "BigQuery", "Bigtable"], "Photon, Mesa / Napa")

    col(1300, 110, "FEATURES & REPRESENTATIONS", "brain-circuit", VIOLET, PURPLE, [
        ("hash", "Sparse ID embeddings", "query, keyword, ad, advertiser, domain IDs →",
         "huge hashed embedding tables (billions of params)"),
        ("text-search", "Query ↔ ad text", "attention / Transformer encoders + n-gram crosses",
         "over query, keyword, headline, landing page"),
        ("gem", "LLM signals (Gemini)", "query intent + landing-page understanding for broad",
         "match / AI Max, distilled into small fast encoders"),
        ("smartphone", "Context", "device, location, time, slot position, ad format,",
         "assets shown, page layout (top vs AI Overviews)"),
        ("history", "Historical stats", "smoothed CTR by advertiser / domain / query class;",
         "real-time counters updated from the stream"),
        ("database", "Feature store", "one definition used offline and online",
         "→ no train / serve skew"),
    ], ["Vertex AI Feature Store", "Bigtable", "TPU"], "Bigtable, Borg TPU jobs")

    col(40, 690, "CLICK & CONVERSION MODELS", "sparkles", ORANGE, ROSE, [
        ("brain-circuit", "pCTR model", "DNN: embeddings + attention + feature crosses;",
         "billions of weights, 100B+ examples (Factory Floor)"),
        ("refresh-cw", "Online / continuous learning", "CTR drifts hourly (news, seasons, new ads) →",
         "train continuously on the stream, push often"),
        ("cpu", "Efficiency", "Shampoo (2nd-order optimizer), distillation from",
         "bigger teachers, low precision → cost per query"),
        ("activity", "Reproducibility", "SmeLU instead of ReLU + ensembles → less",
         "prediction churn between retrains"),
        ("target", "pConv & conversion value", "per-auction conversion + value models for Smart",
         "Bidding; delayed-feedback aware, many conv / click"),
        ("eye-off", "Position / format bias", "model the effect of slot and format separately",
         "so ad quality is position-independent"),
    ], ["TPU v5p / Trillium", "JAX / TF", "Vertex AI Training"], "Borg TPU cells")

    col(670, 690, "QUALITY, BIDDING & SAFETY", "sliders-horizontal", PINK, PURPLE, [
        ("star", "Quality components", "ad relevance + landing-page experience models",
         "(surface to advertisers as Quality Score 1–10)"),
        ("trending-up", "Smart Bidding models", "auction-time conversion-rate / value prediction",
         "with context signals; seasonality adjustments"),
        ("gauge", "Budget pacing", "spend forecasts + bid landscapes → pacing",
         "multipliers so budgets last the whole day"),
        ("dice-5", "Exploration", "Smart Bidding Exploration: flexible tROAS (−5…30%)",
         "to win new query categories"),
        ("shield-ban", "Invalid-click models", "real-time + offline bot / click-fraud detectors",
         "→ advertisers are not charged"),
        ("gem", "Ads safety (Gemini)", "LLM policy review of ads, sites, advertisers; Google",
         "reports 8.3B bad ads blocked / removed in 2025"),
    ], ["TPU pods", "Vertex AI", "BigQuery"], "internal trainers on Borg")

    col(1300, 690, "EVAL, CALIBRATION & RELEASE", "rocket", GREEN, EMER, [
        ("flask-conical", "Offline metrics", "log loss, AUC, calibration bias = Σpred / Σlabel − 1,",
         "overall and per slice (advertiser, query class)"),
        ("scale", "Calibration", "price depends on bid × pCTR, so miscalibration",
         "= mispricing; calibration layers + slice checks"),
        ("repeat", "Auction simulation", "replay logged auctions with the new model →",
         "revenue, CPC, advertiser value, user metrics"),
        ("split", "Live A/B + holdbacks", "user ad CTR, long-term ad blindness, advertiser",
         "ROI, revenue per mille (RPM)"),
        ("users", "Advertiser guardrails", "no sudden spend / CPA swings for individual",
         "advertisers; reproducible predictions"),
        ("rocket", "Staged rollout", "shadow scoring → canary → ramp; continuous",
         "small updates with auto-rollback"),
    ], ["Vertex AI Model Registry", "BigQuery", "Dataflow"], "Mesa, A/B platform")

    s.conn("M620 365 H668", SLATE, "events", (644, 355))
    s.conn("M1250 365 H1298", CYAN, "labels", (1274, 355))
    s.conn("M1590 620 C1590 662 330 646 330 688", VIOLET, "features · embeddings · weighted examples", (960, 657))
    s.conn("M620 945 H668", ORANGE, "pCTR", (644, 935))
    s.conn("M1250 945 H1298", PINK, "models", (1274, 935))
    s.conn("M1590 1200 V1248", GREEN, "deploy → live auctions", (1602, 1229), anchor="start")
    s.conn("M140 1248 V1224 H20 V365 H38", YEL, dashed=True)
    s.vtext(20, 800, "new logs → retrain", 12, "#e5e7eb")

    s.card(40, 1250, 1840, 150, YEL, AMBER, "CONTINUOUS LEARNING & MARKET FEEDBACK", "refresh-cw")
    fb = [("refresh-cw", "Continuous training", ["new clicks reach the model", "within minutes to hours"]),
          ("clock", "Late conversions", ["labels keep arriving for weeks;", "bidding models re-trained"]),
          ("dice-5", "Exploration", ["new queries / ads get traffic", "→ less biased training data"]),
          ("users", "Advertisers adapt", ["bids, budgets, creatives change", "→ non-stationary market"]),
          ("shield-check", "Policy feedback", ["appeals + reviews improve", "the safety models"])]
    for i, (ic, t, d) in enumerate(fb):
        s.tile(56 + i * 365, 1300, 350, 84, ic, t, d, YEL)
    s.text(24, 1428, "Sources: Ad Click Prediction (KDD 2013), Factory Floor (arXiv 2209.05310), Shampoo, SmeLU, delayed feedback (arXiv 2101.02284), "
                     "Google Ads Help (Ad Rank, Smart Bidding, consent mode), 2025 Ads Safety Report. Counts are approximate.", 11.5, DIM)
    return s.render()


# --------------------------------------------------------------------------- online
def online():
    s = Neon(1900, 1470)
    s.text(24, 46, "Google Search Ads — online: one query → ads auction", 26, TXT, 700)
    s.text(24, 72, "Retrieve → filter → predict → bid → auction → assemble,", 13.5, DIM)
    s.text(24, 92, "in parallel with organic results (≈ 60 ms, illustrative).", 13.5, DIM)

    s.card(560, 100, 1316, 205, SLATE, SLATE2, "FUNNEL · ILLUSTRATIVE COUNTS", "list-filter")
    stages = [("ad index", "~10⁹ keywords + ads", SLATE, 112), ("matched", "~10k", ORANGE, 92), ("eligible", "~1k", RED, 76),
              ("scored", "~1k pCTR · pConv", PINK, 62), ("above thresholds", "~10s", AMBER, 50), ("shown", "0–4 top · 0–3 bottom", GREEN, 38)]
    for i, (name, cnt, c, h) in enumerate(stages):
        x = 590 + i * 212
        s.parts.append(f'<rect x="{x}" y="{218 - h / 2}" width="200" height="{h}" rx="10" fill="{c}" fill-opacity="0.16" '
                       f'stroke="{c}" stroke-width="1.6" filter="url(#gS)"/>')
        s.text(x + 100, 224, cnt, 15 if len(cnt) < 14 else 12.5, TXT, 700, anchor="middle")
        s.text(x + 100, 292, name, 12, DIM, 500, anchor="middle")
        if i < 5:
            s.conn(f"M{x + 202} 218 H{x + 210}", c)

    s.frame(270, 330, 1230, 1120, AMBER, "AD SERVING · GKE (BORG) · MULTI-REGION", "gcp:gke")

    s.card(24, 340, 222, 680, WHITE, SLATE, "SURFACES", "monitor-play")
    surf = [("search", "Google Search", ["text ads top / bottom", "of the results page"]),
            ("sparkles", "AI Overviews / Mode", ["ads within / below", "AI answers"]),
            ("shopping-cart", "Shopping", ["product listing ads", "(Merchant Center)"]),
            ("map-pin", "Maps", ["local search ads,", "promoted pins"]),
            ("globe", "Search partners", ["ads on partner", "search sites"]),
            ("monitor-play", "YouTube / Display", ["separate stacks; shared", "models + bidding"])]
    for i, (ic, t, d) in enumerate(surf):
        s.row(40, 400 + i * 98, ic, t, d, WHITE)
    s.text(40, 1000, "Web · Android · iOS", 11.5, DIM)
    s.card(24, 1060, 222, 390, SKY, SLATE, "EDGE", "router")
    s.bullets(40, 1120, [("DNS", "Cloud DNS, anycast"), ("LB", "global HTTPS LB (GFE)"), ("WAF", "Cloud Armor"),
                         ("GWS", "search frontend"), ("mixer", "ads ∥ organic results"), ("click", "click server (gclid)"),
                         ("route", "nearest healthy region")], SKY, gap=26)

    # row A
    s.card(290, 350, 270, 360, CYAN, BLUE, "QUERY UNDERSTANDING", "text-search")
    s.bullets(306, 410, [("query", "normalize, spell-correct"), ("intent", "commercial? category"),
                         ("embed", "LLM-distilled query vector"), ("context", "device, location, time"),
                         ("user", "signed-in signals if allowed"), ("page", "layout: top / AI Overview"),
                         ("lang", "locale, language"), ("sensitive", "some queries → no ads")], CYAN, gap=24)
    s.pills(306, 618, ["Bigtable", "Memorystore"], CYAN)
    s.text(306, 676, "≈ 5 ms", 11.5, DIM)

    s.card(600, 350, 580, 360, ORANGE, ROSE, "AD RETRIEVAL & MATCHING", "combine")
    cands = [("text-search", "Exact / phrase", ["keyword inverted", "index + close", "variants"]),
             ("combine", "Broad match", ["semantic match via", "query / keyword", "embeddings (ANN)"]),
             ("gem", "AI Max", ["keywordless: landing", "pages + assets ↔", "query intent"]),
             ("shopping-cart", "Shopping", ["product-feed match", "(Merchant Center)"]),
             ("globe", "Dynamic ads", ["ads generated from", "the advertiser site"]),
             ("users", "Audiences", ["remarketing, customer", "lists as bid signals"])]
    for i, (ic, t, d) in enumerate(cands):
        s.tile(616 + (i % 3) * 188, 400 + (i // 3) * 128, 176, 118, ic, t, d, ORANGE)
    s.text(616, 680, "match sources in parallel → ~10k candidate ads · ≈ 10 ms", 12, DIM)

    s.card(1220, 350, 260, 360, RED, CRIM, "ELIGIBILITY", "shield-ban")
    s.bullets(1236, 410, [("targeting", "geo, schedule, device"), ("negatives", "negative keywords"),
                          ("budget", "pacing gate: spend left?"), ("policy", "approved ads only"),
                          ("dedupe", "1 ad per advertiser"), ("privacy", "age / consent rules"),
                          ("sensitive", "restricted categories"), ("cost", "≈ 3 ms")], RED, gap=24)
    s.pills(1236, 618, ["Spanner (F1)"], RED)
    s.text(1236, 676, "~10k → ~1k", 11.5, DIM)

    # row B
    s.card(290, 770, 350, 360, PINK, PURPLE, "PREDICTION", "brain-circuit")
    s.bullets(306, 830, [("pCTR", "per ad × slot × format"), ("pConv", "conversion probability"),
                         ("value", "expected conversion value"), ("quality", "ad relevance, landing page"),
                         ("calibrated", "prices depend on it"), ("serving", "~1k ads, one batched TPU call")], PINK, gap=24)
    s.pills(306, 1040, ["TPU serving", "Bigtable"], PINK)
    s.text(306, 1096, "≈ 15 ms p99", 11.5, DIM)

    s.card(680, 770, 280, 360, VIOLET, PURPLE, "SMART BIDDING", "sliders-horizontal")
    s.text(696, 836, "tCPA:  bid = tCPA × pConv", 12.5, VIOLET, 700, font=MONO)
    s.text(696, 860, "tROAS: bid = E[value] ÷ tROAS", 12.5, VIOLET, 700, font=MONO)
    s.bullets(696, 900, [("max conv.", "λ-pacing to the budget"), ("explore", "flexible tROAS (−5…30%)"),
                         ("signals", "device, time, audience"), ("seasonality", "short-term adjustments"),
                         ("manual", "else advertiser max CPC")], VIOLET, gap=24)
    s.text(696, 1096, "≈ 3 ms", 11.5, DIM)

    s.card(1000, 770, 240, 360, AMBER, ORG2, "AUCTION", "gavel")
    s.text(1016, 836, "Ad Rank = f(bid,", 12.5, AMBER, 700, font=MONO)
    s.text(1016, 856, "  quality, assets,", 12.5, AMBER, 700, font=MONO)
    s.text(1016, 876, "  context, competition)", 12.5, AMBER, 700, font=MONO)
    s.bullets(1016, 914, [("thresholds", "per position"), ("allocate", "top / bottom slots"),
                          ("price", "min to hold rank"), ("pay", "actual CPC ≤ max bid")], AMBER, gap=24)
    s.text(1016, 1096, "≈ 2 ms", 11.5, DIM)

    s.card(1280, 770, 200, 360, GREEN, EMER, "CREATIVE", "layout-grid")
    s.bullets(1296, 830, [("RSA", "best headline combo"), ("assets", "sitelinks, callouts"), ("images", "image / price assets"),
                          ("AI assets", "Gemini-generated"), ("format", "fits slot + layout")], GREEN, gap=24)
    s.text(1296, 1096, "≈ 3 ms", 11.5, DIM)

    # row C
    s.card(290, 1180, 380, 250, TEAL, "#0ea5e9", "RESPONSE, CLICK & BILLING", "receipt")
    s.bullets(306, 1240, [("render", "'Sponsored' label + assets"), ("log", "impression + preds → Pub/Sub"),
                          ("click", "click server → gclid → site"), ("IVT", "invalid clicks not charged"),
                          ("spend", "budget counters updated"), ("billing", "ledger → invoices")], TEAL, gap=24)
    s.pills(306, 1394, ["Pub/Sub", "Memorystore", "Spanner"], TEAL)

    s.card(690, 1180, 380, 250, SKY, INDIGO, "CONVERSIONS & FEEDBACK", "target")
    s.bullets(706, 1240, [("tag", "Google tag fires on site"), ("offline", "CRM uploads via gclid"),
                          ("enhanced", "hashed first-party data"), ("consent", "modeled conversions"),
                          ("attribution", "data-driven attribution"), ("labels", "→ training, days later")], SKY, gap=24)
    s.pills(706, 1394, ["Pub/Sub", "Dataflow", "BigQuery"], SKY)

    s.card(1090, 1180, 390, 250, SLATE, SLATE2, "LATENCY & FALLBACKS", "timer")
    s.text(1106, 1236, "≈ 60 ms p99 ads budget (illustrative)", 12.5, TXT, 600)
    segs = [(5, "query", CYAN), (10, "retrieve", ORANGE), (3, "", RED), (15, "predict", PINK), (3, "", VIOLET),
            (2, "", AMBER), (3, "", GREEN), (19, "network", SLATE)]
    bx = 1106
    for k, (ms, lab, c) in enumerate(segs):
        w = 358 * ms / 60
        s.parts.append(f'<rect x="{bx:.1f}" y="1248" width="{w - 2:.1f}" height="16" rx="3" fill="{c}" fill-opacity="0.85"/>')
        if lab:
            s.text(bx + 2, 1280 + (k % 2) * 13, f"{lab} {ms}", 10.5, c)
        bx += w
    s.bullets(1106, 1316, [("model slow", "→ lite model"), ("timeout", "→ organic only")], SLATE, gap=24)
    s.bullets(1290, 1316, [("pacing down", "→ throttle"), ("index stale", "→ last snapshot")], SLATE, gap=24)
    s.pills(1106, 1394, ["Cloud Monitoring", "Cloud Trace"], SLATE)

    # right column: shared services (official GCP icons in chips)
    right = [
        (340, 190, "CAMPAIGN DB", "gcp:cloud-spanner", CYAN, [("Spanner", "campaigns, keywords, bids (F1)"), ("budgets", "daily / monthly limits"),
                                                              ("targets", "tCPA / tROAS settings"), ("status", "policy approval state")]),
        (560, 150, "AD INDEX", "gcp:vertexai", ORANGE, [("inverted", "keyword → ads shards"), ("ANN", "Vector Search (ScaNN)"),
                                                         ("updates", "near-real-time from F1")]),
        (740, 190, "FEATURES", "gcp:bigtable", PINK, [("Bigtable", "advertiser / query stats"), ("counters", "real-time CTR, spend"),
                                                       ("Memorystore", "hot feature cache"), ("Feature Store", "offline = online defs")]),
        (960, 140, "MODEL SERVERS", "gcp:cloud-tpu", VIOLET, [("TPU pools", "pCTR, pConv, quality"), ("batching", "all candidates, one call"),
                                                               ("rollout", "canary by model version")]),
        (1130, 150, "BUDGET & PACING", "gcp:memorystore", AMBER, [("counters", "spend per campaign"), ("sync", "cross-region aggregation"),
                                                                  ("pacing", "throttle / bid multipliers")]),
        (1310, 140, "EXPERIMENTS", "split", GREEN, [("A/B", "query / user hashing"), ("guardrails", "RPM, user CTR, ROI"),
                                                   ("monitoring", "Cloud Monitoring")]),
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
    s.conn("M1350 710 V740 H465 V768", RED, "~1k eligible", (880, 734)); s.badge(760, 740, 4)
    s.conn("M640 950 H678", PINK, "preds", (659, 975)); s.badge(659, 928, 5)
    s.conn("M960 950 H998", VIOLET, "bids", (979, 975)); s.badge(979, 928, 6)
    s.conn("M1240 950 H1278", AMBER, "winners", (1259, 975)); s.badge(1259, 928, 7)
    s.conn("M1380 1130 V1155 H480 V1178", GREEN, "0–7 ads", (930, 1150)); s.badge(760, 1155, 8)
    s.conn("M290 1300 H248", TEAL, dashed=True); s.badge(269, 1278, 9)
    s.conn("M670 1300 H688", SKY, dashed=True)
    return s.render()


# --------------------------------------------------------------------------- deployment
def deployment():
    s = Neon(1900, 1520)
    s.text(24, 46, "Google Search Ads — deployment on Google Cloud", 26, TXT, 700)
    s.text(24, 72, "Official GCP icons per service, AWS equivalent (≈) under each tile, Google-internal names in tile text. "
                   "Badges: ①–④ query path · ⑤–⑦ events & billing · ⑧ advertiser writes · ⑨ training · ⑩ deploy.", 13.5, DIM)
    xs = [84 + i * 282 for i in range(6)]
    W, TH = 262, 112

    def band(y, h, label, icon, color, tiles):
        s.frame(64, y, 1716, h, color, label, icon)
        for i, (ic, title, lines, alt) in enumerate(tiles):
            s.tile(xs[i], y + 26, W, TH, ic, title, lines, color, alt)

    band(110, 160, "USERS, EDGE & CLICKS", "globe", WHITE, [
        ("smartphone", "Users", ["Search on web / app; AI Overviews,", "Shopping, Maps"], None),
        ("gcp:cloud-dns", "Cloud DNS", ["anycast; geo-routes to the", "nearest healthy region"], ("aws:amazon-route-53", "Route 53")),
        ("gcp:cloud-load-balancing", "Global HTTPS LB", ["GFE: TLS, L7 routing,", "health-based failover"], ("aws:elastic-load-balancing", "ALB + Global Accelerator")),
        ("gcp:cloud-armor", "Cloud Armor", ["WAF, DDoS, bot defense —", "first line vs click fraud"], ("aws:aws-waf", "AWS WAF + Shield")),
        ("search", "Search frontend", ["GWS: calls the ads mixer in", "parallel with organic search"], None),
        ("mouse-pointer-click", "Click server", ["logs click (gclid) → redirects", "to the advertiser's site"], ("aws:amazon-cloudfront", "CloudFront + Lambda@Edge")),
    ])
    for i in range(4):
        s.conn(f"M{xs[i] + W} 192 H{xs[i + 1] - 2}", WHITE)
    s.badge(xs[1] - 10, 172, 1)

    s.frame(64, 300, 1716, 430, AMBER, "ONLINE AD SERVING · GKE (BORG) · MULTI-REGION", "gcp:gke")
    s.text(xs[0], 340, "DATA STORES", 11, SKY, 700, font=MONO, ls=1)
    s.text(xs[2], 340, "MODEL SERVING", 11, PINK, 700, font=MONO, ls=1)
    s.text(xs[4], 340, "MICROSERVICES ON GKE · HPA  (≈ EKS)", 11, AMBER, 700, font=MONO, ls=1)
    rows = [350, 477, 604]
    stores = [
        (0, 0, "gcp:cloud-spanner", "Spanner (F1)", ["campaigns, keywords, bids, budgets;", "strongly consistent"], ("aws:amazon-aurora", "Aurora DSQL")),
        (1, 0, "gcp:memorystore", "Memorystore (Redis)", ["budget / spend counters,", "hot features"], ("aws:amazon-elasticache", "ElastiCache")),
        (0, 1, "table-2", "Ad serving index", ["inverted keyword → ad shards,", "built from F1 within minutes"], ("aws:amazon-opensearch-service", "OpenSearch")),
        (1, 1, "gcp:vertexai", "Vertex AI Feature Store", ["curated online features;", "same defs as offline"], ("aws:amazon-sagemaker-ai", "SageMaker Feature Store")),
        (0, 2, "gcp:cloud-storage", "Cloud Storage", ["model artifacts, index", "snapshots (Colossus)"], ("aws:amazon-simple-storage-service", "S3")),
        (1, 2, "gcp:bigtable", "Bigtable", ["advertiser / query stats,", "real-time CTR + spend counters"], ("aws:amazon-dynamodb", "DynamoDB")),
    ]
    for c, r, ic, t, d, alt in stores:
        s.tile(xs[c], rows[r], W, TH, ic, t, d, SKY, alt)
    mw = xs[3] + W - xs[2]
    models = [("gcp:vertexai", "Vertex AI Vector Search", ["broad match / AI Max semantic retrieval over keyword,",
                                                           "ad and landing-page embeddings (ScaNN)"], ("aws:amazon-opensearch-service", "OpenSearch k-NN")),
              ("gcp:cloud-tpu", "TPU node pools (GKE)", ["pCTR / pConv / quality models; all ~1k candidates",
                                                         "in one batched call · internal: Borg TPU cells"], ("aws:amazon-ec2", "EC2 Inf2 / GPU node groups on EKS")),
              ("gcp:vertexai", "Distilled LLM encoders", ["query-intent embeddings from Gemini-distilled",
                                                          "encoders; cached per frequent query"], ("aws:amazon-sagemaker-ai", "SageMaker endpoints"))]
    for r, (ic, t, d, alt) in enumerate(models):
        s.tile(xs[2], rows[r], mw, TH, ic, t, d, PINK, alt)
    micro = [
        (5, 0, "workflow", "Ads mixer", ["query understanding, fan-out,", "latency budget, fallbacks"]),
        (4, 0, "shuffle", "Retrieval & eligibility", ["match types in parallel;", "targeting, budget, policy gates"]),
        (4, 1, "brain-circuit", "Prediction service", ["pCTR / pConv / quality for", "every candidate (TPU)"]),
        (5, 1, "sliders-horizontal", "Smart Bidding service", ["auction-time bids from pConv,", "targets, pacing multipliers"]),
        (4, 2, "gavel", "Auction & creative", ["Ad Rank, thresholds, pricing;", "asset-combination ranking"]),
        (5, 2, "radio", "Impression logger", ["ads shown + predictions +", "prices → Pub/Sub (async)"]),
    ]
    for c, r, ic, t, d in micro:
        s.tile(xs[c], rows[r], W, TH, ic, t, d, AMBER)
    s.conn(f"M{xs[4] + W // 2} 248 V286 H{xs[5] + W // 2} V{rows[0] - 2}", WHITE); s.badge(xs[4] + W // 2 + 22, 272, 2)
    s.conn(f"M{xs[5]} {rows[0] + 56} H{xs[4] + W + 2}", AMBER); s.badge(xs[5] - 10, rows[0] + 34, 3)
    s.conn(f"M{xs[4]} {rows[0] + 56} H{xs[3] + W + 2}", PINK)
    s.conn(f"M{xs[4]} {rows[1] + 56} H{xs[3] + W + 2}", PINK); s.badge(xs[4] - 10, rows[1] + 84, 4)

    band(760, 160, "EVENTS, INVALID TRAFFIC & BILLING", "gcp:pubsub", YEL, [
        ("gcp:bigquery", "→ BigQuery", ["ads warehouse: reporting, label", "joins (Mesa / Napa)"], ("aws:amazon-redshift", "Redshift / Athena")),
        ("gcp:bigtable", "→ Bigtable counters", ["real-time CTR / spend stats,", "visible to serving in seconds"], ("aws:amazon-dynamodb", "DynamoDB")),
        ("gcp:dataflow", "Dataflow join", ["impression ↔ click ↔ conversion;", "exactly-once (Photon-style)"], ("aws:amazon-managed-service-for-apache-flink", "Managed Flink")),
        ("gcp:pubsub", "Pub/Sub", ["impressions, clicks, conversions;", "durable, replayable"], ("aws:amazon-kinesis-data-streams", "Kinesis / MSK")),
        ("shield-ban", "Invalid-traffic filter", ["real-time + offline bot / fraud", "detection → never billed"], ("aws:amazon-fraud-detector", "Fraud Detector / SageMaker")),
        ("receipt", "Billing ledger", ["charged clicks → spend, invoices;", "Spanner (F1), exactly-once"], ("aws:amazon-aurora", "Aurora ledger tables")),
    ])
    for i in (3, 2):
        s.conn(f"M{xs[i]} 842 H{xs[i - 1] + W + 2}", YEL)
    for i in (3, 4):
        s.conn(f"M{xs[i] + W} 842 H{xs[i + 1] - 2}", YEL)
    s.conn(f"M{xs[2] + 40} 898 V910 H{xs[0] + 200} V900", YEL)
    s.conn(f"M{xs[5] + W // 2} {rows[2] + TH} V744 H{xs[3] + W // 2} V784", AMBER, "impressions + clicks", (xs[4] + 110, 736))
    s.badge(xs[4] + 20, 744, 5)
    s.conn(f"M{xs[1] + W // 2} 786 V{rows[2] + TH + 2}", YEL, "counters in seconds", (xs[1] + W // 2 + 10, 750), anchor="start")
    s.badge(xs[1] + W // 2 - 22, 752, 6)

    band(950, 160, "ADVERTISER & POLICY PLANE", "megaphone", PINK, [
        ("megaphone", "Google Ads UI & API", ["campaigns, keywords, bids,", "budgets, assets (gRPC API)"], ("aws:amazon-api-gateway", "API Gateway + ECS")),
        ("gcp:vertexai", "Policy review (Gemini)", ["LLM + classifier review of ads,", "sites, advertisers; appeals"], ("aws:amazon-bedrock", "Bedrock + SageMaker")),
        ("globe", "Landing-page crawler", ["fetch + score pages: relevance,", "speed, policy (batch)"], ("aws:aws-batch", "AWS Batch")),
        ("target", "Conversion APIs", ["tag hits, offline uploads,", "enhanced conversions (hashed)"], ("aws:amazon-api-gateway", "API Gateway + Kinesis")),
        ("gcp:vertexai", "Asset generation", ["Gemini headlines / images for", "RSA & PMax (pre-generated)"], ("aws:amazon-bedrock", "Bedrock")),
        ("gcp:dataflow", "Ad index builder", ["F1 changes → keyword index +", "embeddings (minutes)"], ("aws:amazon-managed-service-for-apache-flink", "Managed Flink")),
    ])
    s.conn(f"M{xs[3] + W // 2} 974 V902", PINK, "conversions", (xs[3] + W // 2 + 10, 940), anchor="start")
    s.badge(xs[3] + W // 2 - 22, 940, 7)
    s.conn(f"M64 1032 H36 V406 H{xs[0] - 2}", PINK)
    s.vtext(36, 700, "campaign edits → Spanner (F1) → ad index (minutes)", 12, "#f5d0fe")
    s.badge(36, 1000, 8)

    band(1140, 160, "TRAINING & EVAL (TPU)", "gcp:cloud-tpu", ORANGE, [
        ("gcp:cloud-storage", "Training data", ["joined logs → TFRecord on GCS;", "point-in-time features"], ("aws:amazon-simple-storage-service", "S3")),
        ("gcp:cloud-tpu", "TPU pods", ["continuous pCTR / pConv training;", "Shampoo, distillation"], ("aws:amazon-ec2", "EC2 Trn2 (Trainium)")),
        ("gcp:bigquery", "Auction simulator", ["replay logged auctions with new", "models → revenue, CPC, ROI"], ("aws:amazon-emr", "EMR / Athena replay")),
        ("gcp:vertexai", "Vertex AI Model Registry", ["versions, calibration reports,", "approval gates"], ("aws:amazon-sagemaker-ai", "SageMaker Model Registry")),
        ("gcp:cloud-build", "CI/CD", ["Cloud Build + Artifact Registry", "+ Cloud Deploy canary"], ("aws:aws-codepipeline", "CodePipeline + ECR")),
        ("gcp:vertexai", "Vertex AI Pipelines", ["train → calibrate → simulate", "→ push"], ("aws:amazon-sagemaker-ai", "SageMaker Pipelines")),
    ])
    for i in (0, 1, 2):
        s.conn(f"M{xs[i] + W} 1222 H{xs[i + 1] - 2}", ORANGE)
    s.conn(f"M330 900 V925 H356 V1164", YEL, "examples", (366, 1132), anchor="start")
    s.badge(356, 1030, 9)
    s.conn(f"M1780 1222 H1830 V520 H1782", GREEN)
    s.vtext(1850, 860, "deploy models · indexes · calibration", 12, "#d1fae5")
    s.badge(1830, 1190, 10)

    band(1330, 160, "OPS, EXPERIMENTS, PRIVACY & GOVERNANCE", "gcp:cloud-monitoring", SLATE, [
        ("gcp:cloud-monitoring", "Cloud Monitoring", ["QPS, p99, spend anomalies,", "calibration drift (Monarch)"], ("aws:amazon-cloudwatch", "CloudWatch")),
        ("gcp:trace", "Logging + Trace", ["per-query traces across the", "ads fan-out (Dapper)"], ("aws:aws-x-ray", "CloudWatch Logs + X-Ray")),
        ("split", "A/B experiments", ["query / user hashing; RPM, user", "CTR, advertiser ROI guardrails"], None),
        ("gcp:data-loss-prevention-api", "Privacy & consent", ["consent mode, retention limits,", "DLP scans, aggregation"], ("aws:amazon-macie", "Macie + Lake Formation")),
        ("gcp:identity-and-access-management", "Security", ["IAM, VPC Service Controls,", "CMEK; least privilege"], ("aws:aws-identity-and-access-management", "IAM + KMS")),
        ("refresh-cw", "Resilience", ["multi-region active-active;", "on failure: organic only"], ("aws:aws-global-accelerator", "multi-region + Global Accelerator")),
    ])
    return s.render()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, fn, h in (("offline", offline, 1440), ("online", online, 1470), ("deployment", deployment, 1520)):
        svg = fn()
        (OUT / f"{name}.svg").write_text(svg)
        print(OUT / f"{name}.svg")
        if "--png" in sys.argv:
            svg_to_png(svg, f"/tmp/claude-1000/-home-rahul-projects/21dee9c8-0346-45b2-bb8a-d856b36b7bd4/scratchpad/ads_{name}.png", 1900, h)
