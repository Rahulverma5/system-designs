"""Google Search + AI Overviews diagrams (medium depth): offline, online, deployment."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pages import (AMBER, CYAN, BLUE, GREEN, EMER, ORANGE, ROSE, PINK, PURPLE, RED, CRIM, SKY, INDIGO, SLATE, SLATE2,  # noqa: E402
                   TEAL, VIOLET, WHITE, YEL, deployment_page, offline_page, online_page, write)

OUT = Path(__file__).resolve().parents[2] / "google-search-ai"


def offline():
    return offline_page(
        "Google Search + AI Overviews — offline: crawl, index, signals & models",
        "Medium-depth view based on Google's public docs (How Search Works, ranking-systems guide, I/O 2025 AI Mode post). "
        "Infra as GCP services, Google-internal equivalents in italics.",
        [
            ("CRAWL & INDEX", "globe", [
                ("globe", "Crawling", "discover + fetch pages; crawl budget and politeness;", "re-crawl rate follows how often a page changes"),
                ("file-text", "Render & parse", "run JavaScript, extract text, links, structured data;", "choose a canonical URL among duplicates"),
                ("shield-ban", "Spam & duplicates", "spam classifiers + near-duplicate detection", "before content enters the index"),
                ("layers", "Inverted index", "term → postings (doc, positions), sharded by doc;", "fresh tier (minutes) + main tier"),
                ("combine", "Embedding index", "dense passage / document vectors for semantic", "matching, served with ANN"),
                ("network", "Link graph", "links + anchor text → importance and", "topical signals (PageRank-style)"),
            ], ["Cloud Storage", "Dataflow", "Bigtable"], "Googlebot, Caffeine-style incremental indexing, Colossus"),
            ("LABELS & SIGNALS", "users", [
                ("users", "Quality raters", "humans rate results with public guidelines", "(needs met, page quality) → eval + training"),
                ("mouse-pointer-click", "Interaction signals", "clicks, long clicks, quick backs, reformulations;", "aggregated and debiased for position"),
                ("split", "Side-by-side ratings", "raters compare two result pages for the same", "query → launch evidence"),
                ("message-square", "AI answer ratings", "helpfulness, factuality, correct citations;", "LLM autoraters checked against humans"),
                ("clock", "Freshness need", "does this query need new content? (news, events)", "labelled per query class"),
                ("lock", "Privacy", "aggregation + thresholds; no raw personal", "data in ranking features"),
            ], ["BigQuery", "Dataflow"], "rater platform, logs warehouse"),
            ("QUERY & DOC UNDERSTANDING", "brain-circuit", [
                ("text-search", "Query understanding", "spelling, synonyms, entities, intent, locale;", "language models read the whole query"),
                ("brain-circuit", "Semantic matching", "map words to concepts so pages match without", "the exact query terms"),
                ("file-text", "Passage understanding", "score sections of a long page, not only", "the whole document"),
                ("gem", "Knowledge Graph", "entities + facts for panels and for", "grounding generated answers"),
                ("star", "Page quality signals", "helpful, original, reliable content; reviews;", "spam and low-quality demotion"),
                ("newspaper", "Freshness & local", "time-sensitive and location-sensitive", "signals per document"),
            ], ["TPU", "Vertex AI", "Bigtable"], "Borg TPU jobs, Knowledge Graph store"),
            ("RANKING MODELS", "list-ordered", [
                ("list-ordered", "Multi-stage ranking", "cheap retrieval → feature-based ranker → neural", "re-ranker on the top few hundred"),
                ("combine", "Learning to rank", "pairwise / listwise losses on rater labels +", "debiased interaction signals"),
                ("layers", "Diversity & dedup", "limit results per site, remove near-duplicates", "from the first page"),
                ("scale", "Reliable information", "favour authoritative sources for health, finance,", "news and crisis queries"),
                ("shield-check", "Spam demotion", "spam classifiers + manual actions demote", "manipulative pages"),
                ("cpu", "Distillation", "large teacher models → small fast rankers", "that fit the latency budget"),
            ], ["TPU pods", "JAX / TF", "Vertex AI Training"], "internal trainers on TPU"),
            ("AI OVERVIEWS / AI MODE", "sparkles", [
                ("gem", "Custom Gemini model", "LLM tuned for Search answers (Google: a custom", "Gemini 2.5 since I/O 2025)"),
                ("shuffle", "Query fan-out", "split a complex question into sub-queries, search", "them in parallel, merge the evidence"),
                ("search", "Grounding", "retrieve first, then generate only from top results;", "every claim links to a source"),
                ("sparkles", "Answer tuning", "SFT + preference tuning for helpful, factual,", "well-cited answers"),
                ("shield-ban", "Triggering & safety", "decide when an AI answer helps; skip sensitive", "or low-confidence queries"),
                ("zap", "Serving efficiency", "smaller models, caching popular answers,", "streaming tokens"),
            ], ["TPU", "Vertex AI", "Memorystore"], "Gemini serving on TPU"),
            ("EVAL & LAUNCH", "rocket", [
                ("users", "Rater-based quality score", "aggregate rater judgments on sampled queries", "→ an information-satisfaction metric"),
                ("split", "Live experiments", "A/B on query traffic: clicks, abandonment,", "reformulation, long-term holdbacks"),
                ("flask-conical", "AI answer evals", "factuality + attribution checks (humans +", "autoraters), red-teaming"),
                ("message-circle-warning", "Slice analysis", "rare / long queries, health & finance,", "languages, new events"),
                ("rocket", "Launch review", "evidence from raters + experiments", "→ staged rollout"),
                ("refresh-cw", "Core updates", "periodic ranking updates; watch for", "regressions afterwards"),
            ], ["BigQuery", "Vertex AI Model Registry", "Dataflow"], "launch committee, experiment platform"),
        ],
        ["documents", "labels", "features · embeddings · labels", "rankers", "models", "deploy → live queries"],
        ("CONTINUOUS INDEXING & FEEDBACK", "refresh-cw", [
            ("globe", "Fresh crawl", ["news / changing pages re-crawled", "within minutes"]),
            ("layers", "Incremental index", ["new docs searchable without", "rebuilding the whole index"]),
            ("users", "Rater program", ["ongoing human judgments", "feed evals and training"]),
            ("message-square", "AI feedback", ["thumbs up / down + rater", "audits on AI answers"]),
            ("shield-ban", "Adversaries adapt", ["spam and SEO tactics change", "→ classifiers retrain"]),
        ]),
        "Sources: How Search Works, Google ranking-systems guide, Google I/O 2025 AI Mode post, Alphabet Q2 2025 results. "
        "Model internals beyond these are assumptions.",
    )


def online():
    return online_page({
        "title": "Google Search + AI Overviews — online: one query → results + AI answer",
        "sub": ["Retrieve → rank → blend in a few hundred ms; the AI answer", "is grounded on the top results and streams in (illustrative)."],
        "funnel": [("index", "100s of billions of pages"), ("retrieved", "~10k–100k"), ("ranked", "~1k"),
                   ("re-ranked", "~100"), ("AI grounding", "~10–20 sources"), ("shown", "10 links + AI answer")],
        "frame": ("SEARCH SERVING · GKE (BORG) · MULTI-REGION", "gcp:gke"),
        "surfaces": [("search", "Google Search", ["web + app", "results page"]),
                     ("sparkles", "AI Overviews", ["AI summary on top", "of results"]),
                     ("message-square", "AI Mode", ["conversational, deeper", "multi-step answers"]),
                     ("scan-search", "Lens / images", ["visual queries", "→ same backend"]),
                     ("newspaper", "News & verticals", ["news, video,", "shopping, local"]),
                     ("smartphone", "Voice / Assistant", ["spoken queries,", "short answers"])],
        "surfaces_foot": "Web · Android · iOS",
        "edge": [("DNS", "anycast"), ("LB", "global HTTPS LB"), ("WAF", "Cloud Armor, bots"), ("GWS", "search frontend"),
                 ("cache", "popular results"), ("CDN", "static assets"), ("route", "nearest region")],
        "row_a": (
            {"label": "QUERY UNDERSTANDING", "icon": "text-search", "c1": CYAN, "c2": BLUE,
             "bullets": [("spell", "correct typos"), ("intent", "navigational / info / local"), ("entities", "people, places, products"),
                         ("rewrite", "synonyms, expansions"), ("vector", "query embedding"), ("fresh?", "needs recent content?"),
                         ("safe", "SafeSearch, sensitive"), ("lang", "locale, language")],
             "pills": ["TPU", "Memorystore"], "foot": "≈ 20 ms"},
            {"label": "RETRIEVAL", "icon": "layers", "c1": ORANGE, "c2": ROSE,
             "tiles": [("text-search", "Inverted index", ["term postings across", "thousands of shards", "(lexical match)"]),
                       ("combine", "Semantic / ANN", ["query vector →", "nearest passages", "(meaning match)"]),
                       ("clock", "Fresh tier", ["pages indexed", "minutes ago"]),
                       ("gem", "Knowledge Graph", ["entity facts for", "panels + answers"]),
                       ("newspaper", "Verticals", ["news, images, video,", "shopping, local"]),
                       ("user-round", "Personal (opt-in)", ["signed-in context", "when allowed"])],
             "foot": "sources in parallel, each shard returns its top hits → ~10k–100k candidates · ≈ 60 ms"},
            {"label": "FILTERS", "icon": "shield-ban", "c1": RED, "c2": CRIM,
             "bullets": [("spam", "spam-flagged pages"), ("dedup", "near-duplicates"), ("legal", "removal requests"),
                         ("safe", "SafeSearch level"), ("lang", "wrong language"), ("diversity", "≤ ~2 per site"),
                         ("canonical", "one URL per page"), ("cost", "≈ 5 ms")],
             "foot": "→ ~1k"},
        ),
        "row_b": [
            {"label": "RANKING", "icon": "list-ordered", "c1": PINK, "c2": PURPLE,
             "bullets": [("L1", "feature-based ranker, ~1k docs"), ("L2", "neural re-ranker, top ~100"), ("signals", "relevance, quality, fresh"),
                         ("passages", "best section of each page"), ("reliable", "authority for health / news"), ("serving", "batched on TPU")],
             "pills": ["TPU serving", "Bigtable"], "foot": "≈ 60 ms"},
            {"label": "BLEND THE PAGE", "icon": "layout-grid", "c1": VIOLET, "c2": PURPLE,
             "bullets": [("links", "10 ranked results"), ("panels", "knowledge panel"), ("verticals", "news, images, video"),
                         ("snippets", "featured snippet"), ("ads", "from ads auction"), ("layout", "per device")],
             "foot": "≈ 10 ms"},
            {"label": "AI TRIGGER", "icon": "sparkles", "c1": AMBER, "c2": "#f97316",
             "bullets": [("helps?", "complex / multi-part"), ("skip", "nav, sensitive, low conf."), ("fan-out", "AI Mode: sub-queries"),
                         ("cache", "popular answers")],
             "foot": "≈ 5 ms"},
            {"label": "AI ANSWER", "icon": "gem", "c1": GREEN, "c2": EMER,
             "bullets": [("ground", "top ~10–20 sources"), ("generate", "LLM on TPU"), ("cite", "links per claim"),
                         ("check", "safety + quality"), ("stream", "tokens to page")],
             "foot": "~1–2 s, streamed"},
        ],
        "row_c": [
            {"label": "RESPONSE & LOGGING", "icon": "radio", "c1": TEAL, "c2": "#0ea5e9",
             "bullets": [("render", "results page, then AI answer"), ("log", "query, results, positions"), ("clicks", "click + dwell signals"),
                         ("privacy", "aggregated, retention limits"), ("feedback", "thumbs on AI answers"), ("labels", "→ evals, training")],
             "pills": ["Pub/Sub", "BigQuery"]},
            {"label": "EVAL LOOP", "icon": "users", "c1": SKY, "c2": INDIGO,
             "bullets": [("raters", "sampled queries rated"), ("autoraters", "LLM judges, calibrated"), ("SxS", "side-by-side for launches"),
                         ("A/B", "live query experiments"), ("holdback", "long-term effects"), ("slices", "health, news, rare")],
             "pills": ["BigQuery", "Vertex AI"]},
            {"label": "LATENCY & FALLBACKS", "title": "≈ 200 ms results p99 · AI answer streams later",
             "segs": [(20, "QU", CYAN), (60, "retrieve", ORANGE), (5, "", RED), (60, "rank", PINK), (10, "", VIOLET), (45, "network", SLATE)],
             "fallbacks": [("AI slow", "→ results only"), ("ranker slow", "→ L1 order"), ("shard slow", "→ skip shard"),
                           ("overload", "→ cached results")]},
        ],
        "right": [
            ("INDEX SERVING", "table-2", ORANGE, [("shards", "doc-partitioned postings"), ("replicas", "per region, for QPS"),
                                                  ("fresh tier", "small, updated in minutes"), ("snapshots", "Cloud Storage")]),
            ("SEMANTIC INDEX", "gcp:vertexai", ORANGE, [("ANN", "Vector Search (ScaNN)"), ("vectors", "passages + documents"),
                                                         ("updates", "streamed with fresh tier")]),
            ("DOC & ENTITY STORE", "gcp:bigtable", PINK, [("Bigtable", "doc features, snippets"), ("KG", "entity facts (Spanner)"),
                                                          ("Memorystore", "hot results cache"), ("signals", "quality, freshness")]),
            ("MODEL SERVERS", "gcp:cloud-tpu", VIOLET, [("rankers", "batched TPU inference"), ("LLM", "Gemini for AI answers"),
                                                        ("rollout", "canary by version")]),
            ("ANSWER CACHE", "gcp:memorystore", AMBER, [("popular", "cached AI answers"), ("TTL", "short for fresh topics"),
                                                         ("key", "normalized query + locale")]),
            ("EXPERIMENTS", "split", GREEN, [("A/B", "query / user hashing"), ("guardrails", "latency, abandonment"),
                                            ("monitoring", "Cloud Monitoring")]),
        ],
        "arrows": {3: "~100k", 4: "~1k docs", 5: "top 10", 6: "page", 7: "AI?", 8: "results + answer"},
    })


def deployment():
    return deployment_page({
        "title": "Google Search + AI Overviews — deployment on Google Cloud",
        "sub": "Official GCP icons per service, AWS equivalent (≈) under each tile. Badges: ①–④ query path · ⑤–⑥ logs & signals · "
               "⑦ crawl → index · ⑧ index publish · ⑨ training · ⑩ deploy.",
        "edge": ("USERS & EDGE", "globe", WHITE, [
            ("smartphone", "Users", ["web, app, voice, Lens;", "billions of queries / day"], None),
            ("gcp:cloud-dns", "Cloud DNS", ["anycast; nearest healthy", "region"], ("aws:amazon-route-53", "Route 53")),
            ("gcp:cloud-load-balancing", "Global HTTPS LB", ["TLS, L7 routing,", "failover"], ("aws:elastic-load-balancing", "ALB + Global Accelerator")),
            ("gcp:cloud-armor", "Cloud Armor", ["DDoS, bots, scraping", "abuse"], ("aws:aws-waf", "AWS WAF + Shield")),
            ("search", "Search frontend", ["builds the page; calls search,", "ads and AI answer in parallel"], None),
            ("gcp:cloud-cdn", "Cloud CDN", ["static assets, images,", "thumbnails"], ("aws:amazon-cloudfront", "CloudFront")),
        ]),
        "serving": ("SEARCH SERVING · GKE (BORG) · MULTI-REGION", "gcp:gke", [
            (0, 0, "gcp:cloud-spanner", "Spanner", ["Knowledge Graph entities", "+ facts; consistent"], ("aws:amazon-aurora", "Aurora / Neptune")),
            (1, 0, "gcp:memorystore", "Memorystore", ["results + AI answer cache,", "hot query features"], ("aws:amazon-elasticache", "ElastiCache")),
            (0, 1, "table-2", "Index shards", ["inverted index leaves,", "replicated per region"], ("aws:amazon-opensearch-service", "OpenSearch")),
            (1, 1, "gcp:vertexai", "Feature Store", ["doc quality + freshness", "signals for ranking"], ("aws:amazon-sagemaker-ai", "SageMaker Feature Store")),
            (0, 2, "gcp:cloud-storage", "Cloud Storage", ["index snapshots, models,", "crawled pages (Colossus)"], ("aws:amazon-simple-storage-service", "S3")),
            (1, 2, "gcp:bigtable", "Bigtable", ["doc features, snippets,", "click aggregates"], ("aws:amazon-dynamodb", "DynamoDB")),
        ], [
            ("gcp:vertexai", "Vertex AI Vector Search", ["semantic retrieval over passage / doc embeddings (ScaNN)",
                                                         "kept in sync with the fresh tier"], ("aws:amazon-opensearch-service", "OpenSearch k-NN")),
            ("gcp:cloud-tpu", "TPU pools: rankers", ["L1 / L2 rankers, query encoders; batched",
                                                     "inference per query · internal: Borg TPU"], ("aws:amazon-ec2", "EC2 Inf2 / GPU on EKS")),
            ("gcp:vertexai", "Gemini serving (TPU)", ["AI Overviews / AI Mode generation; streaming,",
                                                      "smaller variants + answer cache for cost"], ("aws:amazon-bedrock", "Bedrock / SageMaker LLM endpoints")),
        ], [
            (5, 0, "workflow", "Search root", ["fans out to retrieval, ranking,", "AI answer; latency budget"]),
            (4, 0, "shuffle", "Retrieval fan-out", ["query → index shards + ANN", "+ verticals; merge top hits"]),
            (4, 1, "list-ordered", "Ranking & blending", ["L1 → L2 rankers; builds the", "page with panels + verticals"]),
            (5, 1, "text-search", "Query understanding", ["spelling, intent, entities,", "query embedding"]),
            (4, 2, "sparkles", "AI answer orchestrator", ["trigger, fan-out, grounding,", "safety checks, streaming"]),
            (5, 2, "radio", "Query logger", ["query, results, clicks →", "Pub/Sub (aggregated)"]),
        ]),
        "events": ("LOGS & SIGNALS", "gcp:pubsub", YEL, [
            ("gcp:bigquery", "→ BigQuery", ["query + click logs for evals,", "training, analysis"], ("aws:amazon-redshift", "Redshift / Athena")),
            ("gcp:bigtable", "→ Bigtable aggregates", ["click / dwell aggregates as", "ranking features"], ("aws:amazon-dynamodb", "DynamoDB")),
            ("gcp:dataflow", "Dataflow", ["sessionize, debias, aggregate;", "privacy thresholds"], ("aws:amazon-managed-service-for-apache-flink", "Managed Flink")),
            ("gcp:pubsub", "Pub/Sub", ["query, click and feedback", "events"], ("aws:amazon-kinesis-data-streams", "Kinesis / MSK")),
            ("shield-ban", "Spam / abuse signals", ["bot queries, scraping,", "click spam filtered"], ("aws:aws-waf", "WAF bot control")),
            ("message-square", "AI answer feedback", ["thumbs, reports →", "eval queues"], ("aws:amazon-kinesis-data-streams", "Kinesis")),
        ]),
        "plane": ("CRAWL & INDEXING PLANE", "globe", PINK, [
            ("globe", "Crawler fleet", ["fetches pages; politeness +", "re-crawl scheduling"], ("aws:amazon-elastic-kubernetes-service", "EKS crawler fleet")),
            ("monitor", "Rendering service", ["headless browser runs JS", "before parsing"], ("aws:aws-fargate", "Fargate / EKS")),
            ("gcp:dataflow", "Parse & dedup", ["extract text, links; spam +", "duplicate detection"], ("aws:amazon-emr", "EMR / Glue")),
            ("gcp:pubsub", "URL frontier", ["queue of URLs to crawl /", "re-crawl, by priority"], ("aws:amazon-simple-queue-service", "SQS")),
            ("gcp:cloud-tpu", "Embedding jobs", ["passage / doc embeddings", "for semantic retrieval"], ("aws:aws-batch", "AWS Batch on GPU")),
            ("gcp:dataflow", "Index builder", ["incremental postings + fresh", "tier → publish shards"], ("aws:amazon-emr", "EMR")),
        ]),
        "training": ("TRAINING & EVAL (TPU)", "gcp:cloud-tpu", ORANGE, [
            ("gcp:cloud-storage", "Training data", ["rater labels + debiased", "interaction data"], ("aws:amazon-simple-storage-service", "S3")),
            ("gcp:cloud-tpu", "TPU pods", ["rankers, encoders, LLM tuning;", "distill to serving size"], ("aws:amazon-ec2", "EC2 Trn2 (Trainium)")),
            ("users", "Rater + autorater evals", ["sampled queries; side-by-side;", "AI factuality checks"], ("aws:amazon-sagemaker-ai", "SageMaker Ground Truth")),
            ("gcp:vertexai", "Model Registry", ["versions, eval reports,", "launch approvals"], ("aws:amazon-sagemaker-ai", "SageMaker Model Registry")),
            ("gcp:cloud-build", "CI/CD", ["Cloud Build + Artifact Registry", "+ canary deploys"], ("aws:aws-codepipeline", "CodePipeline + ECR")),
            ("gcp:vertexai", "Vertex AI Pipelines", ["data → train → eval → launch", "review → push"], ("aws:amazon-sagemaker-ai", "SageMaker Pipelines")),
        ]),
        "ops": ("OPS, EXPERIMENTS & GOVERNANCE", "gcp:cloud-monitoring", SLATE, [
            ("gcp:cloud-monitoring", "Cloud Monitoring", ["QPS, p99, index freshness,", "AI answer rate"], ("aws:amazon-cloudwatch", "CloudWatch")),
            ("gcp:trace", "Logging + Trace", ["per-query traces across", "the fan-out"], ("aws:aws-x-ray", "X-Ray")),
            ("split", "A/B experiments", ["query-level experiments;", "long-term holdbacks"], None),
            ("gcp:data-loss-prevention-api", "Privacy", ["log retention, aggregation,", "personal-context opt-in"], ("aws:amazon-macie", "Macie + Lake Formation")),
            ("gcp:identity-and-access-management", "Security", ["IAM, VPC-SC, CMEK"], ("aws:aws-identity-and-access-management", "IAM + KMS")),
            ("refresh-cw", "Resilience", ["multi-region; AI answer off", "→ results still served"], ("aws:aws-global-accelerator", "multi-region + Global Accelerator")),
        ]),
        "labels": {"events": "queries + clicks", "counters": "aggregates", "plane_up": "crawl events",
                   "gutter": "index builder → publish shards + ANN (minutes)", "examples": "labels", "deploy": "deploy models · index"},
    })


if __name__ == "__main__":
    png = "/tmp/claude-1000/-home-rahul-projects/21dee9c8-0346-45b2-bb8a-d856b36b7bd4/scratchpad" if "--png" in sys.argv else None
    write(OUT, [("offline", offline(), 1440), ("online", online(), 1470), ("deployment", deployment(), 1520)], png)
