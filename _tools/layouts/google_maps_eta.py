"""Google Maps ETA & routing diagrams (medium depth): offline, online, deployment."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pages import (AMBER, CYAN, BLUE, GREEN, EMER, ORANGE, ROSE, PINK, PURPLE, RED, CRIM, SKY, INDIGO, SLATE,  # noqa: E402
                   TEAL, VIOLET, WHITE, YEL, deployment_page, offline_page, online_page, write)

OUT = Path(__file__).resolve().parents[2] / "google-maps-eta"


def offline():
    return offline_page(
        "Google Maps ETA & routing — offline: traces, road graph & models",
        "Medium-depth view based on Google's Maps 101 post, DeepMind's graph-network ETA work (CIKM 2021) and Google's route-preference "
        "learning paper (2024). Infra as GCP services, Google-internal equivalents in italics.",
        [
            ("DATA SOURCES", "radio", [
                ("navigation", "Location traces", "anonymized, aggregated speeds from phones that", "opted in (navigation, location history)"),
                ("map", "Road graph", "segments, lanes, speed limits, turn restrictions,", "tolls; from authoritative data + imagery"),
                ("history", "Historical traffic", "typical speed per segment by time of week", "(e.g. Monday 8 a.m. vs Sunday)"),
                ("message-circle-warning", "Incidents & reports", "crashes, closures, construction from users", "and official feeds"),
                ("calendar", "Context", "time, day, holidays, weather, events", "(stadium games, school terms)"),
                ("flag", "Completed trips", "actual travel time per route → the ground truth", "for ETA training"),
            ], ["Pub/Sub", "Dataflow", "BigQuery", "Cloud Storage"], "location pipelines, Colossus"),
            ("MAP MATCHING & LABELS", "git-merge", [
                ("route", "Map matching", "snap noisy GPS points to road segments", "(HMM / Viterbi over the graph)"),
                ("gauge", "Segment speeds", "aggregate matched traces into speeds per", "segment per few minutes"),
                ("layers", "Supersegments", "group ~20 adjacent segments (50–100 m each) with", "shared traffic into one prediction unit"),
                ("target", "Labels", "actual traversal time of each supersegment", "+ full-trip time for evaluation"),
                ("filter", "Cleaning", "drop parking, stops, GPS jumps, walking", "speeds on roads"),
                ("lock", "Privacy", "aggregate across many users; trim trip ends;", "no individual traces in features"),
            ], ["Dataflow", "BigQuery", "Bigtable"], "map-matching pipelines"),
            ("FEATURES", "brain-circuit", [
                ("activity", "Real-time speeds", "speeds per segment over the last few minutes", "from live traces"),
                ("history", "Historical profiles", "typical speed for this segment at this", "time of week"),
                ("map", "Static road features", "length, lanes, road class, speed limit,", "number of turns and lights"),
                ("network", "Graph neighbourhood", "traffic on connected segments upstream", "and downstream"),
                ("message-circle-warning", "Incidents", "closures, crashes, construction near", "the segment"),
                ("calendar", "Context", "time, day, holiday, weather, events", ""),
            ], ["Bigtable", "Vertex AI Feature Store", "BigQuery"], "Bigtable"),
            ("ETA MODELS", "sparkles", [
                ("history", "Baseline", "blend historical profile with live speed", "(strong and cheap)"),
                ("network", "Graph neural network", "message passing over each supersegment's road", "graph → travel time for the supersegment"),
                ("clock", "Multiple horizons", "predict for 'now' and for the time you will", "actually reach each segment"),
                ("scale", "Robust losses", "combine losses to limit the damage of outliers", "(e.g. Huber-style) and keep training stable"),
                ("refresh-cw", "Stable training", "adaptive learning-rate schedules + regular", "retrains as patterns shift"),
                ("route", "Route ETA", "sum supersegment times + turn / junction", "delays along the route"),
            ], ["TPU", "JAX / TF", "Vertex AI Training"], "TPU training jobs"),
            ("ROUTING MODELS", "route", [
                ("route", "Candidate routes", "fast shortest-path search on a preprocessed graph", "(e.g. contraction hierarchies)"),
                ("users", "Learned preferences", "inverse RL learns what drivers prefer from real", "trips (Google reports +16–24% route quality)"),
                ("leaf", "Eco-friendly routes", "fuel / energy model as a second", "objective"),
                ("ban", "Constraints", "closures, restrictions, tolls, ferries,", "vehicle type"),
                ("star", "Road quality", "prefer paved, straightforward roads", "over shortcuts"),
                ("refresh-cw", "Re-routing", "compare the current route vs alternatives", "as traffic changes"),
            ], ["Compute Engine", "Dataflow", "TPU"], "routing engine"),
            ("EVAL & RELEASE", "rocket", [
                ("flask-conical", "Offline metrics", "absolute % error; share of trips with a", "'bad ETA' (e.g. off by > x%)"),
                ("message-circle-warning", "Slices", "city, road class, time of day, incidents,", "long vs short trips"),
                ("split", "Live A/B", "ETA accuracy, route acceptance, re-route", "rate, arrival-time error"),
                ("eye-off", "Shadow mode", "new model predicts alongside production;", "compare before switching"),
                ("map", "Regional rollout", "launch city by city; watch for local", "regressions"),
                ("rocket", "Release", "canary → ramp; fast rollback", ""),
            ], ["Vertex AI Model Registry", "BigQuery", "Dataflow"], "experiment platform"),
        ],
        ["traces", "speeds + labels", "features · supersegments · labels", "ETAs", "models", "deploy → live routes"],
        ("CONTINUOUS UPDATES", "refresh-cw", [
            ("activity", "Live speeds", ["refreshed every few minutes", "from new traces"]),
            ("refresh-cw", "Model retrains", ["regular retrains as traffic", "patterns change"]),
            ("map", "New roads", ["map edits + imagery update", "the road graph"]),
            ("message-circle-warning", "Incidents", ["user + official reports", "within minutes"]),
            ("calendar", "Seasonal shifts", ["holidays, school terms,", "events, lockdowns"]),
        ]),
        "Sources: Google Maps 101 (2020), DeepMind traffic-prediction blog + CIKM 2021 paper, Massively Scalable Inverse RL in Google Maps (2024). "
        "Details beyond these are assumptions.",
    )


def online():
    return online_page({
        "title": "Google Maps — online: one route request → ETA",
        "sub": ["Candidate routes → supersegment ETAs → route ranking", "in a few hundred ms; navigation re-checks every few minutes."],
        "funnel": [("road graph", "~10⁸ segments"), ("candidate routes", "~3–10"), ("supersegments", "~10s–100s / route"),
                   ("ETA predictions", "1 per supersegment"), ("ranked routes", "top 3"), ("shown", "best + 2 alternates")],
        "frame": ("ROUTING SERVING · GKE (BORG) · MULTI-REGION", "gcp:gke"),
        "surfaces": [("navigation", "Maps navigation", ["turn-by-turn on", "Android / iOS"]),
                     ("car", "In-car", ["Android Auto,", "CarPlay, built-in"]),
                     ("search", "Search directions", ["'drive to …' in", "Google Search"]),
                     ("code-xml", "Routes API", ["delivery, ride-hailing,", "logistics apps"]),
                     ("map-pin", "Places / ETA chips", ["'15 min away'", "on listings"]),
                     ("bike", "Other modes", ["walk, bike, transit", "(separate models)"])],
        "surfaces_foot": "Android · iOS · cars · API",
        "edge": [("DNS", "anycast"), ("LB", "global HTTPS LB"), ("API", "keys, quotas"), ("WAF", "Cloud Armor"),
                 ("CDN", "map tiles"), ("auth", "user / API key"), ("route", "nearest region")],
        "row_a": (
            {"label": "REQUEST & CONTEXT", "icon": "map-pin", "c1": CYAN, "c2": BLUE,
             "bullets": [("from / to", "geocoded points"), ("mode", "drive, 2-wheeler, …"), ("depart", "now or a future time"),
                         ("prefs", "avoid tolls / highways"), ("vehicle", "fuel / EV type"), ("location", "current GPS + heading"),
                         ("live", "traffic snapshot time"), ("user", "saved prefs (opt-in)")],
             "pills": ["Memorystore", "Bigtable"], "foot": "≈ 10 ms"},
            {"label": "CANDIDATE ROUTES", "icon": "route", "c1": ORANGE, "c2": ROSE,
             "tiles": [("route", "Fastest path", ["shortest path on", "preprocessed graph", "with live weights"]),
                       ("shuffle", "Alternates", ["meaningfully different", "routes (not tiny", "variations)"]),
                       ("users", "Preference costs", ["learned driver", "preferences as", "edge costs"]),
                       ("leaf", "Eco route", ["lowest fuel /", "energy option"]),
                       ("ban", "Constraint-aware", ["closures, tolls,", "restrictions"]),
                       ("clock", "Time-dependent", ["traffic at the time", "you reach each road"])],
             "foot": "graph search on an in-memory road graph → ~3–10 candidate routes · ≈ 50 ms"},
            {"label": "CONSTRAINTS", "icon": "shield-ban", "c1": RED, "c2": CRIM,
             "bullets": [("closures", "live road closures"), ("turns", "turn restrictions"), ("vehicle", "height / weight / type"),
                         ("prefs", "tolls, ferries, highways"), ("access", "private / restricted"), ("quality", "unpaved, unsafe"),
                         ("legal", "region rules"), ("cost", "≈ 5 ms")],
             "foot": "→ valid routes only"},
        ),
        "row_b": [
            {"label": "SUPERSEGMENT ETA", "icon": "network", "c1": PINK, "c2": PURPLE,
             "bullets": [("split", "route → supersegments"), ("features", "live + historical speeds"), ("model", "graph net per supersegment"),
                         ("horizon", "time you'll arrive there"), ("batch", "all supersegments, one call"), ("fallback", "historical + live blend")],
             "pills": ["TPU / CPU serving", "Bigtable"], "foot": "≈ 40 ms"},
            {"label": "ROUTE ETA", "icon": "clock", "c1": VIOLET, "c2": PURPLE,
             "formula": ["ETA = Σ supersegment time", "    + turn & junction delay"],
             "bullets": [("uncertainty", "range for long trips"), ("arrival", "local arrival time"), ("traffic", "colour per segment")],
             "foot": "≈ 5 ms"},
            {"label": "RANK ROUTES", "icon": "list-ordered", "c1": AMBER, "c2": "#f97316",
             "bullets": [("time", "ETA (main term)"), ("prefs", "learned preferences"), ("simple", "fewer turns"),
                         ("eco", "fuel when similar"), ("diverse", "distinct alternates")],
             "foot": "≈ 5 ms"},
            {"label": "RESPONSE", "icon": "navigation", "c1": GREEN, "c2": EMER,
             "bullets": [("routes", "best + alternates"), ("ETA", "arrival time"), ("traffic", "segment colours"),
                         ("alerts", "incidents ahead"), ("steps", "turn-by-turn")],
             "foot": "≈ 5 ms"},
        ],
        "row_c": [
            {"label": "NAVIGATION SESSION", "icon": "navigation", "c1": TEAL, "c2": "#0ea5e9",
             "bullets": [("refresh", "re-check ETA every few min"), ("re-route", "if a faster route appears"), ("off-route", "recompute from GPS"),
                         ("incidents", "push new alerts"), ("arrival", "log actual time"), ("battery", "low-frequency updates")],
             "pills": ["Pub/Sub", "Memorystore"]},
            {"label": "PROBE FEEDBACK", "icon": "radio", "c1": SKY, "c2": INDIGO,
             "bullets": [("traces", "anonymized GPS points"), ("match", "snap to segments"), ("aggregate", "speeds per segment"),
                         ("privacy", "only aggregates kept"), ("live", "→ live speeds in minutes"), ("labels", "→ trip times for training")],
             "pills": ["Pub/Sub", "Dataflow", "Bigtable"]},
            {"label": "LATENCY & FALLBACKS", "title": "≈ 150 ms p99 for a route request (illustrative)",
             "segs": [(10, "ctx", CYAN), (50, "routes", ORANGE), (5, "", RED), (40, "ETA", PINK), (10, "", VIOLET), (35, "network", SLATE)],
             "fallbacks": [("model down", "→ hist. + live"), ("no live data", "→ historical"), ("graph stale", "→ last snapshot"),
                           ("overload", "→ fewer alternates")]},
        ],
        "right": [
            ("ROAD GRAPH", "gcp:cloud-spanner", CYAN, [("Spanner", "authoritative map data"), ("snapshot", "compiled routing graph"),
                                                       ("in-memory", "loaded per routing server"), ("updates", "edits + closures")]),
            ("LIVE TRAFFIC", "gcp:bigtable", ORANGE, [("Bigtable", "speed per segment, minutes"), ("history", "time-of-week profiles"),
                                                      ("incidents", "active alerts")]),
            ("MODEL SERVERS", "gcp:cloud-tpu", PINK, [("ETA model", "batched graph-net inference"), ("CPU / TPU", "small model, high QPS"),
                                                      ("rollout", "canary by region"), ("cache", "recent supersegment ETAs")]),
            ("ROUTING ENGINE", "gcp:compute-engine", VIOLET, [("graph search", "preprocessed shortcuts"), ("memory", "graph held in RAM"),
                                                              ("shards", "by region")]),
            ("SESSION STORE", "gcp:memorystore", AMBER, [("active trips", "route + position"), ("re-check", "scheduled refresh"),
                                                          ("TTL", "ends at arrival")]),
            ("EXPERIMENTS", "split", GREEN, [("A/B", "per user / per trip"), ("guardrails", "ETA error, latency"),
                                            ("monitoring", "Cloud Monitoring")]),
        ],
        "arrows": {3: "~3–10", 4: "valid routes", 5: "times", 6: "ETAs", 7: "best 3", 8: "routes + ETA"},
    })


def deployment():
    return deployment_page({
        "title": "Google Maps ETA & routing — deployment on Google Cloud",
        "sub": "Official GCP icons per service, AWS equivalent (≈) under each tile. Badges: ①–④ route request · ⑤–⑥ probes → live speeds · "
               "⑦ map edits · ⑧ graph publish · ⑨ training · ⑩ deploy.",
        "edge": ("USERS, APPS & EDGE", "globe", WHITE, [
            ("smartphone", "Users & apps", ["Maps app, cars, Search,", "Routes API customers"], None),
            ("gcp:cloud-dns", "Cloud DNS", ["anycast; nearest healthy", "region"], ("aws:amazon-route-53", "Route 53")),
            ("gcp:cloud-load-balancing", "Global HTTPS LB", ["TLS, L7 routing,", "failover"], ("aws:elastic-load-balancing", "ALB + Global Accelerator")),
            ("gcp:cloud-armor", "Cloud Armor", ["DDoS, bots, abusive", "API traffic"], ("aws:aws-waf", "AWS WAF + Shield")),
            ("gcp:apigee", "API gateway", ["API keys, quotas, billing", "for the Routes API"], ("aws:amazon-api-gateway", "API Gateway")),
            ("gcp:cloud-cdn", "Cloud CDN", ["map tiles, static assets"], ("aws:amazon-cloudfront", "CloudFront")),
        ]),
        "serving": ("ROUTING SERVING · GKE (BORG) · MULTI-REGION", "gcp:gke", [
            (0, 0, "gcp:cloud-spanner", "Spanner", ["authoritative map data,", "road attributes"], ("aws:amazon-aurora", "Aurora")),
            (1, 0, "gcp:memorystore", "Memorystore", ["active navigation sessions,", "hot ETAs"], ("aws:amazon-elasticache", "ElastiCache")),
            (0, 1, "gcp:cloud-storage", "Routing graph snapshot", ["compiled, preprocessed graph", "loaded into RAM"], ("aws:amazon-simple-storage-service", "S3")),
            (1, 1, "gcp:vertexai", "Feature Store", ["historical speed profiles,", "static road features"], ("aws:amazon-sagemaker-ai", "SageMaker Feature Store")),
            (0, 2, "gcp:cloud-storage", "Cloud Storage", ["models, supersegment", "definitions"], ("aws:amazon-simple-storage-service", "S3")),
            (1, 2, "gcp:bigtable", "Bigtable", ["live speeds per segment,", "incidents"], ("aws:amazon-dynamodb", "DynamoDB")),
        ], [
            ("gcp:compute-engine", "Routing engine (in-memory)", ["graph search on the preprocessed road graph; sharded",
                                                                  "by region, memory-optimized machines"], ("aws:amazon-ec2", "EC2 memory-optimized")),
            ("gcp:cloud-tpu", "ETA model serving", ["graph-net ETA per supersegment; batched;",
                                                    "CPU or TPU depending on load"], ("aws:amazon-sagemaker-ai", "SageMaker endpoints")),
            ("gcp:vertexai", "Preference / eco models", ["learned driver-preference edge costs and",
                                                         "fuel model, precomputed per edge"], ("aws:amazon-sagemaker-ai", "SageMaker batch")),
        ], [
            (5, 0, "workflow", "Directions frontend", ["parses request, fans out,", "assembles the response"]),
            (4, 0, "route", "Route candidate service", ["calls the routing engine for", "fastest + alternates"]),
            (4, 1, "clock", "ETA service", ["splits routes into", "supersegments, calls model"]),
            (5, 1, "list-ordered", "Route ranking", ["ETA + preferences + eco;", "picks best + alternates"]),
            (4, 2, "navigation", "Navigation sessions", ["re-checks ETA, re-routes,", "pushes incidents"]),
            (5, 2, "radio", "Trip logger", ["route, ETA, actual arrival", "→ Pub/Sub"]),
        ]),
        "events": ("PROBES & LIVE TRAFFIC", "gcp:pubsub", YEL, [
            ("gcp:bigquery", "→ BigQuery", ["historical speeds, trip logs", "for training + evaluation"], ("aws:amazon-redshift", "Redshift / Athena")),
            ("gcp:bigtable", "→ Bigtable live speeds", ["speed per segment, updated", "every few minutes"], ("aws:amazon-dynamodb", "DynamoDB")),
            ("gcp:dataflow", "Dataflow", ["map matching + speed", "aggregation, privacy filters"], ("aws:amazon-managed-service-for-apache-flink", "Managed Flink")),
            ("gcp:pubsub", "Pub/Sub", ["anonymized location probes,", "trip + incident events"], ("aws:amazon-kinesis-data-streams", "Kinesis / MSK")),
            ("message-circle-warning", "Incident ingestion", ["user reports + official", "feeds, de-duplicated"], ("aws:amazon-eventbridge", "EventBridge")),
            ("lock", "Privacy aggregation", ["k-anonymity style thresholds,", "trip-end trimming"], ("aws:amazon-macie", "Macie / Clean Rooms")),
        ]),
        "plane": ("MAP DATA PLANE", "map", PINK, [
            ("map", "Map editing & sources", ["authoritative data, user", "edits, partners"], ("aws:amazon-location-service", "Location Service data")),
            ("gcp:vertexai", "Imagery extraction", ["read signs, lanes, speed", "limits from imagery"], ("aws:amazon-rekognition", "Rekognition / SageMaker")),
            ("gcp:dataflow", "Road graph builder", ["merge sources → validated", "road graph"], ("aws:aws-glue", "Glue / EMR")),
            ("gcp:pubsub", "Closures & events", ["road closures, events,", "construction → stream"], ("aws:amazon-simple-queue-service", "SQS")),
            ("layers", "Supersegment builder", ["group segments with shared", "traffic into units"], ("aws:aws-batch", "AWS Batch")),
            ("gcp:compute-engine", "Graph preprocessing", ["shortcut preprocessing for", "fast route search"], ("aws:aws-batch", "AWS Batch")),
        ]),
        "training": ("TRAINING & EVAL", "gcp:cloud-tpu", ORANGE, [
            ("gcp:cloud-storage", "Training data", ["supersegment traversal", "times + features"], ("aws:amazon-simple-storage-service", "S3")),
            ("gcp:cloud-tpu", "TPU training", ["graph-net ETA models;", "regular retrains"], ("aws:amazon-ec2", "EC2 Trn2 / GPU")),
            ("users", "Preference learning", ["inverse RL on real trips at", "planet scale (batch)"], ("aws:aws-batch", "AWS Batch on GPU")),
            ("gcp:vertexai", "Model Registry", ["versions + per-city eval", "reports"], ("aws:amazon-sagemaker-ai", "SageMaker Model Registry")),
            ("gcp:cloud-build", "CI/CD", ["Cloud Build + Artifact Registry", "+ regional canary"], ("aws:aws-codepipeline", "CodePipeline + ECR")),
            ("gcp:vertexai", "Vertex AI Pipelines", ["data → train → shadow →", "regional rollout"], ("aws:amazon-sagemaker-ai", "SageMaker Pipelines")),
        ]),
        "ops": ("OPS, EXPERIMENTS & GOVERNANCE", "gcp:cloud-monitoring", SLATE, [
            ("gcp:cloud-monitoring", "Cloud Monitoring", ["ETA error per city, p99,", "live-speed freshness"], ("aws:amazon-cloudwatch", "CloudWatch")),
            ("gcp:trace", "Logging + Trace", ["per-request traces across", "routing + ETA"], ("aws:aws-x-ray", "X-Ray")),
            ("split", "A/B experiments", ["per-user / per-trip; route", "acceptance, ETA error"], None),
            ("gcp:data-loss-prevention-api", "Location privacy", ["aggregation thresholds,", "retention limits"], ("aws:amazon-macie", "Macie")),
            ("gcp:identity-and-access-management", "Security", ["IAM, VPC-SC, CMEK;", "API key protection"], ("aws:aws-identity-and-access-management", "IAM + KMS")),
            ("refresh-cw", "Resilience", ["multi-region; model down →", "historical-speed ETAs"], ("aws:aws-global-accelerator", "multi-region + Global Accelerator")),
        ]),
        "labels": {"events": "trip events", "counters": "live speeds", "plane_up": "closures",
                   "gutter": "graph builder → routing snapshot (hours) · closures (minutes)", "examples": "trip labels",
                   "deploy": "deploy models · graph"},
    })


if __name__ == "__main__":
    png = "/tmp/claude-1000/-home-rahul-projects/21dee9c8-0346-45b2-bb8a-d856b36b7bd4/scratchpad" if "--png" in sys.argv else None
    write(OUT, [("offline", offline(), 1440), ("online", online(), 1470), ("deployment", deployment(), 1520)], png)
