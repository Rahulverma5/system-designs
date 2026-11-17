"""Amazon demand forecasting — clean hub view of one nightly planning run (writes amazon-forecasting/online-clean.svg)."""
import math

from kit import AMB, BLU, BRN, FAINT, GRN, INK, MUTED, OCH, RED, TEAL, VIO, gauss, write

TAU = 6 / (6 + 0.8)  # critical ratio cu / (cu + co) from the README walkthrough ≈ 0.88


def fan(c, box):
    """History, then P10–P90 fan for the next weeks, with the Prime Day spike from covariates."""
    x, y, w, h = box
    x0, x1, y0, y1 = x + 18, x + w - 14, y + 44, y + 128
    xn = x0 + 0.42 * (x1 - x0)
    hist = [(x0 + k / 20 * (xn - x0), y1 - 25 - 8 * math.sin(k * 1.3) - (6 if k in (14, 15) else 0)) for k in range(21)]
    c.curve(hist, INK, 1.5)
    fut = []
    for k in range(21):
        u = k / 20
        mid = 25 + 4 * math.sin(k * 0.9) + 42 * gauss(u, 0.6, 0.05)
        spread = 6 + 22 * u + 14 * gauss(u, 0.6, 0.05)
        fut.append((xn + u * (x1 - xn), mid, spread))
    upper = [(px, y1 - (m + s)) for px, m, s in fut]
    lower = [(px, y1 - max(m - s, 2)) for px, m, s in fut]
    c.poly(upper + lower[::-1], VIO, 0.16)
    c.curve([(px, y1 - m) for px, m, _ in fut], VIO, 1.6)
    c.line(f"M{xn:.1f} {y0} V{y1}", FAINT, 1, "3 3")
    c.line(f"M{x0} {y1} H{x1}")
    c.t(xn - 4, y1 + 14, "today", 10, FAINT, a="end")
    c.t(x0 + 0.6 * (x1 - x0) * 0.58 + xn * 0.42 - x0 * 0.42 + 10, y0 + 4, "Prime Day", 10.5, VIO, 700)
    c.t(x1, y1 + 14, "P10–P90, 52 wks", 10, VIO, 600, a="end")


def newsvendor(c, box):
    """Lead-time demand distribution; order up to its critical-ratio quantile."""
    ox, oy, ow, oh = box
    x0, x1, y0, y1 = ox + 30, ox + ow - 24, oy + 56, oy + 190
    DMAX = 12000
    mu, sd = math.log(6000), 0.18  # lognormal lead-time demand (units), illustrative
    pdf = lambda d: math.exp(-((math.log(d) - mu) ** 2) / (2 * sd * sd)) / d
    xs = [DMAX * k / 300 for k in range(1, 301)]
    peak = max(pdf(d) for d in xs)
    X = lambda d: x0 + d / DMAX * (x1 - x0)
    pts = [(X(d), y1 - pdf(d) / peak * (y1 - y0)) for d in xs]
    q = math.exp(mu + sd * 1.175)  # z for 0.88
    c.poly([p for p in pts if p[0] <= X(q)], GRN, 0.16, close_to=y1)
    c.poly([p for p in pts if p[0] >= X(q)], RED, 0.22, close_to=y1)
    c.curve(pts, INK, 1.6)
    c.line(f"M{x0} {y1} H{x1}")
    c.line(f"M{X(q):.1f} {y0 - 6} V{y1 + 4}", INK, 1.4, "3 3")
    c.t(X(q) + 6, y0 + 4, f"order-up-to S = P{TAU * 100:.0f} ≈ {round(q, -2):,.0f}", 11.5, INK, 700)
    c.t(X(q) + 34, y1 - 6, "12% stockout risk", 10.5, RED, 600, halo=True)
    c.t(X(5200), y1 - 40, "88% covered", 10.5, GRN, 700, a="middle", halo=True)
    c.t(x0, y1 + 16, "0", 10.5, FAINT)
    c.t(x1, y1 + 16, "demand over lead time + review (units)", 10.5, FAINT, a="end")
    c.t(x0, y1 + 34, f"cu = $6 lost margin, co = $0.80 holding → τ = cu/(cu+co) = {TAU:.2f}", 11, AMB, 600)


def pinball(c, box):
    x, y = box[0] + 18, box[1]
    c.t(x, y + 52, f"Pinball loss for τ = {TAU:.2f}", 12, INK, 600)
    cx, cy, sx, sy = x + 104, y + 210, 92, 120
    c.line(f"M{x} {cy} H{x + 208} M{cx} {y + 72} V{cy + 6}")
    c.curve([(cx - sx, cy - (1 - TAU) * sy), (cx, cy), (cx + sx, cy - TAU * sy)], VIO, 2)
    c.t(cx + sx, cy - TAU * sy - 26, "under-forecast", 11, RED, 700, a="end")
    c.t(cx + sx, cy - TAU * sy - 12, f"slope {TAU:.2f}: lost sale", 10.5, RED, 500, a="end")
    c.t(cx - sx, cy - (1 - TAU) * sy - 22, "over-forecast", 11, BLU, 700)
    c.t(cx - sx, cy - (1 - TAU) * sy - 8, f"slope {1 - TAU:.2f}: holding", 10.5, BLU, 500)
    c.t(x + 208, cy + 16, "y − q", 10.5, FAINT, a="end")
    for i, n in enumerate(["Its minimizer is the τ-quantile,", "which is exactly the newsvendor", "order quantity. Train on the",
                           "loss the decision pays."]):
        c.t(x, y + 262 + i * 18, n, 12, INK if i == 0 else MUTED, 500 if i == 0 else 400)


SPEC = {
    "title": "How Amazon decides how much to buy",
    "sub": "A distribution, not a point forecast: one global model forecasts every SKU × region, then a cost rule picks the quantile to buy. One nightly run traced ① → ⑪.",
    "legend": ["planning path", "actuals & retraining", "skipped"],
    "svc_note": "≈ grey service names: AWS first, GCP equivalent after ≈",
    "left_top": {"title": "Consumers", "items": [("Buying", "purchase orders"), ("Placement", "split across FCs"),
                                                 ("Labor · transport", "staffing, trucks"), ("Pricing · vendors", "what-ifs")]},
    "left_mid": {"title": "Planning context", "sub": "per SKU × region",
                 "items": [("History", "2 yrs, de-censored"), ("Price · promo plan", "−20% on Prime Day"), ("Events", "holidays, Prime Day"),
                           ("Lead time", "~4 wks, variable"), ("Inventory", "1,200 on hand, 800 inbound"), ("Costs", "cu, co per SKU")],
                 "svc": ["MWAA scheduler · API Gateway", "≈ Cloud Composer · Apigee"],
                 "note": ["Sales ≠ demand during stockouts:", "de-censor the target first"]},
    "top_a": {"title": "Forecast models", "sub": "global, all horizons at once",
              "items": [("MQ-Transformer", "mature items, all quantiles"), ("Chronos-2", "zero-shot for sparse / new"),
                        ("Event uplift", "promo + Prime Day covariates"), ("Reconciliation", "SKU ↔ category ↔ region"),
                        ("Intermittent", "many zero weeks")]},
    "top_b": {"title": "Batch inference", "sub": "~1 h nightly",
              "items": [("GPU batch", "~30–50 GPUs, Spot capacity"), ("Output", "100M series × 52 wks × 9 q"),
                        ("Size", "~190 GB per run"), ("What-if", "same model, edited plan")],
              "svc": "SageMaker Batch Transform ≈ Vertex AI Batch"},
    "hub": {"title": "Planning run", "sub": "nightly batch + what-if API", "fx": 290,
            "steps": ["assemble series + plans", "forecast 52 weeks × 9 quantiles", "guardrails on the forecast",
                      "sample lead-time demand", "order up to the τ-quantile", "publish POs + versions"],
            "formulas": [("Lτ(y,q) = max(τe, (τ−1)e)", "#e5e7eb", 76), ("e = y − q, all horizons", "note", 96),
                         ("q* = F⁻¹(cu / (cu + co))", "#fcd34d", 128), ("τ = 6 / 6.8 ≈ 0.88", "#fcd34d", 152),
                         ("RL policy where constraints bind", "note", 172), ("score in $, not error", "#fca5a5", 196)],
            "budget": "nightly window ≈ 2 h (minutes) · fallback: last good forecast",
            "segs": [(20, "ingest 20", "#9ca3af"), (15, "feat 15", "#f59e0b"), (60, "inference 60", "#a78bfa"), (5, "", "#f87171"),
                     (15, "sample 15", "#4ade80"), (5, "", "#60a5fa")],
            "budget_note": "guardrails 5 · policy 5"},
    "right_a": {"title": "Guardrails", "items": [("Bounds", "vs history and peer SKUs"), ("Monotone", "no quantile crossing"),
                                                 ("Revision", "vs yesterday, capped"), ("Trips", "→ planner review")],
                "svc": "Step Functions checks ≈ Workflows"},
    "right_b": {"title": "Forecast fan", "sub": "one SKU", "draw": fan},
    "decision": {"title": "Buy decision", "sub": "newsvendor, illustrative", "draw": newsvendor, "out_y": 270,
                 "outcomes": [(GRN, "PO 5,400 units", "= S − 2,000 on hand + inbound"), (BLU, "Placement", "split across 3 FCs"),
                              (VIO, "Labor plan", "Prime Day staffing"), (AMB, "Alerts", "guardrail trips, planner overrides logged")]},
    "state": {"title": "Shared state · read by every run",
              "cells": [("Demand history", "sales + stockouts", "S3 · Redshift ≈ GCS · BigQuery"), ("Plans", "price, promo, events", "DynamoDB ≈ Bigtable"),
                        ("Forecast store", "versioned quantiles", "S3 + DynamoDB ≈ GCS"), ("Training data", "15B points", "FSx Lustre ≈ Filestore"),
                        ("Model registry", "champion / challenger", "SageMaker ≈ Vertex AI")]},
    "bottom_right": {"title": "Planners & what-ifs",
                     "items": [("What-if API", "'what if we cut price 30%?'"), ("Overrides", "allowed, logged, scored later"),
                               ("Vendor forecasts", "shared so suppliers can plan"), ("Post-event review", "Prime Day accuracy vs plan")]},
    "band": {"title": "Actuals & retraining", "sub": "evaluate in dollars by simulation, launch by randomized SKU clusters",
             "lanes": [("daily", AMB, [("Actual sales", "orders, stockouts"), ("Join to forecasts", "per version"), ("wQL + $ backtest", "simulate the policy"),
                                       ("Drift alerts", "CloudWatch ≈ Cloud Monitoring")]),
                       ("weekly", BRN, [("Matured actuals", "de-censored"), ("Rolling-origin backtest", "no leakage"),
                                        ("Retrain MQ", "multi-GPU SageMaker"), ("Champion / challenger", "SKU-cluster test")])]},
    "left_bottom": {"title": "Why quantiles", "draw": pinball},
    "labels": {"1": "nightly trigger", "exit": "data late", "3": "series", "3b": "covariates", "4": "windows",
               "5": "P10 … P90 × 52 wks", "6": "check", "6b": "passed", "7": "LT demand", "9": "POs + plans",
               "state": "read history + plans · write forecasts", "10": "actual sales", "11": "actuals joined daily",
               "loop_left": "next run starts from fresh actuals", "loop_right": "new model versions (weekly)"},
}

if __name__ == "__main__":
    write("amazon-forecasting", SPEC)
