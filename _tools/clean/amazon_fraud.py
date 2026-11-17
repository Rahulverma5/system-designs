"""Amazon fraud & abuse — clean hub view of scoring one order (writes amazon-fraud/online-clean.svg)."""
import math

from kit import AMB, BLU, BRN, FAINT, GRN, INK, LINE, MUTED, RED, TEAL, VIO, write

A = 1200  # example order value ($), README walkthrough
COSTS = [("approve", lambda p: A * p, RED), ("step-up", lambda p: 10 + 0.3 * A * p, AMB), ("cancel", lambda p: 200 * (1 - p), BLU)]


def cost_chart(c, box):
    """Expected cost of each action vs calibrated p; the lower envelope gives the action bands (√ p-axis)."""
    ox, oy, ow, oh = box
    x0, x1, y0, y1 = ox + 44, ox + ow - 24, oy + 52, oy + 196
    PMAX, YMAX = 0.7, 400
    X = lambda p: x0 + math.sqrt(p / PMAX) * (x1 - x0)
    Y = lambda v: y1 - min(v, YMAX) / YMAX * (y1 - y0)
    for a, b, col in ((0, 0.012, GRN), (0.012, 0.34, AMB), (0.34, PMAX, BLU)):
        c.rect(X(a), y0, X(b) - X(a), y1 - y0, col, op=0.07)
    c.line(f"M{x0} {y1} H{x1} M{x0} {y0} V{y1}")
    for _, fn, col in COSTS:
        pts, p = [], 0.0
        while p <= PMAX + 1e-9:
            if fn(p) <= YMAX:
                pts.append((X(p), Y(fn(p))))
            p += 0.005
        c.curve(pts, col, 1.8)
    c.t(X(0.22) - 10, Y(A * 0.22) + 4, "approve: p·A", 11, RED, 600, a="end", halo=True)
    c.t(X(0.70), Y(10 + 360 * 0.70) - 10, "step-up: $10 + 30%·p·A", 11, AMB, 600, a="end", halo=True)
    c.t(X(0.70), Y(200 * 0.3) + 16, "cancel: (1−p)·$200 lost sale", 11, BLU, 600, a="end", halo=True)
    for p_, lab, fn in ((0.05, "order p=.05", COSTS[1][1]), (0.62, "p=.62", COSTS[2][1])):
        c.dot(X(p_), Y(fn(p_)), 4.5, INK)
        c.t(X(p_) + (8 if p_ < 0.5 else -8), Y(fn(p_)) - 8, lab, 10.5, INK, 700, a="start" if p_ < 0.5 else "end", halo=True)
    c.t(x0 - 6, y0 + 4, "$400", 10, FAINT, a="end")
    c.t(x0 - 6, y1, "$0", 10, FAINT, a="end")
    for p_, lab in ((0.012, "1.2%"), (0.34, "34%")):
        c.line(f"M{X(p_):.1f} {y1} V{y1 + 5}", INK)
        c.t(X(p_), y1 + 16, lab, 10, INK, 600, a="middle")
    c.t(x1, y1 + 16, "p (√ scale)", 10, FAINT, a="end")
    for a, b, col, lab in ((0, 0.012, GRN, "approve"), (0.012, 0.34, AMB, "step-up"), (0.34, PMAX, BLU, "cancel")):
        c.t((X(a) + X(b)) / 2, y1 + 32, lab, 10.5, col, 700, a="middle")


def exits(c, box):
    c.bars(box[0] + 18, box[1] + 38, [(1.0, "all orders", INK), (0.95, "after rules", RED), (0.06, "ensemble 2–10%", VIO),
                                      (0.012, "fraud ≈ 0.1%", AMB)])


def ring(c, box):
    gx, gy = box[0] + 120, box[1] + 130
    nodes = {"dev": (gx, gy, "device"), "addr": (gx - 70, gy + 90, "reshipper"), "card": (gx + 70, gy + 90, "card")}
    accts = [(gx - 85, gy - 45), (gx - 20, gy - 70), (gx + 45, gy - 70), (gx + 95, gy - 30), (gx, gy + 150)]
    for ax, ay in accts:
        for k in (("dev", "addr") if ay < gy else ("addr", "card")):
            c.line(f"M{ax} {ay} L{nodes[k][0]} {nodes[k][1]}", "#f3b4b4", 1.4)
    c.line(f"M{gx} {gy} L{nodes['card'][0]} {nodes['card'][1]}", "#f3b4b4", 1.4)
    for ax, ay in accts:
        c.raw(f'<circle cx="{ax}" cy="{ay}" r="9" fill="#fff" stroke="{INK}" stroke-width="1.4"/>')
    for k, (x, y, lab) in nodes.items():
        c.rect(x - 9, y - 9, 18, 18, RED, rx=4)
        c.t(x - 14 if k == "addr" else x + 14, y + 4, lab, 11, RED, 600, a="end" if k == "addr" else "start")
    x, y = box[0] + 18, box[1]
    c.t(x, y + 320, "○ accounts: each looks clean alone", 12, INK, 500)
    c.t(x, y + 340, "■ shared device / address / card", 12, RED, 500)
    c.t(x, y + 366, "Linked, they are one ring: block all.", 12, MUTED)


SPEC = {
    "title": "How Amazon decides on one order",
    "sub": "A cost decision, not a classifier: ~98% of orders pass with no friction inside a 100 ms budget. One order traced ① → ⑪; numbers are assumptions.",
    "legend": ["request path", "signals & labels", "blocked"],
    "svc_note": "≈ grey service names: AWS first, GCP equivalent after ≈",
    "left_top": {"title": "Touchpoints", "items": [("Checkout", "sync, 100 ms budget"), ("Sign-up · login", "takeover, fakes"),
                                                   ("Returns · claims", "async, abuse"), ("Reviews", "async, fake reviews")]},
    "left_mid": {"title": "Edge", "sub": "before any model",
                 "items": [("Bot control", "headless, scripted"), ("Takeover rules", "credential stuffing"), ("New-account", "fake sign-up checks"),
                           ("Tokenize card", "PCI scope"), ("Rate limits", "per IP / device"), ("Device ID", "fingerprint, attest")],
                 "svc": ["WAF Bot Control · Fraud Control · ALB", "≈ Cloud Armor · reCAPTCHA Enterprise"],
                 "note": ["Bots are cheapest to stop here:", "no features fetched, no model run"]},
    "top_a": {"title": "Context & signals", "sub": "~35 ms",
              "items": [("Account", "age, history, past disputes"), ("Device · network", "seen on N accounts? proxy?"),
                        ("Payment", "card added 10 min ago?"), ("Velocity", "orders per card / device / addr"),
                        ("Graph", "embedding near a known ring?")]},
    "top_b": {"title": "Models · tiered", "sub": "pay for compute only on risk",
              "items": [("Fast GBDT", "every order, 2–5 ms"), ("Ensemble heads", "only 2–10%: tabular + sequence"),
                        ("Graph GNN", "inductive, live neighbourhood"), ("Calibration", "isotonic per segment")],
              "svc": "SageMaker endpoints · GraphStorm ≈ Vertex AI"},
    "hub": {"title": "Risk orchestrator", "sub": "EKS · sync call from checkout", "fx": 318,
            "steps": ["load context + velocity", "apply lists, caps, emergency rules", "fast GBDT: most orders exit",
                      "ensemble only if elevated", "expected cost of each action", "act + return a reason code"],
            "formulas": [("loss(approve) = p·A", "#e5e7eb", 76), ("a* = argminₐ cost(a|p,A)", "#e5e7eb", 100),
                         ("A = order value, p calibrated", "note", 120), ("p > 34% → cancel", "#fca5a5", 152),
                         ("p > 1.2% → step-up", "#fcd34d", 176), ("for A = $1,200 (chart →)", "note", 196)],
            "budget": "p99 budget ≈ 100 ms · fail-safe: approve low $, hold high $",
            "segs": [(15, "context 15", "#9ca3af"), (20, "signals 20", "#f59e0b"), (2, "", "#f87171"), (5, "", "#a78bfa"),
                     (35, "ensemble 35", "#c4b5fd"), (1, "", "#4ade80"), (22, "slack 22", "#4b5563")],
            "budget_note": "rules 2 · GBDT 5 · decide 1"},
    "right_a": {"title": "Rules & lists", "items": [("Block / allow", "known bad, trusted"), ("Caps", "new account $ limit"),
                                                    ("Emergency", "live in minutes"), ("Decides", "~5% outright")],
                "svc": "DynamoDB · Lambda reload ≈ Bigtable"},
    "right_b": {"title": "Where orders exit", "draw": exits},
    "decision": {"title": "Decision", "sub": "$1,200 order · costs assumed", "draw": cost_chart,
                 "outcomes": [(GRN, "Approve", "~98%, no friction"), (AMB, "Step-up", "3-D Secure / OTP: p=.05 lands here"),
                              (VIO, "Hold · review", "investigators; capacity sets the band"), (BLU, "Cancel + suspend", "p=.62 → ring review")]},
    "state": {"title": "Shared state · read on every order",
              "cells": [("Velocity", "per card / device", "ElastiCache ≈ Memorystore"), ("Profiles · lists", "accounts, block lists", "DynamoDB ≈ Bigtable"),
                        ("Identity graph", "~1B nodes, ~10B edges", "Neptune ≈ Spanner Graph"), ("Features", "online + offline parity", "SageMaker FS ≈ Vertex FS"),
                        ("Risk lake", "decisions + outcomes", "S3 · EMR ≈ GCS · BigQuery")]},
    "bottom_right": {"title": "Humans in the loop",
                     "items": [("Review queue", "A2I ≈ Vertex labeling; reason codes shown"), ("Ring review", "one case = all linked accounts"),
                               ("Customer friction", "3-D Secure, OTP, ID check"), ("Appeals", "false positives → fast labels")]},
    "band": {"title": "Signals & labels", "sub": "labels arrive late, and blocked orders never get one",
             "lanes": [("seconds", AMB, [("Decision log", "features + reason code"), ("Kinesis", "≈ Pub/Sub"), ("Managed Flink", "≈ Dataflow"),
                                         ("Windowed counts + new edges", "device ↔ account ↔ card"), ("Velocity · graph", "ElastiCache, Neptune")]),
                       ("months", BRN, [("Investigator: days", "chargeback: 30–90 days"), ("SQS label feeds", "≈ Pub/Sub"),
                                        ("Matured cohorts", "+ 1% random holdout"), ("Retrain", "SageMaker ≈ Vertex"),
                                        ("Champion / challenger", "per segment")])]},
    "left_bottom": {"title": "Why the graph", "draw": ring},
    "labels": {"1": "request", "exit": "bot", "3": "fetch", "3b": "context", "4": "features", "5": "p (calibrated) per head",
               "6": "check", "6b": "not decided", "7": "p, A", "9": "action + reason", "state": "read velocity + graph · write decision",
               "10": "outcomes · chargebacks", "11": "counters in seconds", "loop_left": "emergency rules · next order sees new velocity",
               "loop_right": "new model versions (weekly+)"},
}

if __name__ == "__main__":
    write("amazon-fraud", SPEC)
