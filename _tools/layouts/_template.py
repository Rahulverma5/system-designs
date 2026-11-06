"""Shared neon layouts (same geometry as amazon_search.py) driven by a content spec: offline, online, deployment.

Used by the Amazon case studies added after amazon-search (recs, fraud, forecasting). Each layout script only
supplies content; geometry lives here so the three diagrams stay consistent across designs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neon import DIM, MONO, TXT, Neon  # noqa: E402
from render_png import svg_to_png  # noqa: E402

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

# fixed colour per card slot so every design reads the same way
OFF_COLS = [(SLATE, "#60a5fa"), (CYAN, BLUE), (VIOLET, PURPLE), (ORANGE, ROSE), (PINK, PURPLE), (GREEN, EMER)]
OFF_POS = [(40, 110), (670, 110), (1300, 110), (40, 690), (670, 690), (1300, 690)]


def offline(spec):
    s = Neon(1900, 1440)
    s.text(24, 46, spec["title"], 26, TXT, 700)
    s.text(24, 72, spec["subtitle"], 13.5, DIM)
    for (x, y), (c1, c2), (label, icon, rows, pills, internal) in zip(OFF_POS, OFF_COLS, spec["cols"]):
        s.card(x, y, 580, 510, c1, c2, label, icon)
        for j, (ic, t, l1, l2) in enumerate(rows):
            s.row(x + 16, y + 62 + j * 62, ic, t, [l1, l2], c1)
        s.pills(x + 16, y + 442, pills, c1, label="AWS")
        s.text(x + 16, y + 490, f"internal: {internal}", 11.5, DIM, italic=True)

    f = spec["flows"]  # 5 labels: c1→c2, c2→c3, c3→c4 (curve), c4→c5, c5→c6
    s.conn("M620 365 H668", SLATE, f[0], (644, 355))
    s.conn("M1250 365 H1298", CYAN, f[1], (1274, 355))
    s.conn("M1590 620 C1590 662 330 646 330 688", VIOLET, f[2], (960, 657))
    s.conn("M620 945 H668", ORANGE, f[3], (644, 935))
    s.conn("M1250 945 H1298", PINK, f[4], (1274, 935))
    s.conn("M1590 1200 V1248", GREEN, spec.get("deploy_label", "deploy → live traffic"), (1602, 1229), anchor="start")
    s.conn("M140 1248 V1224 H20 V365 H38", YEL, dashed=True)
    s.vtext(20, 800, spec.get("loop_label", "new data → retrain"), 12, "#e5e7eb")

    s.card(40, 1250, 1840, 150, YEL, AMBER, spec.get("feedback_label", "CONTINUOUS TRAINING & FEEDBACK"), "refresh-cw")
    for i, (ic, t, d) in enumerate(spec["feedback"]):
        s.tile(56 + i * 365, 1300, 350, 84, ic, t, d, YEL)
    s.text(24, 1428, spec["sources"], 11.5, DIM)
    return s.render()


def online(spec):
    s = Neon(1900, 1470)
    s.text(24, 46, spec["title"], 26, TXT, 700)
    s.text(24, 72, spec["sub1"], 13.5, DIM)
    s.text(24, 92, spec["sub2"], 13.5, DIM)

    s.card(560, 100, 1316, 205, SLATE, SLATE2, spec.get("funnel_label", "FUNNEL · ILLUSTRATIVE COUNTS"), "list-filter")
    heights = [112, 92, 76, 62, 50, 38]
    colors = [SLATE, ORANGE, RED, AMBER, PINK, GREEN]
    for i, (name, cnt) in enumerate(spec["funnel"]):
        x, c, h = 590 + i * 212, colors[i], heights[i]
        s.parts.append(f'<rect x="{x}" y="{218 - h / 2}" width="200" height="{h}" rx="10" fill="{c}" fill-opacity="0.16" '
                       f'stroke="{c}" stroke-width="1.6" filter="url(#gS)"/>')
        s.text(x + 100, 224, cnt, 15, TXT, 700, anchor="middle")
        s.text(x + 100, 292, name, 12, DIM, 500, anchor="middle")
        if i < 5:
            s.conn(f"M{x + 202} 218 H{x + 210}", c)

    s.frame(270, 330, 1230, 1120, AMBER, spec["frame"], "server-cog")

    lab, ic, rows, foot = spec["surfaces"]
    s.card(24, 340, 222, 680, WHITE, SLATE, lab, ic)
    for i, (ric, t, d) in enumerate(rows):
        s.row(40, 400 + i * 98, ric, t, d, WHITE)
    s.text(40, 1000, foot, 11.5, DIM)
    lab, ic, items = spec["edge"]
    s.card(24, 1060, 222, 390, SKY, SLATE, lab, ic)
    s.bullets(40, 1120, items, SKY, gap=26)

    # row A
    lab, ic, items, pills, foot = spec["a1"]
    s.card(290, 350, 270, 360, CYAN, BLUE, lab, ic)
    s.bullets(306, 410, items, CYAN, gap=24)
    s.pills(306, 618, pills, CYAN)
    s.text(306, 676, foot, 11.5, DIM)

    lab, ic, tiles, foot = spec["a2"]
    s.card(600, 350, 580, 360, ORANGE, ROSE, lab, ic)
    for i, (tic, t, d) in enumerate(tiles):
        s.tile(616 + (i % 3) * 188, 400 + (i // 3) * 128, 176, 118, tic, t, d, ORANGE)
    s.text(616, 680, foot, 12, DIM)

    lab, ic, items, pills, foot = spec["a3"]
    s.card(1220, 350, 260, 360, RED, CRIM, lab, ic)
    s.bullets(1236, 410, items, RED, gap=24)
    s.pills(1236, 618, pills, RED)
    s.text(1236, 676, foot, 11.5, DIM)

    # row B
    lab, ic, items, pills, foot = spec["b1"]
    s.card(290, 770, 230, 360, AMBER, ORG2, lab, ic)
    s.bullets(306, 830, items, AMBER, gap=24)
    s.pills(306, 1040, pills, AMBER)
    s.text(306, 1096, foot, 11.5, DIM)

    lab, ic, items, heads1, heads2, pills, foot = spec["b2"]
    s.card(560, 770, 440, 360, PINK, PURPLE, lab, ic)
    s.bullets(576, 830, items, PINK, gap=24)
    s.pills(576, 985, heads1, PINK, label="HEADS")
    s.pills(628, 1012, heads2, PINK)
    s.pills(576, 1052, pills, PINK)
    s.text(576, 1106, foot, 11.5, DIM)

    lab, ic, formula, items, foot = spec["b3"]
    s.card(1040, 770, 220, 360, VIOLET, PURPLE, lab, ic)
    s.text(1056, 836, formula, 13, VIOLET, 700, font=MONO)
    s.bullets(1056, 872, items, VIOLET, gap=24)
    s.text(1056, 1096, foot, 11.5, DIM)

    lab, ic, items, foot = spec["b4"]
    s.card(1290, 770, 190, 360, GREEN, EMER, lab, ic)
    s.bullets(1306, 830, items, GREEN, gap=24)
    s.text(1306, 1096, foot, 11.5, DIM)

    # row C
    lab, ic, items, pills = spec["c1"]
    s.card(290, 1180, 590, 250, TEAL, "#0ea5e9", lab, ic)
    s.bullets(306, 1240, items, TEAL, gap=26)
    s.pills(306, 1384, pills, TEAL)

    lat = spec["latency"]
    s.card(920, 1180, 560, 250, SLATE, SLATE2, lat.get("label", "LATENCY BUDGET & FALLBACKS"), "timer")
    s.text(936, 1236, lat["title"], 12.5, TXT, 600)
    seg_colors = [CYAN, ORANGE, RED, AMBER, PINK, GREEN, SLATE]
    total = sum(m for m, _ in lat["segs"])
    bx = 936
    for k, (ms, slab) in enumerate(lat["segs"]):
        w, c = 528 * ms / total, seg_colors[k % len(seg_colors)]
        s.parts.append(f'<rect x="{bx:.1f}" y="1248" width="{w - 2:.1f}" height="16" rx="3" fill="{c}" fill-opacity="0.85"/>')
        if slab:
            s.text(bx + 2, 1280 + (k % 2) * 13, f"{slab} {ms}", 10.5, c)
        bx += w
    s.bullets(936, 1314, lat["left"], SLATE, gap=24)
    s.bullets(1206, 1314, lat["right"], SLATE, gap=24)
    s.pills(936, 1384, lat["pills"], SLATE)

    right_colors = [CYAN, ORANGE, PINK, VIOLET, GREEN, SLATE]
    layout = [(340, 190), (560, 150), (740, 190), (960, 140), (1130, 150), (1310, 140)]
    for (y, h), c, (rlab, ric, items) in zip(layout, right_colors, spec["right"]):
        s.card(1540, y, 336, h, c, SLATE2, rlab, ric)
        s.bullets(1556, y + 60, items, c, gap=22)
        s.conn(f"M1520 {y + 40} H1538", c)
    s.conn("M1520 360 V1440", SLATE, dashed=True, end=False)
    s.vtext(1520, 1120, "RPC to shared services", 12, "#cbd5e1")

    f = spec["flow_labels"]  # a2→a3, a3→b1, b1→b2, b2→b3, b4→c1
    s.conn("M246 430 H288", WHITE); s.badge(267, 408, 1)
    s.conn("M560 430 H598", CYAN); s.badge(579, 408, 2)
    s.conn("M1180 520 H1218", ORANGE, f[0], (1199, 545)); s.badge(1199, 498, 3)
    s.conn("M1350 710 V740 H405 V768", RED, f[1], (880, 734)); s.badge(760, 740, 4)
    s.conn("M520 950 H558", AMBER, f[2], (539, 975)); s.badge(539, 928, 5)
    s.conn("M1000 950 H1038", PINK, f[3], (1019, 975)); s.badge(1019, 928, 6)
    s.conn("M1260 950 H1288", VIOLET); s.badge(1274, 928, 7)
    s.conn("M1385 1130 V1155 H585 V1178", GREEN, f[4], (980, 1150)); s.badge(760, 1155, 8)
    s.conn("M290 1300 H248", TEAL, dashed=True); s.badge(269, 1278, 9)
    return s.render()


def deployment(spec):
    s = Neon(1900, 1340)
    s.text(24, 46, spec["title"], 26, TXT, 700)
    s.text(24, 72, spec["subtitle"], 13.5, DIM)
    xs = [44 + i * 284 for i in range(6)]
    W, TH = 264, 112

    def band(y, label, icon, color, tiles):
        s.frame(24, y, 1736, 160, color, label, icon)
        for i, (ic, title, lines, alt) in enumerate(tiles):
            s.tile(xs[i], y + 26, W, TH, ic, title, lines, color, alt)

    band(110, "EDGE & CLIENTS", "globe", WHITE, spec["edge"])
    for i in range(4):
        s.conn(f"M{xs[i] + W} 192 H{xs[i + 1] - 2}", WHITE)
    s.badge(xs[1] - 10, 172, 1)

    s.frame(24, 300, 1736, 430, AMBER, spec["serving_frame"], "aws:amazon-elastic-kubernetes-service")
    h0, h1, h2 = spec["headers"]
    s.text(xs[0], 340, h0, 11, SKY, 700, font=MONO, ls=1)
    s.text(xs[2], 340, h1, 11, PINK, 700, font=MONO, ls=1)
    s.text(xs[4], 340, h2, 11, AMBER, 700, font=MONO, ls=1)
    rows = [350, 477, 604]
    for c, r, ic, t, d, alt in spec["stores"]:
        s.tile(xs[c], rows[r], W, TH, ic, t, d, SKY, alt)
    mw = xs[3] + W - xs[2]
    for r, (ic, t, d, alt) in enumerate(spec["models"]):
        s.tile(xs[2], rows[r], mw, TH, ic, t, d, PINK, alt)
    for c, r, ic, t, d in spec["micro"]:
        s.tile(xs[c], rows[r], W, TH, ic, t, d, AMBER)
    s.conn(f"M{xs[4] + W // 2} 248 V286 H{xs[5] + W // 2} V{rows[0] - 2}", WHITE); s.badge(xs[4] + W // 2 + 22, 272, 2)
    s.conn(f"M{xs[5]} {rows[0] + 56} H{xs[4] + W + 2}", AMBER); s.badge(xs[5] - 10, rows[0] + 34, 3)
    s.conn(f"M{xs[4]} {rows[0] + 56} H{xs[3] + W + 2}", PINK)
    s.conn(f"M{xs[4]} {rows[1] + 56} H{xs[3] + W + 2}", PINK); s.badge(xs[4] - 10, rows[1] + 84, 4)
    s.conn(f"M{xs[4]} {rows[2] + 56} H{xs[3] + W + 2}", ORANGE)

    lab, ic, tiles = spec["stream"]
    band(760, lab, ic, YEL, tiles)
    for i in (4, 3, 2):
        s.conn(f"M{xs[i]} 842 H{xs[i - 1] + W + 2}", YEL)
    s.conn(f"M{xs[2] + 40} 898 V910 H{xs[0] + 200} V900", YEL)
    s.conn(f"M{xs[5] + W // 2} {rows[2] + TH} V744 H{xs[3] + W // 2} V784", AMBER, spec.get("log_label", "events"),
           (xs[4] + 132, 736)); s.badge(xs[4] + 40, 744, 5)
    s.conn(f"M{xs[1] + W // 2} 786 V{rows[2] + TH + 2}", YEL, spec.get("fresh_label", "features in seconds"),
           (xs[1] + W // 2 + 10, 750), anchor="start")
    s.badge(xs[1] + W // 2 - 22, 752, 6)

    lab, ic, tiles = spec["training"]
    band(950, lab, ic, ORANGE, tiles)
    for i in (0, 1, 2, 3):
        s.conn(f"M{xs[i] + W} 1032 H{xs[i + 1] - 2}", ORANGE)
    s.badge(xs[1] - 10, 1012, 7)
    s.conn(f"M{xs[0] + 248} 902 V{976}", YEL, "examples", (xs[0] + 256, 945), anchor="start")
    s.conn("M1760 1032 H1812 V520 H1762", GREEN)
    s.vtext(1830, 780, spec.get("deploy_label", "deploy models · indexes · tables"), 12, "#d1fae5")
    s.badge(1812, 1000, 8)

    lab, ic, tiles = spec["ops"]
    band(1140, lab, ic, SLATE, tiles)
    return s.render()


def build(out_dir, offline_spec, online_spec, deployment_spec):
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    for name, fn, spec, h in (("offline", offline, offline_spec, 1440), ("online", online, online_spec, 1470),
                              ("deployment", deployment, deployment_spec, 1340)):
        svg = fn(spec)
        (out / f"{name}.svg").write_text(svg)
        print(out / f"{name}.svg")
        if "--png" in sys.argv:
            svg_to_png(svg, out / f"{name}.png", 1900, h)
