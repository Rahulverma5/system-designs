"""Clean, light 'hub' diagram kit: one dark hub card (the orchestrator) with neighbours around it, numbered request path,
and feedback loops along the bottom. Each design supplies only content (a spec) plus a few small custom charts.

Usage:  page(spec).svg()  — see gmail_spam.py / amazon_fraud.py for complete specs.
"""
import math
from pathlib import Path

W, H = 1640, 1130
INK, MUTED, FAINT, LINE, PANEL, BG = "#1d232c", "#6b7280", "#9aa0a8", "#d6d3cc", "#ffffff", "#f7f5f0"
VIO, BLU, AMB, RED, GRN, TEAL, BRN, OCH = "#6d4aff", "#2563eb", "#c2410c", "#dc2626", "#15803d", "#0f766e", "#92400e", "#b45309"
F = "Inter, 'Helvetica Neue', Helvetica, Arial, sans-serif"
M = "'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace"
OUT_ROOT = Path(__file__).resolve().parents[2]


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Canvas:
    def __init__(self, w=W, h=H):
        self.w, self.h, self.p, self.marks = w, h, [], set()

    # ---------- primitives
    def t(self, x, y, s, size=13, c=INK, w=400, a="start", font=F, halo=False, ls=0):
        h = f' stroke="{BG}" stroke-width="5" paint-order="stroke"' if halo else ""
        l = f' letter-spacing="{ls}"' if ls else ""
        self.p.append(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" font-weight="{w}" fill="{c}" '
                      f'text-anchor="{a}"{h}{l}>{esc(s)}</text>')

    def vt(self, x, y, s, c, size=12):
        self.p.append(f'<text transform="translate({x},{y}) rotate(-90)" font-family="{F}" font-size="{size}" font-weight="600" '
                      f'fill="{c}" text-anchor="middle" stroke="{BG}" stroke-width="5" paint-order="stroke">{esc(s)}</text>')

    def rich(self, x, y, parts, size=13):
        sp = "".join(f'<tspan fill="{c}" font-weight="{w}">{esc(s)}</tspan>' for s, c, w in parts)
        self.p.append(f'<text x="{x}" y="{y}" font-family="{F}" font-size="{size}">{sp}</text>')

    def raw(self, s):
        self.p.append(s)

    def rect(self, x, y, w, h, fill, rx=0, op=1.0, stroke=None):
        st = f' stroke="{stroke}"' if stroke else ""
        self.p.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" fill-opacity="{op}"{st}/>')

    def line(self, d, c=LINE, w=1.0, dash=None):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.p.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}"{ds}/>')

    def dot(self, x, y, r, c):
        self.p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{c}"/>')

    def poly(self, pts, c, op=0.15, stroke=None, close_to=None):
        """Filled area under `pts` down to y=close_to (or a closed polygon if None), optional outline."""
        d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        if close_to is not None:
            d = f"M{pts[0][0]:.1f} {close_to:.1f} L" + d[1:] + f" L{pts[-1][0]:.1f} {close_to:.1f} Z"
        else:
            d += " Z"
        self.p.append(f'<path d="{d}" fill="{c}" fill-opacity="{op}"/>')
        if stroke:
            self.p.append('<path d="M' + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts) + f'" fill="none" stroke="{stroke}" stroke-width="1.6"/>')

    def curve(self, pts, c, w=1.6, dash=None):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.p.append('<path d="M' + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts) + f'" fill="none" stroke="{c}" stroke-width="{w}"{ds}/>')

    # ---------- components
    def panel(self, x, y, w, h, title, accent, sub=None):
        self.p.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{PANEL}" stroke="#e3e0d8"/>')
        self.p.append(f'<path d="M{x + 10} {y} H{x + w - 10}" stroke="{accent}" stroke-width="3" stroke-linecap="round"/>')
        self.t(x + 18, y + 28, title.upper(), 11.5, accent, 700, ls=1.2)
        if sub and len(title) * 9.4 + len(sub) * 6.2 + 52 < w:  # drop the subtitle when it would collide
            self.t(x + w - 18, y + 28, sub, 11.5, FAINT, 500, a="end")

    def item(self, x, y, head, rest):
        self.rich(x, y, [(head, INK, 600), ("  " + rest, MUTED, 400)])

    def arrow(self, d, c=INK, dashed=False, both=False, label=None, at=None, a="middle"):
        self.marks.add(c)
        ds = ' stroke-dasharray="5 5"' if dashed else ""
        ms = f' marker-start="url(#a{c[1:]})"' if both else ""
        self.p.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="1.6" stroke-linejoin="round"{ds} '
                      f'marker-end="url(#a{c[1:]})"{ms}/>')
        if label:
            self.t(at[0], at[1], label, 12, c, 600, a=a, halo=True)

    def num(self, x, y, n, c=INK):
        self.dot(x, y, 10, c)
        self.t(x, y + 4, str(n), 11, "#fff", 700, a="middle")

    def bars(self, x, y, rows, width=200, gap=26, log=False):
        """Horizontal funnel bars: rows = [(fraction or count, label, color)]. log=True scales counts on log10."""
        top = max(r[0] for r in rows)
        for i, (v, lab, c) in enumerate(rows):
            f = (math.log10(max(v, 1)) / math.log10(top)) if log else v / top
            bw = max(4, width * f)
            yy = y + i * gap
            self.rect(x, yy, bw, 10, c, rx=3, op=0.8)
            if bw > 120:
                self.t(x + 4, yy + 23, lab, 11, MUTED, 500)
            else:
                self.t(x + bw + 6, yy + 9, lab, 11, MUTED, 500)

    def chain(self, y, items, c, tag, x0=470):
        self.t(338, y + 5, tag, 12, c, 700)
        x = x0
        for k, (h, s_) in enumerate(items):
            w = max(len(h), len(s_) * 0.82) * 7.2 + 26
            self.rect(x, y - 18, w, 40, "#fff7ed", rx=8, stroke="#fed7aa")
            self.t(x + 13, y - 1, h, 12.5, INK, 600)
            self.t(x + 13, y + 14, s_, 10.5, FAINT, 500)
            if k < len(items) - 1:
                self.arrow(f"M{x + w + 3:.0f} {y + 2} H{x + w + 23:.0f}", AMB)
            x += w + 26

    def svg(self):
        defs = "".join(f'<marker id="a{c[1:]}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" '
                       f'orient="auto-start-reverse"><path d="M1 1 L9 5 L1 9 z" fill="{c}"/></marker>' for c in sorted(self.marks))
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}">'
                f'<defs>{defs}</defs><rect width="{self.w}" height="{self.h}" fill="{BG}"/>' + "".join(self.p) + "</svg>")


def gauss(u, mu, sd, amp=1.0):
    return amp * math.exp(-((u - mu) ** 2) / (2 * sd * sd))


# --------------------------------------------------------------------------- the hub page
# Fixed geometry (x, y, w, h)
L_TOP, L_MID, L_BOT = (40, 110, 240, 160), (40, 300, 240, 340), (40, 690, 240, 390)
T_A, T_B = (320, 110, 330, 160), (690, 110, 350, 160)
HUB = (320, 300, 520, 340)
R_A, R_B, DEC = (880, 300, 240, 160), (880, 490, 240, 150), (1160, 300, 440, 340)
STATE, B_R, BAND = (320, 690, 720, 170), (1080, 690, 520, 170), (320, 910, 1280, 170)


def _list_panel(c, box, spec, accent, y0, gap):
    x, y, w, h = box
    c.panel(x, y, w, h, spec["title"], accent, spec.get("sub"))
    for i, (hd, r) in enumerate(spec["items"]):
        c.item(x + 18, y + y0 + i * gap, hd, r)


def page(s):
    """s: spec dict. Keys: title, sub, legend (3 labels), svc_note, left_top, left_mid, top_a, top_b, hub, right_a, right_b,
    decision, state, bottom_right, band, left_bottom, labels. Draw callbacks get (canvas, (x, y, w, h))."""
    c = Canvas()
    # header + legend
    c.t(40, 52, s["title"], 28, INK, 700)
    c.t(40, 78, s["sub"], 14, MUTED)
    lx = 1150
    for k, (lab, col, dash) in enumerate(zip(s["legend"], (INK, AMB, RED), (None, "5 5", "5 5"))):
        x = lx + (0, 140, 300)[k]
        c.line(f"M{x} 46 H{x + 30}", col, 1.6, dash)
        c.t(x + 38, 50, lab, 12, MUTED)
    c.t(lx, 74, s["svc_note"], 11.5, FAINT)

    # left column
    _list_panel(c, L_TOP, s["left_top"], INK, 50, 26)
    lm = s["left_mid"]
    x, y, w, h = L_MID
    c.panel(x, y, w, h, lm["title"], lm.get("accent", INK), lm.get("sub"))
    for i, (hd, r) in enumerate(lm["items"]):
        c.item(x + 18, y + 52 + i * 30, hd, r)
    for i, ln in enumerate(lm["svc"]):
        c.t(x + 18, y + 248 + i * 16, ln, 11, FAINT, 500)
    nc, nbg = lm.get("note_color", (RED, "#fdecec"))
    c.rect(x + 18, y + 282, 204, 40, nbg, rx=6)
    c.t(x + 30, y + 300, lm["note"][0], 11.5, nc, 600)
    c.t(x + 30, y + 315, lm["note"][1], 11.5, nc)

    # top row
    ta, tb = s["top_a"], s["top_b"]
    _list_panel(c, T_A, ta, ta.get("accent", OCH), 48, 22)
    _list_panel(c, T_B, tb, tb.get("accent", VIO), 48, 22)
    c.t(T_B[0] + 18, T_B[1] + 142, tb["svc"], 11, FAINT, 500)

    # hub
    hb = s["hub"]
    hx, hy, hw, hh = HUB
    c.rect(hx, hy, hw, hh, INK, rx=14)
    c.t(hx + 24, hy + 36, hb["title"], 22, "#ffffff", 700)
    c.t(hx + hw - 24, hy + 34, hb["sub"], 12, "#9ca3af", 500, a="end")
    for i, st in enumerate(hb["steps"]):
        c.t(hx + 26, hy + 76 + i * 26, "abcdef"[i], 13, "#a5b4fc", 700, font=M)
        c.t(hx + 48, hy + 76 + i * 26, st, 14, "#e5e7eb", 500)
    fx = hx + hb.get("fx", 300)
    for txt, col, yy in hb["formulas"]:
        mono = col != "note"
        c.t(fx, hy + yy, txt, 13.5 if mono else 11.5, col if mono else "#9ca3af", 500, font=M if mono else F)
    c.t(hx + 26, hy + 262, hb["budget"], 12, "#9ca3af", 600)
    total = sum(v for v, _, _ in hb["segs"])
    bx, bw = hx + 26, hw - 52
    for v, lab, col in hb["segs"]:
        sw = bw * v / total
        c.rect(bx, hy + 274, sw - 2, 12, col, rx=3)
        if lab and len(lab) * 6.3 < sw + 4:  # label only segments wide enough
            c.t(bx, hy + 304, lab, 11, "#d1d5db", 500)
        bx += sw
    if hb.get("budget_note"):
        c.t(hx + 26, hy + 324, hb["budget_note"], 10.5, "#9ca3af")

    # right of hub
    ra = s["right_a"]
    _list_panel(c, R_A, ra, ra.get("accent", RED), 50, 24)
    c.t(R_A[0] + 18, R_A[1] + 146, ra["svc"], 11, FAINT, 500)
    rb = s["right_b"]
    c.panel(*R_B, rb["title"], rb.get("accent", VIO), rb.get("sub"))
    rb["draw"](c, R_B)

    # decision
    dc = s["decision"]
    c.panel(*DEC, dc["title"], dc.get("accent", GRN), dc.get("sub"))
    c.num(DEC[0] + 18 + len(dc["title"]) * 9.2 + 22, DEC[1] + 24, 8, dc.get("accent", GRN))
    dc["draw"](c, DEC)
    for i, (col, hd, r) in enumerate(dc["outcomes"]):
        yy = DEC[1] + dc.get("out_y", 256) + i * 20
        c.dot(DEC[0] + 34, yy - 4, 4, col)
        c.rich(DEC[0] + 46, yy, [(hd, INK, 600), ("  " + r, MUTED, 400)], 12.5)

    # bottom: shared state
    st = s["state"]
    x, y, w, h = STATE
    c.panel(x, y, w, h, st["title"], BLU)
    for i, (hd, r, svc) in enumerate(st["cells"]):
        cx = x + 18 + i * 140
        if i:
            c.line(f"M{cx - 12} {y + 36} V{y + 152}", "#ece9e2")
        c.t(cx, y + 58, hd, 14, INK, 600)
        c.t(cx, y + 78, r, 11.5, MUTED)
        a_, b_ = svc.split(" ≈ ")
        c.t(cx, y + 110, a_, 11, FAINT, 500)
        c.t(cx, y + 125, "≈ " + b_, 11, FAINT, 500)
    br = s["bottom_right"]
    _list_panel(c, B_R, br, br.get("accent", TEAL), 50, 26)

    # band
    bd = s["band"]
    c.panel(*BAND, bd["title"], AMB, bd["sub"])
    for (tag, col, items), yy in zip(bd["lanes"], (970, 1036)):
        c.chain(yy, items, col, tag)

    # left-bottom visual
    lb = s["left_bottom"]
    c.panel(*L_BOT, lb["title"], INK)
    lb["draw"](c, L_BOT)

    # connectors (labels from s["labels"])
    L = s["labels"]
    c.arrow("M200 272 V298", INK, label=L["1"], at=(208, 289), a="start"); c.num(178, 285, 1)
    if L.get("exit"):
        c.arrow("M80 298 V272", RED, dashed=True, label=L["exit"], at=(90, 289), a="start")
    c.arrow("M282 420 H318", INK); c.num(300, 440, 2)
    c.arrow("M430 298 V272", OCH, label=L["3"], at=(438, 289), a="start"); c.num(412, 285, 3)
    c.arrow("M600 272 V298", OCH, dashed=True, label=L["3b"], at=(592, 289), a="end")
    c.arrow("M652 190 H688", VIO, label=L["4"], at=(670, 182)); c.num(670, 206, 4)
    c.arrow("M820 272 V298", VIO, label=L["5"], at=(830, 289), a="start"); c.num(806, 285, 5)
    c.arrow("M842 380 H878", RED, label=L["6"], at=(860, 370)); c.num(860, 396, 6)
    c.arrow("M1000 462 V488", RED, label=L["6b"], at=(1010, 479), a="start")
    c.arrow("M1122 565 H1158", VIO, label=L["7"], at=(1140, 556)); c.num(1140, 584, 7)
    c.arrow("M1380 642 V688", GRN, label=L["9"], at=(1390, 670), a="start"); c.num(1366, 665, 9)
    c.arrow("M600 642 V688", BLU, dashed=True, both=True, label=L["state"], at=(612, 670), a="start")
    c.arrow("M1400 862 V908", AMB, dashed=True, label=L["10"], at=(1410, 890), a="start"); c.num(1386, 885, 10)
    c.arrow("M760 908 V862", AMB, dashed=True, label=L["11"], at=(772, 890), a="start"); c.num(746, 885, 11)
    c.arrow("M318 1000 H300 V610 H282", AMB, dashed=True); c.vt(296, 820, L["loop_left"], AMB)
    c.arrow("M1602 1036 H1620 V190 H1042", AMB, dashed=True); c.vt(1616, 480, L["loop_right"], AMB)
    return c


def write(design, spec, name="online-clean"):
    out = OUT_ROOT / design / f"{name}.svg"
    out.write_text(page(spec).svg())
    print(out)
