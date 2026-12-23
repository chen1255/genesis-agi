"""Generate reproducible E003 Pareto, E004 Transfer, and E005a Bandit SVG charts using Python stdlib only."""
import html
from pathlib import Path

ASSETS = Path("docs/assets")


def _parse_e003_summary(path=Path("results/e003/summary.txt")):
    data = {}
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split()
        if len(parts) == 10 and parts[0] in ("stable", "abrupt", "gradual", "return"):
            sc, model = parts[0], parts[1]
            data.setdefault(model, {})[sc] = {
                "total": float(parts[2]),
                "first40": float(parts[3]),
                "second40": float(parts[4]),
                "peak_B": int(parts[7]),
                "resets": float(parts[8]),
            }
    return data


def _parse_e004_summary(path=Path("results/e004/summary.txt")):
    models = {}
    paired = {}
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split()
        if not parts:
            continue
        if len(parts) == 8 and parts[0] in ("related", "unrelated", "inverted", "revisit", "macro"):
            sc, model = parts[0], parts[1]
            models.setdefault(sc, {})[model] = {
                "early40": float(parts[2]),
                "full120": float(parts[3]),
                "peak_B": int(parts[4]),
                "resets": float(parts[5]),
                "slow": float(parts[6]),
                "ops": float(parts[7]),
            }
        elif len(parts) == 5 and parts[1].startswith("gated_vs_"):
            sc = parts[0]
            ref = parts[1].removeprefix("gated_vs_").removesuffix("_pp")
            diff = float(parts[2])
            lo_s, hi_s = parts[3].strip("[]").split(",")
            wtl = parts[4].removeprefix("W/T/L=")
            paired[sc, ref] = (diff, float(lo_s), float(hi_s), wtl)
    return models, paired


def render_e003_pareto_svg(e003):
    W, H = 820, 480
    ml, mr, mt, mb = 78, 42, 62, 66
    pw, ph = W - ml - mr, H - mt - mb
    xmin, xmax = 55.5, 65.5
    ymin, ymax = 33.0, 60.0

    def sx(v):
        return ml + (v - xmin) / (xmax - xmin) * pw

    def sy(v):
        return mt + (ymax - v) / (ymax - ymin) * ph

    # Compute Pareto frontier (maximize stable total% and abrupt first40%)
    pts = [
        (m, e003[m]["stable"]["total"], e003[m]["abrupt"]["first40"], max(e003[m]["stable"]["peak_B"], e003[m]["abrupt"]["peak_B"]))
        for m in e003
    ]
    frontier = []
    for m, x, y, b in sorted(pts, key=lambda t: (-t[1], -t[2])):
        if not frontier or y > frontier[-1][2]:
            frontier.append((m, x, y, b))

    colors = {
        "v2": "#d9480f",
        "51": "#1c7ed6",
        "21": "#2b8a3e",
        "5": "#5c940d",
        "decay": "#0b7285",
        "v1": "#7048e8",
        "adwin": "#495057",
        "t1": "#adb5bd",
        "t1_keep": "#868e96",
    }
    labels = {
        "v2": ("v2 (k=8, 15B)", -14, -14, "end"),
        "51": ("fixed 51 (12B)", -10, 18, "end"),
        "21": ("fixed 21 (8B)", -10, -10, "end"),
        "5": ("fixed 5 (6B)", 10, -8, "start"),
        "decay": ("decay 0.95 (9B)", -12, -10, "end"),
        "v1": ("v1 E002 (34B)", -10, 16, "end"),
        "adwin": ("ADWIN0 (78B)", -10, -10, "end"),
        "t1": ("t1 ablat. (13B)", 10, 14, "start"),
        "t1_keep": ("t1_keep (13B)", -10, -10, "end"),
    }

    el = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2:.1f}" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#212529">E003 Held-Out Pareto Frontier (200 Seeds, 80B Binary State Cap)</text>',
        f'<text x="{W/2:.1f}" y="46" text-anchor="middle" font-size="11.5" fill="#495057">Stability (Stable Total%) vs. Abrupt Adaptation (First 40 Steps%) · Pass Zone: Stable Loss ≤ 1.0 pp vs. Fixed 51</text>',
    ]

    # Grid
    for xv in range(56, 66):
        gx = sx(xv)
        el.append(f'<line x1="{gx:.1f}" y1="{mt}" x2="{gx:.1f}" y2="{mt+ph}" stroke="#e9ecef" stroke-width="1"/>')
        el.append(f'<text x="{gx:.1f}" y="{mt+ph+20}" text-anchor="middle" font-size="11" fill="#495057">{xv}%</text>')
    for yv in range(35, 61, 5):
        gy = sy(yv)
        el.append(f'<line x1="{ml}" y1="{gy:.1f}" x2="{ml+pw}" y2="{gy:.1f}" stroke="#e9ecef" stroke-width="1"/>')
        el.append(f'<text x="{ml-10}" y="{gy+4:.1f}" text-anchor="end" font-size="11" fill="#495057">{yv}%</text>')

    # 1.0 pp stable cost shaded band relative to fixed 51
    x51 = e003["51"]["stable"]["total"]
    y51 = e003["51"]["abrupt"]["first40"]
    x_bound = sx(x51 - 1.0)
    el.append(
        f'<rect x="{x_bound:.1f}" y="{mt}" width="{sx(xmax)-x_bound:.1f}" height="{sy(y51)-mt:.1f}" fill="#e6fcf5" opacity="0.65"/>'
    )
    el.append(
        f'<line x1="{x_bound:.1f}" y1="{mt}" x2="{x_bound:.1f}" y2="{mt+ph}" stroke="#0ca678" stroke-width="1.4" stroke-dasharray="5,4"/>'
    )
    el.append(
        f'<line x1="{ml}" y1="{sy(y51):.1f}" x2="{ml+pw}" y2="{sy(y51):.1f}" stroke="#1c7ed6" stroke-width="1.2" stroke-dasharray="4,4"/>'
    )
    el.append(
        f'<text x="{x_bound+6:.1f}" y="{mt+16}" font-size="10.5" fill="#087f5b" font-weight="600">Primary Pass Region (loss ≤ 1.0 pp, abrupt &gt; fixed 51)</text>'
    )

    # Axes
    el.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#adb5bd" stroke-width="1.2"/>')
    el.append(f'<text x="{ml+pw/2:.1f}" y="{H-16}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#212529">Stable Full-600 Accuracy (%)</text>')
    el.append(f'<text x="20" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#212529" transform="rotate(-90 20 {mt+ph/2:.1f})">Abrupt First-40 Accuracy (%)</text>')

    # Pareto polyline
    f_pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for _, x, y, _ in frontier)
    el.append(f'<polyline points="{f_pts}" fill="none" stroke="#d9480f" stroke-width="1.8" stroke-dasharray="6,3" opacity="0.75"/>')

    # Points
    for m, x, y, b in pts:
        cx, cy = sx(x), sy(y)
        r = 7.5 if m == "v2" else (5.5 if m in ("51", "21", "decay", "adwin") else 4.8)
        col = colors.get(m, "#343a40")
        stroke = "#212529" if m == "v2" else "#ffffff"
        sw = 2.0 if m == "v2" else 1.2
        el.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{col}" stroke="{stroke}" stroke-width="{sw}"/>')
        txt, dx, dy, anc = labels.get(m, (m, 8, -8, "start"))
        fw = "700" if m == "v2" else "500"
        el.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" text-anchor="{anc}" font-size="11" font-weight="{fw}" fill="{col if m=="v2" else "#212529"}">{html.escape(txt)}</text>')

    el.append("</svg>")
    return "\n".join(el) + "\n"


def render_e004_transfer_svg(models, paired):
    W, H = 920, 620
    el = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2:.1f}" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#212529">E004 Three-Anchor Transfer Benchmark &amp; Multi-Dimensional Pareto Audit (200 Held-Out Seeds)</text>',
        f'<text x="{W/2:.1f}" y="46" text-anchor="middle" font-size="11.5" fill="#495057">Symmetric D=12 4-Source Exposure · Zero Revisit Mean Bonus · 256B State Cap · Early-40 Target Accuracy</text>',
    ]

    # Top panel: Grouped bar chart across 4 scenarios
    ml, mr, mt, ph = 68, 36, 76, 230
    pw = W - ml - mr
    ymin, ymax = 45.0, 86.0

    def sy(v):
        return mt + (ymax - v) / (ymax - ymin) * ph

    for yv in range(50, 86, 5):
        gy = sy(yv)
        el.append(f'<line x1="{ml}" y1="{gy:.1f}" x2="{ml+pw}" y2="{gy:.1f}" stroke="#e9ecef" stroke-width="1"/>')
        el.append(f'<text x="{ml-8}" y="{gy+4:.1f}" text-anchor="end" font-size="10.5" fill="#495057">{yv}%</text>')

    el.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#adb5bd" stroke-width="1.1"/>')
    el.append(f'<text x="18" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#212529" transform="rotate(-90 18 {mt+ph/2:.1f})">Early-40 Accuracy (%)</text>')

    scenarios = ("related", "unrelated", "inverted", "revisit")
    sc_titles = {
        "related": "related (+1.0 mean)",
        "unrelated": "unrelated (0.0 orth.)",
        "inverted": "inverted (-1.0 mean)",
        "revisit": "revisit (S1, 0.0 mean)",
    }
    order = (
        ("nocontext", "nocontext", "#adb5bd"),
        ("shuffled", "shuffled", "#868e96"),
        ("scratch", "scratch", "#495057"),
        ("naive_transfer", "naive_transfer", "#1c7ed6"),
        ("gated_nosk", "gated_nosk", "#f08c00"),
        ("gated_memory", "gated_memory", "#d9480f"),
        ("oracle", "oracle", "#2b8a3e"),
    )

    group_w = pw / len(scenarios)
    bar_w = (group_w - 36) / len(order)
    for gi, sc in enumerate(scenarios):
        gx0 = ml + gi * group_w + 18
        for bi, (key, _, col) in enumerate(order):
            val = models[sc][key]["early40"]
            bx = gx0 + bi * bar_w
            by = sy(val)
            bh = sy(ymin) - by
            el.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w-2:.1f}" height="{bh:.1f}" fill="{col}" rx="2"/>')
            if key in ("gated_memory", "naive_transfer", "scratch", "oracle"):
                el.append(f'<text x="{bx+(bar_w-2)/2:.1f}" y="{by-4:.1f}" text-anchor="middle" font-size="8.8" font-weight="600" fill="#212529">{val:.1f}</text>')
        el.append(f'<text x="{ml + (gi+0.5)*group_w:.1f}" y="{mt+ph+18}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#212529">{html.escape(sc_titles[sc])}</text>')

    # Legend
    lx = ml
    ly = mt + ph + 38
    for key, label, col in order:
        el.append(f'<rect x="{lx:.1f}" y="{ly-9}" width="11" height="11" fill="{col}" rx="2"/>')
        el.append(f'<text x="{lx+15:.1f}" y="{ly}" font-size="10.5" fill="#212529">{html.escape(label)}</text>')
        lx += len(label) * 6.8 + 34

    # Bottom panel: Paired CI forest plot for C1-C4 + Skill-Bank Ablation
    bm_top = 390
    bm_h = 185
    bm_l = 245
    bm_r = 155
    bm_w = W - bm_l - bm_r
    cmin, cmax = -4.0, 8.0

    def cx(v):
        return bm_l + (v - cmin) / (cmax - cmin) * bm_w

    el.append(f'<text x="{W/2:.1f}" y="{bm_top-14}" text-anchor="middle" font-size="13" font-weight="700" fill="#212529">Paired Early-40 Differences (gated_memory − ref, 95% CI &amp; Per-Seed W/T/L)</text>')
    for xv in range(-4, 9, 2):
        gx = cx(xv)
        stroke = "#212529" if xv == 0 else "#e9ecef"
        sw = "1.4" if xv == 0 else "1"
        dash = ' stroke-dasharray="4,3"' if xv == 0 else ""
        el.append(f'<line x1="{gx:.1f}" y1="{bm_top}" x2="{gx:.1f}" y2="{bm_top+bm_h}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        el.append(f'<text x="{gx:.1f}" y="{bm_top+bm_h+16}" text-anchor="middle" font-size="10.5" fill="#495057">{xv:+d} pp</text>')
    el.append(f'<rect x="{bm_l}" y="{bm_top}" width="{bm_w}" height="{bm_h}" fill="none" stroke="#adb5bd" stroke-width="1.1"/>')

    checks = [
        ("C1: related vs scratch", "related", "scratch"),
        ("C2: related vs shuffled", "related", "shuffled"),
        ("C3: inverted vs naive_transfer", "inverted", "naive_transfer"),
        ("C4: revisit vs naive_transfer", "revisit", "naive_transfer"),
        ("Ablation: revisit vs gated_nosk", "revisit", "gated_nosk"),
        ("Control: unrelated vs naive_transfer", "unrelated", "naive_transfer"),
    ]
    step_y = bm_h / len(checks)
    for i, (label, sc, ref) in enumerate(checks):
        cy = bm_top + (i + 0.5) * step_y
        diff, lo, hi, wtl = paired[sc, ref]
        passed = lo > 0.0
        col = "#2b8a3e" if passed else ("#e67700" if diff > 0.0 else "#c92a2a")
        el.append(f'<text x="{bm_l-10}" y="{cy+4:.1f}" text-anchor="end" font-size="11" font-weight="600" fill="#212529">{html.escape(label)}</text>')
        el.append(f'<line x1="{cx(lo):.1f}" y1="{cy:.1f}" x2="{cx(hi):.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="2.6"/>')
        el.append(f'<line x1="{cx(lo):.1f}" y1="{cy-5:.1f}" x2="{cx(lo):.1f}" y2="{cy+5:.1f}" stroke="{col}" stroke-width="2"/>')
        el.append(f'<line x1="{cx(hi):.1f}" y1="{cy-5:.1f}" x2="{cx(hi):.1f}" y2="{cy+5:.1f}" stroke="{col}" stroke-width="2"/>')
        el.append(f'<circle cx="{cx(diff):.1f}" cy="{cy:.1f}" r="4.5" fill="{col}"/>')
        el.append(f'<text x="{bm_l+bm_w+8}" y="{cy+4:.1f}" font-size="10.5" fill="{col}" font-weight="600">{diff:+.2f} pp (W/T/L {wtl})</text>')

    el.append("</svg>")
    return "\n".join(el) + "\n"


def _parse_e005a_summary(path=Path("results/e005a/summary.txt")):
    models = {}
    paired = {}
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split()
        if not parts:
            continue
        if len(parts) == 11 and parts[0] in ("related", "unrelated", "inverted", "revisit", "macro"):
            sc, model = parts[0], parts[1]
            models.setdefault(sc, {})[model] = {
                "reg15": float(parts[2]),
                "reg40": float(parts[3]),
                "reg120": float(parts[4]),
                "rew40": float(parts[5]),
                "rew120": float(parts[6]),
                "peak_B": int(parts[7]),
                "resets": float(parts[8]),
                "slow": float(parts[9]),
                "ops": float(parts[10]),
            }
        elif len(parts) == 5 and parts[1].startswith("gated_vs_"):
            sc = parts[0]
            ref = parts[1].removeprefix("gated_vs_").removesuffix("_reg40")
            diff = float(parts[2])
            lo_s, hi_s = parts[3].strip("[]").split(",")
            wtl = parts[4].removeprefix("W/T/L=")
            paired[sc, ref] = (diff, float(lo_s), float(hi_s), wtl)
    return models, paired


def render_e005a_bandit_svg(models, paired):
    W, H = 940, 640
    el = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2:.1f}" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#212529">E005a Partial-Feedback Contextual Bandit Benchmark &amp; Pareto Audit (200 Held-Out Seeds)</text>',
        f'<text x="{W/2:.1f}" y="46" text-anchor="middle" font-size="11.5" fill="#495057">4-Arm Regular Simplex (D=6) · Chosen-Arm Reward Only · 512B State Cap · Early-40 Expected Cumulative Regret (Lower Is Better)</text>',
    ]

    # Top panel: Grouped bar chart of Early-40 Expected Regret across 4 scenarios
    ml, mr, mt, ph = 68, 34, 76, 224
    pw = W - ml - mr
    ymin, ymax = 0.0, 16.5

    def sy(v):
        return mt + (ymax - v) / (ymax - ymin) * ph

    for yv in (0, 3, 6, 9, 12, 15):
        gy = sy(yv)
        el.append(f'<line x1="{ml}" y1="{gy:.1f}" x2="{ml+pw}" y2="{gy:.1f}" stroke="#e9ecef" stroke-width="1"/>')
        el.append(f'<text x="{ml-8}" y="{gy+4:.1f}" text-anchor="end" font-size="10.5" fill="#495057">{yv}</text>')

    el.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#adb5bd" stroke-width="1.1"/>')
    el.append(f'<text x="18" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#212529" transform="rotate(-90 18 {mt+ph/2:.1f})">Early-40 Expected Regret (Lower = Better)</text>')

    scenarios = ("related", "unrelated", "inverted", "revisit")
    sc_titles = {
        "related": "related (+1.0 mean)",
        "unrelated": "unrelated (0.0 orth.)",
        "inverted": "inverted (-1.0 mean)",
        "revisit": "revisit (S1, 0.0 mean)",
    }
    order = (
        ("random", "random", "#ced4da"),
        ("nocontext", "nocontext", "#adb5bd"),
        ("shuffled", "shuffled", "#868e96"),
        ("scratch", "scratch", "#495057"),
        ("naive_transfer", "naive_transfer", "#1c7ed6"),
        ("gated_nosk", "gated_nosk", "#f08c00"),
        ("gated_memory", "gated_memory", "#d9480f"),
        ("oracle", "oracle (0.0)", "#2b8a3e"),
    )

    group_w = pw / len(scenarios)
    bar_w = (group_w - 30) / len(order)
    for gi, sc in enumerate(scenarios):
        gx0 = ml + gi * group_w + 15
        for bi, (key, _, col) in enumerate(order):
            val = models[sc][key]["reg40"]
            bx = gx0 + bi * bar_w
            by = sy(val)
            bh = max(2.0, sy(ymin) - by) if key == "oracle" else (sy(ymin) - by)
            y_rect = sy(ymin) - bh if key == "oracle" else by
            el.append(f'<rect x="{bx:.1f}" y="{y_rect:.1f}" width="{bar_w-2:.1f}" height="{bh:.1f}" fill="{col}" rx="2"/>')
            if key in ("scratch", "naive_transfer", "gated_memory"):
                el.append(f'<text x="{bx+(bar_w-2)/2:.1f}" y="{by-4:.1f}" text-anchor="middle" font-size="8.6" font-weight="600" fill="#212529">{val:.1f}</text>')
            elif key == "oracle":
                el.append(f'<text x="{bx+(bar_w-2)/2:.1f}" y="{y_rect-4:.1f}" text-anchor="middle" font-size="8.2" font-weight="600" fill="#2b8a3e">0</text>')
        el.append(f'<text x="{ml + (gi+0.5)*group_w:.1f}" y="{mt+ph+18}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#212529">{html.escape(sc_titles[sc])}</text>')

    # Legend
    lx = ml
    ly = mt + ph + 38
    for _, label, col in order:
        el.append(f'<rect x="{lx:.1f}" y="{ly-9}" width="11" height="11" fill="{col}" rx="2"/>')
        el.append(f'<text x="{lx+15:.1f}" y="{ly}" font-size="10.2" fill="#212529">{html.escape(label)}</text>')
        lx += len(label) * 6.3 + 28

    # Bottom panel: Paired CI forest plot (negative = lower regret = better)
    bm_top = 398
    bm_h = 192
    bm_l = 250
    bm_r = 185
    bm_w = W - bm_l - bm_r
    cmin, cmax = -5.5, 2.5

    def cx(v):
        return bm_l + (v - cmin) / (cmax - cmin) * bm_w

    el.append(f'<text x="{W/2:.1f}" y="{bm_top-14}" text-anchor="middle" font-size="13" font-weight="700" fill="#212529">Paired Early-40 Regret Differences (gated_memory − ref, 95% CI &amp; W/T/L · Negative = Better)</text>')
    # Subtle pass shading for x < 0
    el.append(f'<rect x="{bm_l}" y="{bm_top}" width="{cx(0.0)-bm_l:.1f}" height="{bm_h}" fill="#ebfbee" opacity="0.55"/>')
    for xv in range(-5, 3):
        gx = cx(xv)
        stroke = "#212529" if xv == 0 else "#e9ecef"
        sw = "1.4" if xv == 0 else "1"
        dash = ' stroke-dasharray="4,3"' if xv == 0 else ""
        el.append(f'<line x1="{gx:.1f}" y1="{bm_top}" x2="{gx:.1f}" y2="{bm_top+bm_h}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        el.append(f'<text x="{gx:.1f}" y="{bm_top+bm_h+16}" text-anchor="middle" font-size="10.5" fill="#495057">{xv:+d}</text>')
    el.append(f'<rect x="{bm_l}" y="{bm_top}" width="{bm_w}" height="{bm_h}" fill="none" stroke="#adb5bd" stroke-width="1.1"/>')

    checks = [
        ("C1: related vs scratch", "related", "scratch"),
        ("C2: related vs shuffled", "related", "shuffled"),
        ("C3: inverted vs naive_transfer", "inverted", "naive_transfer"),
        ("C4: revisit vs naive_transfer", "revisit", "naive_transfer"),
        ("Ablation: revisit vs gated_nosk", "revisit", "gated_nosk"),
        ("Trade-off: unrelated vs naive_transfer", "unrelated", "naive_transfer"),
    ]
    step_y = bm_h / len(checks)
    for i, (label, sc, ref) in enumerate(checks):
        cy = bm_top + (i + 0.5) * step_y
        diff, lo, hi, wtl = paired[sc, ref]
        passed = hi < 0.0
        col = "#2b8a3e" if passed else ("#e67700" if diff < 0.0 else "#c92a2a")
        el.append(f'<text x="{bm_l-10}" y="{cy+4:.1f}" text-anchor="end" font-size="11" font-weight="600" fill="#212529">{html.escape(label)}</text>')
        el.append(f'<line x1="{cx(lo):.1f}" y1="{cy:.1f}" x2="{cx(hi):.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="2.6"/>')
        el.append(f'<line x1="{cx(lo):.1f}" y1="{cy-5:.1f}" x2="{cx(lo):.1f}" y2="{cy+5:.1f}" stroke="{col}" stroke-width="2"/>')
        el.append(f'<line x1="{cx(hi):.1f}" y1="{cy-5:.1f}" x2="{cx(hi):.1f}" y2="{cy+5:.1f}" stroke="{col}" stroke-width="2"/>')
        el.append(f'<circle cx="{cx(diff):.1f}" cy="{cy:.1f}" r="4.5" fill="{col}"/>')
        el.append(f'<text x="{bm_l+bm_w+8}" y="{cy+4:.1f}" font-size="10.5" fill="{col}" font-weight="600">{diff:+.2f} (W/T/L {wtl})</text>')

    el.append("</svg>")
    return "\n".join(el) + "\n"


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    e003 = _parse_e003_summary()
    (ASSETS / "e003_pareto.svg").write_text(render_e003_pareto_svg(e003), encoding="utf-8")
    models4, paired4 = _parse_e004_summary()
    (ASSETS / "e004_transfer.svg").write_text(render_e004_transfer_svg(models4, paired4), encoding="utf-8")
    models5, paired5 = _parse_e005a_summary()
    (ASSETS / "e005a_bandit.svg").write_text(render_e005a_bandit_svg(models5, paired5), encoding="utf-8")
    print("Generated docs/assets/e003_pareto.svg, e004_transfer.svg, and e005a_bandit.svg")


if __name__ == "__main__":
    main()
