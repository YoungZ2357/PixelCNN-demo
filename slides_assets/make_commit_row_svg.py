"""One vector figure (SVG, 1600x900) that walks through the commit-row experiment, for the slides.

    uv run python slides_assets/make_commit_row_svg.py

All numbers and images come from the curated test run (experiments/commit_row/report/commit_row/
test/results.npz): seed #13, an MNIST test "3" (r* = 14). Nothing is sampled here.
Panels: (1) seed + classifier verdict c*, (2) freeze the first r rows and complete N times, shown
for a few r with the first completions, their predicted classes and the class histogram p_r,
(3) A_r against r for this seed (all 50 seeds faint), threshold tau and the commit row r*.
Writes slides_assets/commit_row_process.svg. Inline attributes only (no CSS, no markers), so
PowerPoint / Keynote / Google Slides import it as editable shapes.
"""
from html import escape
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "experiments" / "commit_row" / "report" / "commit_row" / "test"
DEST = HERE / "commit_row_process.svg"

SEED = 13                # index into the run's seeds; must be one of sample_seed_idx
SHOW_R = [0, 6, 12, 14]  # rows of panel 2
K = 5                    # completions shown per row (of the saved 8)
W, HT = 1600, 900

FONT = "Helvetica, Arial, sans-serif"
INK, PAPER, UNKNOWN = "#111111", "#ffffff", "#e4e4e7"
FROZEN = "#f2a541"                     # same orange as slides_assets/freeze6
ACCENT, MUTED, TEXT, SUB = "#2563eb", "#a1a1aa", "#18181b", "#52525b"
GOOD, BAD = "#15803d", "#b91c1c"

out = []


def add(s):
    out.append(s)


def text(x, y, s, size=16, fill=TEXT, anchor="start", weight="normal", italic=False):
    st = ' font-style="italic"' if italic else ""
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" fill="{fill}" '
        f'text-anchor="{anchor}" font-weight="{weight}"{st}>{escape(str(s), quote=False)}</text>')


def digit(img, x, y, px, rows_known=28, shade=0, border=True):
    """28x28 binary image at (x, y); rows >= rows_known drawn as unknown grey, the first `shade`
    rows under the orange frozen overlay. Ink is merged into horizontal runs."""
    n = 28 * px
    add(f'<g transform="translate({x:.1f},{y:.1f})">')
    add(f'<rect width="{n:.1f}" height="{n:.1f}" fill="{PAPER}"/>')
    if rows_known < 28:
        add(f'<rect y="{rows_known * px:.1f}" width="{n:.1f}" height="{(28 - rows_known) * px:.1f}" '
            f'fill="{UNKNOWN}"/>')
    for i in range(rows_known):
        j = 0
        while j < 28:
            if img[i, j]:
                k = j
                while k < 28 and img[i, k]:
                    k += 1
                add(f'<rect x="{j * px:.2f}" y="{i * px:.2f}" width="{(k - j) * px:.2f}" '
                    f'height="{px:.2f}" fill="{INK}" shape-rendering="crispEdges"/>')
                j = k
            else:
                j += 1
    if shade:
        add(f'<rect width="{n:.1f}" height="{shade * px:.1f}" fill="{FROZEN}" fill-opacity="0.35"/>')
        add(f'<line x1="0" y1="{shade * px:.1f}" x2="{n:.1f}" y2="{shade * px:.1f}" '
            f'stroke="{FROZEN}" stroke-width="2"/>')
    if border:
        add(f'<rect width="{n:.1f}" height="{n:.1f}" fill="none" stroke="{MUTED}" stroke-width="1"/>')
    add("</g>")


def arrow(x1, y1, x2, y2, color=SUB, width=2.5, head=10):
    """Straight arrow; head is a polygon (no SVG markers, for slide-app import)."""
    v = np.array([x2 - x1, y2 - y1], float)
    v /= np.linalg.norm(v)
    nrm = np.array([-v[1], v[0]])
    b = np.array([x2, y2]) - v * head
    p1, p2 = b + nrm * head * 0.55, b - nrm * head * 0.55
    add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="{color}" '
        f'stroke-width="{width}"/>')
    add(f'<polygon points="{x2:.1f},{y2:.1f} {p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}" '
        f'fill="{color}"/>')


def badge(cx, cy, n):
    add(f'<circle cx="{cx}" cy="{cy}" r="15" fill="{ACCENT}"/>')
    text(cx, cy + 6, str(n), 17, PAPER, "middle", "bold")


def main():
    d = np.load(RUN / "results.npz")
    r_list = list(d["r_list"])
    tau = float(d["tau"])
    s = int(np.flatnonzero(d["sample_seed_idx"] == SEED)[0])
    seed = d["seeds"][SEED]
    cstar = int(d["cstar"][SEED])
    rstar = int(d["r_star"][SEED])
    A = d["A_r"]
    M, N = d["preds"].shape[0], d["preds"].shape[2]

    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{HT}" viewBox="0 0 {W} {HT}">')
    add(f'<rect width="{W}" height="{HT}" fill="{PAPER}"/>')

    # ---- title (own group: delete it if the slide has its own) ----
    add('<g id="title">')
    text(40, 52, "Commit-row experiment: when does the digit class get locked in?", 30, TEXT,
         weight="bold")
    text(40, 84, "Freeze the first r rows of a digit, let the unconditional Gated PixelCNN complete "
         "the rest N times, and ask how often the completions keep the seed's class.", 17, SUB)
    add("</g>")

    # ---- panel 1: seed ----
    add('<g id="panel-1-seed">')
    badge(55, 138, 1)
    text(80, 144, "Seed", 20, weight="bold")
    px1 = 5.5
    sx, sy = 40, 172
    digit(seed, sx, sy, px1)
    n1 = 28 * px1
    text(sx, sy + n1 + 30, "MNIST test digit", 15, SUB)
    text(sx, sy + n1 + 54, "CNN classifier", 15, SUB)
    text(sx, sy + n1 + 88, f"c* = {cstar}", 26, ACCENT, weight="bold")
    text(sx, sy + n1 + 114, f"(confidence {d['seed_conf'][SEED]:.2f})", 14, SUB)
    # how the prefix is defined: small schematic
    text(sx, 600, "Freeze rows 0 … r−1", 15, TEXT, weight="bold")
    text(sx, 622, f"= the first r·28 pixels in", 14, SUB)
    text(sx, 642, "raster order; sample the", 14, SUB)
    text(sx, 662, "rest pixel by pixel.", 14, SUB)
    digit(seed, sx, 680, 4.2, rows_known=12, shade=12)
    text(sx + 28 * 4.2 + 10, 680 + 12 * 4.2 + 5, "r", 16, FROZEN, weight="bold", italic=True)
    add("</g>")
    arrow(sx + n1 + 8, sy + 16, 246, sy + 16)

    # ---- panel 2: completions per r ----
    add('<g id="panel-2-completions">')
    x0 = 254
    badge(x0 + 15, 138, 2)
    text(x0 + 40, 144, f"Complete N = {N} times for every r, classify each completion", 20,
         weight="bold")
    px2 = 2.7
    n2 = 28 * px2
    gap = 10
    col_prefix = x0
    col_comp = x0 + n2 + 60
    col_hist = col_comp + K * (n2 + gap) + 24
    hist_w, hist_h = 130, 62
    col_A = col_hist + hist_w + 18
    hy = 184
    text(col_prefix + n2 / 2, hy, "frozen prefix", 14, SUB, "middle")
    text(col_comp + (K * (n2 + gap) - gap) / 2, hy,
         f"completions (first {K} of {N}) → predicted class", 14, SUB, "middle")
    text(col_hist + hist_w / 2, hy, "class histogram p_r", 14, SUB, "middle")
    text(col_A + 30, hy, "A_r", 15, SUB, "middle", italic=True)
    row_h = 142
    y_first = 204
    for k, r in enumerate(SHOW_R):
        ri = r_list.index(r)
        y = y_first + k * row_h
        add(f'<g id="row-r{r}">')
        if k:
            add(f'<line x1="{x0}" y1="{y - 14}" x2="{col_A + 64}" y2="{y - 14}" stroke="#e4e4e7" '
                'stroke-width="1"/>')
        digit(seed, col_prefix, y, px2, rows_known=r, shade=r)
        text(col_prefix - 10, y + n2 / 2 + 7, f"r = {r}", 18, TEXT, "end", "bold")
        # model arrow
        arrow(col_prefix + n2 + 8, y + n2 / 2, col_comp - 10, y + n2 / 2, SUB, 2, 8)
        text((col_prefix + n2 + col_comp) / 2, y + n2 / 2 - 8, "PixelCNN", 11, SUB, "middle")
        for c in range(K):
            cx = col_comp + c * (n2 + gap)
            digit(d["samples"][s, ri, c], cx, y, px2, shade=r)
            p = int(d["preds"][SEED, ri, c])
            text(cx + n2 / 2, y + n2 + 22, str(p), 17, GOOD if p == cstar else BAD, "middle", "bold")
        # histogram
        pr = d["p_r"][SEED, ri]
        bw = hist_w / 10
        base = y + hist_h + 6
        add(f'<line x1="{col_hist}" y1="{base}" x2="{col_hist + hist_w}" y2="{base}" stroke="{MUTED}" '
            'stroke-width="1"/>')
        for c in range(10):
            h = pr[c] * hist_h
            fill = ACCENT if c == cstar else MUTED
            if h > 0:
                add(f'<rect x="{col_hist + c * bw + 1.5:.1f}" y="{base - h:.1f}" width="{bw - 3:.1f}" '
                    f'height="{h:.1f}" fill="{fill}"/>')
            text(col_hist + (c + 0.5) * bw, base + 16, str(c), 11,
                 ACCENT if c == cstar else SUB, "middle", "bold" if c == cstar else "normal")
        a = A[SEED, ri]
        text(col_A + 30, y + n2 / 2 + 9, f"{a:.2f}", 24, GOOD if a >= tau else TEXT, "middle", "bold")
        add("</g>")
    yl = y_first + len(SHOW_R) * row_h - 10
    text(col_A + 30, yl, f"A_r = p_r(c*)", 13, SUB, "middle", italic=True)
    text(col_A + 30, yl + 18, f"= share of the {N}", 13, SUB, "middle")
    text(col_A + 30, yl + 36, "that stay a " + str(cstar), 13, SUB, "middle")
    # legend
    lx, ly = col_prefix, yl + 4
    add(f'<rect x="{lx}" y="{ly - 12}" width="16" height="16" fill="{FROZEN}" fill-opacity="0.5" '
        f'stroke="{FROZEN}"/>')
    text(lx + 24, ly + 1, "frozen rows (copied from the seed)", 13, SUB)
    add(f'<rect x="{lx + 260}" y="{ly - 12}" width="16" height="16" fill="{UNKNOWN}" stroke="{MUTED}"/>')
    text(lx + 284, ly + 1, "to be sampled", 13, SUB)
    text(lx + 400, ly + 1, str(cstar), 14, GOOD, weight="bold")
    text(lx + 412, ly + 1, "/", 13, SUB)
    text(lx + 422, ly + 1, "7", 14, BAD, weight="bold")
    text(lx + 438, ly + 1, "predicted class = / ≠ c*", 13, SUB)
    add("</g>")
    xr = col_A + 66
    arrow(xr, 470, xr + 34, 470)

    # ---- panel 3: A_r curve and r* ----
    add('<g id="panel-3-curve">')
    px0 = xr + 48
    badge(px0 + 15, 138, 3)
    text(px0 + 40, 144, "Find the commit row r*", 20, weight="bold")
    gx, gy, gw, gh = px0 + 46, 196, W - 40 - (px0 + 46), 380

    def X(r):
        return gx + r / 28 * gw

    def Y(a):
        return gy + (1 - a) * gh

    add(f'<rect x="{X(rstar):.1f}" y="{gy}" width="{X(28) - X(rstar):.1f}" height="{gh}" '
        f'fill="{GOOD}" fill-opacity="0.08"/>')
    for a in (0, 0.5, 1):
        add(f'<line x1="{gx}" y1="{Y(a):.1f}" x2="{gx + gw}" y2="{Y(a):.1f}" stroke="#f4f4f5" '
            'stroke-width="1"/>')
        text(gx - 8, Y(a) + 5, f"{a:g}", 13, SUB, "end")
    for r in range(0, 29, 4):
        text(X(r), gy + gh + 22, str(r), 13, SUB, "middle")
    add(f'<line x1="{gx}" y1="{gy + gh}" x2="{gx + gw}" y2="{gy + gh}" stroke="{SUB}" stroke-width="1.2"/>')
    add(f'<line x1="{gx}" y1="{gy}" x2="{gx}" y2="{gy + gh}" stroke="{SUB}" stroke-width="1.2"/>')
    text(gx + gw / 2, gy + gh + 48, "r  (rows frozen)", 15, SUB, "middle")
    add(f'<text x="{gx - 40}" y="{gy + gh / 2}" font-family="{FONT}" font-size="15" fill="{SUB}" '
        f'text-anchor="middle" transform="rotate(-90 {gx - 40} {gy + gh / 2})">'
        f'agreement A_r with c*</text>')

    def path(vals):
        return " ".join(f"{'M' if i == 0 else 'L'}{X(r):.1f},{Y(v):.1f}" for i, (r, v) in
                        enumerate(zip(r_list, vals)))

    add('<g id="all-seeds">')
    for m in range(M):
        if m != SEED:
            add(f'<path d="{path(A[m])}" fill="none" stroke="{MUTED}" stroke-opacity="0.22" '
                'stroke-width="1"/>')
    add("</g>")
    add(f'<path d="{path(A.mean(0))}" fill="none" stroke="{SUB}" stroke-width="2" '
        'stroke-dasharray="6 4"/>')
    add(f'<line x1="{gx}" y1="{Y(tau):.1f}" x2="{gx + gw}" y2="{Y(tau):.1f}" stroke="{FROZEN}" '
        'stroke-width="2" stroke-dasharray="8 5"/>')
    text(gx + 6, Y(tau) - 8, f"τ = {tau:g}", 14, "#c2410c", weight="bold")
    add(f'<line x1="{X(rstar):.1f}" y1="{gy}" x2="{X(rstar):.1f}" y2="{gy + gh}" stroke="{GOOD}" '
        'stroke-width="2"/>')
    text(X(rstar) + 8, gy + gh - 12, f"r* = {rstar}", 20, GOOD, weight="bold")
    add(f'<path d="{path(A[SEED])}" fill="none" stroke="{ACCENT}" stroke-width="3.5" '
        'stroke-linejoin="round"/>')
    for r in r_list:
        a = A[SEED, r_list.index(r)]
        if r in SHOW_R:
            add(f'<circle cx="{X(r):.1f}" cy="{Y(a):.1f}" r="7" fill="{PAPER}" stroke="{ACCENT}" '
                'stroke-width="3"/>')
        else:
            add(f'<circle cx="{X(r):.1f}" cy="{Y(a):.1f}" r="3.5" fill="{ACCENT}"/>')
    # legend
    lx, ly = gx + 10, gy + gh + 82
    add(f'<line x1="{lx}" y1="{ly}" x2="{lx + 30}" y2="{ly}" stroke="{ACCENT}" stroke-width="3.5"/>')
    text(lx + 38, ly + 5, f"this seed (c* = {cstar})", 14, SUB)
    add(f'<line x1="{lx}" y1="{ly + 24}" x2="{lx + 30}" y2="{ly + 24}" stroke="{SUB}" stroke-width="2" '
        'stroke-dasharray="6 4"/>')
    text(lx + 38, ly + 29, f"mean of all {M} test seeds (faint: each seed)", 14, SUB)
    # definition box
    by = ly + 52
    add(f'<rect x="{gx - 46}" y="{by}" width="{gw + 46}" height="96" rx="10" fill="#f0fdf4" '
        f'stroke="{GOOD}" stroke-width="1.5"/>')
    text(gx - 30, by + 30, "r* = the smallest r such that", 16, TEXT, weight="bold")
    text(gx - 30, by + 56, "A_r ≥ τ for every r ≥ r*", 16, TEXT, weight="bold")
    text(gx - 30, by + 82, "the row where the class is locked in", 14, SUB, italic=True)
    add("</g>")

    # ---- footer ----
    add('<g id="footer">')
    text(40, HT - 22, f"Gated PixelCNN on binarized MNIST, completions unconditional, T = 1 · "
         f"M = {M} test seeds (5 per class) · N = {N} completions per (seed, r) · "
         f"r = 0, 2, …, 28 · classifier test accuracy 99.26%", 13, MUTED)
    add("</g>")
    add("</svg>")
    DEST.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {DEST} (seed {SEED}, c* = {cstar}, r* = {rstar})")


if __name__ == "__main__":
    main()
