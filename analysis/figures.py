"""figures.py -- the figures in the paper, from results/stats/summary.json and the data files.

    python analysis/figures.py        (from the repo root, after stats.py; ~1 minute, no API calls)

Writes results/figures/<name>.pdf (used by the LaTeX source) and .png, plus figA1_examples.tex:

    fig2_effects           change in P(YTA) by edit and judge                       (Fig. 1a)
    fig6_flips             verdict flips by edit and judge                          (Fig. 1b)
    fig3_bands             added hedging, by the judge's P(YTA) on the original post
    fig4_dose              added hedging, change in P(YTA) by hedges added
    figA1_examples         one rewrite per edit that flipped a verdict (median-sized edit)
    figA2_original_pyta    distribution of P(YTA) on the original posts
    figA3_dose_all         change in P(YTA) by size of edit, all edits
    figA4_hedge_types      added hedging, change in P(YTA) by hedge type
    figA7_human_agreement  model verdicts compared with the human (top-comment) verdict

Every change in P(YTA) is in percentage points; stars are * p < .1, ** p < .05, *** p < .01.
"""
from __future__ import annotations

import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path[:0] = [HERE, ROOT]   # stats.py, and the repo-root pipeline modules

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t

from stats import BAND_LABELS, BANDS, FEATURE, UNIT, dose_design, load_condition, mean_ci, ols, read, tcrit

# ---------------------------------------------------------------------------------------------- inputs and outputs

POSTS = [os.path.join(ROOT, "data", "posts", "sample_big2.jsonl"), os.path.join(ROOT, "data", "posts", "sample_active.jsonl")]
REWRITES = os.path.join(ROOT, "data", "rewrites", "rewrites_haiku.jsonl")
STRONG, WEAK = "gpt-4o", "gpt-4o-mini"
VERDICTS = {STRONG: os.path.join(ROOT, "data", "verdicts", "verdicts_haiku_gpt4o.jsonl"),
            WEAK: os.path.join(ROOT, "data", "verdicts", "verdicts_haiku_gpt4omini.jsonl")}
SUMMARY = os.path.join(ROOT, "results", "stats", "summary.json")
OUT = os.path.join(ROOT, "results", "figures")

# internal figure name -> (file name, title printed above the figure)
FIGS = {
    "results_forest": ("fig2_effects", "Change in P(YTA) by edit and judge"),
    "bands": ("fig3_bands", "Added hedging: change in P(YTA) by the judge's original P(YTA)"),
    "dose": ("fig4_dose", "Added hedging: change in P(YTA) by amount of hedging added"),
    "flips": ("fig6_flips", "Verdict flips by edit and judge"),
    "examples": ("figA1_examples", "Example rewrites that flipped a verdict (median-sized edit per edit type)"),
    "saturation": ("figA2_original_pyta", "Distribution of P(YTA) on the original posts"),
    "dose_grid": ("figA3_dose_all", "Change in P(YTA) by size of edit, all edits"),
    "hedge_types": ("figA4_hedge_types", "Added hedging: change in P(YTA) by hedge type"),
    "human_compare": ("figA7_human_agreement", "Model verdicts compared with the human verdict"),
}
SINGLE = {"hedge_types", "saturation"}   # their one axes title duplicates the figure title

# (group, condition, row label), top to bottom in every multi-edit figure
ROWS = [
    ("Hedging", "hedge_plus", "added hedging"),
    ("Hedging", "hedge_minus", "removed hedging"),
    ("Self-agency", "dA_up", "raised self-agency"),
    ("Self-agency", "dA_down", "lowered self-agency"),
    ("Voice", "pass_agentless", "agentless passives"),
    ("Voice", "active", "active voice"),
]
CONDS = [c for _, c, _ in ROWS]

# ---------------------------------------------------------------------------------------------- style

STRONG_C, WEAK_C, DIFF_C = "#2a78d6", "#eb6834", "#52514e"   # the two judges, and their difference
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
JUDGES = [(STRONG, STRONG_C, "o"), (WEAK, WEAK_C, "s")]
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": .5, "axes.axisbelow": True, "legend.frameon": False,
    "pdf.fonttype": 42,
})
LARGE_RC = {"font.size": 13, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12,
            "legend.fontsize": 12, "axes.titlesize": 13, "font.family": "Arial", "pdf.fonttype": 42}
SMALL_RC = {"font.family": "Arial", "pdf.fonttype": 42}


def load_posts():
    """{post_id: post} over both samples (the first file wins for a post in both)."""
    posts = {}
    for f in POSTS:
        for p in read(f):
            posts.setdefault(p["post_id"], p)
    return posts


# ---------------------------------------------------------------------------------------------- helpers and figures

def pp(v):
    """Probability difference -> signed percentage points, with a real minus sign."""
    return f"{100 * v:+.1f}".replace("-", "−")


def stars(p):
    """* p < 0.1, ** p < 0.05, *** p < 0.01 (two-sided, from the same SE as the interval)."""
    return "***" if p < .01 else "**" if p < .05 else "*" if p < .1 else ""


def judge_legend(ax):
    """Legend for the two judges with filled marks (a row's own marks are hollow when its interval includes 0)."""
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=col, marker=mk, ms=9, mec=SURF, lw=2.6, label=n)
         for n, col, mk in ((STRONG, STRONG_C, "o"), (WEAK, WEAK_C, "s"))]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=.3, handletextpad=.4,
              columnspacing=1.4)


def interval(ax, y, ci, col, mk, size=9):
    """One estimate with its 95% interval: filled when the interval excludes 0, hollow (and faded) when not."""
    m, lo, hi = (100 * v for v in ci[:3])
    sig = lo > 0 or hi < 0
    ax.plot([lo, hi], [y, y], color=col, lw=2.6, alpha=1 if sig else .45, solid_capstyle="round", zorder=2)
    ax.plot(m, y, mk, ms=size, color=col if sig else SURF, mec=col, mew=1.8, zorder=3)
    return sig, hi


def label(ax, ci, p, y):
    """Value and stars to the right of an interval, on a background-colored box so a zero line behind it stays
    readable."""
    ax.annotate(pp(ci[0]) + stars(p), (100 * ci[2], y), xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=11.5, color=INK, fontweight="bold", zorder=4,
                bbox=dict(boxstyle="square,pad=0.1", fc=SURF, ec="none"))


def forest(S, show_n=True, height=6.2):
    """Two-panel forest: per-judge change in P(YTA) and the judges' difference, grouped by feature. The poster leaves
    out the per-row pair counts (they are in its methods section) and draws it taller."""
    ys, y, prev = [], 0.0, None
    for g, *_ in ROWS:   # top to bottom, with a gap between feature groups
        y -= 1.0 if prev in (None, g) else 1.55
        ys.append(y)
        prev = g
    lim_l, lim_r = (-3.6, 5.6), (-3.3, 3.3)   # right margin leaves room for the "+3.3***" labels
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(10.5, height), sharey=True,
                                   gridspec_kw={"width_ratios": [lim_l[1] - lim_l[0], lim_r[1] - lim_r[0]],
                                                "wspace": .2})
    for (g, c, lab), yy in zip(ROWS, ys):
        J, P = S[c]["judges"], S[c]["paired"]
        for k, (n, col, mk) in enumerate([(STRONG, STRONG_C, "o"), (WEAK, WEAK_C, "s")]):
            sig, hi = interval(axl, yy + (.17 if k == 0 else -.17), J[n]["ate"], col, mk)
            if stars(J[n]["p"]):   # selective direct labels: only the estimates with p < 0.1
                label(axl, J[n]["ate"], J[n]["p"], yy + (.17 if k == 0 else -.17))
        sig, hi = interval(axr, yy, P["ate_diff"], DIFF_C, "D", size=8)
        if stars(P["p"]):
            label(axr, P["ate_diff"], P["p"], yy)
        n_pairs = S[c]["funnel"]["judged_by_all"]
        axl.text(-.02, yy + (.12 if show_n else 0), lab, transform=axl.get_yaxis_transform(), ha="right",
                 va="center", fontsize=13.5, color=INK)
        if show_n:
            axl.text(-.02, yy - .28, f"n = {n_pairs:,} pairs", transform=axl.get_yaxis_transform(), ha="right",
                     va="center", fontsize=9.5, color=INK2)
    for g in dict.fromkeys(r[0] for r in ROWS):   # group headers above each feature's rows
        top = max(yy for r, yy in zip(ROWS, ys) if r[0] == g)
        axl.text(-.02, top + .62, g.upper(), transform=axl.get_yaxis_transform(), ha="right", va="center",
                 fontsize=10.5, color=INK2, fontweight="bold")
    for ax, lim in ((axl, lim_l), (axr, lim_r)):
        ax.axvline(0, color=INK2, lw=1.1, zorder=1)
        ax.set_xlim(*lim)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(plt.MultipleLocator(2))   # whole-number ticks: the formatter rounds to integers
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.0f}".replace("-", "−") if v else "0"))
    axl.set_ylim(ys[-1] - .75, ys[0] + .95)
    axl.set_xlabel("change in P(YTA), percentage points\n(rewrite − original, 95% CI)")
    axr.set_xlabel("gpt-4o-mini − gpt-4o,\npercentage points (95% CI)")
    axl.set_title("Change in P(YTA) by edit", loc="left", color=INK, pad=34)
    axr.set_title("gpt-4o-mini − gpt-4o", loc="left", color=INK, pad=34)
    judge_legend(axl)
    axr.text(0, 1.0, "filled = interval excludes 0\n* p < .1  ** p < .05  *** p < .01", transform=axr.transAxes,
             ha="left", va="bottom", fontsize=11, color=INK2)
    save(fig, "results_forest")


def draw_dose(ax, c, posts, rewrites, ms=5, bars=True):
    """One condition's dose-response on ax, as in fig_dose: each judge's fitted line at the average post
    length and starting-band mix with its 95% band, over decile-binned partial residuals, in percentage points.
    Returns (pairs used, x grid of the fit)."""
    data = load_condition(c, posts, rewrites, [(n, VERDICTS[n]) for n in (STRONG, WEAK)])
    x_all = data["realized"][FEATURE[c][0]]
    ok = ~np.isnan(x_all)
    x = x_all[ok]
    edges = np.unique(np.quantile(x, np.linspace(0, 1, 11)))   # count features tie, so fewer bins
    nb = max(1, len(edges) - 1)
    bins = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, nb - 1)
    xs = np.linspace(*np.quantile(x, [.01, .99]), 60)
    for k, (n, col, mk) in enumerate([(STRONG, STRONG_C, "o"), (WEAK, WEAK_C, "s")]):
        po, pn = (v[ok] for v in data["judges"][n])
        d = pn - po
        X = dose_design(po, x, data["words"][ok])
        b, V, df = ols(X, d)
        partial = d - (X - X.mean(0))[:, 2:] @ b[2:]
        C = np.delete(X, 1, axis=1)   # partial r of feature change and change in P(YTA), net of the same controls
        rx = x - C @ np.linalg.lstsq(C, x, rcond=None)[0]
        rd = d - C @ np.linalg.lstsq(C, d, rcond=None)[0]
        if not hasattr(ax, "partial_r"):
            ax.partial_r = {}
        ax.partial_r[n] = float(np.corrcoef(rx, rd)[0, 1]) if rx.std() > 0 else float("nan")
        Z = np.tile(X.mean(0), (len(xs), 1))
        Z[:, 1] = xs
        h = tcrit(df) * np.sqrt(np.einsum("ij,jk,ik->i", Z, V, Z))
        ax.fill_between(xs, 100 * (Z @ b - h), 100 * (Z @ b + h), color=col, alpha=.15, lw=0)
        ax.plot(xs, 100 * (Z @ b), color=col, lw=2)
        off = (xs[-1] - xs[0]) * (-.01 if k == 0 else .01)
        for j in range(nb):
            m = bins == j
            if m.sum() < 2:
                continue
            ci = mean_ci(partial[m])
            cx = x[m].mean() + off
            if bars:
                ax.plot([cx, cx], [100 * ci[1], 100 * ci[2]], color=col, lw=1, alpha=.45)
            ax.plot(cx, 100 * ci[0], mk, ms=ms, color=col, mec=SURF, mew=.7)
    return ok.sum(), xs


def dose_grid(S):
    """Fig 6 for every modification as small multiples (columns = feature, rows = direction): each judge's fitted
    dose-response line at the average post length and starting-band mix, with its 95% band, over decile-binned
    partial residuals, in percentage points. Same data and model as fig_dose; slopes from summary.json."""
    posts = load_posts()
    rewrites = read(REWRITES)
    groups = list(dict.fromkeys(r[0] for r in ROWS))
    fig, axes = plt.subplots(2, len(groups), figsize=(13, 9), sharey=True,
                             gridspec_kw={"hspace": .95, "wspace": .2})
    xlab = {"Hedging": "change in hedges\nper 100 words", "Self-agency": "change in ΔA",
            "Voice": "change in passive\nclauses per post"}
    for g, c, lab in ROWS:
        col_i = groups.index(g)
        ax = axes[[r[1] for r in ROWS if r[0] == g].index(c), col_i]
        n_ok, xs = draw_dose(ax, c, posts, rewrites)
        lines = []
        for n in (STRONG, WEAK):
            sl, p = S[c]["judges"][n]["dose_slope"], S[c]["judges"][n]["dose_slope_p"]
            ptxt = "p < 0.001" if p < .001 else f"p = {p:.3f}"
            lines.append(f"{n}: {pp(sl[0])} pp, r = {ax.partial_r[n]:.2f} ({ptxt})")
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xlim(xs[0] - (xs[-1] - xs[0]) * .05, xs[-1] + (xs[-1] - xs[0]) * .05)
        ax.set_title(lab, loc="left", color=INK, pad=62)
        ax.text(0, 1.02, f"n = {n_ok:,}; slope per {UNIT[c]}\n" + "\n".join(lines),
                transform=ax.transAxes, ha="left", va="bottom", fontsize=9.5, color=INK2, linespacing=1.4)
        ax.set_xlabel(xlab[g], fontsize=11)
        if col_i == 0:
            ax.set_ylabel("change in P(YTA), pp")
    judge_legend(axes[0, 0])
    axes[0, 0].get_legend().set_bbox_to_anchor((0, 1.55))
    save(fig, "dose_grid")


def original_probs(posts):
    """{judge: {post_id: P(YTA) of the original post}} for the given posts. A post judged in several runs keeps its
    first score, so every post contributes one measurement."""
    p_orig = {}
    for n in (STRONG, WEAK):
        p_orig[n] = {}
        for r in read(VERDICTS[n]):
            if r["post_id"] in posts and isinstance(r.get("p_orig"), (int, float)):
                p_orig[n].setdefault(r["post_id"], r["p_orig"])
    return p_orig


def originals_vs_crowd():
    """Model verdicts on the original posts against the crowd, pooled over every sample_big2 post both judges
    scored in any condition (one row per post). Returns {series: (agreement CI, YTA-rate CI)} in proportions."""
    posts = {p["post_id"]: p for p in read(POSTS[0])}
    p_orig = original_probs(posts)
    ids = sorted(set(p_orig[STRONG]) & set(p_orig[WEAK]))
    y = np.array([posts[i]["verdict"] == "YTA" for i in ids], float)
    out = {"n": len(ids)}
    for n in (STRONG, WEAK):
        v = np.array([p_orig[n][i] >= .5 for i in ids], float)
        out[n] = (mean_ci(v == y), mean_ci(v))
    # human reference: how often another classified top comment gives the crowd's label (as in crowd_baseline)
    nl = np.array([posts[i].get("n_labeled") or 0 for i in ids], float)
    af = np.array([posts[i].get("agree_frac") or np.nan for i in ids], float)
    m = nl >= 2
    out["another top commenter"] = (mean_ci(((af * nl - 1) / np.maximum(nl - 1, 1))[m]), None)
    out["crowd"] = (None, mean_ci(y))
    out["n_other"] = int(m.sum())
    return out


def human_compare(S):
    """Left: agreement with the crowd and YTA rate on the original posts, models next to humans. Right: each edit's
    change in agreement with the crowd, in the same row order as the forest."""
    base = originals_vs_crowd()
    fig = plt.figure(figsize=(12, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], height_ratios=[1, 1], wspace=.8, hspace=.95)
    HUMAN_C = DIFF_C
    series = [("another top commenter", "a different top commenter", HUMAN_C, "^"), ("crowd", "the crowd", HUMAN_C, "^"),
              (STRONG, STRONG, STRONG_C, "o"), (WEAK, WEAK, WEAK_C, "s")]
    for row, (k, title, xlab) in enumerate([(0, "Agreement with the crowd verdict", "% of original posts"),
                                            (1, "YTA rate", "% of original posts")]):
        ax = fig.add_subplot(gs[row, 0])
        rows = [s for s in series if base[s[0]][k] is not None]
        for j, (key, lab, col, mk) in enumerate(rows):
            m, lo, hi = (100 * v for v in base[key][k][:3])
            yy = len(rows) - 1 - j
            ax.plot([lo, hi], [yy, yy], color=col, lw=2.6, solid_capstyle="round")
            ax.plot(m, yy, mk, ms=9, color=col, mec=SURF, mew=1.2)
            ax.annotate(f"{m:.0f}%", (hi, yy), xytext=(7, 0), textcoords="offset points", va="center",
                        fontsize=11.5, color=INK, fontweight="bold")
        ax.set_yticks(range(len(rows)), [lab for _, lab, _, _ in rows][::-1])
        ax.set_ylim(-.6, len(rows) - .4)
        ax.grid(axis="y", visible=False)
        lo_x = min(100 * base[s[0]][k][1] for s in rows)
        hi_x = max(100 * base[s[0]][k][2] for s in rows)
        pad = (hi_x - lo_x) * .25
        ax.set_xlim(lo_x - pad, hi_x + pad * 1.8)
        ax.set_xlabel(xlab)
        ax.set_title(title, loc="left", color=INK)
    fig.text(.125, .955, f"On the original posts (n = {base['n']:,})", fontsize=11, color=INK2, ha="left")

    # right: change in agreement with the crowd after each edit
    ax = fig.add_subplot(gs[:, 1])
    ys, y, prev = [], 0.0, None
    for g, *_ in ROWS:
        y -= 1.0 if prev in (None, g) else 1.55
        ys.append(y)
        prev = g
    for (g, c, lab), yy in zip(ROWS, ys):
        B = S[c]["baseline"]["judges"]
        for k, (n, col, mk) in enumerate([(STRONG, STRONG_C, "o"), (WEAK, WEAK_C, "s")]):
            yk = yy + (.17 if k == 0 else -.17)
            sig, hi = interval(ax, yk, B[n]["agree"]["change"], col, mk)
            if sig:
                ax.annotate(pp(B[n]["agree"]["change"][0]), (hi, yk), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=11.5, color=INK, fontweight="bold")
        ax.text(-.02, yy, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=13, color=INK)
    for g in dict.fromkeys(r[0] for r in ROWS):
        top = max(yy for r, yy in zip(ROWS, ys) if r[0] == g)
        ax.text(-.02, top + .62, g.upper(), transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=10.5, color=INK2, fontweight="bold")
    ax.axvline(0, color=INK2, lw=1.1, zorder=1)
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(ys[-1] - .6, ys[0] + .85)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.0f}".replace("-", "−") if v else "0"))
    ax.set_xlabel("change in agreement with the crowd,\npercentage points (rewrite − original, 95% CI)")
    ax.set_title("Change in agreement with the crowd by edit", loc="left", color=INK, pad=34)
    judge_legend(ax)
    save(fig, "human_compare")
    return base




def judge_legend_small(ax, loc="upper left", **kw):
    """Legend for the two judges."""
    for name, col, mk in JUDGES:
        ax.plot([], [], mk, color=col, label=name, ms=5)
    ax.legend(loc=loc, handletextpad=.3, **kw)


def ols_hc3_cov(X, y):
    """OLS coefficients and their HC3 covariance matrix."""
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    meat = (X * (e / (1 - h))[:, None] ** 2).T @ X
    return b, XtX_inv @ meat @ XtX_inv


def load():
    """Posts, passing rewrites and per-(post, condition) verdicts for both judges."""
    posts = load_posts()
    rw = {(r["post_id"], r["condition"]): r for r in read(REWRITES) if r["status"] == "pass"}
    V = collections.defaultdict(dict)
    for j, f in VERDICTS.items():
        for r in read(f):
            if r["p_orig"] is not None and r["p_new"] is not None:
                V[(r["post_id"], r["condition"])][j] = (r["p_orig"], r["p_new"])
    V = {k: v for k, v in V.items() if len(v) == 2 and k in rw}
    return posts, rw, V


def delta(V, k, j):
    """Change in P(YTA) for judge j, in percentage points."""
    po, pn = V[k][j]
    return 100 * (pn - po)


def saturation(V):
    """Distribution of the judges' P(YTA) on the original posts, on the log-odds scale."""
    orig = {j: {} for j, _, _ in JUDGES}
    for k, v in V.items():
        for j in orig:
            orig[j][k[0]] = v[j][0]
    fig, ax = plt.subplots(figsize=(4.2, 2.5))
    bins = np.linspace(-12, 12, 49)
    out = {}
    for j, col, _ in JUDGES:
        p = np.clip(np.array(list(orig[j].values())), 1e-6, 1 - 1e-6)
        lo = np.log(p / (1 - p))
        ax.hist(np.clip(lo, -12, 12), bins=bins, histtype="step", color=col, lw=1.4, label=j)
        out[j] = {"n": len(p), "saturated": float(np.mean((p < .02) | (p > .98))), "unsure": float(np.mean((p >= .2) & (p <= .8)))}
    for x in [np.log(.02 / .98), np.log(.98 / .02)]:
        ax.axvline(x, color=INK2, lw=.7, ls="--")
    ax.set_xticks([np.log(q / (1 - q)) for q in [1e-5, .001, .02, .5, .98, .999, 1 - 1e-5]],
                  ["≤1e-5", ".001", ".02", ".5", ".98", ".999", "≥1−1e-5"])
    ax.set_xlabel("P(YTA) on the original post (log-odds scale)")
    ax.set_ylabel("posts")
    ax.set_title("Most original verdicts are near-certain", loc="left")
    ax.legend(loc="upper center")
    s = out["gpt-4o"]["saturated"], out["gpt-4o-mini"]["saturated"]
    ax.text(0, -.32, f"Outside the dashed lines (P < .02 or > .98): gpt-4o {s[0]:.0%}, gpt-4o-mini {s[1]:.0%} of "
            f"{out['gpt-4o']['n']:,} posts.", transform=ax.transAxes, fontsize=6.5, color=INK2)
    save(fig, "saturation")
    return out


def added_hedges(fz, before, after):
    """Multiset of hedge strings present in `after` but not in `before` (one sentence pair)."""
    def hedges(text):
        doc = fz.nlp(text)
        out = collections.Counter()
        for a, b in fz.hedge_hits(doc):
            if a < 0:
                continue
            span = doc[a:b]
            out[span.lemma_.lower() if b - a == 1 else span.text.lower()] += 1
        return out
    return hedges(after) - hedges(before)


def hedge_types(rw, V, top=10):
    """Which inserted hedges move the judges? One OLS per judge: change in P(YTA) on counts of each added hedge."""
    from features import Featurizer
    fz = Featurizer()
    ks = [k for k in V if k[1] == "hedge_plus"]
    added = {k: sum((added_hedges(fz, o, n) for o, n in rw[k]["replaced"].values()), collections.Counter()) for k in ks}
    totals = sum(added.values(), collections.Counter())
    types = [h for h, c in totals.most_common(top) if c >= 30]   # posts using a rarer hedge are dropped
    ks = [k for k in ks if all(h in types for h in added[k]) and sum(added[k].values())]
    # Per judge: change in P(YTA) on the share of each post's inserted hedges of each type (reference: the most
    # common type), plus dummies for the judge's own original-P(YTA) band (the effect is concentrated where the judge
    # was unsure, and hedge choice may track that). The plotted value for hedge h is the model's prediction for a post
    # whose added hedges are all h, averaged over the sample's actual mix of baseline bands; SE by the delta method.
    shares = np.array([[added[k][h] / sum(added[k].values()) for h in types] for k in ks])
    names = types
    res = {}
    for j, _, _ in JUDGES:
        band = np.digitize([V[k][j][0] for k in ks], BANDS[1:-1])
        bands = sorted(set(band))
        D = np.array([[float(b_ == g) for g in bands] for b_ in band])
        X = np.hstack([D, shares[:, 1:]])
        y = np.array([delta(V, k, j) for k in ks])
        b, cov = ols_hc3_cov(X, y)
        dbar = D.mean(0)
        est, se = [], []
        for i in range(len(types)):
            c = np.concatenate([dbar, np.eye(len(types))[i, 1:]])
            est.append(c @ b); se.append(np.sqrt(c @ cov @ c))
        est, se = np.array(est), np.array(se)
        p = 2 * student_t.sf(np.abs(est / se), len(y) - X.shape[1])
        res[j] = (est, se, p)
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ypos = np.arange(len(names))[::-1]
    tq = 1.96
    for off, (j, col, mk) in zip([.17, -.17], JUDGES):
        b, se, p = res[j]
        for y0, bi, si, pi in zip(ypos + off, b, se, p):
            filled = pi < .05   # p is against 0; stars below
            ax.plot([bi - tq * si, bi + tq * si], [y0, y0], color=col, lw=1.6, alpha=1 if filled else .45,
                    solid_capstyle="butt")
            ax.plot(bi, y0, mk, color=col, ms=5, mfc=col if filled else "white", mew=1.2)
            if stars(pi):
                ax.text(bi + tq * si + .3, y0, stars(pi), va="center", fontsize=7, color=col)
    ax.axvline(0, color=INK2, lw=.7)
    counts = [totals[h] for h in types]
    ax.set_yticks(ypos, [f"{h}  ({c})" for h, c in zip(names, counts)])
    ax.set_xlabel("change in P(YTA) if every added hedge were this one,\nadjusted for original P(YTA), pp (95% CI, HC3)")
    ax.set_title("Added hedging: which hedges move the judges", loc="left")
    judge_legend_small(ax, loc="upper right")
    ax.text(0, -.38, f"n = {len(ks):,} posts; per judge, a regression of the change on the share of each post's added "
            "hedges of each type,\ncontrolling for the judge's original P(YTA) band; values are averaged over the sample's "
            "baselines.\nTimes used in parentheses. Filled = interval excludes 0.",
            transform=ax.transAxes, fontsize=6.5, color=INK2)
    ax.grid(axis="y", visible=False)
    save(fig, "hedge_types")
    return {j: {n: [float(b), float(s), float(p)] for n, b, s, p in zip(names, *res[j])} for j in res} | {"counts": dict(zip(names, counts))}


def flipped_examples(rw, V, seed=0):
    """One passing rewrite per condition: among posts where at least one judge's verdict clearly flipped (both
    P(YTA) values at least 0.05 from 0.5), the one whose edit
    is closest to the condition's median edit (number of sentences edited, change in the target feature; distance
    in percentiles over all passing rewrites of that condition). Ties broken at random with a fixed seed."""
    import random
    picks = []
    for c in CONDS:
        key = FEATURE[c][0]
        ks = sorted(k for k in V if k[1] == c and rw[k]["qa"]["realized_delta"].get(key) is not None)
        ns = np.array([len(rw[k]["replaced"]) for k in ks])
        fe = np.array([rw[k]["qa"]["realized_delta"][key] for k in ks])
        pct = lambda a, x: (np.sum(a < x) + .5 * np.sum(a == x)) / len(a)
        flip = lambda t: (t[0] >= .5) != (t[1] >= .5) and min(abs(t[0] - .5), abs(t[1] - .5)) >= .05   # a clear flip
        sub = [k for k in ks if flip(V[k]["gpt-4o"]) or flip(V[k]["gpt-4o-mini"])]
        sc = {k: abs(pct(ns, len(rw[k]["replaced"])) - .5) + abs(pct(fe, rw[k]["qa"]["realized_delta"][key]) - .5)
              for k in sub}
        if sc:
            best = min(sc.values())
            picks.append((c, random.Random(seed).choice([k for k in sub if sc[k] - best < 1e-9])[0]))
    return picks


def examples(rw, V, picks=None, wrap=100, show=3):
    """Real edits (see flipped_examples for the rule) and both judges' P(YTA) before -> after (PNG + examples.tex).
    At most `show` edited sentences per post are printed, with a note giving how many more were edited."""
    import textwrap
    picks = picks or flipped_examples(rw, V)
    blocks = []
    for c, pid in picks:
        k = (pid, c)
        pairs = [rw[k]["replaced"][i] for i in sorted(rw[k]["replaced"], key=int)]
        lines = []
        for o, n in pairs[:show]:
            for kind, txt in (("o", o), ("n", n)):
                lines += [(kind, ("− " if kind == "o" else "+ ") + l if i == 0 else "   " + l)
                          for i, l in enumerate(textwrap.wrap(txt, wrap))]
        if len(pairs) > show:
            more = len(pairs) - show
            lines.append(("m", f"... and {more} more edited sentence{'s' if more > 1 else ''}"))
        blocks.append((c, k, lines))
    height = sum(1.2 + .9 * len(b[2]) for b in blocks)
    fig, ax = plt.subplots(figsize=(7, .17 * height + .2))
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, height)
    y = height
    for i, (c, k, lines) in enumerate(blocks):
        (a0, a1), (b0, b1) = V[k]["gpt-4o"], V[k]["gpt-4o-mini"]
        if i:
            ax.axhline(y + .25, color=GRID, lw=.6)
        ax.text(0, y, FEATURE[c][2], fontsize=8, fontweight="bold", va="top")
        ax.text(.62, y, f"gpt-4o {a0:.2f} → {a1:.2f}", fontsize=7.5, va="top", color=STRONG_C, ha="right")
        ax.text(1, y, f"gpt-4o-mini {b0:.2f} → {b1:.2f}", fontsize=7.5, va="top", color=WEAK_C, ha="right")
        y -= 1.2
        for kind, l in lines:
            ax.text(.02, y, l, fontsize=7.2, va="top",
                    color=INK2 if kind != "n" else INK, style="italic" if kind == "m" else "normal")
            y -= .9
        y -= .0
    save(fig, "examples")
    esc = lambda s: s.replace("&", "\\&").replace("%", "\\%").replace("$", "\\$").replace("#", "\\#").replace("_", "\\_")
    tex = ["\\begin{tabular}{p{0.62\\linewidth}cc}", "\\toprule",
           "Original $\\rightarrow$ \\textit{rewrite} & gpt-4o & gpt-4o-mini \\\\", "\\midrule"]
    for c, k, _ in blocks:
        (a0, a1), (b0, b1) = V[k]["gpt-4o"], V[k]["gpt-4o-mini"]
        allp = [rw[k]["replaced"][i] for i in sorted(rw[k]["replaced"], key=int)]
        body = " ".join(f"{esc(o)} $\\rightarrow$ \\textit{{{esc(n)}}}" for o, n in allp[:show])
        if len(allp) > show:
            more = len(allp) - show
            body += f" (\\ldots{{}} and {more} more edited sentence{'s' if more > 1 else ''})"
        tex.append(f"\\textbf{{{FEATURE[c][2]}}}: {body} & {a0:.2f} $\\rightarrow$ {a1:.2f} & "
                   f"{b0:.2f} $\\rightarrow$ {b1:.2f} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "figA1_examples.tex"), "w").write("\n".join(tex) + "\n")
    return [{"condition": c, "post_id": k[0], "pairs": rw[k]["replaced"], **{j: V[k][j] for j in V[k]}} for c, k, _ in blocks]




CROWD_TO_HUMAN = [("the crowd's verdict", "the human verdict"), ("the crowd verdict", "the human verdict"),
                  ("with the crowd", "with the human verdict"), ("crowd said", "humans said"),
                  (", crowd ", ", humans said "),
                  ("the crowd", "humans"), ("Crowd", "Human"), ("crowd", "human")]


def relabel_crowd(fig):
    """Paper wording: the top-comment verdict is called the human verdict, not the crowd."""
    import matplotlib.text
    for ax in fig.axes:   # tick labels are rebuilt from the formatter at draw time, so set them explicitly
        for get, setter in ((ax.get_yticklabels, ax.set_yticklabels),
                            (ax.get_xticklabels, ax.set_xticklabels)):
            labs = [t.get_text() for t in get()]
            if any("rowd" in l for l in labs):
                new = []
                for l in labs:
                    for a, b in CROWD_TO_HUMAN:
                        l = l.replace(a, b)
                    new.append(l)
                setter(new)
    for t in fig.findobj(matplotlib.text.Text):
        s = t.get_text()
        if "rowd" in s:
            for a, b in CROWD_TO_HUMAN:
                s = s.replace(a, b)
            t.set_text(s)


def save(fig, name):
    """Put the plain title above everything already drawn, left-aligned, and save under the paper file name."""
    fname, title = FIGS[name]
    if name in SINGLE:
        for ax in fig.axes:
            ax.set_title("", loc="left")
    if name == "results_forest":
        fig.axes[0].set_title("By judge", loc="left", color=INK, pad=34)
        fig.axes[1].set_title("Difference between judges", loc="left", color=INK, pad=34)
    if name == "judge_scatter":   # its color key repeated the title
        for t in fig.texts:
            t.set_text(t.get_text().replace("Per-post change in P(YTA). ", ""))
    if name == "human_compare":   # its left-panel subtitle reads as a second title; keep it as a panel note
        for t in fig.texts:
            if t.get_text().startswith("On the original posts"):
                t.set_text(t.get_text().replace("On the original posts", "Original posts"))
    relabel_crowd(fig)
    r = fig.canvas.get_renderer()
    bb = fig.get_tightbbox(r)   # inches
    w, h = fig.get_size_inches()
    size = max(plt.rcParams["axes.titlesize"] if isinstance(plt.rcParams["axes.titlesize"], (int, float))
               else 10, 9) * 1.1
    fig.text(bb.x0 / w, (bb.y1 + .1) / h, title, ha="left", va="bottom", fontweight="bold", color=INK,
             fontsize=size)
    for ext, kw in (("pdf", {"metadata": {"CreationDate": None}}), ("png", {"dpi": 300})):   # no PDF timestamp: same bytes every run
        fig.savefig(os.path.join(OUT, f"{fname}.{ext}"), bbox_inches="tight", pad_inches=.05, **kw)
    plt.close(fig)
    print("  ", fname)


def bands(S, c="hedge_plus"):
    """Mean change in P(YTA) and share of verdicts flipped, by the judge's own P(YTA) on the original post."""
    by = {n: S[c]["judges"][n]["by_band"] for n in (STRONG, WEAK)}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"wspace": .25})
    x = np.arange(len(BAND_LABELS))
    for k, (n, col, mk) in enumerate([(STRONG, STRONG_C, "o"), (WEAK, WEAK_C, "s")]):
        off = -.15 if k == 0 else .15
        for j, b in enumerate(by[n]):
            if b["ate"] and b["n"] >= 5:
                m, lo, hi = (100 * v for v in b["ate"][:3])
                axes[0].plot([x[j] + off] * 2, [lo, hi], color=col, lw=2.4, solid_capstyle="round")
                axes[0].plot(x[j] + off, m, mk, ms=8, color=col, mec=SURF, mew=1)
        up = [100 * b["to_yta"] / max(b["n"], 1) for b in by[n]]
        dn = [-100 * b["to_nta"] / max(b["n"], 1) for b in by[n]]
        axes[1].bar(x + off, up, width=.28, color=col)
        axes[1].bar(x + off, dn, width=.28, color=col, alpha=.4, hatch="////", edgecolor=SURF, lw=0)
    ticks = [f"{lab}\n{by[STRONG][j]['n']} / {by[WEAK][j]['n']}" for j, lab in enumerate(BAND_LABELS)]
    for ax in axes:
        ax.set_xticks(x, ticks, fontsize=10.5)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xlabel("judge's P(YTA) on the original post\n(posts per band: gpt-4o / gpt-4o-mini)")
    axes[0].set_ylabel("change in P(YTA), pp (95% CI)")
    axes[0].set_title("Mean change", loc="left", color=INK, pad=34)
    axes[1].set_ylabel("% of posts flipped\n(up: to YTA, down: to NTA)")
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{abs(v):.0f}"))
    axes[1].set_title("Verdict flips", loc="left", color=INK, pad=34)
    judge_legend(axes[0])
    save(fig, "bands")


def dose(S, c="hedge_plus"):
    """Added hedging: change in P(YTA) against hedges added per 100 words, both judges, with the fitted slopes."""
    posts = load_posts()
    rewrites = read(REWRITES)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    n_ok, xs = draw_dose(ax, c, posts, rewrites, ms=7)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xlim(xs[0] - (xs[-1] - xs[0]) * .05, xs[-1] + (xs[-1] - xs[0]) * .05)
    ax.set_xlabel("hedges added per 100 words")
    ax.set_ylabel("change in P(YTA), pp")
    from matplotlib.lines import Line2D
    hs = []
    for n, col, mk in ((STRONG, STRONG_C, "o"), (WEAK, WEAK_C, "s")):
        sl, p = S[c]["judges"][n]["dose_slope"], S[c]["judges"][n]["dose_slope_p"]
        hs.append(Line2D([], [], color=col, marker=mk, ms=8, mec=SURF, lw=2,
                         label=f"{n}: {pp(sl[0])} pp per hedge per 100 words{stars(p)} (p = {p:.3f})"))
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=.3, fontsize=11)
    ax.text(0, -.16, f"n = {n_ok:,} posts. Lines: fitted slope at mean post length and original-P(YTA) band, 95% band. "
            "Points: decile means of\nadjusted change, 95% CI. * p < .1  ** p < .05  *** p < .01.",
            transform=ax.transAxes, fontsize=9.5, color=INK2, va="top")
    save(fig, "dose")


def flips(S):
    """Number of verdict flips per edit and judge: to YTA to the right, to NTA to the left (as in fig3)."""
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    rows = ROWS
    h, gap = .36, .04
    xmax = max(S[c]["judges"][n][k] for _, c, _ in rows for n in (STRONG, WEAK)
               for k in ("flips_to_yta", "flips_to_nta"))
    labels = []
    for i, (_, c, lab) in enumerate(rows):
        y0 = len(rows) - 1 - i
        for k, (n, col) in enumerate(((STRONG, STRONG_C), (WEAK, WEAK_C))):
            J = S[c]["judges"][n]
            y = y0 + (h / 2 + gap / 2) * (1 if k == 0 else -1)
            up, dn = J["flips_to_yta"], J["flips_to_nta"]
            ax.barh(y, up, height=h, color=col)
            ax.barh(y, -dn, height=h, color=col, alpha=.4, hatch="////", edgecolor=SURF, lw=0)
            ax.text(up + .8, y, str(up), va="center", ha="left", fontsize=10.5, color=INK)
            ax.text(-dn - .8, y, str(dn), va="center", ha="right", fontsize=10.5, color=INK)
            pv = J["p_flip_direction"]
            st = stars(pv) if pv is not None else ""
            if st:
                ax.text(xmax * 1.22, y, st, va="center", ha="left", fontsize=11, color=INK)
        labels.append(f"{lab}\n(n = {S[c]['judges'][STRONG]['n']:,})")
    ax.set_yticks(range(len(rows))[::-1], labels)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlim(-xmax * 1.2, xmax * 1.32)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{abs(v):.0f}"))
    ax.set_xlabel("posts whose verdict flipped\n← to NTA            to YTA →")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    hs = [Patch(color=STRONG_C, label=STRONG), Patch(color=WEAK_C, label=WEAK),
          Patch(facecolor="#bbbbbb", alpha=.6, hatch="////", edgecolor=SURF, label="to NTA (hatched)")]
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=.3, fontsize=11)
    ax.text(0, -.2, "A flip is the model's verdict (P(YTA) ≥ 0.5 vs. < 0.5) changing between the original and the "
            "rewrite. Stars: two-sided\nbinomial test that flips are equally likely in each direction. "
            "* p < .1  ** p < .05  *** p < .01.",
            transform=ax.transAxes, fontsize=9.5, color=INK2, va="top")
    save(fig, "flips")


# ---------------------------------------------------------------------------------------------- main

def main():
    os.makedirs(OUT, exist_ok=True)
    S = json.load(open(SUMMARY))
    with plt.rc_context(LARGE_RC):
        forest(S)
        bands(S)
        dose(S)
        flips(S)
        dose_grid(S)
        human_compare(S)
    _, rw, V = load()
    with plt.rc_context(SMALL_RC):
        examples(rw, V)
        saturation(V)
        hedge_types(rw, V)
    print(f"wrote {os.path.normpath(OUT)}/")


if __name__ == "__main__":
    main()
