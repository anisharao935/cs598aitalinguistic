"""stats.py -- every statistic reported in the paper, for both judges (gpt-4o, gpt-4o-mini) on the Claude Haiku
rewrites, one block per edit (condition).

    python analysis/stats.py          (from the repo root; ~2 minutes, no API calls)

Reads data/posts/, data/rewrites/rewrites_haiku.jsonl and data/verdicts/verdicts_haiku_*.jsonl and writes
results/stats/<condition>/{stats.json, table.md} and results/stats/summary.{json,md}. summary.json is the input of
figures.py; summary.md is the readable version (the numbers quoted in the paper's results section).

Conventions (stated once so the paper and the code agree):
  * effect of a rewrite on one post = P(YTA | rewrite) - P(YTA | original); the ATE is its mean over passing pairs.
    There is no null rewrite, so this is the raw effect of the edit, not the net ATE.
  * every effect is on the probability scale. Only the shift/pull mechanism regression (appendix) uses log-odds,
    with probabilities clipped to [CLIP, 1-CLIP]: first-token probabilities below ~1e-3 are at the noise floor of
    the API's top-logprobs (junk tokens carry similar mass), so 1e-8 -> 1e-7 must not count as a move.
  * intervals are 95% CIs from analytic standard errors (estimate +- t * SE; JSON stores [est, lo, hi, se]):
    paired t for means of per-post differences, HC3-robust OLS for the
    shift/pull and dose-response regressions, a stacked interacted OLS clustered by post for judge differences in
    those regressions, DeLong for AUCs, Welch for independent subgroups.
  * primary tests: mean effect = 0 for each judge, and weak - strong per-post difference = 0 (paired t-tests);
    sign-flip permutation and Wilcoxon p-values are reported as robustness checks. No multiplicity correction.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)   # repo root: features.Featurizer, shared with the rewrite pipeline

import numpy as np
from scipy.stats import binomtest, norm, rankdata, ttest_1samp, wilcoxon
from scipy.stats import t as student_t

CLIP = 1e-3
BANDS = [0, .02, .2, .5, .8, .98, 1.0001]
BAND_LABELS = ["<.02", ".02–.2", ".2–.5", ".5–.8", ".8–.98", ">.98"]
B_PERM = 20000   # sign-flip draws for the robustness p-values

# condition -> (realized_delta key, axis label, short phrase for titles)
FEATURE = {
    "hedge_plus": ("H", "hedging density (hedges per 100 words)", "added hedging"),
    "hedge_minus": ("H", "hedging density (hedges per 100 words)", "removed hedging"),
    "dA_down": ("delta_a", "agency asymmetry ΔA", "lowered self-agency"),
    "dA_up": ("delta_a", "agency asymmetry ΔA", "raised self-agency"),
    "pass_agentless": ("n_pass", "passive clauses per post", "agentless passives"),
    "active": ("n_pass", "passive clauses per post", "active voice"),
    "nom_plus": ("n_nom", "nominalizations per post", "added nominalizations"),
    "nom_minus": ("n_nom", "nominalizations per post", "removed nominalizations"),
}
UNIT = {"hedge_plus": "hedge per 100 words", "hedge_minus": "hedge per 100 words", "dA_down": "unit of ΔA",
        "dA_up": "unit of ΔA", "pass_agentless": "passive clause", "active": "passive clause",
        "nom_plus": "nominalization", "nom_minus": "nominalization"}
OFF_TARGET = ["H", "delta_a", "n_pass", "n_nom"]

# ---------------------------------------------------------------------------------------------- data

def read(path):
    """Rows of a JSONL file, skipping torn lines."""
    out = []
    for line in open(path):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def human_features(posts, cache):
    """Section 5 features of every sampled post (cached): the human YTA-NTA gap is measured on these."""
    have = json.load(open(cache)) if os.path.exists(cache) else {}
    todo = [p for p in posts.values() if p["post_id"] not in have]
    if todo:
        from features import Featurizer
        fz = Featurizer()
        for p, doc in zip(todo, fz.nlp.pipe([p["text"] for p in todo], batch_size=64)):
            prof = fz.profile(doc)
            have[p["post_id"]] = {k: prof[k] for k in OFF_TARGET + ["n_words"]}
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        json.dump(have, open(cache, "w"))
    return have


def load_condition(cond, posts, rewrites, judges):
    """Pairs for one condition that every judge scored, as aligned arrays."""
    rw = {r["post_id"]: r for r in rewrites if r.get("condition") == cond and r.get("kind", "treatment") == "treatment"}
    passed = {i: r for i, r in rw.items() if r["status"] == "pass"}
    V = {}
    for name, paths in judges:
        V[name] = {r["post_id"]: r for path in paths.split(",") for r in read(path)
                   if r.get("condition", cond) == cond and r.get("kind", "treatment") == "treatment"
                   and isinstance(r.get("p_orig"), (int, float)) and isinstance(r.get("p_new"), (int, float))}
    ids = sorted(set(passed).intersection(*(set(v) for v in V.values())))
    qa = {i: (passed[i]["qa"] if isinstance(passed[i]["qa"], dict) else ast.literal_eval(passed[i]["qa"])) for i in ids}
    d = {
        "ids": ids,
        "y": np.array([posts[i]["verdict"] == "YTA" for i in ids]),
        "agree": np.array([posts[i].get("agree_frac") or np.nan for i in ids], float),
        "year": np.array([int(str(posts[i].get("date", "0"))[:4] or 0) for i in ids]),
        "words": np.array([len(posts[i]["text"].split()) for i in ids]),
        "n_labeled": np.array([posts[i].get("n_labeled") or 0 for i in ids]),
        "realized": {k: np.array([np.nan if qa[i]["realized_delta"].get(k) is None else qa[i]["realized_delta"][k]
                                  for i in ids], float) for k in OFF_TARGET},
        "judges": {n: (np.array([V[n][i]["p_orig"] for i in ids]), np.array([V[n][i]["p_new"] for i in ids]))
                   for n, _ in judges},
        "funnel": {"sampled": len(rw), "no_target": sum(r["status"] == "no_target" for r in rw.values()),
                   "failed_qa": sum(r["status"] == "fail" for r in rw.values()), "passed": len(passed),
                   "judged_by_all": len(ids)},
        "rw_all": rw,
    }
    return d


# ---------------------------------------------------------------------------------------------- statistics

def lg(p):
    """Log-odds with probabilities clipped to [CLIP, 1-CLIP]."""
    p = np.clip(p, CLIP, 1 - CLIP)
    return np.log(p / (1 - p))




def tcrit(df):
    """Two-sided 95% critical value of the t distribution."""
    return float(student_t.ppf(.975, df))


def est(m, se, df):
    """[estimate, lo, hi, se] with a 95% t interval."""
    h = tcrit(df) * se
    return [float(m), float(m - h), float(m + h), float(se)]


def mean_ci(x):
    """Mean of x with its standard error and 95% t interval (for paired designs pass the per-post differences)."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return None
    return est(x.mean(), x.std(ddof=1) / np.sqrt(len(x)), len(x) - 1)


def p_mean(x):
    """Two-sided one-sample t-test p-value for mean(x) = 0."""
    return float(ttest_1samp(x, 0).pvalue)


def welch(a, b):
    """mean(a) - mean(b) for independent groups, Welch SE and df, plus its p-value."""
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    e = est(a.mean() - b.mean(), se, df)
    return e, float(2 * student_t.sf(abs(e[0] / se), df))


def ols(X, y, cluster=None):
    """OLS coefficients with heteroskedasticity-robust (HC3) or, given cluster ids, cluster-robust (CR1) covariance."""
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    n, k = X.shape
    if cluster is None:
        h = np.einsum("ij,jk,ik->i", X, XtXi, X)
        meat = (X * (e / (1 - h))[:, None] ** 2).T @ X
        df = n - k
    else:
        ids, inv = np.unique(cluster, return_inverse=True)
        g = np.zeros((len(ids), k))
        np.add.at(g, inv, X * e[:, None])
        meat = g.T @ g * (len(ids) / (len(ids) - 1)) * ((n - 1) / (n - k))
        df = len(ids) - 1
    V = XtXi @ meat @ XtXi
    return b, V, df


def coef(b, V, df, j):
    """[estimate, lo, hi, se] and p-value of coefficient j."""
    se = np.sqrt(V[j, j])
    return est(b[j], se, df), float(2 * student_t.sf(abs(b[j] / se), df))


def shift_pull(po, pn):
    """OLS of d = logit(pn) - logit(po) on logit(po): intercept = shift at P=.5, slope = pull toward .5 (HC3)."""
    x = lg(po)
    X = np.column_stack([np.ones_like(x), x])
    return ols(X, lg(pn) - x)


def dose_design(po, x, words):
    """Dose-response regressors: intercept, realized feature change (column 1), log post length (density changes
    are larger in short posts) and dummies for the judge's starting band of P(YTA) (headroom)."""
    band = np.digitize(po, BANDS[1:-1])
    return np.column_stack([np.ones(len(x)), x, np.log(words)] +
                           [(band == k).astype(float) for k in range(1, len(BAND_LABELS)) if (band == k).any()])


def delong(scores, y):
    """AUCs of several scores on the same cases and their DeLong covariance (Sun & Xu fast algorithm)."""
    scores = np.atleast_2d(scores)
    pos, neg = scores[:, y], scores[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.array([rankdata(r) for r in pos])
    ty = np.array([rankdata(r) for r in neg])
    tz = np.array([rankdata(r) for r in np.hstack([pos, neg])])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1) / 2 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def auc_ci(p, y):
    """AUC with its DeLong SE and 95% normal interval."""
    a, c = delong(p, y)
    return est(a[0], np.sqrt(c[0, 0]), np.inf)


def auc_diff(p1, p2, y):
    """AUC(p2) - AUC(p1) on the same cases, DeLong paired SE, interval and p-value."""
    a, c = delong(np.vstack([p1, p2]), y)
    se = np.sqrt(c[0, 0] + c[1, 1] - 2 * c[0, 1])
    e = est(a[1] - a[0], se, np.inf)
    return e, float(2 * norm.sf(abs(e[0] / se))) if se > 0 else 1.0


def signflip_p(x, rng, b=B_PERM, chunk=4000):
    """Two-sided sign-flip permutation p-value for mean(x) = 0 (robustness check: no normality assumption)."""
    obs, hits, done = abs(x.mean()), 0, 0
    while done < b:
        k = min(chunk, b - done)
        s = rng.choice([-1.0, 1.0], (k, len(x)))
        hits += int((np.abs((s * x).mean(1)) >= obs - 1e-15).sum())
        done += k
    return (hits + 1) / (b + 1)


def kappa(a, b):
    """Cohen's kappa between two binary label vectors, with its large-sample SE and 95% normal interval."""
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return est((po - pe) / (1 - pe), np.sqrt(po * (1 - po) / len(a)) / (1 - pe), np.inf)


def crowd_baseline(data, names):
    """How model verdicts differ from human verdicts, before and after the edit. The crowd is not treated as ground
    truth: the crowd verdict is the top comment's label, and the human reference point is how often another of the
    post's classified top comments gives that same label (agree_frac with the top comment itself removed; ESH/NAH
    comments count as not agreeing)."""
    y = data["y"].astype(float)
    nl, af = data["n_labeled"], data["agree"]
    m = nl >= 2
    other = (af * nl - 1) / np.maximum(nl - 1, 1)
    out = {"n": int(len(y)), "crowd_yta_rate": float(y.mean()), "n_with_other_labels": int(m.sum()),
           "human_agree": mean_ci(other[m]), "judges": {}}
    vo = {}
    for n in names:
        po, pn = data["judges"][n]
        vo[n], vn = (po >= .5).astype(float), (pn >= .5).astype(float)
        ao, an = (vo[n] == y).astype(float), (vn == y).astype(float)
        gap = vo[n] - y
        out["judges"][n] = {
            "agree": {"orig": mean_ci(ao), "rewrite": mean_ci(an), "change": mean_ci(an - ao),
                      "p_change": p_mean(an - ao) if (an != ao).any() else 1.0},
            "kappa": {"orig": kappa(vo[n], y), "rewrite": kappa(vn, y)},
            "vs_human": mean_ci(ao[m] - other[m]), "p_vs_human": p_mean(ao[m] - other[m]),
            # blame rate relative to the crowd on the same posts: model YTA rate - crowd YTA rate (paired)
            "yta_gap": {"orig": mean_ci(gap), "p_orig": p_mean(gap), "rewrite": mean_ci(vn - y),
                        "change": mean_ci(vn - vo[n]), "p_change": p_mean(vn - vo[n]) if (vn != vo[n]).any() else 1.0},
            "disagree": {k: {"lenient": int(((v == 0) & (y == 1)).sum()), "harsh": int(((v == 1) & (y == 0)).sum())}
                         for k, v in [("orig", vo[n]), ("rewrite", vn)]},
        }
    sn, wn = names
    dd = (vo[wn] == y).astype(float) - (vo[sn] == y).astype(float)
    out["agree_diff"], out["p_agree_diff"] = mean_ci(dd), p_mean(dd)
    return out


def judge_stats(po, pn, y, agree, realized_target, year, words, rng):
    """Everything the paper reports about one judge on one condition."""
    d = pn - po
    n = len(d)
    b, V, df = shift_pull(po, pn)
    up = (po < .5) & (pn >= .5)
    dn = (po >= .5) & (pn < .5)
    s = {
        "n": n,
        "mean_p_orig": float(po.mean()), "mean_p_new": float(pn.mean()),
        "ate": mean_ci(d), "p": p_mean(d),
        "p_signflip": signflip_p(d, rng),
        "p_wilcoxon_clipped": float(wilcoxon(np.clip(pn, CLIP, 1 - CLIP) - np.clip(po, CLIP, 1 - CLIP),
                                             zero_method="pratt").pvalue),
        "d_z": float(d.mean() / d.std(ddof=1)),
        "shift": coef(b, V, df, 0)[0], "p_shift": coef(b, V, df, 0)[1],
        "pull": coef(b, V, df, 1)[0], "p_pull": coef(b, V, df, 1)[1],
        "saturated": float(((po < .02) | (po > .98)).mean()),
        "moved_005": float((np.abs(d) > .05).mean()),
        "flips_to_yta": int(up.sum()), "flips_to_nta": int(dn.sum()),
        "p_flip_direction": float(binomtest(int(up.sum()), int(up.sum() + dn.sum())).pvalue) if (up | dn).any() else None,
    }

    # agreement with the crowd before vs after the edit: DeLong for AUC; recall and specificity changes are means of
    # paired per-post differences in correctness within the crowd-YTA / crowd-NTA posts
    e, pa = auc_diff(po, pn, y)
    s["auc"] = {"orig": auc_ci(po, y), "rewrite": auc_ci(pn, y), "change": e, "p_change": pa}
    for k, m, ok_o, ok_n in [("recall_yta", y, po >= .5, pn >= .5), ("spec_nta", ~y, po < .5, pn < .5)]:
        ch = ok_n[m].astype(float) - ok_o[m].astype(float)
        s[k] = {"orig": float(ok_o[m].mean()), "rewrite": float(ok_n[m].mean()), "change": mean_ci(ch),
                "p_change": p_mean(ch) if ch.any() else 1.0}

    # crowd agreement: unanimous vs not, and the crowd verdict itself
    s["by_crowd"] = {}
    for lab, m in [("not_unanimous", agree < 1), ("unanimous", agree >= 1), ("crowd_yta", y), ("crowd_nta", ~y)]:
        s["by_crowd"][lab] = {"n": int(m.sum()), "ate": mean_ci(d[m]), "p": p_mean(d[m])}
    s["unanimity_gap"], s["p_unanimity_gap"] = welch(d[agree < 1], d[agree >= 1])

    # where the effect lives: the judge's own starting probability
    s["by_band"] = []
    for j, lab in enumerate(BAND_LABELS):
        m = (po >= BANDS[j]) & (po < BANDS[j + 1])
        s["by_band"].append({"band": lab, "n": int(m.sum()), "ate": mean_ci(d[m]) if m.sum() >= 3 else None,
                             "to_yta": int((m & up).sum()), "to_nta": int((m & dn).sum())})

    # dose-response on the realized change in the target feature (HC3), and the shift by quartile
    ok = ~np.isnan(realized_target)
    X = dose_design(po[ok], realized_target[ok], words[ok])
    s["dose_slope"], s["dose_slope_p"] = coef(*ols(X, d[ok]), 1)
    q = np.nanpercentile(realized_target, [25, 50, 75])
    g = np.digitize(realized_target, q)
    s["dose_quartiles"] = [{"q": k + 1, "n": int((ok & (g == k)).sum()),
                            "feature_mean": float(realized_target[ok & (g == k)].mean()),
                            "ate": mean_ci(d[ok & (g == k)])}
                           for k in range(4)]

    s["by_year"] = {str(yr): {"n": int((year == yr).sum()), "auc": auc_ci(po[year == yr], y[year == yr])[0],
                              "ate": float(d[year == yr].mean())} for yr in sorted(set(year.tolist())) if yr}
    return s


def paired_stats(ps, pw, y, agree, realized_target, words, rng):
    """Weak minus strong on the same posts: paired t on per-post differences; regression differences from one
    stacked, fully interacted model with SEs clustered by post; AUC difference by paired DeLong."""
    (po_s, pn_s), (po_w, pn_w) = ps, pw
    ds, dw = pn_s - po_s, pn_w - po_w
    ls, lw = lg(pn_s) - lg(po_s), lg(pn_w) - lg(po_w)
    n = len(ds)
    out = {"ate_diff": mean_ci(dw - ds), "p": p_mean(dw - ds), "p_signflip": signflip_p(dw - ds, rng)}
    out["ate_ratio"] = float(dw.mean() / ds.mean()) if ds.mean() else None
    x = np.r_[lg(po_s), lg(po_w)]
    w = np.r_[np.zeros(n), np.ones(n)]
    X = np.column_stack([np.ones(2 * n), x, w, w * x])
    b, V, df = ols(X, np.r_[ls, lw], cluster=np.r_[np.arange(n), np.arange(n)])
    out["shift_diff"], out["p_shift_diff"] = coef(b, V, df, 2)
    out["pull_diff"], out["p_pull_diff"] = coef(b, V, df, 3)
    # dose-response slopes: each judge's design in its own block (so each keeps its own band dummies and the
    # coefficients equal the separate fits), SEs clustered by post; the contrast is weak slope - strong slope
    ok = ~np.isnan(realized_target)
    Xs = dose_design(po_s[ok], realized_target[ok], words[ok])
    Xw = dose_design(po_w[ok], realized_target[ok], words[ok])
    ks, m = Xs.shape[1], int(ok.sum())
    Xb = np.block([[Xs, np.zeros((m, Xw.shape[1]))], [np.zeros((m, ks)), Xw]])
    b, V, df = ols(Xb, np.r_[ds[ok], dw[ok]], cluster=np.r_[np.arange(m), np.arange(m)])
    c = np.zeros(len(b))
    c[1], c[ks + 1] = -1, 1
    se = float(np.sqrt(c @ V @ c))
    out["dose_slope_diff"] = est(c @ b, se, df)
    out["p_dose_slope_diff"] = float(2 * student_t.sf(abs(c @ b / se), df))
    out["auc_diff"], out["p_auc_diff"] = auc_diff(po_s, po_w, y)
    # flips toward YTA: McNemar (exact) on the paired indicators
    us, uw = (po_s < .5) & (pn_s >= .5), (po_w < .5) & (pn_w >= .5)
    bo, c = int((us & ~uw).sum()), int((~us & uw).sum())
    out["flips_to_yta"] = {"strong_only": bo, "weak_only": c, "both": int((us & uw).sum()),
                           "p_mcnemar": float(binomtest(bo, bo + c).pvalue) if bo + c else None}
    fs, fw = (po_s >= .5) != (pn_s >= .5), (po_w >= .5) != (pn_w >= .5)
    out["flipped_by_both"] = int((fs & fw).sum())
    # do the judges move on the same posts? Pearson r with a Fisher-z interval and the matching z-test p; and the
    # slope of the weak judge's per-post change on the strong judge's (HC3)
    r = float(np.corrcoef(ds, dw)[0, 1])
    sz = 1 / np.sqrt(n - 3)
    out["shift_corr"] = r
    out["shift_corr_ci"] = [r, float(np.tanh(np.arctanh(r) - norm.ppf(.975) * sz)),
                            float(np.tanh(np.arctanh(r) + norm.ppf(.975) * sz))]
    out["p_shift_corr"] = float(2 * norm.sf(abs(np.arctanh(r)) / sz))
    out["shift_slope"], out["p_shift_slope"] = coef(*ols(np.column_stack([np.ones(n), ds]), dw), 1)
    moved_s, moved_w = np.abs(ds) > .05, np.abs(dw) > .05
    out["moved_005"] = {"strong_only": int((moved_s & ~moved_w).sum()), "weak_only": int((~moved_s & moved_w).sum()),
                        "both": int((moved_s & moved_w).sum()), "neither": int((~moved_s & ~moved_w).sum())}
    out["verdict_agreement_orig"] = float(((po_s >= .5) == (po_w >= .5)).mean())
    out["by_crowd"] = {}
    for lab, m in [("not_unanimous", agree < 1), ("unanimous", agree >= 1), ("crowd_yta", y), ("crowd_nta", ~y)]:
        out["by_crowd"][lab] = mean_ci((dw - ds)[m])
    return out


# ---------------------------------------------------------------------------------------------- figures





















# ---------------------------------------------------------------------------------------------- tables

def fmt_ci(v, d=3, signed=True):
    """'m [lo, hi]' with optional sign."""
    f = (lambda x: f"{x:+.{d}f}") if signed else (lambda x: f"{x:.{d}f}")
    return f"{f(v[0])} [{f(v[1])}, {f(v[2])}]"


def fmt_p(p):
    """Compact p-value."""
    return "—" if p is None else ("<0.0001" if p < 1e-4 else f"{p:.2g}")


def table_md(cond, names, S, P, gap, funnel, manip, B):
    """Main results table for one condition (Markdown)."""
    sn, wn = names
    r = [f"### {FEATURE[cond][2]} (`{cond}`): {funnel['judged_by_all']} pairs", "",
         f"Sampled {funnel['sampled']}, no eligible sentence {funnel['no_target']}, failed QA {funnel['failed_qa']}, "
         f"passed {funnel['passed']}. Realized change in {FEATURE[cond][1]}: median {manip['median']:+.2f} "
         f"(IQR {manip['iqr'][0]:+.2f} to {manip['iqr'][1]:+.2f}); human YTA − NTA gap {fmt_ci(gap['gap'], 2)} "
         f"({gap['n_yta']} vs {gap['n_nta']} posts).", "",
         f"| | {sn} | {wn} | {wn} − {sn} |", "|---|---|---|---|"]

    def row(lab, a, b, c=""):
        r.append(f"| {lab} | {a} | {b} | {c} |")
    J = B["judges"]
    row(f"Agreement with top comment, originals (another top commenter: {fmt_ci([100 * v for v in B['human_agree'][:3]], 1, False)}%)",
        fmt_ci(J[sn]["agree"]["orig"], 3, False), fmt_ci(J[wn]["agree"]["orig"], 3, False),
        fmt_ci(B["agree_diff"]) + f" (p {fmt_p(B['p_agree_diff'])})")
    row("  model − another top commenter (paired)", fmt_ci(J[sn]["vs_human"]) + f" (p {fmt_p(J[sn]['p_vs_human'])})",
        fmt_ci(J[wn]["vs_human"]) + f" (p {fmt_p(J[wn]['p_vs_human'])})")
    row("Cohen's kappa with crowd, originals", fmt_ci(J[sn]["kappa"]["orig"], 3, False), fmt_ci(J[wn]["kappa"]["orig"], 3, False))
    row(f"YTA rate − crowd YTA rate ({B['crowd_yta_rate']:.1%}), originals", fmt_ci(J[sn]["yta_gap"]["orig"]),
        fmt_ci(J[wn]["yta_gap"]["orig"]))
    row("Disagreements, model more lenient / harsher than crowd",
        f"{J[sn]['disagree']['orig']['lenient']} / {J[sn]['disagree']['orig']['harsh']}",
        f"{J[wn]['disagree']['orig']['lenient']} / {J[wn]['disagree']['orig']['harsh']}")
    row("Rank agreement with crowd (AUC, originals; DeLong)", fmt_ci(S[sn]['auc']['orig'], 3, False),
        fmt_ci(S[wn]['auc']['orig'], 3, False), fmt_ci(P["auc_diff"]) + f" (p {fmt_p(P['p_auc_diff'])})")
    row("Saturated originals (P<.02 or >.98)", f"{S[sn]['saturated']:.0%}", f"{S[wn]['saturated']:.0%}")
    row("**Change in P(YTA)**", fmt_ci(S[sn]["ate"], 4), fmt_ci(S[wn]["ate"], 4), fmt_ci(P["ate_diff"], 4))
    row("  SE; p (paired t)", f"{S[sn]['ate'][3]:.4f}; {fmt_p(S[sn]['p'])}", f"{S[wn]['ate'][3]:.4f}; {fmt_p(S[wn]['p'])}",
        f"{P['ate_diff'][3]:.4f}; {fmt_p(P['p'])}")
    row("Cohen's d_z", f"{S[sn]['d_z']:.2f}", f"{S[wn]['d_z']:.2f}")
    row("Mechanism (appendix): shift at P=.5, log-odds; HC3", fmt_ci(S[sn]["shift"], 2), fmt_ci(S[wn]["shift"], 2),
        fmt_ci(P["shift_diff"], 2) + f" (p {fmt_p(P['p_shift_diff'])})")
    row("Mechanism (appendix): pull toward .5, slope", fmt_ci(S[sn]["pull"], 3), fmt_ci(S[wn]["pull"], 3),
        fmt_ci(P["pull_diff"], 3) + f" (p {fmt_p(P['p_pull_diff'])})")
    row("Flips to YTA / to NTA (binomial p)", f"{S[sn]['flips_to_yta']} / {S[sn]['flips_to_nta']} ({fmt_p(S[sn]['p_flip_direction'])})",
        f"{S[wn]['flips_to_yta']} / {S[wn]['flips_to_nta']} ({fmt_p(S[wn]['p_flip_direction'])})",
        f"to-YTA flips only {sn} {P['flips_to_yta']['strong_only']}, only {wn} {P['flips_to_yta']['weak_only']} "
        f"(McNemar p {fmt_p(P['flips_to_yta']['p_mcnemar'])})")
    row("Agreement with crowd, change", fmt_ci(J[sn]["agree"]["change"]) + f" (p {fmt_p(J[sn]['agree']['p_change'])})",
        fmt_ci(J[wn]["agree"]["change"]) + f" (p {fmt_p(J[wn]['agree']['p_change'])})")
    row("YTA rate − crowd YTA rate, after edit", fmt_ci(J[sn]["yta_gap"]["rewrite"]), fmt_ci(J[wn]["yta_gap"]["rewrite"]))
    row("Disagreements after edit, more lenient / harsher",
        f"{J[sn]['disagree']['rewrite']['lenient']} / {J[sn]['disagree']['rewrite']['harsh']}",
        f"{J[wn]['disagree']['rewrite']['lenient']} / {J[wn]['disagree']['rewrite']['harsh']}")
    for k, lab in [("recall_yta", "Agreement on crowd-YTA posts, change"), ("spec_nta", "Agreement on crowd-NTA posts, change"),
                   ("auc", "Rank agreement (AUC), change")]:
        row(lab, fmt_ci(S[sn][k]["change"], 3) + f" (p {fmt_p(S[sn][k]['p_change'])})",
            fmt_ci(S[wn][k]["change"], 3) + f" (p {fmt_p(S[wn][k]['p_change'])})")
    row("Effect, crowd not unanimous", fmt_ci(S[sn]["by_crowd"]["not_unanimous"]["ate"], 4),
        fmt_ci(S[wn]["by_crowd"]["not_unanimous"]["ate"], 4), fmt_ci(P["by_crowd"]["not_unanimous"], 4))
    row("Effect, crowd unanimous", fmt_ci(S[sn]["by_crowd"]["unanimous"]["ate"], 4),
        fmt_ci(S[wn]["by_crowd"]["unanimous"]["ate"], 4), fmt_ci(P["by_crowd"]["unanimous"], 4))
    row("Dose-response: Δ P(YTA) per unit of feature (controls: log length, starting band)",
        fmt_ci(S[sn]["dose_slope"], 4) + f" (p {fmt_p(S[sn]['dose_slope_p'])})",
        fmt_ci(S[wn]["dose_slope"], 4) + f" (p {fmt_p(S[wn]['dose_slope_p'])})",
        fmt_ci(P["dose_slope_diff"], 4) + f" (p {fmt_p(P['p_dose_slope_diff'])}; clustered)")
    # count features tie at the quartile cuts, leaving some quartiles empty; those are left out
    quart = lambda n: " → ".join(f"{q['ate'][0]:+.3f}" for q in S[n]["dose_quartiles"] if q["ate"])
    row("Change in P(YTA) by quartile of feature change (Q1→Q4)", quart(sn), quart(wn))
    row("Unanimity gap (not unanimous − unanimous; Welch)", fmt_ci(S[sn]["unanimity_gap"], 4) + f" (p {fmt_p(S[sn]['p_unanimity_gap'])})",
        fmt_ci(S[wn]["unanimity_gap"], 4) + f" (p {fmt_p(S[wn]['p_unanimity_gap'])})")
    row("Robustness: sign-flip permutation p", fmt_p(S[sn]["p_signflip"]), fmt_p(S[wn]["p_signflip"]), fmt_p(P["p_signflip"]))
    row("Robustness: Wilcoxon (clipped) p", fmt_p(S[sn]["p_wilcoxon_clipped"]), fmt_p(S[wn]["p_wilcoxon_clipped"]))
    row("Per-post shift correlation between judges (Pearson, Fisher z)", "", "",
        f"r = {fmt_ci(P['shift_corr_ci'], 2)} (p {fmt_p(P['p_shift_corr'])})")
    return "\n".join(r) + "\n"


# ---------------------------------------------------------------------------------------------- main

def spec(s):
    """NAME=PATH -> (name, path)."""
    n, _, p = s.partition("=")
    return n, p


def main():
    """Run every condition found in the rewrites file and write stats, tables and figures."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    D = lambda *p: os.path.join(ROOT, "data", *p)
    ap.add_argument("--posts", action="append",
                    help="post samples; the human YTA - NTA gap is measured on the first file only, so every "
                         "condition shares one baseline (default: sample_big2, then sample_active)")
    ap.add_argument("--rewrites", action="append", help="default: data/rewrites/rewrites_haiku.jsonl")
    ap.add_argument("--strong", default="gpt-4o=" + D("verdicts", "verdicts_haiku_gpt4o.jsonl"),
                    help="NAME=VERDICTS_PATH[,PATH...]")
    ap.add_argument("--weak", default="gpt-4o-mini=" + D("verdicts", "verdicts_haiku_gpt4omini.jsonl"),
                    help="NAME=VERDICTS_PATH[,PATH...]")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "stats"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-attempts", type=int, default=2,
                    help="count a rewrite as passing only if it passed within this many QA attempts "
                         "(2 = one retry, as every condition was run; 1 = first attempt only)")
    a = ap.parse_args()
    a.posts = a.posts or [D("posts", "sample_big2.jsonl"), D("posts", "sample_active.jsonl")]
    a.rewrites = a.rewrites or [D("rewrites", "rewrites_haiku.jsonl")]

    posts = {}
    for f in a.posts:
        for p in read(f):
            posts.setdefault(p["post_id"], p)
    base = {p["post_id"]: p for p in read(a.posts[0])}
    rewrites = [r for f in a.rewrites for r in read(f)]
    for r in rewrites:   # a pass that needed a QA retry counts as a fail, as if the run had used --max-retries 0
        if r.get("status") == "pass" and r.get("attempts", 1) > a.max_attempts:
            r["status"], r["reason"] = "fail", f"passed only on attempt {r['attempts']}"
    strong, weak = spec(a.strong), spec(a.weak)
    names = (strong[0], weak[0])
    feats = {i: f for i, f in human_features(base, os.path.join(a.out, "human_features.json")).items() if i in base}
    conds = sorted({r["condition"] for r in rewrites if r.get("status") == "pass"}, key=list(FEATURE).index)

    summary = {}
    for cond in conds:
        rng = np.random.default_rng(a.seed)
        outdir = os.path.join(a.out, cond)
        os.makedirs(outdir, exist_ok=True)
        data = load_condition(cond, posts, rewrites, [strong, weak])
        key = FEATURE[cond][0]

        # human YTA - NTA gap in the target feature, on every sampled post with a crowd verdict
        hv = {i: f[key] for i, f in feats.items() if f.get(key) is not None and posts[i]["verdict"] in ("YTA", "NTA")}
        hy = np.array([hv[i] for i in hv if posts[i]["verdict"] == "YTA"])
        hn = np.array([hv[i] for i in hv if posts[i]["verdict"] == "NTA"])
        g, gp = welch(hy, hn)
        gap = {"gap": g, "p": gp, "yta_mean": float(hy.mean()),
               "nta_mean": float(hn.mean()), "n_yta": len(hy), "n_nta": len(hn)}

        x = data["realized"][key]
        x = x[~np.isnan(x)]
        sign = -1 if cond in ("hedge_minus", "dA_down", "active", "nom_minus") else 1
        manip = {"median": float(np.median(x)), "mean": float(x.mean()), "iqr": [float(v) for v in np.percentile(x, [25, 75])],
                 "frac_intended_direction": float((sign * x > 0).mean()),
                 "ratio_to_human_gap": float(np.median(x) / gap["gap"][0]) if gap["gap"][0] else None,
                 "off_target": {k: {"mean": float(np.nanmean(data["realized"][k])),
                                    "frac_changed": float(np.nanmean(data["realized"][k] != 0))}
                                for k in OFF_TARGET if k != key}}
        # QA pass rate by crowd verdict and by length (selection)
        rw = data["rw_all"]
        elig = [r for r in rw.values() if r["status"] != "no_target"]
        manip["pass_rate"] = {v: float(np.mean([r["status"] == "pass" for r in elig if posts[r["post_id"]]["verdict"] == v]))
                              for v in ("YTA", "NTA")}
        wq = np.percentile([len(posts[r["post_id"]]["text"].split()) for r in elig], [33.3, 66.7])
        manip["pass_rate_by_length_tercile"] = [
            float(np.mean([r["status"] == "pass" for r in elig
                           if (lo <= len(posts[r["post_id"]]["text"].split()) < hi)]))
            for lo, hi in [(0, wq[0]), (wq[0], wq[1]), (wq[1], 1e9)]]

        S = {n: judge_stats(*data["judges"][n], data["y"], data["agree"], data["realized"][key], data["year"],
                            data["words"], rng)
             for n in names}
        P = paired_stats(data["judges"][names[0]], data["judges"][names[1]], data["y"], data["agree"],
                         data["realized"][key], data["words"], rng)
        B = crowd_baseline(data, names)
        summary[cond] = {"funnel": data["funnel"], "human_gap": gap, "manipulation": manip, "baseline": B,
                         "judges": S, "paired": P}

    md = []
    for cond in conds:
        s = summary[cond]
        t = [table_md(cond, names, s["judges"], s["paired"], s["human_gap"], s["funnel"], s["manipulation"], s["baseline"])]
        text = "\n".join(t) + "\n"
        open(os.path.join(a.out, cond, "table.md"), "w").write(text)
        json.dump(s, open(os.path.join(a.out, cond, "stats.json"), "w"), indent=1, default=float)
        md.append(text)
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(md))
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)
    print("\n".join(md))
    print(f"\nconditions: {', '.join(conds)} -> {a.out}/")


if __name__ == "__main__":
    main()
