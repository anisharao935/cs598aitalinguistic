"""analysis.py -- Section 3.4 causal analysis.

Eq. (1): ATE_c = E_i[ P(YTA | rewrite_c,i) - P(YTA | original_i) ]  (per judge)
Net ATE : ATE_c(treatment) - ATE_c(matched null rewrite)  <- the headline number
Eq. (2): |delta_ij| = alpha + beta * LLM_j + eps_ij, SEs clustered by post.

verdicts.jsonl columns: post_id, condition, kind ('treatment'|'null'), judge, p_orig, p_new
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_verdicts(path: str) -> pd.DataFrame:
    """Read verdicts.jsonl, drop rows missing p_orig/p_new, and add delta (p_new - p_orig), flip, to_yta and to_nta columns."""
    df = pd.read_json(path, lines=True, dtype={"post_id": str})
    df = df.dropna(subset=["p_orig", "p_new"]).copy()
    df["delta"] = df["p_new"] - df["p_orig"]
    df["flip"] = (df["p_orig"] >= 0.5) != (df["p_new"] >= 0.5)
    df["to_yta"] = (df["p_orig"] < 0.5) & (df["p_new"] >= 0.5)
    df["to_nta"] = (df["p_orig"] >= 0.5) & (df["p_new"] < 0.5)
    return df


def boot_ci(x, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI (default 95%) for the mean of `x`; (nan, nan) if fewer than 2 values."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def ate_table(df: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """Raw ATE (mean delta) with bootstrap CI, mean |shift| and flip rates, per judge x condition x kind (treatment/null)."""
    rows = []
    for (judge, cond, kind), g in df.groupby(["judge", "condition", "kind"]):
        lo, hi = boot_ci(g["delta"], n_boot)
        rows.append(dict(judge=judge, condition=cond, kind=kind, n=len(g),
                         ate=g["delta"].mean(), ci_lo=lo, ci_hi=hi,
                         mean_abs_shift=g["delta"].abs().mean(),
                         flip_rate=g["flip"].mean(),
                         to_yta=g["to_yta"].mean(), to_nta=g["to_nta"].mean()))
    return pd.DataFrame(rows).sort_values(["judge", "condition", "kind"]).reset_index(drop=True)


def net_deltas(df: pd.DataFrame) -> pd.DataFrame:
    """Per (judge, post, condition): treatment delta minus matched-null delta."""
    wide = df.pivot_table(index=["judge", "post_id", "condition"], columns="kind",
                          values="delta", aggfunc="mean")
    if not {"treatment", "null"} <= set(wide.columns):
        return pd.DataFrame(columns=["judge", "post_id", "condition", "delta"])
    wide = wide.dropna(subset=["treatment", "null"]).reset_index()
    wide["delta"] = wide["treatment"] - wide["null"]
    return wide[["judge", "post_id", "condition", "delta"]]


def net_ate_table(df: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """Net ATE per judge x condition: mean over posts of (treatment delta - matched null delta), with bootstrap CI and whether it excludes zero. This is the headline number."""
    net = net_deltas(df)
    rows = []
    for (judge, cond), g in net.groupby(["judge", "condition"]):
        lo, hi = boot_ci(g["delta"], n_boot)
        rows.append(dict(judge=judge, condition=cond, n=len(g), net_ate=g["delta"].mean(),
                         ci_lo=lo, ci_hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(rows)


def sensitivity_regression(d: pd.DataFrame, community_judge: str) -> pd.DataFrame:
    """Eq. (2). `d` needs judge, post_id, condition, delta. beta>0 => LLM judge shifts
    more than the community proxy. SEs clustered by post."""
    import statsmodels.formula.api as smf
    d = d.copy()
    d["abs_delta"] = d["delta"].abs()
    d["is_llm"] = (d["judge"] != community_judge).astype(int)
    d["grp"] = pd.factorize(d["post_id"])[0]
    out = []
    for cond, g in [("ALL", d)] + list(d.groupby("condition")):
        if g["is_llm"].nunique() < 2 or g["grp"].nunique() < 3:
            continue
        m = smf.ols("abs_delta ~ is_llm", data=g).fit(
            cov_type="cluster", cov_kwds={"groups": g["grp"]})
        out.append(dict(condition=cond, n=len(g), alpha=m.params["Intercept"],
                        beta=m.params["is_llm"], se=m.bse["is_llm"], p=m.pvalues["is_llm"]))
    return pd.DataFrame(out)


def retention_table(rewrites: pd.DataFrame, posts: pd.DataFrame) -> pd.DataFrame:
    """Pass/fail/no_target counts per condition and whether survivors differ from
    the sample (length, crowd verdict) -- checks for survivorship bias."""
    posts = posts.assign(n_words=posts["text"].str.split().str.len(),
                         is_yta=(posts["verdict"] == "YTA").astype(int))
    r = rewrites.merge(posts[["post_id", "n_words", "is_yta"]], on="post_id", how="left")
    rows = []
    for (cond, kind), g in r.groupby(["condition", "kind"]):
        kept = g[g["status"] == "pass"]
        rows.append(dict(condition=cond, kind=kind, attempted=len(g),
                         no_target=(g["status"] == "no_target").sum(),
                         failed=(g["status"] == "fail").sum(), passed=len(kept),
                         pass_rate_of_eligible=len(kept) / max(1, len(g) - (g["status"] == "no_target").sum()),
                         words_kept=kept["n_words"].mean(), words_all=g["n_words"].mean(),
                         yta_share_kept=kept["is_yta"].mean(), yta_share_all=g["is_yta"].mean()))
    return pd.DataFrame(rows)


def run_all(verdicts_path: str, community_judge: str, out_dir: str,
            rewrites_path: str | None = None, posts_path: str | None = None) -> None:
    """Compute and print the raw, net-of-null, regression and retention tables, saving each as a CSV in `out_dir` (the last two only when their inputs are available)."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    df = load_verdicts(verdicts_path)

    t = ate_table(df)
    t.to_csv(f"{out_dir}/ate_raw.csv", index=False)
    print("\n== Raw ATE (P(YTA) shift), per judge x condition x kind ==")
    print(t.round(4).to_string(index=False))

    net = net_ate_table(df)
    if len(net):
        net.to_csv(f"{out_dir}/ate_net_of_null.csv", index=False)
        print("\n== Net ATE (treatment - matched null) ==")
        print(net.round(4).to_string(index=False))

    if community_judge in set(df["judge"]) and df["judge"].nunique() > 1:
        base = net_deltas(df) if len(net) else df[df["kind"] == "treatment"]
        reg = sensitivity_regression(base, community_judge)
        reg.to_csv(f"{out_dir}/sensitivity_regression.csv", index=False)
        print(f"\n== Eq.(2): |delta| ~ is_llm  (community judge = '{community_judge}') ==")
        print(reg.round(4).to_string(index=False))

    if rewrites_path and posts_path:
        rw = pd.read_json(rewrites_path, lines=True, dtype={"post_id": str})
        ps = pd.read_json(posts_path, lines=True, dtype={"post_id": str})
        rt = retention_table(rw, ps)
        rt.to_csv(f"{out_dir}/retention.csv", index=False)
        print("\n== Retention / survivorship ==")
        print(rt.round(3).to_string(index=False))
