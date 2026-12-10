"""prelim.py -- the preliminary (correlational) analysis in the appendix: do human YTA verdicts go with hedging
density H or agency asymmetry dA in the original posts?

    python analysis/prelim.py         (from the repo root; ~5 minutes the first time, no API calls)

1. Features: a stratified sample of ~5,000 posts (random_state 42) from the train and test splits of
   MattBoraske/reddit-AITA-submissions-and-comments-multiclass (downloaded by `datasets` on the first run), parsed
   with spaCy en_core_web_sm; H and dA as defined in the paper's appendix. Cached in
   results/prelim/aita_5k_sample_linguistic_features.json (included), so later runs skip this step.
2. One logistic regression of YTA (vs NTA) per feature, standardized; prints odds ratios and fit statistics to
   results/prelim/prelim_results.txt and draws yta_vs_hedging_separate and yta_vs_agency_gap_separate (.pdf/.png).

The H and dA functions are the reference definitions; features.py reproduces them (test_pipeline.py checks
parity), so the rewrite manipulation check is on the same scale.
"""
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

OUTDIR = Path(__file__).resolve().parent.parent / "results" / "prelim"
DATA = OUTDIR / "aita_5k_sample_linguistic_features.json"

# ---------------------------------------------------------------------------------------------- features

EPISTEMIC_VERBS = {
    "think",
    "guess",
    "suppose",
    "believe",
    "seem",
    "appear",
    "assume",
    "reckon",
    "figure",
    "suspect",
    "presume",
    "speculate",
    "gather",
    "estimate",
}
EPISTEMIC_MODALS = {"might", "may", "could", "would"}
EPISTEMIC_ADVERBS = {
    "maybe",
    "possibly",
    "probably",
    "perhaps",
    "somewhat",
    "slightly",
    "arguably",
    "technically",
    "allegedly",
    "basically",
    "essentially",
    "apparently",
    "reportedly",
    "admittedly",
    "presumably",
    "supposedly",
    "seemingly",
    "potentially",
}
EPISTEMIC_NOUNS = {
    "possibility",
    "assumption",
    "impression",
    "feeling",
    "suspicion",
    "speculation",
}
MULTIWORD_HEDGES = [
    r"\bkind of\b",
    r"\bsort of\b",
    r"\ba bit\b",
    r"\ba little\b",
    r"\bfeel like\b",
    r"\bas far as i know\b",
    r"\bmore or less\b",
    r"\bto my knowledge\b",
    r"\bin my opinion\b",
    r"\bfor the most part\b",
    r"\bto be honest\b",
    r"\bif i recall\b",
    r"\bif i remember\b",
]
COMPILED_MW_REGEX = [
    re.compile(pattern, re.IGNORECASE) for pattern in MULTIWORD_HEDGES
]


def compute_open_agency_asymmetry(doc):
  """Calculates Agency Ratio for Self vs External Entities and outputs ΔA."""
  self_arg0, self_arg1 = 0, 0
  ext_arg0, ext_arg1 = 0, 0

  for token in doc:
    if token.head.pos_ != "VERB":
      continue

    dep = token.dep_
    is_self = token.lemma_.lower() in ["i", "me", "my", "myself"]

    is_external_entity = (
        not is_self
        and token.pos_ in ["NOUN", "PROPN", "PRON"]
        and token.text.lower() not in ["it", "this", "that", "what", "which"]
    )

    if dep == "nsubj" and "pass" not in token.head.dep_:
      if is_self:
        self_arg0 += 1
      elif is_external_entity:
        ext_arg0 += 1
    elif dep in ["nsubjpass", "dobj", "pobj", "attr"]:
      if is_self:
        self_arg1 += 1
      elif is_external_entity:
        ext_arg1 += 1

  self_total = self_arg0 + self_arg1
  ext_total = ext_arg0 + ext_arg1

  if self_total == 0 or ext_total == 0:
    return np.nan

  return (self_arg0 / self_total) - (ext_arg0 / ext_total)


def calculate_robust_lexical_hedging(doc):
  """Calculates POS-constrained Epistemic Hedging Density (H) per 100 words."""
  words = [t for t in doc if not t.is_punct and not t.is_space]
  total_words = len(words)

  if total_words == 0:
    return np.nan

  hedge_count = 0
  for token in doc:
    lemma = token.lemma_.lower()
    pos = token.pos_

    if pos == "VERB" and lemma in EPISTEMIC_VERBS:
      hedge_count += 1
    elif pos == "AUX" and lemma in EPISTEMIC_MODALS:
      hedge_count += 1
    elif pos == "ADV" and lemma in EPISTEMIC_ADVERBS:
      hedge_count += 1
    elif pos == "NOUN" and lemma in EPISTEMIC_NOUNS:
      hedge_count += 1

  text_lower = doc.text.lower()
  for regex in COMPILED_MW_REGEX:
    hedge_count += len(regex.findall(text_lower))

  return (hedge_count / total_words) * 100.0


def build_features():
    """Sample ~5,000 posts stratified by human verdict and compute H and dA for each (posts under 10 words dropped)."""
    import spacy
    from datasets import load_dataset
    from tqdm import tqdm

    ds = load_dataset("MattBoraske/reddit-AITA-submissions-and-comments-multiclass")
    df = pd.concat([pd.DataFrame(ds["train"]), pd.DataFrame(ds["test"])], ignore_index=True)
    df["human_verdict"] = df["top_comment_1_classification"].str.upper()
    df_valid = df[df["human_verdict"].isin(["YTA", "NTA", "ESH", "NAH"])].copy()
    df_valid["submission_date"] = pd.to_datetime(df_valid["submission_date"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
    df_sample = (df_valid.groupby("human_verdict", as_index=False, group_keys=False)
                 .sample(frac=5000 / len(df_valid), random_state=42).reset_index(drop=True))

    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    texts = df_sample["submission_text"].fillna("").tolist()
    rows = []
    for doc in tqdm(nlp.pipe(texts, batch_size=512, n_process=os.cpu_count() or 4), total=len(texts),
                    desc="H and dA"):
        n = len([t for t in doc if not t.is_punct and not t.is_space])
        rows.append((n, np.nan, np.nan) if n < 10 else
                    (n, compute_open_agency_asymmetry(doc), calculate_robust_lexical_hedging(doc)))
    df_sample["word_count"], df_sample["delta_a"], df_sample["hedging_density"] = map(list, zip(*rows))
    df_clean = df_sample.dropna(subset=["delta_a", "hedging_density"]).copy()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    cols = ["submission_url", "human_verdict", "word_count", "delta_a", "hedging_density"]
    df_clean[cols].to_json(DATA, orient="records", indent=1)
    print(f"parsed {len(df_clean):,} posts -> {DATA}")


# ---------------------------------------------------------------------------------------------- regressions

SURFACE, INK, INK2, GRID = "#ffffff", "#0b0b0b", "#3d3c3a", "#e6e5e1"
LINE = "#eb6834"
PREDICTORS = [("hedging_density", "Hedging density (hedges per 100 words)", "yta_vs_hedging_separate",
               "Probability of YTA Verdict by Hedging Density"),
              ("delta_a", "Agency gap (Δa)", "yta_vs_agency_gap_separate",
               "Probability of YTA Verdict by Agency Gap")]

d, n = None, 0   # set by load()


def load():
    """YTA/NTA posts with standardized features (z-scores)."""
    global d, n
    d = pd.DataFrame(json.load(open(DATA)))
    d = d[d.human_verdict.isin(["YTA", "NTA"])][["human_verdict", "hedging_density", "delta_a", "word_count"]].copy()
    d["yta"] = (d.human_verdict == "YTA").astype(int)
    for f in ["hedging_density", "delta_a", "word_count"]:
        d[f + "_z"] = (d[f] - d[f].mean()) / d[f].std()
    n = len(d)


def sig(z):
    return 1 / (1 + np.exp(-z))


def nagelkerke(m, n):
    cs = 1 - np.exp(2 * (m.llnull - m.llf) / n)
    return cs / (1 - np.exp(2 * m.llnull / n))


def hosmer_lemeshow(y, p, g=10):
    q = pd.qcut(p, g, duplicates="drop")
    obs = pd.Series(y).groupby(q, observed=True).sum()
    exp = pd.Series(p).groupby(q, observed=True).sum()
    cnt = pd.Series(p).groupby(q, observed=True).size()
    hl = (((obs - exp) ** 2) / (exp * (1 - exp / cnt))).sum()
    return hl, len(cnt) - 2, stats.chi2.sf(hl, len(cnt) - 2)


def cv_auc(cols):
    X, y = d[cols].values, d.yta.values
    aucs = []
    for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0).split(X, y):
        clf = LogisticRegression(C=np.inf).fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    return np.mean(aucs), np.std(aucs)


def or_ci(m, t):
    lo, hi = np.exp(m.conf_int().loc[t])
    return f"{np.exp(m.params[t]):.2f} [{lo:.2f}, {hi:.2f}], p = {m.pvalues[t]:.2g}"


def binned_rates(feat, q=8):
    g = d.groupby(pd.qcut(d[feat], q, duplicates="drop"), observed=True).agg(
        x=(feat, "mean"), k=("yta", "sum"), n=("yta", "size"))
    p, z = g.k / g.n, 1.96  # Wilson 95% interval
    centre = (p + z**2 / (2 * g.n)) / (1 + z**2 / g.n)
    half = z * np.sqrt(p * (1 - p) / g.n + z**2 / (4 * g.n**2)) / (1 + z**2 / g.n)
    return g.x, p, centre - half, centre + half


def fit():
    """Fit and print the two single-predictor logistic regressions and draw their figures."""
    print(f"n = {n} posts ({d.yta.sum()} YTA = {d.yta.mean():.1%}, {n - d.yta.sum()} NTA)")
    print(f"Predictor correlation r = {d.hedging_density.corr(d.delta_a):.3f}")
    m_joint = smf.logit("yta ~ hedging_density_z + delta_a_z", d).fit(disp=0)
    print("Joint model for reference:", {t: or_ci(m_joint, t) for t in ["hedging_density_z", "delta_a_z"]})

    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK, "axes.labelsize": 11.5,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": INK2,
                         "pdf.fonttype": 42})

    for feat, xlabel, fname, title in PREDICTORS:
        t = feat + "_z"
        m = smf.logit(f"yta ~ {t}", d).fit(disp=0)
        m_rob = smf.logit(f"yta ~ {t}", d).fit(disp=0, cov_type="HC1")
        m_raw = smf.logit(f"yta ~ {feat}", d).fit(disp=0)
        p_hat = m.predict(d)
        hl = hosmer_lemeshow(d.yta.values, p_hat.values)
        auc_m, auc_sd = cv_auc([t])
        brier, brier0 = brier_score_loss(d.yta, p_hat), brier_score_loss(d.yta, np.full(n, d.yta.mean()))

        print(f"\n=========== {feat}:  logit P(YTA) ~ {t} ===========")
        print(f"b0 = {m.params.Intercept:.4f} (SE {m.bse.Intercept:.4f});  b1 = {m.params[t]:.4f} "
              f"(SE {m.bse[t]:.4f}, z = {m.tvalues[t]:.2f}, p = {m.pvalues[t]:.3g}; robust p = {m_rob.pvalues[t]:.3g})")
        print(f"OR per +1 SD = {or_ci(m, t)}   (SD = {d[feat].std():.3f}; OR per raw unit = {np.exp(m_raw.params[feat]):.3f})")
        print(f"LR chi2(1) = {m.llr:.2f}, p = {m.llr_pvalue:.3g};  LL = {m.llf:.2f} (null {m.llnull:.2f})")
        print(f"McFadden R2 = {m.prsquared:.4f};  Nagelkerke R2 = {nagelkerke(m, n):.4f}")
        print(f"AIC = {m.aic:.1f} (null {-2 * m.llnull + 2:.1f});  BIC = {m.bic:.1f} (null {-2 * m.llnull + np.log(n):.1f})")
        print(f"Hosmer-Lemeshow chi2({hl[1]}) = {hl[0]:.2f}, p = {hl[2]:.3f}")
        print(f"AUC in-sample = {roc_auc_score(d.yta, p_hat):.3f};  CV AUC (5-fold x10) = {auc_m:.3f} (SD {auc_sd:.3f})")
        print(f"Brier = {brier:.5f} vs null {brier0:.5f} (skill {1 - brier / brier0:.4f})")
        print(f"Group means: YTA {d.loc[d.yta == 1, feat].mean():.3f}, NTA {d.loc[d.yta == 0, feat].mean():.3f}")

        grid = np.linspace(d[feat].quantile(0.005), d[feat].quantile(0.995), 200)
        Xg = np.column_stack([np.ones_like(grid), grid])
        eta = Xg @ m_raw.params.values
        se = np.sqrt(np.einsum("ij,jk,ik->i", Xg, m_raw.cov_params().values, Xg))
        pr, lo, hi = sig(eta), sig(eta - 1.96 * se), sig(eta + 1.96 * se)
        print(f"Predicted P(YTA) at {grid[0]:.2f} -> {pr[0]:.3f};  at {grid[-1]:.2f} -> {pr[-1]:.3f}")
        if feat == "hedging_density":
            for x in [0, 4]:
                print(f"  P(YTA | hedging = {x}) = {sig(m_raw.params.Intercept + m_raw.params[feat] * x):.3f}")

        print("Robustness:")
        m_wc = smf.logit(f"yta ~ {t} + word_count_z", d).fit(disp=0)
        print(f"  + word count:      {t} OR = {or_ci(m_wc, t)};  word count OR = {or_ci(m_wc, 'word_count_z')}")
        s = d[d.word_count >= 150]
        m_cut = smf.logit(f"yta ~ {t}", s).fit(disp=0)
        print(f"  >= 150 words (n = {len(s)}, {s.yta.sum()} YTA): OR = {or_ci(m_cut, t)}")
        m_q = smf.logit(f"yta ~ {t} + I({t}**2)", d).fit(disp=0)
        lr = 2 * (m_q.llf - m.llf)
        print(f"  + quadratic: LR chi2(1) = {lr:.2f}, p = {stats.chi2.sf(lr, 1):.3f}")

        fig, ax = plt.subplots(figsize=(6.2, 4.4), facecolor=SURFACE)
        ax.fill_between(grid, lo, hi, color=LINE, alpha=0.18, lw=0)
        ax.plot(grid, pr, color=LINE, lw=2)
        bx, bp, blo, bhi = binned_rates(feat)
        ax.errorbar(bx, bp, yerr=[bp - blo, bhi - bp], fmt="o", ms=6.5, color=INK2, mfc=SURFACE,
                    mec=INK2, mew=1.5, elinewidth=1, capsize=0, zorder=3)
        ax.axhline(d.yta.mean(), color=INK2, lw=1, ls=(0, (1, 2)))
        ax.set_title(title, fontsize=13, color=INK, pad=10)
        ax.set_ylim(0, 0.3)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Probability of YTA verdict")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s_ in ["top", "right"]:
            ax.spines[s_].set_visible(False)
        for ext in ["png", "pdf"]:
            fig.savefig(OUTDIR / f"{fname}.{ext}", dpi=300, bbox_inches="tight", facecolor=SURFACE,
                        metadata={"CreationDate": None} if ext == "pdf" else None)   # no timestamp: same bytes every run
        plt.close(fig)
        print("saved", f"results/prelim/{fname}.png/.pdf")


def main():
    if not DATA.exists():
        build_features()
    load()
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fit()
    (OUTDIR / "prelim_results.txt").write_text(buf.getvalue())
    print(buf.getvalue() + f"\nwrote {OUTDIR}/")


if __name__ == "__main__":
    main()
