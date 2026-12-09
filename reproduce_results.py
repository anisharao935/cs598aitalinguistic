"""reproduce_results.py -- rebuild the README's pass-rate and effect tables from the committed data.

No API calls, no spaCy, no GPU: it only reads data/rewrites/*.jsonl and data/verdicts/*.jsonl.

    python reproduce_results.py                      # tables for the final (Haiku) rewrites
    python reproduce_results.py --csv out/           # also writes one CSV per table
    python reproduce_results.py --include-deepseek   # adds the earlier DeepSeek rewrites (not in the final report)

Pass rate = share of posts with an eligible sentence (status != no_target) whose rewrite passed QA.
Effect    = mean of (P(YTA | rewrite) - P(YTA | original)) in percentage points, with a 95% t interval
            and a paired t-test p-value (stars: * p<0.1, ** p<0.05, *** p<0.01). There is no null
            rewrite in the production runs, so this is the raw effect of the edit, not a net average treatment effect.
"mini - 4o" is the per-post difference between the two judges' deltas on the same rewrites.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA = Path(__file__).parent / "data"
CONDITIONS = ["hedge_plus", "hedge_minus", "dA_up", "dA_down", "pass_agentless", "active"]

# rewriter -> (rewrite files, {judge: verdict files}). DeepSeek's hedge_plus was judged in an earlier
# run than its other five conditions, hence two verdict files per judge.
RUNS = {
    "DeepSeek": (
        ["rewrites_big.jsonl", "rewrites_new.jsonl"],
        {"gpt-4o": ["verdicts_gpt4o.jsonl", "verdicts_new_gpt4o.jsonl"],
         "gpt-4o-mini": ["verdicts_gpt4omini.jsonl", "verdicts_new_gpt4omini.jsonl"]},
    ),
    "Haiku": (
        ["rewrites_haiku.jsonl"],
        {"gpt-4o": ["verdicts_haiku_gpt4o.jsonl"],
         "gpt-4o-mini": ["verdicts_haiku_gpt4omini.jsonl"]},
    ),
}


def read(folder: str, names: list[str]) -> pd.DataFrame:
    """Concatenate JSONL files from data/<folder>/ into one DataFrame (post_id kept as str)."""
    rows = []
    for n in names:
        with open(DATA / folder / n) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return pd.DataFrame(rows)


def stars(p: float) -> str:
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def summarize(d: np.ndarray) -> str:
    """'+1.2*** [+0.5, +2.0]' for a vector of per-rewrite differences, in percentage points."""
    d = 100 * np.asarray(d, float)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    half = stats.t.ppf(0.975, len(d) - 1) * se
    p = stats.ttest_1samp(d, 0).pvalue
    return f"{m:+.1f}{stars(p)} [{m - half:+.1f}, {m + half:+.1f}]"


def pass_rates(rw: pd.DataFrame) -> pd.Series:
    rw = rw.drop_duplicates(["post_id", "condition"], keep="last")
    el = rw[rw.status != "no_target"]
    return el.groupby("condition").status.apply(lambda s: (s == "pass").mean()).reindex(CONDITIONS)


def effects(rw: pd.DataFrame, verdicts: dict[str, list[str]]) -> pd.DataFrame:
    passing = rw[rw.status == "pass"].drop_duplicates(["post_id", "condition"])[["post_id", "condition"]]
    per_judge = {}
    for judge, files in verdicts.items():
        v = read("verdicts", files).drop_duplicates(["post_id", "condition"])
        v = v[v.judge == judge].merge(passing, on=["post_id", "condition"])  # only rewrites that passed QA
        v["delta"] = v.p_new - v.p_orig
        per_judge[judge] = v.set_index(["post_id", "condition"]).delta
    both = pd.concat(per_judge, axis=1).dropna().reset_index()  # rewrites scored by both judges
    rows = []
    for c in CONDITIONS:
        g = both[both.condition == c]
        rows.append({"condition": c, "n": len(g),
                     "gpt-4o": summarize(g["gpt-4o"]),
                     "gpt-4o-mini": summarize(g["gpt-4o-mini"]),
                     "mini - 4o": summarize(g["gpt-4o-mini"] - g["gpt-4o"])})
    return pd.DataFrame(rows).set_index("condition")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", help="directory to write the tables to as CSV")
    ap.add_argument("--include-deepseek", action="store_true",
                    help="also report the earlier DeepSeek rewrites (not part of the final report)")
    args = ap.parse_args()
    out = Path(args.csv) if args.csv else None
    if out:
        out.mkdir(parents=True, exist_ok=True)

    rates = {}
    for name, (rw_files, verdicts) in RUNS.items():
        if name == "DeepSeek" and not args.include_deepseek:
            continue
        rw = read("rewrites", rw_files)
        rates[name] = pass_rates(rw)
        eff = effects(rw, verdicts)
        print(f"\n== {name} rewrites: change in P(YTA), percentage points (95% CI) ==")
        print(eff.to_string())
        if out:
            eff.to_csv(out / f"effects_{name.lower()}.csv")

    pr = (pd.DataFrame(rates) * 100).round(0).astype(int).astype(str) + "%"
    print("\n== QA pass rate among posts with an eligible sentence ==")
    print(pr.to_string())
    if out:
        pr.to_csv(out / "pass_rates.csv")


if __name__ == "__main__":
    main()
