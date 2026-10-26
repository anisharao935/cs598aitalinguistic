"""summarize_rewrites.py -- pass rates, failure reasons and example rewrites from a rewrites.jsonl.

  python summarize_rewrites.py rewrites_hedge.jsonl [--examples 5]
"""
import argparse
import collections
import json
import re


def main():
    """Print status counts per condition/kind, top failure reasons, and a few passing examples."""
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--examples", type=int, default=5, help="passing treatment rewrites to show")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.path, encoding="utf-8") if l.strip()]

    counts = collections.defaultdict(collections.Counter)
    reasons = collections.defaultdict(collections.Counter)
    for r in rows:
        key = (r["condition"], r["kind"])
        counts[key][r["status"]] += 1
        if r["status"] == "fail":
            for part in r["reason"].split(" | "):
                msg = re.sub(r"^sentence \d+: ", "", part)
                reasons[key][re.sub(r"\[.*?\]", "[..]", msg)[:90]] += 1

    print("== status per condition x kind ==")
    for key, c in sorted(counts.items()):
        eligible = c["pass"] + c["fail"]
        rate = f"{c['pass'] / eligible:.0%}" if eligible else "n/a"
        print(f"{key[0]:15s} {key[1]:10s} pass={c['pass']:3d} fail={c['fail']:3d} "
              f"no_target={c['no_target']:3d}  pass/eligible={rate}")

    print("\n== top failure reasons ==")
    for key, c in sorted(reasons.items()):
        print(f"{key[0]} / {key[1]}")
        for msg, n in c.most_common(3):
            print(f"   {n:3d}  {msg}")

    print("\n== example passing treatment rewrites ==")
    shown = 0
    for r in rows:
        if r["status"] == "pass" and r["kind"] == "treatment" and shown < a.examples:
            old, new = next(iter(r["replaced"].values()))
            print(f"[{r['condition']}] post {r['post_id']}\n  - {old}\n  + {new}")
            shown += 1


if __name__ == "__main__":
    main()
