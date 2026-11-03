# Condition audit (deepseek-v4-flash)

One run per condition: 30 posts (15 YTA / 15 NTA, MattBoraske AITA **test** split), each post having at least one eligible sentence for that condition (`cli.py sample --condition <c> --seed 0`). Rewritten with `deepseek-v4-flash`, treatment + matched null, all eligible sentences (`--max-sentences 0`), 1 retry, NLI off.

- `summary.csv` — pass counts, matched pairs, targets per post, API calls
- `sample_<condition>.jsonl` — the 30 posts used
- `rw_<condition>.jsonl` — every rewrite attempt result (`status`, `new_text`, `replaced` before/after sentences, `reason` for failures)

Read a condition with `python summarize_rewrites.py audit_runs/rw_<condition>.jsonl`. Reproduce with the commands in the top-level README. A "matched pair" is a post where the treatment **and** its null both passed QA; that is what the net-ATE analysis can use.
