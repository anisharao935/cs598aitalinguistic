#!/bin/zsh
# Claude Haiku 5.5 (thinking on) rewrite of all six conditions through the Anthropic Batch API.
# Rerun until it prints "done": each run checks the batch, and once it has ended collects the replies,
# runs QA, writes rows to data/rewrites/rewrites_haiku.jsonl and submits the retry round. Safe to run any time;
# the laptop can be offline while a batch is processing. Spend is capped at $7 (estimate checked before each round).
cd "$(dirname "$0")/.."
P=data/posts
.venv/bin/python cli.py rewrite-batch \
  --job hedge_plus=$P/sample_big2.jsonl:1375 --job hedge_minus=$P/sample_big2.jsonl:1375 \
  --job dA_up=$P/sample_big2.jsonl:1375 --job dA_down=$P/sample_big2.jsonl:1700 \
  --job pass_agentless=$P/sample_big2.jsonl:1375 --job active=$P/sample_active.jsonl:815 \
  --out data/rewrites/rewrites_haiku.jsonl --state data/runs/haiku_batch_state.json --thinking \
  --cache data/cache/rewrite_cache_haiku.sqlite --max-usd 7
