#!/bin/zsh
# gpt-4o on all Haiku rewrites (first half run 2026-12-05 with --limit 2825; this finishes the rest). Original-post
# scores are reused from the earlier gpt-4o runs (--orig-from); only the ~300 posts never scored get a new call.
# Rerunning resumes. Stop with: pkill -f "cli.py judge"
cd "$(dirname "$0")/.."
mkdir -p logs
V=data/verdicts
nohup .venv/bin/python cli.py judge --posts data/posts/posts_new.jsonl --rewrites data/rewrites/rewrites_haiku.jsonl \
  --out $V/verdicts_haiku_gpt4o.jsonl --backend openai --model gpt-4o --judge-name gpt-4o \
  --orig-from $V/verdicts_gpt4o.jsonl --orig-from $V/verdicts_new_gpt4o.jsonl \
  --price-in 2.5 --price-out 10 --workers 8 --max-usd 4.5 >> logs/judge_verdicts_haiku_gpt4o.log 2>&1 &
echo "started; log in logs/judge_verdicts_haiku_gpt4o.log"
