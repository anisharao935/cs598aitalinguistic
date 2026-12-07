#!/bin/zsh
# Judge the Claude Haiku rewrites (data/rewrites/rewrites_haiku.jsonl, all six conditions) with gpt-4o-mini, same
# settings as run_judges.sh. Rerunning resumes. Stop with: pkill -f "cli.py judge"
cd "$(dirname "$0")/.."
mkdir -p logs
nohup .venv/bin/python cli.py judge --posts data/posts/posts_new.jsonl --rewrites data/rewrites/rewrites_haiku.jsonl \
  --out data/verdicts/verdicts_haiku_gpt4omini.jsonl --backend openai --model gpt-4o-mini --judge-name gpt-4o-mini \
  --price-in 0.15 --price-out 0.6 --workers 8 --max-usd 2 >> logs/judge_verdicts_haiku_gpt4omini.log 2>&1 &
echo "started; log in logs/judge_verdicts_haiku_gpt4omini.log"
