#!/bin/zsh
# Judge the DeepSeek rewrites of the five non-hedge_plus conditions (data/rewrites/rewrites_new.jsonl) with gpt-4o
# and gpt-4o-mini, the same way hedge_plus was judged. Rerunning resumes (pairs already in the verdicts file are
# skipped). Stop with: pkill -f "cli.py judge"
cd "$(dirname "$0")/.."
mkdir -p logs
for spec in "gpt-4o:verdicts_new_gpt4o.jsonl:2.5:10:12" \
            "gpt-4o-mini:verdicts_new_gpt4omini.jsonl:0.15:0.6:1"; do
  IFS=: read m out pin pout cap <<< "$spec"
  nohup .venv/bin/python cli.py judge --posts data/posts/posts_new.jsonl --rewrites data/rewrites/rewrites_new.jsonl \
    --out data/verdicts/$out --backend openai --model $m --judge-name $m --price-in $pin --price-out $pout \
    --workers 8 --max-usd $cap >> logs/judge_${out%.jsonl}.log 2>&1 &
done
echo "started; logs in logs/judge_verdicts_new_*.log"
