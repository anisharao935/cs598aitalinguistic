#!/bin/zsh
# DeepSeek rewrites (deepseek-v4-flash on Lumen) for the five non-hedge_plus conditions, run in parallel. One QA
# retry, no null, no NLI. Each run stops once it has CAP valid rewrites; posts are in shuffled order, so that is a
# random subsample. nom_minus was dropped (about 8% of posts pass, too few pairs to analyse).
# Per-condition outputs go to data/runs/; data/rewrites/rewrites_new.jsonl is these merged (without nom_minus).
#   scripts/run_rewrites.sh           start every run still under the cap (rerunning resumes)
#   scripts/run_rewrites.sh dA_down   start just those
#   scripts/run_rewrites.sh --watch   stop each run when it reaches the cap (leave running in the background)
# Stop all with: pkill -f "cli.py rewrite"
cd "$(dirname "$0")/.."
mkdir -p data/runs data/cache logs
CAP=1000
typeset -A POSTS
for c in hedge_minus dA_up dA_down pass_agentless; do POSTS[$c]=data/posts/sample_big2.jsonl; done
POSTS[active]=data/posts/sample_active.jsonl   # passives with a by-agent are rare, so this uses every eligible test-split post
# Which .env variable holds each run's Lumen key (Lumen's limit turned out to be shared, so this barely matters).
typeset -A KEYVAR
for c in hedge_minus active; do KEYVAR[$c]=REWRITER_API_KEY; done
for c in dA_down pass_agentless dA_up; do KEYVAR[$c]=LUMEN_SECOND_KEY; done
envval() { grep "^$1=" .env | cut -d= -f2- | tr -d '"' }
valid() { local n=$(grep -c '"status": "pass"' data/runs/rewrites_$1.jsonl 2>/dev/null); echo ${n:-0} }

if [[ "$1" == "--watch" ]]; then
  while pgrep -f "cli.py rewrite" > /dev/null; do
    for c in ${(k)POSTS}; do
      if (( $(valid $c) >= CAP )) && pgrep -f "cli.py rewrite.*--conditions $c " > /dev/null; then
        pkill -TERM -f "cli.py rewrite.*--conditions $c "
        echo "$(date +%H:%M:%S) $c reached $(valid $c) valid rewrites; stopped"
      fi
    done
    sleep 15
  done
  echo "$(date +%H:%M:%S) no rewrite runs left"
  exit 0
fi

only=(${@:-${(k)POSTS}})
started=()
for c in $only; do
  if (( $(valid $c) >= CAP )); then echo "$c already has $(valid $c) valid rewrites; not started"; continue; fi
  REWRITER_API_KEY="$(envval ${KEYVAR[$c]})" nohup .venv/bin/python cli.py rewrite --in ${POSTS[$c]} \
    --out data/runs/rewrites_$c.jsonl --model deepseek-v4-flash --conditions $c --max-retries 1 --no-null --no-nli \
    --workers 8 --cache data/cache/rewrite_cache_$c.sqlite >> logs/rewrite_$c.log 2>&1 &
  started+=$c
done
echo "started ${#started} rewrite run(s): $started; logs in logs/rewrite_<condition>.log"
