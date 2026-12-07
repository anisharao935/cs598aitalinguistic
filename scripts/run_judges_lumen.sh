#!/bin/zsh
# Open-weight judges on Lumen for the DeepSeek hedge_plus rewrites (data/rewrites/rewrites_big.jsonl): qwen3.8-flash,
# qwen3.6-35b-a3b, nemotron-3-super and gemma-4-31b, thinking off. qwen3.8-27b was run the same way earlier.
# Each run skips pairs already in its verdicts file, so rerunning resumes. Stop with: pkill -f "cli.py judge"
cd "$(dirname "$0")/.."
mkdir -p logs
BASE="$(grep '^REWRITER_BASE_URL' .env | cut -d= -f2- | tr -d '"')"
EB='{"chat_template_kwargs":{"enable_thinking":false}}'
for spec in "qwen3.8-flash:verdicts_qwenflash.jsonl:0.143:0.453:4:REWRITER_API_KEY" \
            "qwen3.6-35b-a3b:verdicts_qwen36.jsonl:0.185:1.138:6:REWRITER_API_KEY" \
            "nemotron-3-super-120b-a12b:verdicts_nemotron.jsonl:0.169:0.759:4:LUMEN_SECOND_KEY" \
            "gemma-4-31b-it:verdicts_gemma.jsonl:0.168:0.436:4:LUMEN_SECOND_KEY"; do
  IFS=: read m out pin pout w key <<< "$spec"
  nohup .venv/bin/python cli.py judge --posts data/posts/sample_big2.jsonl --rewrites data/rewrites/rewrites_big.jsonl \
    --out data/verdicts/$out --backend openai --model $m --judge-name $m --base-url "$BASE" --api-key-env $key \
    --extra-body "$EB" --price-in $pin --price-out $pout --workers $w --max-usd 1 >> logs/judge_${out%.jsonl}.log 2>&1 &
done
echo "started; logs in logs/judge_verdicts_<judge>.log"
