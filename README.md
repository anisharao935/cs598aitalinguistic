# AITA counterfactual pipeline

Tests whether changing only the **grammar** of an r/AmITheAsshole post (hedging, self-agency, passive voice, nominalization), with the facts held fixed, shifts a judge's P(YTA). Each post gets a treatment rewrite and a matched **null** rewrite; the headline number is the net ATE (treatment shift minus null shift). Rewrites run on the dataset's **test** split only.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('wordnet')"   # optional, better nominalization coverage
python -m pytest -q test_pipeline.py                # expect 18 passed, 0 skipped
```

Always run tests as `python -m pytest` from the venv. A bare `pytest` may be a different Python that lacks the spaCy model, which makes the spaCy tests skip silently.

### API keys

Copy the template and fill in your own keys. `cli.py` loads `.env` automatically (variables already exported in your shell win):

```bash
cp .env.example .env     # then edit .env
```

```
REWRITER_API_KEY=...                                  # your lumen key (LUMEN_API_KEY also works; falls back to OPENAI_API_KEY)
REWRITER_BASE_URL=https://lumen.ncsa.illinois.edu/v1  # OpenAI-compatible endpoint
OPENAI_API_KEY=...                                    # gpt-4o judge
```

The rewriter must **not** be one of the judges (judges are gpt-4o and GLM). The pilot used `deepseek-v4-flash` on lumen; `gemma-4-31b-it` is also available there. `.env` is git-ignored, so never commit keys; each person uses their own.

## Generate rewrites for one perturbation

`*.jsonl` and `*.sqlite` are git-ignored, so generate your own sample first. It is seeded, so `--seed 0` gives the same posts for everyone (40 posts here, 20 YTA / 20 NTA, test split):

```bash
python cli.py sample --hf MattBoraske/reddit-AITA-submissions-and-comments-multiclass \
    --split test --n-yta 20 --n-nta 20 --seed 0 --out sample.jsonl
```

Then rewrite with one or more conditions (a small `--limit` keeps API cost down):

```bash
python cli.py rewrite --in sample.jsonl --out rewrites_hedge.jsonl \
    --model deepseek-v4-flash --conditions hedge_plus,hedge_minus --limit 20 --no-nli
python summarize_rewrites.py rewrites_hedge.jsonl      # pass rates, failure reasons, examples
```

Conditions: `hedge_plus`, `hedge_minus`, `dA_down`, `dA_up`, `pass_agentless`, `active`, `nom_plus`, `nom_minus` (default is `all`). `--no-nli` skips the entailment check, which otherwise downloads a DeBERTa model; drop it for a real run. Every stage appends to its output file and skips work already there, so Ctrl-C and rerunning is safe, and identical LLM calls are cached in `rewrite_cache.sqlite`.

Each row of the output has `status` = `pass` (QA gates met, `new_text` and the changed sentences in `replaced`), `fail` (with `reason`), or `no_target` (no eligible sentence). Look at `replaced` to see the actual before/after sentences.

## Full pipeline

```bash
python cli.py judge --posts sample.jsonl --rewrites rewrites_hedge.jsonl --out verdicts.jsonl \
    --backend openai --model gpt-4o --judge-name gpt-4o
python cli.py judge ... --base-url <glm-endpoint> --api-key-env <GLM_KEY_VAR> --model <glm> --judge-name glm
python cli.py judge ... --backend roberta --ckpt ./roberta-aita --judge-name roberta
python cli.py analyze --verdicts verdicts.jsonl --rewrites rewrites_hedge.jsonl \
    --posts sample.jsonl --community-judge roberta --out-dir results/
```

`judge` only scores rewrites with status `pass`. `analyze` writes raw ATE, net-of-null ATE, the judge-sensitivity regression, and a retention table to `results/`. Use the same `--judge-name` across runs so resumes line up.

## How it works

| Stage | File | What it does |
|---|---|---|
| sample | `cli.py` | Cleans text, balances YTA/NTA; verdict is `top_comment_1_classification` |
| detect | `detect.py` | Which sentences each condition may rewrite |
| rewrite | `rewrite.py`, `prompts.py` | LLM rewrites only those sentences; `splice()` keeps the rest byte-identical |
| QA | `qa.py` | Syntactic gate (target feature moved, nothing else did; null moves nothing) and semantic gate (people, nouns, numbers, negation, length); failures are fed back to the LLM for retries |
| judge | `verdict.py` | P(YTA) from first-token logprobs or a RoBERTa checkpoint |
| analyze | `analysis.py` | ATE, net ATE with bootstrap CIs, regression, retention |

Dataset quirks: `submission_text` is entirely lowercase and ends with "aita", and there is no ID column (the post id is parsed from `submission_url`). Rewrites are lowercased to match.

## Constraints

- **H (hedging density) and dA (agency asymmetry) in `features.py` must stay identical to the Section 5 definitions** (`prelim.ipynb`, cell 13), so the manipulation check and the human baseline share a scale. `test_pipeline.py` has a parity test against verbatim notebook copies. If it fails, fix `features.py`, not the test. `FIX_POBJ` is off for this reason.

## Known issues from the pilot (20 posts, deepseek-v4-flash, NLI off)

| Condition | Treatment pass rate | Null pass rate |
|---|---|---|
| `hedge_plus` | 12/20 | 18/20 |
| `hedge_minus` | 2/20 | 17/20 |

- `hedge_minus` mostly fails because the Section 5 hedge lexicon counts every `would`/`could` (about half of all hits), including non-epistemic uses like "we'd talk often". Sentences become eligible because of them, but the rewriter reasonably leaves them alone. Options: restrict `hedge_minus` eligibility in `detect.py` to clearly epistemic hedges, or accept the low yield. This was not changed.
- A post fails if more than 20% of its target sentences fail QA (`min_sentence_pass_frac`), which is harsh on short posts with only 2-4 targets.
- Only hedging was piloted; the other six conditions have not been run.
- NLI, the RoBERTa judge, and `analyze` have not been exercised end to end.
