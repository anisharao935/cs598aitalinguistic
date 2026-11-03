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

To only draw posts that have something to rewrite for a condition, add `--condition` (comma list means eligible for all of them). It keeps drawing from the seeded shuffle until `--n-yta`/`--n-nta` posts qualify, testing at most `--pool` per class (eligibility is deterministic and needs no API calls):

```bash
python cli.py sample --hf MattBoraske/reddit-AITA-submissions-and-comments-multiclass \
    --split test --n-yta 15 --n-nta 15 --condition hedge_minus --seed 0 --out sample_hedge_minus.jsonl
```

Then rewrite with one or more conditions (a small `--limit` keeps API cost down):

```bash
python cli.py rewrite --in sample.jsonl --out rewrites_hedge.jsonl \
    --model deepseek-v4-flash --conditions hedge_plus,hedge_minus --limit 20 --no-nli
python summarize_rewrites.py rewrites_hedge.jsonl      # pass rates, failure reasons, examples
```

Conditions: `hedge_plus`, `hedge_minus`, `dA_down`, `dA_up`, `pass_agentless`, `active`, `nom_plus`, `nom_minus` (default is `all`). `--no-nli` skips the entailment check, which otherwise downloads a DeBERTa model; drop it for a real run. Every stage appends to its output file and skips work already there, so Ctrl-C and rerunning is safe, and identical LLM calls are cached in `rewrite_cache.sqlite`.

**Retries:** when a rewrite fails QA, the failure reason is sent back to the LLM for another attempt. `--max-retries` (default 1) sets the extra attempts; `0` means a single attempt. Retries cost real tokens but also rescue many rewrites: in the hedging pilot most passing null rewrites needed a retry, while most `hedge_minus` treatment attempts burned every retry and still failed.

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

## Which conditions work? (audit results)

Deepseek-v4-flash, 30 eligible posts per condition, treatment + matched null, no sentence cap, 1 retry, NLI off. Full data in [audit_runs/](audit_runs/) (`summary.csv`, samples, and every rewrite).

| Condition | Treatment pass | Null pass | Matched pairs | Avg targets/post |
|---|---|---|---|---|
| **`active`** | **25/30 (83%)** | 22/30 | **19** | 1.0 |
| `hedge_minus` | 15/30 (50%) | 27/30 | 14 | 2.5 |
| `dA_up` | 13/30 (43%) | 19/30 | 8 | 1.8 |
| `hedge_plus` | 12/30 (40%) | 25/30 | 10 | 10.7 |
| `nom_minus` | 11/30 (37%) | 24/30 | 9 | 1.4 |
| `pass_agentless` | 11/30 (37%) | 18/30 | 6 | 4.8 |
| `dA_down` | 10/30 (33%) | 18/30 | 6 | 4.8 |
| `nom_plus` | 0/30 | 24/30 | 0 | 13.5 |

- Only **`active`** clears 60%, but it targets about one sentence per post (passives with an explicit by-agent are rare), so its manipulation is small. `hedge_minus` is next best. `nom_plus` does not work (eligibility is any finite clause, so 13.5 targets/post, and the rewriter rarely produces a qualifying noun).
- Multi-target conditions (`hedge_plus`, `dA_down`, `pass_agentless`, `nom_plus`) lose most posts to the 80% rule (`min_sentence_pass_frac`): at the sentence level `dA_down` passes about 70%, but a post needs 80% of its target sentences to pass. Counting only the sentences that passed would raise yields but changes the dose per post.
- Null controls pass 60-90%, so matched pairs are limited by the treatments.
- n=30 per condition is small (15/30 is roughly 33-67% with 95% confidence), each condition was run once, and passing rewrites were not checked for naturalness (NLI off; some `dA_down` passives are stilted).

### Design notes behind these numbers

- **Eligibility** (`detect.py`): `hedge_minus` only targets real hedges. The Section 5 lexicon over-fires on bare `would`/`could`, "figure out", "some sort of", "a little more", and other people's "think"; those still count in H but do not make a sentence a target. `dA_up` only targets sentences where the narrator is a direct object or passive subject with an outside actor, the roles dA counts (reflexives and prepositional objects such as "to me" are ignored by dA).
- **`dA_up` and "i heard from X"**: the dA gate is the plain Section 5 shift, so rewrites like "i heard from her that..." (narrator becomes the subject) pass. We chose not to hardcode a verb list; whether to keep `dA_up` at all is still open.
- **Retries** (`--max-retries`, default 1) rescue many rewrites, especially nulls, but cost tokens; hopeless sentences (such as non-epistemic hedges) burn every retry.
- **Not run end to end yet:** NLI, the RoBERTa judge, `judge`, and `analyze`.
