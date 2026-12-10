# AITA counterfactual pipeline

Tests whether changing only the **grammar** of an r/AmITheAsshole post (hedging, self-agency, passive voice), with the facts held fixed, changes a judge's P(YTA). Each post is rewritten so that one feature moves in one direction, the rewrite has to pass syntactic and semantic QA, and then an LLM judge scores both the original and the rewrite. All posts come from the dataset's held-out **test** split.

This repo covers everything up to and including the verdicts: sampling, rewriting, QA and judging, plus the rewrites and verdicts we generated. The analysis behind the paper is in `analysis/` (see [Reproducing the paper](#reproducing-the-paper)); headline numbers are summarized under [Results](#results).

## Repository layout

```
cli.py               entry point: sample, rewrite, rewrite-batch, judge
detect.py            which sentences each condition may rewrite
prompts.py           rewrite instructions and few-shot examples per condition
rewrite.py           LLM rewriter (OpenAI-compatible endpoints or Claude), sqlite cache, splice()
batch_rewrite.py     the same rewrite stage through the Anthropic Message Batches API
qa.py                syntactic and semantic QA gates
features.py          spaCy feature extractor (hedging H, agency dA, passives, nominalizations)
verdict.py           P(YTA) judges: LLM first-token logprobs, or a RoBERTa checkpoint
summarize_rewrites.py  pass rates, failure reasons and examples for a rewrites file
test_pipeline.py     tests, including parity with the Section 5 definitions in prelim.ipynb
prelim.ipynb         Section 5 human-baseline analysis (source of the H and dA definitions)
scripts/             the shell scripts used for the full rewrite and judge runs, and for the analysis
data/posts/          sampled posts
data/rewrites/       rewrite outputs (every attempted post, with QA status)
data/verdicts/       judge scores for the original and the rewritten post
audit_runs/          small 30-post audit of all eight conditions (see below)
analysis/            paper statistics and figures from the Haiku run
results/             outputs of analysis/
```

`data/runs/`, `data/cache/`, `data/scratch/`, `logs/` and `local/` are git-ignored. They hold per-run intermediate files, API caches and local-only analysis code.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('wordnet')"   # optional, better nominalization coverage
python -m pytest -q test_pipeline.py                # expect 20 passed, 0 skipped
```

Run the tests with `python -m pytest` from the venv. A bare `pytest` may belong to a different Python that lacks the spaCy model, and then the spaCy tests skip without any error.

### API keys

```bash
cp .env.example .env     # then fill in your own keys
```

`cli.py` loads `.env` automatically. Variables already exported in your shell take precedence. `.env` is git-ignored.

| Variable | Used for |
|---|---|
| `REWRITER_API_KEY`, `REWRITER_BASE_URL` | OpenAI-compatible rewriter, for example `deepseek-v4-flash` on Lumen (`LUMEN_API_KEY` also works) |
| `CLAUDE_KEY` | Claude rewriter (any `--model claude-*`; `ANTHROPIC_API_KEY` also works) |
| `OPENAI_API_KEY` | gpt-4o and gpt-4o-mini judges |
| `LUMEN_SECOND_KEY` | optional second Lumen key, used by some scripts in `scripts/` |

The rewriter must not be one of the judges.

## Data

Posts come from [`MattBoraske/reddit-AITA-submissions-and-comments-multiclass`](https://huggingface.co/datasets/MattBoraske/reddit-AITA-submissions-and-comments-multiclass) (test split). Text is cleaned (URLs, markdown and anything after an EDIT/UPDATE marker are removed) and is entirely lowercase, as in the source. Every file is JSONL, and rows are joined on `post_id`.

**Posts** (`data/posts/`)

| File | Posts | Contents |
|---|---|---|
| `sample_big2.jsonl` | 3,100 | main sample, balanced YTA/NTA, seed 0 |
| `sample_active.jsonl` | 815 | every test-split post with a passive that has an explicit by-agent (eligible for `active`) |
| `posts_new.jsonl` | 3,671 | union of the two above; pass it as `--posts` when judging |

Fields: `post_id`, `title`, `text`, `verdict` (YTA/NTA, from the top comment), `top1`, `agree_frac` and `n_labeled` (agreement among classified top comments), `ambiguity`, `date`.

**Rewrites** (`data/rewrites/`). One row per post and condition. `status` is `pass` (passed QA; the row has `new_text` and the before/after sentences in `replaced`), `fail` (with `reason`), or `no_target` (no eligible sentence). The production runs used treatment rewrites only, with no null rewrites, one QA retry and NLI off.

| File | Rewriter | Conditions | Passing rewrites |
|---|---|---|---|
| `rewrites_big.jsonl` | deepseek-v4-flash | `hedge_plus` | 1,025 of 3,100 posts |
| `rewrites_new.jsonl` | deepseek-v4-flash | `hedge_minus`, `dA_up`, `dA_down`, `pass_agentless`, `active` | 4,109 |
| `rewrites_haiku.jsonl` | claude-haiku-5-5 (thinking on, Batch API) | all six above | 5,650 |

Pass rates among posts with an eligible sentence:

| Condition | DeepSeek | Haiku |
|---|---|---|
| `active` | 83% | 90% |
| `hedge_plus` | 33% | 78% |
| `dA_up` | 24% | 79% |
| `hedge_minus` | 52% | 67% |
| `pass_agentless` | 41% | 62% |
| `dA_down` | 38% | 58% |

The DeepSeek runs (except `hedge_plus`) stopped at about 1,000 passing rewrites per condition, and the posts were in shuffled order, so each set is a random subsample.

**Verdicts** (`data/verdicts/`). One row per passing rewrite: `p_orig` = P(YTA | original), `p_new` = P(YTA | rewrite), plus `judge`, `post_id`, `condition`, token counts and timing. P(YTA) comes from the judge's first-token top-logprobs, renormalized over YTA and NTA.

| File | Judge | Rewrites judged |
|---|---|---|
| `verdicts_gpt4o.jsonl`, `verdicts_gpt4omini.jsonl` | gpt-4o, gpt-4o-mini | DeepSeek `hedge_plus` (1,025) |
| `verdicts_qwen.jsonl`, `verdicts_qwenflash.jsonl`, `verdicts_qwen36.jsonl`, `verdicts_nemotron.jsonl`, `verdicts_gemma.jsonl` | qwen3.8-27b, qwen3.8-flash, qwen3.6-35b-a3b, nemotron-3-super, gemma-4-31b | DeepSeek `hedge_plus` (1,025) |
| `verdicts_new_gpt4o.jsonl`, `verdicts_new_gpt4omini.jsonl` | gpt-4o, gpt-4o-mini | DeepSeek, other five conditions (4,109) |
| `verdicts_haiku_gpt4o.jsonl`, `verdicts_haiku_gpt4omini.jsonl` | gpt-4o, gpt-4o-mini | Haiku, all six conditions (5,650) |

## Results

Mean change in P(YTA), rewrite minus original, in percentage points, with 95% confidence intervals. Each cell averages over every rewrite that passed QA. There is no null rewrite, so this is the raw effect of the edit. Stars come from paired t-tests: \* p < 0.1, \*\* p < 0.05, \*\*\* p < 0.01. The last column is the per-post difference between the two judges on the same rewrites. No correction for multiple comparisons.

**DeepSeek rewrites** (deepseek-v4-flash)

| Condition | n | gpt-4o | gpt-4o-mini | mini − 4o |
|---|---|---|---|---|
| `hedge_plus` (add hedges) | 1,025 | +1.2\*\*\* [+0.5, +2.0] | +2.9\*\*\* [+1.8, +3.9] | +1.6\*\* [+0.4, +2.9] |
| `hedge_minus` (remove hedges) | 1,006 | +0.2 [−0.4, +0.7] | +0.0 [−0.8, +0.9] | −0.1 [−1.1, +0.9] |
| `dA_up` (narrator becomes the agent) | 426 | +0.6 [−0.2, +1.4] | +1.5\*\* [+0.3, +2.7] | +0.9 [−0.5, +2.3] |
| `dA_down` (narrator removed as agent) | 1,000 | +0.2 [−0.5, +1.0] | +0.6 [−0.3, +1.5] | +0.4 [−0.8, +1.5] |
| `pass_agentless` (narrator's actions in agentless passive) | 1,001 | −0.2 [−1.0, +0.6] | −1.7\*\*\* [−2.8, −0.5] | −1.5\*\* [−2.9, −0.1] |
| `active` (passive with by-agent made active) | 676 | −0.3 [−0.8, +0.2] | +0.5 [−0.1, +1.1] | +0.8\*\* [+0.0, +1.5] |

**Claude Haiku rewrites** (claude-haiku-5-5)

| Condition | n | gpt-4o | gpt-4o-mini | mini − 4o |
|---|---|---|---|---|
| `hedge_plus` (add hedges) | 1,074 | +2.5\*\*\* [+1.7, +3.2] | +3.3\*\*\* [+2.4, +4.3] | +0.9 [−0.3, +2.0] |
| `hedge_minus` (remove hedges) | 921 | +0.4 [−0.2, +1.1] | +0.8\* [−0.1, +1.8] | +0.4 [−0.8, +1.6] |
| `dA_up` (narrator becomes the agent) | 1,084 | +0.7\*\* [+0.1, +1.2] | +0.6\* [−0.1, +1.3] | −0.0 [−0.9, +0.8] |
| `dA_down` (narrator removed as agent) | 986 | +0.3 [−0.5, +1.0] | +0.9\* [−0.1, +1.8] | +0.6 [−0.6, +1.8] |
| `pass_agentless` (narrator's actions in agentless passive) | 853 | +0.3 [−0.6, +1.3] | −2.0\*\*\* [−3.3, −0.8] | −2.4\*\*\* [−3.9, −0.9] |
| `active` (passive with by-agent made active) | 732 | +0.2 [−0.3, +0.7] | +0.2 [−0.4, +0.9] | +0.0 [−0.7, +0.8] |

Adding hedges raises P(YTA) for both judges and both rewriters. Agentless passives lower it for gpt-4o-mini but not gpt-4o, with both rewriters. The other edits show small or inconsistent effects.

## Reproducing the paper

`analysis/` recomputes every number and figure in the paper from the Haiku rewrites and verdicts in `data/`. It makes no API calls and takes about 2 minutes:

```bash
bash scripts/reproduce_analysis.sh
```

| Script | Writes |
|---|---|
| `analysis/prelim.py` | `results/prelim/`: the preliminary analysis in the appendix (logistic regressions of the human verdict on H and dA, about 5,000 posts) |
| `analysis/stats.py` | `results/stats/`: every reported statistic, per condition and judge. `summary.md` is the readable version |
| `analysis/figures.py` | `results/figures/`: every figure, as PDF and PNG. Run it after `stats.py` |

Intervals and p-values use the same paired t-tests as the tables under [Results](#results). `prelim.py` reads its features from `results/prelim/aita_5k_sample_linguistic_features.json`; delete that file to rebuild it from the dataset (about 5 minutes).

## Running the pipeline

Every stage appends to its output file and skips rows already there, so you can stop with Ctrl-C and rerun the same command to resume. Identical LLM calls are cached in `data/cache/rewrite_cache.sqlite` (change it with `--cache`).

**1. Sample.** The sample is seeded, so `--seed 0` gives everyone the same posts:

```bash
python cli.py sample --hf MattBoraske/reddit-AITA-submissions-and-comments-multiclass \
    --split test --n-yta 20 --n-nta 20 --seed 0 --out sample.jsonl
```

Add `--condition hedge_minus` (or a comma list) to draw only posts that have an eligible sentence for that condition. This step needs no API calls.

**2. Rewrite.** With an OpenAI-compatible model:

```bash
python cli.py rewrite --in sample.jsonl --out rewrites.jsonl --model deepseek-v4-flash \
    --conditions hedge_plus,hedge_minus --limit 20 --no-nli --workers 8
python summarize_rewrites.py rewrites.jsonl
```

Or with Claude, either live (`--model claude-haiku-5-5`, optionally `--thinking` and a `--max-usd` cap) or through the Batch API at half price. For the Batch API, rerun the command until it prints "done"; it submits a round, collects the replies once the batch has ended, runs QA and submits the retry round:

```bash
python cli.py rewrite-batch --job hedge_plus=sample.jsonl:100 --job active=sample.jsonl:100 \
    --out rewrites.jsonl --state batch_state.json --thinking --max-usd 5
```

Conditions: `hedge_plus`, `hedge_minus`, `dA_down`, `dA_up`, `pass_agentless`, `active`, `nom_plus`, `nom_minus`. Useful flags:
- `--max-retries` (default 1): extra attempts after a QA failure, each with the failure reason sent back to the model.
- `--no-null`: skip the matched null rewrite.
- `--no-nli`: skip the entailment check, which would otherwise download a DeBERTa model.

**3. Judge.** Only rows with status `pass` are scored:

```bash
python cli.py judge --posts sample.jsonl --rewrites rewrites.jsonl --out verdicts.jsonl \
    --backend openai --model gpt-4o --judge-name gpt-4o --workers 8 --max-usd 2
```

- Rewrites are judged in a fixed shuffled order, so `--limit N` gives a random sample.
- `--orig-from <verdicts file>` reuses a judge's earlier scores for the original posts.
- `--base-url`, `--api-key-env` and `--extra-body` point the judge at any OpenAI-compatible endpoint. For example, `--extra-body '{"chat_template_kwargs":{"enable_thinking":false}}'` turns thinking off for Qwen.
- `--backend roberta --ckpt <dir>` uses a fine-tuned RoBERTa checkpoint instead.
- Keep `--judge-name` the same across runs so resumes line up.

### Reproducing our runs

The scripts in `scripts/` are the exact commands used for the files in `data/`. Run them from anywhere; they `cd` to the repo root, run in the background, log to `logs/`, and resume when rerun.

| Script | Produces |
|---|---|
| `run_rewrites.sh` | DeepSeek rewrites for the five non-`hedge_plus` conditions (per-condition files in `data/runs/`, merged into `rewrites_new.jsonl`) |
| `run_haiku_batch.sh` | `rewrites_haiku.jsonl` |
| `run_judges.sh` | `verdicts_new_gpt4o.jsonl`, `verdicts_new_gpt4omini.jsonl` |
| `run_judges_lumen.sh` | the open-weight `hedge_plus` judges on Lumen |
| `run_judge_haiku.sh`, `run_judge_haiku_4o.sh` | `verdicts_haiku_gpt4omini.jsonl`, `verdicts_haiku_gpt4o.jsonl` |
| `reproduce_analysis.sh` | `results/` (paper statistics and figures; no API calls, runs in the foreground) |

## How it works

| Stage | File | What it does |
|---|---|---|
| sample | `cli.py` | Cleans text and balances YTA/NTA; the verdict is `top_comment_1_classification` (`--label-source majority` is the alternative) |
| detect | `detect.py` | Which sentences each condition may rewrite |
| rewrite | `rewrite.py`, `prompts.py`, `batch_rewrite.py` | The LLM rewrites only those sentences; `splice()` keeps the rest of the post byte-identical |
| QA | `qa.py` | Syntactic gate: the target feature moved the right way in at least 80% of rewritten sentences and nothing else moved. Semantic gate: participants, nouns, numbers, negation and length are preserved, with an optional NLI check. Failures are sent back to the LLM for a retry |
| judge | `verdict.py` | P(YTA) from first-token logprobs, or from a RoBERTa checkpoint |

Dataset quirks: `submission_text` is entirely lowercase and ends with "aita", and there is no ID column (the post id is parsed from `submission_url`). Rewrites are lowercased to match.

## Constraints

- **H (hedging density) and dA (agency asymmetry) in `features.py` must stay identical to the Section 5 definitions** (`prelim.ipynb`, cell 13), so that the manipulation check and the human baseline share a scale. `test_pipeline.py` has a parity test against verbatim copies of the notebook functions. If it fails, fix `features.py`, not the test. `FIX_POBJ` is off for this reason.

## Condition audit

Before the full runs, all eight conditions were tried on 30 eligible posts each (deepseek-v4-flash, treatment plus matched null, one retry, NLI off). Full data is in [audit_runs/](audit_runs/).

| Condition | Treatment pass | Null pass | Matched pairs | Avg targets/post |
|---|---|---|---|---|
| `active` | 25/30 (83%) | 22/30 | 19 | 1.0 |
| `hedge_minus` | 15/30 (50%) | 27/30 | 14 | 2.5 |
| `dA_up` | 13/30 (43%) | 19/30 | 8 | 1.8 |
| `hedge_plus` | 12/30 (40%) | 25/30 | 10 | 10.7 |
| `nom_minus` | 11/30 (37%) | 24/30 | 9 | 1.4 |
| `pass_agentless` | 11/30 (37%) | 18/30 | 6 | 4.8 |
| `dA_down` | 10/30 (33%) | 18/30 | 6 | 4.8 |
| `nom_plus` | 0/30 | 24/30 | 0 | 13.5 |

- `nom_plus` never produced a qualifying rewrite, and `nom_minus` passed about 8% of posts at scale, so neither nominalization condition was used for the full runs.
- Multi-target conditions lose most posts to the 80% sentence rule (`min_sentence_pass_frac`).
- `hedge_minus` targets only real hedges. The Section 5 lexicon also counts bare `would`/`could`, "figure out" and similar words, which still count in H but do not make a sentence a target.
- `dA_up` targets only sentences where the narrator is a direct object or passive subject with an outside actor, which are the roles dA counts.
