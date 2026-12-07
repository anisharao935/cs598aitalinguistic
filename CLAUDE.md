# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Counterfactual pipeline for a CS 598 project on LLM verdict stability on r/AmItheAsshole posts. It rewrites posts to change one grammatical feature (hedging, self-agency, passive voice, nominalization) while holding facts fixed, then measures how the change shifts P(YTA) from LLM and RoBERTa judges. The repo (and GitHub) covers the pipeline through the verdicts plus the final data in `data/`; the analysis code lives in the git-ignored `local/` folder.

## Commands

Use the project venv (`.venv`); the system `pytest` is a different Python with no spaCy model, so spaCy tests skip silently there.

```bash
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m pytest -q test_pipeline.py                    # all tests
python -m pytest -q test_pipeline.py -k parity -rs      # one test; -rs shows skip reasons
```

There is no build or lint setup. The pipeline is driven by `cli.py` with subcommands `sample`, `rewrite`, `rewrite-batch` (Claude via the Anthropic Batch API, `batch_rewrite.py`), `judge` (see the docstring at the top of `cli.py`). Every stage appends to its output JSONL and skips rows already present, so rerunning after Ctrl-C is safe. Rewrites are also cached in `data/cache/rewrite_cache.sqlite`. `scripts/` holds the exact commands behind the files in `data/`; they `cd` to the repo root.

Layout: committed data is `data/posts`, `data/rewrites`, `data/verdicts` (see README for what each file is). Git-ignored: `data/runs` (per-condition run outputs, batch state), `data/cache`, `data/scratch`, `logs/`, and `local/` (analysis/paper/slides/figures scripts, run monitors, pilots, results). Local scripts are run from the repo root, e.g. `.venv/bin/python local/analysis/paper.py`.

Pilot run (the `rewrite` and `judge` stages call a paid OpenAI-compatible API; `--limit` bounds the spend):

```bash
python cli.py sample --hf MattBoraske/reddit-AITA-submissions-and-comments-multiclass --split test --n-yta 20 --n-nta 20 --out sample.jsonl
python cli.py rewrite --in sample.jsonl --out rewrites.jsonl --model <rewriter> --limit 20 --no-nli
```

Rewriter env vars: `REWRITER_API_KEY` (falls back to `LUMEN_API_KEY`, then `OPENAI_API_KEY`), `REWRITER_BASE_URL`; `claude-*` models use `CLAUDE_KEY` (then `ANTHROPIC_API_KEY`). The rewriter model must not be one of the judges.

## Architecture

Stages flow through JSONL files, one module per stage:

1. `cli.py sample`: cleans text (`clean_text` drops URLs, markdown, and everything after an EDIT/UPDATE marker) and draws a balanced YTA/NTA sample. Verdict defaults to `top_comment_1_classification` (`--label-source majority` is the alternative).
2. `detect.py`: `eligible_sentences(fz, doc, cond)` decides which sentences may legitimately be rewritten for each of 8 conditions (`CONDITIONS`: `dA_down/up`, `pass_agentless`, `active`, `nom_plus/minus`, `hedge_plus/minus`).
3. `rewrite.py` and `prompts.py`: an LLM rewrites only eligible sentences (specs and few-shot examples per condition live in `prompts.SPECS`), and a null rewrite is generated as a control. `splice()` puts rewritten sentences back so all other text stays byte-identical.
4. `qa.py`: per-sentence gates, aggregated to a post-level decision. The syntactic gate requires the target feature to move the right way and off-target features not to move. The null control must not move any feature. The semantic gate checks participants, numbers, negation counts, and length ratio, plus an optional NLI check. NLI direction is per condition (`NLI_DIRECTION`): bidirectional entailment would wrongly reject agent-dropping passives and hedge edits.
5. `verdict.py`: P(YTA) from first-token top-logprobs, renormalized over YTA/NTA with subword handling (`LLMJudge`), or from a fine-tuned RoBERTa checkpoint (`RobertaJudge`).
6. Analysis (`local/analysis/`, not committed): `paper.py` computes per-condition effects for a strong/weak judge pair; `slides.py` and `figures.py` draw from its outputs. README results use stars * p<0.1, ** p<0.05, *** p<0.01.

`features.py` (`Featurizer`) is the shared spaCy-based feature extractor used by detect, qa, and the manipulation check.

## Constraints that are easy to break

- **H (hedging density) and dA (agency asymmetry) must stay identical to the Section 5 definitions** in `prelim.ipynb` cell 13, so the manipulation check and the human baseline share a scale. `test_pipeline.py` contains verbatim copies of the notebook functions (`nb_hedging`, `nb_agency`) and a parity test against `features.py`. If parity fails, fix `features.py`, never the definitions or the test copies. `features.py` deliberately reproduces quirks of the originals (for example, dA ignores `pobj`, and "external entity" includes any noun or pronoun other than it/this/that/what/which).
- Dataset quirks (HF `MattBoraske/reddit-AITA-submissions-and-comments-multiclass`): `submission_text` is entirely lowercase and ends with "aita"; there is no ID column, so `post_id` is parsed from `submission_url` (`post_id_from`). Rewrites handle lowercase posts via `is_lowercase_post`. Counterfactuals run on the held-out **test** split.
