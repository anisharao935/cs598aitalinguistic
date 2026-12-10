# Code and data guide

This guide explains what every file in the repository does and how to rerun the code to recreate our results. The [README](README.md) covers the same ground in more compact form for people working on the project.

## 1. What the project does

We ask whether changing only the **grammar** of an r/AmItheAsshole post, with the facts held fixed, changes how an LLM judges the poster. We change three grammatical features: hedging, the narrator's agency and passive voice. Each edit direction is one condition, which gives six conditions:

| Condition | The edit |
|---|---|
| `hedge_plus` | add hedges ("he was rude" becomes "it seemed like he was rude") |
| `hedge_minus` | remove hedges |
| `dA_up` | make the narrator more of an agent in the sentence |
| `dA_down` | make the narrator less of an agent |
| `pass_agentless` | turn the narrator's actions into passives that name no actor ("I broke the window" becomes "the window was broken") |
| `active` | turn a passive that names its actor into an active sentence ("the window was broken by my brother" becomes "my brother broke the window") |

The code also implements two nominalization conditions (`nom_plus`, `nom_minus`). We tried them in a pilot and dropped them from the study (see section 6).

The pipeline has five steps:

1. **Sample.** We draw a balanced set of YTA and NTA posts from the dataset's held-out test split.
2. **Detect.** We find the sentences where a given edit is possible. For example, `hedge_plus` needs a sentence with an assertion that can be softened, and `active` needs a passive that names who did the action.
3. **Rewrite.** An LLM (Claude Haiku 5.5, `claude-haiku-5-5`) rewrites only those sentences. We copy the rest of the post unchanged, character for character, so the only difference between the original and the rewrite is the targeted sentences.
4. **QA.** We exclude a rewrite if either of these is true:
   - the target feature did not move in the intended direction, or another grammatical feature moved as well;
   - a fact changed: the rewrite adds or drops a person, noun, number or negation, or its length differs too much from the original.
5. **Judge.** Two LLM judges, gpt-4o and gpt-4o-mini, each give a P(YTA) for the original post and for every rewrite that passed QA. The effect of an edit is the mean change in P(YTA).

Terms used throughout:

| Term | Meaning |
|---|---|
| **H** | hedging density: hedges per 100 words |
| **dA** | agency asymmetry: the narrator's share of actor roles minus other people's share. Higher means the narrator is portrayed as acting more |
| Target feature | the feature a condition changes: hedge count for the hedge conditions, narrator-as-actor roles for the dA conditions, passives for `pass_agentless` and `active` |
| Eligible sentence | a sentence the condition can be applied to, chosen by `detect.py` before any LLM call |
| P(YTA) | the judge's probability of "YTA", renormalized over YTA and NTA |

## 2. Quick start: reproduce the tables with no API keys

The committed data in `data/` is enough to recompute every number in the README's results tables. This takes under a minute and calls no API.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m pytest -q test_pipeline.py     # 20 tests, about 10 s; checks the feature code and QA gates
python reproduce_results.py              # pass rates and effect tables for the Haiku rewrites
python reproduce_results.py --csv out/   # same, also saved as CSV
```

`reproduce_results.py` prints:
- the QA pass rate per condition for the final rewriter (Claude Haiku);
- the average effect of each condition on each judge: the mean change in P(YTA) from original to rewrite, in percentage points, with a 95% confidence interval. Stars show how unlikely the change is to be chance (paired t-test: \* p<0.1, \*\* p<0.05, \*\*\* p<0.01);
- how much the two judges disagree: for each rewrite, gpt-4o-mini's change in P(YTA) minus gpt-4o's change. The table reports the mean of this difference per condition (column `mini - 4o`), with the same interval and stars.

The Haiku output matches the README's Haiku table row for row.

To recompute every number and figure in the paper, run the analysis scripts:

```bash
bash scripts/reproduce_analysis.sh       # writes results/prelim/, results/stats/ and results/figures/
```

## 3. File-by-file guide

### Pipeline code

Files are listed in the order a post passes through them, starting with `features.py`, which detection and QA both use.

#### `features.py`

This file computes the linguistic measurements used by detection and QA.

- `Featurizer.hedge_hits(doc)` finds hedges: epistemic verbs ("think", "guess", "seem"), modals ("might", "could", "would"), adverbs ("maybe", "probably"), nouns ("feeling", "impression") and multi-word phrases ("kind of", "a bit", "to be honest"). `hedging_density` is the count of hedges per 100 words, which is **H**.
- `Featurizer.agency_counts(doc)` counts how often the narrator ("I", "me", "my") and other people appear as the actor, meaning the subject of a verb ("I yelled"). It also counts how often each appears as the one acted upon, meaning the object of a verb or the subject of a passive ("he hit me").
- `delta_a` turns the counts from `agency_counts` into **dA**: the narrator's share of actor roles minus other people's share. A positive dA means the narrator is portrayed as acting more than the people around them.
- `voice_counts` counts passive subjects and explicit "by ..." agents. `n_nominalizations` counts nouns derived from verbs ("decision", "argument"), using suffix rules, a word list and, if installed, WordNet.
- `participants`, `content_nouns`, `numbers` and `n_negations` have nothing to do with H or dA. They record the facts a rewrite must not change: who is involved, which things are mentioned, the numbers, and how many negations there are. QA computes them for the sentence before and after the rewrite and compares the two.
- `profile(doc)` returns all of these in one dictionary, so QA only has to compare the profile of the original sentence with the profile of the rewritten one.

<!-- We wrote `features.py` so that H and dA come out exactly as they do in `prelim.ipynb`, where we first measured them on real posts. That includes the notebook's quirks. For example, the notebook does not count objects of prepositions, so "he yelled at me" does not count as the narrator being acted upon. We keep these quirks so that H and dA for a rewrite are on the same scale as the human-written posts in the notebook, and the two can be compared directly. `test_pipeline.py` checks that the two versions agree. -->

#### `detect.py`

A condition can only be applied to some sentences. For example, hedges can only be removed from a sentence that contains one, and a passive can only be made active if it names an agent. `detect.py` selects these sentences with fixed rules, before any LLM is called.

- `eligible_sentences(fz, doc, cond)` is the entry point. It returns the positions of sentences between 4 and 45 words that satisfy the rule for `cond`.
- `_self_agent_transitive` (the pattern `I <verb> <object>`) is the rule for `dA_down` and `pass_agentless`.
- `_self_patient` is the rule for `dA_up`. The narrator must be the direct object, or the subject of a passive with an agent, because those are the only roles dA counts.
- `_passive_with_agent` is the rule for `active`. It requires a passive sentence that includes a "by ..." phrase ("the window was broken by my brother"). 
- `_hedge_plus` is the rule for `hedge_plus`. It requires a complete clause that has no hedge yet.
- `_hedge_minus` is the rule for `hedge_minus`. It requires a hedge that `_removable_hedge` accepts.
- `_removable_hedge` is a filter that `_hedge_minus` uses. The hedge word list also matches phrases that are not really hedges ("figure out", "a little more money"). They still count toward H, so the measurement matches the notebook. But if a sentence's only matches are phrases like these, there is nothing to remove, and asking the LLM to remove a hedge would waste a call and likely fail QA. `_removable_hedge` skips those sentences.

#### `prompts.py`

- `SPECS` provides the instructions for each condition. Each entry explains the edit in plain English and gives two example sentences, each shown before and after the edit. It also demonstrates a `null` entry, a control that rephrases with synonyms while keeping grammar fixed.
- `build_messages(cond, post_text, targets, feedback, lowercase)` builds the chat. The system message asks the model to be a copy-editor who changes only one grammatical feature. The user message contains the definition, the examples, six nonnegotiable constraints (keep people, numbers, events, negation and emotional words, and change nothing else), the whole post as context only, and the numbered target sentences. The model must reply with JSON, one entry per sentence id.
- When `feedback` is given, the previous QA failure is appended ("your previous attempt failed validation: ..."). When `lowercase` is true, the examples are lowercased and a constraint is added, because the dataset is entirely lowercase.

#### `rewrite.py`

- `Rewriter` wraps the API client. Models named `claude-*` go through the Anthropic API with a JSON schema for the reply and optional adaptive thinking. Other models go through any OpenAI-compatible endpoint. `_call` saves every reply in a local sqlite file, so rerunning never pays twice for the same prompt. If a request fails for a temporary reason, such as a rate limit or a network hiccup, `_call` waits and tries again, waiting longer after each failure. It stops with `BudgetExceeded` once spending reaches the `--max-usd` cap.
- `parse_rewrites(raw, targets)` checks the reply is a valid JSON, contains exactly the requested sentence ids, and has no empty text. A reply violating any of these checks counts as a failed attempt.
- `splice(doc, replacements)` rebuilds the post. It swaps in the rewritten sentences and keeps every other character, including paragraph breaks and trailing whitespace, identical to the original. As a result, only the targeted sentences differ between original and rewrite.
- `is_lowercase_post` detects lowercase posts, so that rewrites can be lowercased too and capitalization does not confound the result.

#### `qa.py`

QA first checks each rewritten sentence by itself (`check_sentence`), then combines the results for the whole post (`qa_post`). A post passes only if it passes the syntactic gate, the semantic gate and the post-length check.

##### Syntactic gate

Checks that the target feature changed in the intended direction and that no unrelated feature changed.

- `_moved` tests the target feature for each condition:
  - `dA_down` and `dA_up` need fewer and more narrator-as-actor roles, respectively.
  - `hedge_plus` and `hedge_minus` need more and fewer hedges, respectively.
  - `pass_agentless` needs more passives and no "by" agent.
  - `active` needs fewer passives and fewer "by" agents.
- `_off_target_ok` checks that unrelated features stayed the same. Hedge edits must not change the passive, "by" agent or nominalization counts. All other edits must not change the hedge count.
- At the post level, at least 80% of the rewritten sentences must pass this gate (`QAConfig.min_sentence_pass_frac`).

##### Semantic gate

Checks that the facts of each sentence are unchanged. Every rewritten sentence must pass; a single failure fails the post.

- Same people: proper nouns and person words such as "mom" or "boss" (`participants`).
- Same nouns, ignoring nouns derived from verbs and hedge nouns (`content_nouns`).
- Same numbers (`numbers`).
- Same number of negations (`n_negations`).
- Sentence length between 0.5 and 2 times the original.

##### Post length

The whole post must stay between 0.8 and 1.25 times its original length (`QAConfig.post_len_ratio`).

##### NLI check (optional)

`NLIChecker` asks an entailment model whether the rewrite still follows from the original. The direction depends on the condition (`NLI_DIRECTION`): a rewrite that drops the agent may say less than the original, and a hedge removal may say more. The final Haiku run turned this check off.

##### Outputs

- `QAResult.reason` is appended to every failure message. This is the text sent back to the LLM on the retry.
- `qa_post` also stores the change between the original and rewritten post in H, dA, passive count, nominalization count and the narrator's and others' actor counts (`realized_delta`), for later analysis if needed. 

#### `cli.py`

`cli.py` ties the stages together. Run `python cli.py <command> --help` for every flag.

- **`sample`** (`cmd_sample`) cleans the posts and keeps only YTA or NTA verdicts within the word limits. `clean_text` removes URLs, markdown and everything after an EDIT/UPDATE marker. `post_id_from` extracts the post id from the Reddit URL, since the dataset has no id column. The verdict comes from the top comment by default (`consensus`). A seeded shuffle then draws a balanced sample. With `--condition`, `pick_eligible` keeps only posts that have at least one eligible sentence.
- **`rewrite`** (`cmd_rewrite`) is the main loop. For every post, condition and kind (`treatment`, or a `null` control unless `--no-null` is given), it calls `detect.eligible_sentences` to pick sentences, `prompts.build_messages` to build the prompt, `Rewriter` to get the rewrites, `rewrite.splice` to rebuild the post, and `qa.qa_post` to check it. If QA fails, the failure reason is sent back to the LLM, up to `--max-retries` times. Each outcome is appended to the output file as `pass`, `fail` or `no_target`, and finished rows are skipped on a rerun. Rows are processed by `--workers` threads at once. spaCy and QA are CPU-bound and not assumed to be thread-safe, so they run under a lock while the LLM calls overlap.
- **`rewrite-batch`** runs `batch_rewrite.py` (below).
- **`judge`** (`cmd_judge`) asks one judge from `verdict.py` for P(YTA) on each passing rewrite and its original post, and appends rows to the verdicts file. `judge_todo` puts the rewrites in a fixed shuffled order (seed 0), so `--limit N` gives a random sample and a resumed run sees the same order. Each original post is scored once per judge and reused (`--orig-from` also reuses scores from earlier files). The run stops on its own if spend passes `--max-usd`. If the API call fails for a post (a "pair" is one original post and one rewrite), nothing is saved for it. The next run therefore sees it as unfinished and tries it again.

#### `batch_rewrite.py`

This is how the final Haiku rewrites were made. It runs the same detection, prompts and QA as `cli.py rewrite`, with these differences: treatment only (no null control), NLI off, and exactly one retry round. The rewrite requests are sent to Anthropic's Message Batches API, which costs half as much and runs on Anthropic's servers, so the laptop can be offline.

You run one command repeatedly, and each run does the next step, recorded in a state file:

1. With no state file, it picks the posts, writes `no_target` rows, and submits round 1 (`_submit`, which checks a cost estimate against `--max-usd` first).
2. While a batch is running, it prints the status and exits.
3. Once a batch has ended, `_collect` stores the replies in the cache, `run` splices and QA-checks each one, and posts that failed are submitted as round 2 with the failure reason attached.
4. After round 2, remaining failures are written as `fail` rows and it prints "done".

#### `verdict.py`

- `LLMJudge.p_yta(text)` shows the judge the post and asks for exactly one label, YTA or NTA, at temperature 0 and with at most two output tokens. Instead of reading the label, it reads the model's top 20 candidate first tokens with their log-probabilities. P(YTA) is the probability on YTA divided by the probability on YTA plus NTA. This gives a continuous score, so it can register small shifts that a yes/no answer would hide.
- `yta_prob_from_top_logprobs` does the conversion. A tokenizer may split "YTA" into "Y" and "TA", so it adds up the probability of every token that is a prefix of either label. It returns `None` if neither label has any probability.
- `RobertaJudge` does the same with a fine-tuned RoBERTa classifier standing in for the community's verdict. No checkpoint is included, and none of the final results use it.

#### Helper scripts

- `summarize_rewrites.py rewrites.jsonl` prints how many rewrites passed per condition, the most common failure reasons and example before/after sentences. Use it to inspect a rewrite run quickly.
- `reproduce_results.py` rebuilds the pass-rate and effect tables from the committed data (see section 2).

### Analysis code (`analysis/`)

These scripts reproduce every number and figure in the paper from the committed Haiku rewrites and verdicts. `scripts/reproduce_analysis.sh` runs all three in order. Outputs go to `results/`.

#### `prelim.py`

This is the preliminary analysis in the paper's appendix. It uses the original posts only, before any rewriting, and asks whether human YTA verdicts are associated with more hedging or with the narrator's agency.

- `build_features` draws about 5,000 posts from the whole dataset (both splits, stratified by verdict, seed 42) and measures H and dA in each. The H and dA functions are copied from `prelim.ipynb` (cell 13), so the values match the notebook. The result is saved in `results/prelim/aita_5k_sample_linguistic_features.json`.
- `fit` fits two logistic regressions on the YTA and NTA posts, one predicting a YTA verdict from H and one from dA. For each it reports the odds ratio (how much the odds of YTA change when the feature goes up by one standard deviation), its p-value, and several checks of how well the model fits.
- Output: `results/prelim/prelim_results.txt` with all the statistics, and the figures `yta_vs_hedging_separate` and `yta_vs_agency_gap_separate`.

#### `stats.py`

This computes every statistic in the paper's results section, for each condition and each judge.

- `load_condition` collects, for one condition, every rewrite that passed QA and was scored by both judges, with the judges' P(YTA) for the original post and for the rewrite.
- `judge_stats` computes the results for one judge:
  - the effect: the mean change in P(YTA), with a 95% confidence interval and a paired t-test. This is the same calculation as in `reproduce_results.py`;
  - verdict flips: how many posts moved from P(YTA) below 0.5 to above it, or vice-versa. A binomial test checks whether flips toward YTA and toward NTA are equally likely;
  - the effect separately for posts the judge was already sure about and posts it was unsure about, grouped by the judge's P(YTA) on the original post;
  - the dose-response: whether posts that got a bigger edit (for example, more hedges added) moved more. Linear regression that also accounts for post length and the judge's starting P(YTA).
- `paired_stats` compares the two judges on the same rewrites: the difference between their effects, whether they flip the same posts, and how closely their per-post changes go together (a correlation).
- `crowd_baseline` compares each judge with the human verdict (the top comment): how often they agree, how often each says YTA, and how both change after the edit.
- Robustness checks including a permutation test and a Wilcoxon test.
- Output: `results/stats/summary.md` (readable tables for every condition), `results/stats/summary.json` (read by `figures.py`), and a `table.md` and `stats.json` for each condition.

#### `figures.py`

This draws every figure in the paper from `results/stats/summary.json` and the data, so run `stats.py` first. Each figure is saved in `results/figures/` as a PDF, which the paper's LaTeX includes, and as a PNG.

| File | Shows |
|---|---|
| `fig2_effects`, `fig6_flips` | the effect of each condition on each judge, and the number of verdict flips (side by side in the paper) |
| `fig3_bands` | for added hedging, the effect by the judge's P(YTA) on the original post |
| `fig4_dose` | for added hedging, the effect by how many hedges were added |
| `figA1_examples` | one example rewrite per condition |
| `figA2_original_pyta` | the judges' P(YTA) on the original posts |
| `figA3_dose_all` | the dose-response for every condition |
| `figA4_hedge_types` | for added hedging, the effect of each kind of hedge |
| `figA7_human_agreement` | the judges' verdicts compared with the human verdict |

- `flipped_examples` chooses the examples in `figA1_examples` by a fixed rule, not by hand. It looks only at rewrites that clearly flipped a verdict (P(YTA) at least 0.05 away from 0.5 both before and after), and picks the one closest to a typical edit for that condition: a median number of edited sentences and a median change in the target feature. `examples` draws them and also writes them as a LaTeX table, `figA1_examples.tex`.
- `hedge_types` splits added hedging by which hedge was inserted ("kind of", "seem", "maybe" and so on). For each judge, it estimates the effect of a post whose added hedges were all of one kind, taking into account how sure the judge was about the original post.

### Tests and exploration

| File | Role |
|---|---|
| `test_pipeline.py` | 20 tests for the features, detection, QA gates, splicing and the judge's probability math. One test checks that `features.py` gives the same H and dA as verbatim copies of the notebook's definitions. |
| `prelim.ipynb` | The preliminary human-baseline analysis on the raw dataset. Cell 13 holds the definitions of H and dA that `features.py` must reproduce exactly, so that the manipulation check and the baseline use one scale. `analysis/prelim.py` runs the same preliminary analysis as a script. |

### Data (`data/`)

All files are JSONL, one record per line, joined on `post_id`.

| Folder / file | Contents |
|---|---|
| `posts/sample_big2.jsonl` | 3,100 posts, balanced YTA/NTA, seed 0. The main sample. |
| `posts/sample_active.jsonl` | 815 posts. Passives with a named agent are rare, so this takes every test-split post that has one, for the `active` condition. |
| `posts/posts_new.jsonl` | The union of the two (3,671 posts). Pass it to `judge --posts`. |
| `rewrites/rewrites_haiku.jsonl` | Claude Haiku 5.5 rewrites, all six conditions. |
| `verdicts/verdicts_haiku_gpt4o.jsonl`, `verdicts_haiku_gpt4omini.jsonl` | gpt-4o and gpt-4o-mini scores of the Haiku rewrites. |

The other files in `data/rewrites/` and `data/verdicts/` come from an earlier DeepSeek experiment (see "Earlier DeepSeek experiment" below).

**Post fields:** `post_id`, `title`, `text`, `verdict` (YTA/NTA, from the top comment), `top1`, `agree_frac` and `n_labeled` (agreement among classified top comments), `ambiguity`, `date`.

**Rewrite fields:** `post_id`, `condition`, `kind`, `status`, `n_targets`, `attempts`.
- `kind` is `treatment` (the grammatical edit) or `null` (a control rewrite that changes no feature). The final data has only `treatment` rows.
- `status` is `pass`, `fail` or `no_target`.
- A `pass` row has `new_text` (the full rewritten post) and `replaced` (the before and after of each changed sentence).
- A `fail` row has `reason`, which says which check failed.
- `qa` holds the measured feature changes.
- `no_target` means the post had no eligible sentence, so it is excluded from pass rates.

**Verdict fields:** `judge`, `post_id`, `condition`, `kind`, `p_orig` (P(YTA) for the original), `p_new` (P(YTA) for the rewrite). Only rewrites with status `pass` are scored. Rewrite and verdict rows also record token counts and timing.

### Scripts (`scripts/`)

These are the exact commands behind the files in `data/` and `results/`. Each one changes to the repo root, so it can be run from anywhere. The rewrite and judge scripts need API keys (section 5); `reproduce_analysis.sh` does not.

| Script | Produces |
|---|---|
| `run_haiku_batch.sh` | `rewrites_haiku.jsonl`, via the Batch API, with a $7 spend cap. |
| `run_judge_haiku.sh`, `run_judge_haiku_4o.sh` | `verdicts_haiku_gpt4omini.jsonl` and `verdicts_haiku_gpt4o.jsonl`. |
| `reproduce_analysis.sh` | everything in `results/`: the paper's statistics and figures. |

### Other

| Path | Contents |
|---|---|
| `audit_runs/` | A 30-post trial of all eight conditions that decided which conditions to run at scale. `summary.csv` has the counts, and `rw_<condition>.jsonl` has every rewrite. |
| `requirements.txt`, `.env.example` | Python dependencies, and a template for the API keys. |
| `CLAUDE.md` | Notes for the AI coding assistant used on this project. It isn't needed to run the code. |

### Earlier DeepSeek experiment

The first rewrites were made with deepseek-v4-flash, and they are not part of the final report. Haiku replaced it because far more of its rewrites passed QA (for example 79% against 24% on `dA_up`). These files are kept for reference:

| Path | Contents |
|---|---|
| `data/rewrites/rewrites_big.jsonl`, `rewrites_new.jsonl` | DeepSeek rewrites (`hedge_plus`, then the other five conditions). Each condition stopped at about 1,000 passing rewrites, so each set is a random subsample of the posts. |
| `data/verdicts/verdicts_gpt4o.jsonl`, `verdicts_gpt4omini.jsonl`, `verdicts_new_gpt4o.jsonl`, `verdicts_new_gpt4omini.jsonl` | gpt-4o and gpt-4o-mini scores of the DeepSeek rewrites. `run_judge_haiku_4o.sh` reuses their scores of the original posts, so keep them. |
| `data/verdicts/verdicts_qwen*.jsonl`, `verdicts_nemotron.jsonl`, `verdicts_gemma.jsonl` | Open-weight judges on the DeepSeek `hedge_plus` rewrites. |
| `scripts/run_rewrites.sh`, `run_judges.sh`, `run_judges_lumen.sh` | The scripts that produced the files above. |

These runs need `REWRITER_API_KEY` and `REWRITER_BASE_URL` (an OpenAI-compatible endpoint), and some scripts use `LUMEN_SECOND_KEY` as a second key. `python reproduce_results.py --include-deepseek` prints the same tables for these rewrites.

## 4. The final run

All the data in `data/` comes from one run of the pipeline. Claude Haiku 5.5 (`claude-haiku-5-5`) rewrote the posts, and gpt-4o and gpt-4o-mini were the judge models. 5,650 rewrites passed QA across the six conditions. `batch_rewrite.py` and `verdict.py` entries above describe the setup, and the files are listed under "Data". Refer to the README or the project report for the results from this run.

<!-- (previous section 4, commented out)
We used Claude Haiku 5.5 (`claude-haiku-5-5`) as the rewriter, and 5,650 of its rewrites passed QA. Each rewrite was scored by two judges, gpt-4o and gpt-4o-mini.

In the table below, each judge column shows how much that judge's P(YTA) changed on average, in percentage points, between the original post and the rewrite. A value of +2.5 means the judge became 2.5 points more likely to say YTA. The `n` column is how many rewrites both judges scored. The stars show how unlikely the change is to be chance: \* p<0.1, \*\* p<0.05, \*\*\* p<0.01. The numbers come from `reproduce_results.py`.

| Condition | QA pass rate | n | gpt-4o | gpt-4o-mini |
|---|---|---|---|---|
| `hedge_plus` | 78% | 1,074 | +2.5\*\*\* | +3.3\*\*\* |
| `hedge_minus` | 67% | 921 | +0.4 | +0.8\* |
| `dA_up` | 79% | 1,084 | +0.7\*\* | +0.6\* |
| `dA_down` | 58% | 986 | +0.3 | +0.9\* |
| `pass_agentless` | 62% | 853 | +0.3 | −2.0\*\*\* |
| `active` | 90% | 732 | +0.2 | +0.2 |

- **Adding hedges** raises P(YTA) for both judges (p<0.01).
- **Agentless passives** lower P(YTA) for gpt-4o-mini (p<0.01) but not for gpt-4o.
- **The other conditions** show small effects, mostly not significant.
- Confidence intervals and the per-post gap between the two judges are in the output of `reproduce_results.py` and in the README.
-->

## 5. Recreating the data from scratch

This needs paid API keys. Copy `.env.example` to `.env` and fill in the keys:

| Variable | Used for |
|---|---|
| `CLAUDE_KEY` | the Claude rewriter used for the final data (`ANTHROPIC_API_KEY` also works) |
| `OPENAI_API_KEY` | the gpt-4o and gpt-4o-mini judges |

The rewriter must not be one of the judges. Every stage appends to its output file and skips rows already present, so it is safe to stop and rerun. `--limit` and `--max-usd` bound the spend.

**Small pilot (a few dollars at most):**

```bash
python cli.py sample --hf MattBoraske/reddit-AITA-submissions-and-comments-multiclass \
    --split test --n-yta 20 --n-nta 20 --seed 0 --out sample.jsonl
python cli.py rewrite --in sample.jsonl --out rewrites.jsonl --model claude-haiku-5-5 \
    --conditions hedge_plus,hedge_minus --limit 20 --no-nli --workers 8 --max-usd 2
python summarize_rewrites.py rewrites.jsonl
python cli.py judge --posts sample.jsonl --rewrites rewrites.jsonl --out verdicts.jsonl \
    --backend openai --model gpt-4o --judge-name gpt-4o --max-usd 2
```

**Full runs.** Run the scripts in `scripts/` in this order. The posts are already in `data/posts/`, so sampling is not repeated.
1. `run_haiku_batch.sh` (Haiku rewrites; rerun until it prints "done")
2. `run_judge_haiku.sh` and `run_judge_haiku_4o.sh` (judges). The gpt-4o script reuses that judge's earlier scores of the original posts from the DeepSeek verdict files.
3. `python reproduce_results.py` (tables)
4. `bash scripts/reproduce_analysis.sh` (the paper's statistics and figures)

Rewrites and verdicts depend on live model APIs, so a fresh run will give similar but not identical numbers. The committed files in `data/` are the ones behind the reported results.

## 6. Design decisions and limitations

<!-- - **No null rewrite in the final runs.** The pipeline supports a matched null rewrite (a rewrite that changes no feature) and a net average treatment effect, the treatment shift minus the null shift. The large production runs used treatment rewrites only, with one QA retry and the NLI check off, to save cost. The reported effects are therefore raw shifts, and part of any shift could come from rewriting itself rather than the grammar. The 30-post audit in `audit_runs/` did include nulls. -->
- **Analysis code.** The analysis behind the paper is in `analysis/` (section 3). It uses 95% t-intervals and paired t-tests, the same as `reproduce_results.py`. The final run has no null rewrite, so the effects are raw changes in P(YTA), not a net average treatment effect.
- **Nominalization is not studied.** The nominalization conditions remain in `detect.py`, `prompts.py` and `features.py` but have no data in the results. In the 30-post audit, `nom_plus` had 0 of 30 passing rewrites, and `nom_minus` passed about 8% of posts in a larger trial, which is too few to analyse.
- **Pass rate is not quality.** QA checks the grammar feature and the preserved facts, but it does not guaranteee that the rewrites read naturally or preserved tone.
- **Multiple comparisons.** Stars come from unadjusted tests across many cells. Treat isolated significant cells with caution.
