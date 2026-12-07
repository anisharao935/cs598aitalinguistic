"""cli.py -- run the pipeline end to end.

  python cli.py sample  --hf MattBoraske/reddit-AITA-submissions-and-comments-multiclass \
                        --split test --out sample.jsonl --n-yta 500 --n-nta 500
                        (or --in raw.jsonl for a local export with the same column names)
  python cli.py rewrite --in sample.jsonl --out rewrites.jsonl --model <rewriter> --limit 20
  python cli.py rewrite-batch --job hedge_plus=sample.jsonl:100 --out rewrites.jsonl --state batch_state.json
                        (Claude rewriter through the Anthropic Batch API; rerun until it prints "done")
  python cli.py judge   --posts sample.jsonl --rewrites rewrites.jsonl --out verdicts.jsonl \
                        --backend openai --model gpt-4o --judge-name gpt-4o
  python cli.py judge   ... --backend roberta --ckpt ./roberta-aita --judge-name roberta

Every stage appends to its output file and skips work already present, so it is
safe to Ctrl-C and rerun. Heavy imports (spaCy, torch, openai) happen lazily.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def load_env(path=None):
    """Load KEY=VALUE lines from .env (next to this file by default) into os.environ.
    Variables already set in the shell win. Tolerates spaces around '=', quotes, comments
    and a leading 'export'."""
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip().removeprefix("export ").strip()
            val = val.strip().strip("\"'")
            if key:
                os.environ.setdefault(key, val)


def read_jsonl(path):
    """Yield one parsed dict per non-blank line of a JSONL file. A torn line from a killed run is skipped,
    so that row is simply redone on resume."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


_APPEND_LOCK = threading.Lock()


def append_jsonl(path, row):
    """Append one row to a JSONL file (UTF-8, non-ASCII kept; numpy scalars cast via float)."""
    with _APPEND_LOCK:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=float) + "\n")


_URL = re.compile(r"https?://\S+|www\.\S+")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_EDIT = re.compile(r"(?im)^\s*\W*(?:edit|update|eta)\s*\d*\s*[:\-\u2013\u2014*].*$")


def clean_text(t: str) -> str:
    """Strip EDIT/UPDATE blocks, markdown links/emphasis and URLs, and normalize whitespace."""
    t = _EDIT.split(t)[0]                # drop EDIT/UPDATE block and everything after it
    t = _MD_LINK.sub(r"\1", t)
    t = _URL.sub("", t)
    t = re.sub(r"[*_#>~`]+", "", t)      # markdown emphasis / quotes / headings
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def norm_label(x):
    """Map a raw label to 'YTA' or 'NTA' by substring match, else None."""
    s = str(x).upper()
    if "YTA" in s:
        return "YTA"
    if "NTA" in s:
        return "NTA"
    return None


LABELS4 = {"YTA", "NTA", "ESH", "NAH"}


def norm4(x):
    """Normalize a label to one of YTA/NTA/ESH/NAH (case-insensitive), else None."""
    s = str(x or "").strip().upper()
    return s if s in LABELS4 else None


def consensus(row, source="top1"):
    """Verdict + agreement among the (up to 10) classified top comments.
    source='top1'    : verdict = top_comment_1_classification (what Section 5 used)
    source='majority': verdict = most common label among the classified comments
    agree_frac = share of classified comments that equal the chosen verdict."""
    from collections import Counter
    labs = [norm4(row.get(f"top_comment_{k}_classification")) for k in range(1, 11)]
    top1 = norm4(row.get("top_comment_1_classification"))
    valid = [l for l in labs if l]
    if source == "majority" and valid:
        verdict = Counter(valid).most_common(1)[0][0]
    else:
        verdict = top1
    agree = (sum(l == verdict for l in valid) / len(valid)) if (valid and verdict) else 0.0
    return verdict, top1, agree, len(valid)


_POST_ID = re.compile(r"/comments/([a-z0-9]+)/", re.I)


def post_id_from(row, id_field):
    """Post id from the reddit /comments/<id>/ segment of `id_field`; falls back to the raw value, then a hash of the text."""
    v = str(row.get(id_field, ""))
    m = _POST_ID.search(v)
    if m:
        return m.group(1)
    if v:
        return v
    import hashlib
    return hashlib.md5(str(row.get("submission_text", "")).encode()).hexdigest()[:10]


# ---------------------------------------------------------------------------
# Stage 0: clean + stratified sample
# ---------------------------------------------------------------------------
def _load_rows(a):
    """Yield rows from the HF dataset split (--hf) or from a local JSONL (--in)."""
    if a.hf:
        from datasets import load_dataset
        yield from load_dataset(a.hf)[a.split]
    else:
        yield from read_jsonl(a.inp)


def pick_eligible(rows, n, fz, conds, pool, rng):
    """First `n` rows (after a seeded shuffle) with at least one eligible sentence for EVERY
    condition in `conds`, testing at most `pool` rows. Returns (picked, n_tested)."""
    from detect import eligible_sentences
    rows = list(rows)
    rng.shuffle(rows)
    out, tested = [], 0
    for r in rows[:pool]:
        if len(out) >= n:
            break
        tested += 1
        doc = fz.nlp(r["text"])
        if all(eligible_sentences(fz, doc, c) for c in conds):
            out.append(r)
    return out, tested


def cmd_sample(a):
    """Stage 0: clean posts, keep YTA/NTA within the word limits and agreement threshold, and write a seeded, class-balanced sample."""
    if not a.hf and not a.inp:
        raise SystemExit("provide --hf <dataset> or --in <file.jsonl>")
    rows = []
    for r in _load_rows(a):
        verdict, top1, agree, n_lab = consensus(r, a.label_source)
        text = clean_text(str(r.get(a.text_field) or ""))
        nw = len(text.split())
        if verdict in ("YTA", "NTA") and agree >= a.min_agree and a.min_words <= nw <= a.max_words:
            rows.append({"post_id": post_id_from(r, a.id_field), "text": text,
                         "verdict": verdict, "top1": top1, "agree_frac": round(agree, 3),
                         "n_labeled": n_lab, "ambiguity": r.get("ambiguity_score"),
                         "date": str(r.get("submission_date")), "title": r.get("submission_title")})
    rng = random.Random(a.seed)
    yta = [r for r in rows if r["verdict"] == "YTA"]
    nta = [r for r in rows if r["verdict"] == "NTA"]
    if a.condition:
        from features import Featurizer
        fz, conds = Featurizer(), a.condition.split(",")
        py, ty = pick_eligible(yta, a.n_yta, fz, conds, a.pool, rng)
        pn, tn = pick_eligible(nta, a.n_nta, fz, conds, a.pool, rng)
        print(f"eligibility filter {conds}: YTA {len(py)}/{ty} tested, NTA {len(pn)}/{tn} tested")
        pick = py + pn
    else:
        pick = rng.sample(yta, min(a.n_yta, len(yta))) + rng.sample(nta, min(a.n_nta, len(nta)))
    rng.shuffle(pick)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in pick:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print(f"eligible: {len(yta)} YTA / {len(nta)} NTA  ->  sampled {len(pick)} -> {a.out}")


# ---------------------------------------------------------------------------
# Stages 1-3: detect -> rewrite -> QA (with retry-with-feedback)
# ---------------------------------------------------------------------------
def cmd_rewrite(a):
    """Stages 1-3: for each post, condition and kind, detect eligible sentences, rewrite, and QA-gate with retry-with-feedback. Appends pass/fail/no_target rows and resumes by skipping rows already in the output."""
    from detect import CONDITIONS, eligible_sentences
    from features import Featurizer
    from qa import NLIChecker, QAConfig, qa_post
    from rewrite import Rewriter, is_lowercase_post, splice

    conds = CONDITIONS if a.conditions == "all" else a.conditions.split(",")
    kinds = ["treatment"] + ([] if a.no_null else ["null"])
    fz = Featurizer()
    rw = Rewriter(a.model, cache_path=a.cache, max_usd=a.max_usd, thinking=a.thinking)
    cfg = QAConfig(use_nli=not a.no_nli, nli_tau=a.nli_tau)
    nli = NLIChecker(a.nli_model) if cfg.use_nli else None

    done = set()
    if os.path.exists(a.out):
        done = {(r["post_id"], r["condition"], r["kind"]) for r in read_jsonl(a.out)}

    posts = list(read_jsonl(a.inp))
    if a.limit:
        posts = posts[: a.limit]

    stop = threading.Event()     # set on Ctrl-C so workers quit at the next safe point
    fz_lock = threading.Lock()   # spaCy/QA are CPU-bound and not assumed thread-safe; LLM calls run outside it
    prog = {"n": 0}

    def process(post):
        """Run every condition and kind for one post; safe to call from worker threads."""
        if stop.is_set():
            return
        pid, text = post["post_id"], post["text"]
        lower = is_lowercase_post(text)
        with fz_lock:
            doc = fz.nlp(text)
        sents = list(doc.sents)
        for cond in conds:
            with fz_lock:
                elig = eligible_sentences(fz, doc, cond)
            if a.max_sentences:
                elig = elig[: a.max_sentences]
            for kind in kinds:
                if (pid, cond, kind) in done:
                    continue
                rec = {"post_id": pid, "condition": cond, "kind": kind,
                       "n_targets": len(elig), "attempts": 0}
                t0 = time.time()
                rw.take_usage()   # reset this thread's tally
                if not elig:
                    append_jsonl(a.out, {**rec, "status": "no_target"})
                    continue
                prompt_cond = cond if kind == "treatment" else "null"
                targets = [(i, sents[i].text.strip()) for i in elig]
                feedback, last_reason, out = None, "", None
                for attempt in range(1, a.max_retries + 2):
                    if stop.is_set():
                        return   # unfinished (cond, kind) is not written, so a resume redoes it
                    rec["attempts"] = attempt
                    reps, err = rw.rewrite(prompt_cond, text, targets, feedback, lowercase=lower)
                    if reps is None:
                        feedback = last_reason = err
                        continue
                    if lower:  # dataset text is lowercased; avoid a casing confound
                        reps = {i: s.lower() for i, s in reps.items()}
                    new_text = splice(doc, reps)
                    pairs = {i: (sents[i].text.strip(), reps[i]) for i in elig}
                    with fz_lock:
                        res = qa_post(fz, cond, kind, text, new_text, pairs, cfg, nli)
                    if res.ok:
                        out = {**rec, "status": "pass", "new_text": new_text,
                               "replaced": {str(i): list(p) for i, p in pairs.items()},
                               "qa": res.details}
                        break
                    feedback = last_reason = res.reason[:600]
                row = out or {**rec, "status": "fail", "reason": last_reason}
                row.update(rw.take_usage(), ts=time.time(), dur_s=round(time.time() - t0, 3))
                append_jsonl(a.out, row)
        with _APPEND_LOCK:
            prog["n"] += 1
            if prog["n"] % 10 == 0:
                print(f"[{prog['n']}/{len(posts)}] posts processed", flush=True)

    ex = ThreadPoolExecutor(max_workers=max(1, a.workers))
    futs = [ex.submit(process, p) for p in posts]
    try:
        for f in futs:
            f.result()   # re-raises any worker exception
    except KeyboardInterrupt:
        stop.set()
        print("\nstopping: finishing in-flight calls; rerun the same command to resume", flush=True)
        ex.shutdown(wait=True, cancel_futures=True)
        raise SystemExit(130)
    except BaseException:
        stop.set()
        ex.shutdown(wait=True, cancel_futures=True)
        raise
    ex.shutdown()


# ---------------------------------------------------------------------------
# Stage 4: verdict elicitation
# ---------------------------------------------------------------------------
def judge_todo(rewrites_path, limit=0):
    """Passing rewrites in a fixed shuffled order (seed 0), so any prefix (a --limit trial, a half-finished
    run) is a random sample and a resume sees the same order."""
    rows = [r for r in read_jsonl(rewrites_path) if r["status"] == "pass"]
    random.Random(0).shuffle(rows)
    return rows[:limit] if limit else rows


def cmd_judge(a):
    """Stage 4: record P(YTA) for the original and each passing rewrite under one judge. Runs --workers rows at
    once, resumes by skipping rows already in the output, records tokens/time per row, and stops by itself if
    spend passes --max-usd."""
    if a.backend == "openai":
        from verdict import LLMJudge
        extra = json.loads(a.extra_body) if a.extra_body else None
        judge = LLMJudge(a.model, base_url=a.base_url, api_key_env=a.api_key_env, extra_body=extra)
    else:
        from verdict import RobertaJudge
        judge = RobertaJudge(a.ckpt)
    take_usage = getattr(judge, "take_usage", lambda: {})

    posts = {r["post_id"]: r["text"] for r in read_jsonl(a.posts)}
    done = set()
    if os.path.exists(a.out):
        done = {(r["judge"], r["post_id"], r["condition"], r["kind"]) for r in read_jsonl(a.out)}
    todo = list(enumerate(judge_todo(a.rewrites, a.limit)))

    stop, lock = threading.Event(), threading.Lock()
    orig_cache: dict[str, float | None] = {}
    for f in a.orig_from or []:   # reuse this judge's stored original-post scores instead of paying for them again
        for r in read_jsonl(f):
            if r["judge"] == a.judge_name and r["p_orig"] is not None:
                orig_cache[r["post_id"]] = r["p_orig"]
    reused = set(orig_cache)
    st = {"n": 0, "spent": 0.0}

    def work(item):
        """Judge one (post, rewrite) pair and append its row; safe to call from worker threads."""
        seq, r = item
        pid = r["post_id"]
        if stop.is_set() or (a.judge_name, pid, r["condition"], r["kind"]) in done:
            return
        t0 = time.time()
        take_usage()   # reset this thread's tally
        try:
            with lock:
                have = pid in orig_cache
                p_orig = orig_cache.get(pid)
            if not have:
                p_orig = judge.p_yta(posts[pid])
                with lock:
                    orig_cache[pid] = p_orig
            p_new = judge.p_yta(r["new_text"])
        except Exception as e:   # not written, so a resume retries it
            print(f"judge error on {pid}: {e!r}", flush=True)
            return
        u = take_usage()
        append_jsonl(a.out, {"judge": a.judge_name, "post_id": pid, "condition": r["condition"],
                             "kind": r["kind"], "p_orig": p_orig, "orig_reused": pid in reused, "p_new": p_new, "seq": seq,
                             "ts": time.time(), "dur_s": round(time.time() - t0, 3), **u})
        with lock:
            st["n"] += 1
            st["spent"] += (u.get("tok_in", 0) * a.price_in + u.get("tok_out", 0) * a.price_out) / 1e6
            if st["n"] % 50 == 0:
                print(f"[{st['n']}/{len(todo)}] judged  ${st['spent']:.2f} spent", flush=True)
            if a.max_usd and st["spent"] > a.max_usd and not stop.is_set():
                stop.set()
                print(f"stopping: spend ${st['spent']:.2f} passed --max-usd {a.max_usd}; "
                      "rerun with a higher cap to resume", flush=True)

    ex = ThreadPoolExecutor(max_workers=max(1, a.workers))
    futs = [ex.submit(work, it) for it in todo]
    try:
        for f in futs:
            f.result()
    except KeyboardInterrupt:
        stop.set()
        print("\nstopping: finishing in-flight calls; rerun the same command to resume", flush=True)
        ex.shutdown(wait=True, cancel_futures=True)
        raise SystemExit(130)
    except BaseException:
        stop.set()
        ex.shutdown(wait=True, cancel_futures=True)
        raise
    ex.shutdown()



# ---------------------------------------------------------------------------
def main():
    """Load .env, parse CLI arguments, and dispatch to the chosen stage."""
    load_env()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample")
    s.add_argument("--hf", default=None, help="HF dataset id, e.g. MattBoraske/reddit-AITA-submissions-and-comments-multiclass")
    s.add_argument("--split", default="test", help="HF split (proposal: counterfactuals run on the held-out test split)")
    s.add_argument("--in", dest="inp", default=None, help="local JSONL with the same column names")
    s.add_argument("--out", required=True)
    s.add_argument("--id-field", default="submission_url"); s.add_argument("--text-field", default="submission_text")
    s.add_argument("--label-source", choices=["top1", "majority"], default="top1")
    s.add_argument("--min-agree", type=float, default=0.0,
                   help="keep posts where >= this share of classified top comments match the verdict (e.g. 0.6)")
    s.add_argument("--n-yta", type=int, default=500); s.add_argument("--n-nta", type=int, default=500)
    s.add_argument("--min-words", type=int, default=10); s.add_argument("--max-words", type=int, default=600)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--condition", default=None,
                   help="only keep posts with an eligible sentence for ALL these conditions (comma list, e.g. dA_up or dA_down,dA_up); "
                        "keeps drawing from a seeded shuffle until --n-yta/--n-nta posts qualify")
    s.add_argument("--pool", type=int, default=3000, help="max posts per class to test for eligibility")
    s.set_defaults(fn=cmd_sample)

    r = sub.add_parser("rewrite")
    r.add_argument("--in", dest="inp", required=True); r.add_argument("--out", required=True)
    r.add_argument("--model", required=True, help="rewriter model (should differ from the judges)")
    r.add_argument("--conditions", default="all", help="'all' or comma list, e.g. hedge_plus,hedge_minus")
    r.add_argument("--max-sentences", type=int, default=12, help="cap on rewritten sentences/post; 0 = all eligible")
    r.add_argument("--max-retries", type=int, default=1, help="extra attempts after a failed QA, each re-prompted with the failure reason; 0 = single attempt")
    r.add_argument("--no-null", action="store_true", help="skip matched null-rewrite controls (NOT recommended)")
    r.add_argument("--no-nli", action="store_true")
    r.add_argument("--nli-model", default="microsoft/deberta-large-mnli")
    r.add_argument("--nli-tau", type=float, default=0.7)
    r.add_argument("--cache", default="data/cache/rewrite_cache.sqlite")
    r.add_argument("--limit", type=int, default=0, help="only first N posts (pilot run)")
    r.add_argument("--workers", type=int, default=8, help="posts processed concurrently (LLM calls overlap)")
    r.add_argument("--max-usd", type=float, default=0.0, help="stop once Claude spend reaches this many dollars; 0 = no cap")
    r.add_argument("--thinking", action="store_true", help="Claude models only: turn on adaptive thinking")
    r.set_defaults(fn=cmd_rewrite)

    rb = sub.add_parser("rewrite-batch", help="stages 1-3 through the Anthropic Batch API; rerun until it says done")
    rb.add_argument("--job", action="append", required=True,
                    help="condition=posts.jsonl:N -- the first N posts with an eligible sentence (repeatable)")
    rb.add_argument("--out", required=True); rb.add_argument("--state", required=True, help="JSON state file")
    rb.add_argument("--model", default="claude-haiku-5-5")
    rb.add_argument("--thinking", action="store_true", help="turn on adaptive thinking")
    rb.add_argument("--max-sentences", type=int, default=12, help="cap on rewritten sentences/post; 0 = all eligible")
    rb.add_argument("--cache", default="data/cache/rewrite_cache.sqlite")
    rb.add_argument("--max-usd", type=float, default=0.0, help="refuse to submit a round whose estimate would pass this; 0 = no cap")
    rb.add_argument("--dry-run", action="store_true", help="plan round 1 and print its estimate without submitting")
    rb.set_defaults(fn=lambda a: __import__("batch_rewrite").run(a, read_jsonl, append_jsonl))

    j = sub.add_parser("judge")
    j.add_argument("--posts", required=True); j.add_argument("--rewrites", required=True)
    j.add_argument("--out", required=True)
    j.add_argument("--backend", choices=["openai", "roberta"], default="openai")
    j.add_argument("--model", default="gpt-4o"); j.add_argument("--judge-name", required=True)
    j.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint (e.g. for GLM)")
    j.add_argument("--api-key-env", default="OPENAI_API_KEY")
    j.add_argument("--ckpt", default=None, help="RoBERTa checkpoint dir (backend=roberta)")
    j.add_argument("--limit", type=int, default=0, help="judge only the first N pairs of the fixed shuffled order (a random sample)")
    j.add_argument("--workers", type=int, default=8, help="pairs judged concurrently")
    j.add_argument("--extra-body", default=None, help='JSON passed to the endpoint, e.g. \'{"chat_template_kwargs":{"enable_thinking":false}}\'')
    j.add_argument("--price-in", type=float, default=2.50, help="USD per 1M input tokens (gpt-4o list price, assumed)")
    j.add_argument("--price-out", type=float, default=10.00, help="USD per 1M output tokens (assumed)")
    j.add_argument("--max-usd", type=float, default=0.0, help="stop by itself once spend passes this (0 = no cap)")
    j.add_argument("--orig-from", action="append", help="verdicts file whose p_orig (same --judge-name) is reused "
                   "for the original posts, so only rewrites are sent; repeatable")
    j.set_defaults(fn=cmd_judge)


    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
