"""batch_rewrite.py -- Stages 1-3 through the Anthropic Message Batches API (half price, runs server-side).

Same detection, prompts, QA and output rows as `cli.py rewrite`, but every attempt of a round goes out as one
batch, so the laptop can be offline while it runs. Round 1 sends first attempts; its QA failures go out in
round 2 with the failure reason as feedback (the same one-retry rule as `--max-retries 1`).

One command, rerun until it says done; each run does whatever is next:
  no state file      -> pick the posts, write no_target rows, submit round 1
  batch in progress  -> print its status and exit
  batch ended        -> collect, QA, write pass rows (and, after round 2, fail rows), submit round 2

Replies are stored in the same sqlite cache as live calls, so a pilot's cached replies are reused, not resent.
"""
from __future__ import annotations

import json
import os
import time

from prompts import build_messages
from rewrite import CLAUDE_PRICES, Rewriter, claude_text, is_lowercase_post, parse_rewrites, splice

BATCH_DISCOUNT = 0.5
EST_OUT_TOKENS = 2500   # per call, for the pre-submit cost check (pilot means with thinking: 460-2430)


def _save(path, state):
    """Write the state file atomically, so a crash mid-write never leaves it torn."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f)
    os.replace(tmp, path)


def _messages(it, texts):
    """Chat messages for one item's current attempt."""
    return build_messages(it["cond"], texts[it["pid"]], [tuple(t) for t in it["targets"]],
                          it["feedback"], it["lower"])


def _estimate(rw, items, texts):
    """Rough batch-price cost of sending `items` (input from prompt length, output from EST_OUT_TOKENS)."""
    p_in, p_out = CLAUDE_PRICES[rw.model]
    tin = sum(len(json.dumps(_messages(it, texts))) / 3.5 for it in items)
    return BATCH_DISCOUNT * (tin * p_in + len(items) * EST_OUT_TOKENS * p_out) / 1e6


def _submit(rw, state, texts, path, dry_run=False):
    """Send the current round's uncached items as one batch, after checking the estimate against the cap."""
    todo = [k for k, it in enumerate(state["items"]) if rw.cache.get(rw.cache_key(_messages(it, texts))) is None]
    est = _estimate(rw, [state["items"][k] for k in todo], texts)
    print(f"round {state['round']}: {len(state['items'])} items, {len(todo)} to send; "
          f"estimated ${est:.2f}, spent so far ${state['spent']:.2f}, cap ${state['max_usd']:.2f}")
    if state["max_usd"] and state["spent"] + est > state["max_usd"]:
        raise SystemExit("estimate would pass the cap; not submitted (raise --max-usd or send fewer posts)")
    if dry_run:
        raise SystemExit("dry run: nothing submitted, no state written")
    if not todo:
        state["batch_id"] = None
        _save(path, state)
        return
    batch = rw.client.messages.batches.create(requests=[
        {"custom_id": f"r{state['round']}-{k}", "params": rw.claude_params(_messages(state["items"][k], texts))}
        for k in todo])
    state["batch_id"] = batch.id
    state["submitted"] = time.time()
    _save(path, state)
    print(f"submitted batch {batch.id}; rerun this command later to collect")


def _collect(rw, state, texts):
    """Store the ended batch's replies in the cache and add each item's tokens; returns the batch-price cost."""
    p_in, p_out = CLAUDE_PRICES[rw.model]
    cost, bad = 0.0, 0
    for res in rw.client.messages.batches.results(state["batch_id"]):
        it = state["items"][int(res.custom_id.split("-")[1])]
        if res.result.type != "succeeded":   # errored / expired / canceled: no cache entry, counts as a failed attempt
            bad += 1
            continue
        msg = res.result.message
        rw.cache.put(rw.cache_key(_messages(it, texts)), claude_text(msg))
        it["tok_in"] += msg.usage.input_tokens
        it["tok_out"] += msg.usage.output_tokens
        it["api_calls"] += 1
        cost += BATCH_DISCOUNT * (msg.usage.input_tokens * p_in + msg.usage.output_tokens * p_out) / 1e6
    if bad:
        print(f"{bad} requests did not succeed; they count as failed attempts")
    return cost


def run(a, read_jsonl, append_jsonl):
    """One step of the batch pipeline (see the module docstring)."""
    from detect import eligible_sentences
    from features import Featurizer
    from qa import QAConfig, qa_post

    rw = Rewriter(a.model, cache_path=a.cache, thinking=a.thinking)
    jobs = []   # (condition, input file, number of posts with targets to send)
    for spec in a.job:
        cond, _, rest = spec.partition("=")
        inp, _, n = rest.rpartition(":")
        jobs.append((cond, inp, int(n)))
    posts = {p["post_id"]: p["text"] for _, inp, _ in jobs for p in read_jsonl(inp)}
    fz = Featurizer()
    cfg = QAConfig(use_nli=False)

    if not os.path.exists(a.state):
        done = set()
        if os.path.exists(a.out):
            done = {(r["post_id"], r["condition"]) for r in read_jsonl(a.out)}
        items, no_target = [], []
        for cond, inp, n in jobs:
            took = 0
            for p in read_jsonl(inp):
                if took >= n:
                    break
                pid, text = p["post_id"], p["text"]
                if (pid, cond) in done:
                    continue
                doc = fz.nlp(text)
                sents = list(doc.sents)
                elig = eligible_sentences(fz, doc, cond)
                if a.max_sentences:
                    elig = elig[: a.max_sentences]
                if not elig:
                    no_target.append({"post_id": pid, "condition": cond, "kind": "treatment",
                                      "n_targets": 0, "attempts": 0, "status": "no_target"})
                    continue
                items.append({"pid": pid, "cond": cond, "targets": [[i, sents[i].text.strip()] for i in elig],
                              "lower": is_lowercase_post(text), "feedback": None, "attempt": 1,
                              "tok_in": 0, "tok_out": 0, "api_calls": 0})
                took += 1
            print(f"{cond}: {took} posts from {inp}")
        state = {"model": a.model, "thinking": a.thinking, "round": 1, "items": items,
                 "spent": 0.0, "max_usd": a.max_usd, "batch_id": None}
        _submit(rw, state, posts, a.state, a.dry_run)
        for row in no_target:   # written only once round 1 is submitted, so a dry run leaves no trace
            append_jsonl(a.out, row)
        return

    with open(a.state) as f:
        state = json.load(f)
    if state.get("done"):
        print(f"done: both rounds collected; spent ${state['spent']:.2f}")
        return
    if state["batch_id"]:
        b = rw.client.messages.batches.retrieve(state["batch_id"])
        if b.processing_status != "ended":
            c = b.request_counts
            print(f"round {state['round']} batch {b.id}: {b.processing_status}; processing {c.processing}, "
                  f"succeeded {c.succeeded}, errored {c.errored}; submitted "
                  f"{(time.time() - state['submitted']) / 60:.0f} min ago")
            return
        state["spent"] += _collect(rw, state, posts)
        state["batch_id"] = None   # replies are cached now; a crash during QA resumes here without re-billing
        _save(a.state, state)

    # QA every item of this round from the cache; a crash part-way is safe because written rows are skipped
    written = set()
    if os.path.exists(a.out):
        written = {(r["post_id"], r["condition"]) for r in read_jsonl(a.out)}
    retry = []
    for it in state["items"]:
        if (it["pid"], it["cond"]) in written:
            continue
        text = posts[it["pid"]]
        targets = [tuple(t) for t in it["targets"]]
        raw = rw.cache.get(rw.cache_key(_messages(it, posts)))
        reps, err = (None, "The request failed; try again.") if raw is None else parse_rewrites(raw, targets)
        row = {"post_id": it["pid"], "condition": it["cond"], "kind": "treatment", "n_targets": len(targets),
               "attempts": it["attempt"], "rewriter": state["model"] + (" thinking" if state["thinking"] else ""),
               "tok_in": it["tok_in"], "tok_out": it["tok_out"], "api_calls": it["api_calls"],
               "ts": time.time(), "dur_s": 0.0}
        if reps is not None:
            if it["lower"]:  # dataset text is lowercased; avoid a casing confound
                reps = {i: s.lower() for i, s in reps.items()}
            doc = fz.nlp(text)
            sents = list(doc.sents)
            pairs = {i: (sents[i].text.strip(), reps[i]) for i, _ in targets}
            new_text = splice(doc, reps)
            res = qa_post(fz, it["cond"], "treatment", text, new_text, pairs, cfg, None)
            if res.ok:
                append_jsonl(a.out, {**row, "status": "pass", "new_text": new_text,
                                     "replaced": {str(i): list(p) for i, p in pairs.items()}, "qa": res.details})
                continue
            err = res.reason[:600]
        if it["attempt"] == 1:
            retry.append({**it, "feedback": err, "attempt": 2})
        else:
            append_jsonl(a.out, {**row, "status": "fail", "reason": err})

    if state["round"] == 1 and retry:
        state.update(round=2, items=retry, batch_id=None)
        _submit(rw, state, posts, a.state)
    else:
        state.update(done=True, batch_id=None, items=[])
        _save(a.state, state)
        print(f"done: both rounds collected; spent ${state['spent']:.2f}")
