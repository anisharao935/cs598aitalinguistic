"""rewrite.py -- Stage 2: LLM rewriting client (OpenAI-compatible), cache, splicing."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time

from prompts import build_messages


class DiskCache:
    """Tiny sqlite key->text cache so reruns/resumes never re-bill identical calls."""

    def __init__(self, path: str = "rewrite_cache.sqlite"):
        """Open or create the sqlite cache table."""
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")

    def get(self, k: str):
        """Cached value for key `k`, or None."""
        row = self.db.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
        return row[0] if row else None

    def put(self, k: str, v: str):
        """Store `v` under key `k`."""
        self.db.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (k, v))
        self.db.commit()


class Rewriter:
    """Env vars: REWRITER_API_KEY (falls back to LUMEN_API_KEY, then OPENAI_API_KEY), REWRITER_BASE_URL.
    Use a model that is NOT one of your judges (avoids self-preference effects)."""

    def __init__(self, model: str, cache_path: str = "rewrite_cache.sqlite",
                 temperature: float = 0.0, max_api_retries: int = 5):
        """Create the OpenAI-compatible client (env REWRITER_API_KEY / LUMEN_API_KEY / OPENAI_API_KEY, REWRITER_BASE_URL) and the disk cache."""
        from openai import OpenAI
        self.model = model
        self.temperature = temperature
        self.max_api_retries = max_api_retries
        self.cache = DiskCache(cache_path)
        self.client = OpenAI(
            api_key=(os.getenv("REWRITER_API_KEY") or os.getenv("LUMEN_API_KEY")
                     or os.getenv("OPENAI_API_KEY")),
            base_url=os.getenv("REWRITER_BASE_URL") or None,
        )

    def _call(self, messages: list[dict]) -> str:
        """Chat completion in JSON mode, cached by (model, temperature, messages) and retried with exponential backoff."""
        key = hashlib.sha256(
            json.dumps([self.model, self.temperature, messages], sort_keys=True).encode()
        ).hexdigest()
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        for attempt in range(self.max_api_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages,
                    temperature=self.temperature,
                    response_format={"type": "json_object"},
                )
                out = resp.choices[0].message.content or ""
                self.cache.put(key, out)
                return out
            except Exception as e:  # rate limits, transient errors
                if attempt == self.max_api_retries - 1:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError("unreachable")

    def rewrite(self, cond: str, post_text: str, targets: list[tuple[int, str]],
                feedback: str | None = None,
                lowercase: bool = False) -> tuple[dict[int, str] | None, str | None]:
        """Returns ({sentence_idx: rewritten_text}, None) or (None, error_message)."""
        raw = self._call(build_messages(cond, post_text, targets, feedback, lowercase))
        try:
            data = json.loads(raw)
            items = data["rewrites"]
            out = {int(it["id"]): str(it["text"]).strip() for it in items}
        except Exception:
            return None, "Output was not valid JSON of the required form."
        want = {i for i, _ in targets}
        if set(out) != want:
            return None, f"Expected exactly ids {sorted(want)}, got {sorted(out)}."
        if any(not v for v in out.values()):
            return None, "One or more rewrites were empty."
        return out, None


def splice(doc, replacements: dict[int, str]) -> str:
    """Rebuild the post, replacing only the chosen sentences. Everything else
    (including paragraph breaks and trailing whitespace) stays byte-identical."""
    parts = []
    for i, s in enumerate(doc.sents):
        orig = s.text_with_ws
        if i in replacements:
            trailing = orig[len(orig.rstrip()):]
            parts.append(replacements[i].strip() + trailing)
        else:
            parts.append(orig)
    return "".join(parts)


def is_lowercase_post(text: str) -> bool:
    """The AITA dataset's submission_text is entirely lowercased."""
    return text == text.lower()
